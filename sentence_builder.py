"""
Turn recognised ISL word signs into one natural English sentence with a
language model.

Two backends:
  * "local"  - a small open instruction model run with Hugging Face transformers
               (free, works offline after the first download). Default.
  * "claude" - Claude through the Anthropic API (more natural sentences; needs
               an API key in ANTHROPIC_API_KEY and an internet connection).
If the model can't be used, the words are joined into a plain sentence instead.

Signs the recogniser was unsure about are passed with their alternatives, so the
model can pick the one that makes sense in the sentence.

Usage:
    python sentence_builder.py --words "I | happy | Good Morning"
    python sentence_builder.py --words "Father | new | Car" --backend claude
"""

import re
import argparse
from typing import Dict, List, Optional, Sequence, Union

LOCAL_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
CLAUDE_MODEL = "claude-opus-5-5"

# Below this confidence a sign is shown to the model with its runner-up words
UNSURE_CONFIDENCE = 0.6

SYSTEM_PROMPT = """You translate Indian Sign Language (ISL) into English.
You get the signs a recogniser read from a video, in signing order, as glosses separated by " | ".
ISL has no articles, no "to be" and no tense endings, and often puts the verb last; add whatever English needs.
A sign written as "word1 / word2 (unsure)" means the recogniser was not sure: pick exactly ONE of the two words, the one that fits the sentence best, and leave the other out.
Every signed word must appear in your sentence (in any grammatical form), even if the combination is unusual; never drop a sign.
Reply with exactly one short, natural English sentence and nothing else. Use only the meaning of the signs: do not add places, times, people or details that were not signed."""

EXAMPLES = [
    ("I | happy", "I am happy."),
    ("Good Morning | you (plural)", "Good morning, everyone."),
    ("Father | Car | new", "Father has a new car."),
    ("you | Hat | Red / Black (unsure) | good", "Your red hat is nice."),
    ("it | cold", "It is cold."),
    ("Window | long | Bank", "The bank has a long window."),
    ("Dog / Shoes (unsure) | big large", "The dog is big."),
]


def describe_signs(signs: Sequence[Union[str, Dict]]) -> str:
    """'I | happy | Hat / Fall (unsure)' from words or recogniser results."""
    parts = []
    for s in signs:
        if isinstance(s, str):
            parts.append(s)
        elif s.get('confidence', 1.0) < UNSURE_CONFIDENCE and len(s.get('top', [])) > 1:
            parts.append(" / ".join(w for w, _ in s['top'][:2]) + " (unsure)")
        else:
            parts.append(s['word'])
    return " | ".join(parts)


def plain_sentence(signs: Sequence[Union[str, Dict]]) -> str:
    """Fallback without a language model: the words joined as a sentence."""
    words = [s if isinstance(s, str) else s['word'] for s in signs]
    text = " ".join(words).strip()
    return (text[:1].upper() + text[1:] + ".") if text else ""


def _chosen_words(signs) -> List[List[str]]:
    """For each sign, the words any of which counts as 'used' (all options of an unsure sign)."""
    out = []
    for s in signs:
        if isinstance(s, str):
            options = [s]
        elif s.get('confidence', 1.0) < UNSURE_CONFIDENCE and len(s.get('top', [])) > 1:
            options = [w for w, _ in s['top'][:2]]
        else:
            options = [s['word']]
        out.append(options)
    return out


def missing_signs(signs, sentence: str) -> List[str]:
    """
    Signs that don't show up in the sentence. A sign counts as present if any of
    its words of 3+ letters appears, compared on the first 4 letters so word forms
    match ("happy"/"happily"). Very short signs (I, it) are not checked.
    """
    tokens = {t[:4] for t in re.findall(r"[a-z]+", sentence.lower())}
    missing = []
    for options in _chosen_words(signs):
        words = [w for o in options for w in re.findall(r"[a-z]+", o.lower()) if len(w) >= 3 and w not in ("the", "and")]
        if words and not any(w[:4] in tokens for w in words):
            missing.append(" / ".join(options))
    return missing


def _clean(text: str) -> str:
    """First line of the model's answer, without quotes."""
    line = text.strip().splitlines()[0] if text.strip() else ""
    return line.strip().strip('"').strip()


class SentenceBuilder:
    """
    Args:
        backend: "local" or "claude"
        model: model name (default LOCAL_MODEL or CLAUDE_MODEL)
    """

    def __init__(self, backend: str = "local", model: Optional[str] = None, device: Optional[str] = None):
        if backend not in ("local", "claude"):
            raise ValueError(f"Unknown backend: {backend}")
        self.backend = backend
        self.model_name = model or (LOCAL_MODEL if backend == "local" else CLAUDE_MODEL)
        self.device = device
        self._pipe = None
        self._client = None
        self.last_error = None

    def messages(self, signs) -> List[Dict]:
        msgs = []
        for gloss, sentence in EXAMPLES:
            msgs += [{"role": "user", "content": gloss}, {"role": "assistant", "content": sentence}]
        msgs.append({"role": "user", "content": describe_signs(signs)})
        return msgs

    def build(self, signs: Sequence[Union[str, Dict]], retries: int = 1) -> str:
        """
        English sentence for recognised signs (words, or results of
        SignRecognizer.recognize). If the sentence leaves out a sign, the model
        is asked again, naming the missing signs, and the answer that leaves
        out fewer signs is kept.
        """
        if not signs:
            return ""
        messages = self.messages(signs)
        try:
            best, best_missing = None, None
            for attempt in range(retries + 1):
                text = self._generate(messages)
                missing = missing_signs(signs, text) if text else ["(empty)"]
                if best is None or len(missing) < len(best_missing):
                    best, best_missing = text, missing
                if not missing:
                    break
                messages = messages + [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": "Your sentence left out: " + ", ".join(missing)
                     + ". Write it again so that it includes every sign."},
                ]
            self.last_error = None
            return best or plain_sentence(signs)
        except Exception as e:  # model missing, no network, no API key...
            self.last_error = f"{type(e).__name__}: {e}"
            return plain_sentence(signs)

    def _generate(self, messages: List[Dict]) -> str:
        return self._local(messages) if self.backend == "local" else self._claude(messages)

    def _local(self, messages: List[Dict]) -> str:
        if self._pipe is None:
            import torch
            from transformers import pipeline
            device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            dtype = torch.float16 if device == "cuda" else torch.float32
            try:
                self._pipe = pipeline("text-generation", model=self.model_name, device=device, dtype=dtype)
            except TypeError:  # transformers < 4.56 calls it torch_dtype
                self._pipe = pipeline("text-generation", model=self.model_name, device=device, torch_dtype=dtype)
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + messages
        out = self._pipe(msgs, max_new_tokens=48, do_sample=False, return_full_text=False)
        return _clean(out[0]["generated_text"])

    def _claude(self, messages: List[Dict]) -> str:
        import anthropic
        if self._client is None:
            self._client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        response = self._client.beta.messages.create(
            model=self.model_name,
            max_tokens=2000,
            system=SYSTEM_PROMPT,
            messages=messages,
            output_config={"effort": "low"},  # short, simple task
            # On a safety refusal, the API retries on a fallback model in the same call
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise RuntimeError("Claude declined the request")
        return _clean("".join(b.text for b in response.content if b.type == "text"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recognised ISL signs -> English sentence")
    parser.add_argument('--words', type=str, required=True, help='Signs separated by "|", e.g. "I | happy"')
    parser.add_argument('--backend', type=str, default='local', choices=['local', 'claude'])
    parser.add_argument('--model', type=str, default=None)
    args = parser.parse_args()

    builder = SentenceBuilder(args.backend, args.model)
    signs = [w.strip() for w in args.words.split("|") if w.strip()]
    print(builder.build(signs))
    if builder.last_error:
        print(f"(language model unavailable, plain sentence used: {builder.last_error})")
