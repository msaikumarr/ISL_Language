"""
Multimodal fusion: sign language video -> English sentence + the signer's facial emotion.

  Branch 1 (hands/pose)  : SignRecognizer -> timed signs -> SentenceBuilder -> sentence
  Branch 2 (face)        : EmotionRecognizer -> emotion probabilities over time
  Fusion (late, by time) : each sign is matched with the emotion shown while it was signed; the overall
                           emotion (confidence-weighted mean over the signing period) sets the tone of
                           the final output, e.g.  "Father has a new car!" - said happily.

Usage:
    python fusion.py --video path/to/video.mp4
    python fusion.py --video path/to/video.mp4 --sentence claude
"""

import argparse
import os
import sys
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# emotion -> (adverb for the narration, closing punctuation of the sentence)
TONE = {
    "Happy": ("happily", "!"),
    "Sad": ("sadly", "."),
    "Angry": ("angrily", "!"),
    "Surprise": ("with surprise", "!"),
    "Fear": ("fearfully", "."),
    "Disgust": ("with disgust", "."),
    "Neutral": ("calmly", "."),
}
MIN_CONFIDENCE = 0.40   # below this the face gives no reliable tone, so the sentence is left plain


def fuse_text(sentence: str, emotion: Optional[Dict]) -> str:
    """Combine the translated sentence with the signer's emotion into one final line."""
    if not sentence:
        return ""
    if emotion is None:
        return f'"{sentence}" (signer\'s face not visible, so no emotion could be read)'
    label, conf = emotion["emotion"], emotion["confidence"]
    if conf < MIN_CONFIDENCE:
        return f'"{sentence}" (emotion unclear)'
    adverb, punct = TONE.get(label, ("", "."))
    body = sentence.strip()
    if body[-1] in ".!?":
        question = body[-1] == "?"
        body = body[:-1]
    else:
        question = False
    end = "?" if question else punct
    return f'"{body}{end}" - said {adverb}.'


def assign_sign_emotions(signs: List[Dict], timeline: List[Dict], fps: float, summarize) -> None:
    """Attach the emotion shown during each sign (start/end are in frames at `fps`)."""
    for s in signs:
        s["emotion"] = summarize(timeline, s["start"] / fps, s["end"] / fps)


def overall_emotion(signs: List[Dict], timeline: List[Dict], fps: float, summarize) -> Optional[Dict]:
    """Emotion over the whole signing period (first sign start -> last sign end); whole video if no signs."""
    if signs:
        start, end = signs[0]["start"] / fps, signs[-1]["end"] / fps
        result = summarize(timeline, start, end)
        if result:
            return result
    return summarize(timeline)


class MultimodalTranslator:
    def __init__(self, subset: int = 50, backend: str = "local", device: Optional[str] = None,
                 emotion_model: Optional[str] = None, local_llm: Optional[str] = None):
        from recognizer import SignRecognizer
        from sentence_builder import SentenceBuilder
        from emotion_recognizer import EmotionRecognizer
        self.recognizer = SignRecognizer(subset=subset, device=device)
        self.fps = self.recognizer.config.preprocessing.target_fps
        self.builder = SentenceBuilder(backend, model=local_llm if backend == "local" else None)
        self.emotion = EmotionRecognizer(emotion_model, device=device)

    def translate(self, video_path: str) -> Dict:
        signs = self.recognizer.recognize_video(video_path)               # branch 1
        sentence = self.builder.build(signs) if signs else ""
        timeline = self.emotion.video_timeline(video_path)                # branch 2
        summarize = self.emotion.summarize
        assign_sign_emotions(signs, timeline, self.fps, summarize)        # fusion
        overall = overall_emotion(signs, timeline, self.fps, summarize)
        faces = sum(f["probs"] is not None for f in timeline)
        return {"signs": signs, "sentence": sentence, "emotion": overall,
                "final": fuse_text(sentence, overall), "timeline": timeline,
                "face_frames": faces, "sampled_frames": len(timeline),
                "llm_error": self.builder.last_error}


def print_result(r: Dict, fps: float) -> None:
    for s in r["signs"]:
        e = s.get("emotion")
        tag = f"{e['emotion']} {e['confidence']:.0%}" if e else "no face"
        print(f"{s['start'] / fps:5.1f}-{s['end'] / fps:5.1f}s  {s['word']:<14} {s['confidence']:.0%}   face: {tag}")
    print("Signs:    ", " | ".join(s["word"] for s in r["signs"]) or "(none found)")
    print("Sentence: ", r["sentence"] or "(none)")
    e = r["emotion"]
    print("Emotion:  ", f"{e['emotion']} ({e['confidence']:.0%})" if e else "(face not detected)",
          f"[face found in {r['face_frames']}/{r['sampled_frames']} sampled frames]")
    print("Final:    ", r["final"] or "(nothing to say)")
    if r.get("llm_error"):
        print(f"(language model unavailable, plain sentence used: {r['llm_error']})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Sign video -> sentence + signer emotion")
    ap.add_argument("--video", required=True)
    ap.add_argument("--subset", type=int, default=50, choices=[50, 263])
    ap.add_argument("--sentence", default="local", choices=["local", "claude"])
    ap.add_argument("--emotion-model", default=None, choices=["fer2013", "ferplus", "ferplus_soft"])
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    t = MultimodalTranslator(a.subset, a.sentence, a.device, a.emotion_model)
    print_result(t.translate(a.video), t.fps)
