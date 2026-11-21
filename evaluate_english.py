"""
End-to-end evaluation of the English sentences, against human-written references
(data/english_references.json, 2 references per gloss sequence).

For every reference item, the real test clips of its words are joined into one
continuous sequence, recognised (automatic splitting + classifier) and turned
into English. Compared systems:

    concat      the recognised words joined as a sentence (no language model)
    local       Qwen2.5-1.5B-Instruct language model (free, offline)
    claude      Claude (only with --claude and an ANTHROPIC_API_KEY)

each on the recognised signs ("recognised") and, as an upper bound that separates
language-model quality from recognition errors, on the true signs ("true glosses").
Repeated with --runs different random clip choices; mean +- std over runs.

Metrics: sacreBLEU (BLEU-4 plus BLEU-1..3 precisions), ROUGE-L (max over references),
sign coverage (share of true signs that appear in the sentence), optional
METEOR (--meteor, needs nltk) and BERTScore (--bertscore, needs bert-score).

Usage (GPU, Colab):
    pip install -q sacrebleu
    python evaluate_english.py --subset 50 --runs 5
    python evaluate_english.py --subset 50 --runs 5 --claude --meteor --bertscore
Output: outputs/include<N>/english_eval.json and english_table.tex
"""

import os
import sys
import json
import random
import argparse
import re

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config
from data.include_dataset import include_dirs, load_splits
from data.preprocessing import feature_filename
from evaluate_sentences import join_clips, lcs_length
from recognizer import SignRecognizer
from sentence_builder import SentenceBuilder, plain_sentence, describe_signs, missing_signs

REFS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "english_references.json")


def tokens(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def rouge_l_multi(hyps, refs):
    """Mean over sentences of the best ROUGE-L F1 against any of its references."""
    scores = []
    for h, rs in zip(hyps, refs):
        best, ht = 0.0, tokens(h)
        for r in rs:
            rt = tokens(r)
            lcs = lcs_length(rt, ht)
            if lcs:
                p, rec = lcs / len(ht), lcs / len(rt)
                best = max(best, 2 * p * rec / (p + rec))
        scores.append(best)
    return float(np.mean(scores))


def bleu_scores(hyps, refs):
    import sacrebleu
    streams = [[rs[i] if i < len(rs) else rs[0] for rs in refs] for i in range(max(len(r) for r in refs))]
    b = sacrebleu.corpus_bleu(hyps, streams)
    return {'bleu4': b.score, 'bleu1': b.precisions[0], 'bleu2': b.precisions[1], 'bleu3': b.precisions[2]}


def meteor(hyps, refs):
    import nltk
    from nltk.translate.meteor_score import meteor_score
    for pkg in ("wordnet", "omw-1.4"):
        nltk.download(pkg, quiet=True)
    return float(np.mean([meteor_score([tokens(r) for r in rs], tokens(h)) for h, rs in zip(hyps, refs)])) * 100


def bertscore(hyps, refs):
    from bert_score import score
    _, _, f1 = score(hyps, refs, lang="en")
    return float(f1.mean()) * 100


def coverage(signs_true, sentence):
    """Share of the true signs that appear in the sentence (missing_signs is lenient about word forms)."""
    return 1 - len(missing_signs(signs_true, sentence)) / len(signs_true)


def score_all(hyps, refs, truths, args):
    m = bleu_scores(hyps, refs)
    m['rouge_l'] = rouge_l_multi(hyps, refs) * 100
    m['coverage'] = float(np.mean([coverage(t, h) for t, h in zip(truths, hyps)])) * 100
    if args.meteor:
        m['meteor'] = meteor(hyps, refs)
    if args.bertscore:
        m['bertscore_f1'] = bertscore(hyps, refs)
    return m


def main(args):
    config = get_config()
    dirs = include_dirs(config, args.subset)
    recognizer = SignRecognizer(config, args.subset, device=args.device)

    clips = {}
    for s in load_splits(dirs['splits'])['test']:
        path = os.path.join(dirs['features'], feature_filename(s))
        if os.path.exists(path):
            clips.setdefault(s['word'], []).append(np.load(path))
    items = [it for it in json.load(open(REFS_PATH, encoding='utf-8'))['items']
             if all(g in clips for g in it['glosses'])]
    total = len(json.load(open(REFS_PATH, encoding='utf-8'))['items'])
    print(f"{len(items)} of {total} reference items usable (all words have test clips)")

    builders = {'local': SentenceBuilder('local', device=args.device)}
    if args.claude:
        builders['claude'] = SentenceBuilder('claude')
    cache, fallbacks = {}, {name: 0 for name in builders}

    def build(name, signs):
        key = (name, describe_signs(signs))
        if key not in cache:
            cache[key] = builders[name].build(signs)
            if builders[name].last_error:
                fallbacks[name] += 1
        return cache[key]

    refs = [it['refs'] for it in items]
    truths = [it['glosses'] for it in items]

    systems = {'concat': lambda s: plain_sentence(s)}
    systems.update({n: (lambda s, n=n: build(n, s)) for n in builders})

    # Upper bound: language model on the true signs (does not depend on the clip draw)
    true_rows = {}
    for name, fn in systems.items():
        hyps = [fn(g) for g in truths]
        true_rows[name] = {'metrics': score_all(hyps, refs, truths, args), 'outputs': hyps}
        print(f"[true glosses] {name:<7} BLEU-4 {true_rows[name]['metrics']['bleu4']:.1f}  "
              f"ROUGE-L {true_rows[name]['metrics']['rouge_l']:.1f}")

    runs = {name: [] for name in systems}
    examples = []
    for run in range(args.runs):
        rng = random.Random(args.seed + run)
        recognised, word_errors, n_words = [], 0, 0
        for it in items:
            chosen = [rng.choice(clips[g]) for g in it['glosses']]
            seq, _ = join_clips(chosen, args.transition)
            signs = recognizer.recognize(seq)
            recognised.append(signs)
            hyp_words = [s['word'] for s in signs]
            n_words += len(it['glosses'])
            word_errors += _edit(it['glosses'], hyp_words)
        for name, fn in systems.items():
            hyps = [fn(s) for s in recognised]
            m = score_all(hyps, refs, truths, args)
            m['wer'] = word_errors / n_words * 100
            runs[name].append(m)
            if run == 0:
                examples.append({'system': name, 'outputs': [
                    {'glosses': t, 'recognised': [s['word'] for s in rs], 'output': h, 'refs': r}
                    for t, rs, h, r in zip(truths, recognised, hyps, refs)]})
        print(f"run {run + 1}/{args.runs}: " + "  ".join(
            f"{n} BLEU-4 {runs[n][-1]['bleu4']:.1f}" for n in systems) + f"  | gloss WER {runs['concat'][-1]['wer']:.1f}%")

    summary = {}
    for name in systems:
        keys = runs[name][0].keys()
        summary[name] = {k: [float(np.mean([r[k] for r in runs[name]])), float(np.std([r[k] for r in runs[name]]))]
                         for k in keys}

    result = {'items_used': len(items), 'items_total': total, 'runs': args.runs, 'transition_frames': args.transition,
              'recognised': summary, 'true_glosses': {n: v['metrics'] for n, v in true_rows.items()},
              'true_gloss_outputs': {n: v['outputs'] for n, v in true_rows.items()},
              'language_model_fallbacks': fallbacks, 'examples_run0': examples}
    out_json = os.path.join(dirs['output'], 'english_eval.json')
    json.dump(result, open(out_json, 'w', encoding='utf-8'), indent=1)
    write_table(summary, true_rows, os.path.join(dirs['output'], 'english_table.tex'), args)

    print("\n" + "=" * 78)
    print(f"{len(items)} reference sentences, {args.runs} runs (mean +- std)")
    print(f"{'system':<26}{'BLEU-4':>14}{'ROUGE-L':>14}{'coverage':>14}")
    for name in systems:
        s = summary[name]
        print(f"{name + ' (recognised)':<26}{s['bleu4'][0]:>8.1f}+-{s['bleu4'][1]:<4.1f}"
              f"{s['rouge_l'][0]:>8.1f}+-{s['rouge_l'][1]:<4.1f}{s['coverage'][0]:>8.1f}+-{s['coverage'][1]:<4.1f}")
        t = true_rows[name]['metrics']
        print(f"{name + ' (true glosses)':<26}{t['bleu4']:>14.1f}{t['rouge_l']:>14.1f}{t['coverage']:>14.1f}")
    print("Language-model fallbacks to plain sentence:", fallbacks)
    print(f"Saved: {out_json}")


def _edit(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def write_table(summary, true_rows, path, args):
    extra = [k for k in ('meteor', 'bertscore_f1') if (args.meteor and k == 'meteor') or (args.bertscore and k == 'bertscore_f1')]
    cols = ['bleu4', 'rouge_l'] + extra + ['coverage']
    head = {'bleu4': 'BLEU-4', 'rouge_l': 'ROUGE-L', 'meteor': 'METEOR', 'bertscore_f1': 'BERTScore', 'coverage': 'Sign cov.'}
    lines = ["\\begin{tabular}{ll" + "c" * len(cols) + "}", "\\hline",
             "Sentence generator & Input signs & " + " & ".join(head[c] for c in cols) + " \\\\", "\\hline"]
    label = {'concat': 'Word concatenation', 'local': 'Qwen2.5-1.5B', 'claude': 'Claude'}
    for name in summary:
        lines.append(f"{label[name]} & recognised & " + " & ".join(
            f"{summary[name][c][0]:.1f} $\\pm$ {summary[name][c][1]:.1f}" for c in cols) + " \\\\")
        lines.append(f" & true glosses & " + " & ".join(f"{true_rows[name]['metrics'][c]:.1f}" for c in cols) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    open(path, 'w').write("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="English sentence evaluation against references")
    p.add_argument('--subset', type=int, default=50, choices=[50, 263])
    p.add_argument('--runs', type=int, default=5, help='Random clip draws (mean +- std over runs)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--transition', type=int, default=0, help='Smooth pause frames between clips (0 = none, harder)')
    p.add_argument('--claude', action='store_true', help='Also evaluate Claude (ANTHROPIC_API_KEY, billed)')
    p.add_argument('--meteor', action='store_true')
    p.add_argument('--bertscore', action='store_true')
    p.add_argument('--device', type=str, default=None)
    main(p.parse_args())
