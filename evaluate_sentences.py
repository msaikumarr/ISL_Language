"""
Evaluate continuous recognition on synthetic sentences: random test clips of
INCLUDE joined one after another (each clip starts and ends with the hands at
rest, like a signer pausing between signs). By default the clips follow each
other directly (no extra pause, the harder case); --transition N adds N frames
in which the landmarks move smoothly from one clip's last frame to the next
clip's first frame, like a short pause.
The true words and boundaries are known, so this measures splitting +
classification on clips the model never trained on.

Reported for the automatic splitting and for "oracle" splitting (the true clip
boundaries), so the cost of splitting is visible separately.

Usage:
    python evaluate_sentences.py --subset 50 --num 300
    python evaluate_sentences.py --subset 50 --num 300 --sweep   # compare splitting thresholds
"""

import os
import sys
import json
import random
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config
from data.include_dataset import include_dirs, load_splits
from data.preprocessing import feature_filename
from recognizer import SignRecognizer


def join_clips(clips, transition: int):
    """Concatenate clips with `transition` interpolated frames between them; also return clip bounds."""
    parts, bounds, length = [], [], 0
    for i, clip in enumerate(clips):
        if i and transition:
            a, b = parts[-1][-1], clip[0]
            steps = np.arange(1, transition + 1)[:, None] / (transition + 1)
            parts.append(a + (b - a) * steps)
            length += transition
        bounds.append([length, length + len(clip)])
        parts.append(clip)
        length += len(clip)
    return np.concatenate(parts).astype(np.float32), bounds


def edit_distance(a, b) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def lcs_length(a, b) -> int:
    row = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], (prev + 1 if x == y else max(row[j], row[j - 1]))
    return row[-1]


def rouge_l(refs, hyps) -> float:
    """Mean sentence-level ROUGE-L F1."""
    scores = []
    for r, h in zip(refs, hyps):
        lcs = lcs_length(r, h)
        if not lcs:
            scores.append(0.0)
            continue
        p, rec = lcs / len(h), lcs / len(r)
        scores.append(2 * p * rec / (p + rec))
    return float(np.mean(scores))


def corpus_bleu(refs, hyps, max_n: int = 4) -> dict:
    """Corpus BLEU-1..max_n (single reference, brevity penalty, add-1 smoothing for n > 1)."""
    from collections import Counter
    from math import exp, log
    match, total = [0] * max_n, [0] * max_n
    ref_len = hyp_len = 0
    for r, h in zip(refs, hyps):
        ref_len += len(r)
        hyp_len += len(h)
        for n in range(1, max_n + 1):
            hn = Counter(tuple(h[i:i + n]) for i in range(len(h) - n + 1))
            rn = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
            match[n - 1] += sum(min(c, rn[g]) for g, c in hn.items())
            total[n - 1] += sum(hn.values())
    bp = 1.0 if hyp_len > ref_len else exp(1 - ref_len / max(hyp_len, 1))
    out = {}
    for n in range(1, max_n + 1):
        logs = []
        for k in range(n):
            m, t = (match[k], total[k]) if k == 0 else (match[k] + 1, total[k] + 1)
            logs.append(log(m / t) if m else float('-inf'))
        out[f'bleu{n}'] = bp * exp(sum(logs) / n) if all(l > float('-inf') for l in logs) else 0.0
    return out


def summarise(refs, hyps) -> dict:
    errors = sum(edit_distance(r, h) for r, h in zip(refs, hyps))
    return {
        'wer': errors / sum(len(r) for r in refs),
        'word_accuracy': 1 - errors / sum(len(r) for r in refs),  # 1 - WER
        'rouge_l': rouge_l(refs, hyps),
        **corpus_bleu(refs, hyps),
        'sentence_exact': float(np.mean([r == h for r, h in zip(refs, hyps)])),
        'sign_count_correct': float(np.mean([len(r) == len(h) for r, h in zip(refs, hyps)])),
    }


SWEEP_SETTINGS = [
    ("height only", dict(max_rest_speed=None)),
    ("height + still (speed 0.15) everywhere", dict(max_rest_speed=0.15, full_rest_y=99.0)),
    ("combined, fully down from y 1.4", dict(max_rest_speed=0.15, full_rest_y=1.4)),
    ("combined, fully down from y 1.5", dict(max_rest_speed=0.15, full_rest_y=1.5)),
    ("combined, fully down from y 1.5, speed 0.1", dict(max_rest_speed=0.1, full_rest_y=1.5)),
]
SWEEP_TRANSITIONS = (0, 4)


def sweep(recognizer, sentences):
    """
    Automatic-splitting scores for several rest rules, on the same sentences,
    joined without a pause (signs straight after each other) and with a short
    smooth pause.
    """
    refs = [[w for w, _ in chosen] for chosen in sentences]
    print(f"{'rule':<44}{'pause':>6}{'word acc':>10}{'exact':>8}{'count':>8}")
    for transition in SWEEP_TRANSITIONS:
        sequences = [join_clips([f for _, f in chosen], transition)[0] for chosen in sentences]
        for name, settings in SWEEP_SETTINGS:
            hyps = [[r['word'] for r in recognizer.recognize(s, **settings)] for s in sequences]
            m = summarise(refs, hyps)
            print(f"{name:<44}{transition:>6}{m['word_accuracy']:>10.3f}{m['sentence_exact']:>8.3f}"
                  f"{m['sign_count_correct']:>8.3f}")
        print()


def main(args):
    config = get_config()
    dirs = include_dirs(config, args.subset)
    recognizer = SignRecognizer(config, args.subset, device=args.device)

    clips = []
    for s in load_splits(dirs['splits'])['test']:
        path = os.path.join(dirs['features'], feature_filename(s))
        if os.path.exists(path):
            clips.append((s['word'], np.load(path)))
    print(f"{len(clips)} test clips")

    rng = random.Random(args.seed)
    sentences = [rng.sample(clips, rng.randint(args.min_words, args.max_words)) for _ in range(args.num)]

    if args.sweep:
        sweep(recognizer, sentences)
        return

    refs, auto_hyps, oracle_hyps, examples = [], [], [], []
    for n, chosen in enumerate(sentences):
        words = [w for w, _ in chosen]
        sequence, bounds = join_clips([f for _, f in chosen], args.transition)

        auto = recognizer.recognize(sequence)
        oracle = recognizer.classify([f for _, f in chosen])
        refs.append(words)
        auto_hyps.append([r['word'] for r in auto])
        oracle_hyps.append([r['word'] for r in oracle])
        if n < args.show or auto_hyps[-1] != words:
            examples.append({'ref': words, 'auto': auto_hyps[-1], 'oracle': oracle_hyps[-1],
                             'true_bounds': bounds,
                             'found_bounds': [[r['start'], r['end']] for r in auto]})

    results = {'num_sentences': args.num, 'words_per_sentence': [args.min_words, args.max_words],
               'transition_frames': args.transition,
               'automatic_splitting': summarise(refs, auto_hyps),
               'oracle_splitting': summarise(refs, oracle_hyps),
               'examples': examples}

    print("\n" + "=" * 70)
    print(f"{args.num} synthetic sentences of {args.min_words}-{args.max_words} signs (INCLUDE-{args.subset} test clips)")
    print("=" * 70)
    print(f"{'':24}{'word accuracy':>15}{'sentence exact':>16}{'sign count right':>18}")
    for name in ('automatic_splitting', 'oracle_splitting'):
        m = results[name]
        print(f"{name.replace('_', ' '):24}{m['word_accuracy']:>15.3f}{m['sentence_exact']:>16.3f}{m['sign_count_correct']:>18.3f}")
    print(f"\n{'':24}{'WER':>8}{'ROUGE-L':>9}{'BLEU-1':>8}{'BLEU-2':>8}{'BLEU-4':>8}")
    for name in ('automatic_splitting', 'oracle_splitting'):
        m = results[name]
        print(f"{name.replace('_', ' '):24}{m['wer']:>8.3f}{m['rouge_l']:>9.3f}"
              f"{m['bleu1']:>8.3f}{m['bleu2']:>8.3f}{m['bleu4']:>8.3f}")
    wrong = [e for e in examples if e['auto'] != e['ref']]
    print(f"\nSentences with mistakes (automatic splitting): {len(wrong)} of {args.num}")
    for e in wrong[:args.show]:
        print(f"  ref : {' | '.join(e['ref'])}\n  auto: {' | '.join(e['auto'])}   bounds true {e['true_bounds']} found {e['found_bounds']}")

    out_path = os.path.join(dirs['output'], 'evaluation_sentences.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=1)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate splitting + recognition on synthetic sentences")
    parser.add_argument('--subset', type=int, default=50, choices=[50, 263])
    parser.add_argument('--num', type=int, default=300, help='Number of synthetic sentences')
    parser.add_argument('--min_words', type=int, default=2)
    parser.add_argument('--max_words', type=int, default=5)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--show', type=int, default=8, help='Mistakes to print')
    parser.add_argument('--transition', type=int, default=0,
                        help='Frames of smooth hand movement (a short pause) between joined clips; '
                             '0 = signs straight after each other, the harder case')
    parser.add_argument('--sweep', action='store_true',
                        help='Compare splitting thresholds (rest height x rest speed) instead')
    parser.add_argument('--device', type=str, default=None)
    main(parser.parse_args())
