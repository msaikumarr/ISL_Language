"""
Evaluate on REAL continuous signing videos (recorded by you or another signer),
not on joined dataset clips. This is the test that shows how the system works
outside the dataset.

Put the videos in one folder with a manifest.json next to them:

    real_videos/
        manifest.json
        v01.mp4 ...

    manifest.json:
    {"v01.mp4": {"glosses": ["I", "happy"], "refs": ["I am happy."]},
     "v02.mp4": {"glosses": ["Father", "Car", "new"], "refs": ["Father has a new car."]}}

glosses use the INCLUDE-50 word names (see outputs/include50/labels.json), in
signing order; refs (optional) are English reference sentences for BLEU / ROUGE-L.

Usage:
    python evaluate_real_videos.py --videos real_videos --subset 50
    python evaluate_real_videos.py --videos real_videos --sentence local   # also score sentences
Output: <videos>/real_eval.json
"""

import os
import sys
import json
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evaluate_sentences import summarise
from evaluate_english import rouge_l_multi, bleu_scores
from recognizer import SignRecognizer


def main(args):
    manifest = json.load(open(os.path.join(args.videos, 'manifest.json'), encoding='utf-8'))
    recognizer = SignRecognizer(subset=args.subset, device=args.device)
    builder = None
    if args.sentence != 'none':
        from sentence_builder import SentenceBuilder
        builder = SentenceBuilder(args.sentence)

    refs_words, hyps_words, rows, sent_hyps, sent_refs = [], [], [], [], []
    for name, info in manifest.items():
        path = os.path.join(args.videos, name)
        if not os.path.exists(path):
            print(f"missing: {path}")
            continue
        signs = recognizer.recognize_video(path)
        hyp = [s['word'] for s in signs]
        refs_words.append(info['glosses'])
        hyps_words.append(hyp)
        row = {'video': name, 'glosses': info['glosses'], 'recognised': hyp}
        if builder and signs and info.get('refs'):
            row['sentence'] = builder.build(signs)
            sent_hyps.append(row['sentence'])
            sent_refs.append(info['refs'])
        rows.append(row)
        print(f"{name}: {' | '.join(info['glosses'])}  ->  {' | '.join(hyp)}" + ("" if hyp == info['glosses'] else "   [x]"))

    result = {'videos': len(rows), 'gloss_metrics': summarise(refs_words, hyps_words), 'rows': rows}
    if sent_hyps:
        result['sentence_metrics'] = {**bleu_scores(sent_hyps, sent_refs), 'rouge_l': rouge_l_multi(sent_hyps, sent_refs) * 100}
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, indent=1))
    json.dump(result, open(os.path.join(args.videos, 'real_eval.json'), 'w', encoding='utf-8'), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Evaluate on real continuous signing videos")
    p.add_argument('--videos', required=True)
    p.add_argument('--subset', type=int, default=50, choices=[50, 263])
    p.add_argument('--sentence', default='none', choices=['none', 'local', 'claude'])
    p.add_argument('--device', type=str, default=None)
    main(p.parse_args())
