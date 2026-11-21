"""
Detailed report on the trained word-sign classifier, for the paper:
  * top-1 / top-5 accuracy, macro precision / recall / F1, bootstrap 95% CI of top-1
  * per-word precision / recall / F1 / support (CSV + LaTeX)
  * confusion matrix figure (PNG + PDF) and the most confused pairs
  * parameter count, model size and inference latency per clip

Usage:
    python classifier_report.py --subset 50
Output: outputs/include<N>/report/ (classifier_report.json, per_word.csv, per_word.tex,
        confusion_matrix.png/.pdf)
"""

import os
import sys
import json
import time
import argparse
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config
from data.include_dataset import include_dirs, load_splits
from data.sign_dataset import SignDataset
from models.sign_classifier import SignClassifier
from train import make_loader, predict
from utils.training_utils import load_checkpoint, count_parameters


def prf(preds, targets, c):
    tp = int(((preds == c) & (targets == c)).sum())
    fp = int(((preds == c) & (targets != c)).sum())
    fn = int(((preds != c) & (targets == c)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f, tp + fn


def bootstrap_ci(correct, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(correct)
    means = [correct[rng.integers(0, n, n)].mean() for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def plot_confusion(cm, labels, out_base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Predicted word")
    ax.set_ylabel("True word")
    ax.set_title("Confusion matrix, INCLUDE-50 test split (row-normalised)")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_base}.{ext}", dpi=200)
    plt.close(fig)


def main(args):
    config = get_config()
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    dirs = include_dirs(config, args.subset)
    out_dir = os.path.join(dirs['output'], 'report')
    os.makedirs(out_dir, exist_ok=True)

    labels = json.load(open(os.path.join(dirs['output'], 'labels.json'), encoding='utf-8'))
    test_ds = SignDataset(load_splits(dirs['splits'])['test'], labels, config, dirs['features'])
    model = SignClassifier(config.model, len(labels)).to(device)
    load_checkpoint(model, os.path.join(dirs['checkpoints'], 'best_classifier.pt'), device=device)
    logits, targets = predict(model, make_loader(test_ds, config, shuffle=False), device)
    preds = logits.argmax(1)
    n = len(targets)

    ranks = (logits.argsort(dim=1, descending=True) == targets[:, None]).float().argmax(dim=1) + 1
    top1, top5 = float((ranks <= 1).float().mean()), float((ranks <= 5).float().mean())
    ci = bootstrap_ci((preds == targets).numpy().astype(float))

    per_word, ps, rs, fs = [], [], [], []
    for c, w in enumerate(labels):
        p, r, f, support = prf(preds, targets, c)
        per_word.append((w, p, r, f, support))
        if support:
            ps.append(p), rs.append(r), fs.append(f)

    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(targets.tolist(), preds.tolist()):
        cm[t, p] += 1
    confusions = Counter({(labels[t], labels[p]): int(cm[t, p])
                          for t in range(len(labels)) for p in range(len(labels)) if t != p and cm[t, p]})

    # Latency: one clip at a time, as in the app (median of 200 runs after warm-up)
    clip, length = test_ds[0][0][None].to(device), torch.tensor([len(test_ds[0][0])])
    model.eval()
    times = []
    with torch.no_grad():
        for i in range(220):
            if device == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(clip, length)
            if device == 'cuda':
                torch.cuda.synchronize()
            if i >= 20:
                times.append((time.perf_counter() - t0) * 1000)
    params = count_parameters(model)['total']

    report = {
        'test_clips': n, 'words': len(labels), 'words_without_test_clips': sum(1 for x in per_word if x[4] == 0),
        'top1': top1, 'top1_95ci_bootstrap': ci, 'top5': top5,
        'macro_precision': float(np.mean(ps)), 'macro_recall': float(np.mean(rs)), 'macro_f1': float(np.mean(fs)),
        'params': params, 'size_mb_fp32': params * 4 / 1e6,
        'latency_ms_per_clip_median': float(np.median(times)), 'device': device,
        'most_confused': [[t, p, c] for (t, p), c in confusions.most_common(10)],
    }
    json.dump(report, open(os.path.join(out_dir, 'classifier_report.json'), 'w'), indent=1)

    with open(os.path.join(out_dir, 'per_word.csv'), 'w', encoding='utf-8') as f:
        f.write("word,precision,recall,f1,support\n")
        for w, p, r, fv, s in per_word:
            f.write(f"\"{w}\",{p:.3f},{r:.3f},{fv:.3f},{s}\n")
    weak = sorted([x for x in per_word if x[4]], key=lambda x: x[3])[:10]
    with open(os.path.join(out_dir, 'per_word.tex'), 'w', encoding='utf-8') as f:
        f.write("\\begin{tabular}{lrrrr}\n\\hline\nWord & P & R & F1 & Support \\\\\n\\hline\n")
        for w, p, r, fv, s in weak:
            f.write(f"{w} & {p:.2f} & {r:.2f} & {fv:.2f} & {s} \\\\\n")
        f.write("\\hline\n\\end{tabular}\n")
    plot_confusion(cm, labels, os.path.join(out_dir, 'confusion_matrix'))

    print(f"Test clips: {n} ({report['words_without_test_clips']} words have no test clip)")
    print(f"Top-1 {top1:.3f} (95% CI {ci[0]:.3f}-{ci[1]:.3f}) | Top-5 {top5:.3f}")
    print(f"Macro P/R/F1: {report['macro_precision']:.3f} / {report['macro_recall']:.3f} / {report['macro_f1']:.3f}")
    print(f"{params:,} parameters ({report['size_mb_fp32']:.1f} MB fp32), "
          f"{report['latency_ms_per_clip_median']:.1f} ms per clip on {device}")
    print("Most confused:", ", ".join(f"{t}->{p} ({c})" for (t, p), c in confusions.most_common(5)))
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Detailed classifier report for the paper")
    p.add_argument('--subset', type=int, default=50, choices=[50, 263])
    p.add_argument('--device', type=str, default=None)
    main(p.parse_args())
