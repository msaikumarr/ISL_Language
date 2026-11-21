"""
Model ablation / baseline comparison for the paper: trains each classifier
variant (models/baselines.py) with several random seeds on the same INCLUDE
split and reports test top-1 / top-5 / macro-F1 as mean +- std, plus
parameter counts. Does not touch the saved best_classifier.pt.

Usage (GPU; roughly 5-10 min per run on a T4):
    python run_ablation.py --subset 50 --seeds 3
    python run_ablation.py --subset 50 --seeds 3 --variants full no_gru gru_baseline --epochs 60

Results: outputs/include<N>/ablation_results.json, ablation_table.tex, ablation_table.csv
Finished (variant, seed) runs are cached in the json, so a re-run after a disconnect resumes.
"""

import os
import sys
import json
import copy
import random
import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config
from data.include_dataset import include_dirs, load_splits
from data.sign_dataset import SignDataset
from models.baselines import VARIANTS, build_classifier
from train import make_loader, train_epoch, predict, accuracy_metrics
from utils.training_utils import EarlyStopping, get_optimizer, get_scheduler, count_parameters

NAMES = {
    "full": "TCN + BiGRU + attention (proposed)",
    "no_attention": "TCN + BiGRU + mean pooling",
    "no_tcn": "BiGRU + attention (no TCN)",
    "no_gru": "TCN + attention (no BiGRU)",
    "gru_baseline": "BiGRU baseline",
    "mlp_baseline": "Mean-pool MLP baseline",
}


def macro_f1(preds: torch.Tensor, targets: torch.Tensor, num_classes: int) -> float:
    f1s = []
    for c in range(num_classes):
        tp = ((preds == c) & (targets == c)).sum().item()
        fp = ((preds == c) & (targets != c)).sum().item()
        fn = ((preds != c) & (targets == c)).sum().item()
        if tp + fn == 0:  # class absent from the test split
            continue
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f1s))


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_one(variant, seed, config, datasets, labels, device, epochs, quiet=True):
    set_seed(seed)
    model = build_classifier(config.model, len(labels), variant).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=config.model.label_smoothing)
    train_loader = make_loader(datasets['train'], config, shuffle=True)
    val_loader = make_loader(datasets['val'], config, shuffle=False)
    test_loader = make_loader(datasets['test'], config, shuffle=False)
    optimizer = get_optimizer(model, config.model)
    scheduler = get_scheduler(optimizer, config.model, epochs)
    scaler = GradScaler('cuda') if config.mixed_precision and device == 'cuda' else None
    stopper = EarlyStopping(patience=config.model.early_stopping_patience, mode='max', verbose=False)

    best, best_state = (-1.0, float('inf')), None
    for epoch in range(epochs):
        train_epoch(model, train_loader, criterion, optimizer, scaler, config, device)
        scheduler.step()
        val = accuracy_metrics(*predict(model, val_loader, device), criterion)
        if (val['top1'], -val['loss']) > (best[0], -best[1]):
            best = (val['top1'], val['loss'])
            best_state = copy.deepcopy(model.state_dict())
        if stopper(val['top1']):
            break
    model.load_state_dict(best_state)
    logits, targets = predict(model, test_loader, device)
    test = accuracy_metrics(logits, targets, criterion)
    return {'top1': test['top1'], 'top5': test['top5'],
            'macro_f1': macro_f1(logits.argmax(1), targets, len(labels)),
            'val_top1': best[0], 'epochs_run': epoch + 1,
            'params': count_parameters(model)['total']}


def pm(values, scale=100.0):
    return f"{np.mean(values) * scale:.2f} $\\pm$ {np.std(values) * scale:.2f}"


def write_tables(results, out_dir):
    rows, lines = [], []
    for variant, runs in results.items():
        if not runs:
            continue
        top1 = [r['top1'] for r in runs.values()]
        top5 = [r['top5'] for r in runs.values()]
        f1 = [r['macro_f1'] for r in runs.values()]
        params = next(iter(runs.values()))['params']
        rows.append((variant, len(runs), top1, top5, f1, params))
    tex = ["\\begin{tabular}{lrccc}", "\\hline",
           "Model & Params & Top-1 (\\%) & Top-5 (\\%) & Macro-F1 (\\%) \\\\", "\\hline"]
    csv = ["model,params,seeds,top1_mean,top1_std,top5_mean,top5_std,macro_f1_mean,macro_f1_std"]
    for variant, n, top1, top5, f1, params in rows:
        tex.append(f"{NAMES[variant]} & {params / 1e3:.0f}K & {pm(top1)} & {pm(top5)} & {pm(f1)} \\\\")
        csv.append(f"{NAMES[variant]},{params},{n},{np.mean(top1)*100:.2f},{np.std(top1)*100:.2f},"
                   f"{np.mean(top5)*100:.2f},{np.std(top5)*100:.2f},{np.mean(f1)*100:.2f},{np.std(f1)*100:.2f}")
    tex += ["\\hline", "\\end{tabular}"]
    with open(os.path.join(out_dir, 'ablation_table.tex'), 'w') as f:
        f.write("\n".join(tex) + "\n")
    with open(os.path.join(out_dir, 'ablation_table.csv'), 'w') as f:
        f.write("\n".join(csv) + "\n")
    print("\n" + "\n".join(csv))


def main(args):
    config = get_config()
    if args.batch_size:
        config.dataset.batch_size = args.batch_size
    if args.num_workers is not None:
        config.dataset.num_workers = args.num_workers
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    dirs = include_dirs(config, args.subset)
    splits = load_splits(dirs['splits'])
    labels = sorted({s['word'] for s in splits['train']})
    datasets = {name: SignDataset(samples, labels, config, dirs['features'], augment=(name == 'train'))
                for name, samples in splits.items()}
    print({k: len(v) for k, v in datasets.items()}, "clips |", device)

    out_json = os.path.join(dirs['output'], 'ablation_results.json')
    results = json.load(open(out_json)) if os.path.exists(out_json) else {}
    epochs = args.epochs or config.model.num_epochs

    for variant in args.variants:
        results.setdefault(variant, {})
        for seed in range(args.seeds):
            if str(seed) in results[variant]:
                print(f"{variant} seed {seed}: cached")
                continue
            r = run_one(variant, seed, config, datasets, labels, device, epochs)
            results[variant][str(seed)] = r
            print(f"{variant:<14} seed {seed}: top-1 {r['top1']:.3f}  top-5 {r['top5']:.3f}  "
                  f"macro-F1 {r['macro_f1']:.3f}  ({r['epochs_run']} epochs, {r['params']:,} params)")
            with open(out_json, 'w') as f:
                json.dump(results, f, indent=1)
    write_tables(results, dirs['output'])
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Classifier ablation with several seeds")
    p.add_argument('--subset', type=int, default=50, choices=[50, 263])
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--variants', nargs='+', default=VARIANTS, choices=VARIANTS)
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--batch_size', type=int, default=None)
    p.add_argument('--num_workers', type=int, default=None)
    p.add_argument('--device', type=str, default=None)
    main(p.parse_args())
