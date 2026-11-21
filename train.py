"""
Train the word-sign classifier on INCLUDE (run data/include_dataset.py first),
then evaluate it on the test split.

Usage:
    python train.py --subset 50
    python train.py --subset 50 --epochs 5 --device cpu   # quick check
    python train.py --subset 50 --eval_only               # evaluate the saved best model
"""

import os
import sys
import json
import argparse
from collections import Counter

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config, Config
from data.include_dataset import include_dirs, load_splits
from data.sign_dataset import SignDataset, collate_signs
from models.sign_classifier import SignClassifier
from utils.training_utils import (
    AverageMeter, EarlyStopping, TrainingLogger, save_checkpoint, load_checkpoint,
    get_optimizer, get_scheduler, count_parameters,
)


def make_loader(dataset, config: Config, shuffle: bool):
    return DataLoader(dataset, batch_size=config.dataset.batch_size, shuffle=shuffle,
                      num_workers=config.dataset.num_workers, collate_fn=collate_signs,
                      pin_memory=config.dataset.pin_memory and torch.cuda.is_available())


def train_epoch(model, loader, criterion, optimizer, scaler, config: Config, device: str) -> float:
    model.train()
    loss_meter = AverageMeter()
    use_amp = config.mixed_precision and device == 'cuda'
    for features, lengths, labels in loader:
        features, labels = features.to(device), labels.to(device)
        optimizer.zero_grad()
        with autocast(device_type='cuda' if device == 'cuda' else 'cpu', enabled=use_amp):
            loss = criterion(model(features, lengths), labels)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), config.model.gradient_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.model.gradient_clip_norm)
            optimizer.step()
        loss_meter.update(loss.item(), len(labels))
    return loss_meter.avg


@torch.no_grad()
def predict(model, loader, device: str):
    """Logits and labels for a whole split."""
    model.eval()
    all_logits, all_labels = [], []
    for features, lengths, labels in loader:
        all_logits.append(model(features.to(device), lengths).cpu())
        all_labels.append(labels)
    return torch.cat(all_logits), torch.cat(all_labels)


def accuracy_metrics(logits, labels, criterion) -> dict:
    ranks = (logits.argsort(dim=1, descending=True) == labels[:, None]).float().argmax(dim=1) + 1
    return {
        'loss': criterion(logits, labels).item(),
        'top1': (ranks <= 1).float().mean().item(),
        'top5': (ranks <= 5).float().mean().item(),
    }


def main(args):
    config = get_config()
    if args.epochs:
        config.model.num_epochs = args.epochs
    if args.batch_size:
        config.dataset.batch_size = args.batch_size
    if args.num_workers is not None:
        config.dataset.num_workers = args.num_workers
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')

    dirs = include_dirs(config, args.subset)
    config.paths.checkpoints_dir = dirs['checkpoints']
    config.paths.logs_dir = dirs['logs']
    config.create_directories()

    splits = load_splits(dirs['splits'])
    labels = sorted({s['word'] for s in splits['train']})
    with open(os.path.join(dirs['output'], 'labels.json'), 'w', encoding='utf-8') as f:
        json.dump(labels, f, indent=1)

    datasets = {name: SignDataset(samples, labels, config, dirs['features'], augment=(name == 'train'))
                for name, samples in splits.items()}
    for name, ds in datasets.items():
        print(f"{name}: {len(ds)} clips" + (f" ({ds.missing} without features, skipped)" if ds.missing else ""))
    print(f"{len(labels)} words | device {device} | {config.mediapipe.features_per_frame} features per frame")

    model = SignClassifier(config.model, len(labels)).to(device)
    print(f"Model parameters: {count_parameters(model)['total']:,}")
    criterion = nn.CrossEntropyLoss(label_smoothing=config.model.label_smoothing)
    best_path = os.path.join(dirs['checkpoints'], 'best_classifier.pt')

    if not args.eval_only:
        train_loader = make_loader(datasets['train'], config, shuffle=True)
        val_loader = make_loader(datasets['val'], config, shuffle=False)
        optimizer = get_optimizer(model, config.model)
        scheduler = get_scheduler(optimizer, config.model, config.model.num_epochs)
        scaler = GradScaler('cuda') if config.mixed_precision and device == 'cuda' else None
        early_stopping = EarlyStopping(patience=config.model.early_stopping_patience, mode='max', verbose=False)
        logger = TrainingLogger(dirs['logs'], 'classifier')

        best = (-1.0, float('inf'))  # (val top-1, val loss): higher accuracy, then lower loss
        for epoch in range(config.model.num_epochs):
            train_loss = train_epoch(model, train_loader, criterion, optimizer, scaler, config, device)
            scheduler.step()
            val = accuracy_metrics(*predict(model, val_loader, device), criterion)
            lr = optimizer.param_groups[0]['lr']
            logger.log_epoch(epoch, train_loss, val['loss'], {'loss': train_loss}, val, lr, verbose=False)

            is_best = (val['top1'], -val['loss']) > (best[0], -best[1])
            if is_best:
                best = (val['top1'], val['loss'])
                save_checkpoint(model, optimizer, scheduler, epoch, val, config, 'classifier.pt', is_best=True)
            print(f"epoch {epoch + 1:3d}  train loss {train_loss:.3f}  val loss {val['loss']:.3f}  "
                  f"val top-1 {val['top1']:.3f}  top-5 {val['top5']:.3f}  lr {lr:.1e}" + ("  *best" if is_best else ""))
            if early_stopping(val['top1']):
                print(f"Early stopping: no val accuracy gain for {config.model.early_stopping_patience} epochs")
                break
        print(f"Best val top-1 {best[0]:.3f} (val loss {best[1]:.3f})")

    # Test evaluation with the best model
    load_checkpoint(model, best_path, device=device)
    test_loader = make_loader(datasets['test'], config, shuffle=False)
    logits, targets = predict(model, test_loader, device)
    test = accuracy_metrics(logits, targets, criterion)
    preds = logits.argmax(dim=1)

    per_word = {}
    for i, word in enumerate(labels):
        mask = targets == i
        if mask.any():
            per_word[word] = round((preds[mask] == i).float().mean().item(), 3)
    confusions = Counter((labels[t], labels[p]) for t, p in zip(targets.tolist(), preds.tolist()) if t != p)

    print("\n" + "=" * 60)
    print(f"TEST ({len(targets)} clips, {len(labels)} words): top-1 {test['top1']:.3f}  top-5 {test['top5']:.3f}")
    print("=" * 60)
    worst = sorted(per_word.items(), key=lambda kv: kv[1])[:8]
    print("Hardest words: " + ", ".join(f"{w} {a:.0%}" for w, a in worst))
    print("Most confused (true -> predicted): " +
          ", ".join(f"{t} -> {p} ({n})" for (t, p), n in confusions.most_common(8)))

    results = {'subset': args.subset, 'test': test, 'per_word_accuracy': per_word,
               'confusions': [[t, p, n] for (t, p), n in confusions.most_common()]}
    out_path = os.path.join(dirs['output'], 'evaluation_test.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=1)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate the word-sign classifier")
    parser.add_argument('--subset', type=int, default=50, choices=[50, 263])
    parser.add_argument('--epochs', type=int, default=None, help='Override number of epochs')
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--num_workers', type=int, default=None)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--eval_only', action='store_true', help='Only evaluate the saved best model')
    main(parser.parse_args())
