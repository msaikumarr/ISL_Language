"""Train one (or all) of the three experiments with an identical pipeline.

  python train.py --mode all            # fer2013, ferplus, ferplus_soft
  python train.py --mode ferplus_soft
Train -> Training split; best epoch chosen on PublicTest; PrivateTest evaluated ONCE at the end.
"""
import argparse, json, random, time
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader
import config as C
from data_utils import (load_data, split, class_weights, FERDataset,
                        train_transform, eval_transform)
from models import build_model, param_groups


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def predict_probs(model, loader, device, tta=False):
    model.eval(); out = []
    for x, _ in loader:
        x = x.to(device)
        p = model(x).softmax(1)
        if tta:  # flip test-time augmentation: average original + mirrored
            p = (p + model(torch.flip(x, dims=[3])).softmax(1)) / 2
        out.append(p.cpu())
    return torch.cat(out).numpy()


def metrics(probs, y):
    pred = probs.argmax(1); k = len(C.CLASSES)
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(cm.sum(0), 1); rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return {"accuracy": float((pred == y).mean()), "macro_f1": float(f1.mean()),
            "per_class_f1": dict(zip(C.CLASSES, f1.round(4).tolist())),
            "pred_counts": dict(zip(C.CLASSES, cm.sum(0).tolist())),
            "true_counts": dict(zip(C.CLASSES, cm.sum(1).tolist())),
            "confusion_matrix": cm.tolist()}


def run(mode, args):
    cfg = C.EXPERIMENTS[mode]; seed_all(C.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"   # mixed precision only helps/works well on GPU
    print(f"\n=== {mode}: {cfg['desc']} | device={device} amp={amp} ===")

    px, lb, us = load_data(cfg["labels"])
    (xtr, ytr), (xva, yva), (xte, yte) = (split(px, lb, us, s) for s in ("train", "val", "test"))
    if args.limit:  # quick smoke test
        xtr, ytr = xtr[:args.limit], ytr[:args.limit]
        xva, yva = xva[:args.limit // 4], yva[:args.limit // 4]
        xte, yte = xte[:args.limit // 4], yte[:args.limit // 4]
    print(f"train {len(ytr)} | val {len(yva)} | test {len(yte)}")

    kw = dict(batch_size=C.BATCH_SIZE, num_workers=args.workers, pin_memory=device == "cuda",
              persistent_workers=args.workers > 0)
    tr_dl = DataLoader(FERDataset(xtr, ytr, train_transform()), shuffle=True, drop_last=True, **kw)
    va_dl = DataLoader(FERDataset(xva, yva, eval_transform()), **kw)
    te_dl = DataLoader(FERDataset(xte, yte, eval_transform()), **kw)

    w = class_weights(ytr, cfg["weights"])
    print("class weights:", None if w is None else dict(zip(C.CLASSES, w.numpy().round(2).tolist())))
    model = build_model().to(device)
    crit = nn.CrossEntropyLoss(weight=None if w is None else w.to(device),
                               label_smoothing=C.LABEL_SMOOTHING)
    opt = torch.optim.AdamW(param_groups(model), weight_decay=C.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=amp)

    best_acc, best_ep, hist = -1, 0, []
    C.CKPT_DIR.mkdir(exist_ok=True); ckpt = C.CKPT_DIR / f"{mode}.pt"
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); tot = n = 0
        for x, y in tr_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                loss = crit(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * len(y); n += len(y)
        sched.step()
        val_acc = float((predict_probs(model, va_dl, device).argmax(1) == yva).mean())
        hist.append({"epoch": ep, "train_loss": tot / n, "val_acc": val_acc})
        mark = ""
        if val_acc > best_acc:
            best_acc, best_ep, mark = val_acc, ep, " *best*"
            torch.save({"state_dict": model.state_dict(), "mode": mode, "classes": C.CLASSES,
                        "epoch": ep, "val_acc": val_acc}, ckpt)
        print(f"ep {ep:02d}/{args.epochs} loss {tot/n:.4f} val_acc {val_acc:.4f} ({time.time()-t0:.0f}s){mark}")

    # PrivateTest: touched once, with the best-on-PublicTest weights, using flip TTA
    model.load_state_dict(torch.load(ckpt, map_location=device)["state_dict"])
    test = metrics(predict_probs(model, te_dl, device, tta=True), yte)
    print(f"[{mode}] best val {best_acc:.4f} (ep {best_ep}) | PrivateTest acc {test['accuracy']:.4f} "
          f"macro-F1 {test['macro_f1']:.4f}")
    res = {"mode": mode, "desc": cfg["desc"], "best_epoch": best_ep, "best_val_acc": best_acc,
           "test": test, "history": hist,
           "class_weights": None if w is None else w.tolist(), "n_train": int(len(ytr))}
    C.RESULT_DIR.mkdir(exist_ok=True)
    (C.RESULT_DIR / f"{mode}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["all", *C.EXPERIMENTS])
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="use only N train images (smoke test)")
    a = ap.parse_args()
    for m in (C.EXPERIMENTS if a.mode == "all" else [a.mode]):
        run(m, a)
