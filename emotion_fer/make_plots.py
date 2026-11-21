"""
Paper-ready figures and tables for the emotion experiments (run after train.py).

  python make_plots.py                      # reads results/*.json, writes figures/
  python make_plots.py --results R --out F  # other folders

Figures (each as .png @300 dpi and vector .pdf):
  fig1_class_distribution   class balance of the training sets (FER2013 vs FER+)
  fig2_class_weights        full vs softened class weights (log scale)
  fig3_training_curves      training loss and PublicTest accuracy per epoch, best epoch marked
  fig4_metric_comparison    best val acc / PrivateTest acc / macro-F1 per model
  fig5_per_class_f1         PrivateTest F1 per emotion per model
  fig6_confusion_matrices   row-normalised confusion matrices (PrivateTest, flip TTA)
  fig7_prediction_bias      predicted / true count per class (>1 = over-predicted, e.g. Disgust)
Tables: table_main.csv/.tex, table_per_class_f1.csv/.tex
Colours: validated colour-blind-safe categorical palette + hatch textures, so grayscale prints still work.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import config as C

MODELS = list(C.EXPERIMENTS)
LABEL = {"fer2013": "FER2013 labels", "ferplus": "FER+ (full weights)", "ferplus_soft": "FER+ (soft weights)"}
COLOR = {"fer2013": "#2a78d6", "ferplus": "#eb6834", "ferplus_soft": "#1baf7a"}
HATCH = {"fer2013": "", "ferplus": "////", "ferplus_soft": "...."}
INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SHORT = ["Ang", "Dis", "Fea", "Hap", "Sad", "Sur", "Neu"]
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#f7fafe", "#9ec5f4", "#2a78d6", "#0d366b"])


def style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
        "axes.edgecolor": BASE, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "legend.frameon": False, "legend.fontsize": 8,
        "hatch.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def hgrid(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", out / f"{name}.png")


def grouped_bars(ax, cats, series, fmt=None, label_size=7, label_min=None):
    """series: {model: values}. One colour+hatch per model, 2 px white gap between bars."""
    n = len(series)
    width = 0.82 / n
    x0 = np.arange(len(cats))
    for i, (m, vals) in enumerate(series.items()):
        x = x0 + (i - (n - 1) / 2) * width
        bars = ax.bar(x, vals, width * 0.94, color=COLOR[m], hatch=HATCH[m], edgecolor="white",
                      linewidth=0, label=LABEL[m], zorder=2)
        if fmt:
            for b, v in zip(bars, vals):
                if label_min is None or v >= label_min:
                    ax.annotate(fmt(v), (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 2),
                                textcoords="offset points", ha="center", va="bottom",
                                fontsize=label_size, color=INK2)
    ax.set_xticks(x0, cats)
    hgrid(ax)


# --------------------------------------------------------------------------- figures
def fig_class_distribution(out):
    import data_utils as D
    series, order = {}, []
    for src, name in (("fer2013", "fer2013"), ("ferplus", "ferplus")):
        try:
            px, lb, us = D.load_data(src)
        except Exception as e:  # fer2013.csv not available locally
            print(f"  (class distribution: skipping {src}: {type(e).__name__})")
            continue
        y = lb[us == "Training"]
        series[name] = np.bincount(y, minlength=len(C.CLASSES)) / len(y) * 100
        order.append((name, len(y)))
    if not series:
        return
    fig, ax = plt.subplots(figsize=(7, 3))
    grouped_bars(ax, C.CLASSES, series, fmt=lambda v: f"{v:.1f}", label_size=7)
    ax.set_ylabel("Share of training set (%)")
    ax.set_title("Class distribution of the training split")
    ax.legend(title=None, ncol=2, loc="upper left")
    ax.text(1, 1.02, "  ".join(f"{LABEL[m].split(' ')[0]}: n={n:,}" for m, n in order), transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.5, color=MUTED)
    save(fig, out, "fig1_class_distribution")


def fig_class_weights(R, out):
    series = {m: R[m]["class_weights"] for m in ("ferplus", "ferplus_soft")
              if m in R and R[m].get("class_weights")}
    if not series:
        return
    fig, ax = plt.subplots(figsize=(7, 3))
    grouped_bars(ax, C.CLASSES, series, fmt=lambda v: f"{v:.2f}", label_size=7)
    ax.set_yscale("log")
    ax.axhline(1, color=MUTED, lw=0.8, ls="--", zorder=1)
    ax.set_ylabel("Loss weight (log scale)")
    ax.set_title("Class weights: full inverse frequency vs softened (sqrt, clipped 0.5-3)")
    ax.legend(loc="upper right")
    save(fig, out, "fig2_class_weights")


def fig_training_curves(R, out):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3))
    for m, r in R.items():
        h = r["history"]
        ep = [e["epoch"] for e in h]
        ax[0].plot(ep, [e["train_loss"] for e in h], color=COLOR[m], lw=1.8, label=LABEL[m])
        acc = [e["val_acc"] * 100 for e in h]
        ax[1].plot(ep, acc, color=COLOR[m], lw=1.8, label=LABEL[m])
        b = r["best_epoch"]
        ax[1].plot([b], [acc[b - 1]], "o", ms=7, color=COLOR[m], mec="white", mew=1.5, zorder=5)
    ax[0].set_title("Training loss")
    ax[0].set_ylabel("Cross-entropy (class-weighted for FER+ runs;\nnot comparable across runs)", fontsize=8)
    ax[1].set_title("PublicTest accuracy (best epoch marked)")
    ax[1].set_ylabel("Accuracy (%)")
    for a in ax:
        a.set_xlabel("Epoch")
        hgrid(a)
    ax[1].legend(loc="lower right")
    fig.tight_layout()
    save(fig, out, "fig3_training_curves")


def fig_metric_comparison(R, out):
    cats = ["Best PublicTest\naccuracy", "PrivateTest\naccuracy", "PrivateTest\nmacro-F1"]
    series = {m: [r["best_val_acc"] * 100, r["test"]["accuracy"] * 100, r["test"]["macro_f1"] * 100]
              for m, r in R.items()}
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    grouped_bars(ax, cats, series, fmt=lambda v: f"{v:.1f}", label_size=7.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Score (%)")
    ax.set_title("Model comparison")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.text(0.5, -0.30, "FER2013 and FER+ are scored on different labels: not directly comparable",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color=MUTED)
    save(fig, out, "fig4_metric_comparison")


def fig_per_class_f1(R, out):
    series = {m: [r["test"]["per_class_f1"][c] * 100 for c in C.CLASSES] for m, r in R.items()}
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    grouped_bars(ax, C.CLASSES, series, fmt=lambda v: f"{v:.0f}", label_size=6.5)
    ax.set_ylim(0, 105)
    ax.set_ylabel("F1 (%)")
    ax.set_title("Per-class F1 on PrivateTest")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    save(fig, out, "fig5_per_class_f1")


def fig_confusion(R, out):
    n = len(R)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.6), squeeze=False)
    for ax, (m, r) in zip(axes[0], R.items()):
        cm = np.array(r["test"]["confusion_matrix"], dtype=float)
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        im = ax.imshow(norm, cmap=SEQ, vmin=0, vmax=1)
        for i in range(norm.shape[0]):
            for j in range(norm.shape[1]):
                v = norm[i, j]
                ax.text(j, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.5 else INK)
        ax.set_xticks(range(len(SHORT)), SHORT)
        ax.set_yticks(range(len(SHORT)), SHORT)
        ax.set_xlabel("Predicted")
        ax.set_title(f"{LABEL[m]}\nacc {r['test']['accuracy'] * 100:.1f}%", fontsize=9)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0][0].set_ylabel("True")
    fig.colorbar(im, ax=axes[0].tolist(), fraction=0.02, pad=0.02, label="Row-normalised (%)",
                 format=lambda v, _: f"{v * 100:.0f}")
    save(fig, out, "fig6_confusion_matrices")


def fig_prediction_bias(R, out):
    series = {}
    for m, r in R.items():
        t, p = r["test"]["true_counts"], r["test"]["pred_counts"]
        series[m] = [p[c] / max(t[c], 1) for c in C.CLASSES]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    grouped_bars(ax, C.CLASSES, series, fmt=lambda v: f"{v:.1f}", label_size=6.5, label_min=1.5)
    ax.axhline(1, color=INK2, lw=0.9, ls="--", zorder=3)
    ax.text(len(C.CLASSES) - 0.45, 1, " ideal = 1", va="bottom", ha="right", fontsize=7, color=INK2)
    ax.set_ylabel("Predicted count / true count")
    ax.set_title("Prediction bias on PrivateTest (above 1 = over-predicted)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    save(fig, out, "fig7_prediction_bias")


# --------------------------------------------------------------------------- tables
def write_tables(R, out):
    rows = [[LABEL[m], f"{r['best_val_acc'] * 100:.2f}", f"{r['test']['accuracy'] * 100:.2f}",
             f"{r['test']['macro_f1'] * 100:.2f}", r["best_epoch"]] for m, r in R.items()]
    head = ["Model", "Best PublicTest acc (%)", "PrivateTest acc (%)", "PrivateTest macro-F1 (%)", "Best epoch"]
    pc_head = ["Model"] + C.CLASSES
    pc = [[LABEL[m]] + [f"{r['test']['per_class_f1'][c] * 100:.1f}" for c in C.CLASSES] for m, r in R.items()]
    for name, h, body in (("table_main", head, rows), ("table_per_class_f1", pc_head, pc)):
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(h); w.writerows(body)
        cols = "l" + "r" * (len(h) - 1)
        tex = [r"\begin{tabular}{" + cols + "}", r"\toprule", " & ".join(h) + r" \\", r"\midrule"]
        tex += [" & ".join(str(c).replace("%", r"\%").replace("+", "+") for c in row) + r" \\" for row in body]
        tex += [r"\bottomrule", r"\end{tabular}"]
        (out / f"{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
        print("saved", out / f"{name}.csv", "+ .tex")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(C.RESULT_DIR))
    ap.add_argument("--out", default=str(C.ROOT / "figures"))
    a = ap.parse_args()
    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R = {m: json.loads((res / f"{m}.json").read_text()) for m in MODELS if (res / f"{m}.json").exists()}
    if not R:
        raise SystemExit(f"No results in {res}: run train.py first.")
    style()
    fig_class_distribution(out)
    fig_class_weights(R, out)
    fig_training_curves(R, out)
    fig_metric_comparison(R, out)
    fig_per_class_f1(R, out)
    fig_confusion(R, out)
    fig_prediction_bias(R, out)
    write_tables(R, out)
    print(f"\nAll figures in {out}")


if __name__ == "__main__":
    main()
