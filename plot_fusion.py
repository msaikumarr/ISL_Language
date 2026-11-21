"""
Paper figure for the multimodal fusion: signs (hands) on top, the signer's emotion probabilities
over time (face) below, on one shared time axis.

    python plot_fusion.py --video clip.mp4 [--out figures_fusion] [--sentence local|claude]

From code (e.g. a notebook) with a result of MultimodalTranslator.translate():
    from plot_fusion import plot_fusion;  plot_fusion(result, fps, classes, "fusion.png")
"""
import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
# validated categorical slots 1-7, fixed order (never cycled)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def plot_fusion(result, fps, classes=CLASSES, out="fusion_timeline.png"):
    tl, signs = result["timeline"], result["signs"]
    t = np.array([f["t"] for f in tl])
    P = np.array([f["probs"] if f["probs"] is not None else np.full(len(classes), np.nan) for f in tl])
    no_face = np.isnan(P[:, 0])
    P = np.nan_to_num(P)

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": BASE,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "legend.frameon": False})
    fig, (top, ax) = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True,
                                  gridspec_kw={"height_ratios": [1, 2.6], "hspace": 0.08})
    ax.stackplot(t, P.T, colors=COLORS[:len(classes)], labels=classes, edgecolor="white", linewidth=0.4)
    ax.set_ylim(0, 1)
    ax.set_xlim(t.min(), t.max() if len(t) > 1 else 1)
    ax.set_ylabel("Emotion probability")
    ax.set_xlabel("Time (s)")
    dt = np.median(np.diff(t)) if len(t) > 1 else 0.2
    for ti, nf in zip(t, no_face):  # frames without a detected face: hatched grey
        if nf:
            ax.add_patch(Rectangle((ti - dt / 2, 0), dt, 1, facecolor="#e1e0d9", hatch="////",
                                   edgecolor="white", lw=0, zorder=3))
    ax.legend(ncol=len(classes), loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8, handlelength=1.2)

    top.set_ylim(0, 1)
    top.set_yticks([])
    top.spines["left"].set_visible(False)
    top.spines["bottom"].set_visible(False)
    top.tick_params(axis="x", length=0)
    top.set_title("Sign branch (hands) + face branch (emotion), aligned in time", loc="left",
                  fontsize=10, fontweight="bold")
    for s in signs:
        a, b = s["start"] / fps, s["end"] / fps
        top.add_patch(Rectangle((a, 0.1), b - a, 0.8, facecolor="#f0efec", edgecolor=BASE, lw=0.8))
        e = s.get("emotion")
        label = s["word"] + (f"\n{e['emotion']} {e['confidence']:.0%}" if e else "")
        top.text((a + b) / 2, 0.5, label, ha="center", va="center", fontsize=7.5, color=INK)
        ax.axvline(a, color="white", lw=1.2, zorder=4)
        ax.axvline(b, color="white", lw=1.2, zorder=4)

    if result.get("final"):
        ax.text(0.0, -0.40, "Output: " + result["final"], transform=ax.transAxes, fontsize=9, color=INK2,
                ha="left", va="top")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", out.with_suffix(".png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="figures_fusion")
    ap.add_argument("--subset", type=int, default=50, choices=[50, 263])
    ap.add_argument("--sentence", default="local", choices=["local", "claude"])
    a = ap.parse_args()
    from fusion import MultimodalTranslator, print_result
    tr = MultimodalTranslator(a.subset, a.sentence)
    res = tr.translate(a.video)
    print_result(res, tr.fps)
    plot_fusion(res, tr.fps, tr.emotion.classes, Path(a.out) / (Path(a.video).stem + "_fusion"))
