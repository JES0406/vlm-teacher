"""LinkedIn carousel (4 pages, 1080x1350 px) from the exports and phase-0 results.

    uv run --group viz python scripts/figures.py

Writes results/figures/linkedin_{1..4}.png and linkedin_carousel.pdf. Nothing runs Qwen: every
number comes from exports/A (probe logits, features) and results/.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "figures"
EXP = ROOT / "exports" / (sys.argv[1] if len(sys.argv) > 1 else "A")  # e.g. A_q35moe
CIFAR = ROOT / "data" / "cifar-100-python"

# Reference palette (dataviz skill, light mode): slots 1-3 validate all-pairs for scatter.
SURFACE, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
MUTED = "#d0d0d0"
W, H, DPI = 5.4, 6.75, 200  # 1080 x 1350 px
REPO = "github.com/JES0406/vlm-teacher"
N_PAGES = 4

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
})


def cifar(split: str):
    with open(CIFAR / split, "rb") as f:
        d = pickle.load(f, encoding="latin1")
    with open(CIFAR / "meta", "rb") as f:
        m = pickle.load(f, encoding="latin1")
    imgs = d["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return (imgs, np.array(d["fine_labels"]), np.array(d["coarse_labels"]),
            m["fine_label_names"], m["coarse_label_names"])


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def page(n: int, title: str, subtitle: str):
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    fig.text(0.07, 0.945, title, fontsize=17, fontweight="bold", va="top")
    fig.text(0.07, 0.885, subtitle, fontsize=9.5, color=INK2, va="top", linespacing=1.4)
    fig.text(0.07, 0.03, REPO, fontsize=7.5, color=INK2)
    fig.text(0.93, 0.03, f"{n}/{N_PAGES}", fontsize=7.5, color=INK2, ha="right")
    return fig


def label(name: str) -> str:
    return name.replace("_", " ")


# ----------------------------------------------------------------------------- page 1


def box(ax, x, y, w, h, text, sub=None, face=SURFACE, edge=INK2, ls="-", ink=INK, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.025",
                                fc=face, ec=edge, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2 + (0.022 if sub else 0), text, ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=ink)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.028, sub, ha="center", va="center", fontsize=8,
                color=INK2 if ink == INK else ink)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11,
                                 color=INK2, lw=1.1))


def page1(imgs, y, names, probs, acc, model: str, dim: int):
    fig = page(1, "Can an LLM be used\nas a classifier?", "")
    fig.texts[1].set_text("")
    fig.text(0.07, 0.82, f"{model}, frozen, plus one linear layer, on CIFAR-100",
             fontsize=9.5, color=INK2)
    ax = fig.add_axes([0.0, 0.225, 1.0, 0.575])
    ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.axis("off")

    i = 2  # a seal from the test set
    ax.imshow(imgs[i], extent=(0.07, 0.27, 0.74, 0.94), interpolation="nearest", zorder=3)
    ax.text(0.17, 0.705, "32×32 image", ha="center", fontsize=8, color=INK2)
    arrow(ax, 0.29, 0.84, 0.36, 0.84)
    box(ax, 0.37, 0.76, 0.56, 0.16, model,
        "frozen: nothing inside is trained", face="#f5f5f5", edge=INK2)
    # two halves of the model
    box(ax, 0.07, 0.47, 0.40, 0.16, "Vision encoder", f"→ image features ({dim:,})",
        face=SURFACE, edge=INK2)
    box(ax, 0.53, 0.47, 0.40, 0.16, "Language model", face=SURFACE, edge=MUTED, ls="--",
        ink="#9a9a9a")
    arrow(ax, 0.52, 0.76, 0.30, 0.635)
    arrow(ax, 0.27, 0.47, 0.27, 0.385)
    box(ax, 0.07, 0.22, 0.86, 0.16, f"Linear layer  {dim:,} → 100", "the only part trained: "
        f"~{round((dim * 100 + 100) / 1e3, -1):.0f}K parameters, ~1 minute", face="#eaf2fc", edge=S1, lw=1.6)
    arrow(ax, 0.50, 0.22, 0.50, 0.15)
    # output: top-3 probabilities as thin bars
    top = np.argsort(-probs[i])[:3]
    for r, c in enumerate(top):
        yy = 0.105 - r * 0.045
        ax.text(0.30, yy, label(names[c]), ha="right", va="center", fontsize=8.5,
                fontweight="bold" if c == y[i] else "normal")
        ax.add_patch(FancyBboxPatch((0.32, yy - 0.012), 0.5 * probs[i, c], 0.024,
                                    boxstyle="round,pad=0,rounding_size=0.006",
                                    fc=S1 if c == y[i] else MUTED, ec="none"))
        ax.text(0.33 + 0.5 * probs[i, c], yy, f"{probs[i, c]:.0%}", va="center",
                fontsize=8, color=INK2)

    fig.text(0.07, 0.115, f"{acc['top1']:.1f}%", fontsize=30, fontweight="bold", color=INK)
    fig.text(0.07, 0.085, "top-1 accuracy", fontsize=8.5, color=INK2)
    fig.text(0.47, 0.115, f"{acc['top5']:.1f}%", fontsize=30, fontweight="bold", color=INK)
    fig.text(0.47, 0.085, "top-5 accuracy", fontsize=8.5, color=INK2)
    fig.text(0.07, 0.06, "CIFAR-100 test set, 10,000 images, 100 classes", fontsize=7.5,
             color=INK2)
    return fig


# ----------------------------------------------------------------------------- page 2


def pick_examples(y, probs, n=12, seed=3):
    """Confident correct answers, one per class, in varied classes."""
    pred = probs.argmax(1)
    rng = np.random.default_rng(seed)
    chosen, seen = [], set()
    for i in rng.permutation(len(y)):
        if pred[i] == y[i] and probs[i, y[i]] > 0.8 and y[i] not in seen:
            chosen.append(i), seen.add(y[i])
        if len(chosen) == n:
            break
    return chosen


def page2(imgs, y, names, probs):
    fig = page(2, "What it sees", "Real CIFAR-100 test images (32×32 pixels) and the model's "
               "answer.")
    idx = pick_examples(y, probs)
    side = 0.19
    for k, i in enumerate(idx):
        r, c = divmod(k, 4)
        x0, y0 = 0.07 + c * 0.2233, 0.655 - r * 0.245
        ax = fig.add_axes([x0, y0, side, side * W / H])
        ax.imshow(imgs[i], interpolation="nearest")
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        p_ = probs[i, y[i]]
        fig.text(x0, y0 - 0.022, label(names[y[i]]), fontsize=8.5, fontweight="bold")
        fig.text(x0, y0 - 0.043, f"{p_:.0%} confident", fontsize=7.5, color=INK2)
    return fig


# ----------------------------------------------------------------------------- page 3


def full_probe_top1(variant: str, tag: str | None) -> float:
    """Test top-1 of the full-data probe, mean over seeds 0-2."""
    run = variant + (f"_{tag}" if tag else "")
    runs = [json.loads((ROOT / "cache" / run / "probe_metrics.json").read_text())]
    runs += [json.loads((ROOT / "results" / "probe_seeds" / f"{run}_seed{k}.json").read_text())
             for k in (1, 2)]
    return float(np.mean([r["accuracy"]["test_orig"]["top1"] for r in runs]))


def page3():
    rows = [("Qwen3.5-27B", None), ("Qwen3.5-35B-A3B", "q35moe"), ("Qwen4-35B-A3B", "q4")]
    vals = [(name, full_probe_top1("A", tag), full_probe_top1("B", tag)) for name, tag in rows]
    fig = page(3, "The LLM adds nothing", "Top-1 accuracy of a linear layer on each model's "
               "features.\nThe vision encoder alone beats the full model in all three,\nand the newest model (Qwen4) is not the best.")
    ax = fig.add_axes([0.30, 0.30, 0.62, 0.42])
    ys = np.arange(len(vals))[::-1]
    for yy, (name, enc, full) in zip(ys, vals):
        ax.plot([full, enc], [yy, yy], color=GRID, lw=2, zorder=1)
        ax.scatter([enc], [yy], s=55, color=S1, zorder=3, edgecolor=SURFACE, lw=2)
        ax.scatter([full], [yy], s=55, color=S2, zorder=3, edgecolor=SURFACE, lw=2)
        lo, hi = sorted([(enc, "enc"), (full, "full")])
        ax.text(lo[0] - 0.35, yy, f"{lo[0]:.1f}", ha="right", va="center", fontsize=8, color=INK)
        ax.text(hi[0] + 0.35, yy, f"{hi[0]:.1f}", ha="left", va="center", fontsize=8, color=INK)
        ax.text(-0.04, yy, name, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=9, fontweight="bold")
    lo_x = np.floor(min(min(v[1:]) for v in vals) - 2)
    hi_x = np.ceil(max(max(v[1:]) for v in vals) + 1.5)
    ax.set_xlim(lo_x, hi_x), ax.set_ylim(-0.6, len(vals) - 0.4)
    ax.set_yticks([])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(axis="x", color=GRID, lw=0.6), ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    # legend: direct, above the plot
    fig.text(0.30, 0.745, "●", color=S1, fontsize=11, va="center")
    fig.text(0.335, 0.745, "vision encoder only", fontsize=8.5, va="center")
    fig.text(0.62, 0.745, "●", color=S2, fontsize=11, va="center")
    fig.text(0.655, 0.745, "full model (LLM)", fontsize=8.5, va="center")
    fig.text(0.07, 0.17, "Linear layer trained on all 50,000 CIFAR-100 training images and\n"
             "tested on the 10,000 test images; mean of 3 seeds. Same recipe for\n"
             "every model.", fontsize=7.5, color=INK2, linespacing=1.5)
    return fig


# ----------------------------------------------------------------------------- page 4


def page4(y_coarse, coarse_names):
    import umap

    feats = np.load(EXP / "features_pair2_test_orig.npy").astype(np.float32)
    feats = (feats - feats.mean(0)) / (feats.std(0) + 1e-6)
    from sklearn.decomposition import PCA

    z = PCA(50, random_state=0).fit_transform(feats)
    emb = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=0).fit_transform(z)
    hi = ["aquatic_mammals", "flowers", "vehicles_1"]
    fig = page(4, "Classes become clouds", "Qwen's features for the 10,000 test images, "
               "squeezed to 2D (UMAP).\nEach dot is an image; three groups of classes "
               "highlighted.")
    ax = fig.add_axes([0.07, 0.17, 0.86, 0.62])
    ax.scatter(emb[:, 0], emb[:, 1], s=1.2, color=MUTED, lw=0, rasterized=True)
    for name, col in zip(hi, (S1, S2, S3)):
        m = y_coarse == coarse_names.index(name)
        ax.scatter(emb[m, 0], emb[m, 1], s=3, color=col, lw=0, rasterized=True)
        cx, cy = np.median(emb[m], 0)
        ax.annotate(label(name).replace(" 1", "").capitalize(), (cx, cy), fontsize=9,
                    fontweight="bold", ha="center", va="center", color=INK,
                    bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec=col, lw=1.2))
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(0.07, 0.10, "Coming soon: Distilling the topology of the LLM\n"
             "into 1M parameters.", fontsize=10, fontweight="bold", linespacing=1.4)
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    imgs, y, yc, names, coarse = cifar("test")
    assert (y == np.load(EXP / "labels_test.npy")).all()
    probs = softmax(np.load(EXP / "logits_test_orig.npy"))
    meta = json.loads((EXP / "meta.json").read_text())
    run = EXP.name  # headline = mean over the 3 probe seeds, as in the post
    runs = [json.loads((ROOT / "results" / f"probe_{run}_seed0.json").read_text())]
    runs += [json.loads((ROOT / "results" / "probe_seeds" / f"{run}_seed{k}.json").read_text())
             for k in (1, 2)]
    acc = {k: float(np.mean([r["accuracy"]["test_orig"][k] for r in runs])) for k in ("top1", "top5")}
    model = meta["checkpoint"].split("/")[-1].replace("-FP8", "")
    dim = meta["layer_pairs"][-1]["dim"]
    figs = [page1(imgs, y, names, probs, acc, model, dim), page2(imgs, y, names, probs), page3(),
            page4(yc, coarse)]
    with PdfPages(OUT / "linkedin_carousel.pdf") as pdf:
        for n, fig in enumerate(figs, 1):
            fig.savefig(OUT / f"linkedin_{n}.png", dpi=DPI)
            pdf.savefig(fig)
    print("wrote", OUT, file=sys.stderr)


if __name__ == "__main__":
    main()
