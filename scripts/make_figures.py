"""Paper / project-page figures from the outputs of evaluate.py and trace_pathways.py.

    python scripts/make_figures.py --results results/tcga33 --out figures
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

BLUE, AQUA, VIOLET = "#257de0", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--formats", default="pdf,png")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def save(fig, name):
    for ext in a.formats.split(","):
        fig.savefig(os.path.join(a.out, f"{name}.{ext}"), bbox_inches="tight", dpi=220)
    plt.close(fig)


def box(ax, x, y, w, h, color, title, lines, title_size=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc="white", ec=color, lw=1.4))
    ax.add_patch(FancyBboxPatch((x, y + h - 0.32), w, 0.32, boxstyle="round,pad=0,rounding_size=0.06", fc=color,
                                ec=color, lw=1.4))
    ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="center", color="white", fontsize=title_size,
            weight="bold")
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.62 - i * 0.3, ln, ha="center", va="center", color=INK, fontsize=6.6)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, color=INK2, lw=1.2))


# ------------------------------------------------------------------ workflow
fig, ax = plt.subplots(figsize=(7.0, 1.75))
ax.set_xlim(0, 11.3)
ax.set_ylim(0, 1.9)
ax.axis("off")
box(ax, 0.05, 0.05, 3.45, 1.8, BLUE, "1  Classify",
    ["TCGA RNA-seq, 60,660 genes", "conv. compression + self-attention", "33 cancer types (93.1% test acc.)"])
box(ax, 3.92, 0.05, 3.45, 1.8, AQUA, "2  Attribute",
    ["gradient × input per sample", "averaged per cancer type", "gene-effect score in [0, 1]"])
box(ax, 7.8, 0.05, 3.45, 1.8, VIOLET, "3  Trace",
    ["markers: score > 0.5", "MSigDB CGP enrichment (Fisher)", "BH-FDR + random gene-set control"])
arrow(ax, 3.52, 0.95, 3.9, 0.95)
arrow(ax, 7.39, 0.95, 7.78, 0.95)
save(fig, "fig_workflow")

# ------------------------------------------------------------------ model
fig, ax = plt.subplots(figsize=(7.0, 2.2))
ax.set_xlim(0, 14.6)
ax.set_ylim(0, 4.2)
ax.axis("off")
stages = [
    (0.05, 2.2, "#8a8a8a", "Input", ["expression x", "60,660 genes", "(FPKM)"]),
    (2.6, 2.4, BLUE, "Conv1D ×2", ["kernel k = h", "h channels, ReLU", "dropout, max-pool"]),
    (5.35, 2.15, BLUE, "Projection", ["each channel", "→ d = 512", "= h tokens"]),
    (7.85, 2.75, AQUA, "Self-attention", ["×L pre-norm", "residual blocks", "h heads, LayerNorm"]),
    (10.95, 3.6, VIOLET, "Classifier head", ["flatten h·d → FC", "2×[ReLU, FC] (shared)", "→ 33 logits"]),
]
for x, w, col, t, ls in stages:
    ax.add_patch(FancyBboxPatch((x, 0.5), w, 3.2, boxstyle="round,pad=0,rounding_size=0.12", fc="white", ec=col, lw=1.4))
    ax.text(x + w / 2, 3.3, t, ha="center", va="center", color=INK, fontsize=8.2, weight="bold")
    for i, ln in enumerate(ls):
        ax.text(x + w / 2, 2.5 - i * 0.55, ln, ha="center", va="center", color=INK2, fontsize=6.5)
for (x, w, *_), (nx, *_) in zip(stages[:-1], stages[1:]):
    arrow(ax, x + w + 0.03, 2.1, nx - 0.03, 2.1)
ax.text(7.3, 0.12, "Released model: h = 4 heads/channels, L = 1 layer, d = 512 (4 tokens of width 512 attend to each other)",
        ha="center", va="center", color=INK2, fontsize=6.5)
save(fig, "fig_model")

# ------------------------------------------------------------------ confusion matrix
m = json.load(open(os.path.join(a.results, "metrics.json")))
cm = np.array(m["confusion"], float)
cmn = cm / cm.sum(1, keepdims=True)
names = m["class_names"]
order = np.argsort(names)
cmn = cmn[order][:, order]
names = [names[i] for i in order]
cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cfe2fa", "#7fb0ee", BLUE, "#123f73"])
fig, ax = plt.subplots(figsize=(6.2, 5.6))
im = ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
ax.set_xticks(range(len(names)), names, rotation=90, fontsize=6.5)
ax.set_yticks(range(len(names)), names, fontsize=6.5)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
for i in range(len(names)):
    for j in range(len(names)):
        if cmn[i, j] >= 0.1 and i != j:
            ax.text(j, i, f"{cmn[i, j]:.2f}"[1:], ha="center", va="center", fontsize=4.8, color=INK)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label("fraction of true class", fontsize=7)
cb.outline.set_visible(False)
ax.spines[:].set_visible(False)
save(fig, "fig_confusion")

# larger web version: every cell >= 0.05 labelled, diagonal included
if "png" in a.formats:
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=10)
    ax.set_yticks(range(len(names)), names, fontsize=10)
    ax.set_xlabel("Predicted type", fontsize=12)
    ax.set_ylabel("True type", fontsize=12)
    ax.tick_params(length=0)
    for i in range(len(names)):
        for j in range(len(names)):
            v = cmn[i, j]
            if v >= 0.05 or i == j:
                txt = "1" if v > 0.995 else f"{v:.2f}"[1:]
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.5,
                        color="white" if v > 0.55 else INK, fontweight="bold" if i != j else "normal")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("fraction of true class", fontsize=10)
    cb.outline.set_visible(False)
    ax.spines[:].set_visible(False)
    fig.savefig(os.path.join(a.out, "fig_confusion_web.png"), bbox_inches="tight", dpi=170)
    plt.close(fig)

# ------------------------------------------------------------------ top genes per class
s = json.load(open(os.path.join(a.results, "grad_x_input_class_mean", "summary.json")))
show = ["PRAD", "LIHC", "THCA", "SKCM", "LUAD", "LAML", "HNSC", "GBM"]
fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.6), sharex=True)
for ax, c in zip(axes.flat, show):
    top = [(g, v) for g, v in s["top_genes"][c] if not g.startswith("MT-")][:6][::-1]
    ax.barh(range(len(top)), [v for _, v in top], color=BLUE, height=0.62)
    ax.set_yticks(range(len(top)), [g for g, _ in top], fontsize=7)
    ax.set_title(c, fontsize=8.5, color=INK, weight="bold", loc="left")
    ax.set_xlim(0, 1)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
for ax in axes[1]:
    ax.set_xlabel("gene-effect score")
fig.tight_layout(w_pad=0.6, h_pad=0.8)
save(fig, "fig_top_genes")

# ------------------------------------------------------------------ enrichment
rows = []
with open(os.path.join(a.results, "grad_x_input_class_mean", "enrichment.tsv")) as f:
    next(f)
    for line in f:
        c, gs, ov, sz, p, q = line.rstrip("\n").split("\t")
        if float(q) < 0.05:
            rows.append((c, gs, int(ov), int(sz), float(p), float(q)))
best = {}
for r in rows:
    best.setdefault(r[0], r)
rows = sorted(best.values(), key=lambda r: r[5])[::-1]
fig, ax = plt.subplots(figsize=(7.0, 4.2))
y = np.arange(len(rows))
ax.barh(y, [-np.log10(r[5]) for r in rows], color=VIOLET, height=0.62)
label = [f"{r[0]}  ·  {r[1].replace('_', ' ').lower()[:58]}" for r in rows]
ax.set_yticks(y, label, fontsize=6.6)
ax.axvline(-np.log10(0.05), color=INK2, lw=0.8, ls="--")
ax.text(-np.log10(0.05) + 0.03, -0.9, "q = 0.05", fontsize=6.5, color=INK2, va="center")
for yi, r in zip(y, rows):
    ax.text(-np.log10(r[5]) + 0.03, yi, f"{r[2]}/{r[3]}", va="center", fontsize=6, color=INK2)
ax.set_xlabel("−log10 BH q")
ax.grid(axis="x", color=GRID, lw=0.6)
ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0)
save(fig, "fig_enrichment")

# ------------------------------------------------------------------ design ablation (2 x 2)
# attribution rule (saliency / gradient x input) x aggregation rule (per-sample union / class mean),
# all with the specificity filter, threshold 0.5
variants = [("saliency_sample_union", "saliency", "per-sample union"),
            ("saliency_class_mean", "saliency", "class mean"),
            ("grad_x_input_sample_union", "gradient × input", "per-sample union"),
            ("grad_x_input_class_mean", "gradient × input", "class mean")]
summ = [json.load(open(os.path.join(a.results, k, "summary.json"))) for k, _, _ in variants]
labels = [f"{m}\n{r}" for _, m, r in variants]
cols = ["#b9b9b9", "#b9b9b9", BLUE, BLUE]
y = np.arange(len(variants))[::-1]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.2), sharey=True, gridspec_kw=dict(wspace=0.08))
n = [s_["thresholds"]["0.5"]["markers_unique"] for s_ in summ]
ax1.barh(y, n, color=cols, height=0.55)
ax1.set_xscale("log")
ax1.set_xlim(30, 4e4)
for yi, v in zip(y, n):
    ax1.text(v * 1.12, yi, f"{v:,}", va="center", fontsize=6.5, color=INK)
ax1.set_xlabel("unique marker genes (log scale)")
ax1.set_yticks(y, labels, fontsize=7)
obs = [s_["enrichment"]["q_lt_0_05"] for s_ in summ]
rnd = [s_["enrichment"]["random_q_lt_0_05"]["mean"] for s_ in summ]
ax2.barh(y, obs, height=0.55, color=cols)
for yi, v, r in zip(y, obs, rnd):
    ax2.text(v + 6, yi, f"{v}   (random sets: {r:.2f})", va="center", fontsize=6.5, color=INK)
ax2.set_xlim(0, max(obs) * 1.55)
ax2.set_xlabel("class–gene-set associations, BH q < 0.05")
for ax in (ax1, ax2):
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
save(fig, "fig_attribution_compare")
print("figures ->", a.out)
