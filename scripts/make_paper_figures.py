"""Additional paper figures: data, per-class performance, model-size grid, attribution example,
t-SNE, marker discrimination, focused confusions and the per-type evidence summary.

    python scripts/make_paper_figures.py --results results --out figures

Expects results/tcga33 (and optionally results/tcga34) produced by evaluate.py,
trace_pathways.py and paper_analyses.py, and results/grid/*.json from evaluate.py.
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BLUE, AQUA, VIOLET, GREY = "#257de0", "#00b894", "#6a4ce2", "#9a9a9a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
CMAP = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cfe2fa", "#7fb0ee", BLUE, "#123f73"])

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True, help="folder holding tcga33/, tcga34/ and grid/")
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
R33, R34 = os.path.join(a.results, "tcga33"), os.path.join(a.results, "tcga34")
HAS34 = os.path.exists(os.path.join(R34, "analyses", "analyses.json"))


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"{name}.{ext}"), bbox_inches="tight", dpi=220)
    plt.close(fig)


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def load(path):
    return json.load(open(path))


# ------------------------------------------------------------------ class distribution
an = load(os.path.join(R34 if HAS34 else R33, "analyses", "analyses.json"))
names = an["class_names"]
tot = np.sum([an["class_counts"][s] for s in ("train", "val", "test")], 0)
order = np.argsort(-tot)
fig, ax = plt.subplots(figsize=(7.0, 2.3))
x = np.arange(len(names))
bottom = np.zeros(len(names))
for s, col in zip(("train", "val", "test"), (BLUE, "#7fb0ee", AQUA)):
    v = np.array(an["class_counts"][s])[order]
    ax.bar(x, v, bottom=bottom, color=col, width=0.72, label=s, edgecolor="white", linewidth=0.4)
    bottom += v
for xi, t in zip(x, tot[order]):
    ax.text(xi, t + 12, str(t), ha="center", va="bottom", fontsize=5.2, color=INK2, rotation=90)
ax.set_xticks(x, [names[i] for i in order], rotation=90, fontsize=6.5)
for lbl in ax.get_xticklabels():
    if lbl.get_text() == "NORMAL":
        lbl.set_weight("bold")
ax.set_ylabel("samples")
ax.set_ylim(0, tot.max() * 1.16)
ax.set_xlim(-0.7, len(names) - 0.3)
ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper right")
grid(ax, "y")
save(fig, "fig_class_distribution")


# ------------------------------------------------------------------ confusion (large) + per-class
def per_class(m):
    cm = np.array(m["confusion"], float)
    tp = np.diag(cm)
    prec = tp / np.maximum(cm.sum(0), 1)
    rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return cm, prec, rec, f1


def confusion_fig(m, name, size):
    cm, *_ = per_class(m)
    labels = m["class_names"]
    o = np.argsort(labels)
    cmn = (cm / cm.sum(1, keepdims=True))[o][:, o]
    lab = [labels[i] for i in o]
    fig, ax = plt.subplots(figsize=(size, size * 0.9))
    im = ax.imshow(cmn, cmap=CMAP, vmin=0, vmax=1)
    ax.set_xticks(range(len(lab)), lab, rotation=90, fontsize=6.8)
    ax.set_yticks(range(len(lab)), lab, fontsize=6.8)
    ax.tick_params(length=0)
    ax.set_xlabel("predicted type")
    ax.set_ylabel("true type")
    for i in range(len(lab)):
        for j in range(len(lab)):
            v = cmn[i, j]
            if v >= 0.05 or i == j:
                ax.text(j, i, "1" if v > 0.995 else f"{v:.2f}"[1:], ha="center", va="center", fontsize=4.9,
                        color="white" if v > 0.55 else INK, fontweight="bold" if i != j else "normal")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("fraction of true class", fontsize=7)
    cb.outline.set_visible(False)
    ax.spines[:].set_visible(False)
    save(fig, name)


def per_class_fig(m, name):
    cm, prec, rec, f1 = per_class(m)
    labels = np.array(m["class_names"])
    o = np.argsort(f1)
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    x = np.arange(len(labels))
    ax.bar(x - 0.2, prec[o], width=0.38, color=BLUE, label="precision")
    ax.bar(x + 0.2, rec[o], width=0.38, color=AQUA, label="recall")
    ax.plot(x, f1[o], "o", ms=3, color=INK, label="F1")
    ax.set_xticks(x, labels[o], rotation=90, fontsize=6.5)
    ax.set_ylim(0, 1.05)
    ax.axhline(0.9, color=INK2, lw=0.6, ls="--")
    ax.set_xlim(-0.7, len(labels) - 0.3)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="lower right")
    grid(ax, "y")
    save(fig, name)


m33 = load(os.path.join(R33, "metrics.json"))
confusion_fig(m33, "fig_confusion", 7.0)
per_class_fig(m33, "fig_per_class")
if HAS34:
    m34 = load(os.path.join(R34, "metrics.json"))
    confusion_fig(m34, "fig_confusion_normal", 7.0)
    per_class_fig(m34, "fig_per_class_normal")

    # focused confusions (counts) for the tissue groups with most errors
    cm, *_ = per_class(m34)
    labels = m34["class_names"]
    groups = [("colorectal", ["COAD", "READ", "NORMAL"]), ("uterine", ["UCEC", "UCS", "NORMAL"]),
              ("upper GI", ["ESCA", "STAD", "NORMAL"]), ("lung / head & neck", ["LUAD", "LUSC", "HNSC"])]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.95))
    for ax, (title, g) in zip(axes, groups):
        idx = [labels.index(c) for c in g]
        sub = cm[np.ix_(idx, idx)]
        rown = sub / cm[idx].sum(1, keepdims=True)
        ax.imshow(rown, cmap=CMAP, vmin=0, vmax=1)
        for i in range(len(g)):
            for j in range(len(g)):
                ax.text(j, i, int(sub[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if rown[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(g)), g, fontsize=6.3, rotation=45)
        ax.set_yticks(range(len(g)), g, fontsize=6.3)
        ax.tick_params(length=0)
        ax.set_title(title, fontsize=7.5, color=INK)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("true", fontsize=7)
    fig.text(0.5, -0.02, "predicted", ha="center", fontsize=7)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_confusion_focus")

# ------------------------------------------------------------------ model-size grid
CFG = {"saved_model1": (512, 4, 1), "saved_model2": (512, 4, 4), "saved_model3": (512, 8, 1),
       "saved_model4": (512, 8, 4), "saved_model5": (1024, 4, 1), "saveed_model": (1024, 4, 1)}


def n_params(d, h, L, C=33, G=60660):
    proj = (G - 2 * (h - 1) - 9) * d + d
    conv = (1 * h * h + h) + (h * h * h + h)
    enc = L * (4 * (d * d + d) + 2 * d) + 2 * d
    head = (h * d * d + d) + (d * d + d) + (d * C + C)
    return proj + conv + enc + head


rows = []
for f in sorted(glob.glob(os.path.join(a.results, "grid", "*.json"))):
    base = os.path.basename(f)[:-5]
    run, recipe, ck = base.split("_", 2)
    d, h, L = CFG[ck]
    m = load(f)
    rows.append(dict(dataset="33 types" if run == "run1" else "33 types + normal", recipe=recipe, d=d, h=h, L=L,
                     acc=m["accuracy"], mcc=m["mcc"], f1=m["f1_weighted"], prec=m["precision_weighted"],
                     rec=m["recall_weighted"], auc=m.get("auc_ovr_macro"), params=n_params(d, h, L)))
json.dump(rows, open(os.path.join(a.results, "grid_summary.json"), "w"), indent=1)
order_cfg = [(512, 4, 1), (512, 8, 1), (512, 4, 4), (512, 8, 4), (1024, 4, 1)]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.1), sharey=True)
for ax, ds_name in zip(axes, ("33 types", "33 types + normal")):
    for recipe, col, mk, lab in (("default", BLUE, "o", "class-balanced"), ("allconsid", VIOLET, "^", "label smoothing")):
        ys, xs = [], []
        for k, cfg in enumerate(order_cfg):
            r = [r for r in rows if r["dataset"] == ds_name and r["recipe"] == recipe and (r["d"], r["h"], r["L"]) == cfg]
            if r:
                ys.append(k)
                xs.append(r[0]["acc"])
        ax.plot(xs, ys, mk, color=col, ms=5.5, label=lab, mec="white", mew=0.6)
    ax.set_yticks(range(len(order_cfg)), [f"d={d}, {h} heads, {L} layer{'s' if L > 1 else ''}" for d, h, L in order_cfg],
                  fontsize=6.8)
    ax.set_title(ds_name, fontsize=8, color=INK, loc="left")
    ax.set_xlabel("test accuracy")
    ax.set_xlim(0.912, 0.946)
    ax.invert_yaxis()
    grid(ax)
    ax.tick_params(axis="y", length=0)
axes[0].plot([0.9307], [0], "o", ms=10, mfc="none", mec=INK, mew=0.9)
axes[0].annotate("released model", (0.9307, 0), (0.9195, 0.35), fontsize=6.3, color=INK, ha="center",
                 arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=6.8, ncol=2, loc="upper center", bbox_to_anchor=(0.6, 1.06))
fig.tight_layout(w_pad=1.0)
save(fig, "fig_grid")

# ------------------------------------------------------------------ attribution example
an33 = load(os.path.join(R33, "analyses", "analyses.json"))
arr = np.load(os.path.join(R33, "analyses", "analyses.npz"))
c = "GBM"
expr, sal, gxi = arr[f"ex_{c}_expr"], arr[f"ex_{c}_sal"], arr[f"ex_{c}_gxi"]
g = np.arange(len(expr))
fig, axes = plt.subplots(3, 1, figsize=(7.0, 3.6), sharex=True)
axes[0].plot(g, np.log1p(expr), color=INK2, lw=0.35)
axes[0].set_ylabel("log(1+FPKM)", fontsize=7)
axes[1].plot(g, sal, color=GREY, lw=0.35)
axes[1].set_ylabel("saliency", fontsize=7)
axes[2].plot(g, gxi, color=BLUE, lw=0.5)
axes[2].set_ylabel("gradient × input", fontsize=7)
genes_top = an33["examples"][c]["top_gxi"]
for ax, title in zip(axes, ("(a) expression of one GBM test sample", "(b) plain saliency |∂z/∂x|, max-normalised",
                            "(c) gradient × input |x·∂z/∂x|, max-normalised")):
    ax.set_title(title, fontsize=7.5, color=INK, loc="left")
    grid(ax, "y")
top_idx = np.argsort(-gxi)[:4]
for (name, val), i in zip(genes_top[:4], top_idx):
    axes[2].annotate(name, (i, gxi[i]), (i + 1500, gxi[i] - 0.05), fontsize=6.3, color=INK,
                     arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
axes[2].set_xlabel("gene index (60,660 genes, fixed order)")
axes[2].set_xlim(0, len(expr))
fig.tight_layout(h_pad=0.5)
save(fig, "fig_attribution_example")

# ------------------------------------------------------------------ t-SNE
labels = arr["tsne_labels"]
cls = an33["class_names"]
pal = plt.get_cmap("tab20").colors + plt.get_cmap("tab20b").colors
panels = [("all", "all genes"), ("0.5", "markers, score > 0.5"), ("0.7", "markers, score > 0.7"),
          ("0.9", "markers, score > 0.9")]
fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.0))
for ax, (key, title) in zip(axes, panels):
    e = arr[f"tsne_{key}"]
    for k in range(len(cls)):
        s = labels == k
        ax.scatter(e[s, 0], e[s, 1], s=1.2, color=pal[k % len(pal)], lw=0, rasterized=True)
    for k in range(len(cls)):
        s = labels == k
        if s.sum() >= 25:
            cx, cy = np.median(e[s], 0)
            ax.text(cx, cy, cls[k], fontsize=4.2, ha="center", va="center", color=INK, alpha=0.85)
    info = an33["tsne"][key]
    ax.set_title(f"{title}\n{info['n_genes']:,} genes · silhouette {info['silhouette']:.2f}", fontsize=6.3, color=INK)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
fig.tight_layout(w_pad=0.3)
save(fig, "fig_tsne")

# ------------------------------------------------------------------ marker discrimination
disc = an33["discrimination"]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.1), gridspec_kw=dict(width_ratios=[1, 1.6]))
bins = np.linspace(0, 6, 49)
axes[0].hist(np.clip(arr["disc_other_sample"], 0, 6), bins=bins, density=True, color=GREY, alpha=0.8,
             label="other genes")
axes[0].hist(np.clip(arr["disc_markers"], 0, 6), bins=bins, density=True, color=BLUE, alpha=0.85, label="markers")
axes[0].set_xlabel("|Cohen's d|, own type vs. rest")
axes[0].set_ylabel("density")
axes[0].legend(frameon=False, fontsize=6.5)
axes[0].set_title(f"pooled: median {disc['pooled']['median_abs_d_markers']:.2f} vs "
                  f"{disc['pooled']['median_abs_d_other']:.2f}", fontsize=7, color=INK, loc="left")
pc = disc["per_class"]
ks = sorted(pc, key=lambda k: pc[k]["p"])
y = np.arange(len(ks))
axes[1].scatter([-np.log10(pc[k]["p"]) for k in ks], y, s=[8 + 3 * pc[k]["n_markers"] for k in ks], color=BLUE)
axes[1].axvline(-np.log10(0.05), color=INK2, lw=0.6, ls="--")
axes[1].set_yticks(y, ks, fontsize=5.6)
axes[1].invert_yaxis()
axes[1].set_xlabel("−log10 p (markers vs. other genes, one-sided)")
axes[1].tick_params(axis="y", length=0)
grid(axes[1])
fig.tight_layout(w_pad=1.0)
save(fig, "fig_discrimination")

# ------------------------------------------------------------------ per-type evidence summary
summ = load(os.path.join(R33, "grad_x_input_class_mean", "summary.json"))
mk = load(os.path.join(R33, "grad_x_input_class_mean", "markers_0.5.json"))
enr = {}
with open(os.path.join(R33, "grad_x_input_class_mean", "enrichment.tsv")) as f:
    next(f)
    for line in f:
        cc, _, _, _, p, q = line.rstrip("\n").split("\t")
        enr.setdefault(cc, [0, 0])
        enr[cc][0] += float(p) < 1e-3
        enr[cc][1] += float(q) < 0.05
known = summ["thresholds"]["0.5"]["known_per_class"]
_, _, _, f1 = per_class(m33)
types = sorted(cls)
cols = [("test F1", [f1[cls.index(t)] for t in types], "{:.2f}"),
        ("markers", [len(mk.get(t, [])) for t in types], "{:d}"),
        ("known genes", [len(known.get(t, [])) for t in types], "{:d}"),
        ("CGP p<0.001", [enr.get(t, [0, 0])[0] for t in types], "{:d}"),
        ("CGP q<0.05", [enr.get(t, [0, 0])[1] for t in types], "{:d}")]
fig, ax = plt.subplots(figsize=(7.0, 2.25))
for j, (title, vals, fmt) in enumerate(cols):
    v = np.array(vals, float)
    if title == "test F1":
        norm = np.clip((v - 0.5) / 0.5, 0, 1)
    else:
        norm = v / v.max() if v.max() > 0 else v
    for i, (val, nv) in enumerate(zip(vals, norm)):
        ax.add_patch(plt.Rectangle((i, j), 0.96, 0.92, color=CMAP(0.08 + 0.8 * nv), lw=0))
        ax.text(i + 0.48, j + 0.46, fmt.format(int(val)) if "d" in fmt else fmt.format(val), ha="center",
                va="center", fontsize=5.1, color="white" if nv > 0.6 else INK)
ax.set_xlim(0, len(types))
ax.set_ylim(len(cols), 0)
ax.set_xticks(np.arange(len(types)) + 0.48, types, rotation=90, fontsize=6.3)
ax.set_yticks(np.arange(len(cols)) + 0.46, [c[0] for c in cols], fontsize=6.8)
ax.tick_params(length=0)
ax.spines[:].set_visible(False)
save(fig, "fig_evidence_summary")
print("paper figures ->", a.out)
