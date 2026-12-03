"""Main-text figures: both confusion matrices, the controlled method comparison, explanation
stability across checkpoints and the combined biological read-out.

    python scripts/make_revision_figures.py --results results --out figures
"""
import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BLUE, AQUA, VIOLET, GREY, ORANGE = "#257de0", "#00b894", "#6a4ce2", "#9a9a9a", "#e8853b"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
CMAP = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cfe2fa", "#7fb0ee", BLUE, "#123f73"])

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--only", nargs="*", default=None)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
R33, R34 = os.path.join(a.results, "tcga33"), os.path.join(a.results, "tcga34")


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"{name}.{ext}"), bbox_inches="tight", dpi=220)
    plt.close(fig)


def want(name):
    return a.only is None or name in a.only


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y" if axis == "x" else "x", length=0)


# ------------------------------------------------------------------ framework overview
if want("workflow"):
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

    rng = np.random.default_rng(3)
    fig = plt.figure(figsize=(7.2, 1.95))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 14.86)
    ax.set_ylim(0.5, 4.3)
    ax.axis("off")
    PANEL = [("1", "Classify", "#eef5fd", "#9cc3ef"), ("2", "Attribute", "#f4f1fd", "#b9a9ef"),
             ("3", "Trace", "#f4f1fd", "#b9a9ef"), ("4", "Control", "#fdf3ea", "#f0bf93")]
    W, GAP = 3.42, 0.35
    xs = [0.05 + i * (W + GAP) for i in range(4)]
    for (num, title, fc, ec), x0 in zip(PANEL, xs):
        ax.add_patch(FancyBboxPatch((x0, 0.55), W, 3.65, boxstyle="round,pad=0,rounding_size=0.12", fc=fc, ec=ec, lw=1))
        ax.text(x0 + 0.18, 3.88, num, fontsize=10, weight="bold", color=BLUE if num == "1" else (ORANGE if num == "4" else VIOLET))
        ax.text(x0 + 0.48, 3.88, title, fontsize=10, weight="bold", color=INK)
    for x0 in xs[:3]:
        ax.add_patch(FancyArrowPatch((x0 + W + 0.02, 2.1), (x0 + W + GAP - 0.02, 2.1), arrowstyle="-|>", mutation_scale=9, color=INK2, lw=1))

    def strip(x, y, w, h, colour, n=60):
        ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=INK2, lw=0.5))
        for v in rng.random(n) * h:
            ax.plot([x, x + w], [y + v, y + v], color=colour, lw=0.5, alpha=rng.uniform(0.2, 0.9))

    def text(x, y, s, **kw):
        ax.text(x, y, s, ha="center", va="top", fontsize=kw.pop("fs", 6.4), color=kw.pop("c", INK), linespacing=1.15, **kw)

    def arr(x0, x1, y, c=INK2):
        ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=7, color=c, lw=0.9))

    # 1 classify
    x0 = xs[0]
    strip(x0 + 0.25, 1.35, 0.32, 2.2, "#555555")
    arr(x0 + 0.62, x0 + 0.95, 2.45)
    ax.add_patch(FancyBboxPatch((x0 + 1.0, 2.55), 1.05, 0.75, boxstyle="round,pad=0,rounding_size=0.08", fc="#cfe2fa", ec="none"))
    ax.add_patch(FancyBboxPatch((x0 + 1.0, 1.6), 1.05, 0.75, boxstyle="round,pad=0,rounding_size=0.08", fc="#fde2b5", ec="none"))
    ax.text(x0 + 1.525, 2.92, "conv.\ncompression", ha="center", va="center", fontsize=5.8, weight="bold", color=INK)
    ax.text(x0 + 1.525, 1.97, "self-\nattention", ha="center", va="center", fontsize=5.8, weight="bold", color=INK)
    arr(x0 + 2.1, x0 + 2.4, 2.45)
    hb = rng.uniform(0.05, 0.25, 14)
    hb[9] = 1.6
    ax.bar(x0 + 2.5 + np.arange(14) * 0.058, hb, bottom=1.4, width=0.045, color=["#9ed4b3"] * 9 + ["#2e8b57"] + ["#9ed4b3"] * 4)
    text(x0 + 0.41, 1.2, "RNA-seq\n60,660 genes")
    text(x0 + 1.525, 1.2, "classifier")
    text(x0 + 2.85, 1.2, "33 types")
    # 2 attribute
    x0 = xs[1]
    strip(x0 + 0.25, 1.35, 0.32, 2.2, VIOLET)
    arr(x0 + 0.62, x0 + 0.95, 2.45, VIOLET)
    hm = rng.random((9, 16)) ** 7 * 0.7
    for i, j in zip(range(9), rng.integers(0, 16, 9)):
        hm[i, j] = 1
    ax.imshow(hm, extent=(x0 + 1.05, x0 + 3.15, 1.4, 3.5), cmap=LinearSegmentedColormap.from_list("v", ["#ffffff", VIOLET]), aspect="auto", zorder=3)
    ax.add_patch(Rectangle((x0 + 1.05, 1.4), 2.1, 2.1, fc="none", ec=INK2, lw=0.5, zorder=4))
    text(x0 + 0.45, 1.2, "grad. × input\nper sample")
    text(x0 + 2.1, 1.2, "class-mean\ngene-effect score")
    # 3 trace
    x0 = xs[2]
    hv = np.array([0.15, 0.25, 1.25, 0.2, 0.9, 0.3, 0.12, 1.4, 0.22, 0.8, 0.1])
    ax.bar(x0 + 0.3 + np.arange(11) * 0.13, hv, bottom=1.4, width=0.1, color=[VIOLET if v > 0.5 else "#cbbff5" for v in hv])
    ax.plot([x0 + 0.2, x0 + 1.75], [1.9, 1.9], ls="--", lw=0.7, color=INK)
    arr(x0 + 1.8, x0 + 2.05, 2.45, VIOLET)
    for i, w in enumerate([1.0, 0.8, 0.62, 0.48]):
        ax.add_patch(Rectangle((x0 + 2.15, 3.1 - i * 0.45), w * 1.05, 0.3, fc=VIOLET, ec="none"))
    text(x0 + 0.95, 1.2, "markers\nscore > 0.5")
    text(x0 + 2.7, 1.2, "CGP enrichment\nBH-FDR")
    # 4 control
    x0 = xs[3]
    xx = np.linspace(0.3, 2.2, 60)
    for mu, col, yb in ((0.75, "#bbbbbb", 2.45), (1.45, ORANGE, 1.4)):
        ax.fill_between(x0 + xx, yb, yb + np.exp(-((xx - mu) / 0.28) ** 2) * 0.7, color=col, alpha=0.6, lw=0)
    ax.plot([x0 + 2.75, x0 + 2.75], [1.4, 3.3], color=VIOLET, lw=1.4)
    ax.text(x0 + 2.75, 3.38, "observed", ha="center", fontsize=5.6, color=VIOLET)
    ax.text(x0 + 0.3, 3.22, "uniform random genes", fontsize=5.4, color=INK2)
    ax.text(x0 + 0.3, 2.14, "expression-matched genes,\nuntrained nets, expression", fontsize=5.4, color="#a2541a")
    text(x0 + W / 2, 1.2, "equal list size and filter;\nspecificity, concordance, perturbation", fs=6.0)
    save(fig, "fig_workflow")

# ------------------------------------------------------------------ confusion matrices, both tasks
if want("confusion"):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.75), gridspec_kw=dict(wspace=0.32))
    for ax, path, title in zip(axes, (R33, R34), ("(a) Task A: 33 tumour types", "(b) Task B: 33 types + normal")):
        m = json.load(open(os.path.join(path, "metrics.json")))
        cm = np.array(m["confusion"], float)
        lab = m["class_names"]
        o = np.argsort(lab)
        cmn = (cm / cm.sum(1, keepdims=True))[o][:, o]
        lab = [lab[i] for i in o]
        im = ax.imshow(cmn, cmap=CMAP, vmin=0, vmax=1)
        ax.set_xticks(range(len(lab)), lab, rotation=90, fontsize=4.6)
        ax.set_yticks(range(len(lab)), lab, fontsize=4.6)
        ax.tick_params(length=0)
        for i in range(len(lab)):
            for j in range(len(lab)):
                if i != j and cmn[i, j] >= 0.1:
                    ax.text(j, i, f"{cmn[i, j]:.2f}"[1:], ha="center", va="center", fontsize=3.4,
                            color="white" if cmn[i, j] > 0.55 else INK, fontweight="bold")
        ax.set_xlabel("predicted", fontsize=7)
        ax.set_ylabel("true", fontsize=7)
        ax.set_title(title, fontsize=7.5, loc="left", color=INK)
        ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    cb.set_label("fraction of true class", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    cb.outline.set_visible(False)
    save(fig, "fig_confusion_both")

# ------------------------------------------------------------------ explanation stability
if want("stability"):
    SC = json.load(open(os.path.join(R33, "stability_controls.json")))
    ck = SC["runs"]
    names = sorted(ck, key=lambda k: (not k.startswith("default"), k))
    short = {k: ("B" if k.startswith("default") else "LS") + k.split("_")[1] for k in names}
    fig = plt.figure(figsize=(7.2, 2.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1.0], wspace=0.42)
    ax = fig.add_subplot(gs[0])
    xi = np.arange(len(names))
    v = np.array([ck[k]["assoc_specific"] for k in names])
    nl = np.array([ck[k]["nearest_assoc_specific_p95"] for k in names])
    nm = np.array([ck[k]["nearest_assoc_specific_mean"] for k in names])
    ax.bar(xi, v, color=[BLUE if k.startswith("default") else AQUA for k in names], width=0.65)
    ax.scatter(xi, nl, marker="_", s=90, color=INK, zorder=3, lw=1.3, label="null, 95th pct.")
    ax.scatter(xi, nm, marker="_", s=90, color=INK2, zorder=3, lw=0.9, label="null, mean")
    ax.set_xticks(xi, [short[k] for k in names], fontsize=6)
    ax.set_ylabel("type-specific associations", fontsize=6.6)
    ax.legend(frameon=False, fontsize=5.8, loc="upper left")
    ax.set_title("(a) vs expression-matched genes", fontsize=7.0, loc="left", color=INK)
    ax.tick_params(axis="y", labelsize=5.8)
    grid(ax, "y")
    ax = fig.add_subplot(gs[1])
    from collections import Counter
    cnt = Counter()
    for k in names:
        mk = json.load(open(os.path.join(a.results, "stability33", k, "markers_0.5.json")))
        for c, vv in mk.items():
            for g in vv:
                cnt[(c, g)] += 1
    h = np.bincount(list(cnt.values()), minlength=len(names) + 1)[1:]
    ax.bar(np.arange(1, len(names) + 1), h, color=[GREY] * 4 + [BLUE] * (len(names) - 4), width=0.7)
    ax.set_xticks(np.arange(1, len(names) + 1))
    ax.set_xlabel("checkpoints containing the pair", fontsize=6.6)
    ax.set_ylabel("class–marker pairs", fontsize=6.6)
    ax.set_title(f"(b) {int(h[4:].sum())} pairs in ≥ 5 of 10", fontsize=7.0, loc="left", color=INK)
    ax.tick_params(labelsize=5.8)
    grid(ax, "y")
    ax = fig.add_subplot(gs[2])
    lab = SC["labels"]
    o = [lab.index(k) for k in names]
    J = np.array(SC["marker_jaccard_matrix"])[o][:, o]
    im = ax.imshow(J, cmap=CMAP, vmin=0, vmax=0.5)
    ax.set_xticks(range(len(names)), [short[k] for k in names], fontsize=5.4, rotation=90)
    ax.set_yticks(range(len(names)), [short[k] for k in names], fontsize=5.4)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=5.5)
    cb.outline.set_visible(False)
    ax.set_title("(c) marker Jaccard index", fontsize=7.0, loc="left", color=INK)
    save(fig, "fig_stability")

# ------------------------------------------------------------------ controlled method comparison
if want("compare"):
    D = json.load(open(os.path.join(R33, "controls", "controls.json")))
    K = json.load(open(os.path.join(R33, "controls", "concordance.json")))
    ph = os.path.join(R33, "perturbation_heldout.json")
    P = json.load(open(ph if os.path.exists(ph) else os.path.join(R33, "perturbation.json")))
    names = ["gradient x input", "integrated gradients", "saliency", "gradient x input, untrained network",
             "mean expression", "differential expression"]
    labels = ["gradient × input", "integrated gradients", "saliency", "gradient × input,\nuntrained network",
              "mean expression", "differential expression"]
    colors = [BLUE, BLUE, BLUE, GREY, ORANGE, ORANGE]
    fkey = lambda n: n.replace(" ", "_").replace(",", "")  # noqa: E731
    y = np.arange(len(names))[::-1]
    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.62, wspace=0.16)

    def bars(ax, v, title, xlabel, null=None, seeds=None, fmt="{:.0f}", first=False):
        v = np.asarray(v, float)
        ax.barh(y, v, color=colors, height=0.6)
        top = max(v.max(), (np.max(null) if null is not None else 0), (max(seeds) if seeds else 0)) * 1.32 + 1e-9
        if null is not None:
            ax.scatter(null, y, marker="|", s=110, color=INK, zorder=3, lw=1.3)
        if seeds:
            yi = y[names.index("gradient x input, untrained network")]
            ax.plot([min(seeds), max(seeds)], [yi, yi], color=INK2, lw=0.9, zorder=4)
        for yi, vi in zip(y, v):
            ax.text(vi + top * 0.03, yi + 0.3, fmt.format(vi), va="center", fontsize=5.9, color=INK)
        ax.set_xlim(0, top)
        ax.set_xlabel(xlabel, fontsize=6.4)
        ax.set_title(title, fontsize=7.2, loc="left", color=INK)
        ax.set_yticks(y, labels if first else [], fontsize=6.5)
        ax.tick_params(axis="x", labelsize=5.8)
        grid(ax)

    M, F50 = D["matched_filtered"], D["fixed_50_filtered"]
    sd_m, sd_f = M["untrained seeds"], F50["untrained seeds"]
    ax = fig.add_subplot(gs[0, 0])
    bars(ax, [M[n]["assoc"] for n in names], "(a) associations, matched size", "BH q < 0.05",
         null=[M[n]["nearest_assoc_p95"] for n in names], seeds=[r["assoc"] for r in sd_m], first=True)
    ax = fig.add_subplot(gs[0, 1])
    bars(ax, [100 * M[n]["gene_specificity"] for n in names], "(b) gene specificity, matched size",
         "selected genes unique to one type (%)", seeds=[100 * r["gene_specificity"] for r in sd_m], fmt="{:.0f}%")
    ax = fig.add_subplot(gs[0, 2])
    bars(ax, [F50[n]["assoc_specific"] for n in names], "(c) type-specific, k = 50", "associations of one type only",
         null=[F50[n]["nearest_assoc_specific_p95"] for n in names], seeds=[r["assoc_specific"] for r in sd_f])
    ax = fig.add_subplot(gs[1, :2])
    ks = P["ks"]
    styles = {"gradient x input": (BLUE, "-"), "integrated gradients": (BLUE, "--"), "saliency": (BLUE, ":"),
              "gradient x input, untrained network": (GREY, "-"), "mean expression": (ORANGE, "-"),
              "differential expression": (ORANGE, "--"), "expression-matched random": (INK, ":")}
    for n, (c, ls) in styles.items():
        v = [P["methods"][n][str(k)]["margin_drop"] for k in ks]
        if "margin_drop_ci" in P["methods"][n][str(ks[0])]:
            lo, hi = zip(*[P["methods"][n][str(k)]["margin_drop_ci"] for k in ks])
            ax.fill_between(range(len(ks)), lo, hi, color=c, alpha=0.15, lw=0)
        ax.plot(range(len(ks)), v, color=c, ls=ls, lw=1.3, marker="o", ms=2.5,
                label=n.replace("gradient x input", "gradient × input").replace(", untrained network", ", untrained"))
    ax.set_xticks(range(len(ks)), ks)
    ax.set_xlabel("genes replaced per type (k)", fontsize=6.6)
    ax.set_ylabel("margin decrease (logits)", fontsize=6.6)
    ax.set_title("(d) perturbation: replacing the top-k genes of a type", fontsize=7.2, loc="left", color=INK)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.45)
    ax.legend(frameon=False, fontsize=6.4, ncol=2, loc="upper left")
    ax.tick_params(labelsize=5.8)
    grid(ax, "y")
    ax = fig.add_subplot(gs[1, 2])
    kc = [K["matched_filtered_" + fkey(n)] for n in names]
    v = np.array([r["concordant"] for r in kc])
    nl = np.array([r["nearest_p95"] for r in kc])
    ax.barh(y, v, color=colors, height=0.6)
    ax.scatter(nl, y, marker="|", s=110, color=INK, zorder=3, lw=1.3)
    for yi, vi, r in zip(y, v, kc):
        nt = len(r['concordant_classes'])
        ax.text(vi + 0.4, yi + 0.3, f"{vi} ({nt} type{'s' if nt != 1 else ''})", va="center", fontsize=5.9, color=INK)
    ax.set_xlim(0, max(v.max(), nl.max()) * 1.6 + 1)
    ax.set_yticks(y, [])
    ax.set_xlabel("tissue-concordant associations", fontsize=6.4)
    ax.set_title("(e) tissue concordance (rows as in a)", fontsize=7.2, loc="left", color=INK)
    ax.tick_params(axis="x", labelsize=5.8)
    grid(ax)
    save(fig, "fig_method_comparison")

# ------------------------------------------------------------------ biological read-out
if want("biology"):
    s = json.load(open(os.path.join(R33, "grad_x_input_class_mean", "summary.json")))
    arr = np.load(os.path.join(R33, "analyses", "analyses.npz"))
    an = json.load(open(os.path.join(R33, "analyses", "analyses.json")))
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.4], hspace=0.6, wspace=0.6)
    show = ["PRAD", "LIHC", "THCA", "LUAD", "HNSC", "GBM", "SARC", "PCPG"]
    mk = json.load(open(os.path.join(R33, "grad_x_input_class_mean", "markers_0.5.json")))
    for k, c in enumerate(show):
        ax = fig.add_subplot(gs[k // 4, k % 4])
        top = [(g, v) for g, v in s["top_genes"][c] if not g.startswith("MT-")][:5][::-1]
        ax.barh(range(len(top)), [v for _, v in top], height=0.62,
                color=[BLUE if g in mk.get(c, []) else "#a9c8f0" for g, _ in top])
        ax.set_yticks(range(len(top)), [g for g, _ in top], fontsize=6.3)
        ax.set_title(("(a) " if k == 0 else "") + c, fontsize=7.2, color=INK, loc="left")
        ax.set_xlim(0, 1)
        ax.axvline(0.5, color=INK2, lw=0.5, ls=":")
        ax.tick_params(axis="x", labelsize=5.5)
        grid(ax)
    sub = gs[2, :].subgridspec(1, 2, width_ratios=[1, 1.45], wspace=1.05)
    ax = fig.add_subplot(sub[0])
    bins = np.linspace(0, 6, 41)
    disc = an["discrimination"]["pooled"]
    ax.hist(np.clip(arr["disc_other_sample"], 0, 6), bins=bins, density=True, color=GREY, alpha=0.8, label="other genes")
    ax.hist(np.clip(arr["disc_markers"], 0, 6), bins=bins, density=True, color=BLUE, alpha=0.85, label="markers")
    ax.set_xlabel("|Cohen's d|, own type vs. rest", fontsize=6.8)
    ax.set_ylabel("density", fontsize=6.8)
    ax.legend(frameon=False, fontsize=6, loc="upper right")
    ax.set_title(f"(b) median {disc['median_abs_d_markers']:.2f} vs {disc['median_abs_d_other']:.2f}",
                 fontsize=7.2, loc="left", color=INK)
    ax = fig.add_subplot(sub[1])
    rows = []
    with open(os.path.join(R33, "grad_x_input_class_mean", "enrichment.tsv")) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if float(r["q_bh"]) < 0.05:
                rows.append(r)
    best = {}
    for r in rows:
        best.setdefault(r["class"], r)
    rows = sorted(best.values(), key=lambda r: float(r["q_bh"]))[::-1]
    y = np.arange(len(rows))
    ax.barh(y, [-np.log10(float(r["q_bh"])) for r in rows], color=VIOLET, height=0.6)
    SHORT = {"ANASTASSIOU_MULTICANCER_INVASIVENESS_SIGNATURE": "multi-cancer invasiveness",
             "LEI_MYB_TARGETS": "MYB targets",
             "NELSON_RESPONSE_TO_ANDROGEN_UP": "androgen response, up",
             "YAO_TEMPORAL_RESPONSE_TO_PROGESTERONE_CLUSTER_17": "progesterone response (cluster 17)",
             "JAEGER_METASTASIS_DN": "metastasis, down",
             "LIU_LIVER_CANCER": "liver cancer",
             "MCBRYAN_PUBERTAL_BREAST_3_4WK_UP": "pubertal mammary gland, up",
             "HSIAO_LIVER_SPECIFIC_GENES": "liver-specific genes",
             "NAKAMURA_CANCER_MICROENVIRONMENT_UP": "cancer microenvironment, up"}
    ax.set_yticks(y, [f"{r['class']}: {SHORT.get(r['gene_set'], r['gene_set'].replace('_', ' ').lower()[:30])}" for r in rows],
                  fontsize=5.8)
    ax.axvline(-np.log10(0.05), color=INK2, lw=0.7, ls="--")
    for yi, r in zip(y, rows):
        ax.text(-np.log10(float(r["q_bh"])) + 0.05, yi, f"{r['overlap']}/{r['set_size']}", va="center", fontsize=5.3,
                color=INK2)
    ax.set_xlabel("−log10 BH q", fontsize=6.8)
    ax.set_title("(c) strongest CGP association per type", fontsize=7.2, loc="left", color=INK)
    grid(ax)
    save(fig, "fig_biology")
print("revision figures ->", a.out)
