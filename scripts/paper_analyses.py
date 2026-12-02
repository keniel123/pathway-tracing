"""Secondary analyses reported in the paper, computed from a trace_pathways.py run.

    python scripts/paper_analyses.py --ckpt W --data D --trace results/tcga33/grad_x_input_class_mean \
        --out results/tcga33/analyses

Writes ``analyses.json`` and ``analyses.npz`` (read by make_figures.py):

* class counts per split;
* t-SNE of the test samples on all genes and on the marker genes at each threshold, with the
  silhouette score of the true labels in each embedding;
* marker discrimination: per class, the standardised expression difference (Cohen's d,
  class vs. rest, log1p scale) of its markers against all other genes (one-sided
  Mann-Whitney U);
* one example sample per requested class with its expression, saliency and gradient x input;
* a case study table for one class (marker rank, score, known-gene status, CGP set count).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pathway_tracing.attribution import attribute  # noqa: E402
from pathway_tracing.biology import read_gmt, read_known_biomarkers  # noqa: E402
from pathway_tracing.data import Dataset  # noqa: E402
from pathway_tracing.model import load_checkpoint  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--trace", required=True, help="output folder of trace_pathways.py")
ap.add_argument("--out", required=True)
ap.add_argument("--example-classes", default="GBM,HNSC")
ap.add_argument("--case-class", default="HNSC")
ap.add_argument("--gene-sets", default=os.path.join(ROOT, "resources", "msigdb_c2_cgp.gmt"))
ap.add_argument("--known", default=os.path.join(ROOT, "resources", "tcga_top_genes.csv"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

ds = Dataset(a.data)
names = list(ds.class_names)
genes = np.array(ds.gene_names)
gidx = {g: i for i, g in enumerate(genes)}
Xte, yte = ds.split("test")
L = np.log1p(np.clip(Xte, 0, None))
res, arrays = {}, {}

# ---------------------------------------------------------------- class counts
res["class_counts"] = {s: np.bincount(ds.y[ds.splits[s]], minlength=len(names)).tolist()
                       for s in ("train", "val", "test")}
res["class_names"] = names

# ---------------------------------------------------------------- t-SNE
markers = {t: json.load(open(os.path.join(a.trace, f"markers_{t}.json"))) for t in ("0.5", "0.7", "0.9")}
res["tsne"] = {}
panels = {"all": np.arange(len(genes))}
for t, mk in markers.items():
    panels[t] = np.array(sorted({gidx[g] for v in mk.values() for g in v}))
for key, cols in panels.items():
    Z = L[:, cols]
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
    if Z.shape[1] > 50:
        Z = PCA(50, random_state=0).fit_transform(Z)
    emb = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(Z)
    arrays[f"tsne_{key}"] = emb.astype(np.float32)
    res["tsne"][key] = dict(n_genes=int(len(cols)), silhouette=float(silhouette_score(emb, yte)))
    print("tsne", key, res["tsne"][key], flush=True)
arrays["tsne_labels"] = yte

# ---------------------------------------------------------------- marker discrimination
mu, sd = L.mean(0), L.std(0) + 1e-8
disc = {}
all_marker_d, all_other_d = [], []
for c, mk in markers["0.5"].items():
    if not mk:
        continue
    k = names.index(c)
    inc = yte == k
    pooled = np.sqrt((L[inc].var(0) * (inc.sum() - 1) + L[~inc].var(0) * ((~inc).sum() - 1)) / (len(L) - 2)) + 1e-8
    d = (L[inc].mean(0) - L[~inc].mean(0)) / pooled
    m = np.array([gidx[g] for g in mk])
    other = np.setdiff1d(np.arange(len(genes)), m)
    other = other[L[:, other].max(0) > 0]
    p = mannwhitneyu(np.abs(d[m]), np.abs(d[other]), alternative="greater").pvalue
    disc[c] = dict(n_markers=len(m), median_abs_d_markers=float(np.median(np.abs(d[m]))),
                   median_abs_d_other=float(np.median(np.abs(d[other]))), p=float(p))
    all_marker_d.append(np.abs(d[m]))
    all_other_d.append(np.abs(d[other]))
pm, po = np.concatenate(all_marker_d), np.concatenate(all_other_d)
res["discrimination"] = dict(per_class=disc, pooled=dict(
    n_markers=int(len(pm)), median_abs_d_markers=float(np.median(pm)), median_abs_d_other=float(np.median(po)),
    p=float(mannwhitneyu(pm, po, alternative="greater").pvalue)))
arrays["disc_markers"], arrays["disc_other_sample"] = pm.astype(np.float32), \
    np.random.default_rng(0).choice(po, 20000, replace=False).astype(np.float32)
print("discrimination pooled", res["discrimination"]["pooled"], flush=True)

# ---------------------------------------------------------------- example samples
model, _ = load_checkpoint(a.ckpt)
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(dev).eval()
res["examples"] = {}
for c in a.example_classes.split(","):
    k = names.index(c)
    rows = np.where(yte == k)[0]
    with torch.no_grad():
        prob = torch.softmax(model(torch.from_numpy(Xte[rows]).to(dev)), 1)[:, k].cpu().numpy()
    r = rows[int(np.argmax(prob))]
    x = torch.from_numpy(Xte[r:r + 1]).to(dev)
    sal, _ = attribute(model, x, "saliency")
    gxi, _ = attribute(model, x, "grad_x_input")
    arrays[f"ex_{c}_expr"] = Xte[r].astype(np.float32)
    arrays[f"ex_{c}_sal"] = sal[0].cpu().numpy().astype(np.float32)
    arrays[f"ex_{c}_gxi"] = gxi[0].cpu().numpy().astype(np.float32)
    top = np.argsort(-arrays[f"ex_{c}_gxi"])[:10]
    res["examples"][c] = dict(prob=float(prob.max()), top_gxi=[[genes[i], float(arrays[f'ex_{c}_gxi'][i])] for i in top],
                              sal_frac_zero_expr_top100=float((Xte[r][np.argsort(-arrays[f'ex_{c}_sal'])[:100]] < 1).mean()),
                              gxi_frac_zero_expr_top100=float((Xte[r][np.argsort(-arrays[f'ex_{c}_gxi'])[:100]] < 1).mean()))
    print("example", c, res["examples"][c]["prob"], flush=True)

# ---------------------------------------------------------------- case study
scores = np.load(os.path.join(a.trace, "attributions.npz"))["scores"]
known = read_known_biomarkers(a.known)
sets = read_gmt(a.gene_sets)
k = names.index(a.case_class)
order = np.argsort(-scores[k])
rank = np.empty_like(order)
rank[order] = np.arange(1, len(order) + 1)
case = []
for i in order[:25]:
    g = genes[i]
    case.append(dict(gene=g, rank=int(rank[i]), score=float(scores[k, i]), known=g in known.get(a.case_class, set()),
                     marker=g in markers["0.5"].get(a.case_class, []),
                     cgp_sets=int(sum(g in s for s in sets.values()))))
res["case_study"] = dict(cls=a.case_class, top=case,
                         known_ranks={g: int(rank[gidx[g]]) for g in sorted(known.get(a.case_class, set())) if g in gidx})
json.dump(res, open(os.path.join(a.out, "analyses.json"), "w"), indent=1)
np.savez_compressed(os.path.join(a.out, "analyses.npz"), **arrays)
print("->", a.out)
