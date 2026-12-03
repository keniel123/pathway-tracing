"""Follow-up to compare_methods.py: expression-matched nulls for every selection, and
class-specificity of the selections and their associations.

    python scripts/compare_followup.py --data D --cmp results/tcga33/comparisons \
        --main results/tcga33/grad_x_input_class_mean --out results/tcga33/comparisons/followup.json

For every gene selection {class: genes} it reports
  * associations (BH q < 0.05) and the expression-matched random null (each gene replaced by a random
    universe gene from the same per-class expression bin), with an empirical p-value;
  * class-specific associations: associations whose signature is significant for one class only;
  * distinct significant signatures;
  * gene specificity: fraction of selected genes that are selected for one class only;
  * median expression percentile of the selected genes within their class.
"""
import argparse
import collections
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pathway_tracing.biology import Enrichment, read_gmt, read_known_biomarkers  # noqa: E402
from pathway_tracing.data import Dataset  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--cmp", required=True)
ap.add_argument("--main", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--repeats", type=int, default=50)
ap.add_argument("--repeats-large", type=int, default=20)
ap.add_argument("--known", default=os.path.join(ROOT, "resources", "tcga_top_genes.csv"))
ap.add_argument("--gene-sets", default=os.path.join(ROOT, "resources", "msigdb_c2_cgp.gmt"))
a = ap.parse_args()

ds = Dataset(a.data)
names = list(ds.class_names)
genes = np.array(ds.gene_names).astype(str)
Xte, yte = ds.split("test")
enr = Enrichment(read_gmt(a.gene_sets), genes)
uni_idx = np.where(np.array([g in enr.pos for g in genes]) & ~np.char.startswith(genes, "MT-"))[0]
rng = np.random.default_rng(1)
L = np.stack([np.log1p(np.clip(Xte[yte == j], 0, None)).mean(0) for j in range(len(names))])
bins, pct = {}, {}
for j, c in enumerate(names):
    e = L[j, uni_idx]
    edges = np.quantile(e, np.linspace(0, 1, 51))
    b = np.clip(np.searchsorted(edges, e, side="right") - 1, 0, 49)
    bins[c] = (dict(zip(genes[uni_idx], b)), {k: uni_idx[b == k] for k in range(50)})
    order = np.argsort(np.argsort(e))
    pct[c] = dict(zip(genes[uni_idx], 100 * order / (len(e) - 1)))


known = read_known_biomarkers(a.known)


def stats(sel):
    """All 33 classes always enter the BH family (empty lists contribute p = 1)."""
    rows = enr.run({c: sel.get(c, []) for c in names})
    sig = [(r["cls"], r["gene_set"]) for r in rows if r["q"] < .05]
    per_set = collections.Counter(s for _, s in sig)
    n_tests = len(rows)
    bonf = sum(r["p"] * n_tests < .05 for r in rows)
    kn = sum(len(set(v) & known.get(c, set())) for c, v in sel.items())
    return len(sig), sum(per_set[s] == 1 for _, s in sig), len(per_set), bonf, kn


def matched(sel):
    out = {}
    for c, gs in sel.items():
        bin_of, members = bins[c]
        chosen = set()
        for g in gs:
            if g not in bin_of:
                continue
            cand = [genes[i] for i in members[bin_of[g]] if genes[i] not in chosen]
            chosen.add(cand[rng.integers(len(cand))])
        out[c] = sorted(chosen)
    return out


def analyse(sel, repeats):
    sel = {c: [g for g in v if g in bins[c][0]] for c, v in sel.items() if c in bins}
    sel = {c: v for c, v in sel.items() if v}
    n, spec, distinct, bonf, kn = stats(sel)
    null = np.array([stats(matched(sel)) for _ in range(repeats)])
    pool = genes[uni_idx]
    unull = np.array([sum(len(set(rng.choice(pool, len(v), replace=False)) & known.get(c, set()))
                          for c, v in sel.items()) for _ in range(1000)])
    cnt = collections.Counter(g for v in sel.values() for g in v)
    allg = [g for v in sel.values() for g in v]
    return dict(n_genes=len(allg), gene_specificity=float(np.mean([cnt[g] == 1 for g in allg])),
                expr_percentile=float(np.median([pct[c][g] for c, v in sel.items() for g in v])),
                assoc=n, assoc_specific=spec, distinct_sets=distinct, bonferroni=int(bonf),
                known=int(kn), known_uniform_null=float(unull.mean()),
                known_uniform_p=float((np.sum(unull >= kn) + 1) / 1001),
                known_matched_null=float(null[:, 4].mean()),
                known_matched_p=float((np.sum(null[:, 4] >= kn) + 1) / (repeats + 1)),
                null_assoc_mean=float(null[:, 0].mean()), null_assoc_p95=float(np.percentile(null[:, 0], 95)),
                null_specific_mean=float(null[:, 1].mean()), null_specific_p95=float(np.percentile(null[:, 1], 95)),
                p_assoc=float((np.sum(null[:, 0] >= n) + 1) / (repeats + 1)),
                p_specific=float((np.sum(null[:, 1] >= spec) + 1) / (repeats + 1)))


res = {}
main = json.load(open(os.path.join(a.main, "markers_0.5.json")))
res["markers (threshold 0.5, filtered)"] = analyse(main, a.repeats)
print("main", res["markers (threshold 0.5, filtered)"], flush=True)
for f in sorted(glob.glob(os.path.join(a.cmp, "selection_*.json"))):
    key = os.path.basename(f)[len("selection_"):-5]
    reps = a.repeats if key.startswith("matched") else a.repeats_large
    res[key] = analyse(json.load(open(f)), reps)
    print(key, res[key], flush=True)
json.dump(res, open(a.out, "w"), indent=1)
