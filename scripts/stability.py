"""Explanation stability across trained checkpoints.

    python scripts/stability.py --runs results/stability33/* --out results/tcga33/stability.json

Each run directory is a trace_pathways.py output (gradient x input, class mean, threshold 0.5,
specificity filter). Reports, over all pairs of checkpoints: Jaccard index of class-marker pairs,
Jaccard index of significant class-signature associations (BH q < 0.05), the per-class median top-50 gene Jaccard index, and how many
checkpoints share each class-marker pair.
"""
import argparse
import collections
import csv
import itertools
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

runs = sorted(r for r in a.runs if os.path.isdir(r))
names = [os.path.basename(r.rstrip("/\\")) for r in runs]
pairs, assoc, scores, summ = {}, {}, {}, {}
for n, r in zip(names, runs):
    mk = json.load(open(os.path.join(r, "markers_0.5.json")))
    pairs[n] = {(c, g) for c, v in mk.items() for g in v}
    with open(os.path.join(r, "enrichment.tsv")) as f:
        assoc[n] = {(row["class"], row["gene_set"]) for row in csv.DictReader(f, delimiter="\t") if float(row["q_bh"]) < .05}
    scores[n] = np.load(os.path.join(r, "attributions.npz"))["scores"]
    s = json.load(open(os.path.join(r, "summary.json")))
    summ[n] = dict(accuracy=s["accuracy"], markers=s["thresholds"]["0.5"]["markers_unique"],
                   associations=len(assoc[n]), random=s["enrichment"]["random_q_lt_0_05"]["mean"],
                   bonferroni=s["enrichment"]["bonferroni_lt_0_05"])


def jac(x, y):
    return len(x & y) / max(len(x | y), 1)


def rank_corr(A, B, k=50):
    """Median over classes of the Jaccard index of the top-k genes by gene-effect score."""
    rs = [jac(set(np.argsort(-A[j])[:k]), set(np.argsort(-B[j])[:k])) for j in range(A.shape[0])]
    return float(np.median(rs))


jm, ja, rc = [], [], []
for x, y in itertools.combinations(names, 2):
    jm.append(jac(pairs[x], pairs[y]))
    ja.append(jac(assoc[x], assoc[y]))
    rc.append(rank_corr(scores[x], scores[y]))
cnt = collections.Counter(p for n in names for p in pairs[n])
acnt = collections.Counter(p for n in names for p in assoc[n])
K = len(names)
res = dict(checkpoints=summ,
           marker_jaccard=dict(mean=float(np.mean(jm)), min=float(np.min(jm)), max=float(np.max(jm))),
           association_jaccard=dict(mean=float(np.mean(ja)), min=float(np.min(ja)), max=float(np.max(ja))),
           top50_gene_jaccard=dict(mean=float(np.mean(rc)), min=float(np.min(rc)), max=float(np.max(rc))),
           pairs_in_at_least_half=sorted(f"{c}:{g}" for (c, g), v in cnt.items() if v >= K / 2),
           pairs_in_all=sorted(f"{c}:{g}" for (c, g), v in cnt.items() if v == K),
           associations_in_at_least_half=sorted(f"{c}:{s}" for (c, s), v in acnt.items() if v >= K / 2),
           classes_with_association_in_at_least_half=sorted({c for (c, s), v in acnt.items() if v >= K / 2}))
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if not k.startswith(("pairs", "associations"))}, indent=1))
print("pairs in >= half:", len(res["pairs_in_at_least_half"]), res["pairs_in_at_least_half"])
print("pairs in all:", res["pairs_in_all"])
print("associations in >= half:", len(res["associations_in_at_least_half"]))
