"""Filtered selections against a specificity-constrained expression-matched null.

    python scripts/constrained_null.py --data D --cmp results/tcga33/controls \
        --main results/tcga33/grad_x_input_class_mean --out results/tcga33/controls/constrained_null.json

The selections compared in the paper with the specificity filter (no gene selected for more than three
classes, mitochondrially encoded genes excluded) are compared with expression-matched random genes
that obey the same constraint (rule ``nearest_filtered`` of pathway_tracing.controls) and, for
reference, with the unconstrained nearest-rank rule, on the same three statistics: associations at
BH q < 0.05, associations significant for one class only, and tissue-concordant associations.
Untrained networks are evaluated for all ten seeds of compare_controls.py.
"""
import argparse
import collections
import glob
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pathway_tracing.biology import Enrichment, read_gmt, read_known_biomarkers  # noqa: E402
from pathway_tracing.concordance import KEYWORDS  # noqa: E402
from pathway_tracing.controls import Controls  # noqa: E402
from pathway_tracing.data import Dataset  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--cmp", required=True)
ap.add_argument("--main", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--repeats", type=int, default=50)
ap.add_argument("--repeats-large", type=int, default=20)
ap.add_argument("--repeats-seeds", type=int, default=10)
ap.add_argument("--gene-sets", default=os.path.join(ROOT, "resources", "msigdb_c2_cgp.gmt"))
ap.add_argument("--known", default=os.path.join(ROOT, "resources", "tcga_top_genes.csv"))
a = ap.parse_args()
T0 = time.time()

ds = Dataset(a.data)
names = list(ds.class_names)
genes = np.array(ds.gene_names).astype(str)
Xte, yte = ds.split("test")
ctl = Controls(Enrichment(read_gmt(a.gene_sets), genes), genes, names, Xte, yte, read_known_biomarkers(a.known), seed=3)
pat = {c: re.compile(k) for c, k in KEYWORDS.items()}


def three(sel):
    st = ctl.stats(sel)
    return dict(assoc=st["assoc"], assoc_specific=st["assoc_specific"],
                concordant=sum(bool(pat[c].search(s)) for c, s in st["sig"]))


def analyse(sel, repeats):
    sel = ctl.restrict(sel)
    res = three(sel)
    cnt = collections.Counter(g for v in sel.values() for g in v)
    res["max_classes_per_gene"] = max(cnt.values()) if cnt else 0
    for rule in ("nearest", "nearest_filtered"):
        draws = [ctl.matched(sel, rule) for _ in range(repeats)]
        mc = [max(collections.Counter(g for v in d.values() for g in v).values()) for d in draws]
        res[f"{rule}_max_classes_per_gene"] = float(np.mean(mc))
        null = [three(d) for d in draws]
        for key in ("assoc", "assoc_specific", "concordant"):
            v = np.array([n[key] for n in null])
            res[f"{rule}_{key}_mean"] = float(v.mean())
            res[f"{rule}_{key}_p95"] = float(np.percentile(v, 95))
            res[f"{rule}_{key}_p"] = float((np.sum(v >= res[key]) + 1) / (repeats + 1))
    return res


def show(lab, r):
    print(f"[{time.time() - T0:6.0f}s]", lab, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)


out = {}
main_mk = ctl.restrict(json.load(open(os.path.join(a.main, "markers_0.5.json"))))
out["markers (threshold 0.5, filtered)"] = analyse(main_mk, a.repeats)
show("markers", out["markers (threshold 0.5, filtered)"])
for f in sorted(glob.glob(os.path.join(a.cmp, "selection_*_filtered_*.json"))):
    key = os.path.basename(f)[len("selection_"):-5]
    out[key] = analyse(json.load(open(f)), a.repeats if key.startswith("matched") else a.repeats_large)
    show(key, out[key])
    json.dump(out, open(a.out, "w"), indent=1)

# all ten untrained networks
U = np.load(os.path.join(a.cmp, "untrained_scores.npy")).astype(np.float32)
k_match = np.array([len(main_mk[c]) for c in names])
for setting, k in (("matched_filtered", k_match), ("fixed_50_filtered", 50)):
    seeds = []
    for s in range(len(U)):
        r = analyse(ctl.top_k(U[s], k, filtered=True), a.repeats_seeds)
        seeds.append(r)
        show(f"{setting} untrained seed {s}", r)
    out[f"{setting} untrained seeds"] = seeds
    json.dump(out, open(a.out, "w"), indent=1)
print("->", a.out)
