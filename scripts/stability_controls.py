"""Expression-matched controls for every checkpoint of the stability analysis.

    python scripts/stability_controls.py --data D --runs results/stability33/* --out results/tcga33/stability_controls.json

Each run directory is a trace_pathways.py output (gradient x input, class mean, threshold 0.5,
specificity filter). For every checkpoint the markers are compared with expression-matched random
genes (quantile bins and nearest expression rank, pathway_tracing.controls), and the pairwise Jaccard
matrix of class-marker pairs is saved for plotting.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pathway_tracing.biology import Enrichment, read_gmt, read_known_biomarkers  # noqa: E402
from pathway_tracing.controls import Controls, jaccard_pairs  # noqa: E402
from pathway_tracing.data import Dataset  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--repeats", type=int, default=50)
ap.add_argument("--gene-sets", default=os.path.join(ROOT, "resources", "msigdb_c2_cgp.gmt"))
ap.add_argument("--known", default=os.path.join(ROOT, "resources", "tcga_top_genes.csv"))
a = ap.parse_args()

ds = Dataset(a.data)
names = list(ds.class_names)
genes = np.array(ds.gene_names).astype(str)
Xte, yte = ds.split("test")
ctl = Controls(Enrichment(read_gmt(a.gene_sets), genes), genes, names, Xte, yte, read_known_biomarkers(a.known))
runs = sorted(r for r in a.runs if os.path.isdir(r))
labels = [os.path.basename(r.rstrip("/\\")) for r in runs]
markers, res = {}, {"runs": {}}
for lab, r in zip(labels, runs):
    markers[lab] = json.load(open(os.path.join(r, "markers_0.5.json")))
    s = json.load(open(os.path.join(r, "summary.json")))
    out = ctl.with_nulls(markers[lab], a.repeats)
    out["accuracy"] = s["accuracy"]
    res["runs"][lab] = out
    print(lab, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}, flush=True)
res["labels"] = labels
res["marker_jaccard_matrix"] = [[jaccard_pairs(markers[x], markers[y]) for y in labels] for x in labels]
json.dump(res, open(a.out, "w"), indent=1)
print("->", a.out)
