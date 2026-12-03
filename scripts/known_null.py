"""Known-gene recovery of a marker list against 1,000 expression-matched random draws.

    python scripts/known_null.py --data D --markers results/tcga33/grad_x_input_class_mean/markers_0.5.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pathway_tracing.biology import Enrichment, read_gmt, read_known_biomarkers  # noqa: E402
from pathway_tracing.controls import Controls  # noqa: E402
from pathway_tracing.data import Dataset  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--markers", nargs="+", required=True)
ap.add_argument("--repeats", type=int, default=1000)
ap.add_argument("--gene-sets", default=os.path.join(ROOT, "resources", "msigdb_c2_cgp.gmt"))
ap.add_argument("--known", default=os.path.join(ROOT, "resources", "tcga_top_genes.csv"))
a = ap.parse_args()
ds = Dataset(a.data)
genes = np.array(ds.gene_names).astype(str)
Xte, yte = ds.split("test")
ctl = Controls(Enrichment(read_gmt(a.gene_sets), genes), genes, list(ds.class_names), Xte, yte,
               read_known_biomarkers(a.known))
kn = lambda s: sum(len(set(v) & ctl.known.get(c, set())) for c, v in s.items())  # noqa: E731
for m in a.markers:
    sel = ctl.restrict(json.load(open(m)))
    obs = kn(sel)
    out = {"markers": m, "known": obs}
    for rule in ("bins", "nearest"):
        v = np.array([kn(ctl.matched(sel, rule)) for _ in range(a.repeats)])
        out[rule] = dict(mean=float(v.mean()), p95=float(np.percentile(v, 95)),
                         p=float((np.sum(v >= obs) + 1) / (a.repeats + 1)))
    print(json.dumps(out), flush=True)
