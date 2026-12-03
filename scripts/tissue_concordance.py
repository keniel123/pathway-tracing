"""Tissue concordance of class-signature associations.

    python scripts/tissue_concordance.py --data D --cmp results/tcga33/comparisons \
        --main results/tcga33/grad_x_input_class_mean --out results/tcga33/comparisons/concordance.json

An association (class c, signature s) is tissue-concordant when the MSigDB signature name contains a
keyword of c's tissue or cell of origin. The list below was fixed before concordance was computed, but
after the main enrichment results had been inspected; it is applied identically to every gene selection
and to its expression-matched random nulls (pathway_tracing.controls, both matching rules). The keyword rule is
coarse: it misses concordant signatures whose names do not mention the tissue, and it counts a
signature as concordant whenever the name matches. It is used only to compare selections.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pathway_tracing.biology import Enrichment, read_gmt, read_known_biomarkers  # noqa: E402
from pathway_tracing.concordance import KEYWORDS  # noqa: E402
from pathway_tracing.controls import Controls  # noqa: E402
from pathway_tracing.data import Dataset  # noqa: E402


ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--cmp", required=True, help="directory with selection_*.json (compare_controls.py output)")
ap.add_argument("--main", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--repeats", type=int, default=50)
ap.add_argument("--gene-sets", default=os.path.join(ROOT, "resources", "msigdb_c2_cgp.gmt"))
ap.add_argument("--known", default=os.path.join(ROOT, "resources", "tcga_top_genes.csv"))
a = ap.parse_args()

ds = Dataset(a.data)
names = list(ds.class_names)
genes = np.array(ds.gene_names).astype(str)
Xte, yte = ds.split("test")
enr = Enrichment(read_gmt(a.gene_sets), genes)
ctl = Controls(enr, genes, names, Xte, yte, read_known_biomarkers(a.known), seed=2)
pat = {c: re.compile(k) for c, k in KEYWORDS.items()}
# how many signatures each class's keyword rule can match at all
matchable = {c: sum(bool(pat[c].search(n)) for n in enr.names) for c in names}


def concordant(sig):
    return [(c, s) for c, s in sig if pat[c].search(s)]


def analyse(sel, repeats):
    sel = ctl.restrict(sel)
    conc = concordant(ctl.stats(sel)["sig"])
    res = dict(concordant=len(conc), concordant_classes=sorted({c for c, _ in conc}), pairs=conc)
    for rule in ("bins", "nearest"):
        null = np.array([len(concordant(ctl.stats(ctl.matched(sel, rule))["sig"])) for _ in range(repeats)])
        res[f"{rule}_mean"] = float(null.mean())
        res[f"{rule}_p95"] = float(np.percentile(null, 95))
        res[f"{rule}_p"] = float((np.sum(null >= len(conc)) + 1) / (repeats + 1))
    return res


res = dict(keywords=KEYWORDS, matchable_signatures=matchable)
res["markers (threshold 0.5, filtered)"] = analyse(json.load(open(os.path.join(a.main, "markers_0.5.json"))), a.repeats)
print("main", {k: v for k, v in res["markers (threshold 0.5, filtered)"].items() if k != "pairs"}, flush=True)
for f in sorted(glob.glob(os.path.join(a.cmp, "selection_*.json"))):
    key = os.path.basename(f)[len("selection_"):-5]
    res[key] = analyse(json.load(open(f)), a.repeats if key.startswith("matched") else max(10, a.repeats // 2))
    print(key, {k: v for k, v in res[key].items() if k != "pairs"}, flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
