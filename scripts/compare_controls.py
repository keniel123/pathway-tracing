"""Size-matched comparison of gene rankings with identical filtering and two expression-matched nulls.

    python scripts/compare_controls.py --ckpt W --data D --main results/tcga33/grad_x_input_class_mean \
        --saliency results/tcga33/saliency_class_mean --ig results/tcga33/comparisons/ig_scores.npy \
        --out results/tcga33/controls

Rankings: mean expression and differential expression (Cohen's d) of log(1+x) on the training split;
class-mean saliency, integrated gradients and gradient x input of the trained model (test split);
class-mean gradient x input of ``--seeds`` randomly initialised networks of the same architecture.
Every ranking selects the same number of universe genes per class, either k_c (the number of main
markers of class c in the universe) or a fixed k, once without and once with the specificity filter
of the main markers (no gene selected for more than three classes). Each selection is compared
with expression-matched random genes drawn by quantile bin and by nearest expression rank
(pathway_tracing.controls). Works for raw and log-input checkpoints.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pathway_tracing.attribution import gene_effect_scores  # noqa: E402
from pathway_tracing.biology import Enrichment, read_gmt, read_known_biomarkers  # noqa: E402
from pathway_tracing.controls import Controls, jaccard_pairs  # noqa: E402
from pathway_tracing.data import Dataset  # noqa: E402
from pathway_tracing.model import GeneTransformer, load_checkpoint, prepare_input  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--main", required=True, help="trace_pathways.py output (gradient x input, class mean)")
ap.add_argument("--saliency", required=True, help="trace_pathways.py output with --method saliency")
ap.add_argument("--ig", default="", help="saved class-mean integrated-gradients scores (.npy); computed if absent")
ap.add_argument("--out", required=True)
ap.add_argument("--seeds", type=int, default=10, help="randomly initialised networks")
ap.add_argument("--repeats", type=int, default=50, help="null draws for the matched-size setting")
ap.add_argument("--repeats-large", type=int, default=20, help="null draws for the fixed-k setting")
ap.add_argument("--fixed-k", type=int, default=50)
ap.add_argument("--gene-sets", default=os.path.join(ROOT, "resources", "msigdb_c2_cgp.gmt"))
ap.add_argument("--known", default=os.path.join(ROOT, "resources", "tcga_top_genes.csv"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
t0 = time.time()


def log(*m):
    print(f"[{time.time() - t0:6.0f}s]", *m, flush=True)


ds = Dataset(a.data)
names = list(ds.class_names)
C = len(names)
genes = np.array(ds.gene_names).astype(str)
Xte, yte = ds.split("test")
Xtr, ytr = ds.split("train")
enr = Enrichment(read_gmt(a.gene_sets), genes)
ctl = Controls(enr, genes, names, Xte, yte, read_known_biomarkers(a.known))
model, _ = load_checkpoint(a.ckpt)
Xin = prepare_input(Xte, model.cfg)

# ------------------------------------------------------------------ rankings
L_tr = np.log1p(np.clip(Xtr, 0, None))
mean_expr = np.stack([L_tr[ytr == j].mean(0) for j in range(C)])
de = np.zeros((C, len(genes)))
for j in range(C):
    inc = ytr == j
    pooled = np.sqrt((L_tr[inc].var(0) * (inc.sum() - 1) + L_tr[~inc].var(0) * ((~inc).sum() - 1)) / (len(L_tr) - 2)) + 1e-8
    de[j] = (L_tr[inc].mean(0) - L_tr[~inc].mean(0)) / pooled
del L_tr, Xtr

if a.ig and os.path.exists(a.ig):
    ig = np.load(a.ig)
else:
    log("integrated gradients")
    ig = gene_effect_scores(model, Xin, yte, C, method="integrated_gradients")["scores"]
    np.save(os.path.join(a.out, "ig_scores.npy"), ig.astype(np.float32))
untrained = []
for s in range(a.seeds):
    log("untrained network, seed", s)
    torch.manual_seed(s)
    r = gene_effect_scores(GeneTransformer(model.cfg), Xin, yte, C, method="grad_x_input")
    untrained.append(r["scores"])
np.save(os.path.join(a.out, "untrained_scores.npy"), np.stack(untrained).astype(np.float16))

rankings = {"mean expression": mean_expr, "differential expression": de,
            "saliency": np.load(os.path.join(a.saliency, "attributions.npz"))["scores"],
            "integrated gradients": ig,
            "gradient x input": np.load(os.path.join(a.main, "attributions.npz"))["scores"],
            "gradient x input, untrained network": untrained[0]}

main_mk = json.load(open(os.path.join(a.main, "markers_0.5.json")))
main_mk = ctl.restrict(main_mk)
k_match = np.array([len(main_mk[c]) for c in names])
log("k per class", dict(zip(names, k_match.tolist())))

res = dict(k_match=dict(zip(names, k_match.tolist())))
res["markers (threshold 0.5, filtered)"] = ctl.with_nulls(main_mk, a.repeats)
log("markers", res["markers (threshold 0.5, filtered)"])

for setting, k, reps in [("matched", k_match, a.repeats), (f"fixed_{a.fixed_k}", a.fixed_k, a.repeats_large)]:
    for filtered in (False, True):
        key = f"{setting}{'_filtered' if filtered else ''}"
        res[key] = {}
        ref = ctl.top_k(rankings["gradient x input"], k, filtered)
        for name, sc in rankings.items():
            sel = ctl.top_k(sc, k, filtered)
            r = ctl.with_nulls(sel, reps)
            r["jaccard_vs_gxi"] = jaccard_pairs(sel, ref)
            res[key][name] = r
            json.dump(sel, open(os.path.join(a.out, f"selection_{key}_{name.replace(' ', '_').replace(',', '')}.json"), "w"))
            log(key, name, {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in r.items()})
        # untrained networks: every seed, fewer null draws
        seeds = []
        for s, sc in enumerate(untrained):
            sel = ctl.top_k(sc, k, filtered)
            r = ctl.with_nulls(sel, max(10, reps // 5), rules=("nearest",))
            r["jaccard_vs_gxi"] = jaccard_pairs(sel, ref)
            r["jaccard_vs_seed0"] = jaccard_pairs(sel, ctl.top_k(untrained[0], k, filtered))
            seeds.append(r)
        res[key]["untrained seeds"] = seeds
        for m in ("assoc", "assoc_specific", "gene_specificity", "expr_percentile"):
            v = np.array([x[m] for x in seeds])
            log(key, "untrained seeds", m, f"mean {v.mean():.2f} sd {v.std(ddof=1):.2f} range {v.min():.2f}-{v.max():.2f}")
        json.dump(res, open(os.path.join(a.out, "controls.json"), "w"), indent=1)
log("->", a.out)
