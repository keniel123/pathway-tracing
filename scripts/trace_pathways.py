"""Prediction-to-pathway tracing: attributions -> markers -> known biomarkers -> CGP enrichment.

    python scripts/trace_pathways.py --ckpt weights/gene_transformer_tcga33.pt --data data/tcga33_fpkm.npz \
        --method grad_x_input --out results/tcga33/grad_x_input

Writes gene_effect_scores.npy, markers_<t>.json, enrichment.tsv and summary.json.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pathway_tracing.attribution import METHODS, gene_effect_scores  # noqa: E402
from pathway_tracing.biology import (Enrichment, gene_function_links, known_biomarker_recovery,  # noqa: E402
                                     read_gmt, read_known_biomarkers, select_markers, specific_markers)
from pathway_tracing.data import Dataset  # noqa: E402
from pathway_tracing.model import load_checkpoint, prepare_input  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--split", default="test")
ap.add_argument("--method", choices=METHODS, default="grad_x_input")
ap.add_argument("--target", choices=("logit", "prob"), default="logit",
                help="differentiate the predicted-class logit or its softmax probability (original code)")
ap.add_argument("--marker-rule", choices=("class_mean", "sample_union"), default="class_mean",
                help="class_mean: class gene-effect score > t (paper); sample_union: original per-sample rule")
ap.add_argument("--threshold", type=float, default=0.5, help="threshold used for enrichment")
ap.add_argument("--gene-sets", default=os.path.join(ROOT, "resources", "msigdb_c2_cgp.gmt"))
ap.add_argument("--known", default=os.path.join(ROOT, "resources", "tcga_top_genes.csv"))
ap.add_argument("--random-repeats", type=int, default=100)
ap.add_argument("--max-classes", type=int, default=3,
                help="drop genes that are markers of more than this many classes (0 = keep all)")
ap.add_argument("--keep-mito", action="store_true", help="keep mitochondrially encoded (MT-) genes")
ap.add_argument("--reuse", action="store_true", help="reuse attributions saved by a previous run in --out")
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

model, _ = load_checkpoint(a.ckpt)
ds = Dataset(a.data)
X, y = ds.split(a.split)
X = prepare_input(X, model.cfg)
C = len(ds.class_names)
cache = os.path.join(a.out, "attributions.npz")
if a.reuse and os.path.exists(cache):
    z = np.load(cache)
    res = dict(scores=z["scores"], pred=z["pred"], count=z["count"],
               hits={t: z[f"hits_{t}"] for t in (0.5, 0.7, 0.9)})
else:
    res = gene_effect_scores(model, X, y, C, method=a.method, target=a.target)
    np.savez_compressed(cache, scores=res["scores"], pred=res["pred"], count=res["count"],
                        **{f"hits_{t}": h for t, h in res["hits"].items()})
scores = res["scores"]
acc = float((res["pred"] == y).mean())
print(f"{a.method}: {len(X)} {a.split} samples, accuracy {acc:.6f}", flush=True)

gene_sets = read_gmt(a.gene_sets)
known = read_known_biomarkers(a.known)
summary = dict(method=a.method, marker_rule=a.marker_rule, split=a.split, n=int(len(X)), accuracy=acc,
               max_classes=a.max_classes, drop_mito=not a.keep_mito, thresholds={})
markers_at = {}
for t in (0.5, 0.7, 0.9):
    hits = res["hits"][t] if a.marker_rule == "sample_union" else None
    raw = select_markers(scores, ds.gene_names, ds.class_names, t, hits)
    mk, shared = raw, []
    if a.max_classes or not a.keep_mito:
        mk, shared = specific_markers(raw, a.max_classes or 10 ** 9, not a.keep_mito)
    markers_at[t] = mk
    rec = known_biomarker_recovery(mk, known)
    summary["thresholds"][str(t)] = dict(
        markers_total=sum(map(len, mk.values())), markers_unique=len(set().union(*map(set, mk.values()))),
        known_total=sum(map(len, rec.values())), known_unique=len(set().union(*map(set, rec.values()))),
        known_per_class={c: v for c, v in rec.items() if v},
        gene_function_links=gene_function_links(mk, gene_sets),
        unfiltered_total=sum(map(len, raw.values())), unfiltered_unique=len(set().union(*map(set, raw.values()))),
        removed_shared=shared)
    json.dump(mk, open(os.path.join(a.out, f"markers_{t}.json"), "w"), indent=0)
    print(t, {k: v for k, v in summary["thresholds"][str(t)].items() if k not in ("known_per_class", "removed_shared")}, flush=True)

enr = Enrichment(gene_sets, ds.gene_names)
mk = markers_at[a.threshold]

# Known-biomarker null: size-matched random genes drawn from the annotated (gene-set) universe,
# so that pseudogenes and other unannotated transcripts do not make the null artificially easy.
rng = np.random.default_rng(0)
pool = np.array(enr.universe)
mk_u = {c: [g for g in m if g in enr.pos] for c, m in mk.items()}
observed = sum(len(set(m) & known.get(c, set())) for c, m in mk_u.items())
null = np.array([sum(len(set(rng.choice(pool, len(m), replace=False)) & known.get(c, set())) for c, m in mk_u.items())
                 for _ in range(1000)])
summary["known_null"] = dict(observed=int(observed), mean=float(null.mean()), p95=float(np.percentile(null, 95)),
                             p_empirical=float((np.sum(null >= observed) + 1) / (len(null) + 1)))
rows = enr.run(mk)
rows.sort(key=lambda r: r["p"])
with open(os.path.join(a.out, "enrichment.tsv"), "w") as f:
    f.write("class\tgene_set\toverlap\tset_size\tp\tq_bh\n")
    for r in rows:
        if r["overlap"]:
            f.write(f"{r['cls']}\t{r['gene_set']}\t{r['overlap']}\t{r['set_size']}\t{r['p']:.3e}\t{r['q']:.3e}\n")
p = np.array([r["p"] for r in rows])
q = np.array([r["q"] for r in rows])
rand = enr.random_control(mk, repeats=a.random_repeats)
summary["enrichment"] = dict(
    threshold=a.threshold, universe=len(enr.universe), gene_sets=len(enr.names), tests=len(rows),
    markers_in_universe=int(sum(enr._indicator(g).sum() for g in mk.values())),
    p_lt_0_001=int((p < 1e-3).sum()), q_lt_0_05=int((q < .05).sum()), bonferroni_lt_0_05=int((p * len(p) < .05).sum()),
    classes_with_q_lt_0_05=sorted({r["cls"] for r in rows if r["q"] < .05}),
    random_q_lt_0_05=dict(mean=float(np.mean(rand)), max=int(np.max(rand)), repeats=len(rand)))
summary["top_genes"] = {c: [(str(ds.gene_names[i]), float(scores[j, i])) for i in np.argsort(-scores[j])[:15]]
                        for j, c in enumerate(ds.class_names)}
json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
print(summary["known_null"], {k: v for k, v in summary["enrichment"].items() if k != "classes_with_q_lt_0_05"})
