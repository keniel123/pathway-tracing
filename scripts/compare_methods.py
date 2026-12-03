"""Controlled comparisons of gene-ranking and aggregation methods (Task A).

    python scripts/compare_methods.py --ckpt W --data D --main results/tcga33/grad_x_input_class_mean \
        --saliency results/tcga33/saliency_class_mean --out results/tcga33/comparisons

Part 1 -- size-matched gene rankings. For every cancer type c, each method selects the same
number k_c of annotated genes (k_c = the number of main gradient x input markers of c that occur
in the CGP universe; mitochondrially encoded genes excluded), and every selection goes through the
identical enrichment test, known-gene test and controls. Methods:
  * mean expression        top genes by mean log1p expression of c   (training split)
  * differential expr.     top genes by Cohen's d, c vs rest, log1p  (training split)
  * saliency               class-mean saliency                       (test split)
  * integrated gradients   class-mean IG, zero baseline              (test split)
  * gradient x input       class-mean gradient x input               (test split)
  * gradient x input, untrained network                              (test split)
Controls: uniform random genes from the universe, and expression-matched random genes (same
per-class expression bin as each gradient x input gene).
A second setting uses a fixed k = 50 genes for every type.

Part 2 -- aggregation strategies for gradient x input (threshold 0.5 + specificity filter):
predicted-class attribution grouped by true class (main), grouped by predicted class, restricted
to correctly classified samples, and true-class attribution grouped by true class.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pathway_tracing.attribution import attribute  # noqa: E402
from pathway_tracing.biology import (Enrichment, bh, read_gmt, read_known_biomarkers, select_markers,  # noqa: E402
                                     specific_markers)
from pathway_tracing.data import Dataset  # noqa: E402
from pathway_tracing.model import GeneTransformer, load_checkpoint  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--main", required=True, help="trace_pathways.py output of the main method")
ap.add_argument("--saliency", required=True, help="trace_pathways.py output with --method saliency")
ap.add_argument("--out", required=True)
ap.add_argument("--repeats", type=int, default=100)
ap.add_argument("--fixed-k", type=int, default=50)
ap.add_argument("--gene-sets", default=os.path.join(ROOT, "resources", "msigdb_c2_cgp.gmt"))
ap.add_argument("--known", default=os.path.join(ROOT, "resources", "tcga_top_genes.csv"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"

ds = Dataset(a.data)
names = list(ds.class_names)
C = len(names)
genes = np.array(ds.gene_names).astype(str)
Xte, yte = ds.split("test")
Xtr, ytr = ds.split("train")
gene_sets = read_gmt(a.gene_sets)
known = read_known_biomarkers(a.known)
enr = Enrichment(gene_sets, genes)
uni = np.array([g in enr.pos for g in genes]) & ~np.char.startswith(genes, "MT-")
rng = np.random.default_rng(0)


# ------------------------------------------------------------------ helpers
def evaluate(mk, random_repeats=0):
    """Enrichment, known-gene recovery (vs size-matched universe null) for a {class: genes} dict."""
    rows = enr.run(mk)
    p = np.array([r["p"] for r in rows])
    q = np.array([r["q"] for r in rows])
    obs = sum(len(set(m) & known.get(c, set())) for c, m in mk.items())
    pool = np.array(enr.universe)
    null = np.array([sum(len(set(rng.choice(pool, len([g for g in m if g in enr.pos]), replace=False))
                             & known.get(c, set())) for c, m in mk.items()) for _ in range(1000)])
    res = dict(n_genes=int(sum(map(len, mk.values()))), n_unique=len(set().union(*map(set, mk.values()))),
               fdr=int((q < .05).sum()), bonferroni=int((p * len(p) < .05).sum()),
               classes_fdr=sorted({r["cls"] for r in rows if r["q"] < .05}),
               known=int(obs), known_null=float(null.mean()), known_p=float((np.sum(null >= obs) + 1) / 1001))
    if random_repeats:
        rc = enr.random_control(mk, repeats=random_repeats)
        res["random_fdr_mean"] = float(np.mean(rc))
    return res


def top_k(scores, k):
    """scores (C, G) -> {class: top-k_c annotated, non-MT genes}."""
    out = {}
    for j, c in enumerate(names):
        if k[j] == 0:
            out[c] = []  # keep the class so that every analysis corrects over all 33 x 3,384 tests
            continue
        s = np.where(uni, scores[j], -np.inf)
        out[c] = list(genes[np.argsort(-s)[:k[j]]])
    return out


def jaccard(m1, m2):
    p1 = {(c, g) for c, v in m1.items() for g in v}
    p2 = {(c, g) for c, v in m2.items() for g in v}
    return len(p1 & p2) / max(len(p1 | p2), 1)


def class_scores(model, X, y, method, target_true=False, ig_steps=32, bs=16):
    """Per-class mean of max-normalised attributions; also the predicted-class / correct-only variants."""
    model = model.to(dev).eval()
    G = X.shape[1]
    by_true = np.zeros((C, G)); by_pred = np.zeros((C, G)); correct = np.zeros((C, G))
    n_true = np.zeros(C); n_pred = np.zeros(C); n_corr = np.zeros(C)
    preds = np.zeros(len(X), int)
    for s in range(0, len(X), bs):
        xb = torch.from_numpy(X[s:s + bs]).to(dev)
        tc = torch.from_numpy(y[s:s + bs]).to(dev) if target_true else None
        g, p = attribute(model, xb, method, target_class=tc, ig_steps=ig_steps)
        g, p = g.double().cpu().numpy(), p.cpu().numpy()
        preds[s:s + bs] = p
        for row, t, pp in zip(g, y[s:s + bs], p):
            by_true[t] += row; n_true[t] += 1
            by_pred[pp] += row; n_pred[pp] += 1
            if t == pp:
                correct[t] += row; n_corr[t] += 1

    def norm(m, n):
        m = m / np.maximum(n, 1)[:, None]
        mx = m.max(1, keepdims=True)
        return m / np.where(mx > 0, mx, 1)
    return dict(true=norm(by_true, n_true), pred=norm(by_pred, n_pred), correct=norm(correct, n_corr),
                acc=float((preds == y).mean()))


def markers_from(scores):
    raw = select_markers(scores, genes, names, 0.5, None)
    return specific_markers(raw, 3, True)[0]


res = {}
model, _ = load_checkpoint(a.ckpt)
main_mk = json.load(open(os.path.join(a.main, "markers_0.5.json")))
k_match = np.array([sum(g in enr.pos for g in main_mk.get(c, [])) for c in names])
print("k per class:", dict(zip(names, k_match.tolist())), flush=True)

# ------------------------------------------------------------------ rankings
L_tr = np.log1p(np.clip(Xtr, 0, None))
mean_expr = np.stack([L_tr[ytr == j].mean(0) for j in range(C)])
de = np.zeros((C, len(genes)))
for j in range(C):
    inc = ytr == j
    pooled = np.sqrt((L_tr[inc].var(0) * (inc.sum() - 1) + L_tr[~inc].var(0) * ((~inc).sum() - 1)) / (len(L_tr) - 2)) + 1e-8
    de[j] = (L_tr[inc].mean(0) - L_tr[~inc].mean(0)) / pooled
del L_tr
gxi_scores = np.load(os.path.join(a.main, "attributions.npz"))["scores"]
sal_scores = np.load(os.path.join(a.saliency, "attributions.npz"))["scores"]
print("integrated gradients ...", flush=True)
ig = class_scores(model, Xte, yte, "integrated_gradients")
np.save(os.path.join(a.out, "ig_scores.npy"), ig["true"].astype(np.float32))
print("untrained network ...", flush=True)
torch.manual_seed(0)
rand_model = GeneTransformer(model.cfg)
rnd = class_scores(rand_model, Xte, yte, "grad_x_input")
res["untrained_accuracy"] = rnd["acc"]
rankings = {"mean expression (train)": mean_expr, "differential expression (train)": de,
            "saliency": sal_scores, "integrated gradients": ig["true"], "gradient x input": gxi_scores,
            "gradient x input, untrained network": rnd["true"]}

# expression-matched random: per class, bin universe genes by mean expression of that class
L_te_mean = np.stack([np.log1p(np.clip(Xte[yte == j], 0, None)).mean(0) for j in range(C)])


def expression_matched(sel):
    out = {}
    for j, c in enumerate(names):
        if c not in sel:
            continue
        idx = np.where(uni)[0]
        e = L_te_mean[j, idx]
        edges = np.quantile(e, np.linspace(0, 1, 51))
        b = np.clip(np.searchsorted(edges, e, side="right") - 1, 0, 49)
        bin_of = dict(zip(genes[idx], b))
        chosen = []
        for g in sel[c]:
            cand = idx[(b == bin_of[g])]
            cand = cand[~np.isin(genes[cand], chosen)]
            chosen.append(genes[rng.choice(cand)])
        out[c] = chosen
    return out


for setting, k in [("matched", k_match), (f"fixed_{a.fixed_k}", np.full(C, a.fixed_k))]:
    print("setting", setting, flush=True)
    r = {}
    sel_gxi = top_k(gxi_scores, k)
    for name, sc in rankings.items():
        sel = top_k(sc, k)
        r[name] = evaluate(sel)
        r[name]["jaccard_vs_gxi"] = jaccard(sel, sel_gxi)
        json.dump(sel, open(os.path.join(a.out, f"selection_{setting}_{name.split(' (')[0].replace(' ', '_').replace(',', '')}.json"), "w"))
        print(" ", name, {kk: v for kk, v in r[name].items() if kk != "classes_fdr"}, flush=True)
    # controls
    uni_counts = enr.random_control(sel_gxi, repeats=a.repeats)
    em_fdr, em_known = [], []
    for _ in range(a.repeats):
        sel = expression_matched(sel_gxi)
        rows = enr.run(sel)
        em_fdr.append(int((np.array([x["q"] for x in rows]) < .05).sum()))
        em_known.append(sum(len(set(m) & known.get(c, set())) for c, m in sel.items()))
    r["random genes"] = dict(fdr_mean=float(np.mean(uni_counts)), fdr_max=int(np.max(uni_counts)))
    r["expression-matched random genes"] = dict(fdr_mean=float(np.mean(em_fdr)), fdr_max=int(np.max(em_fdr)),
                                                fdr_p95=float(np.percentile(em_fdr, 95)),
                                                known_mean=float(np.mean(em_known)))
    print("  random", r["random genes"], "expr-matched", r["expression-matched random genes"], flush=True)
    res[setting] = r

# ------------------------------------------------------------------ aggregation strategies
print("aggregation ...", flush=True)
gxi_pred = class_scores(model, Xte, yte, "grad_x_input")
gxi_true = class_scores(model, Xte, yte, "grad_x_input", target_true=True)
agg = {"predicted-class attribution, grouped by true class (main)": gxi_pred["true"],
       "predicted-class attribution, grouped by predicted class": gxi_pred["pred"],
       "predicted-class attribution, correctly classified only": gxi_pred["correct"],
       "true-class attribution, grouped by true class": gxi_true["true"]}
main_check = markers_from(gxi_pred["true"])
res["aggregation"] = {}
for name, sc in agg.items():
    mk = markers_from(sc)
    r = evaluate(mk, random_repeats=20)
    r["jaccard_vs_main"] = jaccard(mk, main_check)
    r["READ_markers"] = mk.get("READ", [])
    r["COAD_markers"] = mk.get("COAD", [])
    res["aggregation"][name] = r
    print(" ", name, {kk: v for kk, v in r.items() if kk != "classes_fdr"}, flush=True)

json.dump(res, open(os.path.join(a.out, "comparisons.json"), "w"), indent=1)
print("->", a.out)
