"""Perturbation faithfulness with rankings and evaluation on disjoint samples.

    python scripts/perturbation_heldout.py --ckpt W --data D --out results/tcga33/perturbation_heldout.json

All model-based rankings (gradient x input, integrated gradients, saliency, gradient x input of an
untrained network, seed 0) are computed on the validation split; mean and differential expression on
the training split. Perturbation is applied to the test split only: for every test sample of class c,
the k highest-ranked genes of c are replaced by their mean in the training samples of all other
classes, and the decrease of the margin (true-class logit minus the largest other logit) is recorded.
Expression-matched random genes: for each gradient x input gene, one of the ten genes closest in
validation class-mean expression rank (three draws). Mitochondrially encoded genes are excluded.

Reported per ranking and k: sample-averaged and class-averaged (macro) margin decrease, accuracy,
and 95% bootstrap intervals over test samples (stratified by class); paired bootstrap intervals for
the difference between gradient x input and every other ranking.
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
from pathway_tracing.data import Dataset  # noqa: E402
from pathway_tracing.model import GeneTransformer, load_checkpoint, prepare_input  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10, 20, 50, 100, 200])
ap.add_argument("--batch-size", type=int, default=64)
ap.add_argument("--boot", type=int, default=1000)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.time()


def log(*m):
    print(f"[{time.time() - T0:7.0f}s]", *m, flush=True)


ds = Dataset(a.data)
names = list(ds.class_names)
C = len(names)
genes = np.array(ds.gene_names).astype(str)
ok_gene = ~np.char.startswith(genes, "MT-")
Xtr, ytr = ds.split("train")
Xva, yva = ds.split("val")
Xte, yte = ds.split("test")
repl = np.stack([Xtr[ytr != j].mean(0) for j in range(C)]).astype(np.float32)
L_tr = np.log1p(np.clip(Xtr, 0, None))
mean_expr = np.stack([L_tr[ytr == j].mean(0) for j in range(C)])
de = np.zeros((C, len(genes)))
for j in range(C):
    inc = ytr == j
    pooled = np.sqrt((L_tr[inc].var(0) * (inc.sum() - 1) + L_tr[~inc].var(0) * ((~inc).sum() - 1)) / (len(L_tr) - 2)) + 1e-8
    de[j] = (L_tr[inc].mean(0) - L_tr[~inc].mean(0)) / pooled
del L_tr, Xtr
L_va = np.stack([np.log1p(np.clip(Xva[yva == j], 0, None)).mean(0) for j in range(C)])

model, _ = load_checkpoint(a.ckpt)
model = model.to(dev).eval()
Xin = prepare_input(Xva, model.cfg)
rankings = {}
for m, lab in (("grad_x_input", "gradient x input"), ("integrated_gradients", "integrated gradients"), ("saliency", "saliency")):
    log("validation attributions:", lab)
    rankings[lab] = gene_effect_scores(model, Xin, yva, C, method=m)["scores"]
log("validation attributions: untrained network")
torch.manual_seed(0)
rankings["gradient x input, untrained network"] = gene_effect_scores(GeneTransformer(model.cfg), Xin, yva, C, method="grad_x_input")["scores"]
model = model.to(dev).eval()
del Xin
rankings["mean expression"] = mean_expr
rankings["differential expression"] = de
kmax = max(a.ks)
order = {n: np.stack([np.argsort(-np.where(ok_gene, s[j], -np.inf), kind="stable")[:kmax] for j in range(C)])
         for n, s in rankings.items()}
rng = np.random.default_rng(0)


def matched_order(ref):
    out = np.zeros_like(ref)
    idx_ok = np.where(ok_gene)[0]
    for j in range(C):
        srt = idx_ok[np.argsort(L_va[j, idx_ok], kind="stable")]
        pos = np.empty(len(genes), int)
        pos[srt] = np.arange(len(srt))
        taken = set(ref[j].tolist())
        for t, g in enumerate(ref[j]):
            r = pos[g]
            cand = []
            for d in range(1, len(srt)):
                for s in (-d, d):
                    if 0 <= r + s < len(srt) and srt[r + s] not in taken:
                        cand.append(srt[r + s])
                if len(cand) >= 10:
                    break
            pick = cand[rng.integers(min(10, len(cand)))]
            taken.add(pick)
            out[j, t] = pick
    return out


def logits(X):
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(prepare_input(X[s:s + a.batch_size], model.cfg)).to(dev)).double().cpu().numpy()
                               for s in range(0, len(X), a.batch_size)])


z0 = logits(Xte)
ar = np.arange(len(yte))
other = np.eye(C, dtype=bool)[yte]
m0 = z0[ar, yte] - np.where(other, -np.inf, z0).max(1)


def run(order_k):
    """Per-sample margin decrease and correctness after perturbation."""
    md, corr = np.zeros(len(yte)), np.zeros(len(yte), bool)
    for s in range(0, len(Xte), a.batch_size):
        xb = Xte[s:s + a.batch_size].copy()
        yb = yte[s:s + a.batch_size]
        for i, c in enumerate(yb):
            g = order_k[c]
            xb[i, g] = repl[c, g]
        with torch.no_grad():
            z1 = model(torch.from_numpy(prepare_input(xb, model.cfg)).to(dev)).double().cpu().numpy()
        r = np.arange(len(yb))
        m1 = z1[r, yb] - np.where(np.eye(C, dtype=bool)[yb], -np.inf, z1).max(1)
        md[s:s + len(yb)] = m0[s:s + len(yb)] - m1
        corr[s:s + len(yb)] = z1.argmax(1) == yb
    return md, corr


cls_idx = [np.where(yte == j)[0] for j in range(C)]
boot_idx = [np.concatenate([rng.choice(ix, len(ix)) for ix in cls_idx if len(ix)]) for _ in range(a.boot)]


def macro(v, idx=None):
    yy = yte if idx is None else yte[idx]
    vv = v if idx is None else v[idx]
    return float(np.mean([vv[yy == j].mean() for j in range(C) if (yy == j).any()]))


def summarise(md, corr):
    bs = np.array([md[i].mean() for i in boot_idx])
    bm = np.array([macro(md, i) for i in boot_idx])
    return dict(margin_drop=float(md.mean()), margin_drop_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                margin_drop_macro=macro(md), margin_drop_macro_ci=[float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
                accuracy=float(corr.mean()))


res = {"ks": a.ks, "baseline_accuracy": float((z0.argmax(1) == yte).mean()), "methods": {}, "difference_vs_gxi": {}}
per = {}
for name, o in order.items():
    res["methods"][name] = {}
    per[name] = {}
    for k in a.ks:
        md, corr = run(o[:, :k])
        per[name][k] = md
        res["methods"][name][k] = summarise(md, corr)
        log(name, k, {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in res["methods"][name][k].items()})
draws = [matched_order(order["gradient x input"]) for _ in range(3)]
res["methods"]["expression-matched random"] = {}
per["expression-matched random"] = {}
for k in a.ks:
    outs = [run(d[:, :k]) for d in draws]
    md = np.mean([o[0] for o in outs], 0)
    corr = np.mean([o[1] for o in outs], 0)
    per["expression-matched random"][k] = md
    res["methods"]["expression-matched random"][k] = summarise(md, corr)
    log("expression-matched random", k, res["methods"]["expression-matched random"][k])
for name in per:
    if name == "gradient x input":
        continue
    res["difference_vs_gxi"][name] = {}
    for k in a.ks:
        d = per["gradient x input"][k] - per[name][k]
        bs = np.array([d[i].mean() for i in boot_idx])
        res["difference_vs_gxi"][name][k] = dict(mean=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
json.dump(res, open(a.out, "w"), indent=1)
log("->", a.out)
