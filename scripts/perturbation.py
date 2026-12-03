"""Faithfulness of class-level gene rankings by perturbation.

    python scripts/perturbation.py --ckpt W --data D --main results/tcga33/grad_x_input_class_mean \
        --saliency results/tcga33/saliency_class_mean --controls results/tcga33/controls \
        --out results/tcga33/perturbation.json

For every test sample of class c, the k highest-ranked genes of c are replaced by their mean in the
training samples of all other classes (a value that occurs in real profiles, unlike zero), and the
change of the true-class logit, of the margin (true-class logit minus the largest other logit) and of
the accuracy is recorded. Rankings: gradient x input, integrated gradients, saliency, gradient x
input of an untrained network, mean and differential expression (training split), and
expression-matched random genes (for each gradient x input gene, a random gene among the ten closest
in class-mean expression rank; mean of three draws). Mitochondrially encoded genes are excluded from
every ranking. Works for raw and log-input checkpoints (perturbation is applied to raw FPKM).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pathway_tracing.data import Dataset  # noqa: E402
from pathway_tracing.model import load_checkpoint, prepare_input  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--main", required=True)
ap.add_argument("--saliency", required=True)
ap.add_argument("--controls", required=True, help="compare_controls.py output (ig_scores.npy, untrained_scores.npy)")
ap.add_argument("--out", required=True)
ap.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10, 20, 50, 100, 200])
ap.add_argument("--batch-size", type=int, default=64)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"

ds = Dataset(a.data)
names = list(ds.class_names)
C = len(names)
genes = np.array(ds.gene_names).astype(str)
Xte, yte = ds.split("test")
Xtr, ytr = ds.split("train")
ok_gene = ~np.char.startswith(genes, "MT-")
repl = np.stack([Xtr[ytr != j].mean(0) for j in range(C)]).astype(np.float32)   # other-class mean, raw FPKM
L_tr = np.log1p(np.clip(Xtr, 0, None))
mean_expr = np.stack([L_tr[ytr == j].mean(0) for j in range(C)])
de = np.zeros((C, len(genes)))
for j in range(C):
    inc = ytr == j
    pooled = np.sqrt((L_tr[inc].var(0) * (inc.sum() - 1) + L_tr[~inc].var(0) * ((~inc).sum() - 1)) / (len(L_tr) - 2)) + 1e-8
    de[j] = (L_tr[inc].mean(0) - L_tr[~inc].mean(0)) / pooled
del L_tr, Xtr
L_te = np.stack([np.log1p(np.clip(Xte[yte == j], 0, None)).mean(0) for j in range(C)])

model, _ = load_checkpoint(a.ckpt)
model = model.to(dev).eval()
rankings = {"gradient x input": np.load(os.path.join(a.main, "attributions.npz"))["scores"],
            "integrated gradients": np.load(os.path.join(a.controls, "ig_scores.npy")),
            "saliency": np.load(os.path.join(a.saliency, "attributions.npz"))["scores"],
            "gradient x input, untrained network": np.load(os.path.join(a.controls, "untrained_scores.npy"))[0].astype(np.float32),
            "mean expression": mean_expr, "differential expression": de}
kmax = max(a.ks)
order = {n: np.stack([np.argsort(-np.where(ok_gene, s[j], -np.inf), kind="stable")[:kmax] for j in range(C)])
         for n, s in rankings.items()}
rng = np.random.default_rng(0)


def matched_order(ref):
    """For each class, replace every gene of ``ref`` by one of the ten genes closest in expression rank."""
    out = np.zeros_like(ref)
    idx_ok = np.where(ok_gene)[0]
    for j in range(C):
        srt = idx_ok[np.argsort(L_te[j, idx_ok], kind="stable")]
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


def run(order_k):
    """order_k: (C, k) gene indices -> metrics over all test samples."""
    logit_d, margin_d, acc, flips, base_correct = [], [], [], 0, 0
    for s in range(0, len(Xte), a.batch_size):
        xb = Xte[s:s + a.batch_size].copy()
        yb = yte[s:s + a.batch_size]
        x0 = xb.copy()
        for i, c in enumerate(yb):
            g = order_k[c]
            xb[i, g] = repl[c, g]
        with torch.no_grad():
            z0 = model(torch.from_numpy(prepare_input(x0, model.cfg)).to(dev)).double().cpu().numpy()
            z1 = model(torch.from_numpy(prepare_input(xb, model.cfg)).to(dev)).double().cpu().numpy()
        ar = np.arange(len(yb))
        t0, t1 = z0[ar, yb], z1[ar, yb]
        o0 = np.where(np.eye(C, dtype=bool)[yb], -np.inf, z0).max(1)
        o1 = np.where(np.eye(C, dtype=bool)[yb], -np.inf, z1).max(1)
        logit_d += list(t0 - t1)
        margin_d += list((t0 - o0) - (t1 - o1))
        c0, c1 = z0.argmax(1) == yb, z1.argmax(1) == yb
        acc += list(c1)
        flips += int((c0 & ~c1).sum())
        base_correct += int(c0.sum())
    return dict(logit_drop=float(np.mean(logit_d)), margin_drop=float(np.mean(margin_d)),
                accuracy=float(np.mean(acc)), flipped_fraction=flips / max(base_correct, 1))


res = {"ks": a.ks, "methods": {}}
for name, o in order.items():
    res["methods"][name] = {}
    for k in a.ks:
        res["methods"][name][k] = run(o[:, :k])
        print(name, k, res["methods"][name][k], flush=True)
draws = [matched_order(order["gradient x input"]) for _ in range(3)]
res["methods"]["expression-matched random"] = {}
for k in a.ks:
    rs = [run(d[:, :k]) for d in draws]
    res["methods"]["expression-matched random"][k] = {m: float(np.mean([r[m] for r in rs])) for m in rs[0]}
    print("expression-matched random", k, res["methods"]["expression-matched random"][k], flush=True)
with torch.no_grad():
    base = np.concatenate([model(torch.from_numpy(prepare_input(Xte[s:s + a.batch_size], model.cfg)).to(dev)).argmax(1).cpu().numpy()
                           for s in range(0, len(Xte), a.batch_size)])
res["baseline_accuracy"] = float((base == yte).mean())
json.dump(res, open(a.out, "w"), indent=1)
print("->", a.out)
