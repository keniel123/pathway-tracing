"""Near-duplicate profiles across the train / validation / test splits.

    python scripts/check_duplicates.py --data D --out results/duplicates_tcga33.json

The expression matrices distributed with this work carry anonymised sample names, so the TCGA
participant of each sample cannot be checked directly. As a proxy, this script computes, for every
validation and test sample, the largest Pearson correlation of its log2(x+1) profile (5,000 most
variable genes on the training split) with any training sample, and reports how many exceed
thresholds that are typical of technical replicates or aliquots of the same tissue. For reference it
reports the same nearest-neighbour statistic within the training split.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pathway_tracing.data import Dataset  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--genes", type=int, default=5000)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"

ds = Dataset(a.data)
f = lambda v: np.log2(np.clip(np.nan_to_num(v), 0, None) + 1).astype(np.float32)  # noqa: E731
Xtr, ytr = ds.split("train")
Ttr = f(Xtr)
del Xtr
keep = np.argsort(-Ttr.var(0))[:a.genes]


def z(T):
    T = torch.from_numpy(T[:, keep]).to(dev)
    T = T - T.mean(1, keepdim=True)
    return T / T.norm(dim=1, keepdim=True).clamp_min(1e-8)


Ztr = z(Ttr)


def nearest(Zq, exclude_self=False):
    best, arg = [], []
    for s in range(0, len(Zq), 512):
        r = Zq[s:s + 512] @ Ztr.T
        if exclude_self:
            r[torch.arange(r.shape[0]), torch.arange(s, s + r.shape[0])] = -2
        m, i = r.max(1)
        best.append(m.cpu().numpy()); arg.append(i.cpu().numpy())
    return np.concatenate(best), np.concatenate(arg)


res = {}
for split in ("train", "val", "test"):
    X, y = ds.split(split)
    b, i = nearest(Ztr if split == "train" else z(f(X)), exclude_self=(split == "train"))
    same = ytr[i] == y
    res[split] = dict(n=int(len(b)), median_max_r=float(np.median(b)),
                      **{f"n_r_gt_{t}": int((b > t).sum()) for t in (0.95, 0.98, 0.99, 0.995)},
                      n_r_gt_0_99_same_class=int(((b > 0.99) & same).sum()),
                      top5=[float(v) for v in np.sort(b)[-5:]])
    print(split, res[split], flush=True)
json.dump(res, open(a.out, "w"), indent=1)
