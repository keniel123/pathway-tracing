"""Classification metrics on a split.

    python scripts/evaluate.py --ckpt weights/gene_transformer_tcga33.pt --data data/tcga33_fpkm.npz \
        --out results/tcga33/metrics.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pathway_tracing.data import Dataset  # noqa: E402
from pathway_tracing.model import load_checkpoint, load_legacy_state_dict, prepare_input  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True, help="release checkpoint, or a legacy .pth (auto-detected)")
ap.add_argument("--data", required=True)
ap.add_argument("--split", default="test")
ap.add_argument("--out")
ap.add_argument("--batch-size", type=int, default=32)
a = ap.parse_args()

raw = torch.load(a.ckpt, map_location="cpu", weights_only=False)
model = load_legacy_state_dict(raw) if "config" not in raw else load_checkpoint(a.ckpt)[0]
ds = Dataset(a.data)
X, y = ds.split(a.split)  # the one sample with missing values is excluded, as everywhere else
X = prepare_input(X, model.cfg)
dev = "cuda" if torch.cuda.is_available() else "cpu"
model.to(dev).eval()
probs = []
with torch.no_grad():
    for s in range(0, len(X), a.batch_size):
        probs.append(torch.softmax(model(torch.from_numpy(X[s:s + a.batch_size]).to(dev)), 1).cpu().numpy())
probs = np.concatenate(probs)
pred = probs.argmax(1)
ok = np.isfinite(probs).all(1)
w = precision_recall_fscore_support(y, pred, average="weighted", zero_division=0)
m = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
res = dict(split=a.split, n=int(len(y)), config=model.cfg.__dict__,
           accuracy=accuracy_score(y, pred), mcc=matthews_corrcoef(y, pred),
           precision_weighted=w[0], recall_weighted=w[1], f1_weighted=w[2],
           precision_macro=m[0], recall_macro=m[1], f1_macro=m[2],
           auc_ovr_macro=roc_auc_score(y[ok], probs[ok], multi_class="ovr", labels=list(range(probs.shape[1]))),
           per_class=dict(zip(ds.class_names, precision_recall_fscore_support(y, pred, zero_division=0)[2].tolist())),
           confusion=confusion_matrix(y, pred, labels=list(range(len(ds.class_names)))).tolist(),
           class_names=ds.class_names)
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()
       if k not in ("per_class", "confusion", "class_names", "config")})
if a.out:
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
