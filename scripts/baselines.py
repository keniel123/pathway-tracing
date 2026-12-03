"""Classical baselines on the same split as the transformer.

    python scripts/baselines.py --data cache/cancer_fpkm.npz --out results/baselines_tcga33.json

PCA (fit on the training split only) followed by a linear SVM, multinomial logistic regression or
a random forest; hyperparameters chosen on the validation split; test metrics reported once.
Both raw FPKM and log2(FPKM + 1) inputs are tried. Accuracy, MCC, macro F1 and weighted recall
are all reported (weighted recall equals accuracy by definition; it is listed as a check).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, recall_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pathway_tracing.data import Dataset  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--components", type=int, nargs="+", default=[50, 100, 200])
a = ap.parse_args()

ds = Dataset(a.data)
(Xtr, ytr), (Xva, yva), (Xte, yte) = ds.split("train"), ds.split("val"), ds.split("test")
grids = {"SVM (linear)": [dict(C=c) for c in (0.01, 0.1, 1.0)],
         "Logistic regression": [dict(C=c) for c in (0.01, 0.1, 1.0)],
         "Random forest": [dict(n_estimators=500, max_depth=d) for d in (None, 30)]}


def make(name, kw):
    if name.startswith("SVM"):
        return LinearSVC(dual=False, max_iter=5000, **kw)
    if name.startswith("Logistic"):
        return LogisticRegression(max_iter=5000, **kw)
    return RandomForestClassifier(n_jobs=-1, random_state=0, **kw)


def metrics(y, p):
    return dict(accuracy=accuracy_score(y, p), mcc=matthews_corrcoef(y, p),
                macro_f1=f1_score(y, p, average="macro"), weighted_recall=recall_score(y, p, average="weighted"))


out = {}
t0 = time.time()
for transform in ("raw", "log2"):
    f = ((lambda v: np.nan_to_num(v).astype(np.float32)) if transform == "raw" else
         (lambda v: np.log2(np.clip(np.nan_to_num(v), 0, None) + 1).astype(np.float32)))
    sc = StandardScaler().fit(f(Xtr))
    Ztr_full, Zva_full, Zte_full = sc.transform(f(Xtr)), sc.transform(f(Xva)), sc.transform(f(Xte))
    pca = PCA(max(a.components), svd_solver="randomized", random_state=0).fit(Ztr_full)
    # whiten the components so that the linear models converge quickly
    Ptr, Pva, Pte = pca.transform(Ztr_full), pca.transform(Zva_full), pca.transform(Zte_full)
    ps = StandardScaler().fit(Ptr)
    Ptr, Pva, Pte = ps.transform(Ptr), ps.transform(Pva), ps.transform(Pte)
    del Ztr_full, Zva_full, Zte_full
    print(f"[{time.time() - t0:6.0f}s] {transform}: PCA done", flush=True)
    for name, grid in grids.items():
        best = None
        for k in a.components:
            for kw in grid:
                m = make(name, kw).fit(Ptr[:, :k], ytr)
                va = accuracy_score(yva, m.predict(Pva[:, :k]))
                if best is None or va > best[0]:
                    best = (va, k, kw, m)
        va, k, kw, m = best
        r = metrics(yte, m.predict(Pte[:, :k]))
        r.update(val_accuracy=va, components=k, params={kk: v for kk, v in kw.items()})
        out[f"{name} | {transform}"] = r
        print(f"[{time.time() - t0:6.0f}s] {name:20s} {transform:4s} k={k:3d} {kw}  test acc {r['accuracy']:.4f}  mcc {r['mcc']:.4f}  "
              f"F1 {r['macro_f1']:.4f}", flush=True)
json.dump(out, open(a.out, "w"), indent=1)
