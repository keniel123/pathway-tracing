"""Gene-level attribution for the PCA + logistic-regression baseline (Task A).

    python scripts/lr_attribution.py --data D --main results/tcga33/grad_x_input_class_mean \
        --out results/tcga33/lr_attribution

The baseline (log2(x+1) -> standardise -> 200 principal components -> standardise -> multinomial
logistic regression, C = 0.1, as selected on the validation split) is linear in t = log2(x+1), so
its class-c logit is z_c(t) = sum_g W_cg t_g + b_c with W = A diag(1/s2) P diag(1/s1), where A holds
the logistic-regression coefficients, P the principal axes and s1, s2 the two standard deviations.
Two attributions follow:
  * coefficient magnitude |W_cg|, the linear analogue of plain saliency (the gradient of z_c);
  * gradient x input |W_cg t_g| for the predicted class, max-normalised per sample and averaged over
    the test samples of each class, as for the network.
Both rankings go through the same size-matched comparison and controls as the network.
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pathway_tracing.biology import Enrichment, read_gmt, read_known_biomarkers  # noqa: E402
from pathway_tracing.controls import Controls, jaccard_pairs  # noqa: E402
from pathway_tracing.data import Dataset  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--main", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--components", type=int, default=200)
ap.add_argument("--C", type=float, default=0.1)
ap.add_argument("--repeats", type=int, default=50)
ap.add_argument("--repeats-large", type=int, default=20)
ap.add_argument("--gene-sets", default=os.path.join(ROOT, "resources", "msigdb_c2_cgp.gmt"))
ap.add_argument("--known", default=os.path.join(ROOT, "resources", "tcga_top_genes.csv"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

ds = Dataset(a.data)
names = list(ds.class_names)
C = len(names)
genes = np.array(ds.gene_names).astype(str)
Xtr, ytr = ds.split("train")
Xte, yte = ds.split("test")
f = lambda v: np.log2(np.clip(np.nan_to_num(v), 0, None) + 1).astype(np.float32)  # noqa: E731
Ttr, Tte = f(Xtr), f(Xte)
del Xtr
s1 = StandardScaler().fit(Ttr)
pca = PCA(a.components, svd_solver="randomized", random_state=0).fit(s1.transform(Ttr))
Ptr = pca.transform(s1.transform(Ttr))
s2 = StandardScaler().fit(Ptr)
lr = LogisticRegression(C=a.C, max_iter=5000).fit(s2.transform(Ptr), ytr)
pred = lr.predict(s2.transform(pca.transform(s1.transform(Tte))))
acc = float((pred == yte).mean())
print("test accuracy", acc, flush=True)

scale1 = np.where(s1.scale_ > 0, s1.scale_, 1.0)
W = (lr.coef_ / s2.scale_[None, :]) @ pca.components_ / scale1[None, :]          # (C, G)
# sanity check: the linear map reproduces the classifier's decisions (intercepts do not depend on genes)
dec = lr.decision_function(s2.transform(pca.transform(s1.transform(Tte))))
lin = Tte @ W.T
print("max |(decision - linear) - row constant|:", float(np.abs((dec - lin) - (dec - lin).mean(0)).max()), flush=True)

absW = np.abs(W)
coef_scores = absW / absW.max(1, keepdims=True)
total = np.zeros((C, len(genes)))
count = np.zeros(C)
for i in range(len(Tte)):
    g = np.abs(W[pred[i]] * Tte[i])
    if g.max() > 0:
        total[yte[i]] += g / g.max()
        count[yte[i]] += 1
gxi = total / np.maximum(count, 1)[:, None]
gxi = gxi / np.where(gxi.max(1, keepdims=True) > 0, gxi.max(1, keepdims=True), 1)
np.savez_compressed(os.path.join(a.out, "lr_scores.npz"), coefficient=coef_scores.astype(np.float32),
                    grad_x_input=gxi.astype(np.float32))

enr = Enrichment(read_gmt(a.gene_sets), genes)
ctl = Controls(enr, genes, names, Xte, yte, read_known_biomarkers(a.known))
main_mk = ctl.restrict(json.load(open(os.path.join(a.main, "markers_0.5.json"))))
k_match = np.array([len(main_mk[c]) for c in names])
net = np.load(os.path.join(a.main, "attributions.npz"))["scores"]
res = dict(test_accuracy=acc, top_genes={})
for nm, sc in (("coefficient", coef_scores), ("gradient x input", gxi)):
    res["top_genes"][nm] = {c: list(genes[np.argsort(-np.where(np.char.startswith(genes, "MT-"), -np.inf, sc[j]))[:10]])
                            for j, c in enumerate(names)}
for setting, k, reps in [("matched", k_match, a.repeats), ("fixed_50", 50, a.repeats_large)]:
    for filtered in (False, True):
        key = f"{setting}{'_filtered' if filtered else ''}"
        res[key] = {}
        ref = ctl.top_k(net, k, filtered)
        for nm, sc in (("LR coefficient", coef_scores), ("LR gradient x input", gxi)):
            sel = ctl.top_k(sc, k, filtered)
            r = ctl.with_nulls(sel, reps)
            r["jaccard_vs_network_gxi"] = jaccard_pairs(sel, ref)
            res[key][nm] = r
            print(key, nm, {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in r.items()}, flush=True)
        json.dump(res, open(os.path.join(a.out, "lr_attribution.json"), "w"), indent=1)
print("->", a.out)
