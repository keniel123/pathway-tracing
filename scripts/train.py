"""Train the gene-expression transformer.

    python scripts/train.py --data data/tcga33_fpkm.npz --out weights/my_model.pt

Defaults reproduce the recipe of the released checkpoint: d=512, 4 heads, 1 encoder layer,
dropout 0.3, Adam (lr 1e-4), batch size 1, 100 epochs, class-balanced sampling with a
class-weighted cross-entropy. The checkpoint with the best validation accuracy is kept and,
with --metrics-out, scored once on the test split. Re-training does not give bit-identical
weights to the released ones.

Split options (used for the robustness experiments in the paper):
    --split paper        the 49/21/30 split stored in the data cache (default)
    --split 60_20_20 | 70_20_10 | 80_10_10   stratified train/val/test re-splits (seed 0)
    --split cv --fold k  stratified 5-fold CV: fold k is the test set, 15% of the rest is val
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef, precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pathway_tracing.data import Dataset  # noqa: E402
from pathway_tracing.model import GeneTransformer, ModelConfig, load_checkpoint, prepare_input, save_checkpoint  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--dim", type=int, default=512)
ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--layers", type=int, default=1, help="self-attention layers (0 = attention-free: conv + MLP head)")
ap.add_argument("--dropout", type=float, default=0.3)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--patience", type=int, default=0, help="stop after this many epochs without val gain (0 = off)")
ap.add_argument("--batch-size", type=int, default=1)
ap.add_argument("--label-smoothing", type=float, default=0.0)
ap.add_argument("--no-balancing", action="store_true", help="plain sampling and unweighted loss")
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--split", default="paper", choices=["paper", "60_20_20", "70_20_10", "80_10_10", "cv"])
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--metrics-out", default="", help="write test metrics of the best checkpoint here")
ap.add_argument("--log-input", action="store_true", help="train on log2(FPKM + 1) instead of raw FPKM")
ap.add_argument("--max-train", type=int, default=0, help="debug: cap the number of training samples")
a = ap.parse_args()

torch.manual_seed(a.seed)
np.random.seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
ds = Dataset(a.data)
C = len(ds.class_names)

if a.split == "paper":
    Xtr, ytr = ds.split("train")
    Xva, yva = ds.split("val")
    Xte, yte = ds.split("test")
else:
    idx = np.where(~np.isnan(ds.X).any(1))[0]
    y_all = ds.y[idx]
    if a.split == "cv":
        skf = StratifiedKFold(a.folds, shuffle=True, random_state=0)
        tv, te = list(skf.split(idx, y_all))[a.fold]
        tr, va = train_test_split(tv, test_size=0.15, stratify=y_all[tv], random_state=0)
    else:
        p_tr, p_va, p_te = (int(v) / 100 for v in a.split.split("_"))
        tv, te = train_test_split(np.arange(len(idx)), test_size=p_te, stratify=y_all, random_state=0)
        tr, va = train_test_split(tv, test_size=p_va / (p_tr + p_va), stratify=y_all[tv], random_state=0)
    Xtr, ytr = ds.X[idx[tr]], ds.y[idx[tr]]
    Xva, yva = ds.X[idx[va]], ds.y[idx[va]]
    Xte, yte = ds.X[idx[te]], ds.y[idx[te]]
if a.max_train:
    Xtr, ytr = Xtr[:a.max_train], ytr[:a.max_train]
print(f"split {a.split}{'/' + str(a.fold) if a.split == 'cv' else ''}: "
      f"train {len(ytr)}  val {len(yva)}  test {len(yte)}", flush=True)

cfg = ModelConfig(Xtr.shape[1], C, a.dim, a.heads, a.layers, a.dropout, a.log_input)
Xtr, Xva, Xte = (prepare_input(np.nan_to_num(v), cfg) for v in (Xtr, Xva, Xte))
counts = np.bincount(ytr, minlength=C).astype(np.float64)
class_w = torch.tensor(1.0 / np.maximum(counts, 1), dtype=torch.float32)
train_set = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
if a.no_balancing:
    loader = DataLoader(train_set, batch_size=a.batch_size, shuffle=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)
else:
    sampler = WeightedRandomSampler(class_w[ytr].double(), num_samples=len(ytr), replacement=True)
    loader = DataLoader(train_set, batch_size=a.batch_size, sampler=sampler)
    criterion = nn.CrossEntropyLoss(weight=class_w.to(dev), label_smoothing=a.label_smoothing)

model = GeneTransformer(cfg).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=a.lr)


@torch.no_grad()
def predict(net, X):
    net.eval()
    out = []
    for s in range(0, len(X), 64):
        out.append(net(torch.from_numpy(X[s:s + 64]).to(dev)).argmax(1).cpu().numpy())
    return np.concatenate(out)


best, best_epoch, history, t0 = -1.0, 0, [], time.time()
for epoch in range(a.epochs):
    model.train()
    total = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(dev), yb.to(dev)
        loss = criterion(model(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(xb)
    val = float((predict(model, Xva) == yva).mean())
    history.append(dict(epoch=epoch + 1, train_loss=total / len(train_set), val_accuracy=val))
    print(f"epoch {epoch + 1:3d}  train loss {total / len(train_set):.4f}  val acc {val:.4f}", flush=True)
    if val > best:
        best, best_epoch = val, epoch + 1
        save_checkpoint(model, a.out, ds.class_names, list(ds.gene_names), epoch=epoch + 1, val_accuracy=val)
    elif a.patience and epoch + 1 - best_epoch >= a.patience:
        print(f"early stop at epoch {epoch + 1}")
        break
print(f"best val acc {best:.4f} (epoch {best_epoch}) -> {a.out}")

if a.metrics_out:
    net, _ = load_checkpoint(a.out)
    pred = predict(net.to(dev), np.nan_to_num(Xte))
    w = precision_recall_fscore_support(yte, pred, average="weighted", zero_division=0)
    res = dict(args=vars(a), n_train=len(ytr), n_val=len(yva), n_test=len(yte), best_epoch=best_epoch,
               val_accuracy=best, accuracy=accuracy_score(yte, pred), mcc=matthews_corrcoef(yte, pred),
               precision_weighted=w[0], recall_weighted=w[1], f1_weighted=w[2],
               f1_macro=f1_score(yte, pred, average="macro", zero_division=0),
               minutes=(time.time() - t0) / 60, history=history)
    os.makedirs(os.path.dirname(os.path.abspath(a.metrics_out)), exist_ok=True)
    json.dump(res, open(a.metrics_out, "w"), indent=1)
    print("test", {k: round(v, 4) for k, v in res.items() if isinstance(v, float)})
