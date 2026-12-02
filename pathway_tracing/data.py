"""TCGA expression matrix loading and the train/val/test split used in the paper.

Expected CSV layout (as produced for the paper from GDC TCGA RNA-seq FPKM files):

    ,gene_name,sample_1,sample_2,...     <- header row
    0,TSPAN6,20.81,3.32,...              <- one row per gene (60,660 rows)
    ...
    60660,<label>,BRCA,LUAD,...          <- last row: TCGA project code per sample

Values are FPKM as downloaded (no log transform; the released model was trained on them).
The split replicates the original code exactly: a stratified 70/30 train+val/test split
(``random_state=69``) followed by a stratified 70/30 train/val split of the first part
(``random_state=21``), i.e. 49/21/30 overall.
"""
from __future__ import annotations

import os

import numpy as np


def load_tcga_csv(csv_path: str) -> dict:
    import pandas as pd
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(csv_path).T
    label_col = df.columns[-1]
    # class order = order of first appearance (same as the original code)
    labels = df[label_col].astype(object)
    class_list = list(pd.unique(labels))[1:]           # first entry belongs to the index row
    class_to_idx = {c: i for i, c in enumerate(class_list)}
    gene_names = np.array(df.iloc[1, :-1].values, dtype=str)
    X = df.iloc[2:, :-1]
    y = labels.iloc[2:].map(class_to_idx)
    X_tv, X_te, y_tv, _ = train_test_split(X, y, test_size=.30, stratify=y, random_state=69)
    X_tr, X_va, _, _ = train_test_split(X_tv, y_tv, test_size=.3, stratify=y_tv, random_state=21)
    return dict(X=np.asarray(X, dtype=np.float32), y=np.asarray(y, dtype=np.int64),
                sample_ids=np.array(X.index, dtype=str), gene_names=gene_names,
                class_names=np.array(class_list, dtype=str),
                train_ids=np.array(X_tr.index, dtype=str), val_ids=np.array(X_va.index, dtype=str),
                test_ids=np.array(X_te.index, dtype=str))


def save_cache(data: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, **data)


class Dataset:
    """In-memory view of a cached matrix with split accessors."""

    def __init__(self, cache_path: str):
        c = np.load(cache_path)
        self.X, self.y = c["X"], c["y"]
        self.gene_names, self.class_names = c["gene_names"], list(c["class_names"])
        index = {s: i for i, s in enumerate(c["sample_ids"])}
        self.splits = {s: np.array([index[i] for i in c[f"{s}_ids"]]) for s in ("train", "val", "test")}

    def split(self, name: str, drop_nan: bool = True):
        rows = np.concatenate([self.splits[k] for k in ("train", "val", "test")]) if name == "all" else self.splits[name]
        X, y = self.X[rows], self.y[rows]
        if drop_nan:
            ok = ~np.isnan(X).any(1)
            X, y = X[ok], y[ok]
        return X, y
