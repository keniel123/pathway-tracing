"""Convert a checkpoint written by the original training scripts into the release format.

    python scripts/convert_legacy_checkpoint.py --legacy saved_model1.pth --data data/tcga33_fpkm.npz \
        --out weights/gene_transformer_tcga33.pt
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pathway_tracing.data import Dataset  # noqa: E402
from pathway_tracing.model import load_legacy_state_dict, save_checkpoint  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--legacy", required=True)
ap.add_argument("--data", required=True, help="cache whose class/gene order the model was trained with")
ap.add_argument("--out", required=True)
ap.add_argument("--dropout", type=float, default=0.3)
a = ap.parse_args()

sd = torch.load(a.legacy, map_location="cpu", weights_only=True)
model = load_legacy_state_dict(sd, a.dropout)
ds = Dataset(a.data)
assert model.cfg.n_classes == len(ds.class_names), "checkpoint and dataset class counts differ"
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
save_checkpoint(model, a.out, ds.class_names, list(ds.gene_names), source=os.path.basename(a.legacy))
print(model.cfg, "->", a.out)
