"""Convert a TCGA expression CSV into the cached matrix + split used by every other script.

    python scripts/prepare_data.py --csv all_types_fpkm.csv --out data/tcga33_fpkm.npz

Reading and transposing the ~3.5 GB CSV takes a few minutes and ~20 GB of RAM; afterwards
everything loads from the .npz in seconds.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pathway_tracing.data import load_tcga_csv, save_cache  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

data = load_tcga_csv(a.csv)
save_cache(data, a.out)
print(f"{len(data['y'])} samples x {data['X'].shape[1]} genes, {len(data['class_names'])} classes; "
      f"train/val/test = {len(data['train_ids'])}/{len(data['val_ids'])}/{len(data['test_ids'])} -> {a.out}")
