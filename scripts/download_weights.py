"""Download the released model from the Hugging Face Hub into weights/.

    python scripts/download_weights.py
"""
import os
import shutil
import urllib.request

REPO = "keniel123/pathway-tracing"
FILES = ["gene_transformer_tcga33.pt", "gene_transformer_tcga34_normal.pt"]
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "weights")
os.makedirs(ROOT, exist_ok=True)

for name in FILES:
    dst = os.path.join(ROOT, name)
    if os.path.exists(dst):
        print("exists:", dst)
        continue
    try:
        from huggingface_hub import hf_hub_download
        shutil.copy(hf_hub_download(REPO, name), dst)
    except ImportError:
        url = f"https://huggingface.co/{REPO}/resolve/main/{name}"
        print("downloading", url)
        urllib.request.urlretrieve(url, dst)
    print("saved:", dst)
