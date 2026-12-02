# Prediction-to-Pathway Tracing

**An explainable transformer for pan-cancer classification, with a statistically controlled
trace from each prediction to genes and pathways.**

Keniel Peart, Joanna Grundy — University of Southampton

[Paper (arXiv, coming soon)](#citation) · [Project page](https://keniel123.github.io/pathway-tracing) · [Model weights](https://huggingface.co/keniel123/pathway-tracing)

<p align="center"><img src="docs/fig_architecture.png" width="95%"></p>

A 1D-convolution + self-attention classifier reads all **60,660 genes** of a TCGA RNA-seq
profile and predicts one of **33 tumour types** (93.1% test accuracy, MCC 0.928, macro AUC
0.994), or 33 types plus normal tissue (93.6%, MCC 0.933). Each prediction is traced with
**gradient×input** attributions, averaged per tumour type into a type × gene evidence matrix;
class-specific marker genes are tested for enrichment in 3,384 **MSigDB CGP** signatures with
Benjamini–Hochberg correction and **size-matched random gene-set controls**.

The markers are canonical lineage genes — KLK3/KLK2/MSMB/ACP3 (prostate), ALB/APOA2 (liver),
TG (thyroid), SFTPB (lung adenocarcinoma), PMEL (melanoma), KRT14/KRT17 (head & neck),
CHGA (PCPG) — and give 54 cancer-type–signature associations at FDR < 0.05 (60 with normal
tissue) against none for random gene sets, including androgen response in prostate cancer,
liver programmes in hepatic tumours and TGF-β/EMT in sarcoma.

**Design ablation** (Task A, threshold 0.5, same filter and controls):

| Attribution | Aggregation | Markers | Known genes (random) | FDR < 0.05 (random) |
|---|---|---|---|---|
| Saliency | per-sample union | 8,784 | 28 (48.3) | 0 (0) |
| Saliency | class mean | 1,132 | 3 (2.7) | 0 (0.02) |
| Gradient×input | per-sample union | 1,524 | 69 (60.1) | 425 (0.03) |
| **Gradient×input** | **class mean** (used) | **88** | **6 (2.5)** | **54 (0)** |

The aggregation rule sets how many markers are kept; the attribution rule decides whether they
carry signal. On un-logged FPKM, plain saliency favours barely expressed transcripts and its
markers are indistinguishable from random gene sets. See the paper for details and caveats.

## Install

```bash
git clone https://github.com/keniel123/pathway-tracing.git
cd pathway-tracing
pip install -r requirements.txt        # PyTorch >= 2.0, numpy, scipy, pandas, scikit-learn, matplotlib
python scripts/download_weights.py     # -> weights/gene_transformer_tcga33.pt (134 MB)
```

## Data

The model expects the TCGA expression matrix used in the paper: GDC TCGA RNA-seq **FPKM** values
(not log-transformed) for 60,660 genes, downloaded in June 2022 with
[TCGADownloader](https://github.com/vappiah/DataMiner). The CSV layout is one row per gene and one
column per sample, with the TCGA project code in the last row (see `pathway_tracing/data.py`).
TCGA data are public at the [GDC portal](https://portal.gdc.cancer.gov); we do not redistribute them.

```bash
python scripts/prepare_data.py --csv all_types_fpkm.csv --out data/tcga33_fpkm.npz
```

This reproduces the paper's stratified split exactly (49/21/30: 5,091 / 2,182 / 3,118 samples).

## Reproduce the paper

```bash
W=weights/gene_transformer_tcga33.pt; D=data/tcga33_fpkm.npz

python scripts/evaluate.py --ckpt $W --data $D --out results/tcga33/metrics.json         # classification

python scripts/trace_pathways.py --ckpt $W --data $D --method grad_x_input \
    --out results/tcga33/grad_x_input_class_mean                                        # main analysis
for m in saliency grad_x_input; do for r in class_mean sample_union; do              # design ablation
  python scripts/trace_pathways.py --ckpt $W --data $D --method $m --marker-rule $r \
      --out results/tcga33/${m}_${r}; done; done

python scripts/paper_analyses.py --ckpt $W --data $D \
    --trace results/tcga33/grad_x_input_class_mean --out results/tcga33/analyses         # t-SNE, discrimination, case study
python scripts/make_figures.py --results results/tcga33 --out figures
python scripts/make_paper_figures.py --results results --out figures
```

The same commands with `weights/gene_transformer_tcga34_normal.pt` and the cancer-plus-normal cache
(`all_types_with_normal_fpkm.csv`) reproduce the 34-class results in `results/tcga34/`. The
model-size grid (`results/grid/`) is produced by `evaluate.py` on each of the 20 original
checkpoints. The classical baselines, split-strategy, cross-validation and FPKM/TPM comparisons in
the paper were run with the original implementation of the training code.

Each tracing run writes `summary.json` (marker counts, known-gene recovery with its null,
enrichment counts with the random control, top genes per class), `markers_<t>.json` and the full
`enrichment.tsv` (all class–signature pairs with any overlap, with p and BH q). The outputs for
the released model are included in [`results/`](results), so every number in the paper can be
checked without re-running anything. A tracing run takes a few minutes on one GPU.

## Use on your own samples

```python
import torch
from pathway_tracing.model import load_checkpoint
from pathway_tracing.attribution import attribute

model, ckpt = load_checkpoint("weights/gene_transformer_tcga33.pt")
x = torch.tensor(expression_fpkm, dtype=torch.float32)[None]   # (1, 60660), genes in ckpt["gene_names"] order
probs = torch.softmax(model(x), 1)
print(ckpt["class_names"][probs.argmax()])

attr, pred = attribute(model, x, "grad_x_input")                # (1, 60660), max-normalised
top = attr[0].topk(10).indices
print([ckpt["gene_names"][i] for i in top])
```

## Train

```bash
python scripts/train.py --data data/tcga33_fpkm.npz --out weights/my_model.pt
```

Defaults reproduce the recipe of the released model (d=512, 4 heads, 1 layer, dropout 0.3, Adam
1e-4, batch size 1, 100 epochs, class-balanced sampling and class-weighted loss). The released
weights come from the original training code; `scripts/convert_legacy_checkpoint.py` converts such
checkpoints and was used to produce them (the converted model reproduces the original test
accuracy, 0.930725, exactly).

## Repository layout

```
pathway_tracing/
  model.py         classifier (conv compression -> self-attention -> MLP head), checkpoint I/O
  data.py          TCGA CSV loader and the paper's split
  attribution.py   saliency / gradient×input, class gene-effect scores
  biology.py       markers, specificity filter, known-gene check, CGP enrichment, random controls
scripts/           prepare_data, train, evaluate, trace_pathways, paper_analyses, make_figures,
                   make_paper_figures, convert_legacy_checkpoint, download_weights
resources/         MSigDB C2 CGP gene sets (3,384) and per-type frequently mutated TCGA genes
results/tcga33/    all outputs used in the paper
```

## Notes and limitations

* The model reads **un-logged FPKM**; feed it data in the same units.
* Attributions describe what this model relies on — mostly tissue identity — not causal biology.
* Results are on TCGA only. This is a research tool for generating hypotheses, not a diagnostic.

## License

Code: MIT (see `LICENSE`). Model weights: trained on TCGA data, released for research use.
`resources/msigdb_c2_cgp.gmt` is derived from MSigDB (CC BY 4.0; Liberzon et al. 2011,
Subramanian et al. 2005).

## Citation

```bibtex
@article{peart2026pathwaytracing,
  title   = {Prediction-to-Pathway Tracing: An Explainable Transformer for Pan-Cancer
             Classification and Biomarker Discovery},
  author  = {Peart, Keniel and Grundy, Joanna},
  journal = {arXiv preprint},
  year    = {2026}
}
```
