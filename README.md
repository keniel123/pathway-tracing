# Prediction-to-Pathway Tracing

**Explainable pan-cancer classification and biological interpretation of transcriptomic profiles.**

Keniel Peart, Joanna Grundy — University of Southampton

[Paper (arXiv, coming soon)](#citation) · [Project page](https://keniel123.github.io/pathway-tracing) · [Model weights](https://huggingface.co/keniel123/pathway-tracing)

<p align="center"><img src="docs/fig_pipeline.png" width="95%"></p>

Do gene-level explanations of a pan-cancer classifier identify biologically relevant
signatures, and how does the attribution method affect that evaluation? A 1D-convolution + self-attention
classifier reads all **60,660 genes** of a TCGA RNA-seq profile and predicts one of **33 tumour
types** (93.1% test accuracy, MCC 0.928) or 33 types plus normal tissue (93.6%, MCC 0.933).
Tuned linear models on principal components of log2 expression reach 93.7% on both tasks, so the
network is the object of the attribution analysis, not a more accurate classifier.
Per-sample attributions are averaged into tumour-type marker genes, tested for enrichment in 3,384
**MSigDB CGP** signatures, and compared at equal list size with **expression-matched random genes**,
mean- and differential-expression rankings, and the same attribution on **untrained networks**,
and tested for faithfulness by replacing the selected genes.

Main findings (Task A):

* **Gradient×input** and **integrated gradients** recover tissue-of-origin genes (KLK3/MSMB/ACP3 in
  prostate, ALB/APOA2 in liver, TG in thyroid, SFTPB in lung adenocarcinoma, PMEL in melanoma,
  KRT14/KRT17 in head and neck, CHGA in PCPG). The gradient×input markers give 54 signature
  associations at FDR < 0.05, against 14.9 expected from expression-matched random genes
  (nearest-expression-rank rule). **Plain saliency** gives none, also on log2 input.
* **Enrichment does not identify the trained model.** With the same specificity filter applied to
  every ranking, gradient×input on untrained networks (144 associations, mean of ten seeds) and a
  mean-expression ranking (156) also exceed their expression-matched nulls, including type-specific
  and tissue-concordant associations such as the prostate androgen-response signature.
* **Perturbation does.** With rankings computed on validation samples, replacing the ten top-ranked
  genes per type in test samples lowers the classification
  margin by 28.6 logits for gradient×input and 29.3 for integrated gradients, against 19.9 for an
  untrained network, 17.1 for mean expression, 11.4 for differential expression and < 1 for
  saliency and expression-matched random genes.
* **The explanations depend on the model.** Ten trained checkpoints share about a fifth of their
  class–marker pairs (mean Jaccard 0.20), and retraining from another random seed changes the lists
  about as much (0.23). One of four retrained seeds, the gradient×input markers of a log2-input model
  and a linear baseline do not exceed the expression-matched null. The recurring genes are lineage markers: the explanations mainly
  recover **tissue identity**.

| Ranking (matched size, 101 genes, same filter) | Unique to one type | Associations (expr.-matched null) | Tissue-concordant | Margin drop, top 10 |
|---|---|---|---|---|
| Gradient×input markers (used) | 74% | 54 (14.9) | 11 | 28.6 |
| Integrated gradients | 72% | 109 (25.1) | 14 | 29.3 |
| Saliency | 68% | 0 (0) | 0 | 0.2 |
| Gradient×input, untrained network | 50% | 141 (69.6) | 13 | 19.9 |
| Mean expression | 50% | 156 (72.2) | 14 | 17.1 |
| Differential expression | 90% | 4 (0.5) | 1 | 11.4 |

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

This reproduces the paper's stratified split exactly (49/21/30: 5,091 / 2,181 / 3,118 samples; one
sample with missing values falls in the validation split and is excluded).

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
python scripts/baselines.py --data $D --out results/baselines_tcga33.json                  # PCA + SVM / LR / RF

python scripts/compare_methods.py --ckpt $W --data $D --main results/tcga33/grad_x_input_class_mean \
    --saliency results/tcga33/saliency_class_mean --out results/tcga33/comparisons       # rankings at equal size
python scripts/compare_followup.py --data $D --cmp results/tcga33/comparisons \
    --main results/tcga33/grad_x_input_class_mean --out results/tcga33/comparisons/followup.json
python scripts/tissue_concordance.py --data $D --cmp results/tcga33/comparisons \
    --main results/tcga33/grad_x_input_class_mean --out results/tcga33/comparisons/concordance.json

for f in weights/grid33/*.pt; do      # stability over the 10 Task A grid checkpoints (converted with convert_legacy_checkpoint.py)
  python scripts/trace_pathways.py --ckpt $f --data $D --method grad_x_input \
      --out results/stability33/$(basename $f .pt); done
python scripts/stability.py --runs results/stability33/* --out results/tcga33/stability.json

python scripts/make_figures.py --results results/tcga33 --out figures
python scripts/make_paper_figures.py --results results --out figures
python scripts/make_revision_figures.py --results results --out figures
```

The same commands with `weights/gene_transformer_tcga34_normal.pt` and the cancer-plus-normal cache
(`all_types_with_normal_fpkm.csv`) reproduce the 34-class results in `results/tcga34/`. The
model-size grid (`results/grid/`) is produced by `evaluate.py` on each of the ten original
checkpoints per task. The split-strategy, cross-validation and FPKM/TPM comparisons in the appendix
of the paper were run with the original implementation of the training code.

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
  attribution.py   saliency / gradient×input / integrated gradients, class gene-effect scores
  biology.py       markers, specificity filter, known-gene check, CGP enrichment, random controls
scripts/           prepare_data, train, evaluate, baselines, trace_pathways, compare_methods,
                   compare_followup, tissue_concordance, stability, paper_analyses, make_*figures,
                   convert_legacy_checkpoint, download_weights
resources/         MSigDB C2 CGP gene sets (3,384) and per-type frequently mutated TCGA genes
results/tcga33/    all outputs used in the paper
```

## Notes and limitations

* The model reads **un-logged FPKM**; feed it data in the same units.
* Attributions describe what this model relies on, which is mostly tissue identity, not causal biology.
* Compare attribution-derived gene lists with expression-matched random genes and an untrained
  network, not only with uniform random genes: abundant genes alone produce many enrichments.
* Results are on TCGA only. This is a research tool for generating hypotheses, not a diagnostic.

## License

Code: MIT (see `LICENSE`). Model weights: trained on TCGA data, released for research use.
`resources/msigdb_c2_cgp.gmt` is derived from MSigDB (CC BY 4.0; Liberzon et al. 2011,
Subramanian et al. 2005).

## Citation

```bibtex
@article{peart2026pathwaytracing,
  title   = {Prediction-to-Pathway Tracing: Explainable Pan-Cancer Classification and
             Biological Interpretation of Transcriptomic Profiles},
  author  = {Peart, Keniel and Grundy, Joanna},
  journal = {arXiv preprint},
  year    = {2026}
}
```
