"""Per-sample gene attributions and class-level gene-effect scores.

Two attribution rules are provided:

* ``saliency``          |d z_c / d x_g|           (Simonyan et al., 2014)
* ``grad_x_input``      |x_g * d z_c / d x_g|     (Shrikumar et al., 2016)

where z_c is the logit of the predicted class. Each sample's attribution vector is divided
by its maximum, averaged over the samples of a class, and divided again by the class
maximum, giving a gene-effect score in [0, 1] per (class, gene).

On un-logged FPKM input, plain saliency is dominated by genes whose expression is near
zero (a small change to them is large relative to their value but biologically
meaningless); scaling by the input removes that effect. The paper uses gradient x input
and reports saliency as an ablation.
"""
from __future__ import annotations

import numpy as np
import torch

METHODS = ("saliency", "grad_x_input")


def attribute(model, x: torch.Tensor, method: str = "grad_x_input", target: str = "logit"):
    """x: (B, G). Returns (attr (B, G) max-normalised per row, predicted class (B,)).

    target="logit" differentiates the predicted-class logit; target="prob" differentiates its
    softmax probability, as the original evaluation code did (its model returned softmax
    outputs in eval mode)."""
    x = x.clone().requires_grad_(True)
    logits = model(x)
    pred = logits.argmax(1)
    out = torch.softmax(logits, 1) if target == "prob" else logits
    out.gather(1, pred[:, None]).sum().backward()
    g = x.grad.abs() if method == "saliency" else (x.grad * x).abs()
    g = g.detach()
    peak = g.amax(1, keepdim=True)
    g = torch.where(peak > 0, g / peak.clamp_min(1e-30), torch.zeros_like(g))
    return g, pred.detach()


def gene_effect_scores(model, X: np.ndarray, y: np.ndarray, n_classes: int, method: str = "grad_x_input",
                       batch_size: int = 16, device: str | None = None, threshold_hits=(0.5, 0.7, 0.9),
                       target: str = "logit"):
    """Class-level gene-effect scores.

    Returns dict with ``scores`` (C, G) in [0, 1], ``pred`` (N,), ``count`` (C,), and
    ``hits[t]`` (C, G): number of samples of each class whose own normalised attribution
    exceeds t (used by the per-sample "union" marker rule of the original analysis).
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    G = X.shape[1]
    total = np.zeros((n_classes, G), np.float64)
    count = np.zeros(n_classes, np.int64)
    hits = {t: np.zeros((n_classes, G), np.int32) for t in threshold_hits}
    preds = np.zeros(len(X), np.int64)
    for s in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[s:s + batch_size]).to(device)
        g, p = attribute(model, xb, method, target)
        g = g.double().cpu().numpy()
        preds[s:s + len(xb)] = p.cpu().numpy()
        for row, label in zip(g, y[s:s + batch_size]):
            if row.max() == 0:
                continue
            total[label] += row
            count[label] += 1
            for t in hits:
                hits[t][label] += row > t
    mean = total / np.maximum(count, 1)[:, None]
    scores = mean / np.where(mean.max(1, keepdims=True) > 0, mean.max(1, keepdims=True), 1)
    return dict(scores=scores.astype(np.float32), pred=preds, count=count, hits=hits)
