"""Gene-expression classifier: 1D convolutional compression -> self-attention encoder -> MLP head.

Shapes for a batch of B samples with G genes, h channels/heads and model width d:

    x (B, G)
      -> features : conv1d(k=h) -> ReLU -> conv1d(k=h) -> ReLU -> dropout -> maxpool(10, stride 1)
                    -> linear projection of every channel to d          (B, h, d)
      -> encoder  : L pre-norm residual self-attention blocks over the h channel tokens,
                    final LayerNorm                                       (B, h, d)
      -> head     : flatten -> linear -> 2x [ReLU, linear, dropout] (shared weights) -> ReLU
                    -> linear to class logits                             (B, C)

The number of convolution channels equals the number of attention heads, so the encoder
attends over h tokens (4 in the released model), each a d-dimensional summary of the
whole expression profile produced by one convolution channel.

This is a cleaned re-implementation of the original training code. It is numerically
identical to it (see ``load_legacy_state_dict``) except that it always returns logits;
apply ``softmax`` yourself for probabilities.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

N_GENES = 60660


@dataclass
class ModelConfig:
    n_genes: int = N_GENES
    n_classes: int = 33
    dim: int = 512
    heads: int = 4
    layers: int = 1
    dropout: float = 0.3
    log_input: bool = False   # inputs are log2(FPKM + 1); see prepare_input


def prepare_input(X, cfg: "ModelConfig"):
    """Apply the input transform a checkpoint was trained with (numpy or torch)."""
    if not cfg.log_input:
        return X
    if isinstance(X, torch.Tensor):
        return torch.log2(X.clamp_min(0) + 1)
    import numpy as np
    return np.log2(np.clip(X, 0, None) + 1).astype(np.float32)


class ConvFeatures(nn.Module):
    """Two 1D convolutions over the gene axis, then a per-channel projection to ``dim``."""

    def __init__(self, n_genes: int, dim: int, channels: int, dropout: float):
        super().__init__()
        k = channels  # kernel size equals channel count in the original design
        self.conv1 = nn.Conv1d(1, channels, kernel_size=k)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=k)
        self.dropout = nn.Dropout(dropout)
        self.pool = nn.MaxPool1d(kernel_size=10, stride=1)
        length = n_genes - 2 * (k - 1) - 9
        self.proj = nn.Linear(length, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)                       # (B, 1, G)
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = self.pool(self.dropout(x))
        return self.proj(x)                      # (B, h, d)


class SelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        assert dim % heads == 0
        self.heads, self.head_dim = heads, dim // heads
        self.q, self.k, self.v = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.last_attention: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q, k, v = (f(x).view(b, t, self.heads, self.head_dim).transpose(1, 2) for f in (self.q, self.k, self.v))
        att = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(self.head_dim), dim=-1)
        self.last_attention = att.detach()
        y = (self.attn_dropout(att) @ v).transpose(1, 2).reshape(b, t, -1)
        return self.out(y)


class EncoderBlock(nn.Module):
    """Pre-norm residual self-attention (the original has no feed-forward sublayer)."""

    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = SelfAttention(dim, heads, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dropout(self.attn(self.norm(x)))


class Encoder(nn.Module):
    def __init__(self, dim: int, heads: int, layers: int, dropout: float):
        super().__init__()
        self.blocks = nn.ModuleList([EncoderBlock(dim, heads, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class Head(nn.Module):
    def __init__(self, in_dim: int, dim: int, n_classes: int, dropout: float):
        super().__init__()
        self.fc_in = nn.Linear(in_dim, dim)
        self.fc_hidden = nn.Linear(dim, dim)   # applied twice with shared weights, as in the original
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc_in(x.flatten(1))
        for _ in range(2):
            x = self.dropout(self.fc_hidden(torch.relu(x)))
        return self.fc_out(torch.relu(x))


class GeneTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.features = ConvFeatures(cfg.n_genes, cfg.dim, cfg.heads, cfg.dropout)
        self.encoder = Encoder(cfg.dim, cfg.heads, cfg.layers, cfg.dropout)
        self.head = Head(cfg.heads * cfg.dim, cfg.dim, cfg.n_classes, cfg.dropout)
        for name, p in self.encoder.named_parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, n_genes) expression values -> (B, n_classes) logits."""
        return self.head(self.encoder(self.features(x)))


# --------------------------------------------------------------------------- checkpoints

def save_checkpoint(model: GeneTransformer, path: str, class_names: list[str], gene_names: list[str], **meta):
    torch.save({"config": asdict(model.cfg), "state_dict": model.state_dict(),
                "class_names": list(class_names), "gene_names": list(gene_names), "meta": meta}, path)


def load_checkpoint(path: str, map_location="cpu") -> tuple[GeneTransformer, dict]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = GeneTransformer(ModelConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt


_LEGACY = [
    ("modelA.layer1.", "features.conv1."), ("modelA.layer2.", "features.conv2."), ("modelA.fc2.", "features.proj."),
    ("modelB.encoder.norm.", "encoder.norm."),
    ("modelC.fc1.", "head.fc_in."), ("modelC.regularization.1.", "head.fc_hidden."), ("modelC.fc2.", "head.fc_out."),
]


def load_legacy_state_dict(sd: dict, dropout: float = 0.3) -> GeneTransformer:
    """Build a model from a checkpoint written by the original training scripts."""
    heads = sd["modelA.layer1.weight"].shape[0]
    n_classes, dim = sd["modelC.fc2.weight"].shape
    layers = len({k.split(".")[3] for k in sd if k.startswith("modelB.encoder.encoder_layers.")})
    n_genes = sd["modelA.fc2.weight"].shape[1] + 2 * (heads - 1) + 9
    model = GeneTransformer(ModelConfig(n_genes, n_classes, dim, heads, layers, dropout))
    new = {}
    for k, v in sd.items():
        if k.startswith("modelB.src_embedding."):
            continue  # allocated but never used by the original forward pass
        if k.startswith("modelB.encoder.encoder_layers."):
            parts = k.split(".")
            i, rest = parts[3], ".".join(parts[4:])
            rest = (rest.replace("sublayers.0.norm.", "norm.")
                        .replace("multi_headed_attention.qkv_nets.0.", "attn.q.")
                        .replace("multi_headed_attention.qkv_nets.1.", "attn.k.")
                        .replace("multi_headed_attention.qkv_nets.2.", "attn.v.")
                        .replace("multi_headed_attention.out_projection_net.", "attn.out."))
            new[f"encoder.blocks.{i}.{rest}"] = v
            continue
        for old, nw in _LEGACY:
            if k.startswith(old):
                new[nw + k[len(old):]] = v
                break
        else:
            raise KeyError(f"unexpected legacy key {k}")
    model.load_state_dict(new)
    return model.eval()
