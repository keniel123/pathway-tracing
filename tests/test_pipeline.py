"""Fast checks that need no data or weights:  python -m pytest tests"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pathway_tracing.attribution import attribute, gene_effect_scores  # noqa: E402
from pathway_tracing.biology import Enrichment, bh, select_markers, specific_markers  # noqa: E402
from pathway_tracing.model import GeneTransformer, ModelConfig, load_legacy_state_dict  # noqa: E402

G = 400


def small_model(**kw):
    torch.manual_seed(0)
    return GeneTransformer(ModelConfig(n_genes=G, n_classes=5, dim=32, heads=4, layers=1, dropout=0.0, **kw)).eval()


def test_forward_shapes_and_batch_independence():
    m = small_model()
    x = torch.rand(3, G)
    out = m(x)
    assert out.shape == (3, 5)
    assert torch.allclose(out[1:2], m(x[1:2]), atol=1e-5)


def test_legacy_round_trip():
    m = small_model()
    sd = m.state_dict()
    legacy = {}
    ren = {"features.conv1.": "modelA.layer1.", "features.conv2.": "modelA.layer2.", "features.proj.": "modelA.fc2.",
           "encoder.norm.": "modelB.encoder.norm.", "head.fc_in.": "modelC.fc1.",
           "head.fc_hidden.": "modelC.regularization.1.", "head.fc_out.": "modelC.fc2."}
    for k, v in sd.items():
        if k.startswith("encoder.blocks."):
            i, rest = k.split(".")[2], ".".join(k.split(".")[3:])
            rest = (rest.replace("norm.", "sublayers.0.norm.").replace("attn.q.", "multi_headed_attention.qkv_nets.0.")
                    .replace("attn.k.", "multi_headed_attention.qkv_nets.1.")
                    .replace("attn.v.", "multi_headed_attention.qkv_nets.2.")
                    .replace("attn.out.", "multi_headed_attention.out_projection_net."))
            legacy[f"modelB.encoder.encoder_layers.{i}.{rest}"] = v
        else:
            for new, old in ren.items():
                if k.startswith(new):
                    legacy[old + k[len(new):]] = v
    legacy["modelB.src_embedding.embeddings_table.weight"] = torch.zeros(32, 32)
    m2 = load_legacy_state_dict(legacy, dropout=0.0)
    x = torch.rand(2, G)
    assert torch.allclose(m(x), m2(x), atol=1e-6)


def test_attribution_and_scores():
    m = small_model()
    X = np.random.rand(10, G).astype(np.float32)
    y = np.arange(10) % 5
    a, p = attribute(m, torch.from_numpy(X[:2]))
    assert a.shape == (2, G) and float(a.max()) <= 1.0 + 1e-6
    res = gene_effect_scores(m, X, y, 5, device="cpu")
    assert res["scores"].shape == (5, G)
    assert np.allclose(res["scores"].max(1), 1.0)


def test_markers_filter_and_enrichment():
    genes = np.array([f"G{i}" for i in range(50)] + ["MT-CO1"])
    scores = np.zeros((3, 51))
    scores[0, [0, 1, 2, 50]] = 0.9
    scores[1, [10, 11]] = 0.9
    scores[2, [20, 50]] = 0.9
    mk = select_markers(scores, genes, ["A", "B", "C"], 0.5)
    filt, shared = specific_markers(mk, max_classes=3)
    assert "MT-CO1" not in filt["A"] and filt["B"] == ["G10", "G11"]
    sets = {"S1": {"G0", "G1", "G2", "G3"}, "S2": {f"G{i}" for i in range(30, 50)}}
    enr = Enrichment(sets, genes)
    rows = {(r["cls"], r["gene_set"]): r for r in enr.run(filt)}
    assert rows[("A", "S1")]["p"] < rows[("A", "S2")]["p"]
    assert np.all(np.diff(bh(np.array([0.01, 0.02, 0.5]))) >= 0)
