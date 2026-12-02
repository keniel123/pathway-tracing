"""Marker selection, known-biomarker recovery, gene-function links and CGP enrichment."""
from __future__ import annotations

import csv

import numpy as np
from scipy.stats import hypergeom


# ----------------------------------------------------------------------------- resources

def read_gmt(path: str) -> dict[str, set[str]]:
    sets = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) > 2:
                sets[parts[0]] = {g for g in parts[2:] if g}
    return sets


def read_known_biomarkers(path: str) -> dict[str, set[str]]:
    """CSV with one column per TCGA project code, genes listed down each column."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    return {h: {r[j].strip() for r in rows[1:] if j < len(r) and r[j].strip()} for j, h in enumerate(header) if h}


# ----------------------------------------------------------------------------- markers

def select_markers(scores: np.ndarray, gene_names: np.ndarray, class_names: list[str], threshold: float,
                   hits: np.ndarray | None = None) -> dict[str, list[str]]:
    """Genes whose class gene-effect score exceeds ``threshold``.

    If ``hits`` is given, uses the original per-sample union rule instead: a gene is a
    marker of class c if its normalised attribution exceeded the threshold in at least
    one sample of c.
    """
    mask = (hits > 0) if hits is not None else (scores > threshold)
    out = {}
    for j, c in enumerate(class_names):
        idx = np.flatnonzero(mask[j])
        idx = idx[np.argsort(-scores[j, idx])]
        out[c] = [str(gene_names[i]) for i in idx]
    return out


def specific_markers(markers: dict[str, list[str]], max_classes: int = 3, drop_mito: bool = True):
    """Keep class-specific markers.

    Mitochondrially encoded genes (``MT-``) and genes that are markers of more than
    ``max_classes`` classes are removed: they are among the most abundant transcripts in
    every tissue, so input-scaled attributions rank them highly for every class without
    telling the classes apart.
    """
    count = {}
    for m in markers.values():
        for g in set(m):
            count[g] = count.get(g, 0) + 1
    shared = {g for g, n in count.items() if n > max_classes}
    return ({c: [g for g in m if g not in shared and not (drop_mito and g.startswith("MT-"))]
             for c, m in markers.items()}, sorted(shared))


def known_biomarker_recovery(markers: dict[str, list[str]], known: dict[str, set[str]]) -> dict[str, list[str]]:
    return {c: [g for g in m if g in known.get(c, set())] for c, m in markers.items()}


def gene_function_links(markers: dict[str, list[str]], gene_sets: dict[str, set[str]]) -> int:
    """Number of (class, marker gene, gene set) memberships."""
    membership = {}
    for s in gene_sets.values():
        for g in s:
            membership[g] = membership.get(g, 0) + 1
    return int(sum(membership.get(g, 0) for m in markers.values() for g in m))


# ----------------------------------------------------------------------------- enrichment

class Enrichment:
    """One-tailed Fisher's exact test (hypergeometric upper tail) of class markers vs gene sets.

    The background is the set of measured genes that occur in at least one gene set; markers
    outside it cannot be tested and are dropped. Benjamini-Hochberg q-values are computed over
    all (class x gene set) tests, including those with zero overlap.
    """

    def __init__(self, gene_sets: dict[str, set[str]], measured_genes):
        measured = set(map(str, measured_genes))
        self.names = sorted(gene_sets)
        self.universe = sorted(set().union(*gene_sets.values()) & measured)
        pos = {g: i for i, g in enumerate(self.universe)}
        self.pos = pos
        self.M = np.zeros((len(self.names), len(self.universe)), bool)
        for i, n in enumerate(self.names):
            for g in gene_sets[n]:
                if g in pos:
                    self.M[i, pos[g]] = True
        self.set_size = self.M.sum(1)

    def _indicator(self, genes) -> np.ndarray:
        v = np.zeros(len(self.universe), bool)
        for g in genes:
            i = self.pos.get(g)
            if i is not None:
                v[i] = True
        return v

    def pvalues(self, marker_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = int(marker_vec.sum())
        overlap = self.M[:, marker_vec].sum(1)
        p = hypergeom.sf(overlap - 1, len(self.universe), self.set_size, n)
        p[overlap == 0] = 1.0
        return overlap, p

    def run(self, markers: dict[str, list[str]]):
        rows = []
        for c, genes in markers.items():
            v = self._indicator(genes)
            if not v.any():
                rows += [(c, n, 0, int(s), 1.0) for n, s in zip(self.names, self.set_size)]
                continue
            ov, p = self.pvalues(v)
            rows += [(c, n, int(o), int(s), float(pp)) for n, o, s, pp in zip(self.names, ov, self.set_size, p)]
        p = np.array([r[-1] for r in rows])
        q = bh(p)
        return [dict(cls=r[0], gene_set=r[1], overlap=r[2], set_size=r[3], p=r[4], q=float(qq))
                for r, qq in zip(rows, q)]

    def random_control(self, markers: dict[str, list[str]], repeats: int = 100, seed: int = 0, alpha: float = 0.05):
        """Size-matched random marker sets per class; returns #pairs with BH q < alpha per repeat."""
        rng = np.random.default_rng(seed)
        sizes = [int(self._indicator(g).sum()) for g in markers.values()]
        counts = []
        for _ in range(repeats):
            ps = []
            for n in sizes:
                v = np.zeros(len(self.universe), bool)
                if n:
                    v[rng.choice(len(self.universe), n, replace=False)] = True
                    ps.append(self.pvalues(v)[1])
                else:
                    ps.append(np.ones(len(self.names)))
            counts.append(int((bh(np.concatenate(ps)) < alpha).sum()))
        return counts


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.empty_like(p)
    q[order] = np.minimum(1.0, np.minimum.accumulate(ranked[::-1])[::-1])
    return q
