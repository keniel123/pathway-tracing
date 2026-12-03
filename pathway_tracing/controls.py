"""Controls for attribution-derived gene lists.

All functions work on selections ``{class: [genes]}`` restricted to the enrichment universe
(annotated genes, mitochondrially encoded genes excluded).

Expression-matched random genes replace every selected gene of class c by a random universe gene
of similar mean log(1+x) expression in the test samples of class c. Two matching rules:

* ``bins``: quantile bins of the class-mean expression (50 by default, i.e. about 411 genes per bin);
  the replacement is drawn uniformly from the bin of the selected gene.
* ``nearest``: the replacement is drawn uniformly from the ``n_near`` genes closest in class-mean
  expression rank (10 by default, i.e. within about 0.05 percentiles of the selected gene).

In both rules the draw is without replacement within a class, excludes the genes of the original
selection of that class, and is not passed through the specificity filter.

* ``nearest_filtered``: the nearest-rank rule with the constraint of the specificity filter (no
  gene drawn for more than three classes), for comparison with filtered selections.
"""
from __future__ import annotations

import collections

import numpy as np


class Controls:
    def __init__(self, enr, genes, names, X, y, known, n_bins=50, n_near=10, seed=0):
        self.enr, self.genes, self.names, self.known = enr, np.asarray(genes).astype(str), list(names), known
        self.uni_idx = np.where(np.array([g in enr.pos for g in self.genes]) & ~np.char.startswith(self.genes, "MT-"))[0]
        self.uni_genes = self.genes[self.uni_idx]
        self.uni_set = set(self.uni_genes)
        self.rng = np.random.default_rng(seed)
        self.n_near = n_near
        L = np.stack([np.log1p(np.clip(X[y == j], 0, None)).mean(0) for j in range(len(names))])
        self.expr = {}
        for j, c in enumerate(self.names):
            e = L[j, self.uni_idx]
            order = np.argsort(e, kind="stable")          # genes sorted by expression
            rank = np.empty(len(e), int)
            rank[order] = np.arange(len(e))
            edges = np.quantile(e, np.linspace(0, 1, n_bins + 1))
            b = np.clip(np.searchsorted(edges, e, side="right") - 1, 0, n_bins - 1)
            self.expr[c] = dict(order=order, rank=dict(zip(self.uni_genes, rank)),
                                bin=dict(zip(self.uni_genes, b)),
                                members={k: np.where(b == k)[0] for k in range(n_bins)},
                                pct=dict(zip(self.uni_genes, 100 * rank / (len(e) - 1))))

    # ---------------------------------------------------------------- selections
    def restrict(self, sel):
        return {c: [g for g in sel.get(c, []) if g in self.uni_set] for c in self.names}

    def top_k(self, scores, k, filtered=False, max_classes=3):
        """Top-k_c universe genes per class. ``filtered`` applies the marker specificity filter
        (no gene selected for more than ``max_classes`` classes) and refills to k_c, iterating
        until no gene exceeds the limit."""
        k = np.broadcast_to(np.asarray(k), (len(self.names),))
        s = scores[:, self.uni_idx]
        banned = np.zeros(len(self.uni_idx), bool)
        for _ in range(50):
            sel = {}
            for j, c in enumerate(self.names):
                sj = np.where(banned, -np.inf, s[j])
                sel[c] = list(np.argsort(-sj, kind="stable")[:k[j]]) if k[j] else []
            if not filtered:
                break
            cnt = collections.Counter(i for v in sel.values() for i in v)
            over = [i for i, n in cnt.items() if n > max_classes]
            if not over:
                break
            banned[over] = True
        return {c: list(self.uni_genes[v]) for c, v in sel.items()}

    # ---------------------------------------------------------------- nulls
    def matched(self, sel, rule="bins", max_classes=3):
        """Expression-matched random selection of the same size per class.

        ``rule="nearest_filtered"`` is the nearest-rank rule with the specificity constraint of the
        marker filter: classes are processed in random order and a gene already drawn for
        ``max_classes`` classes is not drawn again.
        """
        out = {}
        constrained = rule == "nearest_filtered"
        used = collections.Counter()
        classes = list(sel)
        if constrained:
            classes = [classes[i] for i in self.rng.permutation(len(classes))]
        for c in classes:
            gs = sel[c]
            E = self.expr[c]
            taken = set(gs)
            chosen = []
            for g in gs:
                if rule == "bins":
                    cand = [i for i in E["members"][E["bin"][g]] if self.uni_genes[i] not in taken]
                else:
                    # the n_near genes closest in expression rank (r-1, r+1, r-2, r+2, ...)
                    r, N = E["rank"][g], len(E["order"])
                    steps = (s * d for d in range(1, N) for s in (-1, 1))
                    ranks = []
                    for st in steps:
                        if not 0 <= r + st < N:
                            continue
                        gg = self.uni_genes[E["order"][r + st]]
                        if gg in taken or (constrained and used[gg] >= max_classes):
                            continue
                        ranks.append(r + st)
                        if len(ranks) == self.n_near:
                            break
                    cand = E["order"][ranks]
                pick = self.uni_genes[cand[self.rng.integers(len(cand))]]
                taken.add(pick)
                used[pick] += 1
                chosen.append(pick)
            out[c] = chosen
        return {c: out[c] for c in sel}

    # ---------------------------------------------------------------- statistics
    def stats(self, sel):
        """BH over all classes x gene sets (empty classes included)."""
        rows = self.enr.run({c: sel.get(c, []) for c in self.names})
        sig = [(r["cls"], r["gene_set"]) for r in rows if r["q"] < .05]
        per_set = collections.Counter(s for _, s in sig)
        bonf = sum(r["p"] * len(rows) < .05 for r in rows)
        kn = sum(len(set(v) & self.known.get(c, set())) for c, v in sel.items())
        return dict(assoc=len(sig), assoc_specific=sum(per_set[s] == 1 for _, s in sig),
                    distinct_sets=len(per_set), bonferroni=int(bonf), known=int(kn), sig=sig)

    def describe(self, sel):
        cnt = collections.Counter(g for v in sel.values() for g in v)
        allg = [g for v in sel.values() for g in v]
        return dict(n_genes=len(allg), n_unique=len(cnt),
                    gene_specificity=float(np.mean([cnt[g] == 1 for g in allg])) if allg else 0.0,
                    expr_percentile=float(np.median([self.expr[c]["pct"][g] for c, v in sel.items() for g in v])) if allg else 0.0)

    def with_nulls(self, sel, repeats=50, rules=("bins", "nearest"), keep_sig=False):
        sel = self.restrict(sel)
        res = self.describe(sel)
        st = self.stats(sel)
        sig = st.pop("sig")
        res.update(st)
        if keep_sig:
            res["sig"] = sig
        for rule in rules:
            null = [self.stats(self.matched(sel, rule)) for _ in range(repeats)]
            for key in ("assoc", "assoc_specific", "known"):
                v = np.array([n[key] for n in null])
                res[f"{rule}_{key}_mean"] = float(v.mean())
                res[f"{rule}_{key}_p95"] = float(np.percentile(v, 95))
                res[f"{rule}_{key}_p"] = float((np.sum(v >= res[key]) + 1) / (repeats + 1))
        return res


def jaccard_pairs(m1, m2):
    p1 = {(c, g) for c, v in m1.items() for g in v}
    p2 = {(c, g) for c, v in m2.items() for g in v}
    return len(p1 & p2) / max(len(p1 | p2), 1)
