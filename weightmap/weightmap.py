"""The learned WEIGHT-MAP: a SHALLOW, interpretable function from driver columns
to a per-row sample weight.

Shallow on purpose — a free-form map from drivers to weights is the most
overfit-prone lever imaginable, so the only rules allowed are:

* an axis-aligned threshold region on ONE or TWO driver columns — a depth<=2
  decision region ("down-weight rows where driver A is high AND driver B is
  high"); this is what captures the INTERACTION a single driver misses; or
* a top-fraction cut on a linear combo of <=2 standardized drivers (a monotone
  step curve on ``a*Di + b*Dj``).

We choose the rule that maximizes a held-out-within-train (internal CV) transfer,
then repeat that choice over ``n_boot`` random internal splits and AVERAGE the
resulting weight functions. On real interaction structure every split agrees, so
the average is a sharp down-weighting of the bad region; on noise the splits pick
different spurious rules and the average collapses toward uniform — which is the
anti-overfit guard that stops the map inventing structure that isn't there.
"""

from __future__ import annotations

import itertools
from collections import Counter

import numpy as np

from .core import pearson, weighted_ridge

W_LO = 0.1            # weight given to a flagged (down-weighted) row; rest keep 1.0
_PCTS = (0.70, 0.85)  # single-driver thresholds
_PAIR_PCTS = (0.55, 0.62, 0.70)  # two-driver region thresholds (per axis)


def _threshold_flag(D, cols, dirs, thr):
    flag = np.ones(len(D), bool)
    for c, d, t in zip(cols, dirs, thr):
        col = D[:, c]
        flag &= (col >= t) if d > 0 else (col <= t)
    return flag


def _linear_flag(D, cols, signs, thr):
    score = sum(s * D[:, c] for c, s in zip(cols, signs))
    return score >= thr


def rule_weights(rule, D) -> np.ndarray:
    """Per-row weights for a single rule: ``W_LO`` on flagged rows, 1.0 else."""
    D = np.asarray(D, float)
    if rule["kind"] == "threshold":
        flag = _threshold_flag(D, rule["cols"], rule["dirs"], rule["thr"])
    else:
        flag = _linear_flag(D, rule["cols"], rule["signs"], rule["thr"])
    w = np.ones(len(D))
    w[flag] = rule["w_lo"]
    return w


def _candidates(D, depth):
    """Enumerate the shallow rule space. ``depth`` 1 = single-column thresholds
    only (the single-driver baseline); 2 = also two-column regions + linear
    pairs (the interaction space)."""
    n, d = D.shape
    rules = []
    for c in range(d):
        for p in _PCTS:
            hi = float(np.quantile(D[:, c], p))
            lo = float(np.quantile(D[:, c], 1 - p))
            rules.append({"kind": "threshold", "cols": [c], "dirs": [1],
                          "thr": [hi], "pct": [p], "w_lo": W_LO})
            rules.append({"kind": "threshold", "cols": [c], "dirs": [-1],
                          "thr": [lo], "pct": [1 - p], "w_lo": W_LO})
    if depth >= 2:
        for i, j in itertools.combinations(range(d), 2):
            for di, dj in itertools.product((1, -1), (1, -1)):
                for p in _PAIR_PCTS:
                    ti = float(np.quantile(D[:, i], p if di > 0 else 1 - p))
                    tj = float(np.quantile(D[:, j], p if dj > 0 else 1 - p))
                    rules.append({"kind": "threshold", "cols": [i, j],
                                  "dirs": [di, dj], "thr": [ti, tj],
                                  "pct": [p, p], "w_lo": W_LO})
            for signs in ((1, 1), (1, -1)):
                score = signs[0] * D[:, i] + signs[1] * D[:, j]
                thr = float(np.quantile(score, 0.80))
                rules.append({"kind": "linear", "cols": [i, j],
                              "signs": list(signs), "thr": thr,
                              "pct": [0.80], "w_lo": W_LO})
    return rules


class WeightMap:
    """A bootstrap ensemble of shallow rules. ``weights(D)`` averages the rules'
    weight functions; ``explain()`` describes the consensus rule in words."""

    def __init__(self, rules, names=None, depth=2):
        self.rules = [r for r in rules if r is not None]
        self.names = names
        self.depth = depth

    def weights(self, D) -> np.ndarray:
        D = np.asarray(D, float)
        if not self.rules:
            return np.ones(len(D))
        w = np.mean([rule_weights(r, D) for r in self.rules], axis=0)
        w = np.clip(w, 1e-3, None)
        return w / w.mean()

    def _name(self, c):
        return self.names[c] if self.names else "d%d" % c

    def _signature(self, r):
        if r["kind"] == "threshold":
            return ("threshold", tuple(r["cols"]), tuple(r["dirs"]))
        return ("linear", tuple(r["cols"]), tuple(r["signs"]))

    def _params(self, r):
        return r["dirs"] if r["kind"] == "threshold" else r["signs"]

    def explain(self) -> str:
        nr = len(self.rules)
        if nr == 0:
            return ("no rule cleared the bar — weights are uniform "
                    "(no exploitable structure found)")
        sigs = [self._signature(r) for r in self.rules]
        (kind, cols, params), top = Counter(sigs).most_common(1)[0]
        if top >= max(2, int(np.ceil(0.5 * nr))):    # a clear consensus rule
            match = [r for r in self.rules if self._signature(r) == (kind, cols, params)]
            if kind == "threshold":
                parts = []
                for ci, c in enumerate(cols):
                    pc = float(np.median([r["pct"][ci] for r in match]))
                    side = ("top %d%%" % round((1 - pc) * 100) if params[ci] > 0
                            else "bottom %d%%" % round(pc * 100))
                    parts.append("%s in the %s" % (self._name(c), side))
                body = " AND ".join(parts)
            else:
                terms = " + ".join(("-" if s < 0 else "") + self._name(c)
                                   for c, s in zip(cols, params))
                body = "the top fraction of (%s)" % terms
            kindtxt = "interaction" if len(cols) > 1 else "single-driver"
            return ("down-weight rows where %s  [%s rule, %d of %d bootstrap "
                    "rules agree, w=%.2f on flagged]" % (body, kindtxt, top, nr, W_LO))
        # no single signature dominates, but the rules flag the same rows via
        # different drivers — summarize by the drivers used most often.
        col_dir = Counter()
        n_pair = 0
        for r in self.rules:
            if len(r["cols"]) > 1:
                n_pair += 1
            for c, d in zip(r["cols"], self._params(r)):
                col_dir[(c, 1 if d > 0 else -1)] += 1
        terms = ["%s %s (%d/%d)" % (self._name(c), "high" if d > 0 else "low", cnt, nr)
                 for (c, d), cnt in col_dir.most_common(2)]
        kindtxt = "interaction (2-driver)" if n_pair >= nr / 2 else "single-driver"
        return ("down-weight rows scoring high on %s  [%s map, averaged over %d "
                "bootstrap rules, w=%.2f on flagged]" % (" + ".join(terms), kindtxt,
                                                         nr, W_LO))


def fit_map(D, X, y, *, depth=2, lam=1.0, n_boot=12, seed=0, names=None,
            val_frac=0.3, min_consensus=0.5, trim=0.15, min_gain=0.02) -> WeightMap:
    """Search the shallow rule space for the map whose induced sample weights
    maximize internal-CV transfer, bootstrap-averaged over ``n_boot`` random
    internal splits. ``depth`` caps the rule to 1 or 2 driver columns.

    A rule scores by how much its weighting IMPROVES held-out (within-train)
    transfer over the uniform fit — ``corr(weighted) - corr(uniform)`` on a
    trimmed val fold. Scoring the difference (and dropping the val rows the
    uniform fit predicts worst) isolates a genuinely better beta from merely
    declining to look at the hard rows. A rule is eligible only if it beats
    uniform by at least ``min_gain``; the best eligible rule per split is kept.
    If fewer than a fraction ``min_consensus`` of the splits find ANY eligible
    rule, the bootstraps disagree and the map is empty (uniform) — the
    anti-overfit guard that refuses to invent structure. Otherwise the map is the
    average of the per-split winners (which may name different driver columns yet
    flag the same rows).
    """
    D = np.asarray(D, float)
    X = np.asarray(X, float)
    y = np.asarray(y, float).ravel()
    n = len(y)
    cands = _candidates(D, depth)
    rng = np.random.default_rng(seed)
    chosen = []
    for _ in range(n_boot):
        perm = rng.permutation(n)
        cut = max(2, int(n * (1 - val_frac)))
        tr, va = perm[:cut], perm[cut:]
        Xtr, ytr, Xva, yva = X[tr], y[tr], X[va], y[va]
        Dtr = D[tr]
        pred_uni = weighted_ridge(Xtr, ytr, Xva, lam=lam)
        # Score on the val rows the UNIFORM fit already predicts acceptably,
        # dropping its worst ``trim`` by residual. Those dropped rows are the
        # contaminated / high-leverage ones whose own large errors would
        # otherwise swamp the correlation; trimming by a FIXED reference (the
        # uniform fit) keeps the comparison fair across rules and ungameable.
        res = np.abs(pred_uni - yva)
        keep = res <= np.quantile(res, 1.0 - trim)
        base = pearson(pred_uni[keep], yva[keep])
        # a rule must beat uniform by at least ``min_gain`` to be eligible: a real
        # minimum effect size, so the tiny gains random down-weighting buys on
        # structureless data never clear the bar and the map stays uniform.
        best_s, best_r = min_gain, None
        for r in cands:
            pred = weighted_ridge(Xtr, ytr, Xva, sw=rule_weights(r, Dtr), lam=lam)
            s = pearson(pred[keep], yva[keep]) - base
            if s > best_s:
                best_s, best_r = s, r
        chosen.append(best_r)

    # Bootstrap consensus guard: keep the map only if a clear majority of the
    # splits actually found a rule that beats uniform. On structureless data most
    # splits find nothing (or scattered noise), so the map stays empty (uniform)
    # — the guard that refuses to invent structure. The kept rules may name
    # different driver columns yet flag the SAME rows, so averaging them is what
    # makes the down-weighting sharp.
    picks = [r for r in chosen if r is not None]
    if len(picks) < max(2, int(np.ceil(min_consensus * n_boot))):
        return WeightMap([], names=names, depth=depth)
    return WeightMap(picks, names=names, depth=depth)


def weights_for(map_obj, D) -> np.ndarray:
    """Convenience: apply a fitted map to a driver matrix."""
    return map_obj.weights(D)
