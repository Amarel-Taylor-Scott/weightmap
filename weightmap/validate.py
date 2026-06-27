"""Held-out + null validation — the only honest test that the learned weight-map
bought generalization, and that it did so via a real INTERACTION rather than a
single driver or chance.

Split the rows into LOW (the map may see this) and HIGH (held out). On LOW we
build the drivers + out-of-fold residual, fit the map with its internal CV, and
apply it to get per-row weights; we refit a weighted ridge on LOW and score the
HELD-OUT rows. That number must clear THREE bars to count as real:

* uniform weighting           — did re-weighting help at all;
* the best SINGLE-driver map  — did the *interaction* help beyond one driver
  (same search, restricted to depth 1);
* a magnitude-matched null    — the map's own weights permuted across LOW rows,
  refit, scored on HIGH, ``n_null`` times: is the gain more than the same amount
  of down-weighting aimed at random rows.

Fail any one and the honest verdict is 'no gain over null'.
"""

from __future__ import annotations

import numpy as np

from .core import oof_predict, pearson, weighted_ridge
from .drivers import driver_matrix
from .weightmap import fit_map


def held_out(X, y, *, low_frac=0.6, n_null=200, lam=1.0, seed=0, k=15,
             **mapkw) -> dict:
    X = np.asarray(X, float)
    y = np.asarray(y, float).ravel()
    n = len(y)
    cut = max(4, int(n * low_frac))
    low, high = np.arange(cut), np.arange(cut, n)
    Xl, yl, Xh, yh = X[low], y[low], X[high], y[high]

    oof = oof_predict(Xl, yl, lam=lam)
    names, D = driver_matrix(Xl, yl, oof_pred=oof, k=k)

    depth = mapkw.pop("depth", 2)
    m_full = fit_map(D, Xl, yl, depth=depth, lam=lam, seed=seed, names=names, **mapkw)
    # the single-driver baseline gets the SAME internal search but restricted to
    # one driver, and ungated (min_gain/consensus off) so it is the genuine best
    # single-driver weighting — a strong bar the interaction map must clear.
    single_kw = dict(mapkw)
    single_kw.update(min_gain=0.0, min_consensus=0.0)
    m_one = fit_map(D, Xl, yl, depth=1, lam=lam, seed=seed, names=names, **single_kw)
    w_full = m_full.weights(D)
    w_one = m_one.weights(D)

    uniform = pearson(weighted_ridge(Xl, yl, Xh, lam=lam), yh)
    learned = pearson(weighted_ridge(Xl, yl, Xh, sw=w_full, lam=lam), yh)
    best_single = pearson(weighted_ridge(Xl, yl, Xh, sw=w_one, lam=lam), yh)

    rng = np.random.default_rng(seed)
    nulls = np.empty(n_null)
    for i in range(n_null):
        wp = w_full[rng.permutation(len(w_full))]
        nulls[i] = pearson(weighted_ridge(Xl, yl, Xh, sw=wp, lam=lam), yh)
    p95 = float(np.quantile(nulls, 0.95))

    beats = bool(learned > p95 and learned > uniform and learned >= best_single)
    return {
        "learned": learned, "uniform": uniform, "best_single": best_single,
        "lift": learned - uniform, "null_p95": p95,
        "null_mean": float(nulls.mean()),
        "null_p": float((nulls >= learned).mean()),
        "beats_null": beats, "explain": m_full.explain(),
    }
