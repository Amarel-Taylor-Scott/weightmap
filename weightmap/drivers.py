"""Per-row DRIVER FEATURES — the inputs the weight-map learns from.

Each driver is a cheap, interpretable statistic that *might* mark a row as worth
down-weighting, but none is trusted on its own. The map's job is to find the
NONLINEAR / INTERACTION combination that actually transfers — e.g. a row that is
BOTH in a dense feature-space region AND poorly predicted out-of-fold. The
drivers:

* ``local_std``      — std of y in a window of consecutive rows (local noise)
* ``center_z``       — |y - local mean| / local std (row's local surprise)
* ``knn_label_disp`` — std of y over the row's k feature-space neighbors
* ``knn_density``    — 1 / mean neighbor distance (high in dense regions)
* ``knn_dist``       — mean distance to the k neighbors (isolation / leverage)
* ``abs_resid``      — |y - out-of-fold prediction|  (only if ``oof_pred`` given)

Every column is rank-standardized to mean 0 / std 1, so a threshold reads as a
percentile and a linear combo weighs drivers comparably (and heavy tails — which
the bad rows live in — can't dominate the scale).
"""

from __future__ import annotations

import numpy as np


def _rank_standardize(col) -> np.ndarray:
    """Rank → ~Uniform(0,1) → rescaled to mean 0 / std 1 (monotone, robust)."""
    col = np.asarray(col, float)
    n = len(col)
    if n < 2:
        return np.zeros(n)
    order = col.argsort(kind="mergesort")
    ranks = np.empty(n)
    ranks[order] = np.arange(n)
    u = (ranks + 0.5) / n
    s = u.std()
    return (u - u.mean()) / s if s > 0 else np.zeros(n)


def _local_window_stats(y, k):
    n = len(y)
    h = max(1, k // 2)
    lstd = np.empty(n)
    lz = np.empty(n)
    for i in range(n):
        a, b = max(0, i - h), min(n, i + h + 1)
        win = y[a:b]
        m = float(win.mean())
        s = float(win.std())
        lstd[i] = s
        lz[i] = abs(y[i] - m) / (s + 1e-9)
    return lstd, lz


def _knn_stats(X, y, k):
    n = len(y)
    sq = (X * X).sum(1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (X @ X.T)
    np.fill_diagonal(d2, np.inf)
    d2 = np.clip(d2, 0.0, None)
    kk = max(1, min(k, n - 1))
    idx = np.argpartition(d2, kk - 1, axis=1)[:, :kk]
    dist = np.sqrt(np.take_along_axis(d2, idx, axis=1))
    mean_dist = dist.mean(1)
    density = 1.0 / (mean_dist + 1e-9)
    label_disp = y[idx].std(1)
    return label_disp, density, mean_dist


def driver_matrix(X, y, oof_pred=None, k=15):
    """Assemble per-row drivers into a standardized matrix.

    Returns ``(names, D)`` with ``D`` of shape ``(n, d)``, every column
    rank-standardized to mean 0 / std 1. ``abs_resid`` is appended only when an
    out-of-fold prediction is supplied.
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float).ravel()
    lstd, lz = _local_window_stats(y, k)
    disp, dens, mdist = _knn_stats(X, y, k)
    cols = [
        ("local_std", lstd),
        ("center_z", lz),
        ("knn_label_disp", disp),
        ("knn_density", dens),
        ("knn_dist", mdist),
    ]
    if oof_pred is not None:
        resid = np.abs(y - np.asarray(oof_pred, float).ravel())
        cols.append(("abs_resid", resid))
    names = [c[0] for c in cols]
    D = np.column_stack([_rank_standardize(c[1]) for c in cols])
    return names, D
