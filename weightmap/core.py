"""Numeric core: Pearson correlation and a weighted ridge solved through the
Gram (normal-equation) trick — copied from stablefit, minus the per-feature
weights this tool doesn't need.

The Gram solve keeps every refit cheap, which matters: the internal CV, the
``n_boot`` bootstraps, and the ``n_null`` permutations all refit the same ridge
over and over. Sample weights are normalized to mean 1 so the ridge penalty
``lam`` keeps the same meaning whatever the weighting.
"""

from __future__ import annotations

import numpy as np


def pearson(a, b) -> float:
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b / d) if d > 0 else 0.0


def normalize_weights(sw, n) -> np.ndarray:
    """Sample weights → non-negative, mean 1 (uniform if degenerate)."""
    w = np.ones(n) if sw is None else np.asarray(sw, float).ravel()
    w = np.clip(w, 0.0, None)
    return w / w.mean() if w.mean() > 0 else np.ones(n)


def weighted_ridge(X_tr, y_tr, X_ev, sw=None, lam=1.0) -> np.ndarray:
    """Weighted ridge fit on ``(X_tr, y_tr)``, evaluated at ``X_ev``.

    Solved via the Gram matrix in weight-centered space (the stablefit trick):
    ``A = Xc' W Xc``, ``b = Xc' W (y - ybar)``, ``beta = (A + lam I)^-1 b``.
    ``sw`` are per-sample weights, normalized to mean 1.
    """
    X_tr = np.asarray(X_tr, float)
    y_tr = np.asarray(y_tr, float).ravel()
    X_ev = np.asarray(X_ev, float)
    n, p = X_tr.shape
    w = normalize_weights(sw, n)
    sw_sum = w.sum()
    mu = (X_tr * w[:, None]).sum(axis=0) / sw_sum
    ybar = float((y_tr * w).sum() / sw_sum)
    Xc = X_tr - mu
    A = Xc.T @ (Xc * w[:, None])
    b = Xc.T @ (w * (y_tr - ybar))
    beta = np.linalg.solve(A + lam * np.eye(p), b)
    return (X_ev - mu) @ beta + ybar


def kfold(n, k=4):
    """K contiguous index blocks → list of ``(train_idx, test_idx)``."""
    folds = np.array_split(np.arange(n), k)
    out = []
    for f in folds:
        mask = np.ones(n, bool)
        mask[f] = False
        out.append((np.arange(n)[mask], f))
    return out


def oof_predict(X, y, k=4, lam=1.0) -> np.ndarray:
    """Out-of-fold ridge predictions over all rows (uniform weights). Used to
    build the ``abs_resid`` driver without leaking each row into its own fit."""
    X = np.asarray(X, float)
    y = np.asarray(y, float).ravel()
    oof = np.empty(len(y))
    for tr, te in kfold(len(y), k):
        oof[te] = weighted_ridge(X[tr], y[tr], X[te], lam=lam)
    return oof
