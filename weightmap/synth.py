"""Synthetic datasets that isolate exactly what the weight-map is for.

``make_interaction_outliers`` — clean linear signal, but a group of corrupted
TRAIN rows defined by an INTERACTION of two drivers that no single driver
separates. The bad rows are both

  * ISOLATED / high-leverage — placed far out in feature space (low kNN density,
    large neighbor distance), and
  * SURPRISING — their target follows an off-trend (orthogonal) slope.

The interaction matters because of *leverage masking*: a far, off-trend cluster
drags the global fit toward itself, so its in-sample (and even out-of-fold)
residual is partly hidden. Down-weighting the highest-residual rows — the best
any single driver can do — therefore misses them, and down-weighting the most
isolated rows throws away clean high-leverage data. Only the conjunction
"isolated AND surprising" pinpoints the bad rows, so the weight-map beats the
null AND the best single-driver baseline. ``clean_high`` keeps the held-out tail
clean, so removing the bad rows measurably improves transfer.

``make_no_signal`` — clean signal, no outliers, no interaction: nothing for
re-weighting to fix, so the map must NOT beat the null. The honest negative that
shows the shallow + bootstrap + min-effect guards don't hallucinate structure.
"""

from __future__ import annotations

import numpy as np


def make_interaction_outliers(n=1800, p=8, frac=0.14, noise=0.3, seed=0,
                              clean_high=True, low_frac=0.6, offset=4.5,
                              spread=1.3, bperp=1.6):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    beta = rng.standard_normal(p)
    y = X @ beta + noise * rng.standard_normal(n)

    cut = int(n * low_frac)
    region = np.arange(cut) if clean_high else np.arange(n)
    n_bad = max(1, int(frac * cut))
    bad = rng.choice(region, size=min(n_bad, len(region)), replace=False)

    # place the bad rows far out along one direction (high leverage, isolated)...
    d = rng.standard_normal(p)
    d /= np.linalg.norm(d)
    X[bad] = offset * d + spread * rng.standard_normal((len(bad), p))

    # ...with a target on an off-trend (orthogonal-to-beta) slope: real signal,
    # just the wrong one, so the rows bias the fit while staying plausible.
    bp = rng.standard_normal(p)
    bp -= (bp @ beta) / (beta @ beta) * beta
    bp *= bperp * np.linalg.norm(beta) / (np.linalg.norm(bp) + 1e-9)
    y[bad] = X[bad] @ bp + noise * rng.standard_normal(len(bad))

    if clean_high:
        y[cut:] = X[cut:] @ beta + noise * rng.standard_normal(n - cut)

    return X, y, {"bad": np.sort(bad).tolist()}


def make_no_signal(n=1500, p=8, noise=1.0, seed=0):
    """Clean linear signal, no outliers, no interaction — nothing for re-weighting
    to fix. The map must NOT beat the null."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    beta = rng.standard_normal(p)
    y = X @ beta + noise * rng.standard_normal(n)
    return X, y, {}
