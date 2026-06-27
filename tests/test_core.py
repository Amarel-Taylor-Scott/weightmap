"""Tests for weightmap — the numerics (weighted ridge), the drivers (shape +
standardization), and the headline behaviour: on planted INTERACTION outliers the
map down-weights the bad rows and beats both the null and the best single driver,
while on a no-signal control it does NOT beat the null (the shallow + bootstrap +
min-effect guards refuse to invent structure). Requires numpy; no network."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from weightmap import (  # noqa: E402
    pearson, weighted_ridge, driver_matrix, fit_map, weights_for, held_out,
    oof_predict,
)
from weightmap.synth import make_interaction_outliers, make_no_signal  # noqa: E402


def test_weighted_ridge_ols_baseline():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((120, 4))
    beta = np.array([1.0, -2.0, 0.5, 3.0])
    y = X @ beta
    pred = weighted_ridge(X[:90], y[:90], X[90:], lam=1e-6)
    assert pearson(pred, y[90:]) > 0.999


def test_weighted_ridge_weight_scale_invariance():
    # weights are normalized to mean 1, so scaling them must not change anything
    rng = np.random.default_rng(1)
    X = rng.standard_normal((100, 3))
    y = X @ np.array([1.0, 0.0, -1.0]) + 0.1 * rng.standard_normal(100)
    w = rng.random(70) + 0.1
    a = weighted_ridge(X[:70], y[:70], X[70:], sw=w, lam=1.0)
    b = weighted_ridge(X[:70], y[:70], X[70:], sw=5.0 * w, lam=1.0)
    assert np.allclose(a, b)


def test_weighted_ridge_downweighting_outliers_helps():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((90, 3))
    beta = np.array([2.0, -1.0, 0.5])
    y = X @ beta + 0.05 * rng.standard_normal(90)
    Xtr, ytr, Xte, yte = X[:60], y[:60].copy(), X[60:], y[60:]
    ytr[:6] = -(Xtr[:6] @ beta) * 5.0          # six off-trend outliers
    full = pearson(weighted_ridge(Xtr, ytr, Xte, lam=0.5), yte)
    sw = np.ones(60)
    sw[:6] = 0.05
    down = pearson(weighted_ridge(Xtr, ytr, Xte, sw=sw, lam=0.5), yte)
    assert down > full


def test_driver_matrix_shape_and_standardized():
    X, y, _ = make_interaction_outliers(seed=0)
    oof = oof_predict(X, y)
    names, D = driver_matrix(X, y, oof_pred=oof, k=15)
    assert D.shape == (len(y), len(names))
    assert "abs_resid" in names and "knn_density" in names
    assert np.allclose(D.mean(axis=0), 0.0, atol=1e-9)
    assert np.allclose(D.std(axis=0), 1.0, atol=1e-6)
    # without an oof prediction the residual driver is dropped
    names2, D2 = driver_matrix(X, y, k=15)
    assert "abs_resid" not in names2 and D2.shape[1] == len(names) - 1


def test_map_downweights_planted_bad_rows():
    X, y, info = make_interaction_outliers(seed=0)
    oof = oof_predict(X, y)
    names, D = driver_matrix(X, y, oof_pred=oof, k=15)
    m = fit_map(D, X, y, depth=2, seed=0, names=names)
    w = weights_for(m, D)
    bad = np.array(info["bad"])
    mask = np.zeros(len(y), bool)
    mask[bad] = True
    assert w[mask].mean() < w[~mask].mean()


def test_held_out_interaction_beats_null_and_single():
    X, y, _ = make_interaction_outliers(seed=0)
    r = held_out(X, y, n_null=200, seed=0)
    assert r["lift"] > 0.01, r["lift"]
    assert r["learned"] >= r["best_single"] - 1e-9, (r["learned"], r["best_single"])
    assert r["beats_null"], r


def test_no_signal_control_does_not_beat_null():
    X, y, _ = make_no_signal(seed=0)
    r = held_out(X, y, n_null=200, seed=0)
    assert r["lift"] < 0.03, r["lift"]
    assert not r["beats_null"], r


def test_explain_is_nonempty_for_both():
    X, y, _ = make_interaction_outliers(seed=0)
    oof = oof_predict(X, y)
    names, D = driver_matrix(X, y, oof_pred=oof, k=15)
    expl = fit_map(D, X, y, depth=2, seed=0, names=names).explain()
    assert isinstance(expl, str) and len(expl) > 0
    Xn, yn, _ = make_no_signal(seed=0)
    oofn = oof_predict(Xn, yn)
    namesn, Dn = driver_matrix(Xn, yn, oof_pred=oofn, k=15)
    expl_n = fit_map(Dn, Xn, yn, depth=2, seed=0, names=namesn).explain()
    assert isinstance(expl_n, str) and len(expl_n) > 0


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print("\n%d passed" % len(fns))
