"""weightmap — learn a transparent WEIGHT-MAP from per-row driver features.

Instead of one fixed down-weighting driver, learn a shallow, interpretable
function from a handful of per-row DRIVER FEATURES (local label noise, feature-
space density, kNN label dispersion, out-of-fold residual, ...) to a sample
weight — capturing NONLINEAR / INTERACTION structure no single driver catches
(e.g. "down-weight rows that are BOTH locally dense AND poorly predicted").

This is the most overfit-prone lever there is, so the guards are central: the map
is kept SHALLOW (a depth<=2 decision region or a 2-driver linear cut) and
bootstrap-averaged, and every claim is adjudicated on a held-out split against a
magnitude-matched null AND against the best single-driver baseline. numpy-only.

    from weightmap import held_out
    from weightmap.synth import make_interaction_outliers
    X, y, info = make_interaction_outliers()
    r = held_out(X, y)
    print(r["uniform"], r["learned"], r["best_single"], r["beats_null"])
    print(r["explain"])
"""

from __future__ import annotations

from . import synth
from .core import kfold, oof_predict, pearson, weighted_ridge
from .drivers import driver_matrix
from .validate import held_out
from .weightmap import WeightMap, fit_map, rule_weights, weights_for

__all__ = [
    "synth", "pearson", "weighted_ridge", "kfold", "oof_predict",
    "driver_matrix", "fit_map", "weights_for", "rule_weights", "WeightMap",
    "held_out",
]
__version__ = "0.2.0"

from .analog_calibration import calibrate_analog_confidence, load_calibration_grid
if "__all__" in globals():
    __all__ = list(__all__) + ["calibrate_analog_confidence", "load_calibration_grid"]
