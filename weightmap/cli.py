"""``weightmap`` CLI — a transparent demo and fit-your-own-CSV.

    weightmap demo                       # interaction outliers + a no-signal control
    weightmap fit data.csv --target y    # learn the weight-map, held-out + null verdict
"""

from __future__ import annotations

import argparse
import csv

import numpy as np

from .core import oof_predict
from .drivers import driver_matrix
from .synth import make_interaction_outliers, make_no_signal
from .validate import held_out
from .weightmap import fit_map


def _verdict(res) -> str:
    return ("REAL — the interaction beats the held-out null AND the best single "
            "driver" if res["beats_null"]
            else "no gain over null (the honest answer)")


def _show(res) -> None:
    print("  held-out transfer : %.4f   (uniform %.4f, best single-driver %.4f)"
          % (res["learned"], res["uniform"], res["best_single"]))
    print("  lift vs uniform   : %+.4f     vs best single driver: %+.4f"
          % (res["lift"], res["learned"] - res["best_single"]))
    print("  null  p95 / p     : %.4f / %.3f" % (res["null_p95"], res["null_p"]))
    print("  learned map       : %s" % res["explain"])
    print("  VERDICT           : %s" % _verdict(res))


def cmd_demo(_a) -> int:
    print("A weight-map learns a SHALLOW function from per-row driver features")
    print("(local noise, kNN density/isolation, out-of-fold residual, ...) to a")
    print("sample weight. It is kept shallow + bootstrap-averaged, and every claim")
    print("is judged on a held-out split against a magnitude-matched null AND the")
    print("best single-driver weighting.\n")

    print("## 1. Interaction outliers (bad rows = ISOLATED *and* off-trend;")
    print("##    no single driver separates them — leverage masks the residual)")
    X, y, info = make_interaction_outliers(seed=0)
    r = held_out(X, y, seed=0)
    _show(r)
    oof = oof_predict(X, y)
    names, D = driver_matrix(X, y, oof_pred=oof, k=15)
    m = fit_map(D, X, y, depth=2, seed=0, names=names)
    w = m.weights(D)
    bad = np.array(info["bad"])
    mask = np.zeros(len(y), bool)
    mask[bad] = True
    print("  -> mean weight on planted bad rows %.2f vs clean %.2f (down-weighted)"
          % (float(w[mask].mean()), float(w[~mask].mean())))
    print("  -> map on full data: %s\n" % m.explain())

    print("## 2. No-signal control (clean signal, nothing to fix — must NOT beat null)")
    Xn, yn, _ = make_no_signal(seed=0)
    _show(held_out(Xn, yn, seed=0))
    return 0


def _load_csv(path, target):
    with open(path, newline="") as f:
        rows = [row for row in csv.reader(f) if row]
    header, rows = rows[0], rows[1:]
    if target not in header:
        raise SystemExit("weightmap: target %r not found in header" % target)
    ti = header.index(target)
    fi = [i for i in range(len(header)) if i != ti]
    X = np.array([[float(row[i]) for i in fi] for row in rows], float)
    y = np.array([float(row[ti]) for row in rows], float)
    return X, y, [header[i] for i in fi]


def cmd_fit(a) -> int:
    X, y, _names = _load_csv(a.file, a.target)
    print("# %s: %d rows x %d feats (first %d%% = train, rest held out)\n"
          % (a.file, X.shape[0], X.shape[1], int(a.low_frac * 100)))
    r = held_out(X, y, low_frac=a.low_frac, lam=a.lam, n_null=a.n_null, seed=0)
    _show(r)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="weightmap", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="interaction outliers + no-signal control walk-through"
                   ).set_defaults(fn=cmd_demo)
    p = sub.add_parser("fit", help="learn a weight-map on your CSV")
    p.add_argument("file")
    p.add_argument("--target", required=True)
    p.add_argument("--low-frac", dest="low_frac", type=float, default=0.6)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--n-null", dest="n_null", type=int, default=200)
    p.set_defaults(fn=cmd_fit)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
