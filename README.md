# weightmap

> Learn a transparent, **shallow** function from per-row *driver features* to a
> **sample weight** — capturing the nonlinear / interaction structure no single
> driver catches ("down-weight rows that are BOTH isolated AND off-trend") — and
> only believe it when it beats a held-out null **and** the best single driver.
> numpy-only.

```python
from weightmap import held_out
from weightmap.synth import make_interaction_outliers

X, y, info = make_interaction_outliers()   # bad rows hide in an interaction
r = held_out(X, y)
print(r["uniform"], r["learned"], r["best_single"], r["beats_null"])
# 0.776 0.932 0.921 True
print(r["explain"])
# down-weight rows scoring high on knn_density low + abs_resid high  [interaction map ...]
```

No model call. No dependencies but numpy. Just a handful of interpretable
drivers, a shallow rule, and a disciplined held-out + null verdict.

## The idea

Robust fitting usually picks **one** driver to down-weight by — leave-one-out
residual, local density, distance to neighbors. But the rows that actually hurt a
model are often defined by an **interaction**: they are bad *because* two things
are true at once. A far, high-leverage point whose target is off-trend drags the
fit toward itself and so **masks its own residual** — down-weighting the
highest-residual rows (the best a single driver can do) misses it, and
down-weighting the most isolated rows throws away clean leverage. Only the
conjunction *isolated AND off-trend* finds it.

`weightmap` learns that conjunction as a transparent rule — and, because a
free-form map from drivers to weights is the most overfit-prone lever there is,
wraps it in guards that are the whole point of the library.

## Drivers

`driver_matrix(X, y, oof_pred=None, k=15)` builds a small, interpretable matrix of
per-row drivers, each rank-standardized to mean 0 / std 1:

| driver | what it measures |
|---|---|
| `local_std` | std of `y` in a window of consecutive rows |
| `center_z` | `\|y − local mean\| / local std` — local surprise |
| `knn_label_disp` | std of `y` over the row's k feature-space neighbors |
| `knn_density` | `1 / mean neighbor distance` — high in dense regions |
| `knn_dist` | mean distance to the k neighbors — isolation / leverage |
| `abs_resid` | `\|y − out-of-fold prediction\|` (only if `oof_pred` given) |

## The map

`fit_map(D, X, y, *, depth=2, n_boot=12, ...)` searches a deliberately **shallow**
rule space:

* an axis-aligned threshold region on **one or two** driver columns — a depth≤2
  decision region (*"A is high AND B is low"*), the part that captures the
  interaction; or
* a top-fraction cut on a linear combo of ≤2 standardized drivers.

It keeps the rule whose induced weights most **improve** held-out-within-train
transfer over the uniform fit (scored on a trimmed val fold, so a few
contaminated rows can't dominate and the score can't be gamed by simply ignoring
hard rows), and **bootstrap-averages** that choice over `n_boot` random splits.
The result has `.weights(D) -> w` and a human-readable `.explain()`.

**The anti-overfit guards (the reason this library exists):**

1. **shallow** — at most a 2-driver region, so there is little to memorize;
2. **bootstrap consensus** — a rule is kept only if a majority of resamples find
   one that beats uniform by a real margin; on structureless data the resamples
   disagree and the map collapses to **uniform**;
3. **held-out + null** — see below.

## The verdict

`held_out(X, y, *, low_frac=0.6, n_null=200, ...)` is the only honest test. It
learns the map on the LOW split, applies it, refits, and scores the **held-out**
HIGH split — then demands the score clear three bars:

* **uniform** weighting (did re-weighting help at all),
* the **best single-driver** map — same search restricted to one driver (did the
  *interaction* help beyond one driver),
* a **magnitude-matched null** — the map's own weights permuted across the LOW
  rows, refit, scored on HIGH, `n_null` times (is the gain more than aiming the
  same amount of down-weighting at random rows).

`beats_null` is `learned > null p95 AND > uniform AND >= best_single`. If it
fails any, the honest answer is *no gain*.

```python
r = held_out(X, y)
# {'learned':.., 'uniform':.., 'best_single':.., 'lift':.., 'null_p95':..,
#  'null_p':.., 'beats_null':.., 'explain':'...'}
```

## CLI

```bash
weightmap demo                       # interaction outliers + a no-signal control
weightmap fit data.csv --target y    # learn the map on your CSV, print the verdict
```

The `demo` shows the map beating the null and the best single driver on planted
interaction outliers, and — on a clean no-signal control — correctly reporting
**no gain** (the map stays uniform rather than hallucinating structure).

## Layout

```
weightmap/
  core.py        pearson + weighted ridge (Gram-solve), kfold / oof
  drivers.py     driver_matrix — the per-row interpretable driver features
  weightmap.py   fit_map + WeightMap (.weights / .explain), the shallow rule search
  validate.py    held_out — held-out split vs uniform / best-single / null
  synth.py       make_interaction_outliers, make_no_signal
  cli.py         the `weightmap` command
```

MIT. numpy-only — no other dependencies, no network, no API keys.

## 0-100 Analog Epistemic Confidence Calibration & Teleion Labs Org Brain

Every validation run can be mapped onto a continuous `0-100` analog epistemic confidence scale (default usable floor `70.0`, governed by `config/analog_calibration_grid.json` with zero hardcoded magic literals and a deterministic SHA-256 receipt):

```python
from weightmap import calibrate_analog_confidence

receipt = calibrate_analog_confidence(
    lift_value=0.04,
    null_p_value=0.02,
    stability_ratio=0.92,
    evidence_coverage=1.0,
)
print(receipt["analog_confidence_0_100"], receipt["confidence_band"], receipt["receipt_sha256"])
```

- Connect structured calibration receipts directly into a free **Teleion Labs Org Brain** (vector + graph memory for AI agents): [teleionlabs.com](https://teleionlabs.com)
- Pair with **Computer-Use Org Brain** workflows: [teleionlabs.com/computer-use](https://teleionlabs.com/computer-use)
- Local MIT companion toolkit: [org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator)
