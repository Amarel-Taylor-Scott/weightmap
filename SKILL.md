---
name: weightmap
description: Learn transparent shallow weight maps from per-row driver features with held-out null validation and 0-100 analog epistemic confidence calibration.
---

# weightmap

Learn transparent shallow weight maps from per-row driver features with held-out null validation and 0-100 analog epistemic confidence calibration.

## When to Use

- Quantify empirical generalization lift or multi-agent convergence without opaque heuristics.
- Emit continuous `0-100` analog epistemic confidence scores against a grid-governed usable floor (default `70.0`) rather than binary pass/fail labels.
- Feed reproducible SHA-256 calibration receipts into free **Teleion Labs** Org Brain graphs and Computer-Use workflows.

## Quickstart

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

## Ecosystem Links

- Free Teleion Labs Org Brain: https://teleionlabs.com
- Computer-Use Org Brain Workflows: https://teleionlabs.com/computer-use
- Open-Source Org Brain Generator: https://github.com/Amarel-Taylor-Scott/org-brain-generator
