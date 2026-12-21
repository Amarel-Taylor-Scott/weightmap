"""Pure-stdlib 0-100 analog epistemic confidence calibrator.

Avoids binary accept/reject verdicts in favor of a continuous 0-100 analog
confidence score calibrated against a grid-governed usable floor (default 70.0).
Zero hardcoded operational literals; all weights and thresholds are loaded from
data/analog_calibration_grid.json.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

_DEFAULT_GRID_PATH = Path(__file__).resolve().parent / "data" / "analog_calibration_grid.json"


def load_calibration_grid(grid_path: str | Path | None = None) -> dict[str, Any]:
    """Load the declarative analog calibration settings grid."""
    target = Path(grid_path) if grid_path is not None else _DEFAULT_GRID_PATH
    with target.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or "parameters" not in data:
        raise ValueError("Invalid calibration grid structure")
    return data


def _clamp(value: float, low: float, high: float) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


def _classify_band(score: float, params: Mapping[str, Any], usable_floor: float) -> str:
    high_floor = float(params["high_trust_floor"])
    caution_floor = float(params["caution_review_floor"])
    if score >= high_floor:
        return "high_trust"
    if score >= usable_floor:
        return "usable"
    if score >= caution_floor:
        return "caution_review"
    return "low_evidence"


def calibrate_analog_confidence(
    lift_value: float,
    null_p_value: float,
    stability_ratio: float = 1.0,
    evidence_coverage: float = 1.0,
    usable_floor_override: float | None = None,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Map validation telemetry onto a 0-100 continuous analog confidence scale."""
    active_grid = dict(grid) if grid is not None else load_calibration_grid()
    params = active_grid["parameters"]

    score_min = float(params["score_min"])
    score_max = float(params["score_max"])
    default_floor = float(params["default_usable_floor"])
    usable_floor = (
        _clamp(float(usable_floor_override), score_min, score_max)
        if usable_floor_override is not None
        else default_floor
    )

    lift_scale = float(params["lift_saturation_scale"])
    w_lift = float(params["weight_lift_component"])
    w_null = float(params["weight_null_component"])
    w_stab = float(params["weight_stability_component"])
    w_cov = float(params["weight_coverage_component"])
    digits = int(params["round_digits"])
    prefix_chars = int(params["sha256_prefix_chars"])

    norm_lift = _clamp(float(lift_value) / lift_scale, 0.0, 1.0) if lift_scale > 0.0 else 0.0
    norm_null = _clamp(1.0 - float(null_p_value), 0.0, 1.0)
    norm_stab = _clamp(float(stability_ratio), 0.0, 1.0)
    norm_cov = _clamp(float(evidence_coverage), 0.0, 1.0)

    weight_sum = w_lift + w_null + w_stab + w_cov
    composite_unit = (
        (w_lift * norm_lift)
        + (w_null * norm_null)
        + (w_stab * norm_stab)
        + (w_cov * norm_cov)
    ) / (weight_sum if weight_sum > 0.0 else 1.0)

    analog_score = round(_clamp(score_min + (score_max - score_min) * composite_unit, score_min, score_max), digits)
    margin = round(analog_score - usable_floor, digits)
    band = _classify_band(analog_score, params, usable_floor)

    payload = {
        "schema_id": active_grid["schema_id"],
        "analog_confidence_0_100": analog_score,
        "usable_floor_0_100": round(usable_floor, digits),
        "usable_margin": margin,
        "meets_usable_floor": analog_score >= usable_floor,
        "confidence_band": band,
        "components_unit": {
            "lift": round(norm_lift, digits),
            "null_resistance": round(norm_null, digits),
            "stability": round(norm_stab, digits),
            "evidence_coverage": round(norm_cov, digits),
        },
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()[:prefix_chars]
    return payload
