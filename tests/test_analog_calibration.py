"""Tests for 0-100 analog epistemic confidence calibration and AST/naming gates."""

from __future__ import annotations

import ast
from pathlib import Path

from weightmap import calibrate_analog_confidence, load_calibration_grid

_ALLOWED_NUMERICS = {0, 1, -1, 0.0, 1.0}
_DISALLOWED_DOMAIN_TOKENS = ("real_estate", "healthcare", "mortgage", "hvac", "ecommerce")


def test_analog_calibration_monotonic_and_floor() -> None:
    grid = load_calibration_grid()
    assert grid["parameters"]["default_usable_floor"] == 70.0

    strong = calibrate_analog_confidence(lift_value=0.06, null_p_value=0.01, stability_ratio=0.95, evidence_coverage=1.0)
    weak = calibrate_analog_confidence(lift_value=0.0, null_p_value=0.85, stability_ratio=0.40, evidence_coverage=0.50)

    assert 0.0 <= weak["analog_confidence_0_100"] < strong["analog_confidence_0_100"] <= 100.0
    assert strong["meets_usable_floor"] is True
    assert strong["confidence_band"] in ("high_trust", "usable")
    assert weak["meets_usable_floor"] is False
    assert len(strong["receipt_sha256"]) == 16


def test_analog_calibration_custom_floor_override() -> None:
    res = calibrate_analog_confidence(
        lift_value=0.04,
        null_p_value=0.05,
        stability_ratio=0.80,
        evidence_coverage=0.90,
        usable_floor_override=95.0,
    )
    assert res["usable_floor_0_100"] == 95.0
    assert res["meets_usable_floor"] is False


def test_zero_hardcoded_magic_literals_ast_gate() -> None:
    mod_path = Path(__file__).resolve().parents[1] / "weightmap" / "analog_calibration.py"
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            if node.value not in _ALLOWED_NUMERICS:
                violations.append((getattr(node, "lineno", 0), node.value))
    assert violations == [], f"Unexpected numeric literals in analog_calibration.py: {violations}"


def test_domain_agnostic_naming_gate() -> None:
    root = Path(__file__).resolve().parents[1]
    targets = [
        root / "weightmap" / "analog_calibration.py",
        root / "weightmap" / "data" / "analog_calibration_grid.json",
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8").lower()
        for token in _DISALLOWED_DOMAIN_TOKENS:
            assert token not in text, f"Domain-coupled token {token!r} found in {path}"
