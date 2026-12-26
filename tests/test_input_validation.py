"""Phase 09 tests for strict, zero-clipping financial input validation."""

from __future__ import annotations

import math

from src.app.config import DEFAULT_INPUT_VALUES, DEMO_PRESETS
from src.app.input_validation import validate_raw_inputs


def test_valid_demo_presets_pass_validation() -> None:
    for name, preset in DEMO_PRESETS.items():
        if name == "Custom Input":
            continue
        res = validate_raw_inputs(preset)
        assert res.is_valid is True, f"{name} failed: {res.errors}"
        assert len(res.cleaned_inputs) == 19
        assert not res.errors


def test_negative_bill_allowed_and_zero_bills_emit_warning() -> None:
    payload = DEFAULT_INPUT_VALUES.copy()
    payload["BILL_AMT1"] = -500.0
    res = validate_raw_inputs(payload)
    assert res.is_valid is True
    assert res.cleaned_inputs["BILL_AMT1"] == -500.0

    dormant = DEFAULT_INPUT_VALUES.copy()
    for i in range(1, 7):
        dormant[f"BILL_AMT{i}"] = 0.0
        dormant[f"PAY_AMT{i}"] = 0.0
    res2 = validate_raw_inputs(dormant)
    assert res2.is_valid is True
    assert any("<= 0 NT$" in w for w in res2.warnings)


def test_missing_and_forbidden_and_extra_fields_rejected() -> None:
    payload = DEFAULT_INPUT_VALUES.copy()
    del payload["LIMIT_BAL"]
    payload["SEX"] = 1
    payload["UNKNOWN_COL"] = 123
    res = validate_raw_inputs(payload)
    assert res.is_valid is False
    assert any("LIMIT_BAL" in e for e in res.errors)
    assert any("SEX" in e for e in res.errors)
    assert any("UNKNOWN_COL" in e for e in res.errors)


def test_invalid_numerical_and_categorical_values_rejected() -> None:
    payload = DEFAULT_INPUT_VALUES.copy()
    payload["LIMIT_BAL"] = 0.0
    payload["PAY_0"] = 10
    payload["PAY_2"] = 1.5
    payload["PAY_AMT1"] = -10.0
    payload["BILL_AMT2"] = math.nan
    payload["BILL_AMT3"] = True
    payload["PAY_AMT3"] = "abc"
    res = validate_raw_inputs(payload)
    assert res.is_valid is False
    assert any("LIMIT_BAL" in e for e in res.errors)
    assert any("PAY_0" in e for e in res.errors)
    assert any("PAY_2" in e for e in res.errors)
    assert any("PAY_AMT1" in e for e in res.errors)
    assert any("BILL_AMT2" in e for e in res.errors)
    assert any("BILL_AMT3" in e for e in res.errors)
    assert any("PAY_AMT3" in e for e in res.errors)


def test_non_mapping_rejected() -> None:
    res = validate_raw_inputs(["not", "a", "dict"])
    assert res.is_valid is False


def test_boundary_values_and_out_of_distribution_warnings() -> None:
    low_edge = DEFAULT_INPUT_VALUES.copy()
    low_edge["LIMIT_BAL"] = 10_000.0
    low_edge["PAY_0"] = -2
    low_edge["PAY_2"] = 9
    low_edge["PAY_AMT1"] = 0.0
    res_low = validate_raw_inputs(low_edge)
    assert res_low.is_valid is True
    assert not any("outside the observed UCI 350 range" in w for w in res_low.warnings)
    assert any("exceeds LIMIT_BAL" in w for w in res_low.warnings)

    high_edge = DEFAULT_INPUT_VALUES.copy()
    high_edge["LIMIT_BAL"] = 1_000_000.0
    res_high = validate_raw_inputs(high_edge)
    assert res_high.is_valid is True
    assert not any("LIMIT_BAL" in w for w in res_high.warnings)

    ood = DEFAULT_INPUT_VALUES.copy()
    ood["LIMIT_BAL"] = 2_500_000.0
    res_ood = validate_raw_inputs(ood)
    assert res_ood.is_valid is True
    assert any("outside the observed UCI 350 range" in w for w in res_ood.warnings)

    inf_bad = DEFAULT_INPUT_VALUES.copy()
    inf_bad["BILL_AMT1"] = math.inf
    res_inf = validate_raw_inputs(inf_bad)
    assert res_inf.is_valid is False
    assert any("BILL_AMT1" in e for e in res_inf.errors)
