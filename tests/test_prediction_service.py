"""Phase 09 tests for schema-safe prediction service and threshold enforcement."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from src.app.config import DEFAULT_INPUT_VALUES, DEMO_PRESETS
from src.app.model_loader import load_frozen_model_bundle
from src.app.prediction_service import PredictionError, predict_credit_risk


def test_prediction_service_valid_deterministic_and_threshold_consistent() -> None:
    bundle = load_frozen_model_bundle()
    low_in = DEMO_PRESETS["Synthetic Example A — Active, On-Time Profile"]
    high_in = DEMO_PRESETS["Synthetic Example B — Recent & Prior Delays"]

    r1 = predict_credit_risk(low_in, bundle, include_local_explanation=True)
    r2 = predict_credit_risk(low_in, bundle, include_local_explanation=True)
    rh = predict_credit_risk(high_in, bundle, include_local_explanation=True)

    # Numerically deterministic within multi-threaded float summation tolerance
    assert np.isclose(r1.probability, r2.probability, atol=1e-13)
    assert 0.0 <= r1.probability <= 1.0
    assert 0.0 <= rh.probability <= 1.0
    assert rh.probability > r1.probability
    assert r1.threshold == pytest.approx(0.29)
    assert r1.predicted_class == int(r1.probability >= bundle.threshold)
    assert rh.predicted_class == int(rh.probability >= bundle.threshold)
    assert r1.risk_label == (
        "Higher estimated default risk"
        if r1.predicted_class == 1
        else "Lower estimated default risk"
    )
    assert r1.additivity_error is not None and r1.additivity_error < 1e-10
    assert rh.additivity_error is not None and rh.additivity_error < 1e-10


def test_prediction_service_rejects_bad_input_and_schema_mismatch() -> None:
    bundle = load_frozen_model_bundle()
    bad_in = DEFAULT_INPUT_VALUES.copy()
    bad_in["LIMIT_BAL"] = -1000.0
    with pytest.raises(PredictionError, match="LIMIT_BAL"):
        predict_credit_risk(bad_in, bundle)

    mismatched_bundle = replace(bundle, feature_names=bundle.feature_names[::-1])
    with pytest.raises(PredictionError, match="schema"):
        predict_credit_risk(DEFAULT_INPUT_VALUES, mismatched_bundle)


def test_prediction_service_handles_all_zero_dormant_account() -> None:
    bundle = load_frozen_model_bundle()
    dormant = DEFAULT_INPUT_VALUES.copy()
    dormant["PAY_0"] = -2
    for i in range(1, 7):
        dormant[f"BILL_AMT{i}"] = 0.0
        dormant[f"PAY_AMT{i}"] = 0.0
    res = predict_credit_risk(dormant, bundle, include_local_explanation=False)
    assert 0.0 <= res.probability <= 1.0
    assert res.engineered_summary["total_pay_to_bill_ratio"] is None
    assert len(res.warnings) >= 1


def test_prediction_service_input_order_invariant_and_failure_wrapped() -> None:
    bundle = load_frozen_model_bundle()
    canonical = DEMO_PRESETS["Synthetic Example B — Recent & Prior Delays"]
    reversed_keys = dict(reversed(list(canonical.items())))

    r_can = predict_credit_risk(canonical, bundle, include_local_explanation=False)
    r_rev = predict_credit_risk(reversed_keys, bundle, include_local_explanation=False)
    assert np.isclose(r_can.probability, r_rev.probability, atol=1e-13)
    assert r_can.predicted_class == r_rev.predicted_class

    class _FailingPipeline:
        def predict_proba(self, _x: object) -> object:
            raise RuntimeError("boom")

    failing_bundle = replace(bundle, pipeline=_FailingPipeline())  # type: ignore[arg-type]
    with pytest.raises(PredictionError, match="inference failed"):
        predict_credit_risk(canonical, failing_bundle, include_local_explanation=False)
