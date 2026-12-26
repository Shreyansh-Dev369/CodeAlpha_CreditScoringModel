"""Inference service reusing Phase 04 feature engineering and Phase 08 Saabas paths."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.app.input_validation import validate_raw_inputs
from src.app.model_loader import ModelBundle
from src.config import PRIMARY_FEATURE_COLUMNS
from src.evaluation.metrics import validate_probabilities
from src.explainability.explainer import compute_saabas_contributions
from src.features.feature_engineering import engineer_features

logger = logging.getLogger(__name__)


class PredictionError(RuntimeError):
    """Raised when input validation, schema alignment, or model inference fails."""


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction output for display in the Streamlit UI."""

    probability: float
    threshold: float
    predicted_class: int
    risk_label: str
    model_version: str
    experiment_id: str
    calibration_method: str
    base_value: float | None = None
    additivity_error: float | None = None
    engineered_summary: dict[str, float | int | None] = field(default_factory=dict)
    top_risk_increasing: list[dict[str, Any]] = field(default_factory=list)
    top_risk_decreasing: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _format_driver_list(
    contrib_row: pd.Series, feature_row: pd.Series, *, positive: bool, top_k: int = 5
) -> list[dict[str, Any]]:
    ordered = contrib_row.sort_values(ascending=not positive)
    out: list[dict[str, Any]] = []
    for feat, delta in ordered.items():
        d_val = float(delta)
        if positive and d_val <= 0.0:
            continue
        if not positive and d_val >= 0.0:
            continue
        raw_v = feature_row[str(feat)]
        out.append(
            {
                "feature": str(feat),
                "feature_value": None if pd.isna(raw_v) else float(raw_v),
                "contribution": round(d_val, 6),
            }
        )
        if len(out) >= top_k:
            break
    return out


def predict_credit_risk(
    raw_inputs: dict[str, Any],
    bundle: ModelBundle,
    *,
    include_local_explanation: bool = True,
) -> PredictionResult:
    """Validate inputs, engineer Phase 04 features, infer probability, and apply threshold."""
    validation = validate_raw_inputs(raw_inputs)
    if not validation.is_valid:
        raise PredictionError(" ".join(validation.errors))

    # Build strict 1-row DataFrame in canonical 19-feature order (no demographics/ID)
    raw_row = {col: validation.cleaned_inputs[col] for col in PRIMARY_FEATURE_COLUMNS}
    raw_df = pd.DataFrame([raw_row], columns=list(PRIMARY_FEATURE_COLUMNS))

    try:
        features_df = engineer_features(raw_df, include_engineered=True)
    except Exception as exc:
        logger.warning("Feature engineering failed: %s", type(exc).__name__)
        raise PredictionError("Could not compute required financial summary features.") from exc

    # Enforce exact schema & column ordering against frozen model metadata
    expected_cols = list(bundle.feature_names)
    if list(features_df.columns) != expected_cols:
        raise PredictionError("Engineered feature schema does not match the frozen model.")

    numeric_matrix = features_df.to_numpy(dtype=np.float64)
    if np.any(np.isinf(numeric_matrix)):
        raise PredictionError("Computed features contain invalid infinite values.")

    try:
        raw_probs = bundle.pipeline.predict_proba(features_df)
        prob_arr = validate_probabilities(np.asarray(raw_probs)[:, 1], expected_len=1)
    except Exception as exc:
        logger.warning("Inference failed: %s", type(exc).__name__)
        raise PredictionError("Model inference failed to produce a valid probability.") from exc

    prob = float(prob_arr[0])
    threshold = float(bundle.threshold)
    pred_class = int(prob >= threshold)
    risk_label = (
        "Higher estimated default risk" if pred_class == 1 else "Lower estimated default risk"
    )

    # Extract concise read-only engineered summary for transparency
    summary_keys = (
        "num_delayed_months",
        "num_severe_delay_months",
        "max_pay_delay",
        "utilization_m1",
        "avg_utilization",
        "total_pay_to_bill_ratio",
    )
    eng_summary: dict[str, float | int | None] = {}
    for k in summary_keys:
        val = features_df.iloc[0][k]
        eng_summary[k] = None if pd.isna(val) else round(float(val), 4)

    base_val: float | None = None
    add_err: float | None = None
    top_inc: list[dict[str, Any]] = []
    top_dec: list[dict[str, Any]] = []
    if include_local_explanation:
        try:
            base_val_raw, contrib_df, add_err_raw = compute_saabas_contributions(
                bundle.pipeline, features_df
            )
            base_val = round(float(base_val_raw), 6)
            add_err = float(add_err_raw)
            top_inc = _format_driver_list(
                contrib_df.iloc[0], features_df.iloc[0], positive=True, top_k=5
            )
            top_dec = _format_driver_list(
                contrib_df.iloc[0], features_df.iloc[0], positive=False, top_k=5
            )
        except Exception as exc:
            logger.warning("Local explanation skipped: %s", type(exc).__name__)

    return PredictionResult(
        probability=round(prob, 6),
        threshold=threshold,
        predicted_class=pred_class,
        risk_label=risk_label,
        model_version=bundle.model_version,
        experiment_id=bundle.experiment_id,
        calibration_method=bundle.calibration_method,
        base_value=base_val,
        additivity_error=add_err,
        engineered_summary=eng_summary,
        top_risk_increasing=top_inc,
        top_risk_decreasing=top_dec,
        warnings=list(validation.warnings),
    )
