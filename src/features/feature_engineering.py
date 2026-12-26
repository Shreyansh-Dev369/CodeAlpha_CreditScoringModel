"""Stateless, deterministic, zero-leakage feature engineering for credit scoring."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import (
    BILL_AMOUNT_COLUMNS,
    PAY_AMOUNT_COLUMNS,
    PAY_STATUS_COLUMNS,
    PRIMARY_FEATURE_COLUMNS,
)
from src.features.feature_definitions import (
    ALL_MODEL_FEATURE_COLUMNS,
    ENGINEERED_FEATURE_COLUMNS,
    FORBIDDEN_MODEL_COLUMNS,
)


def _validate_raw_primary_columns(X: pd.DataFrame) -> None:
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, got {type(X).__name__}.")
    cols = set(X.columns)
    forbidden_present = sorted(cols & FORBIDDEN_MODEL_COLUMNS)
    if forbidden_present:
        raise ValueError(
            f"Forbidden non-predictive columns passed into feature engineering: "
            f"{forbidden_present}. Exclude ID, target, and demographics first."
        )
    missing = sorted(set(PRIMARY_FEATURE_COLUMNS) - cols)
    if missing:
        raise ValueError(f"Missing required primary financial columns: {missing}.")
    extra = sorted(cols - set(PRIMARY_FEATURE_COLUMNS))
    if extra:
        raise ValueError(
            f"Unexpected extra columns passed into feature engineering: {extra}. "
            "Refusing to silently drop unknown columns."
        )


def _safe_divide(
    numerator: np.ndarray[Any, Any], denominator: np.ndarray[Any, Any]
) -> np.ndarray[Any, Any]:
    """Divide numerator by denominator returning NaN wherever denominator <= 0 or non-finite."""
    num = np.asarray(numerator, dtype=np.float64)
    den = np.asarray(denominator, dtype=np.float64)
    out = np.full(num.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(num) & np.isfinite(den) & (den > 0.0)
    out[valid] = num[valid] / den[valid]
    return out


def engineer_features(X: pd.DataFrame, *, include_engineered: bool = True) -> pd.DataFrame:
    """Compute 24 stateless financial-behavior features strictly from the 19 primary columns.

    Guaranteed properties:
    - Does not mutate ``X``.
    - Rejects forbidden columns (ID, target, demographics) and unknown extra columns.
    - Uses verified reverse-chronological ordering (suffix 6 = Apr 2005 -> 1/0 = Sep 2005).
    - Produces ``NaN`` (never ``inf``) when ratio denominators are ``<= 0``.
    - Requires zero dataset-level fitting (safe to call identically on train, val, and test).
    """
    _validate_raw_primary_columns(X)

    base = X.loc[:, list(PRIMARY_FEATURE_COLUMNS)].copy(deep=True)
    if not include_engineered:
        return base

    # Check if row counts are 0 to preserve schema cleanly on empty DataFrames.
    if base.empty:
        empty_cols: dict[str, pd.Series] = {
            c: pd.Series(dtype="float64") for c in ENGINEERED_FEATURE_COLUMNS
        }
        return pd.concat([base, pd.DataFrame(empty_cols, index=base.index)], axis=1)

    bills = base.loc[:, list(BILL_AMOUNT_COLUMNS)].to_numpy(dtype=np.float64)
    pays = base.loc[:, list(PAY_AMOUNT_COLUMNS)].to_numpy(dtype=np.float64)
    statuses = base.loc[:, list(PAY_STATUS_COLUMNS)].to_numpy(dtype=np.float64)
    limit_bal = base["LIMIT_BAL"].to_numpy(dtype=np.float64)

    # Group A: Bill amount summaries
    avg_bill = np.mean(bills, axis=1)
    max_bill = np.max(bills, axis=1)
    min_bill = np.min(bills, axis=1)
    bill_range = max_bill - min_bill
    all_zero_bill = np.all(bills == 0.0, axis=1).astype(np.int64)

    # Group B: Previous payment summaries
    avg_pay = np.mean(pays, axis=1)
    max_pay = np.max(pays, axis=1)
    pay_std = np.std(pays, axis=1, ddof=1)
    num_zero_pay = np.sum(pays == 0.0, axis=1).astype(np.int64)
    all_zero_pay = np.all(pays == 0.0, axis=1).astype(np.int64)

    # Group C: Repayment behavior summaries
    num_delayed = np.sum(statuses >= 1.0, axis=1).astype(np.int64)
    num_severe_delayed = np.sum(statuses >= 2.0, axis=1).astype(np.int64)
    max_delay = np.maximum(0.0, np.max(statuses, axis=1))
    # Preserve NaN if PAY_0 itself is missing at inference time; else int {0, 1}.
    pay0_arr = base["PAY_0"].to_numpy(dtype=np.float64)
    recent_delay = np.where(np.isnan(pay0_arr), np.nan, (pay0_arr >= 1.0).astype(np.float64))

    # Group D: Financial relationship ratios & flags (strictly denominator-guarded)
    util_m1 = _safe_divide(bills[:, 0], limit_bal)
    avg_util = _safe_divide(avg_bill, limit_bal)
    over_limit_months = np.sum(bills > limit_bal[:, None], axis=1).astype(np.int64)
    negative_bill_months = np.sum(bills < 0.0, axis=1).astype(np.int64)

    # Lag-aligned ratios: PAY_AMT_t / BILL_AMT_{t+1} for t = 1..5 (Sep pay vs Aug bill, etc.)
    lag_ratios = np.column_stack(
        [_safe_divide(pays[:, idx], bills[:, idx + 1]) for idx in range(5)]
    )
    has_valid_lag = np.any(np.isfinite(lag_ratios), axis=1)
    lag_ratio_mean = np.full(len(base), np.nan, dtype=np.float64)
    if np.any(has_valid_lag):
        lag_ratio_mean[has_valid_lag] = np.nanmean(lag_ratios[has_valid_lag], axis=1)

    total_bill_sum = np.sum(bills, axis=1)
    total_pay_sum = np.sum(pays, axis=1)
    total_pay_to_bill = _safe_divide(total_pay_sum, total_bill_sum)

    # Group E: Chronological trends (newer minus older: Sep=index 0, Aug=1, Apr=5)
    bill_mom_latest = bills[:, 0] - bills[:, 1]
    bill_trend_apr_sep = _safe_divide(bills[:, 0] - bills[:, 5], limit_bal)
    pay_mom_latest = pays[:, 0] - pays[:, 1]
    pay_trend_apr_sep = _safe_divide(pays[:, 0] - pays[:, 5], limit_bal)

    engineered_df = pd.DataFrame(
        {
            "avg_bill_amt": avg_bill,
            "max_bill_amt": max_bill,
            "min_bill_amt": min_bill,
            "bill_amt_range": bill_range,
            "all_zero_bill_flag": all_zero_bill,
            "avg_pay_amt": avg_pay,
            "max_pay_amt": max_pay,
            "pay_amt_std": pay_std,
            "num_zero_pay_months": num_zero_pay,
            "all_zero_pay_flag": all_zero_pay,
            "num_delayed_months": num_delayed,
            "num_severe_delay_months": num_severe_delayed,
            "max_pay_delay": max_delay,
            "recent_delay_flag": recent_delay,
            "utilization_m1": util_m1,
            "avg_utilization": avg_util,
            "over_limit_months": over_limit_months,
            "negative_bill_months": negative_bill_months,
            "lagged_pay_to_bill_mean": lag_ratio_mean,
            "total_pay_to_bill_ratio": total_pay_to_bill,
            "bill_amt_mom_change_latest": bill_mom_latest,
            "bill_amt_trend_apr_to_sep": bill_trend_apr_sep,
            "pay_amt_mom_change_latest": pay_mom_latest,
            "pay_amt_trend_apr_to_sep": pay_trend_apr_sep,
        },
        index=base.index,
    )

    result = pd.concat([base, engineered_df], axis=1)
    return result.loc[:, list(ALL_MODEL_FEATURE_COLUMNS)]


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn-compatible stateless transformer producing 19 or 43 financial features."""

    def __init__(self, *, include_engineered: bool = True) -> None:
        self.include_engineered = include_engineered

    def fit(self, X: pd.DataFrame, y: Any = None) -> CreditFeatureEngineer:
        """Validate schema only; learns zero statistics from data."""
        _validate_raw_primary_columns(X)
        self.n_features_in_ = len(PRIMARY_FEATURE_COLUMNS)
        self.feature_names_in_ = np.array(PRIMARY_FEATURE_COLUMNS, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply stateless feature engineering deterministically."""
        return engineer_features(X, include_engineered=self.include_engineered)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray[Any, Any]:
        """Return ordered output feature names."""
        cols = ALL_MODEL_FEATURE_COLUMNS if self.include_engineered else PRIMARY_FEATURE_COLUMNS
        return np.array(cols, dtype=object)
