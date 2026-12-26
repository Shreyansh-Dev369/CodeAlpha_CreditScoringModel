"""Validation checks for engineered and model-ready feature matrices."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import PRIMARY_FEATURE_COLUMNS
from src.features.feature_definitions import (
    ALL_MODEL_FEATURE_COLUMNS,
    FORBIDDEN_MODEL_COLUMNS,
    GUARDED_RATIO_COLUMNS,
)


def validate_feature_matrix(
    X: pd.DataFrame,
    *,
    expect_engineered: bool = True,
    allow_guarded_nans: bool = True,
    expected_rows: int | None = None,
) -> dict[str, Any]:
    """Validate schema, forbidden-column absence, finiteness, and NaN policy."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, got {type(X).__name__}.")

    forbidden_found = sorted(set(X.columns) & FORBIDDEN_MODEL_COLUMNS)
    if forbidden_found:
        raise ValueError(
            f"Leakage detected! Forbidden columns in feature matrix: {forbidden_found}"
        )

    expected_cols = (
        list(ALL_MODEL_FEATURE_COLUMNS) if expect_engineered else list(PRIMARY_FEATURE_COLUMNS)
    )
    if list(X.columns) != expected_cols:
        missing = sorted(set(expected_cols) - set(X.columns))
        extra = sorted(set(X.columns) - set(expected_cols))
        raise ValueError(
            f"Feature matrix schema mismatch. Missing={missing}, Extra={extra}, "
            f"OrderMatch={list(X.columns) == expected_cols}"
        )

    if expected_rows is not None and len(X) != expected_rows:
        raise ValueError(f"Row count mismatch: expected {expected_rows}, got {len(X)}.")

    arr = X.to_numpy(dtype=np.float64)
    inf_count = int(np.isinf(arr).sum())
    if inf_count > 0:
        raise ValueError(f"Feature matrix contains {inf_count} infinite values.")

    nan_counts = {col: int(cnt) for col, cnt in X.isna().sum().items() if cnt > 0}
    disallowed_nans = (
        {col: cnt for col, cnt in nan_counts.items() if col not in GUARDED_RATIO_COLUMNS}
        if allow_guarded_nans
        else nan_counts
    )
    if disallowed_nans:
        raise ValueError(f"Disallowed NaN values detected in columns: {disallowed_nans}")

    return {
        "valid": True,
        "rows": int(X.shape[0]),
        "columns": int(X.shape[1]),
        "inf_count": inf_count,
        "nan_counts_by_column": nan_counts,
        "total_nan_cells": int(sum(nan_counts.values())),
    }


def validate_transformed_array(
    arr: np.ndarray[Any, Any],
    *,
    expected_rows: int | None = None,
    expected_cols: int | None = None,
) -> dict[str, Any]:
    """Validate final pipeline numeric output matrix (must be finite with zero NaNs)."""
    if expected_rows is not None and arr.shape[0] != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {arr.shape[0]}.")
    if expected_cols is not None and arr.shape[1] != expected_cols:
        raise ValueError(f"Expected {expected_cols} columns, got {arr.shape[1]}.")
    nan_count = int(np.isnan(arr).sum())
    inf_count = int(np.isinf(arr).sum())
    if nan_count > 0 or inf_count > 0:
        raise ValueError(
            f"Transformed array is not clean: nan_count={nan_count}, inf_count={inf_count}."
        )
    return {
        "rows": int(arr.shape[0]),
        "columns": int(arr.shape[1]),
        "nan_count": nan_count,
        "inf_count": inf_count,
    }
