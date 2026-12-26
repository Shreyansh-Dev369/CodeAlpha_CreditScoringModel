"""Minimal, reusable Scikit-learn transformers for skewed credit features."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class SignedLog1pTransformer(BaseEstimator, TransformerMixin):
    """Stateless transform ``sign(x) * log1p(|x|)`` preserving negative credits & diffs."""

    def fit(self, X: Any, y: Any = None) -> SignedLog1pTransformer:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D input, got shape {arr.shape}.")
        self.n_features_in_ = arr.shape[1]
        return self

    def transform(self, X: Any) -> np.ndarray[Any, Any]:
        check_is_fitted(self, "n_features_in_")
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected 2D input with {self.n_features_in_} columns, got shape {arr.shape}."
            )
        return np.asarray(np.sign(arr) * np.log1p(np.abs(arr)), dtype=np.float64)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray[Any, Any]:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        check_is_fitted(self, "n_features_in_")
        return np.asarray([f"signed_log1p_{i}" for i in range(self.n_features_in_)], dtype=object)


class TrainQuantileClipper(BaseEstimator, TransformerMixin):
    """Learn per-column quantile bounds strictly on training data and clip future inputs."""

    def __init__(
        self,
        *,
        lower_quantile: float | None = 0.0,
        upper_quantile: float | None = 0.99,
    ) -> None:
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X: Any, y: Any = None) -> TrainQuantileClipper:
        if self.lower_quantile is not None and not (0.0 <= self.lower_quantile <= 1.0):
            raise ValueError("lower_quantile must be in [0, 1] or None.")
        if self.upper_quantile is not None and not (0.0 <= self.upper_quantile <= 1.0):
            raise ValueError("upper_quantile must be in [0, 1] or None.")
        if (
            self.lower_quantile is not None
            and self.upper_quantile is not None
            and self.lower_quantile > self.upper_quantile
        ):
            raise ValueError("lower_quantile cannot exceed upper_quantile.")

        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D input, got shape {arr.shape}.")

        n_cols = arr.shape[1]
        lows = np.full(n_cols, -np.inf, dtype=np.float64)
        highs = np.full(n_cols, np.inf, dtype=np.float64)

        for j in range(n_cols):
            col = arr[:, j]
            finite = col[np.isfinite(col)]
            if finite.size == 0:
                continue
            if self.lower_quantile is not None:
                lows[j] = float(np.quantile(finite, self.lower_quantile))
            if self.upper_quantile is not None:
                highs[j] = float(np.quantile(finite, self.upper_quantile))

        self.lower_bounds_ = lows
        self.upper_bounds_ = highs
        self.n_features_in_ = n_cols
        return self

    def transform(self, X: Any) -> np.ndarray[Any, Any]:
        check_is_fitted(self, ["lower_bounds_", "upper_bounds_", "n_features_in_"])
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected 2D input with {self.n_features_in_} columns, got shape {arr.shape}."
            )
        return np.asarray(
            np.clip(arr, self.lower_bounds_, self.upper_bounds_),
            dtype=np.float64,
        )

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray[Any, Any]:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        check_is_fitted(self, "n_features_in_")
        return np.asarray([f"clipped_{i}" for i in range(self.n_features_in_)], dtype=object)
