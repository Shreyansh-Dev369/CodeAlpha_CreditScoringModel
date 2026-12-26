"""Leakage-safe Scikit-learn preprocessing pipeline builders (no models trained)."""

from __future__ import annotations

from typing import Literal

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    BILL_AMOUNT_COLUMNS,
    PAY_AMOUNT_COLUMNS,
    PAY_STATUS_COLUMNS,
)
from src.features.feature_definitions import (
    CLIPPED_RATIO_COLUMNS,
    PAY_CATEGORICAL_COLUMNS,
    SKEWED_MONETARY_COLUMNS,
    STANDARD_NUMERIC_COLUMNS,
)
from src.features.feature_engineering import CreditFeatureEngineer
from src.preprocessing.transformers import SignedLog1pTransformer, TrainQuantileClipper

TreePayEncoding = Literal["ordinal_int", "onehot"]


def _build_logreg_column_transformer(
    *,
    include_engineered: bool,
    upper_clip_quantile: float | None,
) -> ColumnTransformer:
    if include_engineered:
        pay_cols = list(PAY_CATEGORICAL_COLUMNS)
        skewed_cols = list(SKEWED_MONETARY_COLUMNS)
        clipped_ratio_cols = list(CLIPPED_RATIO_COLUMNS)
        std_cols = list(STANDARD_NUMERIC_COLUMNS)
    else:
        pay_cols = list(PAY_STATUS_COLUMNS)
        skewed_cols = [*BILL_AMOUNT_COLUMNS, *PAY_AMOUNT_COLUMNS]
        clipped_ratio_cols = []
        std_cols = ["LIMIT_BAL"]

    pay_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    skewed_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("signed_log1p", SignedLog1pTransformer()),
            ("scaler", StandardScaler()),
        ]
    )
    std_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    transformers: list[tuple[str, Pipeline, list[str]]] = [
        ("pay_status_ohe", pay_pipe, pay_cols),
        ("skewed_monetary", skewed_pipe, skewed_cols),
    ]
    if clipped_ratio_cols:
        ratio_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
        if upper_clip_quantile is not None:
            ratio_steps.append(
                (
                    "train_clipper",
                    TrainQuantileClipper(
                        lower_quantile=0.0,
                        upper_quantile=upper_clip_quantile,
                    ),
                )
            )
        ratio_steps.append(("scaler", StandardScaler()))
        transformers.append(("clipped_ratios", Pipeline(steps=ratio_steps), clipped_ratio_cols))

    transformers.append(("standard_numeric", std_pipe, std_cols))
    return ColumnTransformer(
        transformers=transformers, remainder="drop", verbose_feature_names_out=True
    )


def build_logreg_preprocessing_pipeline(
    *,
    include_engineered: bool = True,
    upper_clip_quantile: float | None = 0.99,
    from_raw_19: bool = True,
) -> Pipeline:
    """Build Configuration A (Logistic Regression): OHE PAY_*, signed-log1p, clip, scale.

    When ``from_raw_19=True``, prepends ``CreditFeatureEngineer`` so a raw 19-column
    financial DataFrame can flow end-to-end through a single unfitted ``Pipeline``.
    When ``from_raw_19=False``, expects already-engineered 43-column ``X_{split}.csv``.
    """
    ct = _build_logreg_column_transformer(
        include_engineered=include_engineered,
        upper_clip_quantile=upper_clip_quantile,
    )
    steps: list[tuple[str, object]] = []
    if from_raw_19:
        steps.append(
            ("feature_engineering", CreditFeatureEngineer(include_engineered=include_engineered))
        )
    steps.append(("preprocessor", ct))
    return Pipeline(steps=steps)


def build_tree_preprocessing_pipeline(
    *,
    include_engineered: bool = True,
    pay_encoding: TreePayEncoding = "ordinal_int",
    from_raw_19: bool = True,
) -> Pipeline:
    """Build Configuration B (Decision Tree / Random Forest): impute only, no scaling.

    Supports ``pay_encoding='ordinal_int'`` (default) or ``'onehot'`` for Phase 05 CV tests.
    """
    if include_engineered:
        pay_cols = list(PAY_CATEGORICAL_COLUMNS)
        num_cols = [
            *SKEWED_MONETARY_COLUMNS,
            *CLIPPED_RATIO_COLUMNS,
            *STANDARD_NUMERIC_COLUMNS,
        ]
    else:
        pay_cols = list(PAY_STATUS_COLUMNS)
        num_cols = ["LIMIT_BAL", *BILL_AMOUNT_COLUMNS, *PAY_AMOUNT_COLUMNS]

    if pay_encoding == "onehot":
        pay_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
    elif pay_encoding == "ordinal_int":
        pay_pipe = Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent"))])
    else:
        raise ValueError(f"Unsupported pay_encoding='{pay_encoding}'. Use 'ordinal_int'|'onehot'.")

    num_pipe = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    ct = ColumnTransformer(
        transformers=[
            ("pay_status", pay_pipe, pay_cols),
            ("numeric_unscaled", num_pipe, num_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    steps: list[tuple[str, object]] = []
    if from_raw_19:
        steps.append(
            ("feature_engineering", CreditFeatureEngineer(include_engineered=include_engineered))
        )
    steps.append(("preprocessor", ct))
    return Pipeline(steps=steps)


def extract_output_feature_names(fitted_pipeline: Pipeline) -> list[str]:
    """Return ordered feature names emitted by a fitted preprocessing pipeline."""
    ct = fitted_pipeline.named_steps["preprocessor"]
    return [str(name) for name in ct.get_feature_names_out()]
