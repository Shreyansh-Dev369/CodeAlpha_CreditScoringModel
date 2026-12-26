"""Reproducible two-stage stratified splitting with row-aligned fairness metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    FAIRNESS_AUDIT_COLUMNS,
    IDENTIFIER_COLUMN,
    PRIMARY_FEATURE_COLUMNS,
    TARGET_COLUMN,
)
from src.data.validation import split_feature_groups


@dataclass(frozen=True)
class DatasetSplit:
    """Stratified train / validation / test split with strictly separated fairness metadata."""

    X_train: pd.DataFrame
    X_validation: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_validation: pd.Series
    y_test: pd.Series
    fairness_train: pd.DataFrame
    fairness_validation: pd.DataFrame
    fairness_test: pd.DataFrame
    id_train: pd.Series
    id_validation: pd.Series
    id_test: pd.Series


def stratified_train_val_test_split(
    df: pd.DataFrame,
    *,
    train_size: float = 0.70,
    validation_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> DatasetSplit:
    """Split a validated dataset into stratified train, validation, and test partitions.

    Raises ValueError if proportions do not sum to 1.0, IDs are duplicated, or any
    overlap occurs across splits. Preserves index alignment across X, y, fairness, and ID.
    """
    total_prop = train_size + validation_size + test_size
    if not np.isclose(total_prop, 1.0, atol=1e-9):
        raise ValueError(
            f"Split proportions must sum to 1.0, got {total_prop:.6f} "
            f"({train_size}, {validation_size}, {test_size})."
        )
    if any(p <= 0.0 for p in (train_size, validation_size, test_size)):
        raise ValueError("All split proportions must be strictly positive.")

    groups = split_feature_groups(df)
    ids = groups.identifiers
    if ids.duplicated().any():
        raise ValueError(f"Duplicate values detected in '{IDENTIFIER_COLUMN}'.")

    X = groups.primary_features.reset_index(drop=True)
    y = groups.target.reset_index(drop=True)
    fairness = groups.fairness_audit.reset_index(drop=True)
    id_series = ids.reset_index(drop=True)

    # First stage: train vs. temp (validation + test)
    idx_all = np.arange(len(df))
    idx_train, idx_temp = train_test_split(
        idx_all,
        train_size=train_size,
        stratify=y,
        random_state=random_state,
    )

    # Second stage: split temp into validation vs. test preserving exact relative share
    val_share_of_temp = validation_size / (validation_size + test_size)
    idx_val, idx_test = train_test_split(
        idx_temp,
        train_size=val_share_of_temp,
        stratify=y.iloc[idx_temp],
        random_state=random_state,
    )

    # Explicit non-overlap assertions on both positional index and record IDs
    s_tr, s_va, s_te = set(idx_train.tolist()), set(idx_val.tolist()), set(idx_test.tolist())
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te)
    assert len(s_tr) + len(s_va) + len(s_te) == len(df)

    id_tr = id_series.iloc[idx_train].reset_index(drop=True)
    id_va = id_series.iloc[idx_val].reset_index(drop=True)
    id_te = id_series.iloc[idx_test].reset_index(drop=True)
    assert not (set(id_tr) & set(id_va))
    assert not (set(id_tr) & set(id_te))
    assert not (set(id_va) & set(id_te))

    return DatasetSplit(
        X_train=X.iloc[idx_train].reset_index(drop=True),
        X_validation=X.iloc[idx_val].reset_index(drop=True),
        X_test=X.iloc[idx_test].reset_index(drop=True),
        y_train=y.iloc[idx_train].reset_index(drop=True),
        y_validation=y.iloc[idx_val].reset_index(drop=True),
        y_test=y.iloc[idx_test].reset_index(drop=True),
        fairness_train=fairness.iloc[idx_train].reset_index(drop=True),
        fairness_validation=fairness.iloc[idx_val].reset_index(drop=True),
        fairness_test=fairness.iloc[idx_test].reset_index(drop=True),
        id_train=id_tr,
        id_validation=id_va,
        id_test=id_te,
    )


def compute_split_diagnostics(split: DatasetSplit) -> dict[str, Any]:
    """Summarize split counts, class balance, and cross-split identical-profile overlap."""

    def _profile_set(frame: pd.DataFrame, cols: tuple[str, ...]) -> set[tuple[Any, ...]]:
        return set(frame.loc[:, list(cols)].itertuples(index=False, name=None))

    fin_cols = PRIMARY_FEATURE_COLUMNS
    full_cols = (*PRIMARY_FEATURE_COLUMNS, *FAIRNESS_AUDIT_COLUMNS)

    fin_tr = _profile_set(split.X_train, fin_cols)
    fin_va = _profile_set(split.X_validation, fin_cols)
    fin_te = _profile_set(split.X_test, fin_cols)

    full_tr = _profile_set(pd.concat([split.X_train, split.fairness_train], axis=1), full_cols)
    full_va = _profile_set(
        pd.concat([split.X_validation, split.fairness_validation], axis=1), full_cols
    )
    full_te = _profile_set(pd.concat([split.X_test, split.fairness_test], axis=1), full_cols)

    def _part_stats(y: pd.Series, ids: pd.Series) -> dict[str, Any]:
        cnt = int(len(y))
        pos = int((y == 1).sum())
        neg = int((y == 0).sum())
        return {
            "row_count": cnt,
            "class_0_count": neg,
            "class_1_count": pos,
            "default_rate_pct": round((pos / cnt) * 100.0, 4) if cnt > 0 else 0.0,
            "unique_ids": int(ids.nunique()),
        }

    return {
        "train": _part_stats(split.y_train, split.id_train),
        "validation": _part_stats(split.y_validation, split.id_validation),
        "test": _part_stats(split.y_test, split.id_test),
        "target_column": TARGET_COLUMN,
        "id_overlap_train_val": int(len(set(split.id_train) & set(split.id_validation))),
        "id_overlap_train_test": int(len(set(split.id_train) & set(split.id_test))),
        "id_overlap_val_test": int(len(set(split.id_validation) & set(split.id_test))),
        "shared_unique_19_financial_profiles": {
            "train_val": int(len(fin_tr & fin_va)),
            "train_test": int(len(fin_tr & fin_te)),
            "val_test": int(len(fin_va & fin_te)),
        },
        "shared_unique_23_feature_profiles": {
            "train_val": int(len(full_tr & full_va)),
            "train_test": int(len(full_tr & full_te)),
            "val_test": int(len(full_va & full_te)),
        },
    }
