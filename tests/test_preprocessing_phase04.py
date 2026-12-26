"""Offline unit and leakage-prevention tests for Phase 04 feature engineering & pipelines.

All tests use controlled synthetic fixtures; no hardcoded full-dataset statistics are assumed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from src.config import (
    FAIRNESS_AUDIT_COLUMNS,
    IDENTIFIER_COLUMN,
    PRIMARY_FEATURE_COLUMNS,
    SEMANTIC_COLUMNS,
    TARGET_COLUMN,
)
from src.features.feature_definitions import (
    ALL_MODEL_FEATURE_COLUMNS,
    ENGINEERED_FEATURE_COLUMNS,
    build_feature_classification_table,
    build_processed_feature_dictionary,
)
from src.features.feature_engineering import CreditFeatureEngineer, engineer_features
from src.features.feature_validation import validate_feature_matrix
from src.preprocessing.pipelines import (
    build_logreg_preprocessing_pipeline,
    build_tree_preprocessing_pipeline,
    extract_output_feature_names,
)
from src.preprocessing.prepare import load_preprocessing_config, run_phase04_preparation
from src.preprocessing.splitting import (
    compute_split_diagnostics,
    stratified_train_val_test_split,
)
from src.preprocessing.transformers import SignedLog1pTransformer, TrainQuantileClipper


def _make_synthetic_dataset(n: int = 40, seed: int = 7) -> pd.DataFrame:
    """Create a deterministic, balanced binary dataset matching the 25-column schema."""
    rng = np.random.default_rng(seed)
    rows: list[list[int]] = []
    for i in range(n):
        target = 1 if i < n // 4 else 0
        limit = int(rng.choice([20_000, 50_000, 100_000, 200_000, 400_000]))
        sex = int(rng.choice([1, 2]))
        edu = int(rng.choice([1, 2, 3, 4]))
        mar = int(rng.choice([1, 2, 3]))
        age = int(rng.integers(22, 65))
        pay_codes = [int(rng.choice([-2, -1, 0, 1, 2, 3])) for _ in range(6)]
        bills = [int(rng.integers(-1_000, limit + 5_000)) for _ in range(6)]
        pays = [int(rng.integers(0, 25_000)) for _ in range(6)]
        rows.append([i + 1, limit, sex, edu, mar, age, *pay_codes, *bills, *pays, target])
    return pd.DataFrame(rows, columns=list(SEMANTIC_COLUMNS))


def test_stratified_split_sizes_reproducibility_alignment_and_no_overlap() -> None:
    df = _make_synthetic_dataset(n=40)
    sp1 = stratified_train_val_test_split(
        df, train_size=0.70, validation_size=0.15, test_size=0.15, random_state=42
    )
    sp2 = stratified_train_val_test_split(
        df, train_size=0.70, validation_size=0.15, test_size=0.15, random_state=42
    )

    assert len(sp1.X_train) == 28
    assert len(sp1.X_validation) == 6
    assert len(sp1.X_test) == 6

    pd.testing.assert_frame_equal(sp1.X_train, sp2.X_train)
    pd.testing.assert_series_equal(sp1.id_test, sp2.id_test)

    diag = compute_split_diagnostics(sp1)
    assert diag["id_overlap_train_val"] == 0
    assert diag["id_overlap_train_test"] == 0
    assert diag["id_overlap_val_test"] == 0

    # Verify exact row alignment back to source DataFrame via ID
    indexed = df.set_index(IDENTIFIER_COLUMN)
    for x_part, y_part, f_part, id_part in (
        (sp1.X_train, sp1.y_train, sp1.fairness_train, sp1.id_train),
        (sp1.X_validation, sp1.y_validation, sp1.fairness_validation, sp1.id_validation),
        (sp1.X_test, sp1.y_test, sp1.fairness_test, sp1.id_test),
    ):
        assert list(x_part.columns) == list(PRIMARY_FEATURE_COLUMNS)
        assert list(f_part.columns) == list(FAIRNESS_AUDIT_COLUMNS)
        assert IDENTIFIER_COLUMN not in x_part.columns
        assert TARGET_COLUMN not in x_part.columns
        np.testing.assert_array_equal(
            y_part.to_numpy(), indexed.loc[id_part, TARGET_COLUMN].to_numpy()
        )
        np.testing.assert_array_equal(
            f_part["AGE"].to_numpy(), indexed.loc[id_part, "AGE"].to_numpy()
        )

    with pytest.raises(ValueError, match="sum to 1.0"):
        stratified_train_val_test_split(df, train_size=0.6, validation_size=0.2, test_size=0.1)


def test_feature_engineering_exact_math_and_zero_denominator_guards() -> None:
    # Row 0: hand-calculated normal row; Row 1: all-zero bills & payments; Row 2: LIMIT_BAL=0 edge
    raw = pd.DataFrame(
        [
            [
                100_000,
                2,
                1,
                0,
                -1,
                -2,
                0,  # PAY_0, 2, 3, 4, 5, 6
                120_000,
                100_000,
                80_000,
                60_000,
                40_000,
                20_000,  # BILL_AMT1..6 (Sep -> Apr)
                50_000,
                40_000,
                0,
                10_000,
                20_000,
                0,  # PAY_AMT1..6 (Sep -> Apr)
            ],
            [
                50_000,
                -2,
                -2,
                -2,
                -2,
                -2,
                -2,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
            [
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                -500,
                -100,
                0,
                0,
                0,
                0,
                100,
                0,
                0,
                0,
                0,
                0,
            ],
        ],
        columns=list(PRIMARY_FEATURE_COLUMNS),
    )
    snapshot = raw.copy(deep=True)
    out = engineer_features(raw)

    pd.testing.assert_frame_equal(raw, snapshot)
    assert list(out.columns) == list(ALL_MODEL_FEATURE_COLUMNS)
    assert len(ENGINEERED_FEATURE_COLUMNS) == 24
    validate_feature_matrix(out, expect_engineered=True, allow_guarded_nans=True)

    r0 = out.iloc[0]
    assert r0["avg_bill_amt"] == pytest.approx(70_000.0)
    assert r0["max_bill_amt"] == pytest.approx(120_000.0)
    assert r0["min_bill_amt"] == pytest.approx(20_000.0)
    assert r0["bill_amt_range"] == pytest.approx(100_000.0)
    assert r0["all_zero_bill_flag"] == 0
    assert r0["avg_pay_amt"] == pytest.approx(20_000.0)
    assert r0["max_pay_amt"] == pytest.approx(50_000.0)
    assert r0["num_zero_pay_months"] == 2
    assert r0["all_zero_pay_flag"] == 0
    assert r0["num_delayed_months"] == 2
    assert r0["num_severe_delay_months"] == 1
    assert r0["max_pay_delay"] == 2
    assert r0["recent_delay_flag"] == 1
    assert r0["utilization_m1"] == pytest.approx(1.2)
    assert r0["avg_utilization"] == pytest.approx(0.7)
    assert r0["over_limit_months"] == 1
    assert r0["negative_bill_months"] == 0
    # Lagged ratios: 50k/100k=0.5, 40k/80k=0.5, 0/60k=0.0, 10k/40k=0.25, 20k/20k=1.0 => mean=0.45
    assert r0["lagged_pay_to_bill_mean"] == pytest.approx(0.45)
    assert r0["total_pay_to_bill_ratio"] == pytest.approx(120_000.0 / 420_000.0)
    assert r0["bill_amt_mom_change_latest"] == pytest.approx(20_000.0)
    assert r0["bill_amt_trend_apr_to_sep"] == pytest.approx(1.0)
    assert r0["pay_amt_mom_change_latest"] == pytest.approx(10_000.0)
    assert r0["pay_amt_trend_apr_to_sep"] == pytest.approx(0.5)

    r1 = out.iloc[1]
    assert r1["all_zero_bill_flag"] == 1
    assert r1["all_zero_pay_flag"] == 1
    assert r1["max_pay_delay"] == 0  # clipped at 0 (no undocumented -2 ordering!)
    assert math.isnan(r1["lagged_pay_to_bill_mean"])
    assert math.isnan(r1["total_pay_to_bill_ratio"])

    r2 = out.iloc[2]
    assert r2["negative_bill_months"] == 2
    assert math.isnan(r2["utilization_m1"])
    assert math.isnan(r2["avg_utilization"])
    assert math.isnan(r2["bill_amt_trend_apr_to_sep"])
    assert math.isnan(r2["pay_amt_trend_apr_to_sep"])
    assert math.isnan(r2["total_pay_to_bill_ratio"])


def test_feature_engineering_rejects_forbidden_missing_and_extra_columns() -> None:
    df = _make_synthetic_dataset(n=8)
    raw_19 = df.loc[:, list(PRIMARY_FEATURE_COLUMNS)]

    with pytest.raises(ValueError, match="Forbidden non-predictive columns"):
        engineer_features(pd.concat([raw_19, df[["SEX"]]], axis=1))
    with pytest.raises(ValueError, match="Forbidden non-predictive columns"):
        engineer_features(pd.concat([raw_19, df[[IDENTIFIER_COLUMN]]], axis=1))
    with pytest.raises(ValueError, match="Forbidden non-predictive columns"):
        engineer_features(pd.concat([raw_19, df[[TARGET_COLUMN]]], axis=1))
    with pytest.raises(ValueError, match="Missing required primary"):
        engineer_features(raw_19.drop(columns=["LIMIT_BAL"]))
    with pytest.raises(ValueError, match="Unexpected extra columns"):
        engineer_features(raw_19.assign(MYSTERY=1))


def test_signed_log1p_and_train_quantile_clipper() -> None:
    sl = SignedLog1pTransformer()
    vals = np.array([[-10.0], [0.0], [10.0]])
    with pytest.raises(NotFittedError):
        sl.transform(vals)
    sl.fit(vals)
    res = sl.transform(vals)
    assert res[0, 0] == pytest.approx(-math.log1p(10.0))
    assert res[1, 0] == pytest.approx(0.0)
    assert res[2, 0] == pytest.approx(math.log1p(10.0))

    clipper = TrainQuantileClipper(lower_quantile=0.0, upper_quantile=0.75)
    with pytest.raises(NotFittedError):
        clipper.transform(np.array([[1.0]]))
    train_arr = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]])
    clipper.fit(train_arr)
    assert clipper.lower_bounds_[0] == pytest.approx(0.0)
    assert clipper.upper_bounds_[0] == pytest.approx(3.0)
    clipped_test = clipper.transform(np.array([[-5.0], [2.0], [999.0]]))
    np.testing.assert_allclose(clipped_test, [[0.0], [2.0], [3.0]])


def test_pipelines_are_leakage_free_and_handle_unseen_categories_and_nans() -> None:
    df = _make_synthetic_dataset(n=40)
    split = stratified_train_val_test_split(df, random_state=42)

    X_tr_raw = split.X_train.copy()
    X_va_raw = split.X_validation.copy()

    # Inject extreme outlier and unseen PAY_0=9 into validation set ONLY
    X_va_raw.loc[0, "PAY_0"] = 9
    X_va_raw.loc[0, "PAY_AMT1"] = 50_000_000
    X_va_raw.loc[0, "BILL_AMT2"] = 1

    # Also test defensive NaN imputation inside pipeline
    X_va_nan = X_va_raw.copy()
    X_va_nan["LIMIT_BAL"] = X_va_nan["LIMIT_BAL"].astype(float)
    X_va_nan.loc[1, "LIMIT_BAL"] = np.nan

    lr_clean = build_logreg_preprocessing_pipeline(include_engineered=True, from_raw_19=True)
    lr_clean.fit(X_tr_raw)
    out_va_clean = lr_clean.transform(X_va_raw)
    out_va_nan = lr_clean.transform(X_va_nan)
    names = extract_output_feature_names(lr_clean)

    assert out_va_clean.shape == (len(X_va_raw), len(names))
    assert np.isfinite(out_va_clean).all()
    assert np.isfinite(out_va_nan).all()

    # Confirm learned clipper bounds & scaler mean come strictly from X_tr_raw
    ct = lr_clean.named_steps["preprocessor"]
    train_clipper = ct.named_transformers_["clipped_ratios"].named_steps["train_clipper"]
    bound_before = train_clipper.upper_bounds_.copy()
    _ = lr_clean.transform(X_va_raw)
    np.testing.assert_array_equal(train_clipper.upper_bounds_, bound_before)

    # Confirm tree pipeline preserves unscaled magnitudes and handles unseen/NaN
    tree_pipe = build_tree_preprocessing_pipeline(
        include_engineered=True, pay_encoding="ordinal_int", from_raw_19=True
    )
    tree_pipe.fit(X_tr_raw)
    tree_out = tree_pipe.transform(X_va_nan)
    assert tree_out.shape == (len(X_va_nan), len(ALL_MODEL_FEATURE_COLUMNS))
    assert np.isfinite(tree_out).all()
    # LIMIT_BAL column in tree output stays on NT$ scale (mean >> 1000)
    limit_idx = extract_output_feature_names(tree_pipe).index("numeric_unscaled__LIMIT_BAL")
    assert float(np.median(tree_out[:, limit_idx])) > 10_000.0

    # Confirm CreditFeatureEngineer agrees with raw_19 pipeline output width
    eng = CreditFeatureEngineer(include_engineered=True).fit(X_tr_raw)
    assert eng.transform(X_tr_raw).shape[1] == 43


def test_run_phase04_preparation_exports_all_artifacts_without_mutating_source(
    tmp_path: Path,
) -> None:
    df = _make_synthetic_dataset(n=40)
    snapshot = df.copy(deep=True)
    cfg = load_preprocessing_config()
    out_dir = tmp_path / "phase_04"
    rep_dir = tmp_path / "reports"

    meta = run_phase04_preparation(df, config=cfg, output_dir=out_dir, reports_dir=rep_dir)

    pd.testing.assert_frame_equal(df, snapshot)
    assert meta["models_trained"] is False
    assert meta["fitted_pipelines_saved"] is False
    for fname in meta["output_files"]:
        assert (out_dir / fname).is_file()

    assert (rep_dir / "phase_04_feature_classification.csv").is_file()
    assert (rep_dir / "phase_04_processed_feature_dictionary.csv").is_file()

    manifest = json.loads((out_dir / "split_manifest.json").read_text(encoding="utf-8"))
    assert manifest["diagnostics"]["id_overlap_train_val"] == 0
    assert manifest["diagnostics"]["id_overlap_train_test"] == 0
    assert manifest["diagnostics"]["id_overlap_val_test"] == 0

    X_tr = pd.read_csv(out_dir / "X_train.csv")
    y_tr = pd.read_csv(out_dir / "y_train.csv")
    f_tr = pd.read_csv(out_dir / "fairness_train.csv")
    assert X_tr.shape == (28, 43)
    assert len(y_tr) == len(X_tr) == len(f_tr)
    assert set(y_tr[TARGET_COLUMN].unique()).issubset({0, 1})

    cls_tbl = build_feature_classification_table(df)
    assert int(cls_tbl["included_in_model"].sum()) == 43
    assert len(build_processed_feature_dictionary()) == 43
