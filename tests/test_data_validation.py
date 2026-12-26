"""Offline unit tests for src.data.validation and audit report rendering."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from src.config import (
    FAIRNESS_AUDIT_COLUMNS,
    IDENTIFIER_COLUMN,
    PRIMARY_FEATURE_COLUMNS,
    RAW_COLUMNS,
    SEMANTIC_COLUMNS,
    TARGET_COLUMN,
)
from src.data.audit import (
    compute_duplicate_audit,
    compute_iqr_outlier_stats,
    compute_target_distribution,
    render_data_quality_report,
)
from src.data.validation import split_feature_groups, validate_dataset


def _make_clean_semantic_df() -> pd.DataFrame:
    rows = [
        [
            1,
            50000,
            1,
            1,
            1,
            30,
            1,
            -1,
            1,
            1,
            1,
            1,
            10000,
            9000,
            8000,
            7000,
            6000,
            5000,
            2000,
            2000,
            1500,
            1500,
            1000,
            1000,
            1,
        ],
        [
            2,
            80000,
            2,
            2,
            2,
            35,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            5000,
            4000,
            3000,
            2000,
            1000,
            0,
            4000,
            3000,
            2000,
            1000,
            500,
            0,
            0,
        ],
        [
            3,
            120000,
            2,
            3,
            1,
            42,
            2,
            2,
            1,
            -1,
            -1,
            -1,
            40000,
            38000,
            36000,
            34000,
            32000,
            30000,
            0,
            1000,
            1000,
            1500,
            1500,
            2000,
            1,
        ],
        [
            4,
            200000,
            1,
            2,
            2,
            28,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            12000,
            11000,
            10000,
            9000,
            8000,
            7000,
            11000,
            10000,
            9000,
            8000,
            7000,
            6000,
            0,
        ],
    ]
    return pd.DataFrame(rows, columns=list(SEMANTIC_COLUMNS))


def test_clean_semantic_and_raw_schemas_pass_without_warnings() -> None:
    sem_df = _make_clean_semantic_df()
    report_sem = validate_dataset(sem_df)
    assert report_sem.is_valid is True
    assert report_sem.error_count == 0
    assert report_sem.warning_count == 0
    assert report_sem.summary["detected_schema"] == "semantic"

    raw_df = sem_df.copy()
    raw_df.columns = list(RAW_COLUMNS)
    report_raw = validate_dataset(raw_df)
    assert report_raw.is_valid is True
    assert report_raw.warning_count == 0
    assert report_raw.summary["detected_schema"] == "raw_uci_csv"


def test_missing_required_columns_and_extra_column() -> None:
    df = _make_clean_semantic_df().drop(columns=["LIMIT_BAL"])
    df["EXTRA_COL"] = 1
    report = validate_dataset(df)
    assert report.is_valid is False
    checks = {i.check for i in report.errors()}
    warn_checks = {i.check for i in report.warnings()}
    assert "required_columns" in checks
    assert "extra_columns" in warn_checks


def test_data_type_checks_catch_strings_floats_and_bools() -> None:
    df = _make_clean_semantic_df()
    df["LIMIT_BAL"] = df["LIMIT_BAL"].astype(str)
    df["BILL_AMT1"] = [100.5, 200.0, 300.0, 400.0]
    df["PAY_AMT1"] = df["PAY_AMT1"].astype(float)
    df["SEX"] = [True, False, True, False]

    report = validate_dataset(df)
    assert report.is_valid is False
    err_cols = {(i.check, i.column) for i in report.errors()}
    warn_cols = {(i.check, i.column) for i in report.warnings()}
    assert ("data_type", "LIMIT_BAL") in err_cols
    assert ("data_type", "BILL_AMT1") in err_cols
    assert ("data_type", "SEX") in err_cols
    assert ("data_type", "PAY_AMT1") in warn_cols


def test_target_encoding_and_unexpected_values() -> None:
    df_bad = _make_clean_semantic_df()
    df_bad.loc[0, TARGET_COLUMN] = 2
    report_bad = validate_dataset(df_bad)
    assert report_bad.is_valid is False
    assert any(i.check == "target_encoding" for i in report_bad.errors())

    df_single = _make_clean_semantic_df()
    df_single[TARGET_COLUMN] = 0
    report_single = validate_dataset(df_single)
    assert report_single.is_valid is False
    assert any(i.check == "target_single_class" for i in report_single.errors())


def test_duplicate_detection_full_id_and_feature_target() -> None:
    df = _make_clean_semantic_df()
    # Exact duplicate row (including ID)
    exact_dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    rep_exact = validate_dataset(exact_dup)
    assert rep_exact.is_valid is False
    assert any(i.check == "duplicate_ids" for i in rep_exact.errors())
    assert any(i.check == "exact_duplicates" for i in rep_exact.warnings())

    # Different ID, identical features & target
    row_copy = df.iloc[[0]].copy()
    row_copy.loc[row_copy.index[0], IDENTIFIER_COLUMN] = 999
    ft_dup = pd.concat([df, row_copy], ignore_index=True)
    rep_ft = validate_dataset(ft_dup)
    assert rep_ft.is_valid is True
    assert any(i.check == "duplicate_feature_target_excl_id" for i in rep_ft.warnings())


def test_missing_value_detection_distinguishes_severity() -> None:
    df = _make_clean_semantic_df()
    df["BILL_AMT2"] = df["BILL_AMT2"].astype(float)
    df.loc[1, "BILL_AMT2"] = np.nan
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(float)
    df.loc[0, TARGET_COLUMN] = np.nan

    report = validate_dataset(df)
    assert report.is_valid is False
    assert any(i.check == "missing_values" and i.column == TARGET_COLUMN for i in report.errors())
    assert any(i.check == "missing_values" and i.column == "BILL_AMT2" for i in report.warnings())
    assert report.summary["missing_value_total"] == 2


def test_unexpected_categorical_values() -> None:
    df = _make_clean_semantic_df()
    df.loc[0, "EDUCATION"] = 5
    df.loc[1, "MARRIAGE"] = 0
    df.loc[2, "SEX"] = 3
    df.loc[0, "PAY_0"] = 0
    df.loc[1, "PAY_2"] = -2
    df.loc[2, "PAY_3"] = 10

    report = validate_dataset(df)
    assert report.is_valid is False
    warns = {(i.check, i.column) for i in report.warnings()}
    errs = {(i.check, i.column) for i in report.errors()}
    assert ("unexpected_category", "EDUCATION") in warns
    assert ("unexpected_category", "MARRIAGE") in warns
    assert ("unexpected_category", "SEX") in warns
    assert ("undocumented_category", "PAY_0") in warns
    assert ("undocumented_category", "PAY_2") in warns
    assert ("unexpected_category", "PAY_3") in errs


def test_range_checks_distinguish_bill_warnings_from_payment_errors() -> None:
    df = _make_clean_semantic_df()
    df.loc[0, "BILL_AMT1"] = -500
    df.loc[1, "BILL_AMT2"] = 500_000  # exceeds LIMIT_BAL
    df.loc[2, "PAY_AMT1"] = -100
    df.loc[3, "AGE"] = 150
    df.loc[0, "LIMIT_BAL"] = 0

    report = validate_dataset(df)
    assert report.is_valid is False
    errs = {(i.check, i.column) for i in report.errors()}
    warns = {(i.check, i.column) for i in report.warnings()}
    assert ("negative_bill_amount", "BILL_AMT1") in warns
    assert ("over_limit_bill", "BILL_AMT2") in warns
    assert ("negative_payment_amount", "PAY_AMT1") in errs
    assert ("impossible_age", "AGE") in errs
    assert ("invalid_credit_limit", "LIMIT_BAL") in errs


def test_empty_dataset_rejected() -> None:
    empty_df = pd.DataFrame(columns=list(SEMANTIC_COLUMNS))
    report = validate_dataset(empty_df)
    assert report.is_valid is False
    assert any(i.check == "empty_dataset" for i in report.errors())


def test_split_feature_groups_excludes_id_demographics_and_target() -> None:
    df = _make_clean_semantic_df()
    groups = split_feature_groups(df)

    assert list(groups.primary_features.columns) == list(PRIMARY_FEATURE_COLUMNS)
    assert list(groups.fairness_audit.columns) == list(FAIRNESS_AUDIT_COLUMNS)
    assert groups.identifiers.name == IDENTIFIER_COLUMN
    assert groups.target.name == TARGET_COLUMN
    assert IDENTIFIER_COLUMN not in groups.primary_features.columns
    assert TARGET_COLUMN not in groups.primary_features.columns
    for demo_col in FAIRNESS_AUDIT_COLUMNS:
        assert demo_col not in groups.primary_features.columns


def test_validation_report_and_quality_report_generation() -> None:
    df = _make_clean_semantic_df()
    report = validate_dataset(df)
    payload = report.to_dict()
    encoded = json.dumps(payload)
    assert json.loads(encoded)["is_valid"] is True

    outlier_stats = {"LIMIT_BAL": compute_iqr_outlier_stats(df["LIMIT_BAL"])}
    target_stats = compute_target_distribution(df)
    assert target_stats["total"] == 4
    assert target_stats["class_0_count"] == 2
    assert target_stats["class_1_count"] == 2
    assert target_stats["imbalance_ratio_neg_to_pos"] == pytest.approx(1.0)

    audit = {
        "acquisition": {
            "retrieved_at_utc": "2026-12-25T00:00:00+00:00",
            "local_filename": "raw.csv",
            "file_size_bytes": 123,
            "file_format": "CSV",
            "sha256": "0" * 64,
        },
        "row_count": len(df),
        "column_count": df.shape[1],
        "memory_usage_bytes": int(df.memory_usage(deep=True).sum()),
        "processed_sha256": "1" * 64,
        "processed_matches_raw": True,
        "validation": payload,
        "target_distribution": target_stats,
        "duplicates": compute_duplicate_audit(df),
        "domain_anomalies": {
            "sex_counts": {1: 2, 2: 2},
            "education_counts": {1: 1, 2: 2, 3: 1},
            "marriage_counts": {1: 2, 2: 2},
            "pay_status_union_values": [-1, 1, 2],
            "all_six_bills_zero_count": 0,
            "all_six_payments_zero_count": 0,
            "bill_amount_checks": {
                f"BILL_AMT{i}": {"negative_count": 0, "zero_count": 0, "over_limit_count": 0}
                for i in range(1, 7)
            },
            "pay_amount_checks": {
                f"PAY_AMT{i}": {"negative_count": 0, "zero_count": 0} for i in range(1, 7)
            },
        },
        "outlier_stats": outlier_stats,
        "column_overview": [
            {
                "column": "ID",
                "dtype": "int64",
                "role": "identifier",
                "missing_count": 0,
                "missing_pct": 0.0,
                "unique_count": 4,
                "min": 1,
                "max": 4,
            }
        ],
    }
    markdown = render_data_quality_report(audit)
    assert "# Data Quality Report" in markdown
    assert "PASS (0 errors)" in markdown
    assert "1.00 : 1" in markdown
