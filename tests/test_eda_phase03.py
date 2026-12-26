"""Offline unit tests for Phase 03 EDA calculations, exports, and plotting.

Uses small controlled fixtures rather than hardcoded full-dataset truths.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest
from src.config import FAIRNESS_AUDIT_COLUMNS, IDENTIFIER_COLUMN, SEMANTIC_COLUMNS, TARGET_COLUMN
from src.eda.analysis import (
    CHRONO_BILL_COLUMNS,
    CHRONO_MONTH_LABELS,
    CHRONO_PAY_AMT_COLUMNS,
    CHRONO_PAY_STATUS_COLUMNS,
    build_feature_dictionary,
    compute_bivariate_numerical_summary,
    compute_correlation_analysis,
    compute_default_rates_by_group,
    compute_descriptive_statistics,
    compute_monthly_patterns,
    compute_outlier_analysis,
    compute_pay_status_frequencies,
    compute_target_analysis,
    get_feature_engineering_candidates,
    holm_bonferroni_adjust,
    run_statistical_tests,
    wilson_ci,
)
from src.eda.pipeline import run_phase03_eda


def _make_fixture_df() -> pd.DataFrame:
    """Create a deterministic 12-row dataset covering codes, edge cases, and both targets."""
    rows = [
        # ID, LIMIT, SEX, EDU, MAR, AGE, PAY_0,2,3,4,5,6, BILL1..6, PAY_AMT1..6, target
        [
            1,
            20000,
            1,
            1,
            1,
            25,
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
            0,
        ],
        [
            2,
            40000,
            2,
            2,
            2,
            30,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            3000,
            2500,
            2000,
            1500,
            1000,
            500,
            2500,
            2000,
            1500,
            1000,
            500,
            500,
            0,
        ],
        [
            3,
            60000,
            1,
            2,
            1,
            35,
            0,
            0,
            0,
            0,
            0,
            0,
            10000,
            9000,
            8000,
            7000,
            6000,
            5000,
            2000,
            1800,
            1600,
            1400,
            1200,
            1000,
            0,
        ],
        [
            4,
            80000,
            2,
            3,
            2,
            40,
            1,
            0,
            0,
            0,
            0,
            0,
            25000,
            24000,
            23000,
            22000,
            21000,
            20000,
            1000,
            1000,
            1000,
            1000,
            1000,
            1000,
            1,
        ],
        [
            5,
            100000,
            1,
            3,
            1,
            45,
            2,
            2,
            2,
            1,
            0,
            0,
            120000,
            110000,
            100000,
            90000,
            80000,
            70000,
            0,
            500,
            500,
            500,
            500,
            500,
            1,
        ],
        [
            6,
            150000,
            2,
            4,
            3,
            50,
            -1,
            -1,
            0,
            0,
            0,
            0,
            -500,
            1000,
            2000,
            3000,
            4000,
            5000,
            1500,
            2000,
            3000,
            4000,
            5000,
            5000,
            0,
        ],
        [
            7,
            200000,
            1,
            5,
            0,
            55,
            0,
            0,
            0,
            0,
            0,
            0,
            50000,
            48000,
            46000,
            44000,
            42000,
            40000,
            5000,
            5000,
            5000,
            5000,
            5000,
            5000,
            0,
        ],
        [
            8,
            250000,
            2,
            1,
            2,
            62,
            2,
            2,
            0,
            0,
            0,
            0,
            80000,
            78000,
            76000,
            74000,
            72000,
            70000,
            0,
            0,
            1000,
            1000,
            1000,
            1000,
            1,
        ],
        [
            9,
            300000,
            1,
            2,
            1,
            28,
            -2,
            -2,
            -1,
            -1,
            -1,
            -1,
            0,
            0,
            500,
            500,
            500,
            500,
            0,
            500,
            500,
            500,
            500,
            500,
            0,
        ],
        [
            10,
            400000,
            2,
            6,
            2,
            33,
            0,
            0,
            0,
            0,
            0,
            0,
            90000,
            88000,
            86000,
            84000,
            82000,
            80000,
            10000,
            10000,
            9000,
            9000,
            8000,
            8000,
            0,
        ],
        [
            11,
            550000,
            1,
            1,
            1,
            48,
            3,
            2,
            2,
            2,
            2,
            2,
            300000,
            290000,
            280000,
            270000,
            260000,
            250000,
            0,
            0,
            0,
            0,
            0,
            0,
            1,
        ],
        [
            12,
            50000,
            2,
            0,
            2,
            22,
            -1,
            0,
            0,
            0,
            0,
            0,
            4000,
            3500,
            3000,
            2500,
            2000,
            1500,
            3500,
            1000,
            1000,
            1000,
            1000,
            1000,
            0,
        ],
    ]
    return pd.DataFrame(rows, columns=list(SEMANTIC_COLUMNS))


def test_feature_dictionary_separates_primary_and_fairness_columns() -> None:
    df = _make_fixture_df()
    fdict = build_feature_dictionary(df)

    assert len(fdict) == 25
    assert int(fdict["in_primary_model_features"].sum()) == 19
    assert int(fdict["reserved_for_fairness_audit"].sum()) == 4
    assert int(fdict["is_identifier"].sum()) == 1
    assert int(fdict["is_target"].sum()) == 1

    primary_rows = fdict.loc[fdict["in_primary_model_features"], "standardized_name"]
    assert IDENTIFIER_COLUMN not in set(primary_rows)
    assert TARGET_COLUMN not in set(primary_rows)
    for col in FAIRNESS_AUDIT_COLUMNS:
        assert col not in set(primary_rows)

    raw_map = dict(zip(fdict["standardized_name"], fdict["original_raw_name"], strict=True))
    assert raw_map["LIMIT_BAL"] == "X1"
    assert raw_map["PAY_0"] == "X6"
    assert raw_map[TARGET_COLUMN] == "Y"


def test_target_analysis_exact_values_and_error_on_non_binary() -> None:
    df = _make_fixture_df()  # 8 zeros, 4 ones
    tgt = compute_target_analysis(df).set_index("metric")

    assert int(tgt.loc["non_default_class_0", "count"]) == 8
    assert int(tgt.loc["default_class_1", "count"]) == 4
    assert int(tgt.loc["total_observations", "count"]) == 12
    assert tgt.loc["non_default_class_0", "percentage"] == pytest.approx(66.6667, rel=1e-4)
    assert tgt.loc["default_class_1", "percentage"] == pytest.approx(33.3333, rel=1e-4)
    assert tgt.loc["default_to_nondefault_ratio", "percentage"] == pytest.approx(0.5, rel=1e-5)
    assert tgt.loc["nondefault_to_default_ratio", "percentage"] == pytest.approx(2.0, rel=1e-5)
    assert tgt.loc["majority_class_baseline", "percentage"] == pytest.approx(66.6667, rel=1e-4)

    bad = df.copy()
    bad.loc[0, TARGET_COLUMN] = 2
    with pytest.raises(ValueError, match="non-binary"):
        compute_target_analysis(bad)


def test_descriptive_statistics_exact_calculations() -> None:
    df = pd.DataFrame({"LIMIT_BAL": [-10.0, 0.0, 10.0, 20.0, 30.0]})
    stats_df = compute_descriptive_statistics(df, columns=["LIMIT_BAL"])
    row = stats_df.iloc[0]

    assert row["count"] == 5
    assert row["mean"] == pytest.approx(10.0)
    assert row["median"] == pytest.approx(10.0)
    assert row["q25"] == pytest.approx(0.0)
    assert row["q75"] == pytest.approx(20.0)
    assert row["iqr"] == pytest.approx(20.0)
    assert row["std"] == pytest.approx(math.sqrt(250.0), rel=1e-4)
    assert row["zero_count"] == 1
    assert row["negative_count"] == 1
    assert row["skewness"] == pytest.approx(0.0)


def test_outlier_analysis_exact_iqr_thresholds() -> None:
    # Sorted: 10, 12, 14, 16, 18, 20, 22, 100
    # pandas linear quantile: q1=13.5, q3=20.5, iqr=7.0 -> low=3.0, high=31.0
    s_vals = [10, 12, 14, 16, 18, 20, 22, 100]
    df = pd.DataFrame({"PAY_AMT1": s_vals})
    out_df = compute_outlier_analysis(df, columns=["PAY_AMT1"])
    row = out_df.iloc[0]

    assert row["q1"] == pytest.approx(13.5)
    assert row["q3"] == pytest.approx(20.5)
    assert row["iqr"] == pytest.approx(7.0)
    assert row["lower_iqr_threshold"] == pytest.approx(3.0)
    assert row["upper_iqr_threshold"] == pytest.approx(31.0)
    assert row["low_outlier_count"] == 0
    assert row["high_outlier_count"] == 1
    assert row["total_outlier_count"] == 1
    assert row["outlier_pct"] == pytest.approx(12.5)


def test_correlation_analysis_detects_perfect_and_redundant_pairs() -> None:
    df = _make_fixture_df()
    # Force exact linear copy between BILL_AMT1 and BILL_AMT2
    df["BILL_AMT2"] = df["BILL_AMT1"] * 2
    corr = compute_correlation_analysis(
        df, strong_positive_threshold=0.70, redundancy_threshold=0.85
    )

    p = corr["pearson_continuous"]
    assert p.loc["BILL_AMT1", "BILL_AMT2"] == pytest.approx(1.0)
    redundant_pairs = {
        (d["feature_a"], d["feature_b"]) for d in corr["potentially_redundant_pearson"]
    }
    assert ("BILL_AMT2", "BILL_AMT1") in redundant_pairs or (
        "BILL_AMT1",
        "BILL_AMT2",
    ) in redundant_pairs

    sp = corr["spearman_with_ordinal_and_target"]
    assert sp.loc["BILL_AMT1", "BILL_AMT2"] == pytest.approx(1.0)
    assert TARGET_COLUMN in sp.columns


def test_monthly_chronological_mapping_is_oldest_to_newest() -> None:
    df = _make_fixture_df()
    monthly = compute_monthly_patterns(df)

    assert tuple(monthly["month"]) == CHRONO_MONTH_LABELS
    assert tuple(monthly["pay_status_col"]) == CHRONO_PAY_STATUS_COLUMNS
    assert tuple(monthly["bill_amt_col"]) == CHRONO_BILL_COLUMNS
    assert tuple(monthly["pay_amt_col"]) == CHRONO_PAY_AMT_COLUMNS
    assert monthly.iloc[0]["month"] == "Apr 2005"
    assert monthly.iloc[0]["bill_amt_col"] == "BILL_AMT6"
    assert monthly.iloc[-1]["month"] == "Sep 2005"
    assert monthly.iloc[-1]["bill_amt_col"] == "BILL_AMT1"


def test_pay_status_frequencies_and_bivariate_group_separation() -> None:
    df = _make_fixture_df()
    pay_freq = compute_pay_status_frequencies(df)
    undoc_codes = set(pay_freq.loc[~pay_freq["in_official_uci_summary"], "status_code"])
    assert {-2, 0}.issubset(undoc_codes)

    rates = compute_default_rates_by_group(df)
    assert set(rates["group_scope"]) == {"financial", "fairness_audit"}
    assert (rates.loc[rates["variable"] == "SEX", "group_scope"] == "fairness_audit").all()
    assert (rates.loc[rates["variable"] == "LIMIT_BAL_BAND", "group_scope"] == "financial").all()

    biv_num = compute_bivariate_numerical_summary(df)
    assert "LIMIT_BAL" in set(biv_num["column"])
    assert set(biv_num.loc[biv_num["column"] == "AGE", "feature_scope"]) == {"fairness_audit"}


def test_wilson_ci_holm_and_statistical_tests() -> None:
    lo, hi = wilson_ci(0, 10)
    assert lo == pytest.approx(0.0)
    assert 0.0 < hi < 0.4

    lo_full, hi_full = wilson_ci(10, 10)
    assert 0.6 < lo_full < 1.0
    assert hi_full == pytest.approx(1.0)

    # Known Holm-Bonferroni example: [0.01, 0.04, 0.03, 0.20]
    # Sorted: 0.01*4=0.04, 0.03*3=0.09, 0.04*2=0.09(max), 0.20*1=0.20
    adj = holm_bonferroni_adjust([0.01, 0.04, 0.03, 0.20])
    assert adj == pytest.approx([0.04, 0.09, 0.09, 0.20])

    df = _make_fixture_df()
    tests_df = run_statistical_tests(df)
    assert len(tests_df) >= 8
    assert (tests_df["raw_p_value"].between(0.0, 1.0)).all()
    assert (tests_df["holm_adjusted_p_value"] >= tests_df["raw_p_value"] - 1e-15).all()
    assert (tests_df["holm_adjusted_p_value"] <= 1.0).all()

    cands = get_feature_engineering_candidates()
    assert len(cands) >= 11


def test_run_phase03_eda_generates_reports_and_figures_without_mutating_df(tmp_path: Path) -> None:
    df = _make_fixture_df()
    snapshot = df.copy(deep=True)
    reports_dir = tmp_path / "reports"
    metrics_dir = reports_dir / "metrics"
    figures_dir = reports_dir / "figures" / "phase_03"

    summary = run_phase03_eda(
        df,
        reports_dir=reports_dir,
        metrics_dir=metrics_dir,
        figures_dir=figures_dir,
    )

    pd.testing.assert_frame_equal(df, snapshot)
    assert summary["figure_count"] == 21
    for expected_csv in (
        "phase_03_descriptive_statistics.csv",
        "phase_03_target_analysis.csv",
        "phase_03_correlation_matrix.csv",
        "phase_03_outlier_analysis.csv",
        "phase_03_default_rates_by_group.csv",
    ):
        assert (reports_dir / expected_csv).is_file()

    assert (metrics_dir / "phase_03_eda_summary.json").is_file()
    for subdir in ("target", "univariate", "bivariate", "multivariate", "outliers", "fairness"):
        pngs = list((figures_dir / subdir).glob("*.png"))
        assert len(pngs) >= 2
        assert all(p.stat().st_size > 1_000 for p in pngs)
