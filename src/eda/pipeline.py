"""End-to-end Phase 03 EDA runner: exports verified CSVs, JSON summary, and figures.

Run with:
    python -m src.eda.pipeline
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    EXPECTED_RAW_SHA256,
    FAIRNESS_AUDIT_COLUMNS,
    IDENTIFIER_COLUMN,
    METRICS_DIR,
    PRIMARY_FEATURE_COLUMNS,
    PROCESSED_CSV_PATH,
    RAW_CSV_PATH,
    REPORTS_DIR,
    TARGET_COLUMN,
)
from src.data.acquisition import compute_sha256, load_raw_dataset
from src.data.validation import split_feature_groups, validate_dataset
from src.eda.analysis import (
    build_feature_dictionary,
    compute_bivariate_numerical_summary,
    compute_correlation_analysis,
    compute_default_rates_by_group,
    compute_demographic_frequencies,
    compute_descriptive_statistics,
    compute_financial_behavior_summary,
    compute_monthly_patterns,
    compute_outlier_analysis,
    compute_pay_status_frequencies,
    compute_target_analysis,
    get_feature_engineering_candidates,
    run_statistical_tests,
)
from src.eda.plots import generate_all_phase03_figures

PHASE_03_FIGURES_DIR: Path = REPORTS_DIR / "figures" / "phase_03"
PHASE_03_DESCRIPTIVE_CSV: Path = REPORTS_DIR / "phase_03_descriptive_statistics.csv"
PHASE_03_TARGET_CSV: Path = REPORTS_DIR / "phase_03_target_analysis.csv"
PHASE_03_CORRELATION_CSV: Path = REPORTS_DIR / "phase_03_correlation_matrix.csv"
PHASE_03_OUTLIER_CSV: Path = REPORTS_DIR / "phase_03_outlier_analysis.csv"
PHASE_03_DEFAULT_RATES_CSV: Path = REPORTS_DIR / "phase_03_default_rates_by_group.csv"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def load_verified_dataset(
    processed_path: Path = PROCESSED_CSV_PATH,
    raw_path: Path = RAW_CSV_PATH,
    *,
    expected_raw_sha256: str = EXPECTED_RAW_SHA256,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the validated processed dataset read-only and verify raw provenance."""
    raw_sha = compute_sha256(raw_path)
    if raw_sha != expected_raw_sha256.upper():
        raise ValueError(
            f"Raw dataset checksum mismatch! Expected {expected_raw_sha256}, got {raw_sha}."
        )
    raw_df = load_raw_dataset(raw_path, expected_sha256=expected_raw_sha256, rename_columns=False)
    proc_df = pd.read_csv(processed_path)
    cell_match = bool(np.array_equal(raw_df.to_numpy(), proc_df.to_numpy()))
    if not cell_match:
        raise ValueError("Validated processed CSV cell values do not match raw CSV!")

    val_report = validate_dataset(proc_df)
    if not val_report.is_valid:
        raise ValueError(
            f"Dataset validation failed with {val_report.error_count} error(s): "
            f"{[e.message for e in val_report.errors()]}"
        )

    groups = split_feature_groups(proc_df)
    assert list(groups.primary_features.columns) == list(PRIMARY_FEATURE_COLUMNS)
    assert list(groups.fairness_audit.columns) == list(FAIRNESS_AUDIT_COLUMNS)
    assert groups.identifiers.name == IDENTIFIER_COLUMN
    assert groups.target.name == TARGET_COLUMN

    provenance = {
        "raw_path": str(raw_path),
        "raw_sha256": raw_sha,
        "processed_path": str(processed_path),
        "processed_sha256": compute_sha256(processed_path),
        "processed_matches_raw": cell_match,
        "rows": int(proc_df.shape[0]),
        "columns": int(proc_df.shape[1]),
        "validation_errors": val_report.error_count,
        "validation_warnings": val_report.warning_count,
        "primary_feature_count": int(groups.primary_features.shape[1]),
        "fairness_audit_count": int(groups.fairness_audit.shape[1]),
    }
    return proc_df, provenance


def run_phase03_eda(
    df: pd.DataFrame,
    *,
    reports_dir: Path = REPORTS_DIR,
    metrics_dir: Path = METRICS_DIR,
    figures_dir: Path = PHASE_03_FIGURES_DIR,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute complete Phase 03 EDA calculations, CSV/JSON exports, and chart generation."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Read-only copy guarantee
    work_df = df.copy(deep=True)
    original_cols = list(work_df.columns)

    feature_dict = build_feature_dictionary(work_df)
    target_df = compute_target_analysis(work_df)
    desc_df = compute_descriptive_statistics(work_df)
    pay_freq_df = compute_pay_status_frequencies(work_df)
    demo_freq = compute_demographic_frequencies(work_df)
    default_rates_df = compute_default_rates_by_group(work_df)
    bivariate_num_df = compute_bivariate_numerical_summary(work_df)
    outlier_df = compute_outlier_analysis(work_df)
    corr_results = compute_correlation_analysis(work_df)
    monthly_df = compute_monthly_patterns(work_df)
    behavior_summary = compute_financial_behavior_summary(work_df)
    stat_tests_df = run_statistical_tests(work_df)
    fe_candidates = get_feature_engineering_candidates()

    # Export required top-level CSVs
    desc_path = reports_dir / PHASE_03_DESCRIPTIVE_CSV.name
    target_path = reports_dir / PHASE_03_TARGET_CSV.name
    corr_path = reports_dir / PHASE_03_CORRELATION_CSV.name
    outlier_path = reports_dir / PHASE_03_OUTLIER_CSV.name
    rates_path = reports_dir / PHASE_03_DEFAULT_RATES_CSV.name

    desc_df.to_csv(desc_path, index=False)
    target_df.to_csv(target_path, index=False)
    corr_results["spearman_with_ordinal_and_target"].round(6).to_csv(corr_path, index=True)
    outlier_df.to_csv(outlier_path, index=False)
    default_rates_df.to_csv(rates_path, index=False)

    # Export supplementary structured artifacts in reports/metrics/
    fdict_path = metrics_dir / "phase_03_feature_dictionary.csv"
    pay_freq_path = metrics_dir / "phase_03_pay_status_frequencies.csv"
    biv_num_path = metrics_dir / "phase_03_bivariate_numerical.csv"
    monthly_path = metrics_dir / "phase_03_monthly_patterns.csv"
    pearson_path = metrics_dir / "phase_03_pearson_correlation.csv"
    tests_path = metrics_dir / "phase_03_statistical_tests.csv"
    fe_path = metrics_dir / "phase_03_feature_engineering_candidates.csv"
    summary_json_path = metrics_dir / "phase_03_eda_summary.json"

    feature_dict.to_csv(fdict_path, index=False)
    pay_freq_df.to_csv(pay_freq_path, index=False)
    bivariate_num_df.to_csv(biv_num_path, index=False)
    monthly_df.to_csv(monthly_path, index=False)
    corr_results["pearson_continuous"].round(6).to_csv(pearson_path, index=True)
    stat_tests_df.to_csv(tests_path, index=False)
    pd.DataFrame(fe_candidates).to_csv(fe_path, index=False)

    # Generate all figures
    saved_figures = generate_all_phase03_figures(
        work_df,
        corr_results=corr_results,
        monthly_df=monthly_df,
        outlier_df=outlier_df,
        output_dir=figures_dir,
    )

    assert list(work_df.columns) == original_cols, "EDA must not alter dataset columns!"

    spearman_target = (
        corr_results["spearman_with_ordinal_and_target"][TARGET_COLUMN]
        .drop(labels=[TARGET_COLUMN])
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )

    summary: dict[str, Any] = {
        "provenance": provenance or {"rows": int(len(work_df)), "columns": int(work_df.shape[1])},
        "target_analysis": target_df.to_dict(orient="records"),
        "descriptive_statistics": desc_df.to_dict(orient="records"),
        "outlier_analysis": outlier_df.to_dict(orient="records"),
        "correlation_highlights": {
            "strong_positive_pearson_ge_0_70": corr_results["strong_positive_pearson"],
            "strong_negative_pearson_le_neg_0_30": corr_results["strong_negative_pearson"],
            "potentially_redundant_pearson_ge_0_85": corr_results["potentially_redundant_pearson"],
            "strong_positive_spearman_ge_0_70": corr_results["strong_positive_spearman"],
            "strong_negative_spearman_le_neg_0_30": corr_results["strong_negative_spearman"],
            "spearman_with_target": {k: round(float(v), 4) for k, v in spearman_target.items()},
        },
        "monthly_patterns": monthly_df.to_dict(orient="records"),
        "financial_behavior": behavior_summary,
        "demographic_frequencies_audit": {
            k: v.to_dict(orient="records") for k, v in demo_freq.items()
        },
        "statistical_tests": stat_tests_df.to_dict(orient="records"),
        "feature_engineering_candidates_count": len(fe_candidates),
        "saved_csvs": [
            str(desc_path),
            str(target_path),
            str(corr_path),
            str(outlier_path),
            str(rates_path),
            str(fdict_path),
            str(pay_freq_path),
            str(biv_num_path),
            str(monthly_path),
            str(pearson_path),
            str(tests_path),
            str(fe_path),
        ],
        "saved_figures": [str(p) for p in saved_figures],
        "figure_count": len(saved_figures),
    }

    summary_json_path.write_text(
        json.dumps(summary, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    df_loaded, prov = load_verified_dataset()
    result = run_phase03_eda(df_loaded, provenance=prov)
    print(
        f"Phase 03 EDA complete | rows={prov['rows']:,} cols={prov['columns']} | "
        f"figures={result['figure_count']} | csvs={len(result['saved_csvs'])}"
    )
    print(f"Summary JSON: {METRICS_DIR / 'phase_03_eda_summary.json'}")
