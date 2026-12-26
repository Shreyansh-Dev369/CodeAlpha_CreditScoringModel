"""Execute official dataset acquisition verification, integrity audit, and report generation.

Run with:
    python -m src.data.audit
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

# Redirect matplotlib config cache inside project .tmp when C: drive space is constrained.
_TMP_MPL = Path(__file__).resolve().parents[2] / ".tmp" / "mpl"
os.environ.setdefault("MPLCONFIGDIR", str(_TMP_MPL))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import (  # noqa: E402
    AUDIT_SUMMARY_PATH,
    BILL_AMOUNT_COLUMNS,
    DATA_QUALITY_REPORT_PATH,
    DATASET_DOI,
    DATASET_DOI_URL,
    DATASET_LICENSE,
    DATASET_NAME,
    DATASET_OFFICIAL_CSV_URL,
    DATASET_OFFICIAL_PAGE_URL,
    EXPECTED_RAW_SHA256,
    FAIRNESS_AUDIT_COLUMNS,
    IDENTIFIER_COLUMN,
    PAY_AMOUNT_COLUMNS,
    PAY_STATUS_COLUMNS,
    PRIMARY_FEATURE_COLUMNS,
    PROCESSED_CSV_PATH,
    RAW_CSV_PATH,
    RAW_METADATA_PATH,
    TARGET_COLUMN,
    TARGET_LABELS,
    TARGET_PLOT_PATH,
)
from src.data.acquisition import (  # noqa: E402
    compute_sha256,
    download_official_dataset,
    load_raw_dataset,
    save_acquisition_metadata,
)
from src.data.validation import split_feature_groups, validate_dataset  # noqa: E402


def compute_iqr_outlier_stats(series: pd.Series) -> dict[str, Any]:
    """Compute percentile, IQR fence, and extreme-tail counts for a numeric column."""
    clean = series.dropna().astype(float)
    q1 = float(clean.quantile(0.25))
    median = float(clean.quantile(0.50))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    low_count = int((clean < lower_fence).sum())
    high_count = int((clean > upper_fence).sum())
    return {
        "min": round(float(clean.min()), 2),
        "p1": round(float(clean.quantile(0.01)), 2),
        "p5": round(float(clean.quantile(0.05)), 2),
        "q1": round(q1, 2),
        "median": round(median, 2),
        "q3": round(q3, 2),
        "p95": round(float(clean.quantile(0.95)), 2),
        "p99": round(float(clean.quantile(0.99)), 2),
        "max": round(float(clean.max()), 2),
        "mean": round(float(clean.mean()), 2),
        "std": round(float(clean.std(ddof=1)), 2),
        "iqr": round(iqr, 2),
        "lower_fence": round(lower_fence, 2),
        "upper_fence": round(upper_fence, 2),
        "low_outlier_count": low_count,
        "high_outlier_count": high_count,
        "total_iqr_outliers": low_count + high_count,
        "iqr_outlier_pct": round(((low_count + high_count) / len(clean)) * 100.0, 2),
    }


def compute_column_overview(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Generate per-column dtype, missingness, uniqueness, and range statistics."""
    rows: list[dict[str, Any]] = []
    n_rows = len(df)
    for col in df.columns:
        s = df[col]
        missing = int(s.isna().sum())
        if col == IDENTIFIER_COLUMN:
            role = "identifier"
        elif col == TARGET_COLUMN:
            role = "target"
        elif col in FAIRNESS_AUDIT_COLUMNS:
            role = "fairness_audit"
        elif col in PRIMARY_FEATURE_COLUMNS:
            role = "primary_feature"
        else:
            role = "other"

        rows.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "role": role,
                "missing_count": missing,
                "missing_pct": round((missing / n_rows) * 100.0, 4),
                "unique_count": int(s.nunique(dropna=True)),
                "min": int(s.min()) if pd.api.types.is_integer_dtype(s) else float(s.min()),
                "max": int(s.max()) if pd.api.types.is_integer_dtype(s) else float(s.max()),
            }
        )
    return rows


def compute_duplicate_audit(df: pd.DataFrame) -> dict[str, Any]:
    """Audit full-row, ID, feature+target, feature-only, and financial-only duplicates."""
    all_features = [c for c in df.columns if c not in {IDENTIFIER_COLUMN, TARGET_COLUMN}]
    non_id_with_target = [*all_features, TARGET_COLUMN]
    financial_only = list(PRIMARY_FEATURE_COLUMNS)

    feat_dup_mask = df.duplicated(subset=all_features, keep=False)
    feat_dups = df.loc[feat_dup_mask]
    all_zero_activity = feat_dups.loc[:, list(BILL_AMOUNT_COLUMNS)].eq(0).all(
        axis=1
    ) & feat_dups.loc[:, list(PAY_AMOUNT_COLUMNS)].eq(0).all(axis=1)
    conflicting_profiles = (
        int(feat_dups.groupby(all_features)[TARGET_COLUMN].nunique().gt(1).sum())
        if not feat_dups.empty
        else 0
    )

    return {
        "exact_full_row_duplicates": int(df.duplicated().sum()),
        "duplicate_ids": int(df[IDENTIFIER_COLUMN].duplicated().sum()),
        "duplicates_excl_id_incl_target": int(df.duplicated(subset=non_id_with_target).sum()),
        "rows_in_dup_groups_excl_id_incl_target": int(
            df.duplicated(subset=non_id_with_target, keep=False).sum()
        ),
        "rows_sharing_identical_23_features": int(feat_dup_mask.sum()),
        "unique_repeated_23_feature_profiles": int(feat_dups.groupby(all_features).ngroups)
        if not feat_dups.empty
        else 0,
        "repeated_23_feature_rows_all_zero_bill_and_pay": int(all_zero_activity.sum()),
        "repeated_23_feature_profiles_conflicting_target": conflicting_profiles,
        "rows_sharing_identical_19_financial_features": int(
            df.duplicated(subset=financial_only, keep=False).sum()
        ),
    }


def compute_domain_anomalies(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize undocumented category values and financial edge cases."""
    pay_distributions = {
        col: {int(k): int(v) for k, v in df[col].value_counts().sort_index().items()}
        for col in PAY_STATUS_COLUMNS
    }
    pay_union = sorted({int(v) for d in pay_distributions.values() for v in d})

    bill_checks = {
        col: {
            "negative_count": int((df[col] < 0).sum()),
            "zero_count": int((df[col] == 0).sum()),
            "over_limit_count": int((df[col] > df["LIMIT_BAL"]).sum()),
        }
        for col in BILL_AMOUNT_COLUMNS
    }
    pay_amt_checks = {
        col: {
            "negative_count": int((df[col] < 0).sum()),
            "zero_count": int((df[col] == 0).sum()),
        }
        for col in PAY_AMOUNT_COLUMNS
    }

    return {
        "sex_counts": {int(k): int(v) for k, v in df["SEX"].value_counts().sort_index().items()},
        "education_counts": {
            int(k): int(v) for k, v in df["EDUCATION"].value_counts().sort_index().items()
        },
        "marriage_counts": {
            int(k): int(v) for k, v in df["MARRIAGE"].value_counts().sort_index().items()
        },
        "pay_status_union_values": pay_union,
        "pay_status_counts": pay_distributions,
        "all_six_bills_zero_count": int(
            df.loc[:, list(BILL_AMOUNT_COLUMNS)].eq(0).all(axis=1).sum()
        ),
        "all_six_payments_zero_count": int(
            df.loc[:, list(PAY_AMOUNT_COLUMNS)].eq(0).all(axis=1).sum()
        ),
        "bill_amount_checks": bill_checks,
        "pay_amount_checks": pay_amt_checks,
    }


def compute_target_distribution(df: pd.DataFrame) -> dict[str, Any]:
    """Calculate exact target class counts, percentages, and imbalance ratio."""
    total = int(len(df))
    vc = df[TARGET_COLUMN].value_counts().sort_index()
    count_0 = int(vc.get(0, 0))
    count_1 = int(vc.get(1, 0))
    ratio = round(count_0 / count_1, 4) if count_1 > 0 else None
    return {
        "total": total,
        "class_0_count": count_0,
        "class_0_label": TARGET_LABELS[0],
        "class_0_pct": round((count_0 / total) * 100.0, 4),
        "class_1_count": count_1,
        "class_1_label": TARGET_LABELS[1],
        "class_1_pct": round((count_1 / total) * 100.0, 4),
        "imbalance_ratio_neg_to_pos": ratio,
    }


def plot_target_distribution(target_stats: dict[str, Any], output_path: Path) -> Path:
    """Create and save the verified target class distribution chart."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [
        f"0: {target_stats['class_0_label']}",
        f"1: {target_stats['class_1_label']}",
    ]
    counts = [target_stats["class_0_count"], target_stats["class_1_count"]]
    pcts = [target_stats["class_0_pct"], target_stats["class_1_pct"]]
    colors = ["#2B6CB0", "#C53030"]

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=160)
    bars = ax.bar(labels, counts, color=colors, width=0.56, edgecolor="#1A202C", linewidth=0.6)

    for bar, count, pct in zip(bars, counts, pcts, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(counts) * 0.02,
            f"{count:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#1A202C",
        )

    ratio = target_stats["imbalance_ratio_neg_to_pos"]
    ax.set_title(
        "Target Distribution — Default of Credit Card Clients (UCI ID: 350)",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    ax.set_ylabel("Number of Accounts", fontsize=10)
    ax.set_ylim(0, max(counts) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.text(
        0.5,
        0.01,
        f"n = {target_stats['total']:,} | Imbalance ratio (0:1) = {ratio:.2f}:1 | "
        f"Source: UCI ML Repository (DOI: {DATASET_DOI}, {DATASET_LICENSE})",
        ha="center",
        fontsize=8,
        color="#4A5568",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def render_data_quality_report(audit: dict[str, Any]) -> str:
    """Render reports/data_quality_report.md directly from computed audit metrics."""
    meta = audit["acquisition"]
    val = audit["validation"]
    tgt = audit["target_distribution"]
    dups = audit["duplicates"]
    anom = audit["domain_anomalies"]
    mem_mib = audit["memory_usage_bytes"] / (1024 * 1024)

    lines: list[str] = [
        "# Data Quality Report — Credit Scoring Model",
        "",
        f"**Dataset:** {DATASET_NAME} (UCI ID: 350)  ",
        f"**Source:** {DATASET_OFFICIAL_PAGE_URL}  ",
        f"**DOI:** {DATASET_DOI_URL} | **License:** {DATASET_LICENSE}  ",
        f"**Audit Timestamp (UTC):** `{meta['retrieved_at_utc']}`  ",
        f"**Validation Status:** `{'PASS (0 errors)' if val['is_valid'] else 'FAIL'}` "
        f"({val['error_count']} errors, {val['warning_count']} warnings)",
        "",
        "---",
        "",
        "## 1. Dataset Integrity & Dimensions",
        "",
        f"- **Raw file:** `data/raw/{meta['local_filename']}` "
        f"({meta['file_size_bytes']:,} bytes, format: {meta['file_format']})",
        f"- **Raw SHA-256:** `{meta['sha256']}`",
        f"- **Processed analytical copy:** `data/processed/{PROCESSED_CSV_PATH.name}` "
        "(unmodified values, semantic column names, no scaling/encoding/imputation/FE)",
        f"- **Processed SHA-256:** `{audit['processed_sha256']}`",
        f"- **Dimensions:** `{audit['row_count']:,}` rows × `{audit['column_count']}` columns",
        f"- **In-memory footprint:** `{audit['memory_usage_bytes']:,}` bytes (`{mem_mib:.2f}` MiB)",
        f"- **Exact cell-value match (raw vs. processed):** `{audit['processed_matches_raw']}`",
        "",
        "## 2. Target Distribution",
        "",
        "| Class | Meaning | Count | Share |",
        "| --- | --- | ---: | ---: |",
        f"| `0` | {tgt['class_0_label']} | `{tgt['class_0_count']:,}` | "
        f"`{tgt['class_0_pct']:.2f}%` |",
        f"| `1` | {tgt['class_1_label']} | `{tgt['class_1_count']:,}` | "
        f"`{tgt['class_1_pct']:.2f}%` |",
        f"| **Total** | — | **`{tgt['total']:,}`** | **`100.00%`** |",
        "",
        f"- **Imbalance ratio (0 : 1):** `{tgt['imbalance_ratio_neg_to_pos']:.2f} : 1`",
        "- **Stratification requirement:** **Yes** — stratified splitting on "
        f"`{TARGET_COLUMN}` is required in the modeling phase (no split performed yet).",
        f"- **Visualization:** `reports/figures/{TARGET_PLOT_PATH.name}`",
        "",
        "## 3. Missing-Value Findings",
        "",
        f"- **Total missing values:** `{val['summary']['missing_value_total']}` across all "
        f"`{audit['row_count'] * audit['column_count']:,}` cells (`0.0000%`).",
        "- **Encoded vs. missing distinction:** Negative/zero values in `PAY_*` and `BILL_AMT*` "
        "are encoded numeric values, **not** `NaN` missing entries.",
        "",
        "## 4. Duplicate Findings",
        "",
        f"- **Exact full-row duplicates (incl. `ID`):** `{dups['exact_full_row_duplicates']}`",
        f"- **Duplicate `ID` values:** `{dups['duplicate_ids']}`",
        "- **Duplicate rows (excl. `ID`, incl. target):** "
        f"`{dups['duplicates_excl_id_incl_target']}` "
        f"(`{dups['rows_in_dup_groups_excl_id_incl_target']}` rows inside duplicate groups)",
        f"- **Rows sharing identical 23-feature profiles (excl. `ID` & target):** "
        f"`{dups['rows_sharing_identical_23_features']}` across "
        f"`{dups['unique_repeated_23_feature_profiles']}` unique profiles",
        f"  - Of those rows, all 6 bills == 0 and all 6 payments == 0: "
        f"`{dups['repeated_23_feature_rows_all_zero_bill_and_pay']}`",
        f"  - Profiles with conflicting target labels (`0` and `1`): "
        f"`{dups['repeated_23_feature_profiles_conflicting_target']}`",
        f"- **Rows sharing identical 19 financial-only features:** "
        f"`{dups['rows_sharing_identical_19_financial_features']}`",
        "- **Action taken:** Zero rows removed automatically; cross-split overlap and "
        "deduplication sensitivity must be examined during EDA/modeling.",
        "",
        "## 5. Unexpected / Undocumented Value Findings",
        "",
        f"- **`SEX` counts:** `{anom['sex_counts']}` (all within documented `{{1, 2}}`)",
        f"- **`EDUCATION` counts:** `{anom['education_counts']}` "
        f"(undocumented outside `{{1,2,3,4}}`: `0`, `5`, `6` — "
        f"{sum(anom['education_counts'].get(c, 0) for c in (0, 5, 6))} rows)",
        f"- **`MARRIAGE` counts:** `{anom['marriage_counts']}` "
        f"(undocumented outside `{{1,2,3}}`: `0` — {anom['marriage_counts'].get(0, 0)} rows)",
        f"- **`PAY_0`, `PAY_2`–`PAY_6` union of values:** `{anom['pay_status_union_values']}`. "
        "Official UCI `variable_info` defines only `-1` and `1`–`9`; codes `-2` and `0` are "
        "present extensively and **omitted from UCI's brief summary** (secondary discussions "
        "commonly describe `-2` as no consumption and `0` as revolving credit — not stated in "
        "UCI's official `variable_info` text). Code `9` does not appear.",
        f"- **Clients with all 6 `BILL_AMT == 0`:** `{anom['all_six_bills_zero_count']}`",
        f"- **Clients with all 6 `PAY_AMT == 0`:** `{anom['all_six_payments_zero_count']}`",
        "",
        "### Bill & Payment Edge Cases",
        "",
        "| Column | Negative Count | Zero Count | `BILL_AMT > LIMIT_BAL` |",
        "| --- | ---: | ---: | ---: |",
    ]
    for col in BILL_AMOUNT_COLUMNS:
        bc = anom["bill_amount_checks"][col]
        lines.append(
            f"| `{col}` | `{bc['negative_count']}` | `{bc['zero_count']}` | "
            f"`{bc['over_limit_count']}` |"
        )
    lines.extend(["", "| Column | Negative Count | Zero Count |", "| --- | ---: | ---: |"])
    for col in PAY_AMOUNT_COLUMNS:
        pc = anom["pay_amount_checks"][col]
        lines.append(f"| `{col}` | `{pc['negative_count']}` | `{pc['zero_count']}` |")

    lines.extend(
        [
            "",
            "## 6. Outlier Audit (IQR 1.5× Rule — No Records Removed)",
            "",
            "| Column | Min | Q1 | Median | Q3 | P99 | Max | "
            "Low Outliers | High Outliers | Total IQR Outliers (%) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for col, st in audit["outlier_stats"].items():
        lines.append(
            f"| `{col}` | {st['min']:,.0f} | {st['q1']:,.0f} | {st['median']:,.0f} | "
            f"{st['q3']:,.0f} | {st['p99']:,.0f} | {st['max']:,.0f} | "
            f"{st['low_outlier_count']:,} | {st['high_outlier_count']:,} | "
            f"{st['total_iqr_outliers']:,} ({st['iqr_outlier_pct']:.2f}%) |"
        )

    lines.extend(
        [
            "",
            "*Interpretation:* High IQR outlier counts in `BILL_AMT*` and `PAY_AMT*` reflect "
            "heavily right-skewed genuine financial amounts (and zero-inflated payments), not "
            "necessarily data-entry errors. Do not drop outliers blindly.",
            "",
            "## 7. Column-Level Overview",
            "",
            "| Column | Dtype | Role | Missing | Unique | Min | Max |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for item in audit["column_overview"]:
        lines.append(
            f"| `{item['column']}` | `{item['dtype']}` | `{item['role']}` | "
            f"{item['missing_count']} | {item['unique_count']:,} | "
            f"{item['min']:,} | {item['max']:,} |"
        )

    lines.extend(
        [
            "",
            "## 8. Potential Risks & Unresolved Items",
            "",
            "- **Official documentation gap (`PAY_* = -2, 0`):** UCI's official `variable_info` "
            "does not explicitly define `-2` or `0`; document reliance on secondary literature "
            "and verify empirically in EDA without claiming undocumented definitions as official.",
            "- **Undocumented demographic codes:** `EDUCATION` (`0`, `5`, `6`) and "
            "`MARRIAGE` (`0`) "
            "appear in small counts; keep raw vs. grouped audit views separate in fairness checks.",
            "- **Negative bills & over-limit balances:** Require careful handling during later "
            "ratio/utilization feature engineering.",
            "- **Identical profiles across accounts:** "
            f"{dups['rows_sharing_identical_19_financial_features']} "
            "rows share identical 19 financial-only "
            "features; inspect cross-split overlap once splitting begins.",
            "- **Historical/geographic bias:** Single Taiwanese bank (April–September 2005); "
            "approved cardholders only (no reject-inference sample).",
            "- **Validation warnings:** "
            f"`{val['warning_count']}` structured warnings recorded in "
            "`reports/metrics/data_audit_summary.json`.",
            "",
            "## 9. Recommended Actions for Master Prompt 03 (EDA)",
            "",
            "1. Inspect univariate distributions and skewness of `LIMIT_BAL`, `BILL_AMT1`–`6`, "
            "and `PAY_AMT1`–`6` (including log/signed-log visual views).",
            "2. Analyze empirical default rate by each `PAY_*` code (`-2` through `8`) "
            "and month-to-month "
            "repayment transitions (`PAY_6` → `PAY_0`).",
            "3. Inspect correlation/collinearity among sequential bill and payment columns.",
            "4. Investigate negative `BILL_AMT`, over-limit accounts, and zero-activity profiles.",
            "5. Perform a strictly separated audit-only demographic exploration "
            "(`SEX`, `EDUCATION`, "
            "`MARRIAGE`, `AGE`).",
            "6. Defer train/validation/test splitting, encoding, scaling, and feature engineering "
            "until after EDA approval.",
            "",
        ]
    )
    return "\n".join(lines)


def run_audit() -> dict[str, Any]:
    """Run full acquisition check, validation, processed copy creation, plot, and reports."""
    metadata = download_official_dataset(
        url=DATASET_OFFICIAL_CSV_URL,
        destination=RAW_CSV_PATH,
        expected_sha256=EXPECTED_RAW_SHA256,
        overwrite=False,
    )
    save_acquisition_metadata(metadata, RAW_METADATA_PATH)

    raw_df = load_raw_dataset(
        RAW_CSV_PATH,
        expected_sha256=EXPECTED_RAW_SHA256,
        rename_columns=False,
    )
    raw_validation = validate_dataset(raw_df)
    if not raw_validation.is_valid:
        raise ValueError(
            f"Raw dataset validation failed with {raw_validation.error_count} error(s): "
            f"{[i.message for i in raw_validation.errors()]}"
        )

    semantic_df = load_raw_dataset(
        RAW_CSV_PATH,
        expected_sha256=EXPECTED_RAW_SHA256,
        rename_columns=True,
    )
    semantic_validation = validate_dataset(semantic_df)
    if not semantic_validation.is_valid:
        raise ValueError(
            f"Semantic dataset validation failed with {semantic_validation.error_count} error(s)."
        )

    # Confirm group separation contract holds without dropping anything from processed copy.
    groups = split_feature_groups(semantic_df)
    assert groups.primary_features.shape[1] == len(PRIMARY_FEATURE_COLUMNS)
    assert groups.fairness_audit.shape[1] == len(FAIRNESS_AUDIT_COLUMNS)

    # Persist clean, unmodified analytical copy.
    PROCESSED_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    semantic_df.to_csv(PROCESSED_CSV_PATH, index=False)
    reloaded = pd.read_csv(PROCESSED_CSV_PATH)
    processed_matches_raw = bool(
        np.array_equal(raw_df.to_numpy(), reloaded.to_numpy())
        and list(reloaded.columns) == list(semantic_df.columns)
    )
    if not processed_matches_raw:
        raise RuntimeError("Processed CSV cell values do not match raw CSV exactly!")
    processed_sha256 = compute_sha256(PROCESSED_CSV_PATH)

    outlier_cols = ["LIMIT_BAL", "AGE", *BILL_AMOUNT_COLUMNS, *PAY_AMOUNT_COLUMNS]
    outlier_stats = {col: compute_iqr_outlier_stats(semantic_df[col]) for col in outlier_cols}
    target_stats = compute_target_distribution(semantic_df)

    plot_target_distribution(target_stats, TARGET_PLOT_PATH)

    audit: dict[str, Any] = {
        "acquisition": metadata.to_dict(),
        "row_count": int(semantic_df.shape[0]),
        "column_count": int(semantic_df.shape[1]),
        "memory_usage_bytes": int(semantic_df.memory_usage(deep=True).sum()),
        "processed_sha256": processed_sha256,
        "processed_matches_raw": processed_matches_raw,
        "validation": semantic_validation.to_dict(),
        "target_distribution": target_stats,
        "duplicates": compute_duplicate_audit(semantic_df),
        "domain_anomalies": compute_domain_anomalies(semantic_df),
        "outlier_stats": outlier_stats,
        "column_overview": compute_column_overview(semantic_df),
    }

    AUDIT_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_SUMMARY_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    DATA_QUALITY_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATA_QUALITY_REPORT_PATH.write_text(render_data_quality_report(audit), encoding="utf-8")

    return audit


if __name__ == "__main__":
    result = run_audit()
    print(
        f"Audit complete | rows={result['row_count']} cols={result['column_count']} | "
        f"valid={result['validation']['is_valid']} "
        f"errors={result['validation']['error_count']} "
        f"warnings={result['validation']['warning_count']}"
    )
    print(f"Processed CSV SHA-256: {result['processed_sha256']}")
    print(f"Saved report: {DATA_QUALITY_REPORT_PATH}")
    print(f"Saved summary: {AUDIT_SUMMARY_PATH}")
    print(f"Saved plot: {TARGET_PLOT_PATH}")
