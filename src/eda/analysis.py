"""Pure, reusable statistical and analytical routines for Phase 03 EDA.

All functions operate on read-only copies of input DataFrames and never mutate
raw datasets, drop outliers, fit scalers/encoders, engineer columns permanently,
or train predictive models.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.config import (
    BILL_AMOUNT_COLUMNS,
    FAIRNESS_AUDIT_COLUMNS,
    IDENTIFIER_COLUMN,
    PAY_AMOUNT_COLUMNS,
    PAY_OFFICIAL_CODES,
    PAY_STATUS_COLUMNS,
    PRIMARY_FEATURE_COLUMNS,
    RAW_TO_SEMANTIC_COLUMNS,
    TARGET_COLUMN,
    TARGET_LABELS,
)

# Exact chronological ordering (oldest -> newest): April 2005 -> September 2005
CHRONO_MONTH_LABELS: tuple[str, ...] = (
    "Apr 2005",
    "May 2005",
    "Jun 2005",
    "Jul 2005",
    "Aug 2005",
    "Sep 2005",
)
CHRONO_PAY_STATUS_COLUMNS: tuple[str, ...] = (
    "PAY_6",
    "PAY_5",
    "PAY_4",
    "PAY_3",
    "PAY_2",
    "PAY_0",
)
CHRONO_BILL_COLUMNS: tuple[str, ...] = (
    "BILL_AMT6",
    "BILL_AMT5",
    "BILL_AMT4",
    "BILL_AMT3",
    "BILL_AMT2",
    "BILL_AMT1",
)
CHRONO_PAY_AMT_COLUMNS: tuple[str, ...] = (
    "PAY_AMT6",
    "PAY_AMT5",
    "PAY_AMT4",
    "PAY_AMT3",
    "PAY_AMT2",
    "PAY_AMT1",
)

SEMANTIC_TO_RAW_COLUMNS: dict[str, str] = {v: k for k, v in RAW_TO_SEMANTIC_COLUMNS.items()}

SEX_LABELS: dict[int, str] = {1: "Male (1)", 2: "Female (2)"}
EDUCATION_LABELS: dict[int, str] = {
    0: "Undoc. 0",
    1: "Graduate (1)",
    2: "University (2)",
    3: "High School (3)",
    4: "Others (4)",
    5: "Undoc. 5",
    6: "Undoc. 6",
}
MARRIAGE_LABELS: dict[int, str] = {
    0: "Undoc. 0",
    1: "Married (1)",
    2: "Single (2)",
    3: "Others (3)",
}

# Official UCI variable_info defines ONLY -1 and 1..9.
# Codes -2 and 0 are omitted from UCI's brief summary; notes below reflect non-official
# secondary literature interpretations and are explicitly labeled as such.
PAY_STATUS_SECONDARY_NOTES: dict[int, str] = {
    -2: "Undocumented in UCI summary (secondary sources: no consumption / no bill due)",
    -1: "Official UCI: pay duly",
    0: "Undocumented in UCI summary (secondary sources: revolving credit / min. paid on time)",
    1: "Official UCI: 1-month delay",
    2: "Official UCI: 2-month delay",
    3: "Official UCI: 3-month delay",
    4: "Official UCI: 4-month delay",
    5: "Official UCI: 5-month delay",
    6: "Official UCI: 6-month delay",
    7: "Official UCI: 7-month delay",
    8: "Official UCI: 8-month delay",
    9: "Official UCI: 9+ months delay (absent in data)",
}

LIMIT_BAL_BINS: tuple[float, ...] = (0, 50_000, 100_000, 150_000, 200_000, 300_000, 500_000, np.inf)
LIMIT_BAL_LABELS: tuple[str, ...] = (
    "<= 50k",
    "50k-100k",
    "100k-150k",
    "150k-200k",
    "200k-300k",
    "300k-500k",
    "> 500k",
)

AGE_BIN_EDGES: tuple[int, ...] = (20, 29, 39, 49, 59, 79)
AGE_BIN_LABELS: tuple[str, ...] = ("21-29", "30-39", "40-49", "50-59", "60-79")

SMALL_GROUP_N_THRESHOLD = 100
SMALL_GROUP_POS_THRESHOLD = 20

_FEATURE_METADATA: dict[str, tuple[str, str, str]] = {
    "ID": ("Account Identifier", "Identifier", "Unique row identifier (1-30,000); excluded."),
    "LIMIT_BAL": (
        "Credit Limit (NT$)",
        "Credit Information",
        "Total given credit including individual and family/supplementary credit (NT$).",
    ),
    "SEX": (
        "Sex (Demographic)",
        "Demographic (Fairness Audit)",
        "1 = male, 2 = female. Excluded from primary model; audit only.",
    ),
    "EDUCATION": (
        "Education Level (Demographic)",
        "Demographic (Fairness Audit)",
        "1 = grad school, 2 = university, 3 = high school, 4 = others; 0/5/6 undocumented.",
    ),
    "MARRIAGE": (
        "Marital Status (Demographic)",
        "Demographic (Fairness Audit)",
        "1 = married, 2 = single, 3 = others; 0 undocumented.",
    ),
    "AGE": (
        "Age in Years (Demographic)",
        "Demographic (Fairness Audit)",
        "Client age in years. Excluded from primary model; audit only.",
    ),
    "PAY_0": (
        "Repayment Status (Sep 2005)",
        "Repayment Status",
        "Repayment status code in Sep 2005 (PAY_1 absent in UCI naming); -2 & 0 undocumented.",
    ),
    "PAY_2": (
        "Repayment Status (Aug 2005)",
        "Repayment Status",
        "Repayment status code in Aug 2005; -2 & 0 omitted from UCI brief summary.",
    ),
    "PAY_3": (
        "Repayment Status (Jul 2005)",
        "Repayment Status",
        "Repayment status code in Jul 2005; -2 & 0 omitted from UCI brief summary.",
    ),
    "PAY_4": (
        "Repayment Status (Jun 2005)",
        "Repayment Status",
        "Repayment status code in Jun 2005; -2 & 0 omitted from UCI brief summary.",
    ),
    "PAY_5": (
        "Repayment Status (May 2005)",
        "Repayment Status",
        "Repayment status code in May 2005; -2 & 0 omitted from UCI brief summary.",
    ),
    "PAY_6": (
        "Repayment Status (Apr 2005)",
        "Repayment Status",
        "Repayment status code in Apr 2005; -2 & 0 omitted from UCI brief summary.",
    ),
    "BILL_AMT1": (
        "Bill Statement (Sep 2005, NT$)",
        "Bill Statement Amounts",
        "Amount of bill statement in Sep 2005 (NT$); negative values possible.",
    ),
    "BILL_AMT2": (
        "Bill Statement (Aug 2005, NT$)",
        "Bill Statement Amounts",
        "Amount of bill statement in Aug 2005 (NT$); negative values possible.",
    ),
    "BILL_AMT3": (
        "Bill Statement (Jul 2005, NT$)",
        "Bill Statement Amounts",
        "Amount of bill statement in Jul 2005 (NT$); negative values possible.",
    ),
    "BILL_AMT4": (
        "Bill Statement (Jun 2005, NT$)",
        "Bill Statement Amounts",
        "Amount of bill statement in Jun 2005 (NT$); negative values possible.",
    ),
    "BILL_AMT5": (
        "Bill Statement (May 2005, NT$)",
        "Bill Statement Amounts",
        "Amount of bill statement in May 2005 (NT$); negative values possible.",
    ),
    "BILL_AMT6": (
        "Bill Statement (Apr 2005, NT$)",
        "Bill Statement Amounts",
        "Amount of bill statement in Apr 2005 (NT$); negative values possible.",
    ),
    "PAY_AMT1": (
        "Previous Payment (Sep 2005, NT$)",
        "Previous Payment Amounts",
        "Amount paid in Sep 2005 (NT$), corresponding to prior statement cycle.",
    ),
    "PAY_AMT2": (
        "Previous Payment (Aug 2005, NT$)",
        "Previous Payment Amounts",
        "Amount paid in Aug 2005 (NT$).",
    ),
    "PAY_AMT3": (
        "Previous Payment (Jul 2005, NT$)",
        "Previous Payment Amounts",
        "Amount paid in Jul 2005 (NT$).",
    ),
    "PAY_AMT4": (
        "Previous Payment (Jun 2005, NT$)",
        "Previous Payment Amounts",
        "Amount paid in Jun 2005 (NT$).",
    ),
    "PAY_AMT5": (
        "Previous Payment (May 2005, NT$)",
        "Previous Payment Amounts",
        "Amount paid in May 2005 (NT$).",
    ),
    "PAY_AMT6": (
        "Previous Payment (Apr 2005, NT$)",
        "Previous Payment Amounts",
        "Amount paid in Apr 2005 (NT$).",
    ),
    TARGET_COLUMN: (
        "Default Next Month (Target)",
        "Target",
        "Binary indicator: 1 = default next month, 0 = no default (raw CSV: Y).",
    ),
}


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute the Wilson score confidence interval (as proportions in [0, 1])."""
    if total <= 0:
        return (float("nan"), float("nan"))
    p_hat = successes / total
    denom = 1.0 + (z**2) / total
    center = (p_hat + (z**2) / (2.0 * total)) / denom
    half_width = z * math.sqrt((p_hat * (1.0 - p_hat) + (z**2) / (4.0 * total)) / total) / denom
    return (max(0.0, center - half_width), min(1.0, center + half_width))


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Adjust a sequence of p-values using the Holm-Bonferroni step-down method."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        scaled = min(1.0, p_val * (m - rank))
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = running_max
    return adjusted


def build_feature_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    """Create a schema-grounded feature dictionary from the actual DataFrame."""
    rows: list[dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        human_name, group, desc = _FEATURE_METADATA.get(
            col, (col, "Other", "Unmapped column present in dataset.")
        )
        rows.append(
            {
                "original_raw_name": SEMANTIC_TO_RAW_COLUMNS.get(col, col),
                "standardized_name": col,
                "human_readable_name": human_name,
                "feature_group": group,
                "data_type": str(series.dtype),
                "description": desc,
                "observed_min": float(series.min()),
                "observed_max": float(series.max()),
                "unique_values": int(series.nunique(dropna=True)),
                "missing_count": int(series.isna().sum()),
                "in_primary_model_features": col in PRIMARY_FEATURE_COLUMNS,
                "reserved_for_fairness_audit": col in FAIRNESS_AUDIT_COLUMNS,
                "is_identifier": col == IDENTIFIER_COLUMN,
                "is_target": col == TARGET_COLUMN,
            }
        )
    return pd.DataFrame(rows)


def compute_target_analysis(df: pd.DataFrame, target_col: str = TARGET_COLUMN) -> pd.DataFrame:
    """Calculate target class counts, shares, ratio, and majority baseline."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")
    s = df[target_col].dropna()
    if s.empty:
        raise ValueError(f"Target column '{target_col}' contains no non-null values.")
    total = int(len(s))
    vc = s.astype(int).value_counts().sort_index()
    count_0 = int(vc.get(0, 0))
    count_1 = int(vc.get(1, 0))
    if count_0 + count_1 != total:
        raise ValueError(f"Target column '{target_col}' contains non-binary values.")

    pct_0 = (count_0 / total) * 100.0
    pct_1 = (count_1 / total) * 100.0
    default_to_nondefault = (count_1 / count_0) if count_0 > 0 else float("nan")
    nondefault_to_default = (count_0 / count_1) if count_1 > 0 else float("nan")
    majority_baseline_pct = max(pct_0, pct_1)

    rows = [
        {
            "metric": "non_default_class_0",
            "label": TARGET_LABELS[0],
            "count": count_0,
            "percentage": round(pct_0, 4),
            "notes": "Majority class" if count_0 >= count_1 else "Minority class",
        },
        {
            "metric": "default_class_1",
            "label": TARGET_LABELS[1],
            "count": count_1,
            "percentage": round(pct_1, 4),
            "notes": "Minority positive class" if count_1 < count_0 else "Majority positive class",
        },
        {
            "metric": "total_observations",
            "label": "Total observations",
            "count": total,
            "percentage": 100.0,
            "notes": "0 missing target values" if int(df[target_col].isna().sum()) == 0 else "",
        },
        {
            "metric": "default_to_nondefault_ratio",
            "label": "Ratio (default : non-default)",
            "count": count_1,
            "percentage": round(default_to_nondefault, 6),
            "notes": f"1 : {nondefault_to_default:.4f}" if count_1 > 0 else "Undefined",
        },
        {
            "metric": "nondefault_to_default_ratio",
            "label": "Imbalance ratio (non-default : default)",
            "count": count_0,
            "percentage": round(nondefault_to_default, 6),
            "notes": f"{nondefault_to_default:.4f} : 1" if count_1 > 0 else "Undefined",
        },
        {
            "metric": "majority_class_baseline",
            "label": "Always-predict-majority accuracy baseline (%)",
            "count": max(count_0, count_1),
            "percentage": round(majority_baseline_pct, 4),
            "notes": "Demonstrates why accuracy alone is misleading (0% default recall).",
        },
    ]
    return pd.DataFrame(rows)


def compute_descriptive_statistics(
    df: pd.DataFrame,
    columns: tuple[str, ...] | list[str] | None = None,
) -> pd.DataFrame:
    """Compute univariate summary statistics for continuous numerical variables."""
    target_cols = (
        list(columns)
        if columns is not None
        else ["LIMIT_BAL", "AGE", *BILL_AMOUNT_COLUMNS, *PAY_AMOUNT_COLUMNS]
    )
    rows: list[dict[str, Any]] = []
    for col in target_cols:
        s = df[col].dropna().astype(float)
        n = int(len(s))
        q1 = float(s.quantile(0.25))
        median = float(s.quantile(0.50))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        zero_count = int((s == 0).sum())
        neg_count = int((s < 0).sum())
        scope = "fairness_audit" if col in FAIRNESS_AUDIT_COLUMNS else "primary_feature"
        rows.append(
            {
                "column": col,
                "feature_scope": scope,
                "count": n,
                "missing_count": int(df[col].isna().sum()),
                "mean": round(float(s.mean()), 4),
                "median": round(median, 4),
                "std": round(float(s.std(ddof=1)), 4) if n > 1 else 0.0,
                "min": round(float(s.min()), 4),
                "p1": round(float(s.quantile(0.01)), 4),
                "p5": round(float(s.quantile(0.05)), 4),
                "q25": round(q1, 4),
                "q50": round(median, 4),
                "q75": round(q3, 4),
                "p95": round(float(s.quantile(0.95)), 4),
                "p99": round(float(s.quantile(0.99)), 4),
                "max": round(float(s.max()), 4),
                "iqr": round(iqr, 4),
                "skewness": round(float(s.skew()), 4) if n > 2 else float("nan"),
                "excess_kurtosis": round(float(s.kurt()), 4) if n > 3 else float("nan"),
                "unique_values": int(s.nunique()),
                "zero_count": zero_count,
                "zero_pct": round((zero_count / n) * 100.0, 4) if n > 0 else 0.0,
                "negative_count": neg_count,
                "negative_pct": round((neg_count / n) * 100.0, 4) if n > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def compute_pay_status_frequencies(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """Compute observed frequencies and default rates for every PAY_* variable."""
    month_map = dict(zip(CHRONO_PAY_STATUS_COLUMNS, CHRONO_MONTH_LABELS, strict=True))
    rows: list[dict[str, Any]] = []
    total_n = len(df)
    for col in CHRONO_PAY_STATUS_COLUMNS:
        grouped = df.groupby(col, sort=True)[target_col].agg(count="count", defaults="sum")
        for code, rec in grouped.iterrows():
            code_int = int(code)
            cnt = int(rec["count"])
            defs = int(rec["defaults"])
            ci_low, ci_high = wilson_ci(defs, cnt)
            rows.append(
                {
                    "column": col,
                    "month": month_map[col],
                    "status_code": code_int,
                    "in_official_uci_summary": code_int in PAY_OFFICIAL_CODES,
                    "interpretation_note": PAY_STATUS_SECONDARY_NOTES.get(
                        code_int, "Unexpected code outside -2..9"
                    ),
                    "count": cnt,
                    "pct_of_dataset": round((cnt / total_n) * 100.0, 4),
                    "default_count": defs,
                    "non_default_count": cnt - defs,
                    "default_rate_pct": round((defs / cnt) * 100.0, 4) if cnt > 0 else float("nan"),
                    "ci_95_low_pct": round(ci_low * 100.0, 4),
                    "ci_95_high_pct": round(ci_high * 100.0, 4),
                    "small_sample_flag": (
                        cnt < SMALL_GROUP_N_THRESHOLD or defs < SMALL_GROUP_POS_THRESHOLD
                    ),
                }
            )
    return pd.DataFrame(rows)


def _group_rate_rows(
    df: pd.DataFrame,
    group_series: pd.Series,
    *,
    group_variable: str,
    group_scope: str,
    label_map: dict[Any, str] | None = None,
    target_col: str = TARGET_COLUMN,
    ordered_keys: list[Any] | None = None,
) -> list[dict[str, Any]]:
    total_n = len(df)
    total_defaults = int(df[target_col].sum())
    tmp = pd.DataFrame({"grp": group_series, "target": df[target_col]})
    agg = tmp.groupby("grp", observed=True)["target"].agg(count="count", defaults="sum")
    if ordered_keys is not None:
        keys = [k for k in ordered_keys if k in agg.index]
    else:
        keys = list(agg.index)

    rows: list[dict[str, Any]] = []
    for key in keys:
        cnt = int(agg.loc[key, "count"])
        defs = int(agg.loc[key, "defaults"])
        non_defs = cnt - defs
        ci_low, ci_high = wilson_ci(defs, cnt)
        label = label_map.get(key, str(key)) if label_map is not None else str(key)
        rows.append(
            {
                "group_scope": group_scope,
                "variable": group_variable,
                "group_code": str(key),
                "group_label": label,
                "count": cnt,
                "share_of_dataset_pct": round((cnt / total_n) * 100.0, 4) if total_n > 0 else 0.0,
                "default_count": defs,
                "non_default_count": non_defs,
                "share_of_all_defaults_pct": (
                    round((defs / total_defaults) * 100.0, 4) if total_defaults > 0 else 0.0
                ),
                "default_rate_pct": round((defs / cnt) * 100.0, 4) if cnt > 0 else float("nan"),
                "ci_95_low_pct": round(ci_low * 100.0, 4),
                "ci_95_high_pct": round(ci_high * 100.0, 4),
                "small_sample_flag": (
                    cnt < SMALL_GROUP_N_THRESHOLD or defs < SMALL_GROUP_POS_THRESHOLD
                ),
            }
        )
    return rows


def compute_demographic_frequencies(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute audit-only frequency tables for SEX, EDUCATION, MARRIAGE, and AGE bins."""
    age_bins = pd.cut(
        df["AGE"],
        bins=list(AGE_BIN_EDGES),
        labels=list(AGE_BIN_LABELS),
        include_lowest=False,
        right=True,
    )
    return {
        "SEX": pd.DataFrame(
            _group_rate_rows(
                df,
                df["SEX"],
                group_variable="SEX",
                group_scope="fairness_audit",
                label_map=SEX_LABELS,
            )
        ),
        "EDUCATION": pd.DataFrame(
            _group_rate_rows(
                df,
                df["EDUCATION"],
                group_variable="EDUCATION",
                group_scope="fairness_audit",
                label_map=EDUCATION_LABELS,
            )
        ),
        "MARRIAGE": pd.DataFrame(
            _group_rate_rows(
                df,
                df["MARRIAGE"],
                group_variable="MARRIAGE",
                group_scope="fairness_audit",
                label_map=MARRIAGE_LABELS,
            )
        ),
        "AGE_BIN": pd.DataFrame(
            _group_rate_rows(
                df,
                age_bins,
                group_variable="AGE_BIN",
                group_scope="fairness_audit",
                ordered_keys=list(AGE_BIN_LABELS),
            )
        ),
    }


def compute_default_rates_by_group(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """Build a unified default-rate table across financial groups and audit-only demographics."""
    rows: list[dict[str, Any]] = []

    # Financial: LIMIT_BAL bands
    limit_bands = pd.cut(
        df["LIMIT_BAL"],
        bins=list(LIMIT_BAL_BINS),
        labels=list(LIMIT_BAL_LABELS),
        right=True,
    )
    rows.extend(
        _group_rate_rows(
            df,
            limit_bands,
            group_variable="LIMIT_BAL_BAND",
            group_scope="financial",
            ordered_keys=list(LIMIT_BAL_LABELS),
            target_col=target_col,
        )
    )

    # Financial: every PAY_* status code
    for col in CHRONO_PAY_STATUS_COLUMNS:
        rows.extend(
            _group_rate_rows(
                df,
                df[col],
                group_variable=col,
                group_scope="financial",
                target_col=target_col,
            )
        )

    # Financial: repeated delay counts (temporary Series, not attached to df)
    delayed_months = df.loc[:, list(PAY_STATUS_COLUMNS)].ge(1).sum(axis=1)
    rows.extend(
        _group_rate_rows(
            df,
            delayed_months,
            group_variable="DELAYED_MONTHS_GE_1",
            group_scope="financial",
            target_col=target_col,
        )
    )
    severe_delayed_months = df.loc[:, list(PAY_STATUS_COLUMNS)].ge(2).sum(axis=1)
    rows.extend(
        _group_rate_rows(
            df,
            severe_delayed_months,
            group_variable="SEVERE_DELAY_MONTHS_GE_2",
            group_scope="financial",
            target_col=target_col,
        )
    )

    # Financial: BILL_AMT1 and PAY_AMT1 behavioral flags
    bill1_cat = np.where(
        df["BILL_AMT1"] < 0,
        "Negative (< 0)",
        np.where(
            df["BILL_AMT1"] == 0,
            "Zero (== 0)",
            np.where(df["BILL_AMT1"] > df["LIMIT_BAL"], "Over limit (> LIMIT_BAL)", "Normal"),
        ),
    )
    rows.extend(
        _group_rate_rows(
            df,
            pd.Series(bill1_cat, index=df.index),
            group_variable="BILL_AMT1_STATUS",
            group_scope="financial",
            ordered_keys=["Negative (< 0)", "Zero (== 0)", "Normal", "Over limit (> LIMIT_BAL)"],
            target_col=target_col,
        )
    )

    pay1_zero = np.where(df["PAY_AMT1"] == 0, "Zero payment (0)", "Positive payment (> 0)")
    rows.extend(
        _group_rate_rows(
            df,
            pd.Series(pay1_zero, index=df.index),
            group_variable="PAY_AMT1_ZERO_FLAG",
            group_scope="financial",
            ordered_keys=["Zero payment (0)", "Positive payment (> 0)"],
            target_col=target_col,
        )
    )

    # Inactive flags
    all_bills_zero = df.loc[:, list(BILL_AMOUNT_COLUMNS)].eq(0).all(axis=1)
    rows.extend(
        _group_rate_rows(
            df,
            all_bills_zero.map({True: "All 6 bills == 0", False: "At least 1 non-zero bill"}),
            group_variable="ALL_SIX_BILLS_ZERO",
            group_scope="financial",
            target_col=target_col,
        )
    )
    all_pays_zero = df.loc[:, list(PAY_AMOUNT_COLUMNS)].eq(0).all(axis=1)
    rows.extend(
        _group_rate_rows(
            df,
            all_pays_zero.map({True: "All 6 payments == 0", False: "At least 1 positive payment"}),
            group_variable="ALL_SIX_PAYMENTS_ZERO",
            group_scope="financial",
            target_col=target_col,
        )
    )

    # Fairness-audit demographics (strictly labeled fairness_audit)
    demo_tables = compute_demographic_frequencies(df)
    for tbl in demo_tables.values():
        rows.extend(tbl.to_dict(orient="records"))

    # Collapsed education & marriage views for small-sample stability
    edu_grouped = df["EDUCATION"].map(
        {
            1: "Graduate (1)",
            2: "University (2)",
            3: "High School (3)",
            4: "Others/Undoc. (0,4,5,6)",
            0: "Others/Undoc. (0,4,5,6)",
            5: "Others/Undoc. (0,4,5,6)",
            6: "Others/Undoc. (0,4,5,6)",
        }
    )
    rows.extend(
        _group_rate_rows(
            df,
            edu_grouped,
            group_variable="EDUCATION_COLLAPSED",
            group_scope="fairness_audit",
            ordered_keys=[
                "Graduate (1)",
                "University (2)",
                "High School (3)",
                "Others/Undoc. (0,4,5,6)",
            ],
            target_col=target_col,
        )
    )

    mar_grouped = df["MARRIAGE"].map(
        {
            1: "Married (1)",
            2: "Single (2)",
            3: "Others/Undoc. (0,3)",
            0: "Others/Undoc. (0,3)",
        }
    )
    rows.extend(
        _group_rate_rows(
            df,
            mar_grouped,
            group_variable="MARRIAGE_COLLAPSED",
            group_scope="fairness_audit",
            ordered_keys=["Married (1)", "Single (2)", "Others/Undoc. (0,3)"],
            target_col=target_col,
        )
    )

    return pd.DataFrame(rows)


def compute_bivariate_numerical_summary(
    df: pd.DataFrame,
    columns: tuple[str, ...] | list[str] | None = None,
    target_col: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """Compare numerical distributions between non-default (0) and default (1)."""
    target_cols = (
        list(columns)
        if columns is not None
        else ["LIMIT_BAL", "AGE", *CHRONO_BILL_COLUMNS, *CHRONO_PAY_AMT_COLUMNS]
    )
    rows: list[dict[str, Any]] = []
    g0 = df.loc[df[target_col] == 0]
    g1 = df.loc[df[target_col] == 1]

    for col in target_cols:
        s0 = g0[col].dropna().astype(float)
        s1 = g1[col].dropna().astype(float)
        med0 = float(s0.median())
        med1 = float(s1.median())
        rows.append(
            {
                "column": col,
                "feature_scope": "fairness_audit" if col in FAIRNESS_AUDIT_COLUMNS else "financial",
                "count_0": int(len(s0)),
                "mean_0": round(float(s0.mean()), 2),
                "median_0": round(med0, 2),
                "std_0": round(float(s0.std(ddof=1)), 2) if len(s0) > 1 else 0.0,
                "q25_0": round(float(s0.quantile(0.25)), 2),
                "q75_0": round(float(s0.quantile(0.75)), 2),
                "zero_pct_0": round(float((s0 == 0).mean() * 100.0), 2),
                "count_1": int(len(s1)),
                "mean_1": round(float(s1.mean()), 2),
                "median_1": round(med1, 2),
                "std_1": round(float(s1.std(ddof=1)), 2) if len(s1) > 1 else 0.0,
                "q25_1": round(float(s1.quantile(0.25)), 2),
                "q75_1": round(float(s1.quantile(0.75)), 2),
                "zero_pct_1": round(float((s1 == 0).mean() * 100.0), 2),
                "median_diff_1_minus_0": round(med1 - med0, 2),
                "mean_diff_1_minus_0": round(float(s1.mean() - s0.mean()), 2),
            }
        )
    return pd.DataFrame(rows)


def compute_outlier_analysis(
    df: pd.DataFrame,
    columns: tuple[str, ...] | list[str] | None = None,
) -> pd.DataFrame:
    """Perform systematic IQR (1.5x) outlier analysis without modifying any values."""
    target_cols = (
        list(columns)
        if columns is not None
        else ["LIMIT_BAL", "AGE", *CHRONO_BILL_COLUMNS, *CHRONO_PAY_AMT_COLUMNS]
    )
    rows: list[dict[str, Any]] = []
    for col in target_cols:
        s = df[col].dropna().astype(float)
        n = int(len(s))
        q1 = float(s.quantile(0.25))
        median = float(s.quantile(0.50))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        low_cnt = int((s < lower).sum())
        high_cnt = int((s > upper).sum())
        total_out = low_cnt + high_cnt

        if col == "LIMIT_BAL":
            plausibility = "Plausible high-limit credit cards; right-skewed tail."
            investigate = "Yes (consider scaling / log transform later, do not drop)"
        elif col == "AGE":
            plausibility = "Plausible older adult cardholders (max observed within expected range)."
            investigate = "Audit-only fairness subgroup check (small n above 60)"
        elif col.startswith("BILL_AMT"):
            plausibility = (
                "Right tail plausible for high-limit cards; negative values plausible as "
                "credits, refunds, or overpayments."
            )
            investigate = "Yes (check negative bills and BILL_AMT > LIMIT_BAL for ratio features)"
        else:
            plausibility = (
                "Zero-inflated, heavily right-skewed payment distribution; large payoffs "
                "plausible for high-balance accounts."
            )
            investigate = "Yes (compare raw vs signed-log/log1p in later preprocessing phase)"

        rows.append(
            {
                "column": col,
                "feature_scope": "fairness_audit" if col in FAIRNESS_AUDIT_COLUMNS else "financial",
                "n_obs": n,
                "min": round(float(s.min()), 2),
                "p1": round(float(s.quantile(0.01)), 2),
                "p5": round(float(s.quantile(0.05)), 2),
                "q1": round(q1, 2),
                "median": round(median, 2),
                "q3": round(q3, 2),
                "p95": round(float(s.quantile(0.95)), 2),
                "p99": round(float(s.quantile(0.99)), 2),
                "max": round(float(s.max()), 2),
                "iqr": round(iqr, 2),
                "lower_iqr_threshold": round(lower, 2),
                "upper_iqr_threshold": round(upper, 2),
                "low_outlier_count": low_cnt,
                "high_outlier_count": high_cnt,
                "total_outlier_count": total_out,
                "outlier_pct": round((total_out / n) * 100.0, 4) if n > 0 else 0.0,
                "plausibility_assessment": plausibility,
                "further_investigation": investigate,
            }
        )
    return pd.DataFrame(rows)


def compute_correlation_analysis(
    df: pd.DataFrame,
    *,
    strong_positive_threshold: float = 0.70,
    strong_negative_threshold: float = -0.30,
    redundancy_threshold: float = 0.85,
) -> dict[str, Any]:
    """Compute Pearson (continuous financial) and Spearman (incl. ordinal PAY_* & target)."""
    continuous_cols = ["LIMIT_BAL", *CHRONO_BILL_COLUMNS, *CHRONO_PAY_AMT_COLUMNS]
    spearman_cols = [
        "LIMIT_BAL",
        *CHRONO_PAY_STATUS_COLUMNS,
        *CHRONO_BILL_COLUMNS,
        *CHRONO_PAY_AMT_COLUMNS,
        TARGET_COLUMN,
    ]

    pearson = df.loc[:, continuous_cols].corr(method="pearson")
    spearman = df.loc[:, spearman_cols].corr(method="spearman")

    def _extract_pairs(
        matrix: pd.DataFrame,
        pos_thr: float,
        neg_thr: float,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        pos_pairs: list[dict[str, Any]] = []
        neg_pairs: list[dict[str, Any]] = []
        cols = list(matrix.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                val = float(matrix.iloc[i, j])
                if val >= pos_thr:
                    pos_pairs.append(
                        {"feature_a": cols[i], "feature_b": cols[j], "r": round(val, 4)}
                    )
                elif val <= neg_thr:
                    neg_pairs.append(
                        {"feature_a": cols[i], "feature_b": cols[j], "r": round(val, 4)}
                    )
        pos_pairs.sort(key=lambda d: d["r"], reverse=True)
        neg_pairs.sort(key=lambda d: d["r"])
        return pos_pairs, neg_pairs

    p_pos, p_neg = _extract_pairs(pearson, strong_positive_threshold, strong_negative_threshold)
    s_pos, s_neg = _extract_pairs(spearman, strong_positive_threshold, strong_negative_threshold)
    redundant = [pair for pair in p_pos if pair["r"] >= redundancy_threshold]

    return {
        "pearson_continuous": pearson,
        "spearman_with_ordinal_and_target": spearman,
        "strong_positive_pearson": p_pos,
        "strong_negative_pearson": p_neg,
        "strong_positive_spearman": s_pos,
        "strong_negative_spearman": s_neg,
        "potentially_redundant_pearson": redundant,
    }


def compute_monthly_patterns(df: pd.DataFrame, target_col: str = TARGET_COLUMN) -> pd.DataFrame:
    """Summarize chronological monthly metrics ordered oldest (Apr 2005) to newest (Sep 2005)."""
    rows: list[dict[str, Any]] = []
    for month, pay_col, bill_col, amt_col in zip(
        CHRONO_MONTH_LABELS,
        CHRONO_PAY_STATUS_COLUMNS,
        CHRONO_BILL_COLUMNS,
        CHRONO_PAY_AMT_COLUMNS,
        strict=True,
    ):
        bill = df[bill_col]
        pay = df[amt_col]
        status = df[pay_col]
        rows.append(
            {
                "month": month,
                "pay_status_col": pay_col,
                "bill_amt_col": bill_col,
                "pay_amt_col": amt_col,
                "bill_mean": round(float(bill.mean()), 2),
                "bill_median": round(float(bill.median()), 2),
                "bill_negative_count": int((bill < 0).sum()),
                "bill_negative_pct": round(float((bill < 0).mean() * 100.0), 2),
                "bill_zero_count": int((bill == 0).sum()),
                "bill_zero_pct": round(float((bill == 0).mean() * 100.0), 2),
                "over_limit_count": int((bill > df["LIMIT_BAL"]).sum()),
                "over_limit_pct": round(float((bill > df["LIMIT_BAL"]).mean() * 100.0), 2),
                "pay_amt_mean": round(float(pay.mean()), 2),
                "pay_amt_median": round(float(pay.median()), 2),
                "pay_amt_zero_count": int((pay == 0).sum()),
                "pay_amt_zero_pct": round(float((pay == 0).mean() * 100.0), 2),
                "status_neg2_pct": round(float((status == -2).mean() * 100.0), 2),
                "status_neg1_pct": round(float((status == -1).mean() * 100.0), 2),
                "status_0_pct": round(float((status == 0).mean() * 100.0), 2),
                "status_ge1_pct": round(float((status >= 1).mean() * 100.0), 2),
                "status_ge2_pct": round(float((status >= 2).mean() * 100.0), 2),
                "default_rate_if_status_ge1_pct": round(
                    float(df.loc[status >= 1, target_col].mean() * 100.0), 2
                )
                if (status >= 1).any()
                else float("nan"),
                "default_rate_if_status_ge2_pct": round(
                    float(df.loc[status >= 2, target_col].mean() * 100.0), 2
                )
                if (status >= 2).any()
                else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def compute_financial_behavior_summary(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> dict[str, Any]:
    """Summarize key cross-variable behaviors (utilization, lag payments, profiles, duplicates)."""
    # Lagged payment-to-prior-bill ratio for Sep payment vs Aug bill (only positive prior bill)
    valid_lag = df["BILL_AMT2"] > 0
    lag_ratio = df.loc[valid_lag, "PAY_AMT1"] / df.loc[valid_lag, "BILL_AMT2"]

    util_m1 = df["BILL_AMT1"] / df["LIMIT_BAL"]

    # Empirical profile check for PAY_0 codes (-2, -1, 0, 1, 2+)
    pay0_profiles: dict[str, dict[str, Any]] = {}
    for code in sorted(df["PAY_0"].unique()):
        sub = df.loc[df["PAY_0"] == code]
        pay0_profiles[str(int(code))] = {
            "count": int(len(sub)),
            "median_bill_amt1": round(float(sub["BILL_AMT1"].median()), 2),
            "median_bill_amt2": round(float(sub["BILL_AMT2"].median()), 2),
            "median_pay_amt1": round(float(sub["PAY_AMT1"].median()), 2),
            "pct_bill_amt1_zero": round(float((sub["BILL_AMT1"] == 0).mean() * 100.0), 2),
            "pct_pay_amt1_zero": round(float((sub["PAY_AMT1"] == 0).mean() * 100.0), 2),
            "pct_pay_ge_bill2_pos": round(
                float(
                    (
                        sub.loc[sub["BILL_AMT2"] > 0, "PAY_AMT1"]
                        >= sub.loc[sub["BILL_AMT2"] > 0, "BILL_AMT2"]
                    ).mean()
                    * 100.0
                ),
                2,
            )
            if (sub["BILL_AMT2"] > 0).any()
            else None,
            "default_rate_pct": round(float(sub[target_col].mean() * 100.0), 2),
        }

    # Proxy correlation between audit-only demographics and primary financial indicators
    demo_proxy_summary: dict[str, Any] = {}
    for demo_col in ("SEX", "EDUCATION", "MARRIAGE"):
        grp = df.groupby(demo_col).agg(
            count=(target_col, "count"),
            default_rate_pct=(target_col, lambda s: round(float(s.mean() * 100.0), 2)),
            median_limit_bal=("LIMIT_BAL", lambda s: round(float(s.median()), 2)),
            pct_pay0_ge1=("PAY_0", lambda s: round(float((s >= 1).mean() * 100.0), 2)),
            median_bill_amt1=("BILL_AMT1", lambda s: round(float(s.median()), 2)),
        )
        demo_proxy_summary[demo_col] = {str(k): v for k, v in grp.to_dict(orient="index").items()}

    age_bins = pd.cut(
        df["AGE"],
        bins=list(AGE_BIN_EDGES),
        labels=list(AGE_BIN_LABELS),
        include_lowest=False,
        right=True,
    )
    age_grp = (
        df.assign(_age_bin=age_bins)
        .groupby("_age_bin", observed=True)
        .agg(
            count=(target_col, "count"),
            default_rate_pct=(target_col, lambda s: round(float(s.mean() * 100.0), 2)),
            median_limit_bal=("LIMIT_BAL", lambda s: round(float(s.median()), 2)),
            pct_pay0_ge1=("PAY_0", lambda s: round(float((s >= 1).mean() * 100.0), 2)),
            median_bill_amt1=("BILL_AMT1", lambda s: round(float(s.median()), 2)),
        )
    )
    demo_proxy_summary["AGE_BIN"] = {str(k): v for k, v in age_grp.to_dict(orient="index").items()}

    # Duplicate profile inspection
    non_id_cols = [c for c in df.columns if c not in {IDENTIFIER_COLUMN, target_col}]
    dup_mask = df.duplicated(subset=non_id_cols, keep=False)
    dup_df = df.loc[dup_mask]
    all_zero_dup = dup_df.loc[:, list(BILL_AMOUNT_COLUMNS)].eq(0).all(axis=1) & dup_df.loc[
        :, list(PAY_AMOUNT_COLUMNS)
    ].eq(0).all(axis=1)

    return {
        "utilization_m1": {
            "median_overall": round(float(util_m1.median()), 4),
            "median_default_0": round(float(util_m1.loc[df[target_col] == 0].median()), 4),
            "median_default_1": round(float(util_m1.loc[df[target_col] == 1].median()), 4),
            "pct_over_1": round(float((util_m1 > 1.0).mean() * 100.0), 2),
            "pct_negative": round(float((util_m1 < 0.0).mean() * 100.0), 2),
            "max": round(float(util_m1.max()), 4),
        },
        "lagged_pay1_to_bill2_positive_only": {
            "valid_rows": int(valid_lag.sum()),
            "skipped_zero_or_neg_bill2_rows": int((~valid_lag).sum()),
            "median_overall": round(float(lag_ratio.median()), 4),
            "median_default_0": round(
                float(lag_ratio.loc[df.loc[valid_lag, target_col] == 0].median()), 4
            ),
            "median_default_1": round(
                float(lag_ratio.loc[df.loc[valid_lag, target_col] == 1].median()), 4
            ),
            "pct_paid_full_or_more": round(float((lag_ratio >= 1.0).mean() * 100.0), 2),
            "p99": round(float(lag_ratio.quantile(0.99)), 4),
            "max": round(float(lag_ratio.max()), 4),
        },
        "pay0_empirical_profiles": pay0_profiles,
        "over_limit_any_month_count": int(
            df.loc[:, list(BILL_AMOUNT_COLUMNS)].gt(df["LIMIT_BAL"], axis=0).any(axis=1).sum()
        ),
        "over_limit_any_month_default_rate_pct": round(
            float(
                df.loc[
                    df.loc[:, list(BILL_AMOUNT_COLUMNS)].gt(df["LIMIT_BAL"], axis=0).any(axis=1),
                    target_col,
                ].mean()
                * 100.0
            ),
            2,
        ),
        "negative_bill_any_month_count": int(
            df.loc[:, list(BILL_AMOUNT_COLUMNS)].lt(0).any(axis=1).sum()
        ),
        "negative_bill_any_month_default_rate_pct": round(
            float(
                df.loc[df.loc[:, list(BILL_AMOUNT_COLUMNS)].lt(0).any(axis=1), target_col].mean()
                * 100.0
            ),
            2,
        ),
        "all_zero_bill_and_pay_count": int(
            (
                df.loc[:, list(BILL_AMOUNT_COLUMNS)].eq(0).all(axis=1)
                & df.loc[:, list(PAY_AMOUNT_COLUMNS)].eq(0).all(axis=1)
            ).sum()
        ),
        "all_zero_bill_and_pay_default_rate_pct": round(
            float(
                df.loc[
                    df.loc[:, list(BILL_AMOUNT_COLUMNS)].eq(0).all(axis=1)
                    & df.loc[:, list(PAY_AMOUNT_COLUMNS)].eq(0).all(axis=1),
                    target_col,
                ].mean()
                * 100.0
            ),
            2,
        ),
        "duplicate_23_feature_profiles_summary": {
            "rows_in_groups": int(len(dup_df)),
            "all_zero_activity_rows": int(all_zero_dup.sum()),
            "default_rate_in_dup_rows_pct": (
                round(float(dup_df[target_col].mean() * 100.0), 2) if not dup_df.empty else None
            ),
        },
        "demographic_financial_proxies_audit": demo_proxy_summary,
    }


def _cramers_v(contingency: pd.DataFrame) -> float:
    chi2, _, _, _ = stats.chi2_contingency(contingency)
    n = contingency.to_numpy().sum()
    r, k = contingency.shape
    denom = n * min(r - 1, k - 1)
    if denom <= 0:
        return 0.0
    return float(math.sqrt(chi2 / denom))


def _rank_biserial_from_u(u_stat: float, n1: int, n0: int) -> float:
    """Rank-biserial correlation r = 1 - 2U / (n1 * n0) in [-1, 1] (negative => class 1 < 0)."""
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((2.0 * u_stat) / (n1 * n0) - 1.0)


def run_statistical_tests(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """Run selective, assumption-checked statistical tests with Holm-Bonferroni correction.

    Non-parametric tests (Mann-Whitney U, Spearman rho) are used for heavily skewed
    financial variables instead of assuming normality for an independent-samples t-test.
    """
    records: list[dict[str, Any]] = []
    g0 = df.loc[df[target_col] == 0]
    g1 = df.loc[df[target_col] == 1]

    # 1. Chi-square tests for categorical / repayment status associations
    cat_specs: list[tuple[str, str, str]] = [
        ("PAY_0", "financial", "Is Sep 2005 repayment status (PAY_0) associated with default?"),
        (
            "SEX",
            "fairness_audit",
            "Audit-only: does observed default rate differ across recorded SEX codes?",
        ),
        (
            "EDUCATION_COLLAPSED",
            "fairness_audit",
            "Audit-only: does observed default rate differ across grouped EDUCATION levels?",
        ),
        (
            "MARRIAGE_COLLAPSED",
            "fairness_audit",
            "Audit-only: does observed default rate differ across grouped MARRIAGE codes?",
        ),
    ]

    work = df.copy()
    work["EDUCATION_COLLAPSED"] = work["EDUCATION"].map(
        {
            1: "Grad",
            2: "Univ",
            3: "HS",
            0: "Other/Undoc",
            4: "Other/Undoc",
            5: "Other/Undoc",
            6: "Other/Undoc",
        }
    )
    work["MARRIAGE_COLLAPSED"] = work["MARRIAGE"].map(
        {1: "Married", 2: "Single", 0: "Other/Undoc", 3: "Other/Undoc"}
    )

    for col, scope, question in cat_specs:
        ct = pd.crosstab(work[col], work[target_col])
        chi2, p_val, dof, expected = stats.chi2_contingency(ct)
        min_expected = float(expected.min())
        cv = _cramers_v(ct)
        assumption_note = (
            f"Min expected cell count = {min_expected:.1f} (>= 5 satisfied)"
            if min_expected >= 5.0
            else (
                f"WARNING: min expected cell count = {min_expected:.2f} "
                "(< 5; interpret cautiously)"
            )
        )
        records.append(
            {
                "test_name": "Chi-square test of independence",
                "scope": scope,
                "variable": col,
                "research_question": question,
                "h0": f"{col} and default are independent.",
                "h1": f"{col} and default are associated.",
                "assumptions_check": assumption_note,
                "statistic_name": f"chi2 (df={dof})",
                "statistic_value": round(float(chi2), 4),
                "raw_p_value": float(p_val),
                "effect_size_name": "Cramer's V",
                "effect_size_value": round(cv, 4),
            }
        )

    # 2. Mann-Whitney U tests for skewed numerical variables (class 1 vs class 0)
    mwu_cols = [
        ("LIMIT_BAL", "financial", "Do credit-limit distributions differ by default status?"),
        ("BILL_AMT1", "financial", "Do Sep 2005 bill statements differ by default status?"),
        ("PAY_AMT1", "financial", "Do Sep 2005 payments differ by default status?"),
        ("PAY_AMT2", "financial", "Do Aug 2005 payments differ by default status?"),
        ("AGE", "fairness_audit", "Audit-only: do age distributions differ by default status?"),
    ]
    for col, scope, question in mwu_cols:
        s1 = g1[col].to_numpy(dtype=float)
        s0 = g0[col].to_numpy(dtype=float)
        skew_all = float(df[col].skew())
        u_res = stats.mannwhitneyu(s1, s0, alternative="two-sided")
        rb = _rank_biserial_from_u(float(u_res.statistic), len(s1), len(s0))
        norm_check = (
            f"Skewness={skew_all:.2f}; independent samples, non-normal -> Mann-Whitney U "
            "chosen over t-test."
        )
        records.append(
            {
                "test_name": "Mann-Whitney U test (two-sided)",
                "scope": scope,
                "variable": col,
                "research_question": question,
                "h0": f"Distributions of {col} are equal for default and non-default groups.",
                "h1": f"Distributions of {col} differ between default and non-default groups.",
                "assumptions_check": norm_check,
                "statistic_name": "U (default vs non-default)",
                "statistic_value": round(float(u_res.statistic), 2),
                "raw_p_value": float(u_res.pvalue),
                "effect_size_name": "Rank-biserial r (1 vs 0)",
                "effect_size_value": round(rb, 4),
            }
        )

    # 3. Spearman monotonic correlation tests against default
    spear_cols = [
        ("PAY_0", "financial", "Monotonic association between Sep 2005 status code and default?"),
        ("LIMIT_BAL", "financial", "Monotonic association between credit limit and default?"),
        ("PAY_AMT1", "financial", "Monotonic association between Sep 2005 payment and default?"),
    ]
    for col, scope, question in spear_cols:
        rho, p_val = stats.spearmanr(df[col], df[target_col])
        records.append(
            {
                "test_name": "Spearman rank correlation",
                "scope": scope,
                "variable": col,
                "research_question": question,
                "h0": f"Spearman rho({col}, default) = 0 (no monotonic association).",
                "h1": f"Spearman rho({col}, default) != 0.",
                "assumptions_check": (
                    "Ordinal/numeric ranks; robust to skew/outliers; does not prove linearity "
                    "or causation (note PAY_0 is non-monotonic at -2/-1/0)."
                ),
                "statistic_name": "rho",
                "statistic_value": round(float(rho), 4),
                "raw_p_value": float(p_val),
                "effect_size_name": "Spearman rho",
                "effect_size_value": round(float(rho), 4),
            }
        )

    out = pd.DataFrame(records)
    adj_p = holm_bonferroni_adjust(out["raw_p_value"].tolist())
    out["holm_adjusted_p_value"] = adj_p
    out["reject_h0_alpha_0_05"] = out["holm_adjusted_p_value"] < 0.05
    return out


def get_feature_engineering_candidates() -> list[dict[str, str]]:
    """Document future Phase 04+ feature engineering candidates (NOT applied in Phase 03)."""
    return [
        {
            "candidate": "total_bill_amt",
            "formula": "sum(BILL_AMT1..BILL_AMT6)",
            "source_columns": "BILL_AMT1..BILL_AMT6",
            "rationale": "Captures cumulative 6-month billed exposure across the statement window.",
            "limitations": "Offsets positive balances against negative credit adjustments.",
            "zero_denominator_handling": "N/A (addition only).",
            "redundancy_risk": (
                "High with individual BILL_AMT* (r > 0.85) and exact 6x avg_bill_amt."
            ),
            "test_in_later_phase": (
                "Yes (ablate vs raw features; avoid pairing with avg_bill_amt in LR)."
            ),
        },
        {
            "candidate": "avg_bill_amt",
            "formula": "mean(BILL_AMT1..BILL_AMT6)",
            "source_columns": "BILL_AMT1..BILL_AMT6",
            "rationale": "Stabilizes month-to-month bill noise on a single-month NT$ scale.",
            "limitations": "Hides sharp recent balance spikes or paydowns.",
            "zero_denominator_handling": "N/A (constant denominator 6).",
            "redundancy_risk": "Exact collinearity with total_bill_amt; high r with BILL_AMT1..6.",
            "test_in_later_phase": "Yes (choose avg OR total for linear models, not both).",
        },
        {
            "candidate": "total_pay_amt",
            "formula": "sum(PAY_AMT1..PAY_AMT6)",
            "source_columns": "PAY_AMT1..PAY_AMT6",
            "rationale": "Summarizes 6-month total cash repaid by the cardholder.",
            "limitations": "Heavily right-skewed; single lump-sum payoff dominates total.",
            "zero_denominator_handling": "N/A (addition only).",
            "redundancy_risk": "Exact 6x multiple of avg_pay_amt.",
            "test_in_later_phase": "Yes (compare with signed-log/log1p transform).",
        },
        {
            "candidate": "avg_pay_amt",
            "formula": "mean(PAY_AMT1..PAY_AMT6)",
            "source_columns": "PAY_AMT1..PAY_AMT6",
            "rationale": "Typical monthly payment size; interpretable alongside monthly bill.",
            "limitations": "Sensitive to occasional large payoffs; masks zero-payment streaks.",
            "zero_denominator_handling": "N/A (constant denominator 6).",
            "redundancy_risk": "Exact collinearity with total_pay_amt.",
            "test_in_later_phase": "Yes (keep alongside num_zero_pay_months in CV ablation).",
        },
        {
            "candidate": "num_delayed_months",
            "formula": "count(PAY_t >= 1) for t in {0, 2, 3, 4, 5, 6}",
            "source_columns": "PAY_0, PAY_2..PAY_6",
            "rationale": "Summarizes frequency of any payment delay across the 6-month history.",
            "limitations": "Treats 1-month delay identically to 8-month delinquency.",
            "zero_denominator_handling": "N/A (count 0..6).",
            "redundancy_risk": "Moderate-high with PAY_0..PAY_6 and num_severe_delay_months.",
            "test_in_later_phase": "Yes (strong candidate; also test count(PAY_t >= 2)).",
        },
        {
            "candidate": "max_pay_delay",
            "formula": "max(PAY_0, PAY_2..PAY_6)",
            "source_columns": "PAY_0, PAY_2..PAY_6",
            "rationale": "Captures worst observed repayment severity in the 6-month window.",
            "limitations": (
                "Combines codes -2, -1, 0 linearly even though -2/-1/0 are "
                "undocumented/non-ordinal."
            ),
            "zero_denominator_handling": "N/A (max over 6 ints).",
            "redundancy_risk": "Moderate-high with individual PAY_* codes.",
            "test_in_later_phase": "Yes (test clipped at 0 or alongside recent_delay_flag).",
        },
        {
            "candidate": "avg_pay_status",
            "formula": "mean(PAY_0, PAY_2..PAY_6)",
            "source_columns": "PAY_0, PAY_2..PAY_6",
            "rationale": "Compact summary of average historical repayment status.",
            "limitations": (
                "Treats -2, -1, 0 as equally spaced below 1, which is not officially justified."
            ),
            "zero_denominator_handling": "N/A (constant denominator 6).",
            "redundancy_risk": "High with max_pay_delay and num_delayed_months.",
            "test_in_later_phase": (
                "Yes, cautiously (compare against one-hot PAY_* + delay counts)."
            ),
        },
        {
            "candidate": "payment_to_bill_ratios",
            "formula": "lagged: PAY_AMT_t / BILL_AMT_{t+1} (t=1..5); total: total_pay / total_bill",
            "source_columns": "PAY_AMT1..5, BILL_AMT2..6",
            "rationale": "Measures bill coverage while respecting billing-to-payment lag.",
            "limitations": (
                "Extreme ratios occur when prior bill is tiny positive (e.g., NT$1); "
                "negative bills invert sign."
            ),
            "zero_denominator_handling": (
                "Return NaN + indicator when prior bill <= 0; median-impute (train only) "
                "and consider train-only upper cap."
            ),
            "redundancy_risk": "Moderate with PAY_AMT* and BILL_AMT*.",
            "test_in_later_phase": "Yes (high domain priority; strictly guard denominator <= 0).",
        },
        {
            "candidate": "credit_utilization_proxies",
            "formula": "BILL_AMT1 / LIMIT_BAL and mean(BILL_AMT1..6) / LIMIT_BAL",
            "source_columns": "BILL_AMT1..6, LIMIT_BAL",
            "rationale": (
                "Standard credit-risk exposure ratio; distinguishes NT$50k balance on "
                "NT$50k vs NT$500k limit."
            ),
            "limitations": (
                "Over-limit balances produce values > 1; negative bills produce < 0; "
                "supplementary balances caveat."
            ),
            "zero_denominator_handling": "Guard LIMIT_BAL <= 0 -> NaN (observed min 10,000).",
            "redundancy_risk": (
                "Moderate with BILL_AMT* and LIMIT_BAL; keep over_limit flag instead of "
                "blindly clipping > 1."
            ),
            "test_in_later_phase": "Yes (high domain priority).",
        },
        {
            "candidate": "bill_amt_mom_changes",
            "formula": "BILL_AMT_t - BILL_AMT_{t+1} (newer minus older, t=1..5), or slope Apr->Sep",
            "source_columns": "BILL_AMT1..6",
            "rationale": "Detects rising balance accumulation vs paydown trajectory.",
            "limitations": (
                "Noisy for revolving or promotional spend; sensitive to negative credits."
            ),
            "zero_denominator_handling": (
                "Use absolute difference (NT$) or normalize by LIMIT_BAL instead of % change "
                "to avoid /0."
            ),
            "redundancy_risk": (
                "Low-moderate with raw BILL_AMT* (decorrelates strongly correlated levels!)."
            ),
            "test_in_later_phase": "Yes (test difference divided by LIMIT_BAL).",
        },
        {
            "candidate": "pay_amt_mom_changes",
            "formula": (
                "PAY_AMT_t - PAY_AMT_{t+1} (newer minus older, t=1..5), plus num_zero_pay_months"
            ),
            "source_columns": "PAY_AMT1..6",
            "rationale": "Flags sudden drop-offs in payments or rising payment consistency.",
            "limitations": (
                "Irregular lump-sum payments create large alternating positive/negative swings."
            ),
            "zero_denominator_handling": (
                "Use absolute difference (NT$) or normalize by LIMIT_BAL rather than % change."
            ),
            "redundancy_risk": "Low with raw PAY_AMT*.",
            "test_in_later_phase": "Yes (compare against num_zero_pay_months in CV ablation).",
        },
    ]
