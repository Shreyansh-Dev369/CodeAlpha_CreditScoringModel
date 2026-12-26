"""Phase 04 feature definitions, groupings, classification, and engineering specs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.config import (
    BILL_AMOUNT_COLUMNS,
    FAIRNESS_AUDIT_COLUMNS,
    IDENTIFIER_COLUMN,
    PAY_AMOUNT_COLUMNS,
    PAY_STATUS_COLUMNS,
    PRIMARY_FEATURE_COLUMNS,
    RAW_TO_SEMANTIC_COLUMNS,
    TARGET_COLUMN,
)

SEMANTIC_TO_RAW_COLUMNS: dict[str, str] = {v: k for k, v in RAW_TO_SEMANTIC_COLUMNS.items()}

FORBIDDEN_MODEL_COLUMNS: frozenset[str] = frozenset(
    {IDENTIFIER_COLUMN, TARGET_COLUMN, *FAIRNESS_AUDIT_COLUMNS}
)

# Engineered feature groups (24 stateless financial-behavior features)
ENGINEERED_BILL_COLUMNS: tuple[str, ...] = (
    "avg_bill_amt",
    "max_bill_amt",
    "min_bill_amt",
    "bill_amt_range",
    "all_zero_bill_flag",
)
ENGINEERED_PAY_AMT_COLUMNS: tuple[str, ...] = (
    "avg_pay_amt",
    "max_pay_amt",
    "pay_amt_std",
    "num_zero_pay_months",
    "all_zero_pay_flag",
)
ENGINEERED_REPAYMENT_COLUMNS: tuple[str, ...] = (
    "num_delayed_months",
    "num_severe_delay_months",
    "max_pay_delay",
    "recent_delay_flag",
)
ENGINEERED_RELATIONSHIP_COLUMNS: tuple[str, ...] = (
    "utilization_m1",
    "avg_utilization",
    "over_limit_months",
    "negative_bill_months",
    "lagged_pay_to_bill_mean",
    "total_pay_to_bill_ratio",
)
ENGINEERED_TREND_COLUMNS: tuple[str, ...] = (
    "bill_amt_mom_change_latest",
    "bill_amt_trend_apr_to_sep",
    "pay_amt_mom_change_latest",
    "pay_amt_trend_apr_to_sep",
)

ENGINEERED_FEATURE_COLUMNS: tuple[str, ...] = (
    *ENGINEERED_BILL_COLUMNS,
    *ENGINEERED_PAY_AMT_COLUMNS,
    *ENGINEERED_REPAYMENT_COLUMNS,
    *ENGINEERED_RELATIONSHIP_COLUMNS,
    *ENGINEERED_TREND_COLUMNS,
)

ALL_MODEL_FEATURE_COLUMNS: tuple[str, ...] = (
    *PRIMARY_FEATURE_COLUMNS,
    *ENGINEERED_FEATURE_COLUMNS,
)

# Columns allowed to carry NaN legitimately after stateless engineering
# (when ratio denominator <= 0; subsequently imputed strictly on X_train).
GUARDED_RATIO_COLUMNS: tuple[str, ...] = (
    "utilization_m1",
    "avg_utilization",
    "lagged_pay_to_bill_mean",
    "total_pay_to_bill_ratio",
    "bill_amt_trend_apr_to_sep",
    "pay_amt_trend_apr_to_sep",
)

# Preprocessing routing groups for Logistic Regression (Config A)
PAY_CATEGORICAL_COLUMNS: tuple[str, ...] = PAY_STATUS_COLUMNS
SKEWED_MONETARY_COLUMNS: tuple[str, ...] = (
    *BILL_AMOUNT_COLUMNS,
    *PAY_AMOUNT_COLUMNS,
    "avg_bill_amt",
    "max_bill_amt",
    "min_bill_amt",
    "bill_amt_range",
    "avg_pay_amt",
    "max_pay_amt",
    "pay_amt_std",
    "bill_amt_mom_change_latest",
    "pay_amt_mom_change_latest",
)
CLIPPED_RATIO_COLUMNS: tuple[str, ...] = (
    "lagged_pay_to_bill_mean",
    "total_pay_to_bill_ratio",
)
STANDARD_NUMERIC_COLUMNS: tuple[str, ...] = (
    "LIMIT_BAL",
    "utilization_m1",
    "avg_utilization",
    "bill_amt_trend_apr_to_sep",
    "pay_amt_trend_apr_to_sep",
    "num_zero_pay_months",
    "num_delayed_months",
    "num_severe_delay_months",
    "max_pay_delay",
    "over_limit_months",
    "negative_bill_months",
    "all_zero_bill_flag",
    "all_zero_pay_flag",
    "recent_delay_flag",
)


@dataclass(frozen=True)
class FeatureSpec:
    """Metadata describing an engineered feature (retained or rejected)."""

    name: str
    group: str
    formula: str
    source_columns: str
    rationale: str
    interpretation: str
    limitations: str
    missing_and_div_zero: str
    redundancy_risk: str
    retained: bool
    decision_reason: str


FEATURE_ENGINEERING_SPECS: tuple[FeatureSpec, ...] = (
    FeatureSpec(
        "avg_bill_amt",
        "Bill Amounts",
        "mean(BILL_AMT1..BILL_AMT6)",
        "BILL_AMT1..6",
        "Summarizes typical monthly billed exposure on a single-month NT$ scale.",
        "Higher values indicate larger average monthly statement balances.",
        "Smooths out recent sharp balance spikes or paydowns; credits offset charges.",
        "Finite mean; no division by variable denominator.",
        "High with individual BILL_AMT* (r > 0.85); avoids exact duplicate total_bill_amt.",
        True,
        "Retained over total_bill_amt to prevent exact 6x linear collinearity.",
    ),
    FeatureSpec(
        "max_bill_amt",
        "Bill Amounts",
        "max(BILL_AMT1..BILL_AMT6)",
        "BILL_AMT1..6",
        "Captures peak statement balance reached during the 6-month window.",
        "Largest observed monthly debt/statement exposure.",
        "Sensitive to a single unusual purchase month.",
        "Finite row-wise maximum.",
        "High with BILL_AMT* and avg_bill_amt.",
        True,
        "Retained to capture peak exposure hidden by 6-month averaging.",
    ),
    FeatureSpec(
        "min_bill_amt",
        "Bill Amounts",
        "min(BILL_AMT1..BILL_AMT6)",
        "BILL_AMT1..6",
        "Captures lowest statement balance or credit trough across 6 months.",
        "Distinguishes revolving high floors from accounts that periodically pay down/refund.",
        "Negative credit adjustments dominate minimum.",
        "Finite row-wise minimum.",
        "Moderate-high with BILL_AMT* levels.",
        True,
        "Retained to distinguish persistently high revolving floors from transient balances.",
    ),
    FeatureSpec(
        "bill_amt_range",
        "Bill Amounts",
        "max_bill_amt - min_bill_amt",
        "BILL_AMT1..6",
        "Measures magnitude of statement swings across the window.",
        "Zero for static/inactive accounts; large for lumpy spend or rapid paydown.",
        "Sensitive to one-time refunds or large purchases.",
        "Finite non-negative difference.",
        "Moderate with max_bill_amt; lower with raw levels.",
        True,
        "Retained as a spend/balance volatility measure.",
    ),
    FeatureSpec(
        "all_zero_bill_flag",
        "Bill Amounts",
        "int(all(BILL_AMT1..6 == 0))",
        "BILL_AMT1..6",
        "Phase 03 showed all-zero-bill accounts (n=866) defaulted at 36.61% vs 21.69%.",
        "1 if all six statements equal zero NT$, else 0.",
        "Does not distinguish dormant accounts from unbilled balance timing.",
        "Binary {0, 1}; no division.",
        "Low with raw levels; complements ratio NaN flags.",
        True,
        "Retained to preserve elevated-risk zero-activity cohort explicitly.",
    ),
    FeatureSpec(
        "avg_pay_amt",
        "Previous Payments",
        "mean(PAY_AMT1..PAY_AMT6)",
        "PAY_AMT1..6",
        "Typical monthly cash repaid over the 6-month window.",
        "Higher values indicate stronger regular payment amounts (not adjusted for bill size).",
        "Right-skewed; single lump-sum payoff inflates mean.",
        "Finite non-negative mean; constant denominator 6.",
        "Avoids exact 6x collinearity with total_pay_amt.",
        True,
        "Retained over total_pay_amt to avoid exact linear redundancy.",
    ),
    FeatureSpec(
        "max_pay_amt",
        "Previous Payments",
        "max(PAY_AMT1..PAY_AMT6)",
        "PAY_AMT1..6",
        "Captures largest single repayment made in the window.",
        "Signals capacity for occasional large payoffs.",
        "Heavily right-skewed; does not measure payment regularity.",
        "Finite non-negative row-wise maximum.",
        "Moderate with avg_pay_amt and pay_amt_std.",
        True,
        "Retained with signed-log1p scaling for linear models.",
    ),
    FeatureSpec(
        "pay_amt_std",
        "Previous Payments",
        "std(PAY_AMT1..PAY_AMT6, ddof=1)",
        "PAY_AMT1..6",
        "Quantifies variability/consistency of monthly payment amounts.",
        "0 for identical/all-zero payments; large for irregular lump sums.",
        "Conflates consistent non-payment (all 0) with consistent positive payment.",
        "Finite non-negative; pairs with num_zero_pay_months.",
        "Moderate with max_pay_amt.",
        True,
        "Retained alongside num_zero_pay_months to separate steady payers from all-zero accounts.",
    ),
    FeatureSpec(
        "num_zero_pay_months",
        "Previous Payments",
        "count(PAY_AMT_t == 0) for t in 1..6",
        "PAY_AMT1..6",
        "Phase 03: zero-payment rate doubles in default class (28.44% vs 14.39% in Sep).",
        "Integer 0..6 counting months with zero recorded payment.",
        "A zero payment can occur legitimately after zero prior balance.",
        "Integer 0..6; no division.",
        "Low-moderate with raw PAY_AMT*.",
        True,
        "Retained (high empirical separation in Phase 03).",
    ),
    FeatureSpec(
        "all_zero_pay_flag",
        "Previous Payments",
        "int(all(PAY_AMT1..6 == 0))",
        "PAY_AMT1..6",
        "Phase 03: all-zero-payment cohort (n=1,432) defaulted at 37.99% vs 21.32%.",
        "1 if zero recorded payment in all 6 months, else 0.",
        "Subsumes part of num_zero_pay_months == 6.",
        "Binary {0, 1}; no division.",
        "Moderate with num_zero_pay_months.",
        True,
        "Retained to isolate chronic zero-payment accounts explicitly.",
    ),
    FeatureSpec(
        "num_delayed_months",
        "Repayment Behavior",
        "count(PAY_t >= 1) for t in {0,2,3,4,5,6}",
        "PAY_0, PAY_2..6",
        "Phase 03: default rate rises monotonically 11.71% (0 mo) -> 70.32% (6 mo).",
        "Integer 0..6 counting months with any documented delay.",
        "Treats 1-mo delay identically to 8-mo delay; sensitive to PAY_0 code-1 asymmetry.",
        "Integer 0..6; no division.",
        "Moderate-high with PAY_* and num_severe_delay_months.",
        True,
        "Retained (strongest behavioral summary candidate from Phase 03).",
    ),
    FeatureSpec(
        "num_severe_delay_months",
        "Repayment Behavior",
        "count(PAY_t >= 2) for t in {0,2,3,4,5,6}",
        "PAY_0, PAY_2..6",
        "Phase 03: risk spikes sharply at code >= 2; immune to PAY_0 code-1 asymmetry.",
        "Integer 0..6 counting months with >= 2-month payment delay.",
        "Ignores 1-month delays (handled by num_delayed_months & recent_delay_flag).",
        "Integer 0..6; no division.",
        "Moderate-high with num_delayed_months.",
        True,
        "Retained to isolate severe delinquency free of code-1 reporting asymmetry.",
    ),
    FeatureSpec(
        "max_pay_delay",
        "Repayment Behavior",
        "max(0, max(PAY_0, PAY_2..PAY_6))",
        "PAY_0, PAY_2..6",
        "Captures worst documented delay severity without ordering undocumented -2/-1/0.",
        "0 = no delay >= 1 observed; 1..8 = worst observed months delayed.",
        "Does not distinguish -2, -1, and 0 (retained via PAY_* columns).",
        "Integer 0..8; clipped at 0 intentionally.",
        "Moderate-high with PAY_* and num_delayed_months.",
        True,
        "Retained clipped at 0 so undocumented non-monotonic codes are never treated linearly.",
    ),
    FeatureSpec(
        "recent_delay_flag",
        "Repayment Behavior",
        "int(PAY_0 >= 1)",
        "PAY_0",
        "Sep 2005 is the latest observed status and strongest single indicator (V=0.4229).",
        "1 if most recent month (Sep 2005) shows delay >= 1 month, else 0.",
        "Collapses code 1 (33.95%) and codes 2+ (69.1%+) into one binary flag.",
        "Binary {0, 1}; no division.",
        "Redundant with PAY_0 one-hot for linear models; concise split for trees.",
        True,
        "Retained for tree interpretability and recency focus.",
    ),
    FeatureSpec(
        "utilization_m1",
        "Financial Relationships",
        "BILL_AMT1 / LIMIT_BAL (NaN if LIMIT_BAL <= 0)",
        "BILL_AMT1, LIMIT_BAL",
        "Phase 03 median: 0.4929 (default) vs 0.2675 (non-default); strong separation.",
        "Sep 2005 statement balance as fraction of credit limit (unclipped > 1).",
        "May be < 0 (credit balance) or > 1 (over-limit fees/interest/supplementary cards).",
        "LIMIT_BAL <= 0 -> NaN (obs. min is 10,000); train-only median impute in pipeline.",
        "Moderate with BILL_AMT1 and LIMIT_BAL.",
        True,
        "Retained unclipped so over-limit severity remains intact.",
    ),
    FeatureSpec(
        "avg_utilization",
        "Financial Relationships",
        "avg_bill_amt / LIMIT_BAL (NaN if LIMIT_BAL <= 0)",
        "BILL_AMT1..6, LIMIT_BAL",
        "6-month average credit utilization proxy normalizing balances to account scale.",
        "Average monthly balance relative to granted credit limit.",
        "Smooths sharp recent spikes; negative bills lower average.",
        "LIMIT_BAL <= 0 -> NaN; train-only median impute in pipeline.",
        "Moderate-high with utilization_m1.",
        True,
        "Retained to complement point-in-time Sep utilization.",
    ),
    FeatureSpec(
        "over_limit_months",
        "Financial Relationships",
        "count(BILL_AMT_t > LIMIT_BAL) for t in 1..6",
        "BILL_AMT1..6, LIMIT_BAL",
        "Phase 03: over-limit share rose 2.66%->7.05%; Sep over-limit defaulted at 30.07%.",
        "Integer 0..6 counting months statement balance exceeded LIMIT_BAL.",
        "May reflect fees/interest or supplementary-card accounting nuances.",
        "Integer 0..6; no division.",
        "Low-moderate with utilization features.",
        True,
        "Retained to flag repeated over-limit stress explicitly.",
    ),
    FeatureSpec(
        "negative_bill_months",
        "Financial Relationships",
        "count(BILL_AMT_t < 0) for t in 1..6",
        "BILL_AMT1..6",
        "Captures refunds/overpayments/credit balances (1.97%-2.29% per month).",
        "Integer 0..6 counting months with negative statement balances.",
        "Exact cause (overpayment vs refund) is unobservable in dataset.",
        "Integer 0..6; no division.",
        "Low with other features.",
        True,
        "Retained to preserve credit-adjustment context cleanly.",
    ),
    FeatureSpec(
        "lagged_pay_to_bill_mean",
        "Financial Relationships",
        "nanmean_{t=1..5}(PAY_AMT_t / BILL_AMT_{t+1} where BILL_AMT_{t+1} > 0)",
        "PAY_AMT1..5, BILL_AMT2..6",
        "Phase 03 confirmed lag-1 alignment (Spearman 0.63-0.67); median 0.055 vs 0.088.",
        "Average share of prior month's positive bill repaid next cycle.",
        "Tiny positive bills (e.g., NT$1) produce extreme spikes (max 4,444x in Sep).",
        "BILL_AMT_{t+1} <= 0 excluded; NaN if all 5 <= 0. Train-only median + 99p clip in LR.",
        "Moderate with total_pay_to_bill_ratio.",
        True,
        "Retained with strict denominator guard and train-only clipping in Config A.",
    ),
    FeatureSpec(
        "total_pay_to_bill_ratio",
        "Financial Relationships",
        "sum(PAY_AMT1..6) / sum(BILL_AMT1..6) if sum(BILL_AMT1..6) > 0 else NaN",
        "PAY_AMT1..6, BILL_AMT1..6",
        "Overall 6-month cash repayment coverage relative to total billed amount.",
        "1.0 = total payments matched total positive bills across window.",
        "Undefined/negative when 6-mo sum <= 0 (1,071 rows); extreme if tiny positive sum.",
        "sum <= 0 -> NaN; train-only median impute + train-only 99p upper clip in Config A.",
        "Moderate with lagged_pay_to_bill_mean.",
        True,
        "Retained with strict denominator guard and all_zero_bill_flag companion.",
    ),
    FeatureSpec(
        "bill_amt_mom_change_latest",
        "Trends",
        "BILL_AMT1 - BILL_AMT2",
        "BILL_AMT1, BILL_AMT2",
        "Captures latest month-over-month balance change (Sep minus Aug, NT$).",
        "Positive = balance grew into Sep 2005; negative = balance fell.",
        "Noisy for one-off large purchases or refunds.",
        "Difference avoids /0 entirely; no NaN.",
        "Low with raw BILL_AMT* levels (decorrelates collinear balances!).",
        True,
        "Retained (chronological order Sep - Aug verified).",
    ),
    FeatureSpec(
        "bill_amt_trend_apr_to_sep",
        "Trends",
        "(BILL_AMT1 - BILL_AMT6) / LIMIT_BAL (NaN if LIMIT_BAL <= 0)",
        "BILL_AMT1, BILL_AMT6, LIMIT_BAL",
        "Normalized 6-month balance trajectory (Sep minus Apr per NT$ of credit limit).",
        "Positive = utilization climbed over Apr->Sep; negative = utilization declined.",
        "Endpoint difference ignores mid-window fluctuations.",
        "LIMIT_BAL <= 0 -> NaN; avoids % change /0 explosions.",
        "Low with raw BILL_AMT* levels.",
        True,
        "Retained to capture normalized 6-month debt direction.",
    ),
    FeatureSpec(
        "pay_amt_mom_change_latest",
        "Trends",
        "PAY_AMT1 - PAY_AMT2",
        "PAY_AMT1, PAY_AMT2",
        "Captures latest month-over-month payment change (Sep minus Aug, NT$).",
        "Negative = payment dropped in Sep vs Aug; positive = payment rose.",
        "Irregular lump-sum payoffs create large swings.",
        "Difference avoids /0 entirely; no NaN.",
        "Low with raw PAY_AMT* levels.",
        True,
        "Retained (chronological order Sep - Aug verified).",
    ),
    FeatureSpec(
        "pay_amt_trend_apr_to_sep",
        "Trends",
        "(PAY_AMT1 - PAY_AMT6) / LIMIT_BAL (NaN if LIMIT_BAL <= 0)",
        "PAY_AMT1, PAY_AMT6, LIMIT_BAL",
        "Normalized 6-month payment trajectory (Sep minus Apr per NT$ of credit limit).",
        "Positive = payment increased relative to limit; negative = decreased.",
        "Endpoint difference sensitive to single lump-sum months.",
        "LIMIT_BAL <= 0 -> NaN; avoids % change /0 explosions.",
        "Low with raw PAY_AMT* levels.",
        True,
        "Retained to capture payment trajectory without zero-denominator risk.",
    ),
    # Explicitly rejected candidates (documented for transparency)
    FeatureSpec(
        "total_bill_amt",
        "Bill Amounts",
        "sum(BILL_AMT1..BILL_AMT6)",
        "BILL_AMT1..6",
        "6-month cumulative bill exposure.",
        "Sum of six monthly statements.",
        "Exact 6x linear multiple of avg_bill_amt.",
        "No division.",
        "Exact collinearity (r = 1.0) with avg_bill_amt.",
        False,
        "Rejected: exact linear duplicate of avg_bill_amt (retained avg_bill_amt instead).",
    ),
    FeatureSpec(
        "total_pay_amt",
        "Previous Payments",
        "sum(PAY_AMT1..PAY_AMT6)",
        "PAY_AMT1..6",
        "6-month cumulative payments.",
        "Sum of six monthly payments.",
        "Exact 6x linear multiple of avg_pay_amt.",
        "No division.",
        "Exact collinearity (r = 1.0) with avg_pay_amt.",
        False,
        "Rejected: exact linear duplicate of avg_pay_amt (retained avg_pay_amt instead).",
    ),
    FeatureSpec(
        "avg_pay_status",
        "Repayment Behavior",
        "mean(PAY_0, PAY_2..PAY_6)",
        "PAY_0, PAY_2..6",
        "Compact average status code.",
        "Numeric mean of six integer repayment codes.",
        "Invalid linear spacing across undocumented -2, 0 and official -1 (non-monotonic risk!).",
        "No division by variable denominator.",
        "High with num_delayed_months and max_pay_delay.",
        False,
        "Rejected: Phase 03 proved non-monotonic risk across -2 (13.2%), -1 (16.8%), 0 (12.8%).",
    ),
)


def build_feature_classification_table(df: pd.DataFrame) -> pd.DataFrame:
    """Classify every source column plus engineered and rejected features."""
    rows: list[dict[str, Any]] = []
    for col in df.columns:
        dtype_str = str(df[col].dtype)
        raw_name = SEMANTIC_TO_RAW_COLUMNS.get(col, col)
        if col == IDENTIFIER_COLUMN:
            category = "Identifier"
            included = False
            transform = "Excluded from all modeling & fairness calculations"
            reason = "Unique row key; zero predictive validity and risk of memorization."
        elif col == TARGET_COLUMN:
            category = "Target"
            included = False
            transform = "Separated into y_{train,validation,test} (1=default, 0=no default)"
            reason = "Prediction target (positive class = 1)."
        elif col in FAIRNESS_AUDIT_COLUMNS:
            category = "Demographic Fairness Attribute"
            included = False
            transform = "Preserved separately in fairness_{train,validation,test}.csv"
            reason = "Excluded from primary model per architecture; retained for bias auditing."
        elif col in PAY_STATUS_COLUMNS:
            category = "Primary Predictive Feature"
            included = True
            transform = (
                "LR: most_frequent impute + OneHotEncoder(ignore) | "
                "Tree: most_frequent impute + ordinal int"
            )
            reason = "Non-monotonic repayment history; strongest empirical association in EDA."
        elif col in PRIMARY_FEATURE_COLUMNS:
            category = "Primary Predictive Feature"
            included = True
            if col == "LIMIT_BAL":
                transform = "LR: median impute + StandardScaler | Tree: median impute"
            else:
                transform = (
                    "LR: median impute + signed_log1p + StandardScaler | Tree: median impute"
                )
            reason = "Approved financial predictor from UCI schema."
        else:
            category = "Unknown"
            included = False
            transform = "Flagged (not silently dropped)"
            reason = "Unrecognized column outside approved schema."

        rows.append(
            {
                "feature_name": col,
                "original_raw_name": raw_name,
                "feature_category": category,
                "data_type": dtype_str,
                "source_column": raw_name,
                "included_in_model": included,
                "transformation_applied": transform,
                "reason_for_inclusion_or_exclusion": reason,
            }
        )

    for spec in FEATURE_ENGINEERING_SPECS:
        if not spec.retained:
            continue
        if spec.name in CLIPPED_RATIO_COLUMNS:
            transform = (
                "LR: median impute + train-only [0, q99] clip + StandardScaler | "
                "Tree: median impute"
            )
        elif spec.name in SKEWED_MONETARY_COLUMNS:
            transform = "LR: median impute + signed_log1p + StandardScaler | Tree: median impute"
        else:
            transform = "LR: median impute + StandardScaler | Tree: median impute"
        rows.append(
            {
                "feature_name": spec.name,
                "original_raw_name": "engineered",
                "feature_category": "Engineered Feature",
                "data_type": "float64" if spec.name in GUARDED_RATIO_COLUMNS else "int64/float64",
                "source_column": spec.source_columns,
                "included_in_model": True,
                "transformation_applied": transform,
                "reason_for_inclusion_or_exclusion": spec.decision_reason,
            }
        )

    return pd.DataFrame(rows)


def build_processed_feature_dictionary() -> pd.DataFrame:
    """Document every single output feature in X_{train,validation,test}.csv (43 columns)."""
    rows: list[dict[str, Any]] = []
    spec_map = {s.name: s for s in FEATURE_ENGINEERING_SPECS if s.retained}

    for col in PRIMARY_FEATURE_COLUMNS:
        if col in PAY_STATUS_COLUMNS:
            lr_pipe = "SimpleImputer(most_frequent) -> OneHotEncoder(handle_unknown='ignore')"
            tree_pipe = "SimpleImputer(most_frequent) (ordinal int)"
            origin = "Raw primary feature (Repayment Status)"
        elif col == "LIMIT_BAL":
            lr_pipe = "SimpleImputer(median) -> StandardScaler"
            tree_pipe = "SimpleImputer(median)"
            origin = "Raw primary feature (Credit Limit)"
        else:
            lr_pipe = "SimpleImputer(median) -> SignedLog1pTransformer -> StandardScaler"
            tree_pipe = "SimpleImputer(median)"
            origin = "Raw primary feature (Monetary Bill/Payment)"
        rows.append(
            {
                "output_feature": col,
                "origin": origin,
                "source_columns": col,
                "formula_or_definition": (
                    f"Unmodified validated column (raw: {SEMANTIC_TO_RAW_COLUMNS[col]})"
                ),
                "nan_possible_before_imputer": False,
                "logreg_pipeline_transform": lr_pipe,
                "tree_pipeline_transform": tree_pipe,
            }
        )

    for col in ENGINEERED_FEATURE_COLUMNS:
        spec = spec_map[col]
        if col in CLIPPED_RATIO_COLUMNS:
            lr_pipe = "SimpleImputer(median) -> TrainQuantileClipper(0.0, q99) -> StandardScaler"
            tree_pipe = "SimpleImputer(median)"
        elif col in SKEWED_MONETARY_COLUMNS:
            lr_pipe = "SimpleImputer(median) -> SignedLog1pTransformer -> StandardScaler"
            tree_pipe = "SimpleImputer(median)"
        else:
            lr_pipe = "SimpleImputer(median) -> StandardScaler"
            tree_pipe = "SimpleImputer(median)"
        rows.append(
            {
                "output_feature": col,
                "origin": f"Engineered ({spec.group})",
                "source_columns": spec.source_columns,
                "formula_or_definition": spec.formula,
                "nan_possible_before_imputer": col in GUARDED_RATIO_COLUMNS,
                "logreg_pipeline_transform": lr_pipe,
                "tree_pipeline_transform": tree_pipe,
            }
        )

    return pd.DataFrame(rows)
