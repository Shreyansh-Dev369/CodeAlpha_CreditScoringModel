"""Reusable schema, integrity, and data-quality validation for credit scoring data."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_integer_dtype, is_numeric_dtype, is_string_dtype

from src.config import (
    AGE_EXPECTED_MAX,
    AGE_EXPECTED_MIN,
    AGE_HARD_MAX,
    AGE_HARD_MIN,
    BILL_AMOUNT_COLUMNS,
    EDUCATION_DOCUMENTED_CODES,
    FAIRNESS_AUDIT_COLUMNS,
    IDENTIFIER_COLUMN,
    MARRIAGE_DOCUMENTED_CODES,
    PAY_ALLOWED_CODES,
    PAY_AMOUNT_COLUMNS,
    PAY_OFFICIAL_CODES,
    PAY_STATUS_COLUMNS,
    PAY_UNDOCUMENTED_KNOWN_CODES,
    PRIMARY_FEATURE_COLUMNS,
    RAW_COLUMNS,
    RAW_TO_SEMANTIC_COLUMNS,
    SEMANTIC_COLUMNS,
    SEX_DOCUMENTED_CODES,
    TARGET_COLUMN,
    VALID_TARGET_VALUES,
)

Severity = Literal["error", "warning"]

_SENTINEL_STRINGS = frozenset({"", "?", "na", "n/a", "nan", "null", "none"})


@dataclass(frozen=True)
class ValidationIssue:
    """A single structured validation error or warning."""

    check: str
    severity: Severity
    message: str
    column: str | None = None
    count: int | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ValidationReport:
    """Structured result returned by ``validate_dataset``."""

    issues: tuple[ValidationIssue, ...]
    summary: dict[str, Any]

    @property
    def error_count(self) -> int:
        return sum(1 for issue in self.issues if issue.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for issue in self.issues if issue.severity == "warning")

    @property
    def is_valid(self) -> bool:
        return self.error_count == 0

    def errors(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    def warnings(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "warning"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "summary": self.summary,
            "issues": [issue.to_dict() for issue in self.issues],
        }


@dataclass(frozen=True)
class FeatureGroups:
    """Explicit separation of identifier, primary features, audit attributes, and target."""

    primary_features: pd.DataFrame
    fairness_audit: pd.DataFrame
    identifiers: pd.Series
    target: pd.Series


def normalize_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Return a copy mapped to semantic headers when raw UCI headers are provided."""
    cols = set(df.columns)
    if cols == set(RAW_COLUMNS):
        return df.rename(columns=RAW_TO_SEMANTIC_COLUMNS).copy(), "raw_uci_csv"
    if cols == set(SEMANTIC_COLUMNS):
        return df.copy(), "semantic"
    return df.copy(), "unknown"


def _is_whole_number_numeric(series: pd.Series) -> bool:
    non_null = series.dropna()
    if non_null.empty:
        return True
    arr = non_null.to_numpy(dtype=float, na_value=np.nan)
    return bool(np.all(np.isfinite(arr)) and np.all(np.floor(arr) == arr))


def _check_categorical_codes(
    df: pd.DataFrame,
    column: str,
    documented_codes: frozenset[int],
    issues: list[ValidationIssue],
    *,
    hard_allowed_codes: frozenset[int] | None = None,
    undocumented_known_codes: frozenset[int] | None = None,
) -> None:
    if column not in df.columns or not is_numeric_dtype(df[column]) or is_bool_dtype(df[column]):
        return

    non_null = df[column].dropna()
    if non_null.empty:
        return

    vc = non_null.value_counts().sort_index()
    observed = {
        int(k): int(v) for k, v in vc.items() if np.isfinite(float(k)) and float(k).is_integer()
    }

    if hard_allowed_codes is not None:
        invalid = {k: v for k, v in observed.items() if k not in hard_allowed_codes}
        if invalid:
            issues.append(
                ValidationIssue(
                    check="unexpected_category",
                    severity="error",
                    column=column,
                    count=sum(invalid.values()),
                    message=(
                        f"Column '{column}' contains out-of-domain codes {sorted(invalid.keys())}."
                    ),
                    details={"code_counts": invalid},
                )
            )
        if undocumented_known_codes:
            undoc = {k: v for k, v in observed.items() if k in undocumented_known_codes}
            if undoc:
                issues.append(
                    ValidationIssue(
                        check="undocumented_category",
                        severity="warning",
                        column=column,
                        count=sum(undoc.values()),
                        message=(
                            f"Column '{column}' contains codes {sorted(undoc.keys())} omitted "
                            "from UCI's brief variable_info text."
                        ),
                        details={"code_counts": undoc},
                    )
                )
        return

    unexpected = {k: v for k, v in observed.items() if k not in documented_codes}
    if unexpected:
        issues.append(
            ValidationIssue(
                check="unexpected_category",
                severity="warning",
                column=column,
                count=sum(unexpected.values()),
                message=(
                    f"Column '{column}' contains undocumented codes {sorted(unexpected.keys())} "
                    f"outside documented {sorted(documented_codes)}."
                ),
                details={"code_counts": unexpected},
            )
        )


def validate_dataset(df: pd.DataFrame) -> ValidationReport:
    """Validate schema, types, target, IDs, duplicates, nulls, categories, and ranges.

    Supports both official UCI raw CSV headers (``ID, X1..X23, Y``) and normalized
    semantic headers. Never modifies ``df`` in place.
    """
    issues: list[ValidationIssue] = []

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}")

    row_count, col_count = df.shape
    summary: dict[str, Any] = {
        "row_count": int(row_count),
        "column_count": int(col_count),
        "detected_schema": "unknown",
        "missing_value_total": 0,
        "missing_by_column": {},
        "exact_duplicate_rows": 0,
        "duplicate_ids": 0,
        "feature_target_duplicate_rows_excl_id": 0,
        "target_distribution": {},
    }

    if row_count == 0:
        issues.append(
            ValidationIssue(
                check="empty_dataset",
                severity="error",
                message="Dataset contains zero rows.",
                count=0,
            )
        )
        return ValidationReport(issues=tuple(issues), summary=summary)

    # Check schema before renaming so raw vs. semantic mismatches are reported accurately.
    work_df, schema_kind = normalize_columns(df)
    summary["detected_schema"] = schema_kind

    if schema_kind == "unknown":
        expected_set = set(SEMANTIC_COLUMNS)
        raw_set = set(RAW_COLUMNS)
        actual_set = set(df.columns)
        # Compare against whichever schema overlaps more closely.
        if len(actual_set & raw_set) > len(actual_set & expected_set):
            missing_cols = sorted(raw_set - actual_set)
            extra_cols = sorted(actual_set - raw_set)
            work_df = df.rename(
                columns={k: v for k, v in RAW_TO_SEMANTIC_COLUMNS.items() if k in df.columns}
            ).copy()
        else:
            missing_cols = sorted(expected_set - actual_set)
            extra_cols = sorted(actual_set - expected_set)
            work_df = df.copy()

        if missing_cols:
            issues.append(
                ValidationIssue(
                    check="required_columns",
                    severity="error",
                    count=len(missing_cols),
                    message=f"Missing required columns: {missing_cols}.",
                    details={"missing_columns": missing_cols},
                )
            )
        if extra_cols:
            issues.append(
                ValidationIssue(
                    check="extra_columns",
                    severity="warning",
                    count=len(extra_cols),
                    message=f"Unexpected extra columns present: {extra_cols}.",
                    details={"extra_columns": extra_cols},
                )
            )

    # Missing values & sentinel strings
    missing_by_col: dict[str, dict[str, int | float]] = {}
    total_missing = 0
    for col in work_df.columns:
        null_count = int(work_df[col].isna().sum())
        total_missing += null_count
        if null_count > 0:
            pct = round((null_count / row_count) * 100.0, 4)
            missing_by_col[col] = {"count": null_count, "percent": pct}
            severity: Severity = "error" if col in {IDENTIFIER_COLUMN, TARGET_COLUMN} else "warning"
            issues.append(
                ValidationIssue(
                    check="missing_values",
                    severity=severity,
                    column=col,
                    count=null_count,
                    message=f"Column '{col}' has {null_count} missing values ({pct:.4f}%).",
                    details={"percent": pct},
                )
            )

        if is_string_dtype(work_df[col]) or work_df[col].dtype == object:
            non_null_str = work_df[col].dropna().astype(str).str.strip().str.lower()
            sentinel_count = int(non_null_str.isin(_SENTINEL_STRINGS).sum())
            if sentinel_count > 0:
                issues.append(
                    ValidationIssue(
                        check="sentinel_missing_strings",
                        severity="warning",
                        column=col,
                        count=sentinel_count,
                        message=(
                            f"Column '{col}' contains {sentinel_count} string sentinel values "
                            "(e.g., '', '?', 'NA', 'null')."
                        ),
                    )
                )

    summary["missing_value_total"] = total_missing
    summary["missing_by_column"] = missing_by_col

    # Data types: all expected columns in this dataset are integer-valued numeric fields.
    for col in SEMANTIC_COLUMNS:
        if col not in work_df.columns:
            continue
        series = work_df[col]
        if is_bool_dtype(series) or not is_numeric_dtype(series):
            issues.append(
                ValidationIssue(
                    check="data_type",
                    severity="error",
                    column=col,
                    message=(
                        f"Column '{col}' must be numeric/integer, found dtype '{series.dtype}'."
                    ),
                    details={"dtype": str(series.dtype)},
                )
            )
            continue

        if not is_integer_dtype(series):
            if _is_whole_number_numeric(series):
                issues.append(
                    ValidationIssue(
                        check="data_type",
                        severity="warning",
                        column=col,
                        message=(
                            f"Column '{col}' has non-integer numeric dtype '{series.dtype}' "
                            "(likely caused by nulls or float parsing); values are whole numbers."
                        ),
                        details={"dtype": str(series.dtype)},
                    )
                )
            else:
                issues.append(
                    ValidationIssue(
                        check="data_type",
                        severity="error",
                        column=col,
                        message=(
                            f"Column '{col}' contains non-integer or non-finite values "
                            f"(dtype '{series.dtype}')."
                        ),
                        details={"dtype": str(series.dtype)},
                    )
                )

    # Duplicate checks
    exact_dups = int(work_df.duplicated().sum())
    summary["exact_duplicate_rows"] = exact_dups
    if exact_dups > 0:
        issues.append(
            ValidationIssue(
                check="exact_duplicates",
                severity="warning",
                count=exact_dups,
                message=f"Detected {exact_dups} fully duplicated rows (including ID).",
            )
        )

    if IDENTIFIER_COLUMN in work_df.columns:
        dup_ids = int(work_df[IDENTIFIER_COLUMN].duplicated().sum())
        summary["duplicate_ids"] = dup_ids
        if dup_ids > 0:
            issues.append(
                ValidationIssue(
                    check="duplicate_ids",
                    severity="error",
                    column=IDENTIFIER_COLUMN,
                    count=dup_ids,
                    message=f"Identifier column '{IDENTIFIER_COLUMN}' has {dup_ids} duplicate IDs.",
                )
            )
        id_s = work_df[IDENTIFIER_COLUMN].dropna()
        if is_numeric_dtype(id_s) and not is_bool_dtype(id_s):
            non_pos = int((id_s <= 0).sum())
            if non_pos > 0:
                issues.append(
                    ValidationIssue(
                        check="invalid_identifier",
                        severity="error",
                        column=IDENTIFIER_COLUMN,
                        count=non_pos,
                        message=(
                            f"Identifier '{IDENTIFIER_COLUMN}' has {non_pos} non-positive values."
                        ),
                    )
                )

    non_id_cols = [c for c in SEMANTIC_COLUMNS if c != IDENTIFIER_COLUMN and c in work_df.columns]
    if non_id_cols:
        ft_dups = int(work_df.duplicated(subset=non_id_cols).sum())
        summary["feature_target_duplicate_rows_excl_id"] = ft_dups
        if ft_dups > 0:
            issues.append(
                ValidationIssue(
                    check="duplicate_feature_target_excl_id",
                    severity="warning",
                    count=ft_dups,
                    message=(
                        f"Detected {ft_dups} duplicate rows when excluding '{IDENTIFIER_COLUMN}' "
                        "(do not drop automatically before inspecting inactive accounts)."
                    ),
                )
            )

    # Target integrity
    if TARGET_COLUMN in work_df.columns:
        t_series = work_df[TARGET_COLUMN].dropna()
        if is_numeric_dtype(t_series) and not is_bool_dtype(t_series):
            unique_vals = set()
            invalid_target_rows = 0
            for val in t_series:
                fval = float(val)
                if (
                    not np.isfinite(fval)
                    or not fval.is_integer()
                    or int(fval) not in VALID_TARGET_VALUES
                ):
                    invalid_target_rows += 1
                else:
                    unique_vals.add(int(fval))

            if invalid_target_rows > 0:
                observed_bad = sorted(
                    {
                        str(v)
                        for v in t_series.unique()
                        if not (
                            np.isfinite(float(v))
                            and float(v).is_integer()
                            and int(v) in VALID_TARGET_VALUES
                        )
                    }
                )
                issues.append(
                    ValidationIssue(
                        check="target_encoding",
                        severity="error",
                        column=TARGET_COLUMN,
                        count=invalid_target_rows,
                        message=(
                            f"Target '{TARGET_COLUMN}' contains {invalid_target_rows} invalid "
                            f"values outside {{0, 1}}: {observed_bad}."
                        ),
                        details={"invalid_values": observed_bad},
                    )
                )
            else:
                vc = t_series.astype(int).value_counts().sort_index()
                summary["target_distribution"] = {int(k): int(v) for k, v in vc.items()}
                if len(unique_vals) < 2:
                    issues.append(
                        ValidationIssue(
                            check="target_single_class",
                            severity="error",
                            column=TARGET_COLUMN,
                            message=(
                                f"Target '{TARGET_COLUMN}' contains only class "
                                f"{sorted(unique_vals)}; binary classification requires 0 and 1."
                            ),
                        )
                    )

    # Categorical code checks
    _check_categorical_codes(work_df, "SEX", SEX_DOCUMENTED_CODES, issues)
    _check_categorical_codes(work_df, "EDUCATION", EDUCATION_DOCUMENTED_CODES, issues)
    _check_categorical_codes(work_df, "MARRIAGE", MARRIAGE_DOCUMENTED_CODES, issues)
    for pay_col in PAY_STATUS_COLUMNS:
        _check_categorical_codes(
            work_df,
            pay_col,
            PAY_OFFICIAL_CODES,
            issues,
            hard_allowed_codes=PAY_ALLOWED_CODES,
            undocumented_known_codes=PAY_UNDOCUMENTED_KNOWN_CODES,
        )

    # Numeric range checks
    if (
        "LIMIT_BAL" in work_df.columns
        and is_numeric_dtype(work_df["LIMIT_BAL"])
        and not is_bool_dtype(work_df["LIMIT_BAL"])
    ):
        bad_limit = int((work_df["LIMIT_BAL"].dropna() <= 0).sum())
        if bad_limit > 0:
            issues.append(
                ValidationIssue(
                    check="invalid_credit_limit",
                    severity="error",
                    column="LIMIT_BAL",
                    count=bad_limit,
                    message=f"'LIMIT_BAL' contains {bad_limit} zero or negative values.",
                )
            )

    if (
        "AGE" in work_df.columns
        and is_numeric_dtype(work_df["AGE"])
        and not is_bool_dtype(work_df["AGE"])
    ):
        age_s = work_df["AGE"].dropna()
        impossible = int(((age_s < AGE_HARD_MIN) | (age_s > AGE_HARD_MAX)).sum())
        if impossible > 0:
            issues.append(
                ValidationIssue(
                    check="impossible_age",
                    severity="error",
                    column="AGE",
                    count=impossible,
                    message=(
                        f"'AGE' contains {impossible} impossible values outside "
                        f"[{AGE_HARD_MIN}, {AGE_HARD_MAX}]."
                    ),
                )
            )
        unusual = int(
            (
                ((age_s >= AGE_HARD_MIN) & (age_s < AGE_EXPECTED_MIN))
                | ((age_s > AGE_EXPECTED_MAX) & (age_s <= AGE_HARD_MAX))
            ).sum()
        )
        if unusual > 0:
            issues.append(
                ValidationIssue(
                    check="unusual_age",
                    severity="warning",
                    column="AGE",
                    count=unusual,
                    message=(
                        f"'AGE' contains {unusual} unusual values outside "
                        f"[{AGE_EXPECTED_MIN}, {AGE_EXPECTED_MAX}]."
                    ),
                )
            )

    for bill_col in BILL_AMOUNT_COLUMNS:
        if (
            bill_col in work_df.columns
            and is_numeric_dtype(work_df[bill_col])
            and not is_bool_dtype(work_df[bill_col])
        ):
            neg_bills = int((work_df[bill_col].dropna() < 0).sum())
            if neg_bills > 0:
                issues.append(
                    ValidationIssue(
                        check="negative_bill_amount",
                        severity="warning",
                        column=bill_col,
                        count=neg_bills,
                        message=(
                            f"'{bill_col}' has {neg_bills} negative entries "
                            "(possible credit balance, refund, or overpayment; not deleted)."
                        ),
                    )
                )
            if (
                "LIMIT_BAL" in work_df.columns
                and is_numeric_dtype(work_df["LIMIT_BAL"])
                and not is_bool_dtype(work_df["LIMIT_BAL"])
            ):
                valid_pair = work_df[[bill_col, "LIMIT_BAL"]].dropna()
                over_limit = int((valid_pair[bill_col] > valid_pair["LIMIT_BAL"]).sum())
                if over_limit > 0:
                    issues.append(
                        ValidationIssue(
                            check="over_limit_bill",
                            severity="warning",
                            column=bill_col,
                            count=over_limit,
                            message=(
                                f"'{bill_col}' exceeds 'LIMIT_BAL' in {over_limit} rows "
                                "(possible fees, interest, or supplementary balance nuance)."
                            ),
                        )
                    )

    for pay_amt_col in PAY_AMOUNT_COLUMNS:
        if (
            pay_amt_col in work_df.columns
            and is_numeric_dtype(work_df[pay_amt_col])
            and not is_bool_dtype(work_df[pay_amt_col])
        ):
            neg_pay = int((work_df[pay_amt_col].dropna() < 0).sum())
            if neg_pay > 0:
                issues.append(
                    ValidationIssue(
                        check="negative_payment_amount",
                        severity="error",
                        column=pay_amt_col,
                        count=neg_pay,
                        message=f"'{pay_amt_col}' contains {neg_pay} negative payment amounts.",
                    )
                )

    return ValidationReport(issues=tuple(issues), summary=summary)


def split_feature_groups(df: pd.DataFrame) -> FeatureGroups:
    """Separate ID, primary financial features, fairness-audit demographics, and target.

    Raises ValueError if required columns are missing or group boundaries are violated.
    """
    work_df, schema_kind = normalize_columns(df)
    if schema_kind == "unknown":
        missing = sorted(set(SEMANTIC_COLUMNS) - set(work_df.columns))
        raise ValueError(f"Cannot separate feature groups; missing columns: {missing}")

    primary = work_df.loc[:, list(PRIMARY_FEATURE_COLUMNS)].copy()
    audit = work_df.loc[:, list(FAIRNESS_AUDIT_COLUMNS)].copy()
    identifiers = work_df[IDENTIFIER_COLUMN].copy()
    target = work_df[TARGET_COLUMN].copy()

    forbidden = {IDENTIFIER_COLUMN, TARGET_COLUMN, *FAIRNESS_AUDIT_COLUMNS}
    leak = set(primary.columns) & forbidden
    if leak:
        raise AssertionError(f"Forbidden columns leaked into primary features: {sorted(leak)}")

    return FeatureGroups(
        primary_features=primary,
        fairness_audit=audit,
        identifiers=identifiers,
        target=target,
    )
