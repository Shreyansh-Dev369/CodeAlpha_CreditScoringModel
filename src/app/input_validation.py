"""Strict, zero-clipping input validation for the 19 primary financial features."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from src.app.config import (
    BILL_AMT_OBS_MAX,
    BILL_AMT_OBS_MIN,
    LIMIT_BAL_OBS_MAX,
    LIMIT_BAL_OBS_MIN,
    PAY_AMT_OBS_MAX,
)
from src.config import (
    BILL_AMOUNT_COLUMNS,
    PAY_ALLOWED_CODES,
    PAY_AMOUNT_COLUMNS,
    PAY_STATUS_COLUMNS,
    PRIMARY_FEATURE_COLUMNS,
)
from src.features.feature_definitions import FORBIDDEN_MODEL_COLUMNS


@dataclass(frozen=True)
class ValidationResult:
    """Structured outcome returned by raw input validation."""

    is_valid: bool
    cleaned_inputs: dict[str, float | int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    return bool(isinstance(value, float) and math.isnan(value))


def _parse_finite_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, str):
        try:
            fval = float(value.replace(",", "").strip())
        except ValueError:
            return None
        return fval if math.isfinite(fval) else None
    return None


def validate_raw_inputs(raw_inputs: Any) -> ValidationResult:
    """Validate all 19 raw financial inputs without silently clipping invalid values.

    Rejects:
    - Non-mapping input payloads.
    - Forbidden non-predictive columns (ID, target, demographics).
    - Unexpected extra columns.
    - Missing required fields, booleans, strings that fail parsing, NaN/inf.
    - Non-integer or unsupported repayment status codes outside {-2, -1, 0, 1..9}.
    - Credit limit <= 0.
    - Negative previous payment amounts.

    Emits non-blocking warnings for:
    - Values outside the observed UCI 350 training envelope (OOD caution).
    - Zero total bills across all 6 months (denominator-guarded ratio imputation notice).
    - Bill exceeding credit limit (valid in UCI 350, noted for interpretation).
    """
    if not isinstance(raw_inputs, dict):
        return ValidationResult(
            is_valid=False, errors=["Input payload must be a mapping of field names to values."]
        )

    errors: list[str] = []
    warnings: list[str] = []
    cleaned: dict[str, float | int] = {}

    keys = set(raw_inputs.keys())
    forbidden = sorted(keys & set(FORBIDDEN_MODEL_COLUMNS))
    if forbidden:
        errors.append(
            f"Demographic/ID/target fields are excluded from the model and cannot be submitted: "
            f"{', '.join(forbidden)}."
        )

    missing_keys = [k for k in PRIMARY_FEATURE_COLUMNS if k not in keys]
    if missing_keys:
        errors.append(f"Missing required financial fields: {', '.join(missing_keys)}.")

    extra_keys = sorted(keys - set(PRIMARY_FEATURE_COLUMNS) - set(FORBIDDEN_MODEL_COLUMNS))
    if extra_keys:
        errors.append(f"Unsupported extra fields provided: {', '.join(extra_keys)}.")

    # 1. LIMIT_BAL
    if "LIMIT_BAL" in raw_inputs:
        val = raw_inputs["LIMIT_BAL"]
        if _is_missing(val):
            errors.append("LIMIT_BAL is required. Enter a positive credit limit in NT$.")
        else:
            fval = _parse_finite_float(val)
            if fval is None:
                errors.append("LIMIT_BAL must be a finite numeric value in NT$.")
            elif fval <= 0.0:
                errors.append("LIMIT_BAL must be strictly greater than 0 NT$.")
            else:
                cleaned["LIMIT_BAL"] = fval
                if fval < LIMIT_BAL_OBS_MIN or fval > LIMIT_BAL_OBS_MAX:
                    warnings.append(
                        f"LIMIT_BAL (NT${fval:,.0f}) is outside the observed UCI 350 range "
                        f"(NT${LIMIT_BAL_OBS_MIN:,.0f}–NT${LIMIT_BAL_OBS_MAX:,.0f}); "
                        "prediction extrapolates beyond historical data."
                    )

    # 2. Repayment status codes (PAY_0, PAY_2..PAY_6)
    for col in PAY_STATUS_COLUMNS:
        if col not in raw_inputs:
            continue
        val = raw_inputs[col]
        if _is_missing(val):
            errors.append(f"{col} is required. Select a repayment status code between -2 and 9.")
            continue
        fval = _parse_finite_float(val)
        if fval is None or not fval.is_integer():
            errors.append(f"{col} must be an integer code from -2 to 9.")
            continue
        icode = int(fval)
        if icode not in PAY_ALLOWED_CODES:
            errors.append(
                f"{col} value {icode} is unsupported. Choose a documented code in "
                f"{sorted(PAY_ALLOWED_CODES)}."
            )
            continue
        cleaned[col] = icode

    # 3. Bill amounts (negatives permitted: credit balances / refunds exist in UCI 350)
    for col in BILL_AMOUNT_COLUMNS:
        if col not in raw_inputs:
            continue
        val = raw_inputs[col]
        if _is_missing(val):
            errors.append(f"{col} is required. Enter 0 if no bill was issued.")
            continue
        fval = _parse_finite_float(val)
        if fval is None:
            errors.append(f"{col} must be a finite numeric amount in NT$.")
            continue
        cleaned[col] = fval
        if fval < BILL_AMT_OBS_MIN or fval > BILL_AMT_OBS_MAX:
            warnings.append(
                f"{col} (NT${fval:,.0f}) lies outside the observed UCI 350 range "
                f"(NT${BILL_AMT_OBS_MIN:,.0f} to NT${BILL_AMT_OBS_MAX:,.0f})."
            )

    # 4. Previous payment amounts (must be >= 0)
    for col in PAY_AMOUNT_COLUMNS:
        if col not in raw_inputs:
            continue
        val = raw_inputs[col]
        if _is_missing(val):
            errors.append(f"{col} is required. Enter 0 if no payment was made.")
            continue
        fval = _parse_finite_float(val)
        if fval is None:
            errors.append(f"{col} must be a finite numeric amount in NT$.")
            continue
        if fval < 0.0:
            errors.append(
                f"{col} cannot be negative (received {fval:,.0f}). "
                "Enter a payment amount of 0 or greater."
            )
            continue
        cleaned[col] = fval
        if fval > PAY_AMT_OBS_MAX:
            warnings.append(
                f"{col} (NT${fval:,.0f}) exceeds the observed UCI 350 maximum "
                f"(NT${PAY_AMT_OBS_MAX:,.0f})."
            )

    # Cross-field informational warnings (only when relevant inputs parsed cleanly)
    if not errors:
        bills = [float(cleaned[c]) for c in BILL_AMOUNT_COLUMNS]
        pays = [float(cleaned[c]) for c in PAY_AMOUNT_COLUMNS]
        limit_bal = float(cleaned["LIMIT_BAL"])

        if sum(bills) <= 0.0:
            warnings.append(
                "Total billed amount across the 6 months is <= 0 NT$; pay-to-bill ratio "
                "features are guarded as NaN and handled by the pipeline's training median imputer."
            )
        if any(b > limit_bal for b in bills):
            warnings.append(
                "At least one monthly bill exceeds LIMIT_BAL (valid over-limit condition "
                "observed in UCI 350 records)."
            )
        if int(cleaned["PAY_0"]) >= 2 and float(cleaned["BILL_AMT1"]) == 0.0:
            warnings.append(
                "PAY_0 indicates >= 2 months delay while BILL_AMT1 is 0 NT$; confirm inputs "
                "match the intended scenario."
            )
        if all(p == 0.0 for p in pays) and all(b == 0.0 for b in bills):
            warnings.append(
                "All 6 bills and payments are 0 NT$ (inactive/dormant profile); interpret "
                "risk estimates carefully."
            )

    return ValidationResult(
        is_valid=len(errors) == 0,
        cleaned_inputs=cleaned if not errors else {},
        errors=errors,
        warnings=warnings,
    )
