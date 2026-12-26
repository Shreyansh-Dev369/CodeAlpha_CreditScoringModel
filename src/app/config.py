"""Application configuration, artifact paths, and verified UCI 350 input metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config import (
    DATASET_DOI_URL,
    DATASET_LICENSE,
    DATASET_OFFICIAL_PAGE_URL,
    PROJECT_ROOT,
)

APP_TITLE: str = "Credit Default Risk Explorer"
APP_SUBTITLE: str = "Educational ML Demonstration — CodeAlpha Credit Scoring Model"

FINAL_MODEL_DIR: Path = PROJECT_ROOT / "models" / "final"
MODEL_CARD_PATH: Path = PROJECT_ROOT / "reports" / "model_card.md"
RESPONSIBLE_AI_PATH: Path = (
    PROJECT_ROOT / "reports" / "responsible_ai" / "responsible_ai_assessment.md"
)
RESPONSIBLE_USE_PATH: Path = (
    PROJECT_ROOT / "reports" / "responsible_ai" / "responsible_use_guide.md"
)
FEATURE_IMPORTANCE_PATH: Path = (
    PROJECT_ROOT / "artifacts" / "explainability" / "feature_importance.csv"
)
GROUPED_IMPORTANCE_PATH: Path = (
    PROJECT_ROOT / "artifacts" / "explainability" / "grouped_feature_importance.csv"
)
SAABAS_VALIDATION_PATH: Path = (
    PROJECT_ROOT / "artifacts" / "explainability" / "explanation_outputs" / "saabas_validation.json"
)
FAIRNESS_METRICS_PATH: Path = PROJECT_ROOT / "reports" / "fairness" / "fairness_metrics.csv"
FAIRNESS_DISPARITY_PATH: Path = (
    PROJECT_ROOT / "reports" / "fairness" / "fairness_disparity_summary.csv"
)
PHASE_07_METRICS_PATH: Path = (
    PROJECT_ROOT / "reports" / "metrics" / "phase_07_final_test_metrics.json"
)
PHASE_07_THRESHOLD_CFG_PATH: Path = FINAL_MODEL_DIR / "final_threshold_config.json"

EXPLAINABILITY_VIS_DIR: Path = PROJECT_ROOT / "visualizations" / "explainability"
FAIRNESS_VIS_DIR: Path = PROJECT_ROOT / "visualizations" / "fairness"
PHASE_07_VIS_DIR: Path = PROJECT_ROOT / "reports" / "figures" / "phase_07"

DATASET_METADATA: dict[str, str] = {
    "name": "UCI Default of Credit Card Clients (ID: 350)",
    "url": DATASET_OFFICIAL_PAGE_URL,
    "doi_url": DATASET_DOI_URL,
    "license": DATASET_LICENSE,
    "period": "April–September 2005 (target: next-month default)",
    "region": "Single Taiwanese bank (NT$)",
}

# Verified reverse-chronological month mapping (Phase 03 & Phase 04 audits)
PAY_STATUS_LABELS: dict[str, str] = {
    "PAY_0": "Sep 2005 (PAY_0)",
    "PAY_2": "Aug 2005 (PAY_2)",
    "PAY_3": "Jul 2005 (PAY_3)",
    "PAY_4": "Jun 2005 (PAY_4)",
    "PAY_5": "May 2005 (PAY_5)",
    "PAY_6": "Apr 2005 (PAY_6)",
}
BILL_AMOUNT_LABELS: dict[str, str] = {
    "BILL_AMT1": "Sep 2005 Bill (BILL_AMT1)",
    "BILL_AMT2": "Aug 2005 Bill (BILL_AMT2)",
    "BILL_AMT3": "Jul 2005 Bill (BILL_AMT3)",
    "BILL_AMT4": "Jun 2005 Bill (BILL_AMT4)",
    "BILL_AMT5": "May 2005 Bill (BILL_AMT5)",
    "BILL_AMT6": "Apr 2005 Bill (BILL_AMT6)",
}
PAY_AMOUNT_LABELS: dict[str, str] = {
    "PAY_AMT1": "Sep 2005 Payment (PAY_AMT1)",
    "PAY_AMT2": "Aug 2005 Payment (PAY_AMT2)",
    "PAY_AMT3": "Jul 2005 Payment (PAY_AMT3)",
    "PAY_AMT4": "Jun 2005 Payment (PAY_AMT4)",
    "PAY_AMT5": "May 2005 Payment (PAY_AMT5)",
    "PAY_AMT6": "Apr 2005 Payment (PAY_AMT6)",
}

REPAYMENT_CODE_DESCRIPTIONS: dict[int, str] = {
    -2: "-2 · No consumption / inactive (extended code)",
    -1: "-1 · Paid duly (official UCI code)",
    0: "0 · Revolving / minimum balance (extended code)",
    1: "1 · Payment delay for 1 month",
    2: "2 · Payment delay for 2 months",
    3: "3 · Payment delay for 3 months",
    4: "4 · Payment delay for 4 months",
    5: "5 · Payment delay for 5 months",
    6: "6 · Payment delay for 6 months",
    7: "7 · Payment delay for 7 months",
    8: "8 · Payment delay for 8 months",
    9: "9 · Payment delay for 9+ months",
}

# Dataset-observed reference envelopes (used for non-blocking OOD warnings only)
LIMIT_BAL_OBS_MIN: float = 10_000.0
LIMIT_BAL_OBS_MAX: float = 1_000_000.0
BILL_AMT_OBS_MIN: float = -350_000.0
BILL_AMT_OBS_MAX: float = 1_700_000.0
PAY_AMT_OBS_MAX: float = 1_700_000.0

# Clearly labeled synthetic, non-personal educational demonstration presets
DEMO_PRESETS: dict[str, dict[str, Any]] = {
    "Custom Input": {},
    "Synthetic Example A — Active, On-Time Profile": {
        "LIMIT_BAL": 200_000.0,
        "PAY_0": -1,
        "PAY_2": -1,
        "PAY_3": -1,
        "PAY_4": -1,
        "PAY_5": -1,
        "PAY_6": -1,
        "BILL_AMT1": 12_500.0,
        "BILL_AMT2": 11_000.0,
        "BILL_AMT3": 9_800.0,
        "BILL_AMT4": 10_400.0,
        "BILL_AMT5": 8_600.0,
        "BILL_AMT6": 9_200.0,
        "PAY_AMT1": 11_000.0,
        "PAY_AMT2": 9_800.0,
        "PAY_AMT3": 10_400.0,
        "PAY_AMT4": 8_600.0,
        "PAY_AMT5": 9_200.0,
        "PAY_AMT6": 8_500.0,
    },
    "Synthetic Example B — Recent & Prior Delays": {
        "LIMIT_BAL": 60_000.0,
        "PAY_0": 2,
        "PAY_2": 2,
        "PAY_3": 0,
        "PAY_4": 2,
        "PAY_5": 0,
        "PAY_6": 0,
        "BILL_AMT1": 54_000.0,
        "BILL_AMT2": 52_500.0,
        "BILL_AMT3": 51_000.0,
        "BILL_AMT4": 49_800.0,
        "BILL_AMT5": 47_500.0,
        "BILL_AMT6": 46_000.0,
        "PAY_AMT1": 0.0,
        "PAY_AMT2": 0.0,
        "PAY_AMT3": 2_000.0,
        "PAY_AMT4": 0.0,
        "PAY_AMT5": 2_000.0,
        "PAY_AMT6": 1_800.0,
    },
    "Synthetic Example C — Revolving Balance, Cured Earlier Delay": {
        "LIMIT_BAL": 120_000.0,
        "PAY_0": 0,
        "PAY_2": 0,
        "PAY_3": 2,
        "PAY_4": 0,
        "PAY_5": 0,
        "PAY_6": 0,
        "BILL_AMT1": 58_000.0,
        "BILL_AMT2": 55_000.0,
        "BILL_AMT3": 61_000.0,
        "BILL_AMT4": 54_000.0,
        "BILL_AMT5": 50_000.0,
        "BILL_AMT6": 48_000.0,
        "PAY_AMT1": 4_500.0,
        "PAY_AMT2": 2_000.0,
        "PAY_AMT3": 3_000.0,
        "PAY_AMT4": 3_200.0,
        "PAY_AMT5": 2_800.0,
        "PAY_AMT6": 2_500.0,
    },
}

DEFAULT_INPUT_VALUES: dict[str, Any] = DEMO_PRESETS[
    "Synthetic Example A — Active, On-Time Profile"
].copy()
