"""Central configuration constants for dataset provenance, schema, and validation."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
METRICS_DIR: Path = REPORTS_DIR / "metrics"

# Official UCI Machine Learning Repository metadata (verified Phase 0 / Phase 2)
DATASET_NAME: str = "Default of Credit Card Clients"
DATASET_UCI_ID: int = 350
DATASET_OFFICIAL_PAGE_URL: str = (
    "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients"
)
DATASET_OFFICIAL_CSV_URL: str = "https://archive.ics.uci.edu/static/public/350/data.csv"
DATASET_OFFICIAL_ZIP_URL: str = (
    "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
)
DATASET_DOI: str = "10.24432/C55S3H"
DATASET_DOI_URL: str = "https://doi.org/10.24432/C55S3H"
DATASET_LICENSE: str = "CC BY 4.0"

RAW_CSV_FILENAME: str = "default_of_credit_card_clients.csv"
RAW_METADATA_FILENAME: str = "acquisition_metadata.json"
PROCESSED_CSV_FILENAME: str = "credit_card_clients_validated.csv"
AUDIT_SUMMARY_FILENAME: str = "data_audit_summary.json"
DATA_QUALITY_REPORT_FILENAME: str = "data_quality_report.md"
TARGET_PLOT_FILENAME: str = "target_distribution.png"

RAW_CSV_PATH: Path = DATA_RAW_DIR / RAW_CSV_FILENAME
RAW_METADATA_PATH: Path = DATA_RAW_DIR / RAW_METADATA_FILENAME
PROCESSED_CSV_PATH: Path = DATA_PROCESSED_DIR / PROCESSED_CSV_FILENAME
AUDIT_SUMMARY_PATH: Path = METRICS_DIR / AUDIT_SUMMARY_FILENAME
DATA_QUALITY_REPORT_PATH: Path = REPORTS_DIR / DATA_QUALITY_REPORT_FILENAME
TARGET_PLOT_PATH: Path = FIGURES_DIR / TARGET_PLOT_FILENAME

# SHA-256 of the official UCI static CSV endpoint (data.csv)
EXPECTED_RAW_SHA256: str = "45BCF4DF62FF2E237A74EB155CABFB4BBBC171219A0637DAEF44FDAD07503DD0"

# Mapping from official UCI CSV headers (ID, X1..X23, Y) to semantic column names.
# Note: UCI legacy XLS uses "default payment next month"; some mirrors use
# "default.payment.next.month". We standardize to snake_case for Python safety.
RAW_TO_SEMANTIC_COLUMNS: dict[str, str] = {
    "ID": "ID",
    "X1": "LIMIT_BAL",
    "X2": "SEX",
    "X3": "EDUCATION",
    "X4": "MARRIAGE",
    "X5": "AGE",
    "X6": "PAY_0",
    "X7": "PAY_2",
    "X8": "PAY_3",
    "X9": "PAY_4",
    "X10": "PAY_5",
    "X11": "PAY_6",
    "X12": "BILL_AMT1",
    "X13": "BILL_AMT2",
    "X14": "BILL_AMT3",
    "X15": "BILL_AMT4",
    "X16": "BILL_AMT5",
    "X17": "BILL_AMT6",
    "X18": "PAY_AMT1",
    "X19": "PAY_AMT2",
    "X20": "PAY_AMT3",
    "X21": "PAY_AMT4",
    "X22": "PAY_AMT5",
    "X23": "PAY_AMT6",
    "Y": "default_payment_next_month",
}

RAW_COLUMNS: tuple[str, ...] = tuple(RAW_TO_SEMANTIC_COLUMNS.keys())
SEMANTIC_COLUMNS: tuple[str, ...] = tuple(RAW_TO_SEMANTIC_COLUMNS.values())

IDENTIFIER_COLUMN: str = "ID"
TARGET_COLUMN: str = "default_payment_next_month"
TARGET_LABELS: dict[int, str] = {
    0: "No default next month",
    1: "Default next month",
}

PAY_STATUS_COLUMNS: tuple[str, ...] = ("PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6")
BILL_AMOUNT_COLUMNS: tuple[str, ...] = (
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
)
PAY_AMOUNT_COLUMNS: tuple[str, ...] = (
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
)

# Group A: Primary predictive features (19 financial attributes)
PRIMARY_FEATURE_COLUMNS: tuple[str, ...] = (
    "LIMIT_BAL",
    *PAY_STATUS_COLUMNS,
    *BILL_AMOUNT_COLUMNS,
    *PAY_AMOUNT_COLUMNS,
)

# Group B: Fairness audit attributes (excluded from primary predictive model)
FAIRNESS_AUDIT_COLUMNS: tuple[str, ...] = ("SEX", "EDUCATION", "MARRIAGE", "AGE")

# Documented codes strictly per UCI variable_info
VALID_TARGET_VALUES: frozenset[int] = frozenset({0, 1})
SEX_DOCUMENTED_CODES: frozenset[int] = frozenset({1, 2})
EDUCATION_DOCUMENTED_CODES: frozenset[int] = frozenset({1, 2, 3, 4})
MARRIAGE_DOCUMENTED_CODES: frozenset[int] = frozenset({1, 2, 3})

# Official UCI variable_info lists -1 and 1..9 for repayment status.
# Extended dataset values additionally include -2 and 0 (not explained in UCI's brief summary).
PAY_OFFICIAL_CODES: frozenset[int] = frozenset({-1, 1, 2, 3, 4, 5, 6, 7, 8, 9})
PAY_UNDOCUMENTED_KNOWN_CODES: frozenset[int] = frozenset({-2, 0})
PAY_ALLOWED_CODES: frozenset[int] = PAY_OFFICIAL_CODES | PAY_UNDOCUMENTED_KNOWN_CODES

# Age sanity bounds
AGE_HARD_MIN: int = 1
AGE_HARD_MAX: int = 120
AGE_EXPECTED_MIN: int = 18
AGE_EXPECTED_MAX: int = 100
