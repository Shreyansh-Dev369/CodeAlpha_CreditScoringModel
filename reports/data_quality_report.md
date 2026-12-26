# Data Quality Report — Credit Scoring Model

**Dataset:** Default of Credit Card Clients (UCI ID: 350)  
**Source:** https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients  
**DOI:** https://doi.org/10.24432/C55S3H | **License:** CC BY 4.0  
**Audit Timestamp (UTC):** `2026-12-25T11:24:20.630415+00:00`  
**Validation Status:** `PASS (0 errors)` (0 errors, 21 warnings)

---

## 1. Dataset Integrity & Dimensions

- **Raw file:** `data/raw/default_of_credit_card_clients.csv` (2,897,080 bytes, format: CSV)
- **Raw SHA-256:** `45BCF4DF62FF2E237A74EB155CABFB4BBBC171219A0637DAEF44FDAD07503DD0`
- **Processed analytical copy:** `data/processed/credit_card_clients_validated.csv` (unmodified values, semantic column names, no scaling/encoding/imputation/FE)
- **Processed SHA-256:** `53AA6200256BE217C95EF227731905CB563907988D6E5B2C7D4647CDD88FE997`
- **Dimensions:** `30,000` rows × `25` columns
- **In-memory footprint:** `6,000,132` bytes (`5.72` MiB)
- **Exact cell-value match (raw vs. processed):** `True`

## 2. Target Distribution

| Class | Meaning | Count | Share |
| --- | --- | ---: | ---: |
| `0` | No default next month | `23,364` | `77.88%` |
| `1` | Default next month | `6,636` | `22.12%` |
| **Total** | — | **`30,000`** | **`100.00%`** |

- **Imbalance ratio (0 : 1):** `3.52 : 1`
- **Stratification requirement:** **Yes** — stratified splitting on `default_payment_next_month` is required in the modeling phase (no split performed yet).
- **Visualization:** `reports/figures/target_distribution.png`

## 3. Missing-Value Findings

- **Total missing values:** `0` across all `750,000` cells (`0.0000%`).
- **Encoded vs. missing distinction:** Negative/zero values in `PAY_*` and `BILL_AMT*` are encoded numeric values, **not** `NaN` missing entries.

## 4. Duplicate Findings

- **Exact full-row duplicates (incl. `ID`):** `0`
- **Duplicate `ID` values:** `0`
- **Duplicate rows (excl. `ID`, incl. target):** `35` (`70` rows inside duplicate groups)
- **Rows sharing identical 23-feature profiles (excl. `ID` & target):** `108` across `52` unique profiles
  - Of those rows, all 6 bills == 0 and all 6 payments == 0: `97`
  - Profiles with conflicting target labels (`0` and `1`): `21`
- **Rows sharing identical 19 financial-only features:** `951`
- **Action taken:** Zero rows removed automatically; cross-split overlap and deduplication sensitivity must be examined during EDA/modeling.

## 5. Unexpected / Undocumented Value Findings

- **`SEX` counts:** `{1: 11888, 2: 18112}` (all within documented `{1, 2}`)
- **`EDUCATION` counts:** `{0: 14, 1: 10585, 2: 14030, 3: 4917, 4: 123, 5: 280, 6: 51}` (undocumented outside `{1,2,3,4}`: `0`, `5`, `6` — 345 rows)
- **`MARRIAGE` counts:** `{0: 54, 1: 13659, 2: 15964, 3: 323}` (undocumented outside `{1,2,3}`: `0` — 54 rows)
- **`PAY_0`, `PAY_2`–`PAY_6` union of values:** `[-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]`. Official UCI `variable_info` defines only `-1` and `1`–`9`; codes `-2` and `0` are present extensively and **omitted from UCI's brief summary** (secondary discussions commonly describe `-2` as no consumption and `0` as revolving credit — not stated in UCI's official `variable_info` text). Code `9` does not appear.
- **Clients with all 6 `BILL_AMT == 0`:** `866`
- **Clients with all 6 `PAY_AMT == 0`:** `1432`

### Bill & Payment Edge Cases

| Column | Negative Count | Zero Count | `BILL_AMT > LIMIT_BAL` |
| --- | ---: | ---: | ---: |
| `BILL_AMT1` | `590` | `2008` | `2115` |
| `BILL_AMT2` | `669` | `2506` | `1940` |
| `BILL_AMT3` | `655` | `2870` | `1583` |
| `BILL_AMT4` | `675` | `3195` | `1018` |
| `BILL_AMT5` | `655` | `3506` | `820` |
| `BILL_AMT6` | `688` | `4020` | `798` |

| Column | Negative Count | Zero Count |
| --- | ---: | ---: |
| `PAY_AMT1` | `0` | `5249` |
| `PAY_AMT2` | `0` | `5396` |
| `PAY_AMT3` | `0` | `5968` |
| `PAY_AMT4` | `0` | `6408` |
| `PAY_AMT5` | `0` | `6703` |
| `PAY_AMT6` | `0` | `7173` |

## 6. Outlier Audit (IQR 1.5× Rule — No Records Removed)

| Column | Min | Q1 | Median | Q3 | P99 | Max | Low Outliers | High Outliers | Total IQR Outliers (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LIMIT_BAL` | 10,000 | 50,000 | 140,000 | 240,000 | 500,000 | 1,000,000 | 0 | 167 | 167 (0.56%) |
| `AGE` | 21 | 28 | 34 | 41 | 60 | 79 | 0 | 272 | 272 (0.91%) |
| `BILL_AMT1` | -165,580 | 3,559 | 22,382 | 67,091 | 350,111 | 964,511 | 2 | 2,398 | 2,400 (8.00%) |
| `BILL_AMT2` | -69,777 | 2,985 | 21,200 | 64,006 | 337,495 | 983,931 | 0 | 2,395 | 2,395 (7.98%) |
| `BILL_AMT3` | -157,264 | 2,666 | 20,088 | 60,165 | 325,030 | 1,664,089 | 1 | 2,468 | 2,469 (8.23%) |
| `BILL_AMT4` | -170,000 | 2,327 | 19,052 | 54,506 | 304,997 | 891,586 | 2 | 2,620 | 2,622 (8.74%) |
| `BILL_AMT5` | -81,334 | 1,763 | 18,104 | 50,190 | 285,868 | 927,171 | 1 | 2,724 | 2,725 (9.08%) |
| `BILL_AMT6` | -339,603 | 1,256 | 17,071 | 49,198 | 279,505 | 961,664 | 5 | 2,688 | 2,693 (8.98%) |
| `PAY_AMT1` | 0 | 1,000 | 2,100 | 5,006 | 66,522 | 873,552 | 0 | 2,745 | 2,745 (9.15%) |
| `PAY_AMT2` | 0 | 833 | 2,009 | 5,000 | 76,651 | 1,684,259 | 0 | 2,714 | 2,714 (9.05%) |
| `PAY_AMT3` | 0 | 390 | 1,800 | 4,505 | 70,000 | 896,040 | 0 | 2,598 | 2,598 (8.66%) |
| `PAY_AMT4` | 0 | 296 | 1,500 | 4,013 | 67,054 | 621,000 | 0 | 2,994 | 2,994 (9.98%) |
| `PAY_AMT5` | 0 | 252 | 1,500 | 4,032 | 65,608 | 426,529 | 0 | 2,945 | 2,945 (9.82%) |
| `PAY_AMT6` | 0 | 118 | 1,500 | 4,000 | 82,619 | 528,666 | 0 | 2,958 | 2,958 (9.86%) |

*Interpretation:* High IQR outlier counts in `BILL_AMT*` and `PAY_AMT*` reflect heavily right-skewed genuine financial amounts (and zero-inflated payments), not necessarily data-entry errors. Do not drop outliers blindly.

## 7. Column-Level Overview

| Column | Dtype | Role | Missing | Unique | Min | Max |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `ID` | `int64` | `identifier` | 0 | 30,000 | 1 | 30,000 |
| `LIMIT_BAL` | `int64` | `primary_feature` | 0 | 81 | 10,000 | 1,000,000 |
| `SEX` | `int64` | `fairness_audit` | 0 | 2 | 1 | 2 |
| `EDUCATION` | `int64` | `fairness_audit` | 0 | 7 | 0 | 6 |
| `MARRIAGE` | `int64` | `fairness_audit` | 0 | 4 | 0 | 3 |
| `AGE` | `int64` | `fairness_audit` | 0 | 56 | 21 | 79 |
| `PAY_0` | `int64` | `primary_feature` | 0 | 11 | -2 | 8 |
| `PAY_2` | `int64` | `primary_feature` | 0 | 11 | -2 | 8 |
| `PAY_3` | `int64` | `primary_feature` | 0 | 11 | -2 | 8 |
| `PAY_4` | `int64` | `primary_feature` | 0 | 11 | -2 | 8 |
| `PAY_5` | `int64` | `primary_feature` | 0 | 10 | -2 | 8 |
| `PAY_6` | `int64` | `primary_feature` | 0 | 10 | -2 | 8 |
| `BILL_AMT1` | `int64` | `primary_feature` | 0 | 22,723 | -165,580 | 964,511 |
| `BILL_AMT2` | `int64` | `primary_feature` | 0 | 22,346 | -69,777 | 983,931 |
| `BILL_AMT3` | `int64` | `primary_feature` | 0 | 22,026 | -157,264 | 1,664,089 |
| `BILL_AMT4` | `int64` | `primary_feature` | 0 | 21,548 | -170,000 | 891,586 |
| `BILL_AMT5` | `int64` | `primary_feature` | 0 | 21,010 | -81,334 | 927,171 |
| `BILL_AMT6` | `int64` | `primary_feature` | 0 | 20,604 | -339,603 | 961,664 |
| `PAY_AMT1` | `int64` | `primary_feature` | 0 | 7,943 | 0 | 873,552 |
| `PAY_AMT2` | `int64` | `primary_feature` | 0 | 7,899 | 0 | 1,684,259 |
| `PAY_AMT3` | `int64` | `primary_feature` | 0 | 7,518 | 0 | 896,040 |
| `PAY_AMT4` | `int64` | `primary_feature` | 0 | 6,937 | 0 | 621,000 |
| `PAY_AMT5` | `int64` | `primary_feature` | 0 | 6,897 | 0 | 426,529 |
| `PAY_AMT6` | `int64` | `primary_feature` | 0 | 6,939 | 0 | 528,666 |
| `default_payment_next_month` | `int64` | `target` | 0 | 2 | 0 | 1 |

## 8. Potential Risks & Unresolved Items

- **Official documentation gap (`PAY_* = -2, 0`):** UCI's official `variable_info` does not explicitly define `-2` or `0`; document reliance on secondary literature and verify empirically in EDA without claiming undocumented definitions as official.
- **Undocumented demographic codes:** `EDUCATION` (`0`, `5`, `6`) and `MARRIAGE` (`0`) appear in small counts; keep raw vs. grouped audit views separate in fairness checks.
- **Negative bills & over-limit balances:** Require careful handling during later ratio/utilization feature engineering.
- **Identical profiles across accounts:** 951 rows share identical 19 financial-only features; inspect cross-split overlap once splitting begins.
- **Historical/geographic bias:** Single Taiwanese bank (April–September 2005); approved cardholders only (no reject-inference sample).
- **Validation warnings:** `21` structured warnings recorded in `reports/metrics/data_audit_summary.json`.

## 9. Recommended Actions for Master Prompt 03 (EDA)

1. Inspect univariate distributions and skewness of `LIMIT_BAL`, `BILL_AMT1`–`6`, and `PAY_AMT1`–`6` (including log/signed-log visual views).
2. Analyze empirical default rate by each `PAY_*` code (`-2` through `8`) and month-to-month repayment transitions (`PAY_6` → `PAY_0`).
3. Inspect correlation/collinearity among sequential bill and payment columns.
4. Investigate negative `BILL_AMT`, over-limit accounts, and zero-activity profiles.
5. Perform a strictly separated audit-only demographic exploration (`SEX`, `EDUCATION`, `MARRIAGE`, `AGE`).
6. Defer train/validation/test splitting, encoding, scaling, and feature engineering until after EDA approval.
