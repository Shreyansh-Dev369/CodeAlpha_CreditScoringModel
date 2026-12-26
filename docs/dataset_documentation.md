# Dataset Documentation & Verified Data Audit

**Project:** Credit Scoring Model (`CodeAlpha_CreditScoringModel`)  
**Phase:** Master Prompt 02 — Dataset Acquisition, Inspection & Validation Complete  
**No modeling, splitting, scaling, encoding, imputation, or feature engineering has been performed.**

---

## 1. Dataset Overview

The *Default of Credit Card Clients* dataset contains historical credit card repayment statuses, bill statement amounts, previous payment amounts, credit limits, and demographic fields for 30,000 credit cardholders in Taiwan over a six-month window (April–September 2005), paired with a binary indicator of whether each cardholder defaulted on the subsequent month's payment.

## 2. Official Source & Identifiers

- **Official Repository Page:** https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- **Official UCI API Endpoint:** `https://archive.ics.uci.edu/api/dataset?id=350`
- **Official Direct CSV Endpoint:** `https://archive.ics.uci.edu/static/public/350/data.csv`
- **Official Archive ZIP Endpoint:** `https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip` (contains single legacy file `default of credit card clients.xls`, `5,539,328` bytes; ZIP size `5,539,494` bytes, SHA-256 `56C885F84457F6680F8438F02BFCDAC9579323D8A94465EE5F26E32BAA727602`)
- **UCI Dataset ID:** `350`
- **Creator:** I-Cheng Yeh (`year_of_dataset_creation`: `2009`; UCI `last_updated`: `Fri Mar 29 2024`)

## 3. DOI

- **Dataset DOI:** [https://doi.org/10.24432/C55S3H](https://doi.org/10.24432/C55S3H)
- **Original Paper:** Yeh, I-C., & Lien, C-h. (2009). *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients.* Expert Systems with Applications, 36(2), 2473–2480. Paper DOI: `10.1016/j.eswa.2007.12.020`.

## 4. Licence & Attribution

- **Dataset Licence:** Creative Commons Attribution 4.0 International (**CC BY 4.0**).
- **Attribution Obligations:** Credit I-Cheng Yeh, Che-hui Lien, and the UCI Machine Learning Repository; link the DOI and licence; disclose transformations (here: semantic column renaming only for `data/processed/`).
- **Scope Note:** CC BY 4.0 governs the dataset only, not automatically the repository's source code.

## 5. Retrieval Date

- **Initial Official Acquisition & Verification:** `2026-12-25` (UTC audit timestamp recorded in `data/raw/acquisition_metadata.json`: `2026-12-25T11:24:20.630415+00:00`).
- **Live Source Parity Check:** Local raw CSV verified byte-for-byte identical to the live official UCI `data.csv` endpoint on `2026-12-25`.

## 6. Original File Format

Two official UCI formats exist and were both inspected:
1. **CSV (`data.csv`, selected primary raw artifact):** Official API `data_url`. Header row uses coded names (`ID`, `X1`–`X23`, `Y`). Lightweight (`2,897,080` bytes), dependency-free parsing with `pandas.read_csv`.
2. **Legacy Excel inside ZIP (`default of credit card clients.xls`):** `5,539,328` bytes inside `default+of+credit+card+clients.zip`. Requires legacy `.xls` reader (`xlrd`), which is intentionally excluded from core dependencies since the official CSV is already provided by UCI.

## 7. File Checksums

| Artifact | Path (gitignored) | Size (Bytes) | SHA-256 |
| --- | --- | ---: | --- |
| Raw Official CSV | `data/raw/default_of_credit_card_clients.csv` | `2,897,080` | `45BCF4DF62FF2E237A74EB155CABFB4BBBC171219A0637DAEF44FDAD07503DD0` |
| Validated Analytical Copy | `data/processed/credit_card_clients_validated.csv` | *(generated from raw)* | `53AA6200256BE217C95EF227731905CB563907988D6E5B2C7D4647CDD88FE997` |

*Exact cell-value parity between raw CSV and processed CSV (after semantic header renaming) verified programmatically (`processed_matches_raw = True`).*

## 8. Dataset Dimensions & Memory Usage

- **Rows:** `30,000`
- **Columns:** `25` (`1` identifier + `19` primary financial features + `4` fairness-audit demographic attributes + `1` binary target)
- **Data Types:** All 25 columns load as `int64`
- **In-Memory Footprint:** `6,000,132` bytes (`5.72` MiB)

## 9. Complete Column-Level Data Dictionary

*Naming note:* Official UCI `data.csv` uses `ID, X1..X23, Y`. Legacy UCI `.xls` uses `default payment next month`, while some external mirrors use `default.payment.next.month`. This project standardizes the target name to `default_payment_next_month` (snake_case).

| Raw CSV | Standardized Name | Dtype | Meaning (Official UCI Basis) | Kind | Expected Range / Categories | Primary Feature? | ID? | Fairness Audit? | Target? |
| --- | --- | --- | --- | --- | --- | :---: | :---: | :---: | :---: |
| `ID` | `ID` | `int64` | Account row identifier (`1`–`30,000`, unique) | Identifier | Positive unique int | No | **Yes** | No | No |
| `X1` | `LIMIT_BAL` | `int64` | Given credit amount in NT dollars (individual + supplementary family credit) | Numerical | `> 0` (observed `10,000`–`1,000,000`) | **Yes** | No | No | No |
| `X2` | `SEX` | `int64` | Gender (`1` = male, `2` = female) | Categorical | Documented `{1, 2}` | No | No | **Yes** | No |
| `X3` | `EDUCATION` | `int64` | Education (`1` = graduate school, `2` = university, `3` = high school, `4` = others) | Categorical | Doc `{1,2,3,4}` *(obs. also `0,5,6`)* | No | No | **Yes** | No |
| `X4` | `MARRIAGE` | `int64` | Marital status (`1` = married, `2` = single, `3` = others) | Categorical | Doc `{1,2,3}` *(obs. also `0`)* | No | No | **Yes** | No |
| `X5` | `AGE` | `int64` | Age in years | Numerical | Plausible `18`–`100` (obs. `21`–`79`) | No | No | **Yes** | No |
| `X6` | `PAY_0` | `int64` | Repayment status, Sep 2005 (`PAY_1` absent in UCI naming) | Ordinal/Cat. | Doc `{-1, 1..9}` *(obs. `-2..8`)* | **Yes** | No | No | No |
| `X7` | `PAY_2` | `int64` | Repayment status, Aug 2005 | Ordinal/Cat. | Doc `{-1, 1..9}` *(obs. `-2..8`)* | **Yes** | No | No | No |
| `X8` | `PAY_3` | `int64` | Repayment status, Jul 2005 | Ordinal/Cat. | Doc `{-1, 1..9}` *(obs. `-2..8`)* | **Yes** | No | No | No |
| `X9` | `PAY_4` | `int64` | Repayment status, Jun 2005 | Ordinal/Cat. | Doc `{-1, 1..9}` *(obs. `-2..8`)* | **Yes** | No | No | No |
| `X10` | `PAY_5` | `int64` | Repayment status, May 2005 | Ordinal/Cat. | Doc `{-1, 1..9}` *(obs. `-2, -1, 0, 2..8`)* | **Yes** | No | No | No |
| `X11` | `PAY_6` | `int64` | Repayment status, Apr 2005 | Ordinal/Cat. | Doc `{-1, 1..9}` *(obs. `-2, -1, 0, 2..8`)* | **Yes** | No | No | No |
| `X12` | `BILL_AMT1` | `int64` | Bill statement amount, Sep 2005 (NT dollars) | Numerical | May be `< 0` (obs. `-165,580`–`964,511`) | **Yes** | No | No | No |
| `X13` | `BILL_AMT2` | `int64` | Bill statement amount, Aug 2005 (NT dollars) | Numerical | May be `< 0` (obs. `-69,777`–`983,931`) | **Yes** | No | No | No |
| `X14` | `BILL_AMT3` | `int64` | Bill statement amount, Jul 2005 (NT dollars) | Numerical | May be `< 0` (obs. `-157,264`–`1,664,089`) | **Yes** | No | No | No |
| `X15` | `BILL_AMT4` | `int64` | Bill statement amount, Jun 2005 (NT dollars) | Numerical | May be `< 0` (obs. `-170,000`–`891,586`) | **Yes** | No | No | No |
| `X16` | `BILL_AMT5` | `int64` | Bill statement amount, May 2005 (NT dollars) | Numerical | May be `< 0` (obs. `-81,334`–`927,171`) | **Yes** | No | No | No |
| `X17` | `BILL_AMT6` | `int64` | Bill statement amount, Apr 2005 (NT dollars) | Numerical | May be `< 0` (obs. `-339,603`–`961,664`) | **Yes** | No | No | No |
| `X18` | `PAY_AMT1` | `int64` | Amount paid in Sep 2005 (NT dollars) | Numerical | `>= 0` (obs. `0`–`873,552`) | **Yes** | No | No | No |
| `X19` | `PAY_AMT2` | `int64` | Amount paid in Aug 2005 (NT dollars) | Numerical | `>= 0` (obs. `0`–`1,684,259`) | **Yes** | No | No | No |
| `X20` | `PAY_AMT3` | `int64` | Amount paid in Jul 2005 (NT dollars) | Numerical | `>= 0` (obs. `0`–`896,040`) | **Yes** | No | No | No |
| `X21` | `PAY_AMT4` | `int64` | Amount paid in Jun 2005 (NT dollars) | Numerical | `>= 0` (obs. `0`–`621,000`) | **Yes** | No | No | No |
| `X22` | `PAY_AMT5` | `int64` | Amount paid in May 2005 (NT dollars) | Numerical | `>= 0` (obs. `0`–`426,529`) | **Yes** | No | No | No |
| `X23` | `PAY_AMT6` | `int64` | Amount paid in Apr 2005 (NT dollars) | Numerical | `>= 0` (obs. `0`–`528,666`) | **Yes** | No | No | No |
| `Y` | `default_payment_next_month` | `int64` | Next-month default indicator (`0` = No, `1` = Yes) | Binary Target | `{0, 1}` | No | No | No | **Yes** |

**Important note on negative/zero repayment codes (`PAY_0`, `PAY_2`–`PAY_6`):** Official UCI `variable_info` explicitly states only: `-1 = pay duly`, `1 = payment delay for one month`, ..., `8 = payment delay for eight months`, `9 = payment delay for nine months and above`. Codes **`-2`** and **`0`** appear extensively in the dataset but are **not defined in UCI's official `variable_info` string**. Secondary literature and dataset discussions commonly interpret `-2` as no consumption/no bill due and `0` as active revolving credit paid without delay; this is treated strictly as a secondary interpretation, not an official UCI definition, and must be verified empirically in EDA.

## 10. Target Description

- **Column:** `default_payment_next_month` (raw CSV: `Y`)
- **Encoding verified:**
  - `0` = No default next month
  - `1` = Default next month (positive class for evaluation)
- No inversion, corruption, missing values, or non-binary values detected.

## 11. Feature Classification Table

| Group | Columns | Count | Role & Isolation Rule |
| --- | --- | ---: | --- |
| **Group A — Primary Predictive Features** | `LIMIT_BAL`, `PAY_0`, `PAY_2`–`PAY_6`, `BILL_AMT1`–`BILL_AMT6`, `PAY_AMT1`–`PAY_AMT6` | `19` | Only columns allowed into primary model `fit()` / `predict()` |
| **Group B — Fairness Audit Attributes** | `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` | `4` | Excluded from primary model; retained separately via `split_feature_groups()` solely for fairness/bias auditing |
| **Group C — Identifier** | `ID` | `1` | Excluded from all modeling and fairness metrics |
| **Target** | `default_payment_next_month` | `1` | Strictly separated from all input feature sets |

## 12. Missing-Value Analysis

- **Total missing values:** `0` / `750,000` cells (`0.0000%`).
- Zero string sentinels detected (all columns are `int64`).
- Encoded special values (`-2`, `0` in `PAY_*`; `0` and negatives in `BILL_AMT*`; `0` in `PAY_AMT*`) are numeric codes, **not** missing `NaN` values.

## 13. Duplicate Analysis

- **Exact full-row duplicates (incl. `ID`):** `0`
- **Duplicate `ID` values:** `0`
- **Duplicates excluding `ID` (23 features + target):** `35` duplicate rows (`70` rows in duplicate groups)
- **Identical 23-feature profiles (excl. `ID` & target):** `108` rows across `52` unique profiles (`97/108` have all 6 bills == 0 and all 6 payments == 0; `21` profiles have conflicting `0`/`1` targets)
- **Identical 19 financial-only profiles:** `951` rows
- **Handling:** Zero rows deleted. Deduplication sensitivity and cross-split profile overlap will be inspected during EDA/modeling.

## 14. Invalid & Undocumented Value Analysis

- **`LIMIT_BAL`:** `0` zero/negative values (valid).
- **`AGE`:** `0` impossible values (range `21`–`79`, plausible).
- **`SEX`:** `{1: 11,888, 2: 18,112}` — all documented.
- **`EDUCATION`:** `{0: 14, 1: 10,585, 2: 14,030, 3: 4,917, 4: 123, 5: 280, 6: 51}` — `345` rows outside official `{1,2,3,4}` (flagged as **warning**).
- **`MARRIAGE`:** `{0: 54, 1: 13,659, 2: 15,964, 3: 323}` — `54` rows outside official `{1,2,3}` (flagged as **warning**).
- **`PAY_0`, `PAY_2`–`PAY_6`:** Union `{-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8}` (`9` absent; `1` absent in `PAY_5` & `PAY_6`). Codes `-2` and `0` flagged as **warning** due to UCI documentation gap.
- **`BILL_AMT1`–`6`:** `590`–`688` negative rows/month (min `-339,603`; consistent with credits/refunds/overpayments, flagged as warning rather than error) and `798`–`2,115` over-limit rows/month (`BILL_AMT > LIMIT_BAL`). `866` accounts have all 6 bills equal to `0`.
- **`PAY_AMT1`–`6`:** `0` negative values; `5,249`–`7,173` zero-payment rows/month; `1,432` accounts have all 6 payments equal to `0`.

## 15. Outlier Analysis (IQR 1.5× Rule — No Records Removed)

Full per-column percentile and IQR statistics live in [data_quality_report.md](../reports/data_quality_report.md) and `reports/metrics/data_audit_summary.json`. Highlights:

- **`LIMIT_BAL`:** Q1 `50,000`, median `140,000`, Q3 `240,000`, P99 `500,000`, max `1,000,000` (`167` IQR high outliers, `0.56%`).
- **`AGE`:** Q1 `28`, median `34`, Q3 `41`, P99 `60`, max `79` (`272` IQR high outliers, `0.91%`).
- **`BILL_AMT1`–`6`:** `2,395`–`2,725` IQR outliers per month (`7.98%`–`9.08%`), driven by right-skewed genuine balances and negative credit adjustments (min `-339,603`, max `1,664,089`).
- **`PAY_AMT1`–`6`:** `2,598`–`2,994` IQR high outliers per month (`8.66%`–`9.98%`), driven by zero-inflated payments and lump-sum payoffs (max `1,684,259`).

## 16. Class Distribution

| Class | Label | Count | Percentage |
| --- | --- | ---: | ---: |
| `0` | No default next month | `23,364` | `77.88%` |
| `1` | Default next month | `6,636` | `22.12%` |
| **Total** | — | **`30,000`** | **`100.00%`** |

- **Imbalance Ratio (0 : 1):** `3.52 : 1` (moderate imbalance → **stratified splitting is required** when modeling begins; no split performed yet).
- **Saved Chart:** `reports/figures/target_distribution.png`.

## 17. Dataset Limitations

- Single financial institution, single country (Taiwan), single 6-month snapshot (April–September 2005), historical NT-dollar amounts.
- **Not representative of modern lending populations** or other geographic/regulatory markets.
- Excludes income, debt-to-income, employment history, credit bureau scores, loan purpose, and macroeconomic context.
- Reject-inference / survivorship gap: contains only approved cardholders, not denied applicants.
- Incomplete official documentation for `PAY_* ∈ {-2, 0}`, `EDUCATION ∈ {0, 5, 6}`, and `MARRIAGE == 0`.

## 18. Historical Context

Collected in 2005 during Taiwan's mid-2000s consumer credit expansion (immediately preceding Taiwan's 2005–2006 credit card crisis). Historical default behavior and underwriting rules in that period cannot be assumed stationary or transferable to current credit markets.

## 19. Fairness Considerations

`SEX`, `EDUCATION`, `MARRIAGE`, and `AGE` are isolated into Group B (fairness-audit-only) and excluded from the primary model. However, removing sensitive fields does **not** guarantee fairness because financial proxies (`LIMIT_BAL`, billing/payment behavior) can correlate with demographics. Later fairness audits will measure demographic parity, TPR/FPR gaps, calibration, and subgroup sample sizes (`n`), explicitly noting small-subgroup variance (`EDUCATION=0`: `14`, `MARRIAGE=0`: `54`).

## 20. Data Acquisition Methodology & Reconciled Inconsistencies

### Acquisition Workflow (`src/data/acquisition.py` & `src/data/audit.py`)
1. Retrieve raw file directly from official UCI static endpoint `https://archive.ics.uci.edu/static/public/350/data.csv` via atomic `.part` download.
2. Compute and verify SHA-256 checksum (`45BCF4DF62FF2E237A74EB155CABFB4BBBC171219A0637DAEF44FDAD07503DD0`); refuse to overwrite a valid raw file or accept a corrupted one.
3. Save provenance manifest to `data/raw/acquisition_metadata.json`.
4. Run `src/data/validation.py` on both raw and semantic-renamed DataFrames (0 errors, 21 warnings).
5. Save unmodified analytical copy to `data/processed/credit_card_clients_validated.csv` and verify cell-for-cell equality with raw CSV.
6. Generate `reports/figures/target_distribution.png`, `reports/metrics/data_audit_summary.json`, and `reports/data_quality_report.md` directly from computed values.

*Both `data/raw/` and `data/processed/` contents (except `.gitkeep`) are excluded from Git via `.gitignore`.*

### Reconciled Notes Between Phase 0 Architecture & Master Prompt 02
1. **Target name:** Standardized to `default_payment_next_month` (snake_case); documented alongside UCI CSV's `Y`, UCI `.xls`'s `default payment next month`, and mirror `default.payment.next.month`.
2. **Train/Val/Test split timing:** Phase 0 roadmap placed splitting in Phase 1, whereas Master Prompt 02 explicitly defers splitting until after EDA. Followed Master Prompt 02 strictly (no split performed).
3. **`data/processed/` purpose:** Extended to hold the unmodified, semantic-named analytical CSV (`credit_card_clients_validated.csv`) prior to EDA, with zero encoding/scaling/imputation/FE.
4. **`PAY_* = -2, 0` wording:** Tightened from Phase 0 notes to explicitly state that UCI's official `variable_info` omits `-2` and `0` (secondary interpretations clearly labeled as non-official).