# Phase 04 — Mandatory Pre-Implementation Preprocessing Audit

**Project:** CodeAlpha Machine Learning Internship — Credit Scoring Model (`CodeAlpha_CreditScoringModel`)  
**Dataset:** [UCI Default of Credit Card Clients (ID: 350)](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) | **DOI:** `10.24432/C55S3H` | **License:** CC BY 4.0  
**Phase:** 04 — Data Preprocessing, Feature Engineering & Leakage-Safe Pipeline Preparation  
**Audit Date:** 2026-12-25  
**Gate Decision:** **PASS — Zero critical data-integrity defects; safe to implement Phase 04.**

---

## 1. Current Dataset Location & Provenance

| Artifact | Path | Format / Size | SHA-256 | Role |
| --- | --- | --- | --- | --- |
| Original raw CSV (read-only) | `data/raw/default_of_credit_card_clients.csv` | CSV, `2,897,080` bytes | `45BCF4DF62FF2E237A74EB155CABFB4BBBC171219A0637DAEF44FDAD07503DD0` | Official UCI static CSV (`ID, X1..X23, Y`) — never modified |
| Phase 02 validated copy (read-only) | `data/processed/credit_card_clients_validated.csv` | CSV, `2,897,209` bytes | `53AA6200256BE217C95EF227731905CB563907988D6E5B2C7D4647CDD88FE997` | Semantic headers, cell-for-cell identical to raw (`np.array_equal == True`) |

## 2. Actual Schema, Target Column & Feature Groups

- **Dimensions:** `30,000` rows × `25` columns; all `25` columns load as `int64`.
- **Target column (actual project name):** `default_payment_next_month` (mapped from raw CSV `Y`; legacy `.xls` uses `"default payment next month"`, common mirrors use `"default.payment.next.month"`).
  - `0` = No default next month (`23,364` rows, `77.88%`) — **negative class**.
  - `1` = Default next month (`6,636` rows, `22.12%`) — **positive class** (imbalance ratio `3.5208 : 1`).
- **Feature groups (verified in `src/config.py` and `src/data/validation.py`):**
  - **Identifier (excluded everywhere):** `ID` (`1` column, unique `1`–`30,000`).
  - **Primary predictive features (`19` columns):** `LIMIT_BAL`, `PAY_0`, `PAY_2`–`PAY_6`, `BILL_AMT1`–`BILL_AMT6`, `PAY_AMT1`–`PAY_AMT6`.
  - **Demographic fairness-audit attributes (`4` columns, excluded from primary model):** `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`.

## 3. Data-Quality Observations (Phases 02 & 03)

- **Missing values:** `0 / 750,000` cells (`0.0000%`). No string sentinels.
- **Infinite values:** `0`.
- **Constant / near-zero-variance columns:** None (`min` std across features is `0.4891` for `SEX` and `1.1238` for primary feature `PAY_0`; largest single-value share among primary features is `56.49%` for `PAY_5 = 0`).
- **Duplicates:** `0` exact full-row duplicates, `0` duplicate `ID`s; `35` duplicate rows excluding `ID` (incl. target); `108` rows sharing identical 23-feature profiles (`97` are all-zero bill/payment accounts; `21` profiles have conflicting targets); `951` rows sharing identical 19 financial-only features. **Decision:** Keep all `30,000` rows in the primary split; record cross-split identical-profile overlap in metadata for Phase 05 sensitivity analysis.
- **Validation warnings (`21` non-fatal warnings, `0` errors):** Undocumented `EDUCATION ∈ {0, 5, 6}` (`345` rows), undocumented `MARRIAGE == 0` (`54` rows), `PAY_* ∈ {-2, 0}` omitted from UCI's brief `variable_info` (`58.32%`–`71.64%`/month), negative `BILL_AMT*` (`590`–`688`/month), and over-limit `BILL_AMT* > LIMIT_BAL` (`798`–`2,115`/month).

## 4. EDA Findings Driving Preprocessing Decisions

1. **Reverse-chronological numbering verified:** Column suffix `6` = **Apr 2005** → `1`/`0` = **Sep 2005**. Lag-1 billing alignment verified (`PAY_AMT_t` tracks `BILL_AMT_{t+1}`, Spearman `0.63`–`0.67`).
2. **Non-monotonic & asymmetric `PAY_*`:** `PAY_0` default rate is `13.23%` (`-2`), **`16.78%` (`-1`)**, `12.81%` (`0`), `33.95%` (`1`), `69.14%` (`2`), `75.78%` (`3`). Code `1` appears `3,688` times in `PAY_0` vs. `0` in `PAY_5` and `PAY_6` (`2`–`28` in `PAY_4`–`PAY_2`). Code `9` is absent. → **One-hot encode `PAY_*` for Logistic Regression** (`handle_unknown="ignore"`); preserve ordinal int (with optional one-hot toggle) for trees; never average `-2, -1, 0` linearly.
3. **Extreme skew & zero inflation:** `PAY_AMT*` skewness `10.64`–`30.45` (`17.50%`–`23.91%` zeros); `BILL_AMT*` skewness `2.66`–`3.09` (`1.97%`–`2.29%` negative). → **Signed-log (`sign(x)*log1p(|x|)`) + `StandardScaler`** for Logistic Regression; **no scaling** for trees; retain all genuine IQR outliers.
4. **Severe bill collinearity:** All 15 `BILL_AMT*` Pearson pairs range `0.8027`–`0.9515` (`12` pairs `>= 0.85`). → Avoid exact linear duplicates (`total_bill_amt = 6 × avg_bill_amt`, `total_pay_amt = 6 × avg_pay_amt`); include normalized MoM/Apr→Sep trend differences.
5. **Ratio denominators:** `BILL_AMT2..6 <= 0` occurs in `3,175`–`4,708` rows/month; `sum(BILL_AMT1..6) <= 0` occurs in `1,071` rows; tiny positive prior bills (e.g., NT\$1) yield extreme `PAY_AMT1 / BILL_AMT2` (max `4,444.33×`). → Return `NaN` when denominator `<= 0`, impute via **train-only median**, and apply **train-only 99th-percentile upper clipping** exclusively to the two payment-to-bill ratio columns inside the linear preprocessing pipeline (never clip utilization `> 1`!).
6. **Moderate class imbalance (`3.52 : 1`):** Stratified `70 / 15 / 15` split (`21,000` / `4,500` / `4,500`, `RANDOM_STATE = 42`) matches `docs/ml_methodology.md` exactly. Zero discrepancy between Phase 0 architecture and Master Prompt 04.

## 5. Project Limitations & Environment Constraints

- Single Taiwanese bank, 2005 snapshot, NT\$, approved cardholders only; not globally/temporally representative.
- Excluded demographics can still be proxied by `LIMIT_BAL` and `PAY_*`; formal held-out fairness auditing remains mandatory in Phase 05+.
- **Disk constraint:** Drive `C:` has only `0.02 GB` free (`D:` has `43.93 GB` free). All pip caches, temp dirs, and package installs must stay strictly on `D:`.
- `scikit-learn` and `joblib` (already listed in `requirements.txt`) were not yet installed in `.venv` and are installed strictly into `.venv` on `D:`. Configuration uses stdlib JSON (`configs/preprocessing.json`) to avoid introducing `PyYAML` as an unnecessary dependency.

## 6. Planned Feature Decisions Summary

- **Excluded from primary model:** `ID` (identifier), `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` (fairness-audit only), `default_payment_next_month` (target).
- **Retained raw primary features (`19`):** `LIMIT_BAL`, `PAY_0`, `PAY_2`–`PAY_6`, `BILL_AMT1`–`BILL_AMT6`, `PAY_AMT1`–`PAY_AMT6`.
- **Proposed stateless engineered features (`24`, retained):**
  - *Bill (5):* `avg_bill_amt`, `max_bill_amt`, `min_bill_amt`, `bill_amt_range`, `all_zero_bill_flag`.
  - *Payment (5):* `avg_pay_amt`, `max_pay_amt`, `pay_amt_std`, `num_zero_pay_months`, `all_zero_pay_flag`.
  - *Repayment behavior (4):* `num_delayed_months`, `num_severe_delay_months`, `max_pay_delay`, `recent_delay_flag`.
  - *Financial relationships (6):* `utilization_m1`, `avg_utilization`, `over_limit_months`, `negative_bill_months`, `lagged_pay_to_bill_mean`, `total_pay_to_bill_ratio`.
  - *Trends (4):* `bill_amt_mom_change_latest`, `bill_amt_trend_apr_to_sep`, `pay_amt_mom_change_latest`, `pay_amt_trend_apr_to_sep`.
- **Explicitly rejected candidates (3):** `total_bill_amt` (exact `6×` `avg_bill_amt`), `total_pay_amt` (exact `6×` `avg_pay_amt`), `avg_pay_status` (invalid linear averaging of non-monotonic undocumented `-2, 0` and `-1`).
