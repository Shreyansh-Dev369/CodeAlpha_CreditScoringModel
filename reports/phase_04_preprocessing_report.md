# Phase 04 — Data Preprocessing Report

**Project:** CodeAlpha Machine Learning Internship — Credit Scoring Model (`CodeAlpha_CreditScoringModel`)  
**Dataset:** [UCI Default of Credit Card Clients (ID: 350)](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) | **DOI:** `10.24432/C55S3H` | **License:** CC BY 4.0  
**Scope:** Data preparation, stratified splitting, stateless feature engineering, and leakage-safe Scikit-learn preprocessing pipelines. **No predictive models were trained.**

---

## 1. Initial Audit & Problem Definition

The pre-implementation audit ([phase_04_preprocessing_audit.md](phase_04_preprocessing_audit.md)) verified raw and Phase 02 validated CSV SHA-256 checksums, exact cell-value parity, schema separation, zero missing values, zero infinities, zero constant columns, and zero critical defects.

- **Target column (actual standardized name):** `default_payment_next_month` (from raw CSV `Y`; mirrors often use `default.payment.next.month`). Positive class `1` = default next month (`22.12%`); negative class `0` = no default (`77.88%`).
- **Eligible primary features:** `19` financial & repayment-history columns (`LIMIT_BAL`, `PAY_0`, `PAY_2`–`PAY_6`, `BILL_AMT1`–`BILL_AMT6`, `PAY_AMT1`–`PAY_AMT6`).
- **Excluded columns:** `ID` (identifier) and `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` (fairness-audit only).

Full classification of source and engineered features is stored in [phase_04_feature_classification.csv](phase_04_feature_classification.csv).

---

## 2. Data Cleaning Decisions

| Check | Observed Count | Selected Treatment | Rationale |
| --- | --- | --- | --- |
| Missing values (`NaN`) | `0 / 750,000` cells | No artificial imputation created in source data; defensive `SimpleImputer` retained inside sklearn pipelines | Protects inference robustness against future missing inputs without altering observed data. |
| Infinite values | `0` | Explicit checks (`validate_feature_matrix`, `validate_transformed_array`) | Prevents silent division-by-zero blowups. |
| Constant / near-zero variance | `0` (min financial `std = 1.1238`, `PAY_0`) | None dropped | All 19 primary columns carry meaningful variation. |
| Duplicate `ID` / exact full rows | `0` | None dropped | Identifier integrity verified clean. |
| Repeated 23-feature profiles (excl. `ID`, target) | `108` rows (`97` all-zero accounts; `21` conflicting-target profiles) | **Retained**; cross-split overlap logged in `split_manifest.json` | Inactive accounts are legitimate portfolio members; Phase 05 can test deduplicated sensitivity on training CV. |
| Negative `BILL_AMT*` | `590`–`688` rows/month | **Retained** | Plausible credits/refunds/overpayments; preserved via `signed_log1p` and `negative_bill_months`. |
| Undocumented `PAY_* ∈ {-2, 0}` | `58.32%`–`71.64%`/month | **Retained** as valid categories | Phase 03 proved `-2` and `0` carry real, distinct repayment behavior; not errors or missingness. |
| Undocumented `EDUCATION ∈ {0,5,6}`, `MARRIAGE=0` | `345` / `54` rows | **Retained** in audit-only `fairness_*.csv` | Never enter primary model features. |

Raw CSV (`data/raw/default_of_credit_card_clients.csv`) and Phase 02 validated CSV (`data/processed/credit_card_clients_validated.csv`) remain completely untouched.

---

## 3. Missing-Value & Outlier Handling

### Missing-Value Handling
- **Source dataset:** `0` missing values.
- **Stateless engineered ratios:** When a denominator is `<= 0` (no positive prior bill or non-positive 6-month total bill), the ratio explicitly returns `NaN` rather than `inf` or a misleading `0`:
  - `lagged_pay_to_bill_mean`: `971` `NaN` (train), `205` (validation), `230` (test).
  - `total_pay_to_bill_ratio`: `740` `NaN` (train), `150` (validation), `181` (test).
- **Pipeline imputation:** Handled via `SimpleImputer(strategy="median")` for numerical/ratio features and `SimpleImputer(strategy="most_frequent")` for `PAY_*` **fitted strictly on `X_train`**.

### Outlier Handling
- **Zero observations deleted** because Phase 03 confirmed IQR outliers reflect plausible high-limit cards, lump-sum payoffs, and negative credit balances.
- **Configuration A (Logistic Regression):**
  - Heavily skewed monetary levels & differences receive stateless **`SignedLog1pTransformer`** (`sign(x) * log1p(|x|)`) followed by **`StandardScaler`**.
  - Extreme tiny-denominator payment-to-bill ratios (`lagged_pay_to_bill_mean`, `total_pay_to_bill_ratio`; max `4,444.33×` in raw Sep data) receive **`TrainQuantileClipper(0.0, 0.99)`** learned **strictly on `X_train`** (`[0.0, 1.5]` and `[0.0, 2.643213]`), followed by `StandardScaler`.
  - Credit utilization ratios (`utilization_m1`, `avg_utilization`) are **not** clipped above `1.0` so over-limit risk remains intact.
- **Configuration B (Decision Tree / Random Forest):** No clipping or scaling (tree splits are monotone-invariant).

---

## 4. Categorical / Ordinal & Numerical Handling

- **`PAY_0`, `PAY_2`–`PAY_6`:** Treated as **categorical** in Logistic Regression via `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` because Phase 03 demonstrated non-monotonic risk across `-2` (`13.23%`), `-1` (`16.78%`), and `0` (`12.81%`) plus severe code-`1` reporting asymmetry (`PAY_0`: `3,688` vs. `PAY_5/6`: `0`). That expands `6` status columns into `64` binary indicators in Config A (`11` codes for `PAY_0`–`PAY_4`, `10` codes for `PAY_5`–`PAY_6`). In Config B (trees), ordinal integer values are preserved by default (with a `pay_encoding="onehot"` toggle ready for Phase 05 CV comparison).
- **Numerical scaling:** Applied **only** in Configuration A (`StandardScaler`). Configuration B avoids unnecessary scaling.

---

## 5. Feature-Engineering Decisions Summary

`24` stateless financial-behavior features were retained (`19` raw + `24` engineered = **`43` primary model features**); `3` redundant/invalid candidates (`total_bill_amt`, `total_pay_amt`, `avg_pay_status`) were explicitly rejected. Complete formulas, edge-case rules, and justifications live in [phase_04_feature_engineering.md](phase_04_feature_engineering.md) and [phase_04_processed_feature_dictionary.csv](phase_04_processed_feature_dictionary.csv).

---

## 6. Stratified Train / Validation / Test Splitting

Two-stage stratified split (`sklearn.model_selection.train_test_split`, `RANDOM_STATE = 42`), executed **strictly before** any data-dependent fitting (consistent with `docs/ml_methodology.md` — no discrepancy):

| Split | Rows | Share | Class `0` | Class `1` | Default Rate | Unique IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train** | `21,000` | `70.00%` | `16,355` | `4,645` | `22.1190%` | `21,000` |
| **Validation** | `4,500` | `15.00%` | `3,505` | `995` | `22.1111%` | `4,500` |
| **Final Test (Quarantined)** | `4,500` | `15.00%` | `3,504` | `996` | `22.1333%` | `4,500` |
| **Total** | **`30,000`** | **`100.00%`** | **`23,364`** | **`6,636`** | **`22.1200%`** | **`30,000`** |

- **Record ID overlap:** `0` (train∩val), `0` (train∩test), `0` (val∩test).
- **Cross-split identical-profile diagnostics (retained inactive/shared profiles):**
  - Shared unique 19-financial-only profiles: `68` (train∩val), `65` (train∩test), `40` (val∩test).
  - Shared unique 23-feature profiles: `9` (train∩val), `12` (train∩test), `2` (val∩test).
  - Phase 05 should note these overlaps and optionally run a deduplicated training-CV sensitivity check.

---

## 7. Leakage Prevention & Fairness Data Preservation

- **Split-before-fit enforced:** `X_train.csv`, `X_validation.csv`, and `X_test.csv` store **unfitted, unscaled** values only. All imputers, scalers, encoders, and quantile clippers live inside `sklearn.pipeline.Pipeline` objects fitted strictly on `X_train`.
- **No forbidden column bleed:** `CreditFeatureEngineer` and `validate_feature_matrix()` raise `ValueError` if `ID`, target, demographics, or unknown extra columns appear.
- **No future or target leakage:** Every engineered formula depends strictly on one client's April–September 2005 observation window.
- **Fairness preservation:** `fairness_train.csv` (`21,000 × 4`), `fairness_validation.csv` (`4,500 × 4`), and `fairness_test.csv` (`4,500 × 4`) retain `SEX`, `EDUCATION`, `MARRIAGE`, and `AGE` row-aligned with `X_*` and `y_*`. Exclusion from the primary model does **not** guarantee fairness (as demonstrated by Phase 03 proxy checks); formal held-out fairness metrics (demographic parity, TPR/FPR gaps, group calibration with `n`/CIs) will be computed separately in Phase 05+.

---

## 8. Final Processed Outputs (`data/processed/phase_04/`)

| File | Shape / Size | Intended Usage |
| --- | --- | --- |
| `X_train.csv` / `y_train.csv` | `21,000 × 43` / `21,000 × 1` | Model training, CV, and fitting preprocessing pipelines |
| `X_validation.csv` / `y_validation.csv` | `4,500 × 43` / `4,500 × 1` | Validation comparison, calibration check, threshold choice |
| `X_test.csv` / `y_test.csv` | `4,500 × 43` / `4,500 × 1` | **Quarantined:** single untouched final evaluation only |
| `fairness_{train,validation,test}.csv` | `21k / 4.5k / 4.5k × 4` | Separate audit-only demographic fairness evaluation |
| `split_manifest.json` | JSON manifest | Exact record IDs, split stats, profile overlap, quarantine policy |
| `feature_metadata.json` | JSON metadata | Feature names, counts, guarded NaNs, rejected candidates |
| `preprocessing_metadata.json` | JSON metadata | Config snapshot, checksums, package versions, smoke-check results |

---

## 9. Limitations

- Historical 2005 single-bank Taiwanese portfolio (NT\$); approved clients only.
- No predictive performance claims are made here — ablation of raw (`19`) vs. engineered (`43`) features awaits Phase 05 CV experiments.
- `PAY_* ∈ {-2, 0}` remain officially undocumented in UCI's brief `variable_info`.
- All-zero/shared profiles across splits should be reviewed during Phase 05 sensitivity testing.
