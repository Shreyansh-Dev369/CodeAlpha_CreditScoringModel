# Machine Learning Methodology & Model Development Plan

> **Status Update (Phase 10 — Final):** Originally authored as the Phase 00 design plan. For executed results and final frozen model details, see [../reports/phase_04_preprocessing_report.md](../reports/phase_04_preprocessing_report.md), [../reports/phase_06_optimization_report.md](../reports/phase_06_optimization_report.md), [../reports/phase_07_final_evaluation_report.md](../reports/phase_07_final_evaluation_report.md), and [../reports/model_card.md](../reports/model_card.md).

---

## 1. Feature Sets

All primary models exclude `ID` and the 4 demographic columns (`SEX`, `EDUCATION`, `MARRIAGE`, `AGE`). Compare via **training-only CV**:

- **Feature Set A (Raw Financial — 19 features):** `LIMIT_BAL`, `PAY_0`, `PAY_2`–`PAY_6`, `BILL_AMT1`–`BILL_AMT6`, `PAY_AMT1`–`PAY_AMT6`.
- **Feature Set B (Raw + Engineered Financial Features):** Feature Set A plus validated domain features below (kept only if CV ablation justifies inclusion).

## 2. EDA Plan (Planned Notebook 02)

Overview, schema/duplicates audit, target imbalance (`22.12%` default), univariate skew/outliers (negative bills, zero activity), repayment transitions (`PAY_6 → PAY_0`) & empirical default rate per status code, Spearman/Pearson correlation & collinearity, utilization/over-limit patterns, monthly stability (Apr–Sep 2005), and a strictly separated audit-only demographic subsection.

## 3. Data Preprocessing Pipeline

Built with `sklearn.pipeline.Pipeline` + `ColumnTransformer`, **fit on training data only**:

| Feature Group | Logistic Regression | Decision Tree / Random Forest |
| --- | --- | --- |
| Monetary (`LIMIT_BAL`, `BILL_AMT1`–`6`, `PAY_AMT1`–`6`) | `SimpleImputer(median)` → optional signed-log (`sign(x)*log1p(|x|)`) → `StandardScaler()` | `SimpleImputer(median)` (scale-invariant) |
| Repayment status (`PAY_0`, `PAY_2`–`6`) | `SimpleImputer(most_frequent)` → **`OneHotEncoder(handle_unknown="ignore")`** (non-monotonic risk verified!) | Ordinal integer preservation (+ compare one-hot in CV) with mode imputation |
| Engineered counts / ratios | Median imputation → `StandardScaler()` (ratios guarded/capped using train-only stats if needed) | Median imputation |

- Defensive `SimpleImputer` protects inference despite 0 missing values in raw data.
- Pandas 3.x safe: no chained indexing; use `.loc`, `.assign`, or NumPy arrays.
- Duplicates: do not blindly drop inactive identical profiles (`97/108`); run a training-only sensitivity check comparing all rows vs. deduplicated `(23 features + Y)` copies and inspect cross-split profile overlap.

## 4. Candidate Engineered Features (Stateless, Zero-Leakage)

| Feature | Formula | Rationale | Edge-Case / Div-by-Zero Guard |
| --- | --- | --- | --- |
| `total_bill_amt` | `sum(BILL_AMT1..6)` | 6-month total billed exposure | Finite sum; keeps negative credits |
| `total_pay_amt` | `sum(PAY_AMT1..6)` | 6-month total paid | Finite sum (`>= 0`) |
| `avg_pay_amt` | `mean(PAY_AMT1..6)` | Typical monthly payment | Do not pair with `total_pay_amt` in LR (exact collinearity!) |
| `max_pay_delay` | `max(PAY_0, PAY_2..6)` | Worst status in window | Integer `-2..8` |
| `num_delayed_months` | `count(PAY_t >= 1)` | Any delinquency count | Integer `0..6` |
| `num_severe_delay_months` | `count(PAY_t >= 2)` | Severe delinquency count (risk jumps at `2+`) | Integer `0..6` |
| `recent_delay_flag` | `int(PAY_0 >= 1)` | Latest month delinquency | Binary `{0, 1}` |
| `utilization_m1` | `BILL_AMT1 / LIMIT_BAL` | Current utilization proxy (do not blindly clip >1) | Guard `LIMIT_BAL <= 0` → `NaN` |
| `avg_utilization` | `mean(BILL_AMT1..6) / LIMIT_BAL` | Average utilization proxy | Guard `LIMIT_BAL <= 0` → `NaN` |
| `over_limit_months` | `count(BILL_AMT_t > LIMIT_BAL)` | Repeated over-limit events (`798–2,115`/mo) | Integer `0..6` |
| `lagged_pay_to_bill_ratio` | `mean/median(PAY_AMT_t / BILL_AMT_(t+1))`, `t=1..5` | **Lag-aligned** coverage (Sep pay vs Aug bill) | Skip/set `NaN` where `BILL_AMT_(t+1) <= 0` |
| `total_pay_to_bill_ratio` | `total_pay_amt / max(total_bill_amt, 0)` | Overall 6-month repayment ratio | If `total_bill_amt <= 0`, `NaN` + `all_zero_bill_flag`; optional train-only upper cap |
| `all_zero_bill_flag` | `int(all(BILL_AMT1..6 == 0))` | Flags inactive accounts (`866` rows) | Binary `{0, 1}` |
| `num_zero_pay_months` | `count(PAY_AMT_t == 0)` | Zero-payment frequency | Integer `0..6` |
| `pay_status_std` | `std(PAY_0, PAY_2..6)` | Repayment consistency | Finite |

*Restraint:* Do not invent income, debt-to-income, or credit-score features unsupported by the dataset.

## 5. Stratified Dataset Split & CV

- `RANDOM_STATE = 42`.
- **Train (`70%`):** `21,000` rows (`~4,645` defaults).
- **Validation (`15%`):** `4,500` rows (`~995` defaults).
- **Final Test (`15%`):** `4,500` rows (`~995` defaults) — **quarantined**, evaluated exactly once after final model & threshold selection.
- **Model selection / tuning:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the training split only.

## 6. Candidate Models

| Model | Intuition | Mechanism | Pros | Cons | Preprocessing | Tuning Plan |
| --- | --- | --- | --- | --- | --- | --- |
| **1. Dummy Classifier** | Prior baseline | Majority / stratified random | Sanity floor; exposes Accuracy paradox (`77.88%`) | No discrimination (`AUC = 0.50`) | Minimal | None |
| **2. Logistic Regression** | Linear log-odds (`logit(p) = b0 + b·x`) | Regularized cross-entropy minimization | Interpretable, fast, well-calibrated log-odds | Linear boundary; collinearity/scaling sensitive | Impute + optional signed-log + `StandardScaler` + `OneHotEncoder(PAY_*)` | `GridSearchCV`: `C`, penalty/`l1_ratio`, `class_weight` |
| **3. Decision Tree** | Recursive partitioning | Gini/entropy greedy axis splits | Non-linear, readable rules, scale-invariant | High variance, coarse probabilities | Impute; compare ordinal vs. one-hot `PAY_*` | `Grid/RandomizedSearchCV`: `max_depth`, `min_samples_leaf`, `min_samples_split`, `criterion`, `ccp_alpha`, `class_weight` |
| **4. Random Forest** | Bagged tree ensemble | Bootstrap + random feature subsets; averaged probs | Strong tabular accuracy, lower variance, outlier-robust | Less interpretable, slower, prob compression | Impute; compare ordinal vs. one-hot `PAY_*` | `RandomizedSearchCV`: `n_estimators` (`200–600`), `max_depth`, `min_samples_leaf`, `max_features`, `class_weight` |

## 7. Class Imbalance & SMOTE Policy

- Imbalance is moderate (**3.52 : 1**, `22.12%` default).
- Evaluate `class_weight=None` vs. `"balanced"` (and validation threshold tuning) **first**. Note `"balanced"` shifts probability calibration upward and requires calibration inspection.
- **Do not apply SMOTE by default.** Only test SMOTE via `imblearn.pipeline.Pipeline` strictly inside CV training folds if validation PR-AUC/Recall shows clear justification.