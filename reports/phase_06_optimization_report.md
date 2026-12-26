# Phase 06 — Model Optimization Report

**Project:** CodeAlpha Machine Learning Internship — Credit Scoring Model (`CodeAlpha_CreditScoringModel`)  
**Dataset:** [UCI Default of Credit Card Clients (ID: 350)](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) | **DOI:** `10.24432/C55S3H` | **License:** CC BY 4.0  
**Scope:** Controlled hyperparameter tuning, class-imbalance comparison, feature-set ablation, CV stability analysis, and read-only probability-quality diagnostics. **Final test set remains untouched; thresholds remain fixed at `t = 0.50`.**

---

## 1. Initial Audit & Objectives

The pre-optimization audit ([phase_06_pre_optimization_audit.md](phase_06_pre_optimization_audit.md)) confirmed exact reproduction (`< 1e-6` ROC-AUC tolerance) of all `8` Phase 05 baseline bundles in `models/baseline/`, intact test-set quarantine (`X_test.csv`/`y_test.csv` never loaded), and `scikit-learn 1.10.0`'s updated `LogisticRegression(alpha=..., l1_ratio=...)` API.

- **Positive class:** `default_payment_next_month = 1`.
- **CV selection metric (`refit`):** **`average_precision` (`PR-AUC`)** — threshold-free metric suited to `3.52 : 1` imbalance.
- **Secondary CV metrics:** `roc_auc`, `f1`, `recall`, `precision`, `balanced_accuracy`.
- **Comparison threshold:** Fixed `t = 0.50` (threshold optimization deferred to Phase 07+).

---

## 2. Search Strategy & Hyperparameter Spaces

All searches ran **strictly on `X_train` / `y_train` (`21,000 × 43`)** with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and complete preprocessing-plus-classifier `Pipeline`s inside every fold (zero fold leakage):

| Experiment ID | Method | Candidates | Total Fits | Key Search Space |
| --- | --- | ---: | ---: | --- |
| `P06-01-logreg-opt-unweighted` | `GridSearchCV` | `11` | `55` | `lbfgs`/`l1_ratio=0`: `alpha∈[0.1,1,10,50,100]`; `saga`/`l1_ratio∈[0.5,1.0]`: `alpha∈[1,10,50]` (`class_weight=None`) |
| `P06-02-logreg-opt-balanced` | `GridSearchCV` | `11` | `55` | Same valid space with `class_weight='balanced'` |
| `P06-03-dtree-opt-unweighted` | `RandomizedSearchCV` | `24` | `120` | `criterion∈[gini,entropy]`, `max_depth∈[4,5,6,8,10]`, `min_split∈[20,40,80]`, `min_leaf∈[10,25,50,80]`, `max_features∈[None,sqrt,0.6]`, `ccp_alpha∈[0,2e-4,5e-4,1e-3,2e-3]` |
| `P06-04-dtree-opt-balanced` | `RandomizedSearchCV` | `24` | `120` | Same space with `class_weight='balanced'` |
| `P06-05-rf-opt-unweighted` | `RandomizedSearchCV` | `18` | `90` | `n_estimators∈[200,300]`, `criterion∈[gini,entropy]`, `max_depth∈[6,8,10,12]`, `min_split∈[10,20,40]`, `min_leaf∈[5,10,20,35]`, `max_features∈[sqrt,log2,0.25,0.4]`, `bootstrap=True` |
| `P06-06-rf-opt-balanced` | `RandomizedSearchCV` | `18` | `90` | Same space with `class_weight='balanced'` |

Zero warnings occurred across all `6` searches (`LogisticRegression` updated to `alpha`/`l1_ratio`, clearing sklearn `1.10.0`'s `FutureWarning`!).

---

## 3. Actual Cross-Validation & Validation Results

Source: [phase_06_optimization_experiments.csv](phase_06_optimization_experiments.csv) (`n_val = 4,500`, `t = 0.50`):

| Model | CV PR-AUC | CV ROC-AUC | Val Prec. | Val Recall | Val F1 | Val ROC-AUC | Val PR-AUC | Val Bal. Acc | Val Brier | Size | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LogReg (opt, unwt)` | `0.5520 ± 0.0114` | `0.7805 ± 0.0082` | 0.6418 | 0.3457 | 0.4494 | 0.7704 | 0.5302 | 0.6455 | 0.1377 | `4.4 KB` | `107.2s` |
| `LogReg (opt, bal)` | `0.5486 ± 0.0108` | `0.7813 ± 0.0076` | 0.4644 | **0.6171** | **0.5300** | 0.7719 | 0.5245 | **0.7075** | 0.1837 | `4.4 KB` | `133.8s` |
| `DTree (opt, unwt)` | `0.5325 ± 0.0064` | `0.7666 ± 0.0106` | 0.6369 | 0.3508 | 0.4524 | 0.7583 | 0.5126 | 0.6470 | 0.1418 | `10.0 KB` | `55.5s` |
| `DTree (opt, bal)` | `0.5394 ± 0.0108` | `0.7685 ± 0.0111` | 0.4154 | **0.6271** | 0.4998 | 0.7509 | 0.5102 | 0.6883 | 0.1904 | `10.8 KB` | `46.9s` |
| `RF (opt, unwt)` | `0.5672 ± 0.0127` | `0.7870 ± 0.0099` | **0.6629** | 0.3518 | 0.4596 | **0.7794** | **0.5577** | 0.6505 | **0.1358** | `1.08 MB` | `458.3s` |
| `RF (opt, bal)` | **`0.5675 ± 0.0129`** | **`0.7870 ± 0.0103`** | 0.4695 | 0.6040 | 0.5284 | **0.7794** | 0.5573 | 0.7051 | 0.1799 | `1.14 MB` | `401.4s` |

![CV Stability Boxplot](figures/phase_06/cv_stability_boxplot.png)
![Optimized Train vs Validation](figures/phase_06/train_vs_validation_comparison.png)

---

## 4. Class Imbalance Experiments (A vs. B vs. C)

- **Experiment A (Original class distribution, unweighted):** Strongest probability quality (`Brier = 0.1358` RF, `0.1377` LogReg, `0.1418` DTree), highest precision (`0.6369`–`0.6629`), but low default recall (`0.3457`–`0.3518`) at fixed `t = 0.50`.
- **Experiment B (`class_weight='balanced'`):** Raises `t = 0.50` recall to **`0.6040`–`0.6271`** and F1 to **`0.4998`–`0.5300`**, leaves ranking (`ROC-AUC`/`PR-AUC`) essentially identical (`±0.006`), and **severely shifts predicted probabilities upward** (mean `p ≈ 0.42–0.43` vs. `0.2211` true base rate → Brier worsens to `0.1799`–`0.1904`, worse than `Dummy(prior)`'s `0.1722`!).
- **Experiment C (SMOTE / Resampling):** **Not run / deferred.** `imbalanced-learn` is not installed (`C:` has `0.01 GB` free), and Experiments A & B demonstrate ranking quality is unaffected by class reweighting — **unweighted probabilities + threshold tuning in Phase 07** is cleaner, better-calibrated, and avoids synthetic distortion.

---

## 5. Controlled Feature-Set Ablation (`raw_19` vs. `engineered_43` vs. `core_33` + Tree OHE)

Source: [phase_06_feature_ablation.csv](metrics/phase_06_feature_ablation.csv) (5-fold train-only CV, fixed `alpha=1.0` L2 for LogReg and `200t, depth=10, min_leaf=10` for RF):

| Ablation ID | Family | Feature Set | `PAY_*` Enc. | Cols | CV PR-AUC | CV ROC-AUC | Val PR-AUC | Val ROC-AUC | Val F1 | Val Brier |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `AB-LR-raw19` | LogReg | `raw_19` | onehot | 19 | `0.5506 ± 0.0155` | `0.7742 ± 0.0110` | 0.5300 | 0.7643 | 0.4551 | 0.1384 |
| `AB-LR-eng43` | LogReg | `engineered_43` | onehot | 43 | `0.5505 ± 0.0132` | **`0.7801 ± 0.0093`** | 0.5277 | 0.7698 | 0.4443 | 0.1379 |
| `AB-LR-core33` | LogReg | **`core_33`** | onehot | 33 | **`0.5516 ± 0.0132`** | `0.7798 ± 0.0090` | 0.5299 | **`0.7707`** | 0.4449 | **`0.1377`** |
| `AB-RF-raw19-ord` | RF | `raw_19` | ordinal | 19 | `0.5584 ± 0.0139` | `0.7820 ± 0.0101` | 0.5431 | 0.7738 | 0.4500 | 0.1368 |
| `AB-RF-eng43-ord` | RF | `engineered_43` | ordinal | 43 | `0.5646 ± 0.0161` | `0.7865 ± 0.0108` | 0.5520 | 0.7784 | 0.4546 | 0.1362 |
| `AB-RF-core33-ord` | RF | **`core_33`** | ordinal | 33 | **`0.5663 ± 0.0140`** | `0.7876 ± 0.0098` | **`0.5552`** | **`0.7790`** | 0.4568 | **`0.1360`** |
| `AB-RF-eng43-ohe` | RF | `engineered_43` | onehot | 43 | `0.5644 ± 0.0133` | **`0.7878 ± 0.0102`** | 0.5542 | 0.7788 | **`0.4597`** | **`0.1360`** |

**Interpretation:** Phase 04's engineered features lift RF PR-AUC cleanly (`0.5431` → `0.5520`, `+0.0089`) and LogReg ROC-AUC (`0.7643` → `0.7698`, `+0.0055`). Dropping the `10` collinear raw lag columns (`BILL_AMT2..6`, `PAY_AMT2..6`) in **`core_33`** improves BOTH families slightly further (`RF` Val PR-AUC **`0.5552`**, `LogReg` Val ROC-AUC **`0.7707`**, lower Brier & smaller CV std!), consistent with L1 winning GridSearchCV for LogReg. For RF, one-hot `PAY_*` yields virtually identical ranking to ordinal `PAY_*` (`0.5542` vs `0.5520`, within fold noise).

---

## 6. Generalization & Probability Quality Analysis

- **Dramatic overfitting reduction:**
  - `RF (unweighted)`: ROC-AUC gap dropped **`+0.1357 → +0.0323`** (**-76%**) and PR-AUC gap dropped **`+0.2365 → +0.0518`** (**-78%**), while artifact size shrank **`80%`** (`5.36 MB → 1.08 MB`, `217,364 → 31,160` nodes!).
  - `RF (balanced)`: ROC-AUC gap dropped **`+0.1462 → +0.0337`** and PR-AUC gap dropped **`+0.2432 → +0.0512`**.
  - `DTree (unweighted)`: ROC-AUC gap **`+0.0695 → +0.0516`**, PR-AUC gap **`+0.1183 → +0.0800`**, CV PR-AUC std fell **`±0.0185 → ±0.0064`**.
  - `LogReg`: remained remarkably tight (`+0.0151–0.0155` ROC-AUC gap).
- **Probability quality (read-only diagnostic; NO calibration fitted yet):** Source [phase_06_probability_quality.csv](metrics/phase_06_probability_quality.csv). True validation base rate = **`0.2211`**.
  - Unweighted models are **already well aligned** with the diagonal: `RF (opt, unwt)` mean `0.2201` (Brier **`0.1358`**), `LogReg (opt, unwt)` mean `0.2202` (Brier `0.1377`), `DTree (opt, unwt)` mean `0.2210` (Brier `0.1418`).
  - Balanced models are **strongly miscalibrated upward** (`mean 0.4197–0.4293`, Brier `0.1799–0.1904`).

![Generalization Gap Comparison](figures/phase_06/generalization_gap_comparison.png)
![Read-Only Probability Quality Diagnostic](figures/phase_06/calibration_and_prob_quality.png)

---

## 7. Limitations

- Historical single-bank 2005 Taiwan dataset (NT\$); not generalizable to modern lending.
- Search budgets were intentionally economical (`11`–`24` candidates) and run on `engineered_43`; testing `core_33` with the tuned RF hyperparameters is noted as a clean Phase 07 candidate before final test evaluation.
- Hard-label metrics remain at fixed `t = 0.50`; threshold optimization, formal calibration checks, fairness evaluation, and single untouched test scoring await later phases.
