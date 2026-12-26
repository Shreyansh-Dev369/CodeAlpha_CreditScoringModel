# Phase 06 — Pre-Optimization Audit Report

**Project:** CodeAlpha Machine Learning Internship — Credit Scoring Model (`CodeAlpha_CreditScoringModel`)  
**Dataset:** [UCI Default of Credit Card Clients (ID: 350)](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) | **DOI:** `10.24432/C55S3H` | **License:** CC BY 4.0  
**Phase:** 06 — Advanced Model Optimization, Hyperparameter Tuning & Performance Improvement  
**Audit Date:** 2026-12-25  
**Gate Verdict:** **PASS — All 8 Phase 05 baselines reproduced exactly; test set untouched; safe to optimize.**

---

## 1. Baseline Reproducibility Verification

Every saved Phase 05 pipeline bundle in `models/baseline/` was loaded via `load_model_bundle()` and scored on `data/processed/phase_04/X_validation.csv` (`4,500 × 43`) vs. `y_validation.csv` (`995` defaults = `22.1111%`):

| Experiment ID | Loaded & Verified? | Exact ROC-AUC Match (`< 1e-6`) | Baseline Val ROC-AUC | Baseline Val PR-AUC | Baseline Val F1 | Baseline Val Recall | Baseline Val Brier |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `P05-01-dummy-most-frequent` | Yes | **PASS** | 0.5000 | 0.2211 | 0.0000 | 0.0000 | 0.2211 |
| `P05-02-dummy-prior` | Yes | **PASS** | 0.5000 | 0.2211 | 0.0000 | 0.0000 | 0.1722 |
| `P05-03-logreg-baseline` | Yes | **PASS** | 0.7698 | 0.5277 | 0.4443 | 0.3407 | 0.1379 |
| `P05-04-logreg-balanced` | Yes | **PASS** | 0.7715 | 0.5227 | 0.5306 | 0.6181 | 0.1839 |
| `P05-05-dtree-baseline` | Yes | **PASS** | 0.7431 | 0.4961 | 0.4386 | 0.3407 | 0.1445 |
| `P05-06-dtree-balanced` | Yes | **PASS** | 0.7402 | 0.5010 | 0.5000 | 0.6000 | 0.1928 |
| `P05-07-rf-baseline` | Yes | **PASS** | 0.7758 | 0.5486 | 0.4537 | 0.3497 | 0.1367 |
| `P05-08-rf-balanced` | Yes | **PASS** | 0.7761 | 0.5499 | 0.5360 | 0.5829 | 0.1698 |

## 2. Integrity, Isolation & Environment Findings

- **Target & positive class:** `default_payment_next_month = 1` (default next month).
- **Split independence:** Train (`21,000`) and validation (`4,500`) verified non-overlapping (`0` shared IDs); `X_test.csv` and `y_test.csv` exist on disk (`is_file() == True`) and are **never loaded** during Phase 06.
- **No forbidden columns:** Zero `ID`, `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`, or target columns in `X_train` / `X_validation`.
- **Pipeline encapsulation:** Every baseline and optimized estimator wraps Phase 04 preprocessing inside a single `sklearn.pipeline.Pipeline` — zero cross-fold leakage.
- **Scikit-learn `1.10.0` API update verified:** `LogisticRegression.__init__` deprecated `C` in favor of **`alpha`** (`alpha = 1/C`) and selects L1/Elastic-Net/L2 via **`l1_ratio`** (`0.0` = L2, `0.5` = Elastic-Net, `1.0` = L1). Phase 06 uses `alpha` and `l1_ratio` directly to eliminate deprecation warnings cleanly.
- **SMOTE / `imbalanced-learn` check:** `imbalanced-learn` is **not** installed (`IMBLEARN_INSTALLED: False`). Drive `C:` has only **`0.01 GB` free** (`D:` has `43.84 GB` free). Because Phase 05 demonstrated `class_weight='balanced'` already moves default recall from `34%` to `62%` without altering ranking (`ROC-AUC`/`PR-AUC`), **SMOTE is deferred/not justified** in Phase 06 to avoid unnecessary dependencies and synthetic distortion.

## 3. Optimization Objective & Reference Anchors

- **CV selection metric (`refit`):** `average_precision` (**PR-AUC**) — threshold-free, sensitive to positive-class (`default=1`) retrieval under `3.52 : 1` imbalance.
- **Secondary CV metrics tracked per fold:** `roc_auc`, `f1`, `recall`, `precision`, `balanced_accuracy`.
- **Fixed hard-label comparison threshold:** `t = 0.50` (threshold optimization deferred to Phase 07+).
- **Key baseline weaknesses targeted:**
  1. Substantial Random Forest overfitting (`train - val` ROC-AUC gap `+0.1357` / `+0.1462`, PR-AUC gap `+0.2365` / `+0.2432`).
  2. Moderate Decision Tree overfitting (`+0.0695` / `+0.0824` ROC-AUC gap, CV recall std `±0.0411`).
  3. Unexplored regularization (`alpha`, L1/Elastic-Net) for collinear `BILL_AMT*` inside Logistic Regression.
  4. Unverified feature-set ablation (`19` raw vs. `43` engineered vs. `33` decorrelated core) and `PAY_*` ordinal vs. one-hot for trees.
