# Phase 05 — Completion Audit Report

**Project:** CodeAlpha Machine Learning Internship — Credit Scoring Model (`CodeAlpha_CreditScoringModel`)  
**Phase:** 05 — Baseline Machine Learning Model Development, Training & Comparative Evaluation  
**Completion Date:** 2026-12-25  
**Ready for User Review & Approval:** **YES** *(stopped before Phase 06; zero tuning, zero threshold optimization, zero final test evaluation)*

---

## 1. Completion Checklist

- [x] Phases 01–04 inspected (`reports/phase_05_pre_training_audit.md`).
- [x] Train (`21,000 × 43`) and validation (`4,500 × 43`) splits verified; forbidden columns absent.
- [x] Final test set (`X_test.csv`, `y_test.csv`) **never loaded or evaluated** (`test_set_loaded_or_evaluated: false`).
- [x] `2` Dummy baselines (`most_frequent`, `prior`), `2` Logistic Regression (`unweighted`, `balanced`), `2` Decision Tree (`depth=8`, `unweighted`, `balanced`), and `2` Random Forest (`200` trees, `depth=12`, `unweighted`, `balanced`) trained cleanly.
- [x] Every model integrates Phase 04 preprocessing inside a single `sklearn.pipeline.Pipeline`.
- [x] Primary & supplemental metrics (prob-based separated from `t = 0.50` hard-label metrics) + confusion matrices computed on train & validation.
- [x] 5-fold `StratifiedKFold` CV executed on training set ONLY (fresh complete pipeline per fold).
- [x] Class-imbalance effects and train–validation overfitting gaps analyzed.
- [x] All `16` split rows recorded in `reports/phase_05_experiments.csv`.
- [x] All `8` complete Joblib pipelines + JSON metadata manifests saved under `models/baseline/`.
- [x] `8` high-resolution comparison charts generated under `reports/figures/phase_05/` and visually inspected.
- [x] Documentation (`baseline_model_report`, `model_comparison`, `model_registry`, `completion_audit`) completed.
- [x] All `37` Pytest tests, Ruff, and Mypy pass cleanly.
- [x] No hyperparameter tuning, threshold optimization, SMOTE, explainability dashboards, fairness audit scoring, Streamlit app, or raw-data changes performed.

---

## 2. Files Created in Phase 05

- **Config:** `configs/model_baselines.json`
- **Source modules:** `src/evaluation/{__init__,metrics,model_comparison}.py`, `src/experiments/{__init__,experiment_tracker}.py`, `src/utils/{__init__,model_persistence}.py`, `src/models/{__init__,model_factory,baseline_models}.py`
- **Tests:** `tests/test_baseline_models_phase05.py` (`4` offline test suites)
- **Artifacts (`models/baseline/`):** `8` `.joblib` bundles + `8` `.metadata.json` manifests (total Joblib footprint ~`11.4 MB`)
- **Tables & JSON:** `reports/phase_05_experiments.csv`, `reports/model_comparison/phase_05_{train,validation}_comparison.csv`, `reports/metrics/phase_05_cv_results.csv`, `reports/metrics/phase_05_baseline_summary.json`
- **Figures (`reports/figures/phase_05/`, 8 PNGs):** `accuracy_comparison.png`, `precision_comparison.png`, `recall_comparison.png`, `f1_comparison.png`, `roc_auc_comparison.png`, `pr_auc_comparison.png`, `confusion_matrices.png`, `train_vs_validation_comparison.png`
- **Reports:** `reports/phase_05_pre_training_audit.md`, `reports/phase_05_baseline_model_report.md`, `reports/phase_05_model_comparison.md`, `reports/phase_05_model_registry.md`, `reports/phase_05_completion_audit.md`

---

## 3. Verification Results

| Check | Result | Evidence |
| --- | --- | --- |
| `python -m src.models.baseline_models` | **PASS** | `8` models trained + 5-fold train-only CV + `8` figures + `16` tracker rows; `test_touched=False` |
| `pytest --basetemp=.tmp/pytest` | **PASS** | `37 passed, 7 warnings in 19.20s` (`6` upstream seaborn warnings + `1` sklearn 1.10 `C` deprecation warning) |
| `ruff check .` | **PASS** | `All checks passed!` |
| `mypy src tests` | **PASS** | `Success: no issues found in 34 source files` |
| Visual inspection of Phase 05 charts | **PASS** | Fixed legend overlap (`roc_auc_comparison.png`, `f1_comparison.png`) & widened left label margins; re-rendered all 8 charts |

---

## 4. Outstanding Issues & Notes for Phase 06

- **Scikit-learn `1.10.0` API warning:** `LogisticRegression(C=1.0)` raises `FutureWarning` recommending `alpha=1/C` (deprecated in 1.10, removal in 1.14). Update to `alpha` in Phase 06.
- **Random Forest overfitting:** Both RF baselines show `+0.136–0.146` ROC-AUC and `+0.237–0.243` PR-AUC train–val gaps at `max_depth=12`. Tune depth/leaf/feature subsampling in Phase 06.
- **Class-weight calibration shift:** `class_weight='balanced'` lifts recall dramatically at `t=0.50` but worsens Brier score (`+0.033–0.048`); compare against unweighted + calibration + validation threshold tuning in Phase 06.
- **Feature-set & duplicate sensitivity:** Run Phase 06 training-CV ablations for `19`-raw vs. `43`-engineered, `PAY_*` ordinal vs. one-hot (trees), and deduplicated repeated profiles.
- **Critical host disk warning:** Drive `C:` remains at **`0.02 GB` free** — keep all caches/temp/artifacts on `D:`.

---

## 5. Approval Gate

Phase 05 is **complete, verified, and ready for user review**. Final test set remains untouched. Stopping here and awaiting explicit approval before beginning Phase 06 (hyperparameter tuning, ablation, calibration, and threshold selection).
