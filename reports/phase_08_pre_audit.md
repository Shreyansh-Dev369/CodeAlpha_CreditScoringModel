# Phase 08 — Pre-Execution Audit Report

**Project:** CodeAlpha Machine Learning Internship — Credit Scoring Model (`CodeAlpha_CreditScoringModel`)  
**Phase:** 08 — Model Explainability, Fairness Audit & Responsible AI Assessment  
**Audit Date:** 2026-12-25  
**Gate Verdict:** **PASS — Frozen model, schema, test metrics, and demographic alignments verified; no retraining or modification needed.**

---

## 1. Phases 01–07 Integrity Verification

| Check | Status | Observed Evidence |
| --- | :---: | --- |
| Phase 01–02 dataset checksums | PASS | Raw CSV `45BCF4DF...3DD0`; validated CSV `53AA6200...E997` |
| Phase 03–04 EDA & preprocessing | PASS | `43` model features (`19` raw financial + `24` stateless engineered); `ID` & demographics excluded |
| Phase 05–06 baselines & optimization | PASS | Preserved untouched in `models/baseline/` (`8`) and `models/optimized/` (`6`) |
| Phase 07 frozen artifact SHA-256 | PASS | `models/final/final_credit_scoring_pipeline.joblib` matches `B7E1E3991338C201EC8D18240B0DD9AAD6DFC40408450D31E5FB678308C85DBB` |
| Frozen pipeline structure | PASS | `ColumnTransformer` (`SimpleImputer` only; `43` numeric columns 1-to-1, no OHE/scaling) → `RandomForestClassifier` (`300` trees, `max_depth=6`, `criterion="entropy"`) |
| Frozen threshold & calibration | PASS | `selected_threshold = 0.29`, `calibration_method = "none_raw"` |
| Phase 07 test lock | PASS | `models/final/test_evaluation_lock.json` exists (`locked = true`, `n = 4,500`) |
| Demographic row alignment | PASS | Verified exact equality of `fairness_{train,validation,test}.csv`, `y_*.csv`, and `X_*.csv["LIMIT_BAL"]` against `credit_card_clients_validated.csv` indexed by `split_manifest.json["record_ids"]` |
| Absent / small demographic codes in test | NOTE | `EDUCATION=0` has `0` rows in test; `EDUCATION=4` (`n=20`), `5` (`n=40`), `6` (`n=8`), `MARRIAGE=0` (`n=8`), `3` (`n=46`) are flagged as small-sample (`n<100` or `pos/neg<20`) |

## 2. Environment & Explainability Method Selection

- **Drive `C:` reports `0.00 GB` free** (`D:` has `43.83 GB` free).
- **`shap` package check:** `MISSING` in `.venv`. Installing `shap` (and transitive numerical/LLVM dependencies) was deliberately **skipped** to avoid mutating the frozen Python environment or writing to the constrained system drive.
- **Methodological substitute selected:**
  1. **Permutation Feature Importance** (`10` repeats, `random_state=42`, PR-AUC & ROC-AUC) on **held-out validation (`n = 4,500`)** — keeps `X_test` untouched for interpretation.
  2. **Grouped Permutation Importance** across 8 non-overlapping correlated feature families.
  3. **Model-specific Entropy MDI (`feature_importances_`)** reported side-by-side to expose correlation/cardinality bias.
  4. **Exact pure-NumPy Saabas tree-path decomposition** across all `300` trees (`base_value + sum(contrib) == predict_proba(X)[:, 1]`), used for global mean `|contribution|` and 6 anonymized local validation examples (`VAL-IDX-xxxx`). Differences vs. coalition-averaged TreeSHAP are documented transparently.

## 3. Immutability & Scope Commitment

- `models/final/final_credit_scoring_pipeline.joblib`, `final_threshold_config.json`, `final_test_evaluation_metrics.json`, `reports/metrics/phase_07_final_test_metrics.json`, and `test_evaluation_lock.json` are **read-only**.
- Fairness auditing scores `X_test.csv` and `X_validation.csv` read-only with the frozen pipeline and **asserts exact reproduction** of Phase 07's locked test confusion matrix (`TN=2996, FP=508, FN=445, TP=551`) and headline metrics.
- No demographics enter `X`, no fairness post-processing alters predictions, and no Phase 09 UI/deployment code is added.
