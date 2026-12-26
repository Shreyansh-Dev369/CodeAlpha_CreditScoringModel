# Phase 07 — Completion Audit

**Project:** CodeAlpha Machine Learning Internship — Credit Scoring Model (`CodeAlpha_CreditScoringModel`)  
**Phase:** 07 — Decision Threshold Optimization, Probability Calibration & Final Test Evaluation  
**Audit Date:** 2026-12-25  
**Final Verdict:** **COMPLETE & LOCKED — Ready for User Review (STOPPED before Phase 08).**

---

## 1. Phase 07 Requirement Checklist

- [x] Previous phases (01–06) audited and verified intact ([phase_07_pre_final_audit.md](phase_07_pre_final_audit.md))
- [x] Original raw and validated CSV SHA-256 checksums preserved unchanged
- [x] Train/validation/test splits confirmed disjoint on `ID` with demographics preserved separately (`fairness_*.csv`)
- [x] Final candidate selected using CV and validation only (`P06-05-rf-opt-unweighted`)
- [x] Probability calibration compared via 5-fold train-CV (`none_raw` vs. `sigmoid` vs. `isotonic`), test untouched
- [x] Validation-only threshold sweep (`0.05..0.95`, step `0.01`) + hypothetical `2:1 / 3:1 / 5:1` cost sensitivity completed (`t* = 0.29`, max F1)
- [x] Complete pipeline, calibration choice, threshold, schema, metadata, and SHA-256 frozen **before** test access
- [x] Single untouched final test evaluation executed once (`n = 4,500`, `2,000` stratified bootstrap 95% CIs) and locked via `test_evaluation_lock.json`
- [x] Complete artifact bundle serialized with Joblib and reloaded cleanly across processes (multi-threaded jitter quantified)
- [x] All `7` high-resolution visualizations generated and visually verified with zero overlap
- [x] Automated tests created/updated; Ruff, Mypy, and Pytest all pass (`exit 0`)
- [x] Comprehensive Phase 07 report, completion audit, and concise `README.md` update completed
- [x] Scope boundaries respected (no broad tuning/FE, no fairness/SHAP, no Streamlit UI/deployment, no Phase 08 work)

---

## 2. Files Created & Updated in Phase 07

### Source Code & Tests
- [src/evaluation/calibration_and_threshold.py](../src/evaluation/calibration_and_threshold.py) — quantile ECE, train-CV Platt/isotonic vs. raw comparison, threshold sweep & sensitivity scenarios, deterministic selection, stratified bootstrap CIs
- [src/evaluation/phase07_plots.py](../src/evaluation/phase07_plots.py) — `7` publication-grade PNG generators (Ruff E501 cleaned; validation threshold legend repositioned below left axis)
- [src/models/final_evaluation.py](../src/models/final_evaluation.py) — two-stage `freeze_final_model()` and SHA-256 + lock-guarded `evaluate_frozen_model_on_test()` (fixed missing `reports_dir.mkdir(parents=True, exist_ok=True)` before writing snapshot)
- [tests/test_final_evaluation_phase07.py](../tests/test_final_evaluation_phase07.py) — tests threshold sweep, ECE, bootstrap CIs, freeze-before-test enforcement, and one-shot lock enforcement

### Frozen Model Bundle (`models/final/`)
| File | Size (bytes) |
| --- | ---: |
| [final_credit_scoring_pipeline.joblib](../models/final/final_credit_scoring_pipeline.joblib) | `1,126,002` |
| [final_feature_schema.json](../models/final/final_feature_schema.json) | `1,609` |
| [final_model_config.json](../models/final/final_model_config.json) | `1,609` |
| [final_model_metadata.json](../models/final/final_model_metadata.json) | `4,482` |
| [final_test_evaluation_metrics.json](../models/final/final_test_evaluation_metrics.json) | `3,805` |
| [final_threshold_config.json](../models/final/final_threshold_config.json) | `4,893` |
| [reproducibility_config.json](../models/final/reproducibility_config.json) | `610` |
| [test_evaluation_lock.json](../models/final/test_evaluation_lock.json) | `318` |

### Metrics, Comparisons & Reports
- [reports/phase_07_pre_final_audit.md](phase_07_pre_final_audit.md)
- [reports/phase_07_final_config.json](phase_07_final_config.json)
- [reports/metrics/phase_07_calibration_comparison.csv](metrics/phase_07_calibration_comparison.csv)
- [reports/metrics/phase_07_threshold_sweep.csv](metrics/phase_07_threshold_sweep.csv)
- [reports/metrics/phase_07_threshold_sensitivity.csv](metrics/phase_07_threshold_sensitivity.csv)
- [reports/metrics/phase_07_final_test_metrics.json](metrics/phase_07_final_test_metrics.json)
- [reports/model_comparison/phase_07_cv_val_test_comparison.csv](model_comparison/phase_07_cv_val_test_comparison.csv)
- [reports/phase_07_final_evaluation_report.md](phase_07_final_evaluation_report.md)
- [reports/phase_07_completion_audit.md](phase_07_completion_audit.md)
- Updated [README.md](../README.md)

### Figures (`reports/figures/phase_07/`, all `7` visually inspected)
- `calibration_comparison_validation.png`
- `threshold_optimization_validation.png` *(regenerated from validation CSV after moving left-axis legend below chart; re-inspected clean)*
- `final_test_confusion_matrix.png`
- `final_test_roc_curve.png`
- `final_test_pr_curve.png`
- `final_test_calibration_curve.png`
- `generalization_cv_val_test.png`

---

## 3. Quality Gate & Integrity Verification Results

All checks executed on 2026-12-25 via `.venv\Scripts\python.exe` with temp/MPL caches directed to `D:\ML-01\CodeAlpha_CreditScoringModel\.tmp`:

| Check | Result | Notes |
| --- | :---: | --- |
| `ruff check .` | **PASS** (`exit 0`) | `All checks passed!` (resolved `13` E501 findings in `phase07_plots.py`) |
| `mypy src tests` | **PASS** (`exit 0`) | `Success: no issues found in 41 source files` |
| `pytest --basetemp=.tmp\pytest` | **PASS** (`exit 0`) | **`41 passed, 7 warnings in 39.96s`** (fixed missing `reports_dir.mkdir` bug) |
| Validation chart replot (CSV only) | **PASS** (`exit 0`) | Test set and `test_evaluation_lock.json` untouched |
| Raw CSV SHA-256 | **UNCHANGED** | `45BCF4DF62FF2E237A74EB155CABFB4BBBC171219A0637DAEF44FDAD07503DD0` |
| Validated CSV SHA-256 | **UNCHANGED** | `53AA6200256BE217C95EF227731905CB563907988D6E5B2C7D4647CDD88FE997` |
| Final bundle SHA-256 | **MATCH** | `B7E1E3991338C201EC8D18240B0DD9AAD6DFC40408450D31E5FB678308C85DBB` |
| Clean-process determinism check | **PASS (documented)** | `n_jobs=-1`: `MAX_ABS_DIFF = 1.1102230246251565e-16`, `ALLCLOSE_1e-14 = True`; `n_jobs=1`: exact `np.array_equal = True` |

---

## 4. Known Warnings, Unresolved Items & Readiness for Phase 08

1. **Drive `C:` free space (`0.00 GB`):** Host environment constraint outside repository control (`D:` has `43.84 GB` free). Keep `TMP`, `TEMP`, `MPLCONFIGDIR`, and `--basetemp` on `D:`.
2. **Non-blocking pytest warnings (`7` total):**
   - `1` `FutureWarning` in preserved Phase 05 test (`test_persistence_round_trip_and_tracker_csv`) from Scikit-learn `1.10.0` deprecating `LogisticRegression(C=1.0)` in favor of `alpha=1/C`. Preserved untouched to honor Phase 05 immutability.
   - `6` upstream Seaborn/Matplotlib deprecation warnings (`vert` in `boxplot`, `set_bad` in `heatmap`) from Phase 03 plot tests.
3. **Multi-threaded RF float jitter (`1.11e-16`):** Parallel `n_jobs=-1` summation order produces 1-ULP `float64` differences across runs; exact bit-for-bit reproducibility holds with `n_jobs=1`.
4. **No `.git/` repository initialized** in `D:\ML-01\CodeAlpha_CreditScoringModel`.
5. **Phase 06 CV Brier not recorded:** `generalization_cv_val_test.png` and `phase_07_cv_val_test_comparison.csv` therefore leave CV Brier blank rather than fabricating a number.
6. **Deferred items (intentionally outside Phase 07):** `core_33` feature-set retraining, demographic fairness & proxy-bias auditing (`fairness_*.csv`), SHAP/explainability, and Streamlit application.

**Readiness:** **Phase 07 is complete and locked.** Ready to proceed to **Phase 08** (fairness audit & explainability) once explicitly approved by the user.
