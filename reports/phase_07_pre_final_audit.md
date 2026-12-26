# Phase 07 — Pre-Finalization Audit Report

**Project:** CodeAlpha Machine Learning Internship — Credit Scoring Model (`CodeAlpha_CreditScoringModel`)  
**Dataset:** [UCI Default of Credit Card Clients (ID: 350)](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) | **DOI:** `10.24432/C55S3H` | **License:** CC BY 4.0  
**Audit Date:** 2026-12-25  
**Gate Verdict:** **PASS — All Phases 01–06 verified intact; test set untouched; safe to proceed to Phase 07.**

---

## 1. End-to-End Audit Across Phases 01–06

| Phase | Artifact / Check | Result | Evidence |
| --- | --- | :---: | --- |
| Phase 01 | Architecture, `src/`, `docs/`, `pyproject.toml`, `requirements.txt` | **PASS** | Consistent modular layout and config conventions intact |
| Phase 02 | Raw & validated CSV SHA-256 integrity | **PASS** | `RAW_OK: True` (`45BCF4DF...3DD0`), `VAL_OK: True` (`53AA6200...E997`) |
| Phase 03 | EDA findings documented & reproducible | **PASS** | Non-monotonic `PAY_*`, bill collinearity, lag-1 alignment, proxy risks verified |
| Phase 04 | Splits, stateless engineering, leakage-safe pipelines | **PASS** | `X_train` (`21,000 × 43`), `X_validation` (`4,500 × 43`), `COLS_EQ: True`, `ID_OVERLAP: 0 / 0 / 0`, `FORBIDDEN_IN_X: []` |
| Phase 04 | Separate fairness metadata preserved | **PASS** | `fairness_train.csv`, `fairness_validation.csv`, `fairness_test.csv` intact |
| Phase 05 | `8` baseline models & experiments | **PASS** | Preserved untouched under `models/baseline/` and `reports/phase_05_experiments.csv` |
| Phase 06 | `6` optimized models reproduced exactly | **PASS** | All `6` bundles (`P06-01`..`P06-06`) reload and match stored validation PR-AUC (`< 1e-6`) with `test_set_touched: False` |
| Quarantine | Test dataset protection | **PASS** | `X_test.csv` and `y_test.csv` exist on disk (`is_file() == True`) and were **never loaded** in Phases 05–06 |

## 2. Candidate Summary (Validation & 5-Fold Train-Only CV Only)

| Experiment ID | Model | CV PR-AUC | CV ROC-AUC | Val PR-AUC | Val ROC-AUC | Val F1 (`0.50`) | Val Recall (`0.50`) | Val Brier | Size |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `P06-01-logreg-opt-unweighted` | LogReg (L1, unwt) | `0.5520±0.0114` | `0.7805±0.0082` | 0.5302 | 0.7704 | 0.4494 | 0.3457 | 0.1377 | `4.4 KB` |
| `P06-02-logreg-opt-balanced` | LogReg (L1, bal) | `0.5486±0.0108` | `0.7813±0.0076` | 0.5245 | 0.7719 | 0.5300 | 0.6171 | 0.1837 | `4.4 KB` |
| `P06-03-dtree-opt-unweighted` | DTree (unwt) | `0.5325±0.0064` | `0.7666±0.0106` | 0.5126 | 0.7583 | 0.4524 | 0.3508 | 0.1418 | `10.0 KB` |
| `P06-04-dtree-opt-balanced` | DTree (bal) | `0.5394±0.0108` | `0.7685±0.0111` | 0.5102 | 0.7509 | 0.4998 | 0.6271 | 0.1904 | `10.8 KB` |
| **`P06-05-rf-opt-unweighted`** | **RF (unwt, 300t, d=6)** | `0.5672±0.0127` | `0.7870±0.0099` | **`0.5577`** | **`0.7794`** | `0.4596` | `0.3518` | **`0.1358`** | `1.08 MB` |
| `P06-06-rf-opt-balanced` | RF (bal, 300t, d=6) | `0.5675±0.0129` | `0.7870±0.0103` | `0.5573` | `0.7794` | `0.5284` | `0.6040` | `0.1799` | `1.14 MB` |

## 3. Environment Warning

- **Drive `C:` reports `0.00 GB` free** (`D:` has `43.84 GB` free). All temporary files, caches, matplotlib config, and model artifacts remain strictly on drive `D:`.
- No code issues or leakage defects block Phase 07.
