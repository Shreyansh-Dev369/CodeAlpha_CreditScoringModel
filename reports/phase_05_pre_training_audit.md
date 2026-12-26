# Phase 05 — Pre-Training Audit Report

**Project:** CodeAlpha Machine Learning Internship — Credit Scoring Model (`CodeAlpha_CreditScoringModel`)  
**Dataset:** [UCI Default of Credit Card Clients (ID: 350)](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) | **DOI:** `10.24432/C55S3H` | **License:** CC BY 4.0  
**Phase:** 05 — Baseline Machine Learning Model Development, Training & Comparative Evaluation  
**Audit Date:** 2026-12-25  
**Gate Verdict:** **PASS — Zero critical issues; safe to train baseline models on training split only.**

---

## 1. Scope of Inspection

Reviewed Phases 01–04 artifacts prior to writing any modeling code:
- Architecture & methodology docs: `docs/project_requirements.md`, `docs/ml_methodology.md`, `docs/evaluation_strategy.md`, `docs/fairness_and_limitations.md`.
- Phase 02 & 03 audits/reports: `reports/data_quality_report.md`, `reports/phase_03_eda_report.md`, `reports/phase_03_key_findings.md`.
- Phase 04 reports & configs: `configs/preprocessing.json`, `reports/phase_04_preprocessing_report.md`, `reports/phase_04_feature_engineering.md`, `reports/phase_04_pipeline_design.md`, `reports/phase_04_completion_audit.md`.
- Phase 04 split artifacts (`data/processed/phase_04/`): `X_train.csv`, `y_train.csv`, `X_validation.csv`, `y_validation.csv`, `fairness_train.csv`, `fairness_validation.csv`, `split_manifest.json`, `feature_metadata.json`, `preprocessing_metadata.json`.
- Test files & disk space (`C:` **`0.02 GB` free**, `D:` **`43.85 GB` free**).

## 2. Pre-Training Verification Matrix

| Check | Result | Verified Evidence |
| --- | --- | --- |
| Raw & validated CSV SHA-256 unchanged | **PASS** | `RAW_OK: True`, `VAL_OK: True` |
| Target column & positive class | **PASS** | `default_payment_next_month` (from raw `Y`; mirrors often use `default.payment.next.month`); `1` = default (positive), `0` = no default |
| Training set shape & class balance | **PASS** | `X_train`: `21,000 × 43`, `y_train`: `21,000 × 1`, `4,645` positives (`22.1190%`), `fairness_train`: `21,000 × 4` |
| Validation set shape & class balance | **PASS** | `X_validation`: `4,500 × 43`, `y_validation`: `4,500 × 1`, `995` positives (`22.1111%`), `fairness_validation`: `4,500 × 4` |
| Final test set status | **PASS (Untouched)** | `X_test.csv` and `y_test.csv` exist on disk (`is_file() == True`) and are **never loaded** during Phase 05 |
| Column order & feature schema | **PASS** | `list(X_train.columns) == list(X_validation.columns)` (`43` features: `19` raw + `24` engineered) |
| Forbidden columns excluded (`ID`, demographics, target) | **PASS** | `FORBIDDEN_IN_X: []` |
| Zero split ID overlap | **PASS** | `train∩val = 0`, `train∩test = 0`, `val∩test = 0` |
| Stratification preserved | **PASS** | Train `22.1190%`, Val `22.1111%`, Test manifest `22.1333%` |
| Training-only preprocessing fitting | **PASS** | `src/preprocessing/pipelines.py` builders return unfitted `Pipeline`s wrapped directly with estimators |
| Missing/guarded values | **PASS** | Guarded ratios contain `NaN` only where denominator `<= 0` (imputed strictly inside each pipeline's training fit); zero `inf` |

## 3. Experimental Guardrails Confirmed

- **Random seed:** `42`.
- **Decision threshold:** Fixed at `0.50` for all hard-label metrics in Phase 05 (no threshold tuning).
- **No hyperparameter tuning:** Fixed, defensible baseline configurations only.
- **Class weighting:** Evaluated separately as distinct baseline experiments (`*_balanced`) alongside unweighted baselines (`*_baseline`) and dummy baselines (`dummy_most_frequent`, `dummy_prior`) — zero SMOTE or resampling.
- **Cross-validation:** 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` executed strictly on **`X_train` / `y_train`**, with complete preprocessing-plus-classifier pipelines fitted inside each fold independently.
- **Zero dependency bloat:** Configuration uses stdlib JSON (`configs/model_baselines.json`) rather than adding `PyYAML`.
- **Host disk safety:** All temp dirs, matplotlib config, and Joblib artifacts stay on drive `D:`.
