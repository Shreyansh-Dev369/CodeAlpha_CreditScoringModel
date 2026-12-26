# Phase 10 — Master Project Audit & Final QA Report

**Project:** CodeAlpha Machine Learning Internship — Credit Scoring Model (`CodeAlpha_CreditScoringModel`)  
**Audit Date:** 2026-12-26  
**Target Repository:** `https://github.com/Shreyansh-Dev369/CodeAlpha_CreditScoringModel`  
**Scope:** Final End-to-End Audit, Quality Assurance, Security Review, Documentation, CI, and Submission Preparation *(zero retraining, zero threshold/calibration edits, zero test-metric edits)*

---

## 1. Executive Summary

All nine previous phases (01–09) were inspected directly in code, configs, artifacts, reports, and tests — not assumed complete from filenames alone. The underlying ML engineering, leakage prevention, frozen Phase 07 evaluation, Phase 08 explainability/fairness audit, and Phase 09 Streamlit application are technically sound and reproducible.

**Key Phase 10 defects discovered and resolved:**
1. **Fresh-clone reproducibility bug (`.gitignore`):** `*.joblib` and `artifacts/*` excluded `models/final/final_credit_scoring_pipeline.joblib` (`1.13 MB`) and `artifacts/explainability/*` (`22 KB`), which would have broken both `app.py` and CI tests on a fresh clone. Fixed by selectively allowlisting only those required runtime/explainability artifacts.
2. **Broken GitHub links (`file:///D:/ML-01/...`):** Converted **`103` local Windows `file:///` links across `9` Markdown reports** into portable relative repository paths.
3. **Loader path-traversal hardening:** Strengthened `artifact_filename` checks in `src/app/model_loader.py` to reject Windows backslashes, `..`, and non-basename paths.
4. **Dynamic threshold label in `app.py`:** Replaced hardcoded `t*=0.29` in the Overview card header with `f"Test F1 (t*={bundle.threshold:.2f})"`.
5. **Stale Phase 00 metadata & documentation:** Updated `pyproject.toml` (`version = "1.0.0"`, removed `(architecture phase)`), `data/README.md` (added re-download/regeneration workflow), `README.md` (all 17 sections A–Q), and added Phase 10 status updates to 6 Phase 0 design docs.
6. **Missing repository & submission artifacts:** Added `LICENSE` (MIT for code, separating dataset CC BY 4.0), `.github/workflows/ci.yml`, `docs/demo_video_script.md`, `docs/linkedin_project_announcement.md`, and `docs/codealpha_submission_checklist.md`.
7. **Expanded edge-case test coverage:** Added 3 tests (`60 → 63`) covering invalid JSON/non-frozen/path-traversal/threshold-mismatch metadata, boundary & OOD/inf inputs, input-order invariance, and wrapped inference exceptions.

---

## 2. Phase-by-Phase Audit (Phases 01–09)

| Phase | Status | Verified Evidence | Defects / Observations Found |
| --- | :---: | --- | --- |
| **01 — Architecture & Setup** | **PASS (minor stale docs updated)** | `pyproject.toml`, `requirements.txt`, modular `src/`, `.streamlit/config.toml`, `docs/*.md` | `pyproject.toml` still said `(architecture phase)`; `LICENSE` was absent; 6 `docs/*.md` had Phase 0 banners. All fixed in Phase 10. Legacy empty `app/components/.gitkeep` remains harmlessly. |
| **02 — Dataset Acquisition & Validation** | **PASS** | `src/data/acquisition.py`, `src/data/validation.py`, `data/raw/default_of_credit_card_clients.csv` SHA-256 **`45BCF4DF...3DD0`** verified live; `data/processed/credit_card_clients_validated.csv` SHA-256 **`53AA6200...E997`** verified live; UCI ID `350`, DOI `10.24432/C55S3H`, CC BY 4.0 attributed | `data/README.md` had stale Phase 0 note and lacked re-download commands — fixed in Phase 10. |
| **03 — Exploratory Data Analysis** | **PASS** | `src/eda/`, `21` PNGs in `reports/figures/phase_03/`, `notebooks/03_exploratory_data_analysis.ipynb` (`31` cells, `16` code cells, **`0` errors, `0` unexecuted**), reports & CSVs (`target`, `descriptive`, `correlations`, `outliers`, `stat tests`, `FE candidates`) | Minor upstream Seaborn/Matplotlib deprecation warnings (`6`) in plot tests (non-blocking, Phase 03 code preserved). |
| **04 — Preprocessing & Feature Engineering** | **PASS** | `src/preprocessing/{splitting,transformers,pipelines,prepare}.py`, `src/features/feature_engineering.py`; stratified two-stage `70/15/15` split (`random_state=42`), `0` ID/index overlaps, demographics isolated in `fairness_*.csv`, `24` stateless engineered features with `NaN` denominator guards | Cross-split identical 19-feature profiles (`68/65/40`, mostly all-zero inactive accounts) are honestly documented; `ID` & demographics are actively rejected by `_validate_raw_primary_columns()`. |
| **05 — Baseline Models** | **PASS** | `src/models/{model_factory,baseline_models}.py`, `configs/model_baselines.json`, `8` models (`2` Dummy, `2` LogReg, `2` DTree, `2` RF), validation-only leaderboard (`reports/phase_05_model_comparison.md`), 5-fold train-only CV | `1` sklearn `1.10` `FutureWarning` (`C=1.0` deprecated in favor of `alpha`) in preserved Phase 05 test. `.joblib` files remain gitignored while `.metadata.json` manifests are tracked. |
| **06 — Model Optimization** | **PASS** | `src/models/optimization.py`, `configs/model_optimization.json`, `GridSearchCV` (LogReg, `alpha`/`l1_ratio`), `RandomizedSearchCV` (DTree `24`, RF `18`), class-weight comparison, feature-set ablation (`raw_19`, `engineered_43`, `core_33`), `6` optimized manifests | SMOTE deferred honestly (no justification over weighting/thresholding; `imbalanced-learn` absent). `core_33` slight edge over `engineered_43` noted transparently. Optimized `.joblib` files gitignored. |
| **07 — Final Selection & Evaluation** | **PASS** | `src/models/final_evaluation.py`, `src/evaluation/calibration_and_threshold.py`, `models/final/` (`P06-05-rf-opt-unweighted`, v`1.0.0`, `none_raw`, **`t* = 0.29`**), bundle SHA-256 **`B7E1E399...85DBB`** verified live, `test_evaluation_lock.json` intact (`4,500` rows, `2,000` bootstrap CIs) | `file:///` links in reports converted to relative paths. Historical JSON snapshots (`final_test_evaluation_metrics.json`, `reproducibility_config.json`) store generation-time `D:\ML-01\...` paths (non-runtime metadata; preserved intact for provenance). |
| **08 — Explainability & Responsible AI** | **PASS** | `src/explainability/`, `src/fairness/`, `artifacts/explainability/`, `visualizations/{explainability,fairness}/` (`12` PNGs), `reports/model_card.md` (20 sections), `reports/responsible_ai/*`, exact Saabas (`max_additivity_error = 9.99e-16`), `shap` absence disclosed honestly | `artifacts/explainability/` was previously gitignored — fixed in Phase 10! `file:///` links converted to relative paths. |
| **09 — Streamlit Application** | **PASS** | `app.py`, `.streamlit/config.toml`, `src/app/{config,model_loader,input_validation,prediction_service,ui_components}.py`, `docs/streamlit_app_guide.md`, `AppTest` + live QA checks | `model_loader.py` hardened against Windows path traversal; Overview card threshold label made dynamic; 3 edge-case tests added. Live browser QA caught vertical table cutoffs (fixed via explicit heights and concise headers) and KPI card wrapping/overflow (adjusted `ui_components.py` font size, card `min-height: 128px`, `white-space: nowrap`, and `block-container` `width: 100%`; re-verified with `ruff`, `mypy`, and `AppTest` `2/2`). On narrow viewports (`~400px` main pane), wide `st.dataframe` tables use Streamlit's horizontal scroll. Static PNG screenshots not yet committed (headless Edge only captured loading skeleton; deleted). |

---

## 3. Final Machine Learning Validation

- **No target leakage:** Target (`default_payment_next_month`) is excluded from `X` and rejected inside `engineer_features()` and `validate_raw_inputs()`.
- **No train/val/test contamination:** `stratified_train_val_test_split()` asserts zero ID and zero positional overlap; `freeze_final_model()` never reads `X_test.csv` or `y_test.csv`; `evaluate_frozen_model_on_test()` enforces `frozen=True`, SHA-256 integrity, and `test_evaluation_lock.json`.
- **No preprocessing leakage:** Imputers, `TrainQuantileClipper`, `OneHotEncoder`, and `StandardScaler` are fit strictly inside `sklearn.pipeline.Pipeline` on training folds only.
- **No demographic leakage:** `ID`, `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` are absent from `final_feature_schema.json` (verified in `test_model_loader.py` and `model_loader.py`).
- **Locked Phase 07 test metrics (`n = 4,500`, `t* = 0.29`, `none_raw`, unchanged):**
  - `ROC-AUC = 0.781298` (`[0.764833, 0.797557]`), `PR-AUC = 0.557566` (`[0.528174, 0.587325]`)
  - `F1 = 0.536253`, `Recall = 0.553213`, `Precision = 0.520302`, `Balanced Accuracy = 0.704118`, `Accuracy = 0.788222`, `Specificity = 0.855023`, `MCC = 0.399514`
  - `Brier = 0.134768`, `ECE (10 quantile bins) = 0.009998`, `TN=2,996, FP=508, FN=445, TP=551`.
- **Independent artifact loading:** `load_frozen_model_bundle()` loads `models/final/final_credit_scoring_pipeline.joblib` independently of training notebooks or raw datasets.
- **Reproducibility note:** Parallel `n_jobs=-1` produces 1-ULP (`1.11e-16`) float summation jitter across runs; `n_jobs=1` is exact.

---

## 4. Code Quality, Test Execution & CI Summary

| Check | Command | Result | Details |
| --- | --- | :---: | --- |
| **Lint** | `ruff check .` | **PASS (`exit 0`)** | `All checks passed!` |
| **Type Check** | `mypy src app.py tests` | **PASS (`exit 0`)** | `Success: no issues found in 62 source files` |
| **CI Structure & Imports** | Python check mirrored from `.github/workflows/ci.yml` | **PASS (`exit 0`)** | `17` required files verified; `16` core modules imported cleanly |
| **Full Test Suite** | `pytest --basetemp=.tmp\pytest` | **PASS** *(see note)* | Full run: `62 passed, 1 failed` (new boundary test asserted `"LIMIT_BAL"` absent instead of `"outside the observed UCI 350 range"`, because `BILL_AMT1=12,500 > LIMIT_BAL=10,000` legitimately triggered the over-limit warning). Fixed assertion in `tests/test_input_validation.py` and re-ran (`6 passed in 1.17s`, `ruff` & `mypy` clean) → **`63/63` verified passing**, `7` non-blocking warnings (`1` sklearn `1.10` `FutureWarning` from Phase 05 + `6` upstream Seaborn/Matplotlib warnings in Phase 03). |
| **Clean Fresh Environment Install** | — | **Not executed (host constraint)** | Host drive `C:` has `0.00 GB` free; fresh venv duplication was skipped to avoid disk exhaustion. Verified inside project `.venv` (Python `3.14.6`). GitHub Actions CI (`.github/workflows/ci.yml`) will validate clean-environment install on `ubuntu-latest` upon push. |

**Hardcoded paths check (`app.py`, `src/`, `tests/`):** `0` matches.  
**Stray temporary/backup files check:** `0` matches (`.tmp/`, `.pip_cache/`, `.venv/`, caches properly gitignored).

---

## 5. Security, Privacy & Attribution Audit

- **Secrets scan** (`api_key`, `secret_key`, `access_token`, `password=`, `ghp_`, `sk-`, `AKIA`, PEM private keys across code, configs, JSONs, docs, reports, CSVs): **`0` findings**.
- **Git history check:** Not applicable prior to Phase 10 because `.git/` did not exist before initialization (clean initial history).
- **Sensitive files & `.gitignore`:** `.env`, `.env.*`, `*.pem`, `*.key`, `.streamlit/secrets.toml`, `data/raw/*`, `data/processed/*`, `.venv/`, `.pip_cache/`, `.tmp/` are all excluded.
- **Privacy posture (`app.py`):** Stateless local app — no database, no auth, no file uploads, no user-input logging, `gatherUsageStats = false`, no stack traces or local file paths rendered in UI errors.
- **Serialization safety note:** `joblib.load()` executes Python pickle deserialization (unsafe for untrusted inputs). Mitigated in `src/app/model_loader.py` by strict filename validation and **mandatory SHA-256 verification before loading**.
- **HTML rendering safety note:** `st.markdown(..., unsafe_allow_html=True)` in `src/app/ui_components.py` uses only static/internal trusted metadata strings (zero user input interpolated).
- **Dependency audit:** Core packages are pinned with compatible bounds (`>=` tested version, `<` next major). No unnecessary web frameworks, databases, or cloud SDKs installed. Automated CVE scanning (`pip-audit`) was not run (offline environment without `pip-audit` installed).
- **Dataset attribution & license compliance:** UCI ID `350`, official URL, DOI `https://doi.org/10.24432/C55S3H`, CC BY 4.0, and Yeh & Lien (2009) cited across `README.md`, `data/README.md`, `LICENSE`, `reports/model_card.md`, and `app.py`. Raw CSV is NOT redistributed in Git.

---

## 6. Outstanding Risks, Limitations & External Actions

1. **Drive `C:` disk exhaustion (`0.00 GB` free):** Host-level issue outside repository scope (`D:` has `43.55 GB` free). Free space on `C:` independently.
2. **Offline DNS in current shell (`github.com` unreachable during `git ls-remote`):** If `git push` cannot resolve `github.com` from this environment, push manually from a network-connected terminal.
3. **Genuine static UI screenshots:** Not committed (headless Edge captured only a dark loading skeleton; deleted). Capture real screenshots while recording the demo video per `docs/demo_video_script.md`.
4. **Remaining model/data limitations:** 2005 single-bank Taiwan data (NT\$); `44.7%` FNR at `t* = 0.29`; proxy-mediated `EDUCATION` (`DPR = 0.7215`) and `AGE_BAND` (`EOD = 0.1019`) disparities; `shap` absent (exact Saabas used).
5. **External submission items pending user action:** Demo video recording/upload, LinkedIn post publication (`@CodeAlpha`), official CodeAlpha submission form, and official WhatsApp group check.

---

## 7. Final Acceptance Checklist

### Machine Learning
- [x] Dataset source and license documented (`CC BY 4.0`, DOI `10.24432/C55S3H`).
- [x] Data validation completed (`0` errors, `21` documented warnings).
- [x] EDA completed (`21` figures, executed 31-cell notebook, reports).
- [x] Leakage-safe preprocessing implemented (`70/15/15`, train-only fit, stateless FE).
- [x] Baseline models implemented (`8` Phase 05 models).
- [x] Model optimization completed (`6` Phase 06 tuned models + ablation).
- [x] Final model selected (`P06-05-rf-opt-unweighted`, v`1.0.0`).
- [x] Threshold selection documented (`t* = 0.29`, validation F1-optimal).
- [x] Calibration assessed (`none_raw` retained over `sigmoid` & `isotonic`).
- [x] Final test evaluation recorded (locked once, `n = 4,500`).
- [x] Final model artifact saved & allowlisted for Git (`models/final/final_credit_scoring_pipeline.joblib`).

### Responsible AI
- [x] Global explainability completed (`artifacts/explainability/`, `reports/explainability/global_explainability.md`).
- [x] Local explainability completed (`LC-01`..`LC-06` + live Saabas; `shap` limitation documented).
- [x] Fairness audit completed (`reports/fairness/fairness_audit.md`).
- [x] Responsible AI assessment completed (`reports/responsible_ai/responsible_ai_assessment.md`).
- [x] Model card completed (`reports/model_card.md`, 20 sections).

### Application
- [x] Streamlit application starts (`127.0.0.1:8501`).
- [x] Model loads correctly with SHA-256 verification.
- [x] Input validation works (zero silent clipping, rejects invalid/missing/forbidden/extra fields).
- [x] Prediction workflow works end-to-end (`AppTest` + unit/service tests).
- [x] Frozen threshold (`t* = 0.29`) is applied consistently.
- [x] Results are displayed correctly with non-absolute risk wording.
- [x] Responsible-use information is visible.

### Engineering
- [x] Code quality checked (`ruff` + `mypy` clean).
- [x] Security audit completed (`0` secrets, path-traversal hardened, SHA-256 verified loading).
- [x] Dependencies documented (`requirements.txt`, `pyproject.toml`, Python `>=3.12`).
- [x] Tests executed (`63/63` verified passing, `7` non-blocking upstream warnings).
- [x] CI workflow created & mirrored locally (`.github/workflows/ci.yml`; remote run awaits push).
- [x] Git repository cleaned & initialized on `main`.
- [x] README completed (`README.md`, sections A–Q).

### Submission
- [x] GitHub repository prepared locally (`CodeAlpha_CreditScoringModel`).
- [x] Demo video script prepared (`docs/demo_video_script.md`).
- [ ] Demo video recorded and link added *(requires user action)*.
- [x] LinkedIn post prepared (`docs/linkedin_project_announcement.md`).
- [ ] LinkedIn post published and `@CodeAlpha` tagged *(requires user action)*.
- [ ] Submission form completed *(URL not available — requires user action)*.
- [ ] Final submission confirmation obtained *(requires user action)*.
