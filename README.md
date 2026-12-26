# Credit Scoring Model (`CodeAlpha_CreditScoringModel`)

![Python](https://img.shields.io/badge/Python-3.14.6%20(%3E%3D3.12)-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-1.10.0-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.69.0-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)
![Dataset: CC BY 4.0](https://img.shields.io/badge/Dataset%20License-CC%20BY%204.0-lightgrey.svg)

An educational, reproducible, leakage-safe machine learning project built for the **CodeAlpha Machine Learning Internship (ML-01: Credit Scoring Model)**. The system estimates next-month credit card default risk using 19 historical financial and repayment attributes plus 24 stateless engineered features, excluding customer identifiers and demographic attributes from prediction, and serves results through a local 6-page **Streamlit** application (**Credit Risk Studio**).

> **Educational Disclaimer:** This project is built on historical **2005 Taiwanese credit card data (NT\$)** from a single bank. It is **not** a production lending engine, credit bureau score, or legally compliant underwriting tool, and its predictions must never be used to approve or reject real loans.

---

## Project Overview

- **What it does:** Predicts the probability `P(default_payment_next_month = 1 | x)` and assigns a threshold-based risk label (`Higher estimated default risk` vs. `Lower estimated default risk`) using a frozen, integrity-checked `RandomForestClassifier` pipeline (`t* = 0.29`).
- **Why it was built:** To demonstrate an auditable end-to-end credit-risk ML workflow — from raw data checksum verification and exploratory analysis through leakage-safe preprocessing, validation-only model/threshold selection, one-shot locked test evaluation, explainability, fairness auditing, and interactive inference.
- **ML problem:** Supervised binary classification with moderate class imbalance (`22.12%` default, `3.52 : 1` ratio).
- **Intended scope:** Educational portfolio study and classroom discussion of credit-risk ML, calibration, and responsible AI.

---

## Key Features (Implemented & Verified)

- **Verified data acquisition & auditing:** SHA-256 verification of the official UCI static CSV (`30,000 × 25`), schema checks, outlier audit, duplicate-profile analysis, and `0` missing values confirmed.
- **Leakage-safe preprocessing & feature engineering:** Stratified two-stage `70 / 15 / 15` split (`random_state = 42`), strict separation of `ID` and audit-only demographics (`SEX`, `EDUCATION`, `MARRIAGE`, `AGE`), and `24` stateless engineered features (utilization ratios, delinquency counts, lag-aligned pay-to-bill ratios, trends) with denominator guards.
- **Baseline & optimized model comparison:** Evaluated `DummyClassifier` (`most_frequent`, `prior`), `LogisticRegression`, `DecisionTreeClassifier`, and `RandomForestClassifier` (unweighted & `class_weight="balanced"`) with 5-fold train-only stratified CV and feature-set ablation (`raw_19`, `engineered_43`, `core_33`).
- **Calibration check & threshold freezing:** Compared uncalibrated (`none_raw`), Platt (`sigmoid`), and `isotonic` calibration via 5-fold train-CV; selected validation F1-optimal threshold `t* = 0.29` (plus `2:1 / 3:1 / 5:1` hypothetical cost sensitivity context) before a single lock-guarded untouched test evaluation (`test_evaluation_lock.json`).
- **Explainability & Responsible AI:** Permutation importance, grouped permutation importance (`8` families), entropy MDI, exact pure-NumPy Saabas tree-path decomposition (`max_additivity_error = 9.99e-16`), read-only demographic fairness audit with 95% Wilson CIs, 20-section Model Card, and Responsible Use Guide.
- **Interactive Streamlit application (`app.py` — Credit Risk Studio):** 6 pages (`Overview`, `Credit Assessment` with a reactive 5-tab workflow and live validation/reset, `Model Insights` with a read-only threshold explorer, `Explainability`, `Fairness & Responsible AI` with synced Validation/Test splits, and `About the Project`) built on a custom three-layer token design system ([docs/design_system.md](docs/design_system.md)), auto-sizing `st.iframe` interactive SVG/HTML widgets, strict zero-clipping input validation, SHA-256 verified artifact loading, synthetic non-personal presets, live Saabas explanations with residual reconciliation, and zero database/auth/PII storage.
- **Automated QA & CI:** Pytest unit/AppTest suite, Ruff lint (`0` issues), Mypy static type checking (`0` issues), and a GitHub Actions workflow (`.github/workflows/ci.yml`).

---

## Dataset

| Field | Value |
| --- | --- |
| **Dataset Name** | Default of Credit Card Clients (UCI ID: `350`) |
| **Official Source** | https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients |
| **DOI** | https://doi.org/10.24432/C55S3H |
| **License** | **CC BY 4.0** (Creative Commons Attribution 4.0 International) |
| **Original Paper** | Yeh, I. C., & Lien, C. H. (2009). *Expert Systems with Applications*, 36(2), 2473–2480 (`10.1016/j.eswa.2007.12.020`) |
| **Size & Period** | `30,000` records × `25` columns (`0` missing values); single Taiwanese bank, April–September 2005 (NT\$) |
| **Target Definition** | `default_payment_next_month`: `1` = default (`6,636` / `22.12%`), `0` = no default (`23,364` / `77.88%`) |
| **Raw CSV Handling** | Not redistributed inside Git; verified locally via SHA-256 (`45BCF4DF...3DD0`). See [data/README.md](data/README.md) to re-download. |

**Historical & Data Limitations:** Single-institution 2005 portfolio (NT\$) with approved cardholders only (survivorship/reject-inference bias). UCI's brief `variable_info` omits `PAY_*` codes `-2` and `0` (secondary literature describes no consumption / revolving balance — documented explicitly as non-official). Undocumented codes appear in `EDUCATION` (`0, 5, 6`) and `MARRIAGE` (`0`). No income, debt-to-income, employment, or bureau history features exist.

---

## Technology Stack

- **Core Runtime:** Python `3.14.6` (`>=3.12`), NumPy `2.5.5`, Pandas `3.1.2`, SciPy `1.18.1`
- **Machine Learning:** Scikit-learn `1.10.0`, Joblib `1.6.0`
- **Visualization & UI:** Matplotlib `3.11.2`, Seaborn `0.13.2`, Streamlit `1.69.0`
- **Quality & Testing:** Pytest `9.2.0`, Ruff `0.16.10`, Mypy `2.5.0`
- **CI:** GitHub Actions (`.github/workflows/ci.yml`)

---

## Architecture

```mermaid
flowchart TD
    A["Official UCI 350 CSV<br/>(data/raw/, gitignored, SHA-256 checked)"] --> B["Validation & Schema Audit<br/>(src/data/)"]
    B --> C["Role Separation:<br/>Exclude ID | Isolate 4 Demographics"]
    C --> D["Stratified Split 70 / 15 / 15 (seed=42)<br/>Train | Validation | Test (Quarantined)"]
    D --> E["Stateless FE (24 features) +<br/>sklearn Pipeline (src/features/, src/preprocessing/)"]
    E --> F["Train-Only 5-Fold CV:<br/>Dummy | LogReg | Decision Tree | Random Forest"]
    F --> G["Calibration Check (raw/sigmoid/isotonic)<br/>& Validation Threshold Freeze (t* = 0.29)"]
    G --> H["Frozen Bundle (models/final/)<br/>+ SHA-256 + Lock File"]
    H --> I["One-Shot Untouched Test Eval<br/>(Phase 07, n = 4,500)"]
    H --> J["Explainability & Read-Only Fairness Audit<br/>(Phase 08, artifacts/explainability/, reports/)"]
    H --> K["Streamlit App (app.py + src/app/)<br/>6 Pages (Credit Risk Studio), No DB/PII"]
    I --> K
    J --> K
```

---

## Machine Learning Methodology

1. **Data Preparation:** Verified schema & cell-value preservation (`credit_card_clients_validated.csv`), keeping all `30,000` records (including legitimate zero-activity accounts).
2. **Splitting & Leakage Prevention:** Two-stage stratified split (`21,000` train / `4,500` validation / `4,500` test, `random_state = 42`), `0` overlapping `ID`s, demographics stored strictly in `fairness_{split}.csv`, and all imputers/scalers/clippers fit inside `Pipeline` on training folds only.
3. **Models Evaluated:**
   - Phase 05 baselines (`t = 0.50`): `DummyClassifier` (`most_frequent`, `prior`), `LogisticRegression` (unweighted & balanced), `DecisionTreeClassifier` (`depth=8`, unweighted & balanced), `RandomForestClassifier` (`200` trees, `depth=12`, unweighted & balanced).
   - Phase 06 optimization (`5`-fold train-only CV, refit metric `PR-AUC`): `GridSearchCV` for Logistic Regression (`alpha`/`l1_ratio`, `saga`), `RandomizedSearchCV` for Decision Tree (`24` candidates) and Random Forest (`18` candidates). SMOTE was deferred because `class_weight` did not improve ranking AUC and `imbalanced-learn` was not required.
4. **Final Model Selection (`P06-05-rf-opt-unweighted`, v`1.0.0`):** `RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_split=40, min_samples_leaf=20, max_features=0.4, criterion="entropy", class_weight=None, bootstrap=True, random_state=42, n_jobs=-1)`. Selected strictly on CV & validation (highest val PR-AUC `0.5577`, tied-highest ROC-AUC `0.7794`, lowest Brier `0.1358`, tight generalization gap). Cutting depth `12 → 6` shrank total tree nodes by `85.7%` and model size to `1.08 MB`.
5. **Calibration:** Retained **`none_raw`** (Brier `0.135763`, ECE `0.016632` on validation); neither `sigmoid` (`0.135884`) nor `isotonic` (`0.135642`, `< 0.0005` gain threshold, PR-AUC `-0.0021`) justified added wrapper complexity.
6. **Threshold Selection & One-Shot Test Evaluation:** Froze **`t* = 0.29`** (validation F1-optimal) and artifact SHA-256 *before* reading `X_test.csv` once behind `models/final/test_evaluation_lock.json`.

---

## Results (Locked Phase 07 Evaluation)

| Metric | Train 5-Fold CV (`t=0.50`) | Validation (`t*=0.29`) | **Untouched Test (`t*=0.29`)** | Test 95% Bootstrap CI | Ref. Test (`t=0.50`) |
| --- | ---: | ---: | ---: | :---: | ---: |
| **ROC-AUC** | `0.7870` | `0.7794` | **`0.7813`** | `[0.7648, 0.7976]` | `0.7813` |
| **PR-AUC (Avg Precision)** | `0.5672` | `0.5577` | **`0.5576`** | `[0.5282, 0.5873]` | `0.5576` |
| **F1-Score (Class 1)** | `0.4815` | `0.5418` | **`0.5363`** | `[0.5122, 0.5605]` | `0.4615` |
| **Recall (Class 1)** | `0.3699` | `0.5467` | **`0.5532`** | `[0.5231, 0.5834]` | `0.3524` |
| **Precision (Class 1)** | `0.6907` | `0.5370` | **`0.5203`** | `[0.4976, 0.5462]` | `0.6686` |
| **Balanced Accuracy** | `0.6614` | `0.7065` | **`0.7041`** | `[0.6878, 0.7204]` | `0.6514` |
| **Accuracy** | — | `0.7956` | **`0.7882`** | `[0.7776, 0.8000]` | `0.8180` |
| **Specificity (Class 0)** | — | `0.8662` | **`0.8550`** | `[0.8436, 0.8673]` | `0.9503` |
| **MCC** | — | `0.4103` | **`0.3995`** | `[0.3688, 0.4311]` | `0.3915` |
| **Brier Score** | — | `0.1358` | **`0.1348`** | `[0.1299, 0.1393]` | `0.1348` |
| **ECE (10 Quantile Bins)** | — | `0.0166` | **`0.0100`** | — | — |

- **Test Confusion Matrix (`n = 4,500`, `t* = 0.29`):** `TN = 2,996`, `FP = 508`, `FN = 445`, `TP = 551` (`996` actual defaults, `22.13%` base rate).
- **Important Interpretation:** At `t* = 0.29`, `44.7%` of actual test defaults are still missed (`FNR = 0.4468`) and `14.5%` of non-defaults are flagged (`FPR = 0.1450`).
- **Threshold comparison note:** Train 5-fold CV F1 (`0.4815`) is reported at the default `t = 0.50` cutoff; apples-to-apples F1 at `t = 0.50` is `0.4815` (CV) → `0.4596` (Val) → `0.4615` (Test). Moving `t` from `0.50` to `0.29` on validation accounts for the jump to `0.5363` on test.

| Final Test ROC Curve | Final Test Confusion Matrix |
| :---: | :---: |
| ![Final Test ROC Curve](reports/figures/phase_07/final_test_roc_curve.png) | ![Final Test Confusion Matrix](reports/figures/phase_07/final_test_confusion_matrix.png) |

---

## Explainability and Fairness (Phase 08 Findings)

- **Global & Local Explainability (`X_validation.csv`, `n = 4,500`, test untouched):** Because `shap` is not installed in this runtime, the project implements 10-repeat permutation importance, grouped permutation importance (`8` correlated families), entropy MDI, and exact pure-NumPy Saabas tree-path decomposition (`max_additivity_error = 9.99e-16`).
  - **Top 5 features (all methods agree):** `PAY_0` (PR-AUC drop `0.0644`), `num_severe_delay_months` (`0.0221`), `max_pay_delay` (`0.0150`), `recent_delay_flag` (`0.0121`), `num_delayed_months` (`0.0067`).
  - **Top family (joint shuffle):** `repayment_engineered` (`0.1871` PR-AUC drop — over `3×` the sum of individual drops due to sibling masking).
- **Fairness Audit (Read-Only on Frozen Test Predictions, `t* = 0.29`):** Excluding demographic fields did **not** eliminate disparities:
  - **`EDUCATION` (Grad / Univ / HS):** `DPR = 0.7215` (Test) / `0.6717` (Val), `DPD = 0.0774`, `FPR diff = 0.0621` (`12.1%` Grad vs. `18.3%` HS), `EOD = 0.0630`.
  - **`AGE_BAND` (21–59):** `EOD = 0.1019` Test (`61.1%` for `21–29` vs. `51.0%` for `50–59`), `DPR = 0.8139`, calibration gap `-0.044` for `50–59`.
  - **`SEX` (Male / Female):** `DPD = 0.0246`, `DPR = 0.9017`, `EOD = 0.0440`, `FPR diff = 0.0169`.
  - **`MARRIAGE` (Married / Single):** `DPD = 0.0036`, `DPR = 0.9848`, `EOD = 0.0324`, `FPR diff = 0.0144`.
  - Small/absent codes (`EDUCATION = 0,4,5,6`, `MARRIAGE = 0,3`, `AGE 60–79`) are explicitly flagged and excluded from max-min spans.

| Grouped Permutation Importance | Fairness Disparity Summary |
| :---: | :---: |
| ![Grouped Permutation Importance](visualizations/explainability/grouped_permutation_importance.png) | ![Fairness Disparity Summary](visualizations/fairness/fairness_disparity_summary.png) |

See [reports/explainability/global_explainability.md](reports/explainability/global_explainability.md), [reports/explainability/local_explainability.md](reports/explainability/local_explainability.md), [reports/fairness/fairness_audit.md](reports/fairness/fairness_audit.md), and [reports/model_card.md](reports/model_card.md).

---

## Application Screenshots

The 6-page **Credit Risk Studio** Streamlit application (`Overview`, `Credit Assessment`, `Model Insights`, `Explainability`, `Fairness & Responsible AI`, `About the Project`) runs locally and has been verified with Streamlit `AppTest` and live desktop (`1440×900`) and mobile (`390×844`) browser audits. *Static UI screenshot files are not yet committed; follow the capture list in [docs/demo_video_script.md](docs/demo_video_script.md) to add genuine screenshots alongside the demo video.*

Verified synthetic non-personal preset outputs:
- **Synthetic Example A — Active, On-Time Profile:** `6.59%` (`Class 0` — *Lower estimated default risk*)
- **Synthetic Example B — Recent & Prior Delays:** `65.85%` (`Class 1` — *Higher estimated default risk*)
- **Synthetic Example C — Revolving Balance, Cured Earlier Delay:** `20.31%` (`Class 0` — *Lower estimated default risk*)

---

## Installation

Requires **Python `>=3.12`** (verified on Python `3.14.6`).

**Windows (PowerShell):**
```powershell
git clone https://github.com/Shreyansh-Dev369/CodeAlpha_CreditScoringModel.git
cd CodeAlpha_CreditScoringModel
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux (bash):**
```bash
git clone https://github.com/Shreyansh-Dev369/CodeAlpha_CreditScoringModel.git
cd CodeAlpha_CreditScoringModel
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Note: On Windows systems with low free space on `C:` or constrained virtual memory, redirect `TMP`, `TEMP`, `MPLCONFIGDIR`, and `PIP_CACHE_DIR` inside `.tmp\` / `.pip_cache\` and set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` before running commands.)*

---

## Running the Application

The frozen final pipeline (`models/final/final_credit_scoring_pipeline.joblib`) and Phase 08 explainability artifacts are included in the repository, so the app runs immediately after installing dependencies — no retraining or dataset download required:

```powershell
# Optional on hosts with limited C: drive space:
$env:TMP = "$PWD\.tmp"; $env:TEMP = $env:TMP; $env:MPLCONFIGDIR = "$PWD\.tmp\mpl"
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = "false"

streamlit run app.py
```

Open `http://localhost:8501`. See [docs/streamlit_app_guide.md](docs/streamlit_app_guide.md) for the complete walkthrough.

---

## Testing & Quality Checks

```powershell
ruff check .
mypy src app.py tests
pytest
```

Latest local verification (Windows, Python `3.14.6`):
- **`ruff check .`:** `All checks passed!` (`0` issues)
- **`mypy src app.py tests`:** `Success: no issues found in 65 source files`
- **Focused App/Validation/Loader/UI `pytest`:** `20 passed` (`test_input_validation.py`, `test_model_loader.py`, `test_prediction_service.py`, `test_streamlit_app.py`) — `66` total tests collected across repository (full suite may require `OPENBLAS_NUM_THREADS=1` and adequate free memory on low-RAM hosts).

---

## Repository Structure

```text
CodeAlpha_CreditScoringModel/
├── .github/workflows/ci.yml      # GitHub Actions CI (Ruff, Mypy, Pytest, structure & import checks)
├── .streamlit/config.toml        # Light archival theme & usage stats disabled
├── app.py                        # Streamlit entry point (6-page Credit Risk Studio)
├── LICENSE                       # MIT License for code (dataset remains CC BY 4.0)
├── pyproject.toml                # Package metadata, Ruff, Mypy & Pytest config
├── requirements.txt              # Runtime & dev dependencies
├── configs/                      # JSON configs (preprocessing, baselines, optimization)
├── data/
│   ├── README.md                 # Dataset provenance, SHA-256 & re-download commands
│   ├── raw/                      # Gitignored official UCI CSV (.gitkeep only)
│   └── processed/                # Gitignored validated & split CSVs (.gitkeep only)
├── notebooks/
│   └── 03_exploratory_data_analysis.ipynb   # Executed 31-cell EDA notebook (0 errors)
├── src/
│   ├── config.py                 # Central schema, UCI metadata & path constants
│   ├── data/                     # Acquisition, SHA-256 checks & validation
│   ├── eda/                      # Phase 03 EDA pipeline & plots
│   ├── features/                 # Stateless Phase 04 feature engineering & validation
│   ├── preprocessing/            # Stratified 70/15/15 split & leakage-safe pipelines
│   ├── models/                   # Factory, baselines, optimization & final evaluation
│   ├── evaluation/               # Metrics, calibration, threshold sweep & plots
│   ├── experiments/              # Experiment tracking utilities
│   ├── explainability/           # Permutation, grouped permutation & exact Saabas
│   ├── fairness/                 # Read-only group fairness audit & Wilson CIs
│   ├── app/                      # Design tokens, interactive SVG widgets, loader, validation, inference & UI
│   └── utils/                    # Joblib persistence helpers
├── models/
│   ├── final/                    # Tracked frozen bundle (.joblib), schema, configs & test lock
│   ├── baseline/                 # Phase 05 JSON metadata manifests (.joblib gitignored)
│   └── optimized/                # Phase 06 JSON metadata manifests (.joblib gitignored)
├── artifacts/explainability/     # Tracked Phase 08 importance CSVs & Saabas validation JSON
├── visualizations/               # Phase 08 explainability (5) & fairness (7) PNGs
├── reports/                      # Phase 03–10 audit reports, metrics, figures & Model Card
├── tests/                        # 64 offline & AppTest automated Pytest tests
└── docs/                         # Guides, design system, demo script, LinkedIn & submission docs
```

---

## Limitations and Responsible Use

- **Not for real lending:** Built strictly for educational demonstration on 2005 Taiwanese credit-card records (NT\$). Does not model income, debt-to-income, bureau history, LGD/EAD, or macroeconomic shocks.
- **Persistent proxy disparities & error rates:** Substantial false positives (`14.5%` FPR) and false negatives (`44.7%` FNR) remain; `EDUCATION` (`DPR = 0.72`) and `AGE_BAND` (`EOD = 10.2 pp`) disparities persist despite excluding demographic attributes.
- **Privacy & artifact safety:** The local Streamlit app has **no** database, authentication, file uploads, external JS/font CDN calls, or input logging. Model deserialization via `joblib.load()` is preceded by SHA-256 verification against `final_model_config.json`; never load untrusted `.joblib` files.
- **Read more:** [Responsible AI Assessment](reports/responsible_ai/responsible_ai_assessment.md), [Responsible Use Guide](reports/responsible_ai/responsible_use_guide.md), [Model Card](reports/model_card.md), and [Phase 10 Master Audit Report](reports/phase_10_master_audit_report.md).

---

## Attribution & Licensing

- **Dataset Attribution:** Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H — Licensed under **CC BY 4.0**. Original study: Yeh, I. C., & Lien, C. H. (2009), *Expert Systems with Applications*, 36(2), 2473–2480.
- **Source Code License:** Released under the **MIT License** — see [LICENSE](LICENSE). The MIT License covers the original code and documentation only, **not** the UCI dataset.
- **AI-Assistance Disclosure:** AI-assisted engineering, auditing, and documentation tools were used transparently during development in accordance with internship disclosure standards; all metrics, artifacts, and checks were executed and verified directly on the codebase.

---

## Author

- **Shreyansh Tripathi** (`@Shreyansh-Dev369`)
- **Repository:** https://github.com/Shreyansh-Dev369/CodeAlpha_CreditScoringModel
- **Internship:** CodeAlpha Machine Learning Internship (ML-01: Credit Scoring Model)
