# System Architecture & Technical Stack

> **Status Update (Phase 10 — Final):** Originally authored as the Phase 00 design specification. Final implemented entry point is root `app.py` (with `src/app/`), final frozen bundle lives in `models/final/`, and `artifacts/explainability/` stores Phase 08 outputs. See [../README.md](../README.md) and [streamlit_app_guide.md](streamlit_app_guide.md) for the final architecture.

---

## 1. Finalized Technology Stack

| Category | Choice | Version Constraint | Selection Rationale |
| --- | --- | --- | --- |
| Language | Python | `>=3.12` *(local: `3.14.6`)* | Latest `numpy` (2.5+), `scikit-learn` (1.9+), and `scipy` (1.18+) require Python `>=3.12`; verified Python 3.14 Windows wheels |
| Numerical & Tabular | NumPy, Pandas | `numpy>=2.5.2,<3.0`, `pandas>=3.0.5,<4.0` | Vectorized tabular stack; **Pandas 3.x** enforces Copy-on-Write and dedicated `str` dtype |
| Machine Learning | Scikit-learn, SciPy | `scikit-learn>=1.9.0,<2.0`, `scipy>=1.18.1,<2.0` | Unified `Pipeline`, `ColumnTransformer`, CV, metrics, and calibration APIs |
| Visualization | Matplotlib, Seaborn | `matplotlib>=3.11.2,<4.0`, `seaborn>=0.13.2,<0.14` | Static figures for EDA, ROC/PR curves, calibration & importance |
| Serialization | Joblib | `joblib>=1.5.3,<2.0` | Recommended Scikit-learn estimator persistence backend |
| Interface | Streamlit | `streamlit>=1.69.0,<2.0` | Lightweight Python-native demo UI without frontend build overhead |
| Testing | Pytest | `pytest>=9.1.1,<10.0` | Fast unit and integration test runner |
| Quality / Typing | Ruff, Mypy | `ruff>=0.16.3,<0.17`, `mypy>=2.3.1,<3.0` | Fast linter/formatter + static type checks |
| Version Control | Git / GitHub | Git `2.55.0` locally | Internship submission and reproducibility |
| Docs | Markdown | — | Native GitHub documentation |

### Intentionally Excluded Libraries

- **`openpyxl` / `xlrd`:** Unnecessary because UCI provides an official CSV (`data.csv`).
- **`imbalanced-learn`:** Deferred until CV proves resampling improves over `class_weight` and threshold tuning.
- **`xgboost` / `lightgbm` / `torch`:** Excluded from core scope to focus on CodeAlpha's recommended baselines (Logistic Regression, Decision Tree, Random Forest).
- **Database / FastAPI / Docker:** Overengineering for a static 30,000-row educational Streamlit app.

### Local Environment Constraint

The local machine runs **Python 3.14.6** with an unrelated editable package (`academy-api`) in global site-packages, and drive **`C:` has only `0.36 GB` free** (`D:` has `44.60 GB` free). Create an isolated `.venv` on `D:` and redirect `PIP_CACHE_DIR`, `TMP`, and `TEMP` to `D:` before installing dependencies.

---

## 2. End-to-End System Architecture

```mermaid
flowchart TD
    A["Official UCI 350 CSV<br/>(data/raw/, SHA-256 verified)"] --> B["Ingestion & Schema Validation<br/>(src/data/)"]
    B --> C["Role Separation:<br/>Exclude ID | Isolate 4 Demographics (Audit)"]
    C --> D["Stratified Split (70 / 15 / 15, fixed seed)<br/>Train | Validation | Final Test (Quarantined)"]
    D --> E["Train-Only CV & Modeling<br/>(src/preprocessing/ + src/features/ + src/models/)"]
    E --> F["Models: Dummy | LogReg | Decision Tree | Random Forest"]
    F --> G["Validation Evaluation & Calibration<br/>(src/evaluation/)"]
    G --> H["Model Selection & Threshold Choice (Val Only)"]
    H --> I["Single Untouched Test Evaluation + Fairness + Explainability"]
    H --> J["Serialized Pipeline Bundle + Metadata (artifacts/)"]
    I --> K["Reports & Plots (reports/)"]
    J --> L["Streamlit Educational Demo App (app/)"]
    K --> L
```

## 3. Data Flow & Artifact Contract

1. **Raw → Validated:** `src/data/` verifies SHA-256, schema, dtypes, integer bounds, target `{0, 1}`, and renames `X1`–`X23`/`Y` to semantic names without modifying `data/raw/`.
2. **Primary vs. Audit Stream:** `ID` is dropped immediately. `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` are stored in a separate index-aligned audit dataframe and never enter model `fit()`/`predict()`.
3. **Leak-Free Pipeline:** Feature transformer + `ColumnTransformer` + estimator live inside one `sklearn.pipeline.Pipeline` fit strictly on training data.
4. **Saved Artifact Contract (`artifacts/`):**
   - Joblib-serialized end-to-end `Pipeline` (raw 19 financial columns → probability).
   - JSON metadata manifest: model name, training timestamp, git commit hash, package versions, exact input schema & valid ranges, validation threshold `t*`, val/test metrics, dataset SHA-256, educational disclaimer flag.
5. **Streamlit Inference Flow:** User inputs → schema & range validator → 1-row `DataFrame` → `pipeline.predict_proba()` → probability vs. `t*` → contextual explanation & disclaimers.

## 4. Streamlit Application Design (Planned)

1. **Disclaimer Banner:** Clearly states educational scope on 2005 Taiwan credit card data; not a real lending or approval tool.
2. **Overview & Methodology:** Problem summary, 19 financial inputs, demographic exclusion, CC BY 4.0 + DOI attribution.
3. **Model Performance Summary:** Loads actual saved JSON metrics and PNG figures from `reports/` (never hardcoded/fabricated).
4. **Interactive Risk Estimator:**
   - Inputs matching exact 19 financial columns (`LIMIT_BAL`, human-labeled `PAY_0`/`PAY_2`–`PAY_6`, `BILL_AMT1`–`6` allowing negative credit balances, `PAY_AMT1`–`6` >= 0).
   - Strict validation rejecting `NaN`, non-finite numbers, `LIMIT_BAL <= 0`, negative payments, invalid status codes.
   - Output: Estimated probability (`0%–100%`) + risk wording (*"Elevated estimated default risk"* / *"Lower estimated default risk"*, **never** *"Loan Approved"* / *"Loan Rejected"*).
   - Plain-language summary of derived input indicators and limitations.

## 5. Repository Structure & Justified Refinements

```text
CodeAlpha_CreditScoringModel/
├── README.md, requirements.txt, pyproject.toml, .gitignore
├── data/ (README.md, raw/, processed/)
├── notebooks/ (planned 01–04 notebooks)
├── src/ (data/, preprocessing/, features/, models/, evaluation/, utils/)
├── app/ (components/)
├── artifacts/
├── reports/ (figures/, metrics/, model_comparison/)
├── tests/
└── docs/ (7 architecture & methodology docs)
```

1. **No empty stub modules in Phase 0:** `src/__init__.py`, `src/config.py`, `app/app.py`, and `notebooks/*.ipynb` are deferred until implementation; empty dirs hold `.gitkeep` only.
2. **Flat `src/` layout with `pyproject.toml` (`pythonpath = ["."]`)**: Clean imports without unnecessary nested packaging.
3. **`LICENSE` deferred:** CC BY 4.0 applies to the dataset, not the original code; repository code license awaits user confirmation.