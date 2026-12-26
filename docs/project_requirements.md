# Project Requirements & Traceability Analysis

> **Status Update (Phase 10 — Final):** Originally authored in Phase 00. Implementation of `CA-01`–`CA-05` and `EN-01`–`EN-08` is complete and audited in [../reports/phase_10_master_audit_report.md](../reports/phase_10_master_audit_report.md); external submission (`CA-06`) is tracked in [codealpha_submission_checklist.md](codealpha_submission_checklist.md).

**Project:** Credit Scoring Model (`CodeAlpha_CreditScoringModel`)

---

## 1. Objective & Problem Statement

Build an original, reproducible, well-documented supervised binary classification system that estimates an individual credit card account's probability of defaulting on next month's payment using historical financial and repayment data.

- **Problem Type:** Supervised binary classification with probabilistic risk estimation (`P(default = 1 | x)`).
- **Positive Class (`1`):** Default payment next month.
- **Negative Class (`0`):** No default payment next month.

## 2. Business Context

Credit issuers must balance two asymmetric costs:

- **Credit loss (False Negative):** Failing to flag an account that subsequently defaults exposes the lender to unpaid balance, collection costs, and write-offs.
- **Opportunity & friction cost (False Positive):** Flagging a reliable customer as high-risk triggers unnecessary credit restrictions, declined limit increases, customer churn, or reputational damage.

Because true default probability enables risk-tiering and cost-sensitive decision thresholds beyond a fixed 0.50 cutoff, probability estimation quality (discrimination **and** calibration) matters alongside classification metrics.

> **Educational Scope Boundary:** This project models a historical 2005 Taiwanese credit card portfolio for learning and demonstration. Outputs must **never** be framed as actual loan approvals, credit denials, or production underwriting advice.

## 3. CodeAlpha Internship Requirements vs. Optional Enhancements

CodeAlpha's ML-01 task brief requires predicting creditworthiness from historical financial data, applying feature engineering, training classification models such as Logistic Regression, Decision Trees, or Random Forest, and evaluating with Precision, Recall, F1-Score, and ROC-AUC, submitted via GitHub (`CodeAlpha_CreditScoringModel`), LinkedIn demo, and the internship form.

| ID | Requirement | Category | Planned Scope |
| --- | --- | --- | --- |
| CA-01 | Predict creditworthiness using historical financial data | **CodeAlpha Mandatory** | Binary default prediction on UCI 350 historical credit records |
| CA-02 | Use classification algorithms (e.g., Logistic Regression, Decision Tree, Random Forest) | **CodeAlpha Mandatory** | Logistic Regression, Decision Tree, Random Forest (+ Dummy baseline) |
| CA-03 | Perform feature engineering | **CodeAlpha Mandatory** | Ratios, delay counts, payment consistency & bill aggregates |
| CA-04 | Evaluate using Precision, Recall, F1-Score, and ROC-AUC | **CodeAlpha Mandatory** | Full metric suite (+ Accuracy, confusion matrix) on val & once on test |
| CA-05 | Reproducible GitHub repository named `CodeAlpha_CreditScoringModel` | **CodeAlpha Mandatory** | Clean modular repo, README, `requirements.txt`, documentation |
| CA-06 | LinkedIn demonstration video/post & internship submission form | **CodeAlpha Mandatory** | Checklist prepared; manual submission by intern after completion |
| EN-01 | Strict exclusion of `ID` and audit-only handling of demographics | Engineering / Responsible AI | Exclude `ID`, `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` from primary model |
| EN-02 | Leak-free `sklearn.Pipeline` & `ColumnTransformer` | Engineering Standard | All imputers, scalers, encoders, and feature steps fit on train only |
| EN-03 | Stratified 70/15/15 split + train-only CV + single untouched test run | Engineering Standard | Model, feature, and threshold selection restricted to train/validation |
| EN-04 | Probability calibration (Brier score, calibration curve, optional calibration) | Portfolio Enhancement | Evaluate calibration; apply Platt/isotonic only if justified on val |
| EN-05 | Fairness audit & error analysis on held-out demographic slice | Portfolio Enhancement | Demographic parity, TPR/FPR gaps, group counts, limitations |
| EN-06 | Explainability (coefficients, feature & permutation importance) | Portfolio Enhancement | Model-appropriate global explanations & behavioral sanity checks |
| EN-07 | Interactive Streamlit demonstration app | Portfolio Enhancement | Input validation, probability output, explanation, disclaimers |
| EN-08 | Automated Pytest suite, Ruff linting & Mypy type checks | Engineering Standard | Unit, schema, pipeline, range, persistence, reproducibility & UI tests |

## 4. Functional & Non-Functional Requirements Summary

1. **Dataset Requirements:** Official, legally licensed (`CC BY 4.0`), publicly verifiable credit dataset with historical repayment/bill/payment variables; no fabricated rows or labels; SHA-256 integrity verification.
2. **Input Features & Target:** 19 financial attributes (`LIMIT_BAL`, `PAY_0`, `PAY_2`–`PAY_6`, `BILL_AMT1`–`BILL_AMT6`, `PAY_AMT1`–`PAY_AMT6`) predict binary `Y` (`default payment next month`). `ID` excluded everywhere; 4 demographics (`SEX`, `EDUCATION`, `MARRIAGE`, `AGE`) stored in a separate audit dataframe aligned by row index.
3. **Preprocessing:** Reproducible `ColumnTransformer` + `Pipeline`, defensive missing-value handling (even though raw file has 0 nulls), duplicate analysis, undocumented-category documentation, non-monotonic repayment status encoding, and scaling for linear models.
4. **Feature Engineering:** Mathematically grounded financial summaries with explicit divide-by-zero handling, zero target leakage, and ablation comparison against raw features.
5. **Model Selection & Comparison:** Dummy baseline, Logistic Regression, Decision Tree, Random Forest; reproducible comparison table; class-weighting evaluated before considering resampling.
6. **Evaluation:** Default (`1`) as positive class; Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC/AP, specificity, balanced accuracy, confusion matrix, Brier score, calibration curve.
7. **Probability Calibration:** Assess raw probability calibration via reliability curves and Brier score; test `CalibratedClassifierCV` on training CV only if raw probabilities show miscalibration.
8. **Fairness & Responsible AI:** Do not infer fairness from feature omission; audit group outcomes (`SEX`, `EDUCATION`, `MARRIAGE`, `AGE` bins); flag small subgroup sample sizes and historical bias.
9. **Prediction Interface (Streamlit):** Exact schema match to saved pipeline, strict validation, probability + thresholded risk flag, plain-language meaning, model performance summary, dataset attribution, educational disclaimer.
10. **Testing:** Pytest covering ingestion, schema, target encoding, feature math, preprocessing, pipeline fit/predict, probability bounds `[0, 1]`, invalid/missing inputs, persistence, reproducibility, and UI input validation.
11. **Documentation & Submission:** Complete Markdown docs, reproducible setup instructions, verified metrics/screenshots only (never fabricated), dataset citation, AI-assistance disclosure, GitHub + LinkedIn + form checklist.

## 5. Requirements Traceability Matrix

| Req ID | Description | Implementing Component (Planned) | Verification Method (Planned) | Status |
| --- | --- | --- | --- | --- |
| CA-01 | Historical credit default prediction | `src/data/`, `src/models/` | Schema test + end-to-end training & test report | Architected |
| CA-02 | Logistic Regression, Decision Tree, Random Forest (+ Dummy) | `src/models/`, `notebooks/04_model_experiments.ipynb` | Comparison table in `reports/model_comparison/` | Architected |
| CA-03 | Feature engineering | `src/features/`, `notebooks/03_feature_engineering.ipynb` | Unit tests (div-by-zero, bounds) + CV ablation | Architected |
| CA-04 | Precision, Recall, F1, ROC-AUC (+ supplemental) | `src/evaluation/`, `reports/metrics/` | Automated metric verification + single test evaluation | Architected |
| CA-05 | Repo `CodeAlpha_CreditScoringModel` | Repository root, `README.md`, `requirements.txt`, `docs/` | Structure audit + clean-install smoke check | Structure created |
| CA-06 | LinkedIn demo + submission form | `docs/implementation_roadmap.md` checklist | Manual intern checklist verification | Deferred to end |
| EN-01 | Exclude `ID`; isolate 4 demographics for audit | `src/data/`, `src/config.py` | Unit test asserting forbidden columns absent from `X` | Architected |
| EN-02 | Leak-free `Pipeline` / `ColumnTransformer` | `src/preprocessing/`, `src/models/` | Pipeline fit-on-train inspection + test suite | Architected |
| EN-03 | Stratified 70/15/15 split + train CV + single test run | `src/data/`, `src/models/`, `src/evaluation/` | Split seed/proportion/overlap tests + audit log | Architected |
| EN-04 | Probability calibration check | `src/evaluation/`, `src/models/` | Brier score & reliability curve in `reports/figures/` | Architected |
| EN-05 | Fairness & error analysis | `src/evaluation/`, `docs/fairness_and_limitations.md` | Group-wise metric report with `n` counts | Architected |
| EN-06 | Explainability | `src/evaluation/`, `reports/figures/` | Coef + impurity + permutation importance outputs | Architected |
| EN-07 | Streamlit app | `app/app.py`, `app/components/` | UI validation unit tests + manual smoke test | Architected |
| EN-08 | Testing & static quality | `tests/`, `pyproject.toml` | `pytest`, `ruff check .`, `mypy` | Config created |