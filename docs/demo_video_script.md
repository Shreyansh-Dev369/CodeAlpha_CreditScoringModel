# Demonstration Video Script & Recording Guide

**Project:** CodeAlpha Credit Scoring Model (`CodeAlpha_CreditScoringModel`)  
**Target Duration:** `2 minutes 30 seconds` – `3 minutes 00 seconds`  
**Status:** Script and recording plan prepared — **video has not yet been recorded or uploaded** (requires manual screen recording and publication by the author).

---

## Video Metadata (Suggested)

- **Title:** `CodeAlpha ML Internship — Credit Scoring Model (End-to-End Pipeline, Explainability & Fairness Audit)`
- **Suggested Description:**
  > Educational credit-default risk classification system built for the **CodeAlpha Machine Learning Internship (ML-01)**.
  >
  > Using the historical **UCI Default of Credit Card Clients dataset (ID: 350, DOI: 10.24432/C55S3H, CC BY 4.0)**, this project demonstrates a leakage-safe Scikit-learn pipeline (`19` raw financial inputs + `24` stateless engineered features, excluding `ID` and demographics), 5-fold CV hyperparameter optimization, calibration evaluation, validation-only threshold selection (`t* = 0.29`), locked one-shot test evaluation (`ROC-AUC 0.7813`, `PR-AUC 0.5576`, `F1 0.5363`), exact Saabas tree-path explainability, subgroup fairness auditing, and a local Streamlit web application.
  >
  > **GitHub Repository:** `https://github.com/Shreyansh-Dev369/CodeAlpha_CreditScoringModel`
  >
  > *Disclaimer: Educational demonstration only using historical 2005 Taiwanese credit card data (NT$). Not a real-world lending, approval, or credit-scoring system.*
  >
  > `#CodeAlpha` `#MachineLearning` `#CreditScoring` `#ResponsibleAI` `#Streamlit` `#Python`

---

## Screen-Recording Sequence (Step-by-Step)

| Segment | Time | Screen to Show | Key Visual Action |
| --- | --- | --- | --- |
| **1. Introduction** | `0:00 – 0:25` | Browser on Streamlit **Overview** page | Highlight title, educational disclaimer banner, dataset provenance (UCI ID 350, CC BY 4.0), and KPI cards (`v1.0.0`, `t* = 0.29`, `ROC-AUC 0.7813`, `F1 0.5363`). |
| **2. Technical Overview** | `0:25 – 0:55` | Streamlit **Model Information** page (or README architecture diagram briefly) | Scroll past metrics table (Validation vs. Untouched Test, 95% CIs, `t=0.50` reference), frozen hyperparameters, and Phase 07 ROC/PR/Confusion/Calibration curves. |
| **3. App Demo — Validation** | `0:55 – 1:15` | **Credit Default Prediction** page | Show 4 sections (19 financial fields, no demographics). Change `LIMIT_BAL` to `0` and click **Estimate Default Risk** to show clean validation error (no stack trace, zero clipping). |
| **4. App Demo — Valid Prediction** | `1:15 – 1:45` | **Credit Default Prediction** page | Select **Synthetic Example B — Recent & Prior Delays** (clearly labeled synthetic, non-personal preset). Click **Estimate Default Risk**. Show `65.85%` probability, **Higher estimated default risk**, threshold bar (`t* = 0.29`), computed summary, and live Saabas driver chart. Optionally toggle **Synthetic Example A** (`6.59%`, **Lower estimated default risk**). |
| **5. Explainability & Responsible AI** | `1:45 – 2:15` | **Explainability** page → **Responsible AI** page | Point out `PAY_0` + `repayment_engineered` dominance (grouped masking), exact Saabas note (`shap` absent), `EDUCATION` proxy disparity (`DPR = 0.72` Test, `FPR diff = 6.2 pp`), and Appropriate vs. Prohibited uses. |
| **6. Technical Quality** | `2:15 – 2:40` | VS Code / Terminal showing repo tree + `pytest` & `ruff` summary | Briefly show `src/`, `models/final/`, `reports/model_card.md`, `tests/`, `.github/workflows/ci.yml`, and `63 passed` test run output (pre-run cleanly or recorded). |
| **7. Conclusion** | `2:40 – 2:55` | Return to **Overview** page or GitHub repo page | Summarize what was demonstrated, historical 2005 limitations, educational scope, and thank CodeAlpha. |

---

## Suggested Narration Script (~2 min 45 sec)

> **[0:00 – 0:25 | Introduction]**
> "Hi everyone, I'm Shreyansh Tripathi, and this is my Credit Scoring Model built for the CodeAlpha Machine Learning Internship. The goal of this educational project is to estimate next-month credit card default risk using historical financial and repayment records from the UCI Default of Credit Card Clients dataset — 30,000 accounts from Taiwan in 2005, licensed under CC BY 4.0. Right from the start, customer IDs and demographic attributes like sex, education, marriage, and age are excluded from the predictive model."
>
> **[0:25 – 0:55 | Technical Overview]**
> "Behind this Streamlit app is a reproducible, leakage-safe Scikit-learn pipeline built across ten structured phases: stratified 70/15/15 splitting, 24 stateless engineered financial features alongside the 19 raw inputs, baseline comparisons from Dummy and Logistic Regression through Decision Tree and Random Forest, and 5-fold cross-validated hyperparameter tuning strictly on the training set. After comparing raw, sigmoid, and isotonic calibration, the uncalibrated Random Forest (`P06-05-rf-opt-unweighted`) was frozen with threshold `0.29` maximizing validation F1. On the untouched test set of 4,500 records, evaluated once behind a lock file, it achieved `0.7813` ROC-AUC, `0.5576` PR-AUC, `0.5363` F1, `0.5532` recall, `0.5203` precision, and a `0.1348` Brier score."
>
> **[0:55 – 1:15 | Application Demo — Input Validation]**
> "In the Credit Default Prediction tab, users enter the 19 financial fields across four sections — no demographic inputs are collected. Inputs are strictly validated with zero silent clipping. For example, setting the credit limit to zero triggers an actionable validation error instead of silently clamping the value or crashing with a traceback."
>
> **[1:15 – 1:45 | Application Demo — Synthetic Prediction]**
> "Using our clearly labeled synthetic demonstration profile — Example B, representing recent and prior repayment delays — the model estimates a `65.85%` probability of next-month default, which exceeds our frozen `29%` threshold and displays 'Higher estimated default risk.' Notice it avoids absolute lending wording like 'approved' or 'rejected.' Below the threshold bar, you can inspect the computed financial summary and an exact Saabas tree-path decomposition showing which associative splits raised or lowered risk relative to the `22.1%` prior."
>
> **[1:45 – 2:15 | Explainability & Responsible AI]**
> "In the Explainability page, grouped permutation importance highlights that engineered repayment-delay features dominate model reliance — with `PAY_0` and severe delay counts at the top. In the Responsible AI page, our read-only fairness audit proves that excluding demographic attributes does not guarantee fairness: proxy-mediated gaps persist across `EDUCATION` (`DPR = 0.72` on test, `6.2 percentage point` FPR difference) and `AGE_BAND` (`10.2 pp` recall difference), alongside a `44.7%` remaining false-negative rate."
>
> **[2:15 – 2:40 | Technical Quality]**
> "The repository pairs modular Python packages under `src/` with a frozen final model bundle, a 20-section Model Card, GitHub Actions CI, clean Ruff and Mypy checks, and 63 automated Pytest tests — including offline fixture tests and Streamlit AppTest checks. No submitted user inputs are logged, stored, or sent to any database."
>
> **[2:40 – 2:55 | Conclusion]**
> "Because this model trains on historical 2005 single-bank data in NT dollars, it is strictly an educational portfolio demonstration — never a real-world underwriting tool. Thanks for watching, and thank you to CodeAlpha for the internship opportunity. Links to the GitHub repository and full documentation are in the description."

---

## Recording & Privacy Checklist

- Use **only** the built-in synthetic presets (*Synthetic Example A / B / C*) or clearly labeled dummy values — **never** real personal financial data.
- Hide browser bookmarks bar, desktop notifications, API tokens, or unrelated personal files before recording.
- Record at `1920×1080` (`16:9`), `30 fps`, clean light theme (matches `.streamlit/config.toml`).
- Verify audio levels and speak at a calm, measured pace (~130–150 words/min).

## Screenshots to Capture for README & Submission

1. `overview_page.png` — Overview page showing hero banner, disclaimer, KPI cards, and workflow summary.
2. `prediction_input_and_validation.png` — Prediction form showing the 4 sections and/or the `LIMIT_BAL = 0` validation error.
3. `prediction_result_example_b.png` — Synthetic Example B output (`65.85%`, threshold bar, computed summary, Saabas chart).
4. `model_info_page.png` — Model Information metrics table and Phase 07 evaluation plots.
5. `explainability_page.png` — Grouped permutation importance table and global plots.
6. `responsible_ai_page.png` — Disparity summary table and fairness audit chart.
