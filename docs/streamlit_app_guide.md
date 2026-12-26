# Streamlit Application Usage Guide (`app.py`)

**Project:** CodeAlpha Credit Scoring Model (`CodeAlpha_CreditScoringModel`)  
**Frozen Model:** `P06-05-rf-opt-unweighted` (v`1.0.0`, threshold `t* = 0.29`, calibration `none_raw`)  
**Scope:** Local educational demonstration — **no** database, **no** authentication, **no** file uploads, **no** input storage or PII logging.

---

## 1. Launching the Application Locally

From the repository root (`CodeAlpha_CreditScoringModel`):

```powershell
# Keep temporary/cache directories off C: if drive C: has limited free space
$env:TMP = 'D:\ML-01\CodeAlpha_CreditScoringModel\.tmp'
$env:TEMP = $env:TMP
$env:MPLCONFIGDIR = 'D:\ML-01\CodeAlpha_CreditScoringModel\.tmp\mpl'
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = 'false'

.\.venv\Scripts\python.exe -m streamlit run app.py
```

By default Streamlit serves the local UI at `http://localhost:8501`.

---

## 2. Navigation Pages (Credit Risk Studio)

1. **Overview:** Project objective, locked untouched test metric ledger, system specification table, 5-step modeling workflow, scope notices, and direct action button to launch Credit Assessment.
2. **Credit Assessment:** Guided 5-tab workflow (`1. Credit profile`, `2. Repayment history`, `3. Statement balances`, `4. Previous payments`, `5. Review inputs`) for the 19 financial fields (zero demographic inputs), optional synthetic non-personal presets, strict zero-clipping validation, Analytical Risk Report with probability gauge vs. frozen `t* = 0.29`, derived financial indicators, and exact Saabas local feature contributions.
3. **Model Insights:** Validation vs. untouched test table (95% bootstrap CIs and `t = 0.50` reference), interactive read-only validation threshold trade-off explorer, baseline-to-optimized dumbbell comparison chart, calibration check table, locked Phase 07 diagnostic curves, and frozen hyperparameters.
4. **Explainability:** Phase 08 validation-only grouped permutation importance (`8` families), top 12 chart and top 15 table (Permutation PR-AUC, ROC-AUC, Entropy MDI, Saabas), anonymized validation case selector (`LC-01`–`LC-06`), honest `shap` availability note, and live explanation of the current session prediction.
5. **Fairness & Responsible AI:** Unfavorable findings surfaced transparently (`EDUCATION`, `AGE_BAND`), disparity summary table, interactive subgroup attribute explorer with 95% Wilson CIs and small-sample flags, appropriate vs. prohibited uses, and metric glossary.
6. **About the Project:** Provenance, privacy and artifact-security posture, MIT code / CC BY 4.0 dataset attribution, tech stack, and repository deliverables map.

---

## 3. Input Sections Explained (Exact 19 Primary Fields)

Demographic attributes (`SEX`, `EDUCATION`, `MARRIAGE`, `AGE`) and `ID` are **never** requested or accepted.

| Section | Fields | Meaning & Rules |
| --- | --- | --- |
| **1. Credit Information** | `LIMIT_BAL` | Credit line granted in NT\$. Must be finite and `> 0`. Values outside `NT$10,000–NT$1,000,000` trigger a non-blocking out-of-distribution notice. |
| **2. Repayment History** | `PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6` | Monthly repayment status from **Sep 2005 (`PAY_0`)** back to **Apr 2005 (`PAY_6`)**. Select from documented codes: `-2` (no consumption/inactive, extended), `-1` (paid duly), `0` (revolving, extended), `1–9` (months delayed). |
| **3. Bill Statement Information** | `BILL_AMT1..BILL_AMT6` | Monthly bill balances in NT\$ (**Sep → Apr 2005**). Negative balances are **valid** (credits/overpayments occur in ~2% of UCI 350 records). |
| **4. Previous Payment Information** | `PAY_AMT1..PAY_AMT6` | Monthly payment amounts in NT\$ (**Sep → Apr 2005**). Must be finite and `>= 0`; negative payments are rejected. |

All `24` engineered features (delay counts, utilization proxies, lagged pay-to-bill ratios, and trends) are computed automatically via Phase 04's `src.features.feature_engineering.engineer_features()`. Total bills `<= 0 NT$` produce denominator-guarded `NaN` ratios imputed strictly using the training median inside the saved Scikit-learn `Pipeline`.

---

## 4. Understanding the Prediction Output

- **Estimated Default Probability (`0–100%`):** Historical cohort-level frequency estimate from the 2005 UCI model — **not** a certainty for any individual.
- **Risk Label & Class (Frozen `t* = 0.29`):**
  - `p >= 0.29` → **Higher estimated default risk (`Class 1`)**
  - `p < 0.29` → **Lower estimated default risk (`Class 0`)**
  *(Labels intentionally avoid "approved", "rejected", "safe borrower", or "definite defaulter".)*
- **False Positives & False Negatives:** Lowering the threshold from `0.50` to `0.29` increases recall on defaults but raises false flags (`14.5%` FPR on untouched test; `44.7%` FNR still remains).
- **Local Saabas Feature Contributions:** Exact tree-path breakdown from root prior (`~22.1%`) to the estimated probability. Red bars raise risk, teal bars lower risk. These are **associative model splits**, not causal explanations or legal adverse-action notices.
