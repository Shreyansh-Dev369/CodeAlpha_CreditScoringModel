# Fairness, Explainability, Risk & Originality Policy

> **Status Update (Phase 10 — Final):** Originally authored as the Phase 00 audit plan. Actual Phase 08 findings are published in [../reports/fairness/fairness_audit.md](../reports/fairness/fairness_audit.md), [../reports/explainability/global_explainability.md](../reports/explainability/global_explainability.md), [../reports/responsible_ai/responsible_ai_assessment.md](../reports/responsible_ai/responsible_ai_assessment.md), and [../reports/model_card.md](../reports/model_card.md).

---

## 1. Explainability Plan

1. **Global linear interpretation (Logistic Regression):** Standardized coefficients & odds ratios (note correlation caveats between sequential `BILL_AMT` / `PAY_AMT` columns; one-hot `PAY_*` coefficients clarify non-monotonic delay risk).
2. **Global tree importance (Decision Tree / Random Forest):** Impurity-based importance (`feature_importances_`) presented **alongside** **Permutation Importance** on the validation set (preferring permutation importance because impurity importance biases toward high-cardinality continuous features).
3. **Behavioral sanity checks:** Verify monotonic/economically sensible model responses (e.g., increasing consecutive delinquency from `0` to `2+` raises estimated default probability; severe negative anomalies or zero-activity profiles behave sensibly).
4. **Error analysis:** Inspect high-confidence False Positives and False Negatives on the **validation set** (e.g., accounts with `PAY_0 = 0` that still defaulted, or accounts with `PAY_0 = 2` that repaid) to identify missing contextual signals.
5. **Single-case Streamlit context:** Summarize key input drivers (e.g., recent delay status, delayed-month count, utilization proxy) without falsely claiming causal credit-bureau reason codes.

## 2. Fairness Audit Plan (Audit-Only Demographics)

### Why Removing Demographics Is Not Enough

The primary model **excludes** `SEX`, `EDUCATION`, `MARRIAGE`, and `AGE`. However, removing protected attributes does **not** guarantee fairness: correlated financial proxies (`LIMIT_BAL`, billing amounts, payment behavior) can still produce materially different error rates or selection rates across groups.

### Verified Baseline Disparities in Raw Data (Before Any Modeling)

From our Phase 0 audit of the 30,000 UCI records:

- **`SEX` (`X2`):** Male (`1`, `n=11,888`) `24.17%` default vs. Female (`2`, `n=18,112`) `20.78%` default (`3.39` pp gap).
- **`EDUCATION` (`X3`):** Graduate (`1`, `n=10,585`) `19.23%`, University (`2`, `n=14,030`) `23.73%`, High School (`3`, `n=4,917`) `25.16%`, Others (`4`, `n=123`) `5.69%`, undocumented `5` (`n=280`) `6.43%`, undocumented `6` (`n=51`) `15.69%`, undocumented `0` (`n=14`) `0.00%`.
- **`MARRIAGE` (`X4`):** Married (`1`, `n=13,659`) `23.47%`, Single (`2`, `n=15,964`) `20.93%`, Others (`3`, `n=323`) `26.01%`, undocumented `0` (`n=54`) `9.26%`.
- **`AGE` (`X5`, binned):** `21–29` (`n=9,618`) `22.84%`, `30–39` (`n=11,238`) `20.25%`, `40–49` (`n=6,464`) `22.97%`, `50–59` (`n=2,341`) `24.86%`, `60–79` (`n=339`) `28.32%`.

### Audit Metrics (Evaluated on Held-Out Slice)

| Fairness Metric | Definition | What It Flags |
| --- | --- | --- |
| **Positive Prediction Rate / Demographic Parity Diff** | `P(Ŷ = 1 | G = g)` & max-min gap | Unequal flagging rates across groups |
| **True Positive Rate (TPR) Diff** (Equal Opportunity) | `P(Ŷ = 1 | Y = 1, G = g)` gap | Whether true defaulters are detected unevenly |
| **False Positive Rate (FPR) Diff** | `P(Ŷ = 1 | Y = 0, G = g)` gap | **Critical harm metric:** whether creditworthy people are unfairly flagged as risky |
| **Group Calibration Check** | Mean predicted `p` vs. observed default rate per group | Whether risk scores systematically over/under-estimate risk for a subgroup |
| **Group Sample Size (`n`, `n_pos`, `n_neg`)** | Displayed alongside every metric | Prevents over-interpreting noisy estimates on tiny groups (`15%` test slice has only ~`2` rows for `EDUCATION=0`, ~`8` for `MARRIAGE=0`, ~`51` for `AGE 60–79`!) |

### Limitations of Fairness Metrics & Risk Mitigations

- **Impossibility theorem:** When base default rates differ across groups (as verified above), demographic parity, equalized odds (equal TPR and FPR), and subgroup calibration cannot all be satisfied simultaneously.
- **Small subgroup noise:** Flag any subgroup with `n < 100` or `n_pos < 20` as **statistically unreliable** (and report raw + collapsed "Others/Unknown" groupings side-by-side).
- **Historical & sampling bias:** Data comes from one Taiwanese bank in 2005 and excludes rejected applicants (*reject inference / survivorship bias*). Labels reflect historical collections/default policies, not neutral ground truth.
- **Temporal drift:** 2005 economic conditions, inflation, NT-dollar limits, and credit-card products do not generalize to modern portfolios or other jurisdictions.
- **Legal disclaimer:** This educational project is **not** compliant with ECOA, FCRA, GDPR, EU AI Act, or local fair-lending statutes, and must never be deployed for real credit decisions.

## 3. Originality, Academic Honesty & Disclosure Policy

1. Original code, pipeline architecture, documentation, and visualizations authored for this project — no copied GitHub repositories or prior intern submissions.
2. Proper dataset attribution (I-Cheng Yeh, Che-hui Lien, UCI ID `350`, DOI `10.24432/C55S3H`, CC BY 4.0) and library license respect.
3. **Zero fabrication:** No invented dataset statistics, accuracy targets, experimental results, or mock screenshots.
4. Transparent disclosure of AI-assisted work in accordance with applicable CodeAlpha internship policies.
5. Technical decisions documented honestly alongside known limitations and unresolved risks.