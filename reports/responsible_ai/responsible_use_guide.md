# Responsible Use Guide — Credit Scoring Model (`CodeAlpha_CreditScoringModel`)

**Project Type:** Educational Machine Learning Internship Project (CodeAlpha ML-01)  
**Model:** `P06-05-rf-opt-unweighted` (version `1.0.0`, frozen threshold `t* = 0.29`, uncalibrated `none_raw`)  
**Dataset:** Historical 2005 Taiwanese credit-card portfolio (UCI ID `350`, DOI `10.24432/C55S3H`, CC BY 4.0)

> **Not a Production Credit System:** This software is an educational demonstration and portfolio research project. It is **not** a certified lending engine, credit bureau score, or legally compliant underwriting tool, and it must never be used to approve, reject, price, or restrict real-world credit.

---

## 1. What This Model Can Do

- Estimate a **historical, statistical default probability** (`0` to `1`) for a 2005-style credit-card account profile described by the exact 19 raw financial fields (credit limit, 6 monthly repayment status codes, 6 bill amounts in NT\$, 6 payment amounts in NT\$) plus 24 deterministic engineered features.
- Rank accounts by relative observed risk within a cohort resembling the UCI 350 distribution (`ROC-AUC ≈ 0.78`, `PR-AUC ≈ 0.56` on held-out 2005 splits).
- Demonstrate end-to-end reproducible ML engineering: leakage-safe pipelines, calibration checking, validation-only threshold selection, locked one-shot evaluation, permutation/tree-path explainability, and subgroup fairness auditing.

## 2. What This Model Cannot Do

- **Cannot approve or reject loans.** It omits essential underwriting signals (verified income, debt-to-income ratio, employment stability, assets, full credit-bureau history, macroeconomic conditions, and product terms).
- **Cannot generalize to modern portfolios or other countries.** The data reflect a single Taiwanese bank in 2005 (NT\$) before two decades of inflation, digital banking, regulatory changes, and macroeconomic shifts.
- **Cannot prove causation or generate legal adverse-action notices.** Local feature contributions describe associative tree splits learned from historical correlations — not why an individual client defaulted or legally mandated reason codes.
- **Cannot guarantee fairness or remove proxy bias.** Excluding `SEX`, `EDUCATION`, `MARRIAGE`, and `AGE` from the predictive feature matrix does not prevent correlated financial variables from acting as proxies.
- **Cannot quantify dollar profitability or optimal loss.** Threshold `t* = 0.29` maximizes statistical F1 on validation without real loss-given-default (LGD), exposure-at-default (EAD), interest margin, or operational review costs.

## 3. How to Interpret Predictions Properly

1. **Probabilities are group-level estimates, not certainties.** A predicted probability of `0.35` means that roughly `35%` of historically similar accounts in this 2005 dataset defaulted next month — **not** that a specific individual will definitely default or repay.
2. **Threshold `t* = 0.29` is an illustrative classification cutoff.** Lowering the threshold from `0.50` to `0.29` catches more defaults (higher recall) but also flags more non-defaults (higher false-positive rate). Even at `t* = 0.29`, substantial false positives and false negatives remain.
3. **Explainability outputs require context.** Feature attributions reflect correlated financial families (for instance, `PAY_0..PAY_6` and engineered delay counts); they should never be read as independent causal levers ("change feature X by Y and default drops by Z").
4. **Always inspect uncertainty and subgroup caveats.** Finite sample sizes produce wide confidence intervals, especially for smaller or undocumented demographic categories.

## 4. Why Human Review & Further Validation Are Mandatory in Real Finance

Any genuine financial risk system would require, prior to deployment:

- Representative, current, multi-institution data (including reject inference to address survivorship bias from declined applicants).
- Institution-specific cost/loss modeling (EAD, LGD, margin, customer impact, regulatory penalties).
- Independent model risk management (SR 11-7 / equivalent governance), legal review, and fair-lending compliance (e.g., ECOA, FCRA, GDPR, EU AI Act where applicable).
- Human-in-the-loop review, transparent consumer dispute/appeals processes, and legally validated adverse-action reason codes.
- Ongoing production monitoring for data drift, calibration drift, concept drift, and evolving subgroup disparities, plus scheduled revalidation and retirement triggers.
