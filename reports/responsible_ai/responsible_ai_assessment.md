# Responsible AI Assessment — Credit Scoring Model

**Project:** CodeAlpha Machine Learning Internship — Credit Scoring Model (`CodeAlpha_CreditScoringModel`)  
**Frozen Model Assessed:** `P06-05-rf-opt-unweighted` (v`1.0.0`, threshold `t* = 0.29`, calibration `none_raw`)  
**Assessment Date:** 2026-12-25

> **Explicit Historical & Geographic Statement:** The dataset represents **historical Taiwan credit-card clients from 2005** (a single bank, NT\$). Results obtained on this dataset **cannot establish that the model is suitable for modern lending decisions, other institutions, or other populations**.

---

## 1. Comprehensive Risk & Limitation Assessment

| Risk Dimension | Evidence / Finding in This Project | Implication & Mitigation Context |
| --- | --- | --- |
| **Historical limitations** | Data collected in 2005 (`Apr–Sep 2005`, target next month); predates modern mobile payments, inflation, and contemporary credit regulations | Requires complete retraining & validation on contemporary cohorts before any real application |
| **Geographic & institutional scope** | Single Taiwanese issuer (NT\$ credit limits); undocumented `EDUCATION` (`0,5,6`), `MARRIAGE` (`0`), and `PAY_*` (`-2,0`) codes | Cannot transfer thresholds or limits directly across countries, currencies, or lender policies |
| **Potential demographic bias** | Raw base-rate differences exist across `SEX` (`20.0%`–`25.4%` Test), `EDUCATION` (`20.3%`–`25.7%` powered), `MARRIAGE` (`20.5%`–`24.1%` powered), `AGE` (`20.2%`–`28.3%` powered) | Reflect historical underwriting, reject-inference/survivorship bias, and unobserved socioeconomic context |
| **Proxy discrimination** | `EDUCATION` **excluded** from `X`, yet `DPR = 0.7215` (Test) / `0.6717` (Val) and `FPR Diff = +6.2 pp` (Test) / `+6.3 pp` (Val) persist | Correlated financial inputs (`LIMIT_BAL`, `PAY_*`, utilization) carry indirect demographic signal; removing protected fields never guarantees fairness |
| **Class imbalance** | `22.12%` overall default rate (`6,636 / 30,000`); default `t = 0.50` misses `64.8%` of test defaults (`R = 35.2%`) | Headline accuracy misleads (`81.8%` at `t=0.50` vs. `78.8%` at `t*=0.29`); PR-AUC, Recall, Precision, F1, and Brier must be tracked together |
| **False-positive vs. false-negative consequences** | At frozen `t* = 0.29` on Test: `508` FPs (`14.5%` of good payers flagged) and `445` FNs (`44.7%` of defaults missed) | Real lenders face asymmetric consumer-exclusion harm (FP) and credit-loss harm (FN); statistical F1 is not an economic or ethical optimum |
| **Probability uncertainty** | Test `Brier = 0.1348`, `ECE = 0.0100`, yet subgroup calibration gaps reach `-0.044` (`AGE 50–59`) and `+0.016` (`Female`/`Single`/`21–29`); bootstrap 95% CIs span `±2–3 pp` overall and `±10–25 pp` for small groups | Risk scores are cohort averages, not point certainties; multi-threaded `n_jobs=-1` also introduces `1.11e-16` float jitter (`n_jobs=1` exact) |
| **Model interpretability** | Random Forest (`300` depth-6 trees) lacks single-equation coefficients; `shap` absent, replaced with exact Saabas tree-path decomposition + grouped permutation | Correlated repayment features share attribution; Saabas differs from coalition-averaged TreeSHAP and never constitutes causal or legal reason codes |
| **Data quality & schema** | `0` missing values, `0` duplicate `ID`s; however `19`-feature duplicates cross splits (`68/65/40`) and negative/over-limit bills and undocumented repayment codes exist | Documented honestly in Phases 02–04; future data pipelines need explicit schema drift & out-of-range guards |
| **Model generalization** | `CV → Val → Test` tracks tightly (`ROC-AUC 0.7870 → 0.7794 → 0.7813`, `PR-AUC 0.5672 → 0.5577 → 0.5576`, `F1 0.5418 Val → 0.5363 Test`) | Proves strong **in-distribution** stability on 2005 UCI splits only — says **zero** about temporal or geographic out-of-distribution generalization |
| **Fairness-metric limitations** | Statistical parity (`DPD`/`DPR`), equalized odds (`TPR`/`FPR`), and calibration conflict mathematically when base rates differ (*impossibility theorem*) | No single metric (including `0.80` rule-of-thumb) defines fairness; observed disparities demand domain/data investigation rather than automatic conclusions |

---

## 2. Core Principles Highlighted by Phase 08 Evidence

1. **Fairness through unawareness fails empirically:** Excluding `SEX`, `EDUCATION`, `MARRIAGE`, and `AGE` did not prevent a persistent `6.2–6.3 pp` FPR gap and `0.67–0.72` DP ratio between Graduate and High School clients across both Validation and Test.
2. **Statistical parity is neither sufficient nor always desirable:** Equalizing predicted default rates across groups with materially different observed historical default rates (`19.2%` vs. `25.2%` full data) forces unequal calibration or unequal error rates. Conversely, parity does not guarantee equal individual treatment or fair access to credit.
3. **Observed disparities require investigation, not snap judgment:** Test-vs-validation instability (`AGE 50–59` recall `51.0%` on Test vs. `58.9%` on Val; `SEX` calibration gap range `4.2 pp` on Test vs. `0.6 pp` on Val) shows why sample size, confidence intervals, historical credit-limit assignment, and omitted variables (income, employment) must be examined before prescribing algorithmic interventions.
4. **No unapproved post-processing:** Per Phase 08 scope boundaries, no fairness interventions, retraining, or threshold changes were applied. Any real-world mitigation would require stakeholder governance, legal input, and fresh out-of-time evaluation.
