# Local Model Explainability Report

**Project:** CodeAlpha Credit Scoring Model (`CodeAlpha_CreditScoringModel`)  
**Method:** Exact pure-NumPy Saabas tree-path decomposition across all `300` trees (`base_value = 0.221303`)  
**Dataset:** **Validation set** (`X_validation.csv`, anonymized row indices `VAL-IDX-xxxx`; no `ID` or demographic fields used; `X_test.csv` untouched)  
**Frozen Decision Threshold:** `t* = 0.29`  
**Structured Output:** [local_explanations.json](../../artifacts/explainability/explanation_outputs/local_explanations.json)  
**Chart:** [local_explanations_cases.png](../../visualizations/explainability/local_explanations_cases.png)

> **Non-Causal Disclaimer:** Local feature contributions explain how the frozen Random Forest shifted this specific account's probability away from the root prior (`0.2213`). They do **not** prove causation, infer personal traits, or qualify as legal adverse-action reason codes.

---

## Summary of 6 Representative Anonymized Cases

| Case ID | Type | Row Ref | Pred Prob | Pred Class (`t*=0.29`) | Actual Class | Outcome | Additivity Err |
| --- | --- | --- | ---: | :---: | :---: | :---: | ---: |
| `LC-01` | High-conf True Positive | `VAL-IDX-0692` | `0.8039` | `1` | `1` | **TP** | `3.33e-16` |
| `LC-02` | High-conf True Negative | `VAL-IDX-3752` | `0.0522` | `0` | `0` | **TN** | `8.33e-17` |
| `LC-03` | High-conf False Positive | `VAL-IDX-1439` | `0.7736` | `1` | `0` | **FP** | `2.22e-16` |
| `LC-04` | High-conf False Negative | `VAL-IDX-1850` | `0.0687` | `0` | `1` | **FN** | `1.11e-16` |
| `LC-05` | Borderline (just above `t*`) | `VAL-IDX-0250` | `0.2902` | `1` | `0` | **FP** | `5.55e-17` |
| `LC-06` | Borderline (just below `t*`) | `VAL-IDX-3977` | `0.2898` | `0` | `1` | **FN** | `1.11e-16` |

---

## Case-by-Case Explanations

### `LC-01` — High-Confidence True Positive (`VAL-IDX-0692`, `p = 0.8039`, Actual = `1`)
- **Top risk-increasing drivers:** `PAY_0 = 3` (`+0.1961`), `num_severe_delay_months = 6` (`+0.1052`), `max_pay_delay = 3` (`+0.0640`), `recent_delay_flag = 1` (`+0.0504`), `num_delayed_months = 6` (`+0.0340`).
- **Top risk-decreasing drivers:** `bill_amt_mom_change_latest = 541` (`-0.0046`), `PAY_AMT2 = 6,828` (`-0.0033`).
- **Interpretation:** Persistent multi-month severe delinquency dominated the path away from `0.2213` up to `0.8039`. Note the top 5 drivers are correlated representations of the same delinquency spell.

### `LC-02` — High-Confidence True Negative (`VAL-IDX-3752`, `p = 0.0522`, Actual = `0`)
- **Top risk-decreasing drivers:** `max_pay_delay = 0` (`-0.0303`), `num_severe_delay_months = 0` (`-0.0281`), `num_delayed_months = 0` (`-0.0168`), `PAY_0 = -1` (`-0.0126`), `utilization_m1 = 0.0469` (`-0.0092`).
- **Top risk-increasing drivers:** `PAY_AMT3 = 1,200` (`+0.0010`), `pay_amt_trend_apr_to_sep = 0.0325` (`+0.0001`).
- **Interpretation:** Zero observed delays across all six months paired with low utilization (`4.7%`) placed the account far below `t* = 0.29`.

### `LC-03` — High-Confidence False Positive (`VAL-IDX-1439`, `p = 0.7736`, Actual = `0`)
- **Top risk-increasing drivers:** `PAY_0 = 2` (`+0.1970`), `num_severe_delay_months = 6` (`+0.1059`), `max_pay_delay = 2` (`+0.0637`), `recent_delay_flag = 1` (`+0.0503`), `num_delayed_months = 6` (`+0.0340`).
- **Top risk-decreasing drivers:** `bill_amt_mom_change_latest = 697` (`-0.0040`), `bill_amt_range = 3,919` (`-0.0013`).
- **Interpretation:** Nearly identical model profile to `LC-01`, yet the account did not default next month. Illustrates irreducible uncertainty and unobserved protective factors (external liquidity, repayment support, fee disputes, or account curing).

### `LC-04` — High-Confidence False Negative (`VAL-IDX-1850`, `p = 0.0687`, Actual = `1`)
- **Top risk-decreasing drivers:** `max_pay_delay = 0` (`-0.0303`), `num_severe_delay_months = 0` (`-0.0281`), `num_delayed_months = 0` (`-0.0168`), `PAY_0 = 0` (`-0.0127`), `recent_delay_flag = 0` (`-0.0085`).
- **Top risk-increasing drivers:** `avg_utilization = 0.6131` (`+0.0043`), `bill_amt_mom_change_latest = -1,875` (`+0.0004`).
- **Interpretation:** No historical delays were recorded, so the model assigned very low risk despite `61.3%` average utilization. Illustrates sudden shocks absent from card billing history (job loss, medical events, off-card debt).

### `LC-05` — Borderline Above Threshold (`VAL-IDX-0250`, `p = 0.2902`, Pred = `1`, Actual = `0`)
- **Top risk-increasing drivers:** `num_severe_delay_months = 2` (`+0.0896`), `max_pay_delay = 2` (`+0.0795`), `num_delayed_months = 2` (`+0.0363`), `PAY_5 = 2` (`+0.0059`), `PAY_AMT4 = 0` (`+0.0057`).
- **Top risk-decreasing drivers:** `PAY_0 = 0` (`-0.0650`), `recent_delay_flag = 0` (`-0.0521`), `PAY_2 = 0` (`-0.0161`), `bill_amt_range = 16,572` (`-0.0104`), `PAY_AMT1 = 5,416` (`-0.0066`).
- **Interpretation:** A cured prior delinquency (`2` severe delays earlier, now `PAY_0 = 0`) creates strong tension between historical and recent signals, landing just `0.0002` above `t* = 0.29` (where binary decisions are highly unstable!).

### `LC-06` — Borderline Below Threshold (`VAL-IDX-3977`, `p = 0.2898`, Pred = `0`, Actual = `1`)
- **Top risk-increasing drivers:** `bill_amt_range = 0` (`+0.0569`), `max_bill_amt = 0` (`+0.0440`), `max_pay_amt = 0` (`+0.0241`), `avg_pay_amt = 0` (`+0.0236`), `avg_bill_amt = 0` (`+0.0229`).
- **Top risk-decreasing drivers:** `LIMIT_BAL = 100,000` (`-0.0353`), `max_pay_delay = 0` (`-0.0333`), `num_severe_delay_months = 0` (`-0.0281`), `PAY_0 = -2` (`-0.0204`), `num_delayed_months = 0` (`-0.0199`).
- **Interpretation:** An inactive/zero-statement account (`PAY_0 = -2`, all bill/pay summaries `= 0`). Consistent with Phase 03 EDA, zero-activity records carry elevated empirical risk relative to low-balance active payers, placing it just `0.0002` below `t* = 0.29`.
