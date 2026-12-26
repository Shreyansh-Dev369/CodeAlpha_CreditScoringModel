# Phase 04 — Feature Engineering Documentation

**Source modules:** `src/features/feature_definitions.py`, `src/features/feature_engineering.py`, `src/features/feature_validation.py`  
**Chronological mapping verified:** `PAY_6`/`BILL_AMT6`/`PAY_AMT6` = **Apr 2005** → `PAY_0`/`BILL_AMT1`/`PAY_AMT1` = **Sep 2005**.  
**Temporal & leakage policy:** Every feature uses strictly information available on or before Sep 2005 for that single client row — zero target, ID, demographic, future, or cross-row data.  
**Claims disclaimer:** No claim of improved predictive accuracy is made prior to Phase 05 CV ablation.

---

## 1. Retained Stateless Engineered Features (`24` Features)

### A. Bill Statement Features (`5`)

| Feature | Exact Formula | Source Columns | Rationale & Interpretation | Edge Cases / Limitations | Status |
| --- | --- | --- | --- | --- | :---: |
| `avg_bill_amt` | `mean(BILL_AMT1..6)` | `BILL_AMT1..6` | Typical monthly balance on single-month NT\$ scale | Smooths spikes; credits offset charges | Retained |
| `max_bill_amt` | `max(BILL_AMT1..6)` | `BILL_AMT1..6` | Peak 6-month statement exposure | Sensitive to single large spend month | Retained |
| `min_bill_amt` | `min(BILL_AMT1..6)` | `BILL_AMT1..6` | Lowest balance / credit trough | Negative credits dominate min | Retained |
| `bill_amt_range` | `max_bill_amt - min_bill_amt` | `BILL_AMT1..6` | 6-month balance volatility / swing | Sensitive to one-off refunds | Retained |
| `all_zero_bill_flag` | `int(all(BILL_AMT1..6 == 0))` | `BILL_AMT1..6` | Flags inactive cohort (`36.61%` default rate in Phase 03) | Binary; no division | Retained |

### B. Previous Payment Features (`5`)

| Feature | Exact Formula | Source Columns | Rationale & Interpretation | Edge Cases / Limitations | Status |
| --- | --- | --- | --- | --- | :---: |
| `avg_pay_amt` | `mean(PAY_AMT1..6)` | `PAY_AMT1..6` | Typical monthly cash repaid | Right-skewed; single payoff inflates mean | Retained |
| `max_pay_amt` | `max(PAY_AMT1..6)` | `PAY_AMT1..6` | Largest single repayment in window | Heavily right-skewed | Retained |
| `pay_amt_std` | `std(PAY_AMT1..6, ddof=1)` | `PAY_AMT1..6` | Payment-amount variability / consistency | `0` for both steady equal payers & all-zero | Retained |
| `num_zero_pay_months` | `count(PAY_AMT_t == 0)` | `PAY_AMT1..6` | Zero-pay frequency (`28.44%` vs `14.39%` in Sep) | Zero pay may follow zero bill | Retained |
| `all_zero_pay_flag` | `int(all(PAY_AMT1..6 == 0))` | `PAY_AMT1..6` | Flags chronic zero-pay cohort (`37.99%` default) | Binary; overlaps `num_zero_pay_months==6` | Retained |

### C. Repayment Behavior Features (`4`)

| Feature | Exact Formula | Source Columns | Rationale & Interpretation | Edge Cases / Limitations | Status |
| --- | --- | --- | --- | --- | :---: |
| `num_delayed_months` | `count(PAY_t >= 1)` | `PAY_0, PAY_2..6` | Repeated delays (`11.71%` → `70.32%` default) | Sensitive to `PAY_0` code-`1` asymmetry | Retained |
| `num_severe_delay_months` | `count(PAY_t >= 2)` | `PAY_0, PAY_2..6` | Severe delinquency count (immune to code-`1` quirk) | Ignores 1-mo delays | Retained |
| `max_pay_delay` | `max(0, max(PAY_0, PAY_2..6))` | `PAY_0, PAY_2..6` | Worst delay in months (`0..8`) | Clipped at `0` (never orders `-2,-1,0`) | Retained |
| `recent_delay_flag` | `int(PAY_0 >= 1)` | `PAY_0` | Latest-month delinquency indicator | Preserves `NaN` if `PAY_0` is missing | Retained |

### D. Financial Relationship Features (`6`)

| Feature | Exact Formula | Source Columns | Rationale & Interpretation | Zero-Denominator / Edge Handling | Status |
| --- | --- | --- | --- | --- | :---: |
| `utilization_m1` | `BILL_AMT1 / LIMIT_BAL` | `BILL_AMT1, LIMIT_BAL` | Sep utilization proxy (`0.49` vs `0.27` median) | `LIMIT_BAL <= 0` → `NaN`; unclipped `> 1` | Retained |
| `avg_utilization` | `avg_bill_amt / LIMIT_BAL` | `BILL_AMT1..6, LIMIT_BAL` | Average 6-month utilization proxy | `LIMIT_BAL <= 0` → `NaN` | Retained |
| `over_limit_months` | `count(BILL_AMT_t > LIMIT_BAL)` | `BILL_AMT1..6, LIMIT_BAL` | Repeated over-limit stress (`30.07%` in Sep) | Integer `0..6`; no division | Retained |
| `negative_bill_months` | `count(BILL_AMT_t < 0)` | `BILL_AMT1..6` | Refunds / credits / overpayments count | Integer `0..6`; no division | Retained |
| `lagged_pay_to_bill_mean` | `nanmean_{t=1..5}(PAY_AMT_t / BILL_AMT_{t+1})` where `BILL_AMT_{t+1} > 0` | `PAY_AMT1..5, BILL_AMT2..6` | Lag-aligned bill coverage (`Spearman 0.63–0.67`) | Denom `<= 0` excluded → `NaN` if all 5 `<= 0` (`971` train); train-only median + `q99` clip in LR | Retained |
| `total_pay_to_bill_ratio` | `sum(PAY_AMT1..6) / sum(BILL_AMT1..6)` | `PAY_AMT1..6, BILL_AMT1..6` | Overall 6-month repayment coverage | `sum <= 0` → `NaN` (`740` train); train-only median + `q99` clip in LR | Retained |

### E. Chronological Trend Features (`4`)

| Feature | Exact Formula | Source Columns | Rationale & Interpretation | Zero-Denominator / Edge Handling | Status |
| --- | --- | --- | --- | --- | :---: |
| `bill_amt_mom_change_latest` | `BILL_AMT1 - BILL_AMT2` | `BILL_AMT1, BILL_AMT2` | Sep minus Aug balance change (NT\$) | Difference avoids `/0` completely | Retained |
| `bill_amt_trend_apr_to_sep` | `(BILL_AMT1 - BILL_AMT6) / LIMIT_BAL` | `BILL_AMT1, BILL_AMT6, LIMIT_BAL` | Normalized 6-month balance trajectory | `LIMIT_BAL <= 0` → `NaN`; decorrelates levels | Retained |
| `pay_amt_mom_change_latest` | `PAY_AMT1 - PAY_AMT2` | `PAY_AMT1, PAY_AMT2` | Sep minus Aug payment change (NT\$) | Difference avoids `/0` completely | Retained |
| `pay_amt_trend_apr_to_sep` | `(PAY_AMT1 - PAY_AMT6) / LIMIT_BAL` | `PAY_AMT1, PAY_AMT6, LIMIT_BAL` | Normalized 6-month payment trajectory | `LIMIT_BAL <= 0` → `NaN` | Retained |

---

## 2. Explicitly Rejected Candidates (`3`)

| Candidate | Proposed Formula | Reason Rejected |
| --- | --- | --- |
| `total_bill_amt` | `sum(BILL_AMT1..6)` | Exact `6×` linear duplicate of retained `avg_bill_amt` (`r = 1.0` collinearity). |
| `total_pay_amt` | `sum(PAY_AMT1..6)` | Exact `6×` linear duplicate of retained `avg_pay_amt` (`r = 1.0` collinearity). |
| `avg_pay_status` | `mean(PAY_0, PAY_2..6)` | Invalid linear averaging across undocumented `-2`, `0`, and official `-1` (Phase 03 proved non-monotonic risk: `13.23%`, `16.78%`, `12.81%`). |

---

## 3. Implementation Guarantees

- Implemented as pure function `engineer_features(X, include_engineered=True)` and sklearn-compatible stateless transformer `CreditFeatureEngineer`.
- Explicitly rejects `ID`, target, demographic columns, missing required columns, and unknown extra columns (`ValueError`).
- Never mutates input `X`; deterministic; zero hidden global state; verified on hand-calculated edge-case fixtures in `tests/test_preprocessing_phase04.py`.
