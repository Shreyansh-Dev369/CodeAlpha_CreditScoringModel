# Phase 03 — Feature Dictionary, Interpretation & Engineering Candidates

**Project:** CodeAlpha Credit Scoring Model (`CodeAlpha_CreditScoringModel`)  
**Dataset:** UCI Default of Credit Card Clients (ID: 350, DOI `10.24432/C55S3H`, CC BY 4.0)  
**Machine-readable sources:** `reports/metrics/phase_03_feature_dictionary.csv`, `reports/metrics/phase_03_feature_engineering_candidates.csv`, `reports/phase_03_descriptive_statistics.csv`, `reports/metrics/phase_03_pay_status_frequencies.csv`.

---

## 1. Complete Feature Dictionary (Actual Discovered Schema)

*Naming reconciliation:* Official UCI CSV (`data.csv`) uses `ID`, `X1`–`X23`, `Y`. Phase 02 standardized these to semantic column names with snake_case target `default_payment_next_month` (equivalent to legacy `.xls` `"default payment next month"` and common mirror `"default.payment.next.month"`).

| Raw | Standardized | Human-Readable Name | Group | Dtype | Min | Max | Unique | Missing | Primary Model? | Fairness Audit? |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | :---: | :---: |
| `ID` | `ID` | Account Identifier | Identifier | `int64` | 1 | 30,000 | 30,000 | 0 | No | No |
| `X1` | `LIMIT_BAL` | Credit Limit (NT$) | Credit Information | `int64` | 10,000 | 1,000,000 | 81 | 0 | **Yes** | No |
| `X2` | `SEX` | Sex (1=M, 2=F) | Demographic | `int64` | 1 | 2 | 2 | 0 | No | **Yes** |
| `X3` | `EDUCATION` | Education Level | Demographic | `int64` | 0 | 6 | 7 | 0 | No | **Yes** |
| `X4` | `MARRIAGE` | Marital Status | Demographic | `int64` | 0 | 3 | 4 | 0 | No | **Yes** |
| `X5` | `AGE` | Age (Years) | Demographic | `int64` | 21 | 79 | 56 | 0 | No | **Yes** |
| `X6` | `PAY_0` | Repayment Status (Sep 2005) | Repayment Status | `int64` | -2 | 8 | 11 | 0 | **Yes** | No |
| `X7` | `PAY_2` | Repayment Status (Aug 2005) | Repayment Status | `int64` | -2 | 8 | 11 | 0 | **Yes** | No |
| `X8` | `PAY_3` | Repayment Status (Jul 2005) | Repayment Status | `int64` | -2 | 8 | 11 | 0 | **Yes** | No |
| `X9` | `PAY_4` | Repayment Status (Jun 2005) | Repayment Status | `int64` | -2 | 8 | 11 | 0 | **Yes** | No |
| `X10` | `PAY_5` | Repayment Status (May 2005) | Repayment Status | `int64` | -2 | 8 | 10 | 0 | **Yes** | No |
| `X11` | `PAY_6` | Repayment Status (Apr 2005) | Repayment Status | `int64` | -2 | 8 | 10 | 0 | **Yes** | No |
| `X12` | `BILL_AMT1` | Bill Statement (Sep 2005, NT$) | Bill Statement | `int64` | -165,580 | 964,511 | 22,723 | 0 | **Yes** | No |
| `X13` | `BILL_AMT2` | Bill Statement (Aug 2005, NT$) | Bill Statement | `int64` | -69,777 | 983,931 | 22,346 | 0 | **Yes** | No |
| `X14` | `BILL_AMT3` | Bill Statement (Jul 2005, NT$) | Bill Statement | `int64` | -157,264 | 1,664,089 | 22,026 | 0 | **Yes** | No |
| `X15` | `BILL_AMT4` | Bill Statement (Jun 2005, NT$) | Bill Statement | `int64` | -170,000 | 891,586 | 21,548 | 0 | **Yes** | No |
| `X16` | `BILL_AMT5` | Bill Statement (May 2005, NT$) | Bill Statement | `int64` | -81,334 | 927,171 | 21,010 | 0 | **Yes** | No |
| `X17` | `BILL_AMT6` | Bill Statement (Apr 2005, NT$) | Bill Statement | `int64` | -339,603 | 961,664 | 20,604 | 0 | **Yes** | No |
| `X18` | `PAY_AMT1` | Previous Payment (Sep 2005, NT$) | Previous Payment | `int64` | 0 | 873,552 | 7,943 | 0 | **Yes** | No |
| `X19` | `PAY_AMT2` | Previous Payment (Aug 2005, NT$) | Previous Payment | `int64` | 0 | 1,684,259 | 7,899 | 0 | **Yes** | No |
| `X20` | `PAY_AMT3` | Previous Payment (Jul 2005, NT$) | Previous Payment | `int64` | 0 | 896,040 | 7,518 | 0 | **Yes** | No |
| `X21` | `PAY_AMT4` | Previous Payment (Jun 2005, NT$) | Previous Payment | `int64` | 0 | 621,000 | 6,937 | 0 | **Yes** | No |
| `X22` | `PAY_AMT5` | Previous Payment (May 2005, NT$) | Previous Payment | `int64` | 0 | 426,529 | 6,897 | 0 | **Yes** | No |
| `X23` | `PAY_AMT6` | Previous Payment (Apr 2005, NT$) | Previous Payment | `int64` | 0 | 528,666 | 6,939 | 0 | **Yes** | No |
| `Y` | `default_payment_next_month` | Default Next Month | Target | `int64` | 0 | 1 | 2 | 0 | No (Target) | No |

---

## 2. Feature-Group Interpretation & Preprocessing Recommendations

### Group A — `LIMIT_BAL` (1 feature)
- **What EDA shows:** Moderate right skew (`0.99`), `81` discrete NT$ levels, zero missing/negative values. Strongest single monetary separation (`median 90k` default vs. `150k` non-default; Spearman `rho = -0.1696`, Mann–Whitney `r_rb = -0.2356`). Default rate drops smoothly from `31.79%` (`<=50k`) to `11.17%` (`>500k`).
- **Recommendation:** Retain all rows (167 IQR high outliers are plausible high-limit cards). For linear models, test `log1p` + `StandardScaler` vs. `StandardScaler` alone. Key denominator for future credit-utilization proxies.

### Group B — Repayment Status `PAY_0`, `PAY_2`–`PAY_6` (6 features)
- **What EDA shows:** Strongest single-group association with default (`PAY_0` Cramér's `V = 0.4229`; Spearman `rho = +0.2922`). **Three critical caveats:**
  1. **Undocumented codes `-2` and `0`:** Absent from UCI's brief `variable_info` text, yet represent `58.32%`–`71.64%` of rows per month. Empirically, `PAY_0 = -2` has `92.86%` full prior-bill coverage (among positive `BILL_AMT2`), `PAY_0 = -1` has `77.28%`, and `PAY_0 = 0` has `3.43%` (with high median bills of NT$49,605 and only `1.77%` zero payments).
  2. **Non-monotonic risk:** `PAY_0 = -1` (`16.78%` default) exceeds both `-2` (`13.23%`) and `0` (`12.81%`). Default rate jumps to `33.95%` at `1`, `69.14%` at `2`, and `75.78%` at `3` (`4`–`8` are noisy due to `n = 9`–`76`).
  3. **Code `1` reporting asymmetry:** `PAY_5` & `PAY_6` have `0` rows coded `1`; `PAY_4` has `2`; `PAY_3` has `4`; `PAY_2` has `28`; `PAY_0` has **`3,688`**.
- **Recommendation:** **Use `OneHotEncoder(handle_unknown="ignore")` for Logistic Regression** (possibly grouping ultra-rare high codes `>=4` only inside training-fit CV if justified). For trees, compare raw integer encoding vs. one-hot in CV. Always verify chronological order (`PAY_6` = Apr → `PAY_0` = Sep).

### Group C — Bill Statement Amounts `BILL_AMT1`–`6` (6 features)
- **What EDA shows:** Strongly right-skewed (`2.66`–`3.09`), heavy-tailed (`9.81`–`19.78`), **heavily collinear** (all 15 Pearson pairs `0.8027`–`0.9515`; 12 pairs `>= 0.85`). Marginal association with default is weak (`BILL_AMT1` `r_rb = -0.0352`, Spearman `-0.0253` to `-0.0001`). Contains `1.97%`–`2.29%` negative credit balances, `6.69%`–`13.40%` zero balances, and `2.66%`–`7.05%` over-limit balances (rising sharply from Apr to Sep 2005).
- **Recommendation:** Do **not** drop negative or over-limit bills. For linear models, test **signed-log** (`sign(x) * log1p(|x|)`) + `StandardScaler` and monitor regularization/collinearity. Combine with `LIMIT_BAL` and `PAY_AMT` in future engineered features rather than relying on raw levels alone.

### Group D — Previous Payment Amounts `PAY_AMT1`–`6` (6 features)
- **What EDA shows:** Zero negative values; **severely zero-inflated** (`17.50%`–`23.91%` zeros) and extremely heavy-tailed (skewness `10.64`–`30.45`). Clear separation by default status (`PAY_AMT1` `r_rb = -0.2226`; zero-payment share `28.44%` default vs. `14.39%` non-default). Strongly lag-aligned with prior month's bill (`PAY_AMT_t` vs. `BILL_AMT_{t+1}` Spearman `0.63`–`0.67`).
- **Recommendation:** Test `log1p` + `StandardScaler` for linear models (and consider zero-payment indicator/count features). Do **not** clip extreme payments blindly.

### Group E — Excluded Identifier & Audit-Only Demographics (5 features)
- **`ID`:** Strictly excluded from all modeling and fairness calculations.
- **`SEX`, `EDUCATION`, `MARRIAGE`, `AGE`:** Reserved exclusively for fairness auditing (see [phase_03_fairness_exploration.md](phase_03_fairness_exploration.md)).

---

## 3. Future Feature Engineering Candidates (Documented Only — NOT Created Yet)

No engineered columns were added to the dataset during Phase 03, and **zero claims of performance improvement** are made prior to training-CV ablation in a later phase.

| Candidate | Proposed Formula | Source Columns | Why Useful | Limitations | Zero-Denominator Handling | Redundancy Risk | Test Later? |
| --- | --- | --- | --- | --- | --- | --- | :---: |
| `total_bill_amt` | `sum(BILL_AMT1..6)` | `BILL_AMT1..6` | Cumulative 6-mo billed exposure | Credits cancel charges | N/A | High with `BILL_AMT*`; exact `6×` `avg_bill_amt` | Yes (pick total OR avg in LR) |
| `avg_bill_amt` | `mean(BILL_AMT1..6)` | `BILL_AMT1..6` | Smooths monthly noise on single-month scale | Masks recent spikes | N/A (div by 6) | Exact collinearity with `total_bill_amt` | Yes (ablate in CV) |
| `total_pay_amt` | `sum(PAY_AMT1..6)` | `PAY_AMT1..6` | Total cash repaid in window | One lump sum dominates | N/A | Exact `6×` `avg_pay_amt` | Yes (with `log1p`) |
| `avg_pay_amt` | `mean(PAY_AMT1..6)` | `PAY_AMT1..6` | Typical monthly payment | Hides zero-pay streaks | N/A (div by 6) | Exact collinearity with `total_pay_amt` | Yes |
| `num_delayed_months` | `count(PAY_t >= 1)` (+ severe `>= 2`) | `PAY_0, PAY_2..6` | Captures repeated delinquency (`11.7%` → `70.3%`!) | Treats 1-mo & 8-mo equally | N/A (`0..6`) | Moderate-high with `PAY_*` | **High priority** |
| `max_pay_delay` | `max(PAY_0, PAY_2..6)` | `PAY_0, PAY_2..6` | Worst delinquency in window | Mixes `-2/-1/0` linearly | N/A | Moderate-high with `PAY_*` | Yes (test clipped at `0`) |
| `avg_pay_status` | `mean(PAY_0, PAY_2..6)` | `PAY_0, PAY_2..6` | Compact status summary | Assumes equal spacing of `-2,-1,0,1` | N/A (div by 6) | High with delay count & max | Cautiously |
| `payment_to_bill_ratios` | `PAY_AMT_t / BILL_AMT_{t+1}` (`t=1..5`); `total_pay / total_bill` | `PAY_AMT1..5`, `BILL_AMT2..6` | Lag-aligned bill coverage | Huge ratios when bill ≈ `1` NT$; negative bills invert sign | Return `NaN` + flag if denom `<= 0`; train-only median impute / optional cap | Moderate | **High priority** |
| `credit_utilization_proxies` | `BILL_AMT1 / LIMIT_BAL`; `mean(BILL_AMT1..6) / LIMIT_BAL` | `BILL_AMT1..6`, `LIMIT_BAL` | Strong risk separation (`0.49` vs `0.27` median!) | `> 1` over-limit & `< 0` credit balances; family limit caveat | Guard `LIMIT_BAL <= 0` → `NaN` (obs. min `10,000`) | Moderate; keep `over_limit` flag | **High priority** |
| `bill_amt_mom_changes` | `BILL_AMT_t - BILL_AMT_{t+1}` (or `/ LIMIT_BAL`) | `BILL_AMT1..6` | Rising balance vs. paydown trajectory | Noisy with refunds/lumpy spend | Use difference or `/ LIMIT_BAL`, **not** `% change` | Low-moderate (decorrelates levels!) | Yes |
| `pay_amt_mom_changes` | `PAY_AMT_t - PAY_AMT_{t+1}` (+ `num_zero_pay_months`) | `PAY_AMT1..6` | Spots payment drop-offs & consistency | Alternating lump sums | Use difference or `/ LIMIT_BAL`, **not** `% change` | Low with raw `PAY_AMT*` | Yes |
