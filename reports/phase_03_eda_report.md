# Phase 03 — Exploratory Data Analysis Report

**Project:** CodeAlpha Machine Learning Internship — Credit Scoring Model (`CodeAlpha_CreditScoringModel`)  
**Dataset:** [UCI Machine Learning Repository — Default of Credit Card Clients (ID: 350)](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)  
**DOI:** [https://doi.org/10.24432/C55S3H](https://doi.org/10.24432/C55S3H) | **License:** CC BY 4.0  
**Original Study:** Yeh, I-C., & Lien, C-h. (2009), *Expert Systems with Applications*, 36(2), 2473–2480 (`10.1016/j.eswa.2007.12.020`)  
**Scope:** Exploratory Data Analysis only — **no model training, splitting, scaling, encoding, resampling, or feature engineering performed.**

---

## 1. Executive Summary

This report documents a reproducible, read-only Exploratory Data Analysis (EDA) of the complete **30,000-row × 25-column** UCI Default of Credit Card Clients dataset (Taiwan, April–September 2005). Prior to analysis, the Pre-EDA Audit ([phase_03_pre_eda_audit.md](phase_03_pre_eda_audit.md)) verified raw file SHA-256 provenance, exact cell-for-cell equivalence with the semantic-renamed analytical copy (`data/processed/credit_card_clients_validated.csv`), schema separation (`19` primary financial features vs. `4` audit-only demographic attributes), zero missing values, and passing Phase 02 tests.

Key headline observations grounded in computed statistics:

1. **Moderate target imbalance:** `23,364` accounts (`77.88%`) did not default and `6,636` accounts (`22.12%`) defaulted next month — a **3.52 : 1** non-default-to-default ratio. Always predicting non-default yields `77.88%` accuracy with **0% default recall**.
2. **Repayment status (`PAY_*`) exhibits the strongest association with default, but is non-monotonic and structurally asymmetric:** Recent status `PAY_0` (Sep 2005) has Cramér's `V = 0.4229` (`chi2 = 5,365.97`, `p < 1e-300`). Default rate is **`12.81%`** at `PAY_0 = 0`, **`13.23%`** at `PAY_0 = -2`, **`16.78%`** at `PAY_0 = -1`, **`33.95%`** at `PAY_0 = 1`, **`69.14%`** at `PAY_0 = 2`, and **`75.78%`** at `PAY_0 = 3`. Crucially, code `1` appears `3,688` times in `PAY_0` but only `0–28` times in `PAY_5`, `PAY_6`, `PAY_4`, `PAY_3`, and `PAY_2`.
3. **Lower credit limits and lower/zero payments correlate with higher observed default rates:** Defaulted accounts had a median `LIMIT_BAL` of **NT$90,000** vs. **NT$150,000** for non-defaulted accounts (Mann–Whitney `r_rb = -0.2356`), and zero-payment rate in Sep 2005 (`PAY_AMT1 = 0`) was **28.44%** among defaulters vs. **14.39%** among non-defaulters.
4. **Heavy right skew and collinearity define the monetary features:** `BILL_AMT1`–`6` show Pearson `r = 0.8027` to `0.9515` (`12` pairs `>= 0.85`). `PAY_AMT1`–`6` exhibit extreme skewness (`10.64` to `30.45`) and `17.50%`–`23.91%` zero-payment accounts.
5. **Statistical outliers are largely plausible financial extremes, not proven errors:** `0.56%` of `LIMIT_BAL`, `0.91%` of `AGE`, `7.98%`–`9.08%` of `BILL_AMT*`, and `8.66%`–`9.98%` of `PAY_AMT*` fall outside 1.5×IQR fences. Zero rows were deleted or capped.
6. **Chronological ordering and billing lag matter:** Monthly fields are numbered **reverse-chronologically** (`6` = Apr 2005 → `1`/`0` = Sep 2005). Spearman correlations confirm the 1-month lag (`PAY_AMT1` vs. `BILL_AMT2`: `rho = 0.64`, vs. `BILL_AMT1`: `rho = 0.50`).
7. **Fairness caution:** Audit-only demographics (`SEX`, `EDUCATION`, `MARRIAGE`, `AGE`) show raw default-rate differences (e.g., Male `24.17%` vs. Female `20.78%`) and correlate with primary financial variables (`LIMIT_BAL`, `PAY_0 >= 1`), demonstrating why excluding demographics alone does not guarantee fairness.

All statistics below trace directly to `reports/phase_03_*.csv` and `reports/metrics/phase_03_eda_summary.json`.

---

## 2. Dataset Overview & Historical Context

- **Source & Provenance:** Official UCI static CSV (`ID`, `X1`–`X23`, `Y`), `2,897,080` bytes, SHA-256 `45BCF4DF62FF2E237A74EB155CABFB4BBBC171219A0637DAEF44FDAD07503DD0`.
- **Standardized Schema:** Semantic snake_case target `default_payment_next_month` (from raw CSV `Y`; legacy `.xls` uses `default payment next month`, some mirrors use `default.payment.next.month`).
- **Dimensions:** `30,000` accounts × `25` columns (`1` excluded ID + `19` primary financial features + `4` audit-only demographics + `1` binary target). All `25` columns load as `int64`.
- **Historical & Geographic Context:** Records cover approved credit-card clients of a single Taiwanese bank over **April–September 2005** (denominated in New Taiwan dollars, NT$), right around Taiwan's mid-2000s consumer credit expansion. It is **not** a modern, multi-institution, or globally representative lending dataset, and contains **no rejected applicants**.

See [phase_03_feature_analysis.md](phase_03_feature_analysis.md) and `reports/metrics/phase_03_feature_dictionary.csv` for the complete 25-column feature dictionary.

---

## 3. Data Quality Observations

| Issue | Observed Magnitude | Assessment & Phase 03 Action |
| --- | --- | --- |
| Missing values (`NaN`) | `0 / 750,000` cells (`0.0000%`) | Clean; defensive imputation still planned for inference pipelines. |
| Exact full-row / `ID` duplicates | `0` duplicate rows, `0` duplicate `ID`s | Clean identifier integrity. |
| Duplicate rows (excl. `ID`, incl. target) | `35` duplicate rows (`70` in groups) | Retained; `97 / 108` repeated 23-feature rows are all-zero-bill/all-zero-payment accounts. |
| Repeated 23-feature profiles (excl. `ID` & target) | `108` rows across `52` unique profiles (`21` with conflicting `0`/`1` target) | Retained; check cross-split overlap and deduplication sensitivity in Phase 04+. |
| Undocumented `PAY_*` codes (`-2`, `0`) | Present across all 6 months (`9.20%`–`16.32%` for `-2`; `49.12%`–`56.49%` for `0`) | Omitted from UCI's brief `variable_info`; retained and empirically profiled (Section 5B). |
| Absent `PAY_*` code `9` | `0` rows across all 6 months | Documented by UCI but unobserved in data. |
| Rare `PAY_2`–`PAY_6` code `1` | `PAY_6`: `0`, `PAY_5`: `0`, `PAY_4`: `2`, `PAY_3`: `4`, `PAY_2`: `28`, `PAY_0`: `3,688` | Structural reporting asymmetry across months — critical for feature engineering and encoding. |
| Negative `BILL_AMT*` values | `590`–`688` rows/month (`1.97%`–`2.29%`); min `-339,603` NT$ | Consistent with refunds, credits, or overpayments; retained. |
| Over-limit `BILL_AMT* > LIMIT_BAL` | `798`–`2,115` rows/month (`2.66%`–`7.05%`); `3,931` accounts in ≥1 month | Possible accrued interest, fees, or supplementary-card nuances; retained. |
| Undocumented demographic codes | `EDUCATION`: `0` (`14`), `5` (`280`), `6` (`51`); `MARRIAGE`: `0` (`54`) | Retained in audit-only stream; raw and collapsed views both reported. |

---

## 4. Target Variable Analysis

Source: [phase_03_target_analysis.csv](phase_03_target_analysis.csv)

| Metric | Value | Percentage / Ratio |
| --- | ---: | ---: |
| Total observations | `30,000` | `100.00%` |
| Non-default (`0`: No default next month) | `23,364` | `77.88%` |
| Default (`1`: Default next month) | `6,636` | `22.12%` |
| Default-to-non-default ratio (`1 : 0`) | `6,636 / 23,364` | `0.2840` (`1 : 3.5208`) |
| Imbalance ratio (`0 : 1`) | `23,364 / 6,636` | **`3.5208 : 1`** |
| Majority-class baseline accuracy | `23,364 / 30,000` | **`77.88%`** |

![Target Class Counts](figures/phase_03/target/target_class_counts.png)
![Target Class Percentages](figures/phase_03/target/target_class_percentages.png)

**Interpretation:**

- The dataset is **moderately imbalanced** (`22.12%` positive class, `3.52 : 1` ratio) — substantial enough that naive accuracy is misleading and **stratified splitting** is mandatory in Phase 04+, though far less extreme than `1%` fraud problems.
- **Why accuracy alone fails:** A trivial classifier predicting `0` for every client achieves `77.88%` accuracy while missing all `6,636` defaults (**Precision undefined, Recall = `0.00%`, F1 = `0.00%`**).
- **Required future evaluation metrics:** **Recall** (share of defaults caught), **Precision** (share of risk flags that truly default), **F1-score** (threshold-dependent balance), **ROC-AUC** (threshold-free ranking), and **PR-AUC / Average Precision** (positive-class retrieval sensitivity under imbalance), complemented by probability calibration (Brier score, reliability diagrams).

---

## 5. Univariate Analysis

Source: [phase_03_descriptive_statistics.csv](phase_03_descriptive_statistics.csv) and `reports/metrics/phase_03_pay_status_frequencies.csv`.

### A. Continuous Numerical Features

| Feature | Scope | Mean | Median | Std Dev | Min | Q25 | Q75 | IQR | Max | Skew | Excess Kurt. | Zero % | Neg % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LIMIT_BAL` | Primary | 167,484 | 140,000 | 129,748 | 10,000 | 50,000 | 240,000 | 190,000 | 1,000,000 | 0.99 | 0.54 | 0.00% | 0.00% |
| `AGE` | Audit-only | 35.49 | 34.0 | 9.22 | 21 | 28 | 41 | 13 | 79 | 0.73 | 0.04 | 0.00% | 0.00% |
| `BILL_AMT1` | Primary | 51,223 | 22,382 | 73,636 | -165,580 | 3,559 | 67,091 | 63,532 | 964,511 | 2.66 | 9.81 | 6.69% | 1.97% |
| `BILL_AMT2` | Primary | 49,179 | 21,200 | 71,174 | -69,777 | 2,985 | 64,006 | 61,022 | 983,931 | 2.71 | 10.30 | 8.35% | 2.23% |
| `BILL_AMT3` | Primary | 47,013 | 20,089 | 69,349 | -157,264 | 2,666 | 60,165 | 57,499 | 1,664,089 | 3.09 | 19.78 | 9.57% | 2.18% |
| `BILL_AMT4` | Primary | 43,263 | 19,052 | 64,333 | -170,000 | 2,327 | 54,506 | 52,179 | 891,586 | 2.82 | 11.31 | 10.65% | 2.25% |
| `BILL_AMT5` | Primary | 40,311 | 18,105 | 60,797 | -81,334 | 1,763 | 50,191 | 48,428 | 927,171 | 2.88 | 12.31 | 11.69% | 2.18% |
| `BILL_AMT6` | Primary | 38,872 | 17,071 | 59,554 | -339,603 | 1,256 | 49,198 | 47,942 | 961,664 | 2.85 | 12.27 | 13.40% | 2.29% |
| `PAY_AMT1` | Primary | 5,664 | 2,100 | 16,563 | 0 | 1,000 | 5,006 | 4,006 | 873,552 | 14.67 | 415.25 | 17.50% | 0.00% |
| `PAY_AMT2` | Primary | 5,921 | 2,009 | 23,041 | 0 | 833 | 5,000 | 4,167 | 1,684,259 | 30.45 | 1,641.63 | 17.99% | 0.00% |
| `PAY_AMT3` | Primary | 5,226 | 1,800 | 17,607 | 0 | 390 | 4,505 | 4,115 | 896,040 | 17.22 | 564.31 | 19.89% | 0.00% |
| `PAY_AMT4` | Primary | 4,826 | 1,500 | 15,666 | 0 | 296 | 4,013 | 3,717 | 621,000 | 12.91 | 277.33 | 21.36% | 0.00% |
| `PAY_AMT5` | Primary | 4,799 | 1,500 | 15,278 | 0 | 253 | 4,032 | 3,779 | 426,529 | 11.13 | 180.06 | 22.34% | 0.00% |
| `PAY_AMT6` | Primary | 5,216 | 1,500 | 17,777 | 0 | 118 | 4,000 | 3,882 | 528,666 | 10.64 | 167.16 | 23.91% | 0.00% |

- **`LIMIT_BAL`** (`81` unique discrete values, concentrated at round multiples such as NT$50,000, NT$200,000, NT$500,000) is moderately right-skewed (`0.99`).
- **`BILL_AMT*`** are strongly right-skewed (`2.66`–`3.09`) and leptokurtic (`9.81`–`19.78`), with spikes at `0` (`6.69%`–`13.40%`) and small negative tails (`1.97%`–`2.29%`).
- **`PAY_AMT*`** are **severely zero-inflated** (`17.50%`–`23.91%` exact zeros) and extraordinarily heavy-tailed (skewness `10.64`–`30.45`, excess kurtosis up to `1,641.63` in `PAY_AMT2`).
- **`AGE`** (audit-only) spans `21`–`79` years (`69.52%` of clients are `21`–`39` years old).

![LIMIT_BAL Distribution](figures/phase_03/univariate/limit_bal_distribution.png)
![AGE Distribution Audit-Only](figures/phase_03/univariate/age_distribution_audit.png)
![BILL_AMT Signed-Log Distributions](figures/phase_03/univariate/bill_amt_distributions_signed_log.png)
![PAY_AMT Log Distributions](figures/phase_03/univariate/pay_amt_distributions_log.png)

### B. Repayment Status Features (`PAY_0`, `PAY_2`–`PAY_6`)

Official UCI `variable_info` explicitly documents only `-1` (*pay duly*) and `1`–`9` (*1–9+ months delay*). Codes **`-2`** and **`0`** account for **`58.32%` (`PAY_0`) to `71.64%` (`PAY_5`)** of all observations and are omitted from UCI's brief documentation text. Empirical profiling of `PAY_0` against billing/payment behavior shows:

| `PAY_0` Code | Count | Share | Median `BILL_AMT1` | Median `PAY_AMT1` | `% BILL_AMT1 == 0` | `% PAY_AMT1 == 0` | `% PAY_AMT1 >= BILL_AMT2` (if > 0) | Observed Default Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `-2` | 2,759 | 9.20% | 1,179 | 1,131 | 25.15% | 33.06% | **92.86%** | `13.23%` |
| `-1` | 5,686 | 18.95% | 2,740 | 1,733 | 0.04% | 17.97% | **77.28%** | `16.78%` |
| `0` | 14,737 | 49.12% | 49,605 | 3,000 | 0.00% | 1.77% | **3.43%** | `12.81%` |
| `1` | 3,688 | 12.29% | 4,607 | 0 | 35.57% | 59.38% | 26.70% | `33.95%` |
| `2` | 2,667 | 8.89% | 41,632 | 2,000 | 0.00% | 20.43% | 4.88% | `69.14%` |
| `3` | 322 | 1.07% | 18,354 | 0 | 0.00% | 61.80% | 0.00% | `75.78%` |
| `4`–`8` | 141 | 0.47% | 31,633–126,220 | 0 | 0.00% | 76.32%–100.00% | 0.00% | `50.00%`–`77.78%` |

These empirical patterns are **consistent with** (though cannot definitively prove without bank documentation) `-2` reflecting inactive/no-statement or fully settled small-balance accounts, `-1` reflecting full-balance transactors, and `0` reflecting active revolving balances receiving partial on-time payments. **Neither `-2` nor `0` should be treated as invalid or missing**, and linear numeric ordering across `-2, -1, 0, 1` is unjustified.

![Repayment Status Distributions](figures/phase_03/univariate/pay_status_distributions.png)

### C. Demographic Features (Fairness-Audit Only)

`SEX`, `EDUCATION`, `MARRIAGE`, and `AGE` remain strictly separated from the 19 primary predictive features. Distributions are shown in Section 9 and [phase_03_fairness_exploration.md](phase_03_fairness_exploration.md).

![Demographics Distributions Audit-Only](figures/phase_03/univariate/demographics_distributions_audit.png)

---

## 6. Bivariate Analysis (Associations with Default)

Source: [phase_03_default_rates_by_group.csv](phase_03_default_rates_by_group.csv) and `reports/metrics/phase_03_bivariate_numerical.csv`.

### A. Credit Limit (`LIMIT_BAL`) vs. Default

- Non-default (`0`): mean **NT$178,100**, median **NT$150,000** (IQR `70k`–`250k`).
- Default (`1`): mean **NT$130,110**, median **NT$90,000** (IQR `50k`–`200k`) — **NT$60,000 lower median**.
- Observed default rate falls monotonically across credit-limit bands: `<=50k` (`n=7,676`): **`31.79%`** → `50k–100k`: **`25.80%`** → `100k–150k`: **`21.14%`** → `150k–200k`: **`17.85%`** → `200k–300k`: **`16.05%`** → `300k–500k`: **`13.36%`** → `>500k` (`n=206`): **`11.17%`**.

![LIMIT_BAL vs Default](figures/phase_03/bivariate/limit_bal_vs_default.png)

### B. Repayment History (`PAY_*`) vs. Default

- Across **every** month (`Apr`–`Sep 2005`), repayment codes `>= 2` are associated with default rates exceeding **`50%`** (`50.65%`–`82.76%` for well-populated codes; small cells `n < 50` flagged with `*` in the heatmap).
- In `PAY_0` (Sep 2005), observed default rate jumps sharply from `12.81%` (`0`) to `33.95%` (`1`), **`69.14%`** (`2`), and **`75.78%`** (`3`).
- **Cumulative repeated delays** show a dramatic monotonic association:
  - `0` delayed months (`PAY >= 1`, `n=19,931`): **`11.71%`** default rate (yet still accounts for **`35.17%`** of all defaults!).
  - `1` delayed month (`n=4,426`): **`29.82%`**.
  - `2` delayed months (`n=1,899`): **`38.76%`**.
  - `3` delayed months (`n=1,154`): **`50.87%`**.
  - `4` delayed months (`n=951`): **`57.31%`**.
  - `5` delayed months (`n=298`): **`57.38%`**.
  - `6` delayed months (`n=1,341`): **`70.32%`** (and `77.40%` for `6` severe `PAY >= 2` months, `n=938`).

![PAY Status vs Default](figures/phase_03/bivariate/pay_status_vs_default.png)
![Delayed Months vs Default](figures/phase_03/bivariate/delayed_months_vs_default.png)

### C. Bill Amounts (`BILL_AMT*`) vs. Default

- Marginal differences in raw bill levels between classes are **small**: `BILL_AMT1` median is NT$20,185 (default) vs. NT$23,120 (non-default; difference `-2,934.5` NT$, Mann–Whitney `r_rb = -0.0352`). In `Apr–Jun 2005` (`BILL_AMT6`–`4`), defaulted accounts actually have slightly *higher* medians (`+120` to `+1,350` NT$).
- This highlights why **raw bill level alone** separates classes weakly compared to **bill relative to credit limit** (median Sep utilization proxy `BILL_AMT1 / LIMIT_BAL` is **`0.4929`** for defaulters vs. **`0.2675`** for non-defaulters!).
- Edge-case `BILL_AMT1` groups show clear heterogeneity: Negative (`n=590`): **`18.47%`**, Normal (`n=25,287`): **`21.18%`**, Zero (`n=2,008`): **`26.59%`**, Over-limit (`n=2,115`): **`30.07%`**.

![BILL_AMT vs Default](figures/phase_03/bivariate/bill_amt_vs_default.png)

### D. Previous Payment Amounts (`PAY_AMT*`) vs. Default

- Across all six months, defaulted accounts paid consistently less (`PAY_AMT1` median NT$1,636 vs. NT$2,460; mean NT$3,397 vs. NT$6,307; Mann–Whitney `r_rb = -0.2226`).
- Zero-payment share is roughly **double** among defaults in Sep 2005 (`28.44%` vs. `14.39%`). Overall, accounts with `PAY_AMT1 = 0` (`n=5,249`) had a **`35.95%`** default rate vs. **`19.19%`** when `PAY_AMT1 > 0`.
- Accounts with all 6 payments equal to `0` (`n=1,432`) defaulted at **`37.99%`**.

![PAY_AMT vs Default](figures/phase_03/bivariate/pay_amt_vs_default.png)

---

## 7. Multivariate, Correlation & Chronological Analysis

Sources: [phase_03_correlation_matrix.csv](phase_03_correlation_matrix.csv) (Spearman), `reports/metrics/phase_03_pearson_correlation.csv` (Pearson), and `reports/metrics/phase_03_monthly_patterns.csv`.

### A. Correlation Findings

- **Strong positive Pearson correlations (continuous financial, `r >= 0.70`):** All **`15` pairs** of `BILL_AMT1`–`6` exceed `r = 0.80` (`0.8027` to `0.9515`), with **`12` pairs `>= 0.85`** (highest: `BILL_AMT1`–`BILL_AMT2` at `r = 0.9515`, `BILL_AMT5`–`BILL_AMT6` at `r = 0.9462`, `BILL_AMT4`–`BILL_AMT5` at `r = 0.9401`). This represents substantial **multicollinearity** for unregularized linear models.
- **No strong negative Pearson correlations (`r <= -0.30`)** occur among continuous monetary features.
- **Spearman rank correlations (including ordinal `PAY_*` and target):**
  - Sequential `PAY_*` pairs correlate strongly (`PAY_4`–`PAY_5`: `0.8222`, `PAY_5`–`PAY_6`: `0.8209`, `PAY_3`–`PAY_4`: `0.8010`, `PAY_2`–`PAY_3`: `0.7994`).
  - `LIMIT_BAL` correlates negatively with `PAY_2` (`-0.3426`), `PAY_3` (`-0.3316`), `PAY_4` (`-0.3087`), and `PAY_0` (`-0.30`).
  - Strongest univariate Spearman associations with `default_payment_next_month`: `PAY_0` (`+0.2922`), `PAY_2` (`+0.2169`), `PAY_3` (`+0.1948`), `PAY_4` (`+0.1737`), `LIMIT_BAL` (`-0.1696`), `PAY_AMT1` (`-0.1605`), `PAY_5` (`+0.1590`), `PAY_AMT2` (`-0.1510`), `PAY_6` (`+0.1425`). Raw `BILL_AMT*` values have near-zero monotonic rank correlation with default (`-0.0253` to `-0.0001`).
- **Limitations:** Correlation measures linear (Pearson) or monotonic (Spearman) pairwise association only — it misses non-monotonic risk in `PAY_*` (`-2, -1, 0`), cannot separate confounding effects, and **never proves causation or predictive optimality**.

![Pearson Correlation Heatmap](figures/phase_03/multivariate/pearson_correlation_heatmap.png)
![Spearman Correlation Heatmap](figures/phase_03/multivariate/spearman_correlation_heatmap.png)

### B. Chronological Trends (Verified Order: Apr 2005 → Sep 2005)

Column indices run **backwards in time** (`BILL_AMT6`/`PAY_AMT6`/`PAY_6` = **Apr 2005** → `BILL_AMT1`/`PAY_AMT1`/`PAY_0` = **Sep 2005**). Ordered properly:

- Mean bill balance grew **`+31.8%`** (`NT$38,872` → `NT$51,223`) and median bill grew **`+31.1%`** (`NT$17,071` → `NT$22,382`).
- Zero-bill share fell from `13.40%` → `6.69%`, and zero-payment share fell from `23.91%` → `17.50%`.
- Over-limit accounts (`BILL_AMT > LIMIT_BAL`) rose from **`2.66%`** (`798`) → **`7.05%`** (`2,115`).
- Any-delay share (`PAY >= 1`) rose from `10.26%` (`Apr 2005`) to `22.73%` (`Sep 2005`), driven by the sudden presence of code `1` in `PAY_0` (`12.29%`).

![Monthly Chronological Trends](figures/phase_03/multivariate/monthly_chronological_trends.png)

### C. Cross-Variable Financial Behavior

- **Lagged payment-to-bill relationship:** `PAY_AMT_t` aligns clearly with **`BILL_AMT_{t+1}`** (Spearman `rho = 0.63`–`0.67` on the lag-1 diagonal vs. `0.41`–`0.55` off-diagonal). For Sep 2005 payment vs. Aug 2005 positive bill (`n = 26,825`; `3,175` skipped due to `BILL_AMT2 <= 0`): median coverage ratio is **`0.0783`** (`0.0880` non-default vs. `0.0554` default), and `25.44%` paid `>= 100%` of prior balance.
- **Utilization proxy (`BILL_AMT1 / LIMIT_BAL`):** Median **`0.4929`** for defaulters vs. **`0.2675`** for non-defaulters; `7.05%` exceed `1.0` (max `6.46`).
- **Inactive accounts:** `795` accounts have all 6 bills `== 0` AND all 6 payments `== 0`, defaulting at **`37.61%`** (note: `97` of the `108` repeated 23-feature profile rows belong to this zero-activity cohort).

![Financial Behavior Relationships](figures/phase_03/multivariate/financial_behavior_relationships.png)

---

## 8. Outlier Investigation

Source: [phase_03_outlier_analysis.csv](phase_03_outlier_analysis.csv)

- **`LIMIT_BAL`:** `167` high IQR outliers (`0.56%`, `> NT$525,000`, max `NT$1,000,000`). Plausible high-limit cards.
- **`AGE` (audit-only):** `272` high IQR outliers (`0.91%`, `>= 61` yrs, max `79`). Plausible older adults; monitor small-group variance in fairness audits.
- **`BILL_AMT1`–`6`:** `2,395`–`2,725` IQR outliers/month (`7.98%`–`9.08%`), overwhelmingly high right-tail balances plus `0`–`5` extreme negative credits/month (e.g., `BILL_AMT6 = -339,603` NT$). Max observed: `BILL_AMT3 = 1,664,089` NT$.
- **`PAY_AMT1`–`6`:** `2,598`–`2,994` high IQR outliers/month (`8.66%`–`9.98%`), zero low outliers. Max observed: `PAY_AMT2 = 1,684,259` NT$. Because `17.5%`–`23.9%` of payments are `0`, `Q1` is compressed near `0`, shrinking `IQR` and mechanically flagging normal lump-sum payoffs.

**Decision:** An IQR outlier in skewed monetary data is **not** evidence of corruption. **Zero rows were removed, capped, or transformed in Phase 03.**

![Monetary Boxplots and Outliers](figures/phase_03/outliers/monetary_boxplots_outliers.png)
![Bill Amount Edge Cases](figures/phase_03/outliers/bill_amt_edge_cases.png)

---

## 9. Fairness & Demographic Exploration (Summary)

Full analysis: [phase_03_fairness_exploration.md](phase_03_fairness_exploration.md).

`SEX`, `EDUCATION`, `MARRIAGE`, and `AGE` remain strictly excluded from the primary predictive model features. Descriptive raw-data default rates differ meaningfully across recorded groups (e.g., `SEX` Male `24.17%` vs. Female `20.78%`, `3.39` pp gap; `EDUCATION` High School `25.16%` vs. Graduate `19.23%`; `MARRIAGE` Others `26.01%` vs. Single `20.93%`; `AGE` `60–79` `28.32%` vs. `30–39` `20.25%`). Small undocumented subgroups (`EDUCATION=0`: `n=14`, `EDUCATION=6`: `n=51`, `MARRIAGE=0`: `n=54`) have very wide 95% Wilson CIs. Critically, primary financial variables (`LIMIT_BAL`, `PAY_0 >= 1`) also vary across demographic groups — confirming that exclusion alone cannot guarantee fairness.

---

## 10. Statistical Hypothesis Testing (Selective, Multiple-Comparison Adjusted)

Source: `reports/metrics/phase_03_statistical_tests.csv`. Twelve targeted tests were run with **Holm–Bonferroni** family-wise adjustment (`alpha = 0.05`). Because financial variables are heavily skewed (`0.73` to `30.45`), non-parametric **Mann–Whitney U** tests were selected instead of independent-samples t-tests.

| Variable | Scope | Test | Statistic | Raw p | Holm-adj. p | Effect Size | Interpretation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `PAY_0` | Financial | Chi-square (`df=10`) | `5,365.97` | `<1e-300` | `<1e-300` | Cramér's `V = 0.4229` | Strong association *(note: 1 cell expected `1.99 < 5`)* |
| `LIMIT_BAL` | Financial | Mann–Whitney U | `59,257,217.5` | `1.23e-189` | `1.10e-188` | `r_rb = -0.2356` | Small-to-moderate lower limits for defaults |
| `PAY_AMT1` | Financial | Mann–Whitney U | `60,262,771.0` | `4.62e-170` | `3.23e-169` | `r_rb = -0.2226` | Small-to-moderate lower payments for defaults |
| `PAY_AMT2` | Financial | Mann–Whitney U | `61,289,748.0` | `9.95e-151` | `5.97e-150` | `r_rb = -0.2094` | Consistent across prior month |
| `BILL_AMT1` | Financial | Mann–Whitney U | `74,791,058.5` | `1.15e-5` | `2.30e-5` | `r_rb = -0.0352` | Statistically significant due to `n=30,000`, **negligible effect** |
| `PAY_0` | Financial | Spearman `rho` | `0.2922` | `<1e-300` | `<1e-300` | `rho = 0.2922` | Positive rank trend (non-monotonic at `-2/-1/0`) |
| `LIMIT_BAL` | Financial | Spearman `rho` | `-0.1696` | `2.23e-192` | `2.23e-191` | `rho = -0.1696` | Lower limits associate with higher default |
| `PAY_AMT1` | Financial | Spearman `rho` | `-0.1605` | `2.96e-172` | `2.37e-171` | `rho = -0.1605` | Lower payments associate with higher default |
| `EDUCATION` (grp) | Audit-only | Chi-square (`df=3`) | `160.41` | `1.50e-34` | `7.48e-34` | Cramér's `V = 0.0731` | Weak-to-small demographic gap |
| `SEX` | Audit-only | Chi-square (`df=1`) | `47.71` | `4.94e-12` | `1.98e-11` | Cramér's `V = 0.0399` | Very small effect size (stat. sig. via large `n`) |
| `MARRIAGE` (grp) | Audit-only | Chi-square (`df=2`) | `28.13` | `7.79e-7` | `2.34e-6` | Cramér's `V = 0.0306` | Very small effect size |
| `AGE` | Audit-only | Mann–Whitney U | `78,076,624.5` | `0.3725` | `0.3725` | `r_rb = 0.0072` | Fail to reject H0 (no overall shift, though U-shaped across bins!) |

*Reminder:* With `n = 30,000`, tiny differences yield minuscule p-values. **Always prioritize effect sizes over p-values**, and note `AGE`'s non-significant overall Mann–Whitney test masks a mild U-shape (`22.84%` at `21–29`, `20.25%` at `30–39`, `28.32%` at `60–79`).

---

## 11. Feature Engineering Opportunities (Not Yet Implemented)

Eleven candidate features are documented in [phase_03_feature_analysis.md](phase_03_feature_analysis.md) and `reports/metrics/phase_03_feature_engineering_candidates.csv`: totals/averages of bills & payments, `num_delayed_months` (and severe `>= 2`), `max_pay_delay`, `avg_pay_status` (with caution), **lag-aligned payment-to-bill ratios**, **credit utilization proxies**, and **month-over-month bill/payment changes** (which decorrelate raw level collinearity). None were created in the dataset during Phase 03, and no performance gain is claimed prior to CV ablation.

---

## 12. Key Findings & Limitations

See concise evidence-backed synthesis in [phase_03_key_findings.md](phase_03_key_findings.md).

**Limitations to acknowledge before Phase 04:**
- Single bank, single country (Taiwan), single 2005 window, NT-dollar scale — cannot generalize to modern or global populations.
- Approved-clients-only sample (no reject inference).
- Missing socioeconomic context (income, debt-to-income, bureau score, employment, macro conditions).
- Undocumented UCI codes (`PAY_* ∈ {-2, 0}`, `EDUCATION ∈ {0, 5, 6}`, `MARRIAGE == 0`) and `PAY_0` code `1` asymmetry.
- Descriptive associations only — no causal identification.
- Educational internship scope only — **not** a production credit underwriting or lending system.

---

## 13. Recommendations for Next Phase (After Explicit Approval)

1. Perform a **stratified 70 / 15 / 15 split** (train / validation / quarantined final test) with fixed `RANDOM_STATE = 42`, checking cross-split overlap of the `108` repeated 23-feature profiles and `951` repeated 19-feature financial profiles.
2. Keep `ID` and the `4` demographics strictly outside all model `fit()`/`predict()` pipelines; align audit demographics separately by row index.
3. For **Logistic Regression**, test **one-hot encoding of `PAY_*`** (due to non-monotonicity at `-2/-1/0` and code `1` asymmetry) and **signed-log + scaling** on skewed monetary features, monitoring collinearity in `BILL_AMT*`.
4. For **tree models** (Decision Tree / Random Forest), compare raw ordinal vs. one-hot `PAY_*` in **training-only 5-fold Stratified CV**.
5. Ablate Feature Set A (raw 19 financial features) vs. Feature Set B (raw + zero-denominator-guarded engineered features) strictly on training CV.
6. Handle `3.52 : 1` imbalance via `class_weight` and validation threshold tuning **before** considering resampling (SMOTE). Evaluate ROC-AUC, PR-AUC, F1, Recall, Precision, Brier score, and calibration curves — never accuracy alone.
7. Run formal held-out fairness auditing (demographic parity, TPR, FPR, group calibration with `n` and CIs) once a model exists.
