# Phase 03 — Exploratory Fairness & Demographic Analysis

**Project:** CodeAlpha Credit Scoring Model (`CodeAlpha_CreditScoringModel`)  
**Policy Boundary:** `SEX`, `EDUCATION`, `MARRIAGE`, and `AGE` are **strictly excluded** from the `19` primary predictive features (`PRIMARY_FEATURE_COLUMNS`). Nothing in this document authorizes using demographic attributes in model training or decisioning.  
**Data source:** `reports/phase_03_default_rates_by_group.csv`, `reports/metrics/phase_03_eda_summary.json`, `reports/metrics/phase_03_statistical_tests.csv`.

---

## 1. Purpose

This standalone exploration records baseline, pre-modeling demographic distributions, observed default rates (with 95% Wilson confidence intervals), sample-size limitations, and correlations between demographic groups and primary financial variables. Its goal is to prepare a rigorous fairness audit baseline for later phases — **not** to claim fairness or infer characteristics about individuals.

---

## 2. Group Sizes, Default Rates & Financial Proxy Indicators

### A. `SEX` (Recorded Binary Code)

| Group | Count | Share | Defaults | Default Rate | 95% Wilson CI | Median `LIMIT_BAL` | `% PAY_0 >= 1` | Median `BILL_AMT1` | Small Sample? |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | :---: |
| `1`: Male | 11,888 | 39.63% | 2,873 | **24.17%** | `23.41%`–`24.95%` | NT$130,000 | 24.01% | NT$24,185 | No |
| `2`: Female | 18,112 | 60.37% | 3,763 | **20.78%** | `20.19%`–`21.37%` | NT$150,000 | 21.89% | NT$21,097 | No |

- **Raw gap:** `3.39` percentage points (`chi2 = 47.71`, `df = 1`, Holm-adj. `p = 1.98e-11`, **Cramér's `V = 0.0399`** — very small effect size, statistically significant largely due to `n = 30,000`).

### B. `EDUCATION` (Raw & Collapsed Views)

| Group | Count | Share | Defaults | Default Rate | 95% Wilson CI | Median `LIMIT_BAL` | `% PAY_0 >= 1` | Small Sample? |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | :---: |
| `0`: Undoc. 0 | 14 | 0.05% | 0 | 0.00% | `0.00%`–`21.53%` | NT$215,000 | 21.43% | **Yes** |
| `1`: Graduate | 10,585 | 35.28% | 2,036 | **19.23%** | `18.50%`–`20.00%` | NT$200,000 | 20.16% | No |
| `2`: University | 14,030 | 46.77% | 3,330 | **23.73%** | `23.04%`–`24.45%` | NT$110,000 | 23.79% | No |
| `3`: High School | 4,917 | 16.39% | 1,237 | **25.16%** | `23.96%`–`26.39%` | NT$80,000 | 26.13% | No |
| `4`: Others | 123 | 0.41% | 7 | 5.69% | `2.78%`–`11.28%` | NT$200,000 | 13.01% | **Yes** (`<20` def.) |
| `5`: Undoc. 5 | 280 | 0.93% | 18 | 6.43% | `4.10%`–`9.93%` | NT$150,000 | 13.21% | **Yes** (`<20` def.) |
| `6`: Undoc. 6 | 51 | 0.17% | 8 | 15.69% | `8.17%`–`28.01%` | NT$100,000 | 9.80% | **Yes** |
| *Collapsed `0,4,5,6`* | *468* | *1.56%* | *33* | *7.05%* | *`5.06%`–`9.74%`* | *—* | *—* | *No* |

- Collapsed `EDUCATION` chi-square: `chi2 = 160.41`, `df = 3`, Holm-adj. `p = 7.48e-34`, **Cramér's `V = 0.0731`**. Notice how median `LIMIT_BAL` shifts more than twofold from High School (**NT$80,000**) to Graduate (**NT$200,000**)!

### C. `MARRIAGE` (Raw & Collapsed Views)

| Group | Count | Share | Defaults | Default Rate | 95% Wilson CI | Median `LIMIT_BAL` | `% PAY_0 >= 1` | Small Sample? |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | :---: |
| `0`: Undoc. 0 | 54 | 0.18% | 5 | 9.26% | `4.02%`–`19.91%` | NT$115,000 | 22.22% | **Yes** |
| `1`: Married | 13,659 | 45.53% | 3,206 | **23.47%** | `22.77%`–`24.19%` | NT$160,000 | 23.45% | No |
| `2`: Single | 15,964 | 53.21% | 3,341 | **20.93%** | `20.30%`–`21.57%` | NT$130,000 | 22.06% | No |
| `3`: Others | 323 | 1.08% | 84 | **26.01%** | `21.52%`–`31.05%` | NT$60,000 | 25.39% | No |
| *Collapsed `0,3`* | *377* | *1.26%* | *89* | *23.61%* | *`19.60%`–`28.15%`* | *—* | *—* | *No* |

- Collapsed `MARRIAGE` chi-square: `chi2 = 28.13`, `df = 2`, Holm-adj. `p = 2.34e-6`, **Cramér's `V = 0.0306`**.

### D. `AGE` Bands

| Band | Count | Share | Defaults | Default Rate | 95% Wilson CI | Median `LIMIT_BAL` | `% PAY_0 >= 1` | Small Sample? |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | :---: |
| `21–29` | 9,618 | 32.06% | 2,197 | **22.84%** | `22.01%`–`23.69%` | NT$90,000 | 24.07% | No |
| `30–39` | 11,238 | 37.46% | 2,276 | **20.25%** | `19.52%`–`21.01%` | NT$180,000 | 21.49% | No |
| `40–49` | 6,464 | 21.55% | 1,485 | **22.97%** | `21.96%`–`24.01%` | NT$160,000 | 21.95% | No |
| `50–59` | 2,341 | 7.80% | 582 | **24.86%** | `23.15%`–`26.65%` | NT$120,000 | 24.43% | No |
| `60–79` | 339 | 1.13% | 96 | **28.32%** | `23.79%`–`33.34%` | NT$160,000 | 28.61% | No *(tiny in 15% test slice!)* |

- Overall Mann–Whitney U test comparing `AGE` of default vs. non-default is **not significant** (`U = 78,076,624.5`, Holm-adj. `p = 0.3725`, `r_rb = 0.0072`) because the relationship is **U-shaped**, not monotonic — `30–39` has the lowest default rate while both `21–29` and `50–79` are higher.

![Fairness Default Rates by Demographics](figures/phase_03/fairness/fairness_default_rates_by_demographics.png)
![Fairness Financial Proxies](figures/phase_03/fairness/fairness_financial_proxies.png)

---

## 3. Core Fairness Considerations & Caveats

1. **Why omitting demographics does NOT eliminate bias ("fairness through unawareness" fails):** As shown in Figure `fairness_financial_proxies.png`, primary financial predictors correlate visibly with audit-only demographics — e.g., median `LIMIT_BAL` ranges from `NT$60,000` (`MARRIAGE=3`) to `NT$160,000` (`MARRIAGE=1`), and from `NT$80,000` (`EDUCATION=3`) to `NT$200,000` (`EDUCATION=1`); `PAY_0 >= 1` ranges from `20.16%` (`EDUCATION=1`) to `26.13%` (`EDUCATION=3`) and `28.61%` (`AGE 60–79`). Any model using `LIMIT_BAL` and `PAY_*` can therefore inherit indirect demographic disparities.
2. **Careful interpretation of group differences:** Raw default-rate differences reflect a **2005 single-bank historical portfolio**, including historical underwriting rules, credit-limit assignment decisions, macroeconomic conditions, and unobserved variables (income, household debt, employment stability). Group rates describe this dataset only and **never describe any individual**.
3. **Why fairness auditing must go beyond demographic parity:** When base default rates differ across groups (e.g., `19.23%` vs. `25.16%`), forcing equal positive-prediction rates (demographic parity) conflicts mathematically with equalized odds and subgroup calibration. Later fairness evaluation on the held-out test slice must inspect:
   - Positive prediction rate (demographic parity gap),
   - **True Positive Rate (TPR)** gap (equal opportunity),
   - **False Positive Rate (FPR)** gap (critical harm: reliable clients flagged as high risk),
   - **Group-level calibration** (predicted mean probability vs. observed default rate),
   - **Exact group sizes (`n`, `n_pos`, `n_neg`) and uncertainty intervals** (in a `15%` test split of `4,500` rows, `EDUCATION=0` has only ~`2` rows, `EDUCATION=6` ~`8`, `MARRIAGE=0` ~`8`, and `AGE 60–79` ~`51`!).
4. **Separate evaluation mandate:** Predictive performance (ROC-AUC, PR-AUC, F1, Brier) and fairness metrics must be reported **separately** — high overall AUC never proves equitable error rates across subgroups.
5. **Legal & ethical boundary:** This educational analysis is **not** compliant with fair-lending statutes (e.g., ECOA, FCRA, GDPR, EU AI Act) and must never be used to approve or deny real credit.
