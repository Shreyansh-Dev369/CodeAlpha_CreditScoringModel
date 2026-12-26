# Phase 08 — Fairness Audit Report

**Project:** CodeAlpha Credit Scoring Model (`CodeAlpha_CreditScoringModel`)  
**Frozen Model Audited:** `P06-05-rf-opt-unweighted` (v`1.0.0`, SHA-256 `B7E1E399...85DBB`, **read-only**)  
**Frozen Threshold:** `t* = 0.29` (`calibration_method = "none_raw"`)  
**Exact Phase 07 Test Reproduction Verified:** `True` (`TN=2,996, FP=508, FN=445, TP=551`; zero modification to frozen artifact or Phase 07 metrics)  
**Primary Audit Split:** Held-out **Test (`n = 4,500`, `996` defaults, base rate `22.13%`)** | **Stability Cross-Check:** **Validation (`n = 4,500`, `995` defaults, `22.11%`)**  
**Structured Outputs:** [fairness_metrics.csv](fairness_metrics.csv) (`50` rows), [fairness_disparity_summary.csv](fairness_disparity_summary.csv) (`12` rows)

> **Critical Context:** `SEX`, `EDUCATION`, `MARRIAGE`, and `AGE` were **strictly excluded** from the 43-feature predictive model matrix and verified aligned row-for-row via `split_manifest.json["record_ids"]`. Because financial features act as indirect proxies, excluding protected attributes does **not** eliminate disparities. This audit is educational and is **not** a legal fair-lending compliance determination.

---

## 1. Group Definitions & Small-Sample Policy

- **Original codes preserved verbatim** (never silently merged): `SEX` (`1: Male`, `2: Female`), `EDUCATION` (`0..6`), `MARRIAGE` (`0..3`), and `AGE_BAND` (`21–29, 30–39, 40–49, 50–59, 60–79`, matching Phase 03).
- **Explicit collapsed sensitivity views** (`EDUCATION_COLLAPSED: 0,4,5,6 → Others/Undoc.`, `MARRIAGE_COLLAPSED: 0,3 → Others/Undoc.`) are recorded separately in `fairness_metrics.csv`. Note even when collapsed, both remain underpowered in the 15% test split (`n = 68, n_pos = 2` and `n = 54, n_pos = 9`).
- **Absent code in Test:** `EDUCATION = 0` has `n = 0` in the test split (`absent_in_split = true`, `n = 2` in validation).
- **Small-sample flag:** Any group with `n < 100`, `n_pos < 20`, or `n_neg < 20` is flagged `small_sample_flag = true`, shaded gray with `*` in charts, and excluded from `max - min` disparity spans to prevent noisy estimates (e.g., `n = 8`) from distorting summary ratios.

---

## 2. Test-Set Group-Level Performance (`n = 4,500`, `t* = 0.29`)

| Attribute | Group | `n` (`n_pos`/`n_neg`) | Flag | Prevalence [95% CI] | Pred Rate | Calib Gap | Acc | Prec | Recall / TPR | FPR | FNR | Spec | F1 | TN / FP / FN / TP |
| --- | --- | ---: | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `SEX` | `1: Male` | 1,766 (448/1,318) | — | 25.4% [23.4–27.4] | 25.0% | -0.026 | 76.4% | 53.6% | 52.9% | 15.6% | 47.1% | 84.4% | 0.533 | 1113/205/211/237 |
| `SEX` | `2: Female` | 2,734 (548/2,186) | — | 20.0% [18.6–21.6] | 22.6% | +0.016 | 80.4% | 50.9% | 57.3% | 13.9% | 42.7% | 86.1% | 0.539 | 1883/303/234/314 |
| `EDUCATION` | `0: Undoc. (0)` | 0 (0/0) | *abs.* | — | — | — | — | — | — | — | — | — | — | 0/0/0/0 |
| `EDUCATION` | `1: Graduate` | 1,580 (320/1,260) | — | 20.3% [18.3–22.3] | 20.1% | -0.006 | 80.6% | 52.1% | 51.6% | 12.1% | 48.4% | 87.9% | 0.518 | 1108/152/155/165 |
| `EDUCATION` | `2: University` | 2,086 (477/1,609) | — | 22.9% [21.1–24.7] | 25.3% | +0.005 | 78.3% | 52.4% | 57.9% | 15.6% | 42.1% | 84.4% | 0.550 | 1358/251/201/276 |
| `EDUCATION` | `3: High School` | 766 (197/569) | — | 25.7% [22.7–28.9] | 27.8% | -0.012 | 74.9% | 51.2% | 55.3% | 18.3% | 44.7% | 81.7% | 0.532 | 465/104/88/109 |
| `EDUCATION` | `4: Others` | 20 (1/19) | *small* | 5.0% [0.9–23.6] | 10.0% | +0.099 | 95.0% | 50.0% | 100.0% | 5.3% | 0.0% | 94.7% | 0.667 | 18/1/0/1 |
| `EDUCATION` | `5: Undoc. (5)` | 40 (1/39) | *small* | 2.5% [0.4–12.9] | 0.0% | +0.102 | 97.5% | N/A | 0.0% | 0.0% | 100.0% | 100.0% | 0.000 | 39/0/1/0 |
| `EDUCATION` | `6: Undoc. (6)` | 8 (0/8) | *small* | 0.0% [0.0–32.4] | 0.0% | +0.127 | 100.0% | N/A | N/A | 0.0% | N/A | 100.0% | 0.000 | 8/0/0/0 |
| `MARRIAGE` | `0: Undoc. (0)` | 8 (0/8) | *small* | 0.0% [0.0–32.4] | 50.0% | +0.392 | 50.0% | 0.0% | N/A | 50.0% | N/A | 50.0% | 0.000 | 4/4/0/0 |
| `MARRIAGE` | `1: Married` | 2,063 (498/1,565) | — | 24.1% [22.3–26.0] | 23.3% | -0.022 | 78.5% | 55.6% | 53.6% | 13.6% | 46.4% | 86.4% | 0.546 | 1352/213/231/267 |
| `MARRIAGE` | `2: Single` | 2,383 (489/1,894) | — | 20.5% [18.9–22.2] | 23.6% | +0.016 | 79.2% | 49.4% | 56.9% | 15.0% | 43.1% | 85.0% | 0.529 | 1609/285/211/278 |
| `MARRIAGE` | `3: Others` | 46 (9/37) | *small* | 19.6% [10.7–33.2] | 26.1% | +0.046 | 80.4% | 50.0% | 66.7% | 16.2% | 33.3% | 83.8% | 0.571 | 31/6/3/6 |
| `AGE_BAND` | `21–29` | 1,414 (314/1,100) | — | 22.2% [20.1–24.4] | 26.4% | +0.016 | 78.6% | 51.5% | 61.1% | 16.5% | 38.9% | 83.5% | 0.559 | 919/181/122/192 |
| `AGE_BAND` | `30–39` | 1,700 (344/1,356) | — | 20.2% [18.4–22.2] | 21.5% | +0.001 | 80.1% | 50.7% | 53.8% | 13.3% | 46.2% | 86.7% | 0.522 | 1176/180/159/185 |
| `AGE_BAND` | `40–49` | 975 (221/754) | — | 22.7% [20.1–25.4] | 22.5% | -0.008 | 78.5% | 52.5% | 52.0% | 13.8% | 48.0% | 86.2% | 0.523 | 650/104/106/115 |
| `AGE_BAND` | `50–59` | 368 (104/264) | — | 28.3% [23.9–33.1] | 24.2% | -0.044 | 76.4% | 59.6% | 51.0% | 13.6% | 49.0% | 86.4% | 0.549 | 228/36/51/53 |
| `AGE_BAND` | `60–79` | 43 (13/30) | *small* | 30.2% [18.6–45.1] | 30.2% | -0.058 | 67.4% | 46.2% | 46.2% | 23.3% | 53.8% | 76.7% | 0.462 | 23/7/7/6 |

*(Validation split metrics and full precision CIs are stored in [fairness_metrics.csv](fairness_metrics.csv).)*

---

## 3. Fairness Disparity Metrics & Mathematical Definitions (Powered Groups Only)

- **Demographic Parity Difference (DPD):** `max_g P(Ŷ=1 | G=g) − min_g P(Ŷ=1 | G=g)` (0 = equal flagging rates).
- **Demographic Parity Ratio (DPR):** `min_g P(Ŷ=1 | G=g) / max_g P(Ŷ=1 | G=g)` (1.0 = equal; `0.80` rule-of-thumb shown purely as context, **not** a legal pass/fail standard).
- **Equal Opportunity Difference (EOD / TPR Diff):** `max_g TPR_g − min_g TPR_g` (equal detection of true defaults).
- **FPR Difference:** `max_g FPR_g − min_g FPR_g` (critical harm: creditworthy clients flagged unevenly).
- **FNR Difference:** `max_g FNR_g − min_g FNR_g` (equals TPR Diff since `FNR = 1 − TPR`).
- **Equalized Odds Max Diff:** `max(TPR Diff, FPR Diff)`.
- **Calibration Gap Range:** `max_g (E[p̂|g] − P(Y=1|g)) − min_g (E[p̂|g] − P(Y=1|g))`.

| Attribute (Powered Groups) | Split | Prev Diff | DPD | DPR | EOD (TPR Diff) | FPR Diff | FNR Diff | EOdds Max | Calib Gap Range |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SEX` (Male, Female) | **Test** | `0.0532` | `0.0246` | `0.9017` | `0.0440` | `0.0169` | `0.0440` | `0.0440` | `0.0417` |
| `SEX` (Male, Female) | Val | `0.0043` | `0.0162` | `0.9311` | `0.0259` | `0.0111` | `0.0259` | `0.0259` | `0.0057` |
| `EDUCATION` (Grad, Univ, HS) | **Test** | `0.0546` | **`0.0774`** | **`0.7215`** | `0.0630` | **`0.0621`** | `0.0630` | `0.0630` | `0.0170` |
| `EDUCATION` (Grad, Univ, HS) | Val | `0.0809` | **`0.0896`** | **`0.6717`** | `0.0351` | **`0.0632`** | `0.0351` | `0.0632` | `0.0405` |
| `MARRIAGE` (Married, Single) | **Test** | `0.0362` | `0.0036` | `0.9848` | `0.0324` | `0.0144` | `0.0324` | `0.0324` | `0.0383` |
| `MARRIAGE` (Married, Single) | Val | `0.0285` | `0.0079` | `0.9658` | `0.0321` | `0.0041` | `0.0321` | `0.0321` | `0.0239` |
| `AGE_BAND` (21–59; 4 bands) | **Test** | `0.0803` | `0.0491` | **`0.8139`** | **`0.1019`** | `0.0318` | **`0.1019`** | **`0.1019`** | `0.0606` |
| `AGE_BAND` (21–59; 4 bands) | Val | `0.0570` | `0.0372` | `0.8465` | `0.0587` | `0.0280` | `0.0587` | `0.0587` | `0.0597` |

---

## 4. Analytical Findings (Evidence, Not Fairness Claims)

1. **Clear proxy-mediated disparity across `EDUCATION` (consistent on Test & Val):** Even with `EDUCATION` excluded, High School clients are flagged at `27.8%` vs. Graduate at `20.1%` (**DPR = `0.7215` on Test, `0.6717` on Validation** — below the `0.80` context reference on *both* independent splits!), and **FPR rises from `12.1%` (Graduate) to `18.3%` (High School) (`+6.2 pp`, replicated `+6.3 pp` on Val)**. This aligns directly with Phase 03 EDA proxy findings (median `LIMIT_BAL`: NT\$80k High School vs. NT\$200k Graduate; `PAY_0 >= 1`: `26.1%` vs. `20.2%`).
2. **Age-band recall & calibration gaps (`AGE_BAND`):** Younger clients (`21–29`) have the highest flagging rate (`26.4%`), highest TPR (`61.1%`), and highest FPR (`16.5%`), whereas `50–59` shows lower TPR (`51.0%`) and **systematic risk underestimation (`calib gap = -0.044`, observed `28.3%` vs. mean pred `23.8%`)**. Note that `AGE 50–59` (`n = 368`, `104` defaults) has wide Wilson CIs (`TPR 41.5%–60.4%`), and validation TPR flipped highest for `50–59` (`58.9%`), reminding us **not** to over-interpret unstable subgroup point estimates without CIs!
3. **`SEX` and `MARRIAGE` show smaller flagging gaps but subtle calibration offsets:** On Test, Female clients have lower base default (`20.0%` vs. `25.4%`) yet mean predicted risk is slightly higher than actual (`+0.016`) vs. Male underpredicted (`-0.026`), yielding a `4.2 pp` calibration-gap range (`0.6 pp` on Validation, indicating some split sampling variation). Similarly, `MARRIAGE` Married vs. Single differs by only `0.36 pp` in flagging rate (`DPR = 0.985`), yet Single shows `+0.016` overprediction vs. Married `-0.022` on Test.
4. **Why no single metric certifies fairness:** When observed base rates differ across groups (e.g., `19.2%` vs. `25.2%` in full dataset; `20.2%` vs. `28.3%` across `AGE` bands on Test), demographic parity, equalized odds, and subgroup calibration cannot all hold simultaneously (*impossibility theorem*). **Observed disparities warrant deeper causal/data investigation — not automatic conclusions or blind threshold manipulation.**

## 5. Visualizations

- [default_prevalence_by_group.png](../../visualizations/fairness/default_prevalence_by_group.png)
- [predicted_default_rate_by_group.png](../../visualizations/fairness/predicted_default_rate_by_group.png)
- [recall_by_group.png](../../visualizations/fairness/recall_by_group.png)
- [fpr_by_group.png](../../visualizations/fairness/fpr_by_group.png)
- [fnr_by_group.png](../../visualizations/fairness/fnr_by_group.png)
- [accuracy_precision_by_group.png](../../visualizations/fairness/accuracy_precision_by_group.png)
- [fairness_disparity_summary.png](../../visualizations/fairness/fairness_disparity_summary.png)
