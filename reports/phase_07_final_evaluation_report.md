# Phase 07 — Final Evaluation Report

**Project:** CodeAlpha Machine Learning Internship — Credit Scoring Model (`CodeAlpha_CreditScoringModel`)  
**Phase:** 07 — Decision Threshold Optimization, Probability Calibration & Final Test Evaluation  
**Dataset:** [UCI Default of Credit Card Clients (ID: 350)](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) | **DOI:** `10.24432/C55S3H` | **License:** CC BY 4.0  
**Frozen Model:** `P06-05-rf-opt-unweighted` (version `1.0.0`, `calibration_method = "none_raw"`, frozen threshold `t* = 0.29`)  
**Frozen Timestamp (UTC):** `2026-12-25T12:21:32.523350+00:00`  
**One-Shot Test Evaluation Timestamp (UTC):** `2026-12-25T12:22:12.425648+00:00`  
**Status:** Complete & Locked (`models/final/test_evaluation_lock.json`) — **STOPPED awaiting approval before Phase 08.**

> **Educational & Responsible-Use Disclaimer:** This model estimates next-month default probability on historical 2005 credit-card data from a single Taiwanese bank (NT\$). It is strictly an **educational ML project**, not a production underwriting tool, credit bureau score, or legally compliant lending decision system. Predictive performance does not establish fairness.

---

## 1. Previous-Phase Audit Summary

Prior to freezing or touching `X_test.csv`, Phases 01–06 were audited and documented in [phase_07_pre_final_audit.md](phase_07_pre_final_audit.md):

| Verification Item | Status | Observed Evidence |
| --- | :---: | --- |
| Raw CSV integrity (`data/raw/default_of_credit_card_clients.csv`) | PASS | SHA-256 `45BCF4DF62FF2E237A74EB155CABFB4BBBC171219A0637DAEF44FDAD07503DD0` |
| Validated CSV integrity (`data/processed/credit_card_clients_validated.csv`) | PASS | SHA-256 `53AA6200256BE217C95EF227731905CB563907988D6E5B2C7D4647CDD88FE997` |
| Stratified 70/15/15 split (`random_state=42`) | PASS | Train `21,000` (`4,645` defaults, `22.1190%`), Val `4,500` (`995`, `22.1111%`), Test `4,500` (`996`, `22.1333%`) |
| Record ID separation | PASS | `0` overlap across Train/Val, Train/Test, Val/Test |
| Shared identical profiles (logged transparency) | NOTE | `19`-financial: `68`/`65`/`40`; `23`-feature: `9`/`12`/`2` (no duplicate IDs; retained verbatim) |
| Feature schema & exclusions | PASS | `19` raw financial + `24` stateless engineered = `43` features; `ID`, `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`, and target excluded from `X` |
| Separate fairness metadata | PASS | `fairness_train.csv`, `fairness_validation.csv`, `fairness_test.csv` intact for Phase 08 |
| Target naming standardization | PASS | `default_payment_next_month` (`1 = Default`, `0 = No Default`), mapped from UCI raw CSV `Y` |
| Phase 05 baseline artifacts (`8` models) | PASS | Preserved untouched in `models/baseline/` and `reports/phase_05_experiments.csv` |
| Phase 06 optimized artifacts (`6` models) | PASS | All `6` `.joblib` bundles reloaded and reproduced stored validation PR-AUC (`< 1e-6`) |
| Pre-Phase-07 test-set quarantine | PASS | `test_set_loaded_or_evaluated = false` in Phase 06; `X_test.csv` untouched until Stage B of Phase 07 |

---

## 2. Candidate Model Comparison (Train CV & Validation Only)

All `6` optimized Phase 06 candidates (plus baseline comparisons in [phase_06_baseline_vs_optimized.csv](model_comparison/phase_06_baseline_vs_optimized.csv)) were compared at the reference threshold `t = 0.50` using **5-fold train-only CV** and **validation only** (`n = 4,500`, `995` defaults).

| Experiment ID | Model | CV PR-AUC | CV ROC-AUC | Val PR-AUC | Val ROC-AUC | Val P (`0.50`) | Val R (`0.50`) | Val F1 (`0.50`) | Val BalAcc | Val Brier | Size |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `P06-01-logreg-opt-unweighted` | LogReg (L1, unwt) | `0.5520±0.0114` | `0.7805±0.0082` | 0.5302 | 0.7704 | 0.6418 | 0.3457 | 0.4494 | 0.6455 | 0.1377 | `4.4 KB` |
| `P06-02-logreg-opt-balanced` | LogReg (L1, bal) | `0.5486±0.0108` | `0.7813±0.0076` | 0.5245 | 0.7719 | 0.4644 | 0.6171 | 0.5300 | 0.7075 | 0.1837 | `4.4 KB` |
| `P06-03-dtree-opt-unweighted` | DTree (unwt) | `0.5325±0.0064` | `0.7666±0.0106` | 0.5126 | 0.7583 | 0.6369 | 0.3508 | 0.4524 | 0.6470 | 0.1418 | `10.0 KB` |
| `P06-04-dtree-opt-balanced` | DTree (bal) | `0.5394±0.0108` | `0.7685±0.0111` | 0.5102 | 0.7509 | 0.4154 | 0.6271 | 0.4998 | 0.6883 | 0.1904 | `10.8 KB` |
| **`P06-05-rf-opt-unweighted`** | **RF (unwt, 300t, d=6)** | `0.5672±0.0127` | `0.7870±0.0099` | **0.5577** | **0.7794** | **0.6629** | 0.3518 | 0.4596 | 0.6505 | **0.1358** | `1.08 MB` |
| `P06-06-rf-opt-balanced` | RF (bal, 300t, d=6) | `0.5675±0.0129` | `0.7870±0.0103` | 0.5573 | 0.7794 | 0.4695 | 0.6040 | 0.5284 | 0.7051 | 0.1799 | `1.14 MB` |

*(Source: [phase_06_optimization_summary.json](metrics/phase_06_optimization_summary.json) and [phase_06_baseline_vs_optimized.csv](model_comparison/phase_06_baseline_vs_optimized.csv).)*

---

## 3. Final Model Selection Rationale

**Selected candidate:** `P06-05-rf-opt-unweighted` (regularized unweighted `RandomForestClassifier` on the approved 43-feature Config B unscaled pipeline).

- **Strongest threshold-free ranking:** Highest validation **PR-AUC (`0.5577`)** (`+0.0275` vs. `P06-01` LogReg, `+0.0451` vs. `P06-03` DTree) and tied-highest validation **ROC-AUC (`0.7794`)**, consistent with 5-fold train-only CV (`PR-AUC 0.5672 ± 0.0127`, `ROC-AUC 0.7870 ± 0.0099`).
- **Best probability quality:** Lowest validation **Brier score (`0.1358`)**, with mean predicted probability `0.2201` closely matching the observed validation default rate (`0.2211`).
- **Why unweighted over `class_weight="balanced"`:** `P06-05` and `P06-06` achieve virtually identical ranking (`ROC-AUC 0.7794` vs. `0.7794`; `PR-AUC 0.5577` vs. `0.5573`), whereas `class_weight="balanced"` inflates mean predicted probability to `0.4243` and degrades Brier from `0.1358` to `0.1799` (`+0.0442`). Retaining unweighted probabilities and adjusting the decision threshold preserves calibrated-scale risk scores while achieving strong recall.
- **Tight regularization & compact footprint:** Optimization dramatically reduced Phase 05 baseline RF overfitting (`ROC-AUC` gap `0.1357 → 0.0323`; `PR-AUC` gap `0.2365 → 0.0518`) while cutting disk size to `1,080,694` bytes (`~1.03 MiB`, Phase 06 artifact) / `1,126,002` bytes (`~1.07 MiB`, final frozen bundle).
- **Trade-offs & deferred options:** `P06-01-logreg-opt-unweighted` (`4.4 KB`) remains the most interpretable linear benchmark (`-0.0090` ROC-AUC, `-0.0275` PR-AUC behind RF). Phase 06's `core_33` feature ablation was intentionally **not** retrained in Phase 07 to respect the strict Phase 07 ban on new feature/hyperparameter searches.

---

## 4. Probability Calibration Methodology & Results

**Discrimination vs. Calibration:** Discrimination (ROC-AUC, PR-AUC) measures how well predicted probabilities rank defaults above non-defaults. Calibration (reliability curve, Brier score, log loss, ECE) measures how closely predicted probability magnitudes match observed default frequencies.

To avoid overfitting a calibrator on validation data or leaking test labels, both **Sigmoid / Platt scaling** and **Isotonic regression** were fitted strictly via **5-fold cross-validation on training data (`n = 21,000`)** and evaluated on **validation (`n = 4,500`, base rate `0.221111`)**.

| Calibration Method | Mean Pred Prob | Brier Score | Log Loss | ECE (10 Quantile Bins) | Val ROC-AUC | Val PR-AUC | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`none_raw` (uncalibrated RF)** | `0.220092` | `0.135763` | `0.431103` | **`0.016632`** | `0.779392` | `0.557666` | **RETAINED** |
| `sigmoid` (Platt, 5-fold CV) | `0.219788` | `0.135884` | `0.431191` | `0.017847` | `0.779653` | `0.557740` | Rejected |
| `isotonic` (5-fold CV) | `0.219897` | `0.135642` | `0.430140` | `0.017865` | `0.779371` | `0.555539` | Rejected |

*(Source: [phase_07_calibration_comparison.csv](metrics/phase_07_calibration_comparison.csv); visual: [calibration_comparison_validation.png](figures/phase_07/calibration_comparison_validation.png).)*

**Decision rationale:** The pre-registered selection rule required `>= 0.0005` validation Brier reduction while keeping ROC-AUC drop `<= 0.0050`. Because the regularized Random Forest (`max_depth=6, min_samples_leaf=20`) already produced well-aligned probabilities (`mean = 0.2201` vs. `0.2211`, lowest `ECE = 0.0166`), `sigmoid` slightly worsened Brier (`+0.000121`) and `isotonic` improved Brier by only `0.000121` while hurting PR-AUC (`-0.002127`) and ECE (`+0.001233`). Retaining `none_raw` avoids unnecessary wrapper complexity and preserves PR-AUC.

---

## 5. Decision Threshold Optimization & Sensitivity Analysis (Validation Only)

Using the frozen `none_raw` validation probabilities (`n = 4,500`, `995` defaults), thresholds were swept from `0.05` to `0.95` in steps of `0.01` ([phase_07_threshold_sweep.csv](metrics/phase_07_threshold_sweep.csv), [threshold_optimization_validation.png](figures/phase_07/threshold_optimization_validation.png)).

**Primary Objective (no bank-specific cost matrix available):** Maximize validation **F1-score** for Class `1` (Default), balancing precision and recall rather than optimizing accuracy alone.

| Scenario | Threshold | Acc | Precision | Recall | F1 | F2 | Spec | BalAcc | MCC | FPR | FNR | Pred Pos (%) | TN / FP / FN / TP | Hyp. Cost/1k (2:1 / 3:1 / 5:1) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `reference_0_50` | `0.50` | 0.8171 | 0.6629 | 0.3518 | 0.4596 | 0.3882 | 0.9492 | 0.6505 | 0.3881 | 0.0508 | 0.6482 | 528 (`11.73%`) | `3327 / 178 / 645 / 350` | `326.22 / 469.56 / 756.22` |
| **`max_f1_primary` (selected)** | **`0.29`** | 0.7956 | 0.5370 | 0.5467 | **0.5418** | 0.5448 | 0.8662 | 0.7065 | 0.4103 | 0.1338 | 0.4533 | 1013 (`22.51%`) | `3036 / 469 / 451 / 544` | `304.67 / 404.89 / 605.33` |
| `max_balanced_accuracy` | `0.25` | 0.7769 | 0.4961 | 0.5809 | 0.5352 | 0.5617 | 0.8325 | **0.7067** | 0.3917 | 0.1675 | 0.4191 | 1165 (`25.89%`) | `2918 / 587 / 417 / 578` | `315.78 / 408.44 / 593.78` |
| `max_f2_recall_emphasis` | `0.12` | 0.5500 | 0.3133 | **0.8683** | 0.4604 | **0.6411** | 0.4596 | 0.6640 | 0.2794 | 0.5404 | 0.1317 | 2758 (`61.29%`) | `1611 / 1894 / 131 / 864` | `479.11 / 508.22 / 566.44` |
| `hyp_cost_fn2_fp1` | `0.33` | 0.8053 | 0.5655 | 0.5166 | 0.5399 | 0.5257 | 0.8873 | 0.7019 | 0.4175 | 0.1127 | 0.4834 | 909 (`20.20%`) | `3110 / 395 / 481 / 514` | **`301.56`** / `408.44 / 622.22` |
| `hyp_cost_fn3_fp1` | `0.29` | 0.7956 | 0.5370 | 0.5467 | 0.5418 | 0.5448 | 0.8662 | 0.7065 | 0.4103 | 0.1338 | 0.4533 | 1013 (`22.51%`) | `3036 / 469 / 451 / 544` | `304.67` / **`404.89`** / `605.33` |
| `hyp_cost_fn5_fp1` | `0.14` | 0.6200 | 0.3462 | 0.8090 | 0.4849 | 0.6384 | 0.5663 | 0.6877 | 0.3117 | 0.4337 | 0.1910 | 2325 (`51.67%`) | `1985 / 1520 / 190 / 805` | `422.22 / 464.44` / **`548.89`** |

*(Source: [phase_07_threshold_sensitivity.csv](metrics/phase_07_threshold_sensitivity.csv).)*

**Key observations:**
- Moving from `t = 0.50` to `t* = 0.29` raises validation recall from `35.18%` to `54.67%` (`+194` true defaults caught, `FN: 645 → 451`) at the expense of `+291` false positives (`FP: 178 → 469`), lifting F1 from `0.4596` to `0.5418` (`+0.0822`) and balanced accuracy from `0.6505` to `0.7065`, while lowering headline accuracy by `0.0216` (confirming why accuracy misleads under class imbalance).
- Predicted positive share at `t* = 0.29` (`22.51%`) closely aligns with the base rate (`22.11%`).
- **Hypothetical cost caveat:** The `2:1`, `3:1`, and `5:1` (`FN:FP`) columns represent dimensionless unit-cost sensitivity scenarios only — **not** real monetary bank loss rates. We make no claim that `t* = 0.29` is economically optimal.

---

## 6. Frozen Final Model Configuration

Before loading `X_test.csv`, the complete pipeline and configuration were frozen and checksummed in `models/final/` (tracked snapshot: [phase_07_final_config.json](phase_07_final_config.json)):

- **Pipeline Bundle:** `models/final/final_credit_scoring_pipeline.joblib` (`1,126,002` bytes)
- **SHA-256:** `B7E1E3991338C201EC8D18240B0DD9AAD6DFC40408450D31E5FB678308C85DBB`
- **Estimator:** `RandomForestClassifier(n_estimators=300, criterion="entropy", max_depth=6, max_features=0.4, min_samples_split=40, min_samples_leaf=20, bootstrap=True, class_weight=None, random_state=42, n_jobs=-1)`
- **Preprocessing:** Config B unscaled Scikit-learn `ColumnTransformer` integrated inside the saved `Pipeline` (`43` ordered input features — `19` raw financial + `24` engineered; schema in [final_feature_schema.json](../models/final/final_feature_schema.json))
- **Calibration:** `none_raw` (raw RF probabilities retained)
- **Frozen Decision Threshold:** `0.29` (`final_threshold_config.json`)
- **Dataset Version:** `uci_350_phase_04_v1`

---

## 7. Final Untouched Test Evaluation (Single Locked Run)

Executed **once** via `evaluate_frozen_model_on_test()` after SHA-256 verification and lock creation ([test_evaluation_lock.json](../models/final/test_evaluation_lock.json)). **No parameters, thresholds, features, or models were changed after viewing test results.**

- **Test Set Size:** `n = 4,500` (`3,504` non-defaults, `996` defaults; base rate `0.221333`)
- **Test Probability Alignment:** Mean predicted probability `0.221027` vs. observed `0.221333`; `log_loss = 0.429121`; `ECE (10 quantile bins) = 0.009998`

### 7.1 Primary Metrics (`t* = 0.29`) with 95% Stratified Bootstrap CIs (`2,000` Resamples)

| Metric | Test (`t* = 0.29`) | 95% Bootstrap CI | Reference Test (`t = 0.50`) |
| --- | ---: | :---: | ---: |
| Accuracy | `0.788222` | `[0.777550, 0.800000]` | `0.818000` |
| Precision (Class 1) | `0.520302` | `[0.497577, 0.546202]` | `0.668571` |
| Recall (Class 1) | `0.553213` | `[0.523067, 0.583358]` | `0.352410` |
| **F1-Score (Class 1)** | **`0.536253`** | `[0.512179, 0.560468]` | `0.461538` |
| **ROC-AUC** | **`0.781298`** | `[0.764833, 0.797557]` | `0.781298` |
| **PR-AUC (Avg Precision)** | **`0.557566`** | `[0.528174, 0.587325]` | `0.557566` |
| Specificity (Class 0) | `0.855023` | `[0.843607, 0.867295]` | `0.950342` |
| Balanced Accuracy | `0.704118` | `[0.687831, 0.720395]` | `0.651376` |
| MCC | `0.399514` | `[0.368766, 0.431122]` | `0.391517` |
| **Brier Score** | **`0.134768`** | `[0.129925, 0.139346]` | `0.134768` |

*(Bootstrap intervals quantify finite-sample uncertainty only and were not used for tuning. Source: [phase_07_final_test_metrics.json](metrics/phase_07_final_test_metrics.json).)*

### 7.2 Confusion Matrices & Classification Report

- **Frozen `t* = 0.29` (`1,059` predicted defaults, `23.53%`):** `TN = 2,996`, `FP = 508`, `FN = 445`, `TP = 551`.
- **Reference `t = 0.50` (`525` predicted defaults, `11.67%`):** `TN = 3,330`, `FP = 174`, `FN = 645`, `TP = 351`.

| Class / Average (`t* = 0.29`) | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| No Default (`0`) | `0.8707` | `0.8550` | `0.8628` | `3,504` |
| Default (`1`) | `0.5203` | `0.5532` | `0.5363` | `996` |
| Macro Average | `0.6955` | `0.7041` | `0.6995` | `4,500` |
| Weighted Average | `0.7931` | `0.7882` | `0.7905` | `4,500` |

### 7.3 Evaluation Figures

- Confusion matrix: [final_test_confusion_matrix.png](figures/phase_07/final_test_confusion_matrix.png)
- ROC curve: [final_test_roc_curve.png](figures/phase_07/final_test_roc_curve.png)
- Precision-Recall curve: [final_test_pr_curve.png](figures/phase_07/final_test_pr_curve.png)
- Reliability & probability histogram: [final_test_calibration_curve.png](figures/phase_07/final_test_calibration_curve.png)
- CV vs. Validation vs. Test summary: [generalization_cv_val_test.png](figures/phase_07/generalization_cv_val_test.png)

---

## 8. Generalization Analysis (Train CV vs. Validation vs. Untouched Test)

| Split | ROC-AUC | PR-AUC | F1 | Recall | Precision | Balanced Acc | Brier Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train 5-Fold CV (`t = 0.50`) | `0.786972` | `0.567176` | `0.481506` | `0.369860` | `0.690700` | `0.661359` | *(not recorded in Phase 06 CV)* |
| Validation (`t* = 0.29`) | `0.779392` | `0.557666` | `0.541833` | `0.546734` | `0.537019` | `0.706462` | `0.135763` |
| Untouched Test (`t* = 0.29`) | `0.781298` | `0.557566` | `0.536253` | `0.553213` | `0.520302` | `0.704118` | `0.134768` |

*(Source: [phase_07_cv_val_test_comparison.csv](model_comparison/phase_07_cv_val_test_comparison.csv).)*

**Interpretation:** Validation and untouched test results agree remarkably closely across every metric:
- `ROC-AUC`: `0.7794 → 0.7813` (`+0.0019`, well inside the 95% CI `[0.7648, 0.7976]`).
- `PR-AUC`: `0.5577 → 0.5576` (`-0.0001`).
- `F1 (t* = 0.29)`: `0.5418 → 0.5363` (`-0.0056`), with `Recall` slightly higher (`0.5467 → 0.5532`) and `Precision` slightly lower (`0.5370 → 0.5203`).
- `Balanced Accuracy`: `0.7065 → 0.7041` (`-0.0023`).
- `Brier Score`: `0.1358 → 0.1348` (`-0.0010`), and `ECE` improved from `0.0166` (Val) to `0.0100` (Test).

This indicates stable generalization with no meaningful validation-to-test optimism or overfitting. Notice the slight `CV → Val/Test` gap on ranking (`ROC-AUC -0.0057`, `PR-AUC -0.0096`) is within roughly `1` CV standard deviation (`±0.0099` / `±0.0127`).

---

## 9. Reproducibility & Clean-Process Determinism Note

- **Exact environment:** Python `3.14.6`, `numpy 2.5.5`, `pandas 3.1.2`, `scipy 1.18.1`, `scikit-learn 1.10.0`, `joblib 1.6.0` (see [reproducibility_config.json](../models/final/reproducibility_config.json)).
- **Multi-threaded float summation finding:** Strict `np.array_equal(p1, p2)` across separate processes returned `False` with `n_jobs=-1` due to non-deterministic parallel tree summation order. Verification measured `MAX_ABS_DIFF = 1.1102230246251565e-16` (`1` ULP in `float64`), `np.allclose(..., atol=1e-14) = True`, and exact `np.array_equal == True` when `n_jobs=1`. Predictions and hard labels are numerically reproducible; callers requiring bit-for-bit equality can set `n_jobs=1` on the loaded classifier step at inference time (without altering the frozen artifact).
- **Commands (do NOT delete `test_evaluation_lock.json` or re-run test evaluation):**
  - Load frozen artifact and score new records matching `final_feature_schema.json`:
    ```powershell
    .\.venv\Scripts\python.exe -c "import joblib, json; m=joblib.load('models/final/final_credit_scoring_pipeline.joblib'); t=json.load(open('models/final/final_threshold_config.json'))['selected_threshold']; print(type(m).__name__, t)"
    ```
  - Re-run tests (keeping temp dirs on `D:` while `C:` is full):
    ```powershell
    $env:TMP = 'D:\ML-01\CodeAlpha_CreditScoringModel\.tmp'
    $env:TEMP = $env:TMP
    $env:MPLCONFIGDIR = 'D:\ML-01\CodeAlpha_CreditScoringModel\.tmp\mpl'
    .\.venv\Scripts\python.exe -m pytest --basetemp=.tmp\pytest
    ```

---

## 10. Limitations, Bias Risks & Responsible Use

1. **Historical & geographic specificity:** Data come from 2005 Taiwanese credit-card clients of one bank (NT\$). Consumer behavior, macroeconomic regimes, lending rules, and bureau data differ materially from modern global portfolios.
2. **No fairness guarantee:** Predictive metrics do **not** measure equity across demographic groups. Excluding `SEX`, `EDUCATION`, `MARRIAGE`, and `AGE` from `X` prevents direct use but **does not eliminate proxy discrimination** through financial features (e.g., credit limit, utilization, repayment behavior). Fairness auditing is reserved for **Phase 08** using the preserved `fairness_{train,validation,test}.csv` files.
3. **No business-loss optimality claim:** Without real institution loss-given-default, exposure-at-default, interest margin, and operational review costs, `t* = 0.29` optimizes statistical F1 only.
4. **Shared financial profiles:** Minor overlap exists in identical feature vectors across splits (`19`-feature: `68/65/40`; `23`-feature: `9/12/2`) with `0` overlapping `ID`s; preserved transparently per Phase 04 audit.
5. **High false-negative rate remains:** Even at `t* = 0.29`, `445` of `996` actual defaults (`44.7%`) are missed on test, while `508` of `3,504` non-defaults (`14.5%`) are flagged. Real lending would require additional bureau/cash-flow signals, governance, regulatory validation, monitoring, and human review.
6. **Deferred Phase 06/08 items:** `core_33` feature-set retraining, SHAP/feature-attribution explainability, demographic fairness metrics, and Streamlit UI are intentionally out of scope for Phase 07.

---

## 11. Final Artifact Locations

| Artifact | Path |
| --- | --- |
| Frozen complete pipeline bundle | [final_credit_scoring_pipeline.joblib](../models/final/final_credit_scoring_pipeline.joblib) |
| Final model config | [final_model_config.json](../models/final/final_model_config.json) |
| Frozen threshold config | [final_threshold_config.json](../models/final/final_threshold_config.json) |
| Feature schema | [final_feature_schema.json](../models/final/final_feature_schema.json) |
| Model metadata | [final_model_metadata.json](../models/final/final_model_metadata.json) |
| Reproducibility config | [reproducibility_config.json](../models/final/reproducibility_config.json) |
| Test evaluation metrics (bundle copy) | [final_test_evaluation_metrics.json](../models/final/final_test_evaluation_metrics.json) |
| One-shot test lock | [test_evaluation_lock.json](../models/final/test_evaluation_lock.json) |
| Tracked final config snapshot | [phase_07_final_config.json](phase_07_final_config.json) |
| Calibration comparison CSV | [phase_07_calibration_comparison.csv](metrics/phase_07_calibration_comparison.csv) |
| Threshold sweep CSV | [phase_07_threshold_sweep.csv](metrics/phase_07_threshold_sweep.csv) |
| Threshold sensitivity CSV | [phase_07_threshold_sensitivity.csv](metrics/phase_07_threshold_sensitivity.csv) |
| Final test metrics JSON | [phase_07_final_test_metrics.json](metrics/phase_07_final_test_metrics.json) |
| CV vs. Val vs. Test CSV | [phase_07_cv_val_test_comparison.csv](model_comparison/phase_07_cv_val_test_comparison.csv) |
| Phase 07 visualizations (`7` PNGs) | [reports/figures/phase_07/](figures/phase_07) |
| Pre-finalization audit | [phase_07_pre_final_audit.md](phase_07_pre_final_audit.md) |
| Completion audit | [phase_07_completion_audit.md](phase_07_completion_audit.md) |
| Source modules | [calibration_and_threshold.py](../src/evaluation/calibration_and_threshold.py), [phase07_plots.py](../src/evaluation/phase07_plots.py), [final_evaluation.py](../src/models/final_evaluation.py) |
| Automated tests | [test_final_evaluation_phase07.py](../tests/test_final_evaluation_phase07.py) |
