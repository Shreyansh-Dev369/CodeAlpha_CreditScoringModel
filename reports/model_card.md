# Model Card — Credit Scoring Model (`P06-05-rf-opt-unweighted`)

---

## 1. Model Name & Version
- **Model Identifier:** `P06-05-rf-opt-unweighted`
- **Release Version:** `1.0.0` (frozen `2026-12-25T12:21:32.523350+00:00`)
- **Artifact:** [final_credit_scoring_pipeline.joblib](../models/final/final_credit_scoring_pipeline.joblib) (`1,126,002` bytes)
- **SHA-256:** `B7E1E3991338C201EC8D18240B0DD9AAD6DFC40408450D31E5FB678308C85DBB`

## 2. Project Purpose
Educational machine learning project developed for the **CodeAlpha Machine Learning Internship (ML-01: Credit Scoring Model)** to demonstrate rigorous, leakage-safe, reproducible binary default-risk classification, explainability, and responsible-AI auditing.

## 3. Intended Use
- Educational study, portfolio demonstration, and methodological research on credit-default risk modeling workflows (data auditing, feature engineering, baseline comparison, hyperparameter optimization, calibration checking, threshold selection, Saabas/permutation explainability, and subgroup fairness auditing).

## 4. Prohibited or Inappropriate Uses
- Real-world loan, credit-card, insurance, housing, or employment approval/rejection decisions.
- Credit bureau scoring, risk-based pricing, or automated adverse-action notice generation.
- Evaluation or deployment on modern lending portfolios or non-Taiwanese populations without complete data replacement, governance, and regulatory certification.

## 5. Dataset Source & License
- **Source:** [UCI Machine Learning Repository — Default of Credit Card Clients (ID: 350)](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
- **DOI:** `https://doi.org/10.24432/C55S3H`
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- **Original Study:** Yeh, I-C., & Lien, C-h. (2009), *Expert Systems with Applications*, 36(2), 2473–2480 (`10.1016/j.eswa.2007.12.020`).

## 6. Dataset Description
- `30,000` credit-card client records from a single Taiwanese bank in **2005** (monetary fields in NT\$), `25` raw columns (`ID`, `X1–X23`, target `Y`), `0` missing values, `0` duplicate `ID`s.
- Target standardized to `default_payment_next_month` (`1 = Default`, `0 = No Default`).
- Class distribution: `6,636` defaults (`22.12%`) vs. `23,364` non-defaults (`77.88%`).
- Deterministic stratified 70/15/15 split (`random_state = 42`): Train `21,000` (`4,645` defaults, `22.1190%`), Validation `4,500` (`995`, `22.1111%`), Test `4,500` (`996`, `22.1333%`).

## 7. Training Methodology
- Stratified 5-fold cross-validation strictly inside `X_train` (`21,000` rows) via `RandomizedSearchCV` (`18` candidates, refit metric: `pr_auc` / Average Precision).
- Preprocessing embedded inside the Scikit-learn `Pipeline` during every CV fold (no full-dataset fitting, no validation/test leakage).
- Model selected over `5` other Phase 06 optimized candidates (`P06-01`..`P06-06`) using **CV and validation only** (`X_test.csv` remained quarantined until Phase 07 Stage B).

## 8. Feature Description
- **`43` ordered model features:** `19` raw financial (`LIMIT_BAL`, `PAY_0, PAY_2..PAY_6`, `BILL_AMT1..6`, `PAY_AMT1..6`) + `24` stateless engineered features (bill aggregates/range/flags, payment averages/max/std/zero-counts, delayed/severe-delay/max-delay/recent-delay flags, `utilization_m1`, `avg_utilization`, over-limit/negative-bill counts, lagged & total pay-to-bill ratios, and latest/Apr-to-Sep trends).
- **Explicitly excluded (`6` columns):** `ID`, `default_payment_next_month`, and audit-only demographics (`SEX`, `EDUCATION`, `MARRIAGE`, `AGE`, stored separately in `fairness_{train,validation,test}.csv`).
- Complete ordered schema: [final_feature_schema.json](../models/final/final_feature_schema.json).

## 9. Preprocessing Methodology
- **Config B (unscaled tree pipeline):** `ColumnTransformer` applying `SimpleImputer(strategy="most_frequent")` to the `6` `PAY_*` repayment columns and `SimpleImputer(strategy="median")` to the `37` remaining numeric/engineered columns (all fitted strictly on `X_train`), with no scaling or one-hot encoding.
- Guarded ratio engineering handles zero/negative denominators via `NaN` prior to train-only median imputation; `3` redundant candidates (`total_bill_amt`, `total_pay_amt`, `avg_pay_status`) were rejected in Phase 04.

## 10. Model Architecture
- `RandomForestClassifier(n_estimators=300, criterion="entropy", max_depth=6, max_features=0.4, min_samples_split=40, min_samples_leaf=20, bootstrap=True, class_weight=None, random_state=42, n_jobs=-1)` (`31,160` total nodes, average `52.43` leaves/tree).

## 11. Selected Classification Threshold
- **Frozen threshold:** `t* = 0.29` (selected on validation `n = 4,500` by maximizing Class 1 **F1-score**; reference `t = 0.50` reported for comparison). No bank-specific cost matrix assumed; `2:1`, `3:1`, and `5:1` hypothetical cost scenarios documented in [phase_07_threshold_sensitivity.csv](metrics/phase_07_threshold_sensitivity.csv).

## 12. Calibration Methodology
- Compared `none_raw` vs. 5-fold train-CV **Sigmoid (Platt)** and **Isotonic** calibration on validation:
  - `none_raw`: Brier `0.135763`, log loss `0.431103`, ECE `0.016632`, mean `p = 0.2201` (**retained**).
  - `sigmoid`: Brier `0.135884`, ECE `0.017847`.
  - `isotonic`: Brier `0.135642` (`< 0.0005` gain threshold), ECE `0.017865`, PR-AUC `-0.0021`.

## 13. Evaluation Methodology
- One-shot, lock-guarded evaluation on untouched `X_test.csv` (`n = 4,500`, `996` defaults) performed **after** freezing artifact, SHA-256, calibration, and threshold ([test_evaluation_lock.json](../models/final/test_evaluation_lock.json)).
- Uncertainty quantified via `2,000`-resample stratified bootstrap 95% confidence intervals (reporting only; never tuned on test).

## 14. Actual Validation & Untouched Test Metrics

| Metric | Validation (`t* = 0.29`) | Untouched Test (`t* = 0.29`) | Test 95% Bootstrap CI | Ref. Test (`t = 0.50`) |
| --- | ---: | ---: | :---: | ---: |
| ROC-AUC | `0.779392` | `0.781298` | `[0.764833, 0.797557]` | `0.781298` |
| PR-AUC (Avg Precision) | `0.557666` | `0.557566` | `[0.528174, 0.587325]` | `0.557566` |
| F1-Score (Class 1) | `0.541833` | `0.536253` | `[0.512179, 0.560468]` | `0.461538` |
| Recall (Class 1) | `0.546734` | `0.553213` | `[0.523067, 0.583358]` | `0.352410` |
| Precision (Class 1) | `0.537019` | `0.520302` | `[0.497577, 0.546202]` | `0.668571` |
| Balanced Accuracy | `0.706462` | `0.704118` | `[0.687831, 0.720395]` | `0.651376` |
| Accuracy | `0.795556` | `0.788222` | `[0.777550, 0.800000]` | `0.818000` |
| Specificity (Class 0) | `0.866191` | `0.855023` | `[0.843607, 0.867295]` | `0.950342` |
| MCC | `0.410295` | `0.399514` | `[0.368766, 0.431122]` | `0.391517` |
| Brier Score | `0.135763` | `0.134768` | `[0.129925, 0.139346]` | `0.134768` |
| ECE (10 Quantile Bins) | `0.016632` | `0.009998` | — | — |
| Test Confusion Matrix | — | `TN=2996, FP=508, FN=445, TP=551` | — | `TN=3330, FP=174, FN=645, TP=351` |

*(Train 5-fold CV reference at `t = 0.50`: `ROC-AUC = 0.7870 ± 0.0099`, `PR-AUC = 0.5672 ± 0.0127`, `F1 = 0.4815 ± 0.0152`, `Recall = 0.3699`, `Precision = 0.6907`.)*

## 15. Explainability Results (Validation Set Only)
- Exact Saabas tree-path decomposition (`max_additivity_error = 9.99e-16`), 10-repeat permutation importance, grouped permutation importance, and entropy MDI (`shap` unavailable; see [global_explainability.md](explainability/global_explainability.md) & [local_explainability.md](explainability/local_explainability.md)).
- **Top 5 features (all methods agree):** `PAY_0` (PR-AUC drop `0.0644`), `num_severe_delay_months` (`0.0221`), `max_pay_delay` (`0.0150`), `recent_delay_flag` (`0.0121`), `num_delayed_months` (`0.0067`).
- **Top correlated family (joint shuffle):** `repayment_engineered` (`0.1871` PR-AUC drop, `0.1018` ROC-AUC drop), followed by `repayment_status_raw` (`0.0731`).

## 16. Fairness Assessment Results (Read-Only on Frozen Predictions)
Powered-group Test (`n = 4,500`, `t* = 0.29`) disparities ([fairness_audit.md](fairness/fairness_audit.md)):
- **`EDUCATION` (Grad / Univ / HS):** **`DPR = 0.7215`** (`0.6717` Val), `DPD = 0.0774`, **`FPR Diff = 0.0621`** (`12.1%` vs. `18.3%`), `EOD = 0.0630`.
- **`AGE_BAND` (21–59):** `DPD = 0.0491`, `DPR = 0.8139`, **`EOD = 0.1019`** (`61.1%` for `21–29` vs. `51.0%` for `50–59`), `FPR Diff = 0.0318`, `Calib Gap Range = 0.0606`.
- **`SEX` (Male / Female):** `DPD = 0.0246`, `DPR = 0.9017`, `EOD = 0.0440`, `FPR Diff = 0.0169`, `Calib Gap Range = 0.0417`.
- **`MARRIAGE` (Married / Single):** `DPD = 0.0036`, `DPR = 0.9848`, `EOD = 0.0324`, `FPR Diff = 0.0144`.
- Small/absent codes (`EDUCATION = 0/4/5/6`, `MARRIAGE = 0/3`, `AGE 60–79`) are explicitly flagged and reported separately.

## 17. Known Limitations
- Historical 2005 single-bank Taiwan dataset (`NT\$`); rejects/unapproved applicants absent (survivorship bias).
- High remaining false-negative rate (`44.7%` of test defaults missed at `t* = 0.29`).
- No income, debt-to-income, employment, or bureau history features.
- Parallel `n_jobs=-1` introduces `1.11e-16` float summation jitter across processes (`n_jobs=1` yields bit-exact equality).
- `19`-feature identical profiles appear across splits (`68/65/40`, `0` overlapping `ID`s).

## 18. Ethical Considerations
- Excluding protected attributes did **not** eliminate `EDUCATION` or `AGE` disparities — financial proxies carry demographic correlations.
- Predictions are **not** legally compliant credit decisions and must never be used without human oversight, domain cost modeling, legal review, and consumer recourse. See [responsible_ai_assessment.md](responsible_ai/responsible_ai_assessment.md) and [responsible_use_guide.md](responsible_ai/responsible_use_guide.md).

## 19. Reproducibility Instructions
- Environment: Python `3.14.6`, `numpy 2.5.5`, `pandas 3.1.2`, `scipy 1.18.1`, `scikit-learn 1.10.0`, `joblib 1.6.0` ([reproducibility_config.json](../models/final/reproducibility_config.json)).
- Reproduce Phase 08 (read-only over frozen Phase 07 artifacts):
  ```powershell
  $env:TMP = 'D:\ML-01\CodeAlpha_CreditScoringModel\.tmp'
  $env:TEMP = $env:TMP
  $env:MPLCONFIGDIR = 'D:\ML-01\CodeAlpha_CreditScoringModel\.tmp\mpl'
  .\.venv\Scripts\python.exe -m src.explainability.run
  .\.venv\Scripts\python.exe -m src.fairness.run
  .\.venv\Scripts\python.exe -m pytest --basetemp=.tmp\pytest
  ```

## 20. Maintenance & Monitoring Considerations (If Ever Adapted to Production)
- Monitor input feature drift (PSI/KS on `PAY_*`, `LIMIT_BAL`, utilization), calibration drift (monthly Brier, ECE, mean predicted vs. realized default rate), concept drift (macro shocks), and rolling subgroup FPR/TPR/DPD/calibration gaps.
- Maintain shadow-mode validation, strict retraining/rollback triggers, independent model risk review, and scheduled deprecation timelines (never silently retrain in place).
