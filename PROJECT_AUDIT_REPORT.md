# MASTER AUDIT REPORT — CodeAlpha Credit Scoring Model

**Repository:** `CodeAlpha_CreditScoringModel` (`https://github.com/Shreyansh-Dev369/CodeAlpha_CreditScoringModel`)  
**Audited Commit:** `672f600` (*Upgrade Credit Risk Studio UI with interactive SVG widgets and animations*)  
**Audit Date:** 2026-12-27  
**Mode:** Read-only evidence-based audit (zero existing files modified, zero models retrained, zero lock files altered)

> **Verification Legend:** Findings distinguish **(a) Verified** (directly inspected in source code, JSON/CSV artifacts, live SHA-256, independent recomputation, CLI runs, or live browser screenshot), **(b) Live-observed** (observed during interactive browser inspection on `http://127.0.0.1:8505`), and **(c) Recommendation / Assumption** (proposed improvement not yet implemented).

---

## 1. Executive Assessment

**Overall Verdict:** **Strong ML engineering foundation — ready as a rigorous default-risk submission — with concrete UI/UX, portability, and documentation defects preventing award-level polish today.**

The repository is far above a typical internship submission in **ML rigor, integrity, and honesty**. Every core metric reproduced independently to `<= 4e-7`, SHA-256 hashes match exactly, the test set is genuinely quarantined behind a lock file, leakage prevention is real inside `sklearn.pipeline.Pipeline`, demographic attributes are strictly excluded from prediction yet audited with 95% Wilson CIs, and `ruff` + `mypy` pass with zero errors.

However, **four critical gaps** hold the project back from competition-winning recognition:

1. **Severe responsive/iframe clipping in the live UI (`P0`):** Because v2 UI widgets use `streamlit.components.v1.html(..., height=FIXED, scrolling=False)`, responsive CSS stacking on tablets (`~862px`) and mobile (`390px`) **hard-clips charts, KPI cards, confusion matrices, and fairness panels** — verified directly in the host screenshot (`final_step_117.png`) on `Fairness & Responsible AI`, where the entire lower half of the FPR/Recall panel is amputated.
2. **Functional form/state bugs & chart-integrity flaws (`P0`/`P1`):** `st.form` keeps the `"live preview"` sparkline and `"5. Review"` tab stale during edits; the preset dropdown starts on `"Custom Input"` while showing Example A; dirty widget state was observed submitting a stale `LIMIT_BAL` after switching presets; the Saabas **Step waterfall** omits the residual `"Other features"` bar (so bars visually do not sum to `Final estimate`); the **Feature ablation bar chart** starts at `0.50` instead of `0.00`; the gauge needle passes over the `65.85%` text readout; and several UI readouts are hardcoded (`9.99e-16`, `n=3,505/995`, `"Vali"`).
3. **Dataset scope vs. CodeAlpha wording (`P1`):** The project predicts **next-month credit-card default** (UCI 350, single Taiwanese bank, 2005, NT\$), *not* general borrower creditworthiness. Core creditworthiness attributes (**income, debt-to-income ratio, employment, total non-card liabilities, credit bureau history**) do not exist in UCI 350. The repo is honest about this, which is good — though the scope framing and optional secondary-dataset extension can be strengthened.
4. **Environment & documentation drift (`P1`):** `.devcontainer/devcontainer.json` uses Python `3.11` (incompatible with `requires-python = ">=3.12"` and pinned `numpy>=2.5.2`/`pandas>=3.0.5`) and disables CORS/XSRF; `src/app/charts.py` (583 lines) is dead code; `docs/design_system.md` describes v1 instead of v2; `README.md` has stale counts (`64` tests vs. `65`, `64` mypy files vs. `66`) and stale chart wording (`"unified Matplotlib charts"`).

**Key Verified Snapshot**

| Check | Result | Evidence |
| --- | --- | --- |
| Raw CSV SHA-256 | **PASS** (`45BCF4DF...3DD0`) | `Get-FileHash` vs. `acquisition_metadata.json` |
| Validated CSV SHA-256 | **PASS** (`53AA6200...E997`) | `Get-FileHash` vs. `configs/preprocessing.json` |
| Frozen Model SHA-256 | **PASS** (`B7E1E399...85DBB`) | `Get-FileHash` vs. `models/final/final_model_config.json` |
| Executed EDA Notebook | **PASS** (`31` cells, `16` code, `0` errors, `0` unexecuted) | `notebooks/03_exploratory_data_analysis.ipynb` |
| Independent Test Metrics (`t*=0.29`, `n=4,500`) | **PASS** (`<= 4.0e-7` diff; exact CM `2996/508/445/551`) | Recomputed read-only from `.joblib` + `X_test.csv` |
| Synthetic Preset Outputs | **PASS** (A: `6.59%`, B: `65.85%`, C: `20.31%`; add. err `<= 2.22e-16`) | Recomputed via `predict_credit_risk()` |
| `ruff check .` | **PASS** (`All checks passed!`) | Executed locally |
| `mypy src app.py tests` | **PASS** (`Success: no issues found in 66 source files`) | Executed locally |
| Focused App/Validation/Loader/UI `pytest` | **PASS** (`19 passed in 11.10s`) | `test_input_validation`, `test_model_loader`, `test_prediction_service`, `test_streamlit_app` |
| Full `pytest` (65 collected) | **Incomplete on this host (OOM/commit limit)** | Exited silently mid-run (`test_baseline_models_phase05.py`); host has `0.04 GB` free on `C:` and `385 MB` free virtual memory |
| Git cleanliness | **Clean at commit `672f600`** | `## main...origin/main` |

---

## 2. CodeAlpha Requirement Compliance Matrix

| # | Requirement / Audit Question | Current Implementation | Exact Evidence | Status | Technical Explanation | Required Improvement |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Predict creditworthiness using historical financial data (actually predicts next-month credit-card default?) | Supervised binary classification of `default_payment_next_month` (`0`/`1`) on UCI 350 (`30,000` rows, Apr–Sep 2005, Taiwan) | `src/config.py`, `data/raw/acquisition_metadata.json`, `README.md` | **Partially Implemented** *(scope narrower than general creditworthiness)* | Predicts **next-month revolving credit-card default**, a valid core component of credit risk, but not holistic borrower creditworthiness (e.g., affordability, income stability, loan-to-income, bureau depth). Honestly disclosed in `README.md` and `Model Card`. | Keep honest narrower framing prominently on `Overview`; optionally add a second benchmark track on a broader credit dataset (e.g., Statlog German Credit or Home Credit subset) if holistic creditworthiness is desired. |
| 2 | Target variable correctly represents prediction objective? | `default_payment_next_month` mapped from raw CSV `Y` (`1 = default`, `0 = no default`, `22.12%` positive) | `src/config.py#L46-L78`, `reports/data_quality_report.md` | **Fully Implemented** | Binary, positive class = default (`1`), zero missing values, consistent across splits and evaluation metrics. | Clarify in UI/docs that `default = 1` means *next-month payment default on an existing card*, not loan rejection or delinquency over a 12-month horizon (Basel standard). |
| 3 | Dataset contains income, debt, payment history, and credit-related attributes? | Contains credit limit (`LIMIT_BAL`), 6-mo bill statements (`BILL_AMT1..6`), 6-mo repayments (`PAY_AMT1..6`), and 6-mo repayment status (`PAY_0, PAY_2..6`) | `src/config.py#L84-L106`, `reports/phase_03_eda_report.md` | **Partially Implemented** | Strong payment history and revolving balance proxies exist; **income, employment, debt-to-income, housing, and non-card debt do not exist**. | Explicitly surface a `"What this model cannot see"` matrix on `Overview` and `Credit Assessment` so judges never mistake `LIMIT_BAL` for income. |
| 4 | Which required/commonly expected attributes are unavailable? | Absent: annual income, debt-to-income (DTI), employment status/tenure, savings/assets, external credit bureau score/inquiries, loan purpose/term, macroeconomic factors | `reports/model_card.md#L106`, `reports/phase_03_eda_report.md` | **Documented (Missing in Data)** | UCI 350 simply lacks these fields. Correctly **not fabricated**. | Do **not** impute or invent them. Only add them if integrating a second official dataset. |
| 5 | Existing attributes sufficient for narrower default-prediction objective? | Yes for educational card-default modeling (`ROC-AUC = 0.7813`, `PR-AUC = 0.5576`, `Brier = 0.1348`) | `models/final/final_test_evaluation_metrics.json`, `reports/phase_07_final_evaluation_report.md` | **Fully Implemented** | Performance aligns with published UCI 350 literature benchmarks for classic tabular models; `PAY_*` history provides strong signal while sudden shocks remain unobservable (`FNR = 44.7%`). | Optional: benchmark `HistGradientBoostingClassifier` and `core_33 + onehot` on CV/val to test whether modest ranking gains exist (without re-peeking test unless versioning v2). |
| 6 | Logistic Regression, Decision Tree, and Random Forest actually implemented? | Yes — plus `DummyClassifier` (`most_frequent`, `prior`), unweighted and `class_weight="balanced"`, baseline (`8`) and optimized (`6`) | `src/models/model_factory.py`, `src/models/baseline_models.py`, `src/models/optimization.py`, `configs/model_baselines.json`, `configs/model_optimization.json` | **Fully Implemented** | All three algorithms implemented cleanly inside `sklearn.pipeline.Pipeline`; metadata JSONs tracked in `models/baseline/` and `models/optimized/`. (Note: `.joblib` files for non-final models are gitignored.) | Optional: add `HistGradientBoostingClassifier` (zero extra deps) as a modern tabular comparator; migrate Phase 05 `LogisticRegression(C=1.0)` only if re-running baselines to clear the sklearn `1.10` `FutureWarning`. |
| 7 | Financial feature engineering implemented correctly? | `24` stateless features (bill stats, payment stats/std/zero counts, delay/severe-delay/max/recent flags, utilization proxies, over-limit/negative flags, lagged & total pay-to-bill ratios, MoM & Apr–Sep trends) | `src/features/feature_definitions.py`, `src/features/feature_engineering.py`, `tests/test_preprocessing_phase04.py` | **Fully Implemented** *(with minor NaN-robustness & ratio-edge caveats)* | Reverse-chronological order (`6`=Apr → `1`/`0`=Sep) verified via lag-1 correlation; denominator `<= 0` guarded as `NaN`; zero target leakage; `3` redundant candidates rejected cleanly. Minor bug if partial `NaN`s appear at inference (`np.sum(>=1)` treats `NaN` as False while `np.max` propagates `NaN`). | Guard missing inputs in `engineer_features()` consistently (e.g., `nanmax`/`isnan` check); evaluate `core_33` (ablation winner) and additional safe features in a v2 experiment. |
| 8 | Precision, Recall, F1-Score, and ROC-AUC correctly calculated? | Yes — plus PR-AUC, Accuracy, Balanced Accuracy, Specificity, MCC, Brier, Log Loss, ECE | `src/evaluation/metrics.py`, `src/evaluation/calibration_and_threshold.py`, independent script check | **Fully Implemented** | Independent recomputation from `final_credit_scoring_pipeline.joblib` + `X_test.csv` matched stored JSON within `<= 4.0e-7` across all 16 metrics and exact `TN=2996, FP=508, FN=445, TP=551`. | In `README.md`, add an apples-to-apples `t=0.50` CV-vs-Val-vs-Test F1 comparison note so readers do not conflate CV (`t=0.50`) with Test (`t*=0.29`). |
| 9 | Class imbalance handled appropriately? | Stratified split + CV, `class_weight="balanced"` benchmarked vs. unweighted across all 3 model families, PR-AUC refit metric, validation threshold optimization (`t*=0.29`) | `configs/model_baselines.json`, `configs/model_optimization.json`, `reports/phase_06_optimization_report.md`, `src/evaluation/calibration_and_threshold.py` | **Fully Implemented** | Evidence-based choice: balanced weighting shifted mean probability to `~0.42` (wrecking Brier `0.1358 → 0.1799`) without improving AUC/PR-AUC; unweighted + `t*=0.29` preserves calibration and lifts F1 `0.4615 → 0.5363`. | Document SMOTE deferral clearly as a deliberate calibration-preserving decision rather than primarily an `"imbalanced-learn not installed"` disk constraint. |
| 10 | Data leakage prevention? | `ID`, target, and 4 demographics excluded from `X` and rejected in `engineer_features()` & `validate_raw_inputs()`; split before fitting; imputers/clippers/scalers/encoders inside `Pipeline` | `src/preprocessing/splitting.py`, `src/preprocessing/pipelines.py`, `src/features/feature_engineering.py#L22-L40`, `data/processed/phase_04/split_manifest.json` | **Fully Implemented** *(with documented zero-activity profile overlap)* | `0` ID overlap across splits. Note: `68/65/40` shared identical 19-feature profiles and `9/12/2` shared 23-feature profiles cross splits (`97/108` repeated 23-feature rows are all-zero inactive accounts). No target or preprocessing leakage found. | Run a sensitivity check on deduplicated / `GroupShuffleSplit` by 19-feature profile if versioning v2. |
| 11 | Final model genuinely evaluated on untouched test data? | Two-stage `freeze_final_model()` → `evaluate_frozen_model_on_test()` with `test_evaluation_lock.json` | `src/models/final_evaluation.py`, `models/final/test_evaluation_lock.json`, `reports/phase_07_final_evaluation_report.md` | **Fully Implemented** | Artifact, SHA-256, calibration (`none_raw`), and threshold (`t*=0.29`) were frozen at `12:21:32 UTC` *before* one-shot test evaluation at `12:22:12 UTC`. `CV → Val → Test` gaps are minimal (`ROC-AUC: 0.7870 → 0.7794 → 0.7813`). | Make saved artifact paths relative (not `D:\ML-01\...`) in `reproducibility_config.json` and `final_test_evaluation_metrics.json` in a future v2 freeze (do **not** overwrite locked v1 provenance). |
| 12 | Predictions and probabilities correctly interpreted? | Probability (`0–100%`) visually separated from thresholded class (`t*=0.29`); neutral phrasing (`"Higher/Lower estimated default risk"`, never `"Approved/Rejected"`); FPR/FNR disclosed | `app.py#L574-L618`, `src/app/prediction_service.py`, `docs/streamlit_app_guide.md` | **Fully Implemented** *(except visual needle/waterfall bugs)* | Correct conceptual framing throughout, including cohort frequency vs. individual certainty and non-causal Saabas caveat. | Fix the gauge needle overlapping `65.85%` text, add the `"Other features"` residual bar to the waterfall, and clarify adverse-outcome DPR interpretation (`min/max` flag rate). |

---

## 3. Machine Learning Technical Audit

### Strengths (Verified)
- **Disciplined experimental protocol:** Two-stage stratified `70/15/15` split (`21,000 / 4,500 / 4,500`, `random_state = 42`), class rates `22.1190% / 22.1111% / 22.1333%`, `0` overlapping IDs.
- **Exact metric correctness:** Independent verification on `X_test.csv` (`n=4,500`, `n_jobs=1`) confirmed:
  - `ROC-AUC = 0.781298` (diff `1.38e-7`), `PR-AUC = 0.557566` (diff `2.88e-7`)
  - `F1 = 0.536253`, `Recall = 0.553213`, `Precision = 0.520302`, `Accuracy = 0.788222`, `Balanced Accuracy = 0.704118`, `Specificity = 0.855023`, `MCC = 0.399514`
  - `Brier = 0.134768`, `Log Loss = 0.429121`, `ECE (10 quantile) = 0.009998`, `TN=2,996, FP=508, FN=445, TP=551`
  - `t = 0.50` CM: `TN=3,330, FP=174, FN=645, TP=351` (exact match).
- **Strong probability quality:** Regularizing RF from `max_depth=12` to `max_depth=6, min_samples_leaf=20` slashed PR-AUC train–val gap from **`0.2365` → `0.0518` (-78%)**, ROC-AUC gap from **`0.1357` → `0.0323` (-76%)**, and tree nodes by **`85.7%`** (`217,364 → 31,160`). Test probabilities span `[0.0465, 0.8388]` (healthy, non-extreme).
- **Calibration discipline:** Pre-registered rule (`>= 0.0005` val Brier gain and `<= 0.005` ROC-AUC drop) prevented unnecessary isotonic wrapping (`+0.000121` Brier gain, `-0.0021` PR-AUC drop).
- **Consistent cost math:** Hypothetical cost formula `(k * fn + fp) / n * 1000` implies Bayes-optimal threshold `1 / (k + 1)` (`0.333`, `0.25`, `0.167`), closely matching empirical validation minima (`0.33`, `0.29`, `0.14`) — further evidence of strong calibration.
- **Exact Saabas verification:** Pure-NumPy tree-path decomposition matched `predict_proba` to `<= 2.22e-16` on all three presets (`9.99e-16` max across 4,500 validation rows).
- **Integrity-checked runtime loading:** `src/app/model_loader.py` verifies `frozen=True`, safe basename filename, SHA-256 digest before `joblib.load()`, pipeline step structure, threshold agreement across JSONs, exact 43-column schema order, and absence of forbidden columns.

### Technical Weaknesses & Nuances Found (Verified)
1. **RF hyperparameter search hit 3 of 4 boundaries (`P1`):** In `configs/model_optimization.json`, `P06-05-rf-opt-unweighted` selected:
   - `max_depth = 6` (**lower bound** of `[6, 8, 10, 12]`)
   - `min_samples_split = 40` (**upper bound** of `[10, 20, 40]`)
   - `max_features = 0.4` (**upper bound** of `["sqrt", "log2", 0.25, 0.4]`)
   - `n_estimators = 300` (**upper bound** of `[200, 300]`)
   Only `18 / 768` (`2.3%`) combinations were sampled. Lower depths (`4, 5`), larger `min_samples_split` (`60, 80`), and `max_features` (`0.5, 0.6`) remain unexplored.
2. **Ablation winner `core_33` and `RF + onehot` were never tuned (`P1`):** In `reports/metrics/phase_06_feature_ablation.csv`:
   - `AB-RF-core33-ord` beat `AB-RF-eng43-ord` on **every** CV and validation metric (`CV PR-AUC: 0.5663 vs 0.5646`, `Val PR-AUC: 0.5552 vs 0.5520`, `Val ROC-AUC: 0.7790 vs 0.7784`, `Val Brier: 0.1360 vs 0.1362`) with 10 fewer features.
   - `AB-LR-core33` beat `AB-LR-eng43` similarly (`Val ROC-AUC: 0.7707 vs 0.7698`, `Val PR-AUC: 0.5299 vs 0.5277`, `Val Brier: 0.1377 vs 0.1379`).
   - `AB-RF-eng43-ohe` beat `AB-RF-eng43-ord` (`Val PR-AUC: 0.5542 vs 0.5520`, `Val F1: 0.4597 vs 0.4546`, `Val Brier: 0.1360 vs 0.1362`).
   - **`core_33 + onehot` was never evaluated.**
3. **No gradient boosting comparator (`P2`):** `HistGradientBoostingClassifier` (built into `scikit-learn`, zero extra deps) was not benchmarked against RF/LogReg/DT.
4. **Hardcoded `selection_rationale` string (`P2`):** `src/models/final_evaluation.py#L204-L213` embeds literal numbers (`0.5577`, `0.7794`, `0.1358`, `0.6629`, `+0.0323`) inside `freeze_final_model()` even though `selected_experiment_id` is a parameter.
5. **Misleading CV-vs-Test F1 juxtaposition in `README.md` (`P2`):** The headline table puts `CV (t=0.50)` (`F1 = 0.4815`) directly next to `Val (t*=0.29)` (`0.5418`) and `Test (t*=0.29)` (`0.5363`). It is labeled accurately, yet readers skimming the row can mistake threshold tuning for generalization gain. At `t = 0.50`, F1 is `0.4815 → 0.4596 → 0.4615`.
6. **Stratified bootstrap nuance (`P3`):** `compute_stratified_bootstrap_cis()` fixes exact class counts (`996 / 3,504`), slightly narrowing CIs for prevalence-sensitive metrics (`precision`, `pr_auc`, `accuracy`) relative to unstratified bootstrap.
7. **Unverified `load_model_bundle()` (`P2`):** `src/utils/model_persistence.py#L52` calls `joblib.load()` without SHA-256 verification (safe only for local developer-generated bundles, unlike `src/app/model_loader.py`).
8. **Saabas vs. TreeSHAP caveat (`P3`):** `reports/explainability/global_explainability.md` properly discloses that Saabas differs from coalition-averaged TreeSHAP; surface that one-line distinction inside the UI `Explainability` tab as well (currently only notes `shap` is not installed).
9. **Fairness metric direction & split variance (`P2`):** Because `y_pred = 1` is an **adverse** outcome (higher risk flag), `DPR = min(PPR)/max(PPR) = 0.7215` means Graduate clients are flagged at `0.72×` the rate of High School clients (inverse of approval-rate disparate impact `1 - PPR`). Also highlight split sampling variance explicitly (`SEX` prevalence diff: `5.3 pp` Test vs. `0.4 pp` Val; `AGE 50–59` calibration gap: `-0.044` Test vs. `+0.026` Val).
10. **Environmental artifact notes leaked into source code (`P3`):** `src/explainability/explainer.py#L4-L6`, `src/explainability/run.py#L128`, and `artifacts/explainability/explanation_outputs/saabas_validation.json` contain host-specific `"drive C: reports 0 GB free"` text.
11. **Non-portable absolute paths in frozen JSON metadata (`P2`):** `models/final/reproducibility_config.json` and `final_test_evaluation_metrics.json` (plus `reports/metrics/phase_07_final_test_metrics.json`) store `D:\ML-01\CodeAlpha_CreditScoringModel\...` absolute paths. (Non-runtime, safe to leave frozen for v1 provenance; fix emitter for future v2 runs.)
12. **Minor sklearn `1.10` deprecation (`P3`):** `configs/model_baselines.json` uses `C=1.0`, emitting a `FutureWarning` favoring `alpha=1/C`. (`optimization.py` already migrated cleanly.)

---

## 4. Dataset Suitability & Limitations

- **Source & License:** UCI ID `350` (*Default of Credit Card Clients*), DOI `10.24432/C55S3H`, **CC BY 4.0** (properly separated from MIT code license).
- **Strengths:** Clean (`0` missing values, `0` duplicate IDs), well-sized (`30,000`), authentic behavioral history (`PAY_*`, `BILL_AMT*`, `PAY_AMT*`), and preserves edge cases (`negative BILL_AMT`, `over-limit`, zero-activity cohorts).
- **Critical Structural Anomalies (Verified):**
  - **`PAY_0` code `1` asymmetry:** `3,688` rows (`12.29%`) in `PAY_0`, `28` in `PAY_2`, `4` in `PAY_3`, `2` in `PAY_4`, **`0` in `PAY_5` and `PAY_6`**. Affects `num_delayed_months` and unseen-code handling at inference.
  - **Undocumented codes:** `PAY_*` codes `-2` and `0` (`58–72%` of rows) are absent from UCI's brief `variable_info`; `EDUCATION` (`0, 5, 6`) and `MARRIAGE` (`0`) are undocumented and small.
  - **Single-institution, 2005, NT\$:** Pre-dates modern fintech, mobile banking, inflation, and non-Taiwan credit regimes.
  - **Survivorship / reject-inference bias:** Only approved cardholders appear — applicants rejected at origination are absent.
  - **Heavy zero-inflation & repeated profiles:** `795` all-zero-bill + all-zero-pay accounts (`37.61%` default rate!); `68/65/40` shared 19-feature profiles cross splits.
- **Is an additional dataset necessary?**
  - **For the current ML-01 default-prediction deliverable:** **No** — UCI 350 is a classic, defensible benchmark when scoped accurately.
  - **To claim broader "creditworthiness assessment" (income/DTI/employment):** **Yes** — a second dataset such as **Home Credit Default Risk** (income, credit/annuity/DTI, employment, bureau) or **German Credit (UCI ID 144, CC BY 4.0)** (small `n=1,000`, note older cost matrix) or **Give Me Some Credit** (has `MonthlyIncome` and `DebtRatio`, check Kaggle license) would be required as a **separate, clearly labeled benchmark module** — never merged with UCI 350.

---

## 5. Feature Engineering Audit

All `24` engineered features in `src/features/feature_engineering.py` were inspected line-by-line for mathematical correctness, zero-division handling, temporal alignment, and leakage.

| Group | Features | Verified Correctness & Edge Cases |
| --- | --- | --- |
| Bill summaries (5) | `avg_bill_amt`, `max_bill_amt`, `min_bill_amt`, `bill_amt_range`, `all_zero_bill_flag` | Exact formulas; `total_bill_amt` cleanly rejected to avoid `r=1.0` collinearity. |
| Payment summaries (5) | `avg_pay_amt`, `max_pay_amt`, `pay_amt_std` (`ddof=1`), `num_zero_pay_months`, `all_zero_pay_flag` | Exact formulas; `total_pay_amt` cleanly rejected. |
| Repayment summaries (4) | `num_delayed_months`, `num_severe_delay_months`, `max_pay_delay`, `recent_delay_flag` | Properly clipped `max_pay_delay` at `0` (never treats undocumented `-2, -1, 0` linearly!); `num_severe_delay_months` (`>=2`) is immune to `PAY_0` code-1 asymmetry. |
| Ratios & flags (6) | `utilization_m1`, `avg_utilization`, `over_limit_months`, `negative_bill_months`, `lagged_pay_to_bill_mean`, `total_pay_to_bill_ratio` | Lag-1 alignment (`PAY_AMT_t / BILL_AMT_{t+1}`) verified empirically (`Spearman 0.63–0.67`). `_safe_divide()` emits `NaN` for `den <= 0`, zero `inf`. Note extreme tails in `X_train`: `utilization_m1` max `6.455`, `lagged_pay_to_bill_mean` max **`3,333.75`** (`971` NaNs), `total_pay_to_bill_ratio` max **`797.0`** (`740` NaNs). Config A imputes median *then* clips to `[0, q99]` (`[0.0, 1.5]` and `[0.0, 2.6432]`) strictly on train. |
| Trends (4) | `bill_amt_mom_change_latest`, `bill_amt_trend_apr_to_sep`, `pay_amt_mom_change_latest`, `pay_amt_trend_apr_to_sep` | Chronological direction (`Sep - Aug` and `(Sep - Apr)/LIMIT_BAL`) verified correct. Zero-division impossible for differences; guarded for limit-normalized trends. |

**Minor Bugs / Potential Supported Additions (no invented fields):**
- **Inference `NaN` inconsistency (`P2`):** In `engineer_features()` (`src/features/feature_engineering.py#L99-L105`), if a raw column is `NaN`, `np.sum(statuses >= 1.0)` silently treats `NaN` as non-delayed and `np.sum(pays == 0.0)` treats `NaN` as non-zero, whereas `np.max(statuses)` propagates `NaN` (and `recent_delay_flag` preserves `NaN`). (UI rejects missing inputs, so unreachable via `app.py`, only direct API calls.)
- **Negative `total_pay_sum` unguarded (`P3`):** Valid data has `PAY_AMT >= 0`, but `_safe_divide` does not guard negative numerators.
- **Additional *data-supported* features worth testing in v2 (`P3`):**
  1. `months_since_last_delay` (recency decay: `0` if `PAY_0>=1`, `1` if `PAY_2>=1`, ..., `6` if none — distinguishes cured vs. fresh stress like Example C vs. Example B!).
  2. `pay_status_improved_flag` / `consecutive_severe_delays` (streak length ending in Sep 2005).
  3. `utilization_std` / `max_utilization` (peak credit stress across Apr–Sep).
  4. `min_pay_to_bill_ratio` (worst monthly repayment coverage across valid lag-1 pairs).
  5. `bill_amt_slope` (OLS linear slope across 6 months, less noisy than endpoint difference).
  6. `num_pay_full_months` (months where `PAY_AMT_t >= BILL_AMT_{t+1}` for `BILL_{t+1} > 0`).
  7. `missing_ratio_indicator` flags (explicit binary missingness indicators if `lagged_pay_to_bill_mean` or `total_pay_to_bill_ratio` is `NaN` — note `all_zero_bill_flag` already covers pure zero-bill accounts).

---

## 6. Model Evaluation Audit

- **All metrics verified accurate:** ROC-AUC, PR-AUC, F1, Recall, Precision, Accuracy, Balanced Accuracy, Specificity, MCC, Brier, Log Loss, ECE (10 quantile bins), and Confusion Matrix independently reproduced to `<= 4e-7`.
- **No suspiciously high scores:** `ROC-AUC = 0.7813`, `PR-AUC = 0.5576`, `F1 = 0.5363` are completely realistic and consistent with published UCI 350 benchmarks.
- **Model selection defensible:** `P06-05` beat every other Phase 06 model on validation PR-AUC, Brier, and precision, tied on ROC-AUC, and beat balanced RF dramatically on probability quality (`0.1358` vs. `0.1799`).
- **One gap in evaluation reporting:** Calibration curve / reliability error is well-covered, and **Lift / Cumulative Gains / KS statistic** (standard FinTech credit-risk metrics!) are absent — adding KS (`max|TPR - FPR|`) and top-decile capture/lift curve would dramatically strengthen credibility with FinTech judges.

---

## 7. Complete UI/UX Audit (Source + Live Browser Inspection)

**Tested live at `http://127.0.0.1:8505` across Desktop (`1440×900`) and Mobile (`390×844`).**  
*Host-verified screenshot:* `C:\Users\LENOVO\.gemini\antigravity\brain\88cdb73a-6582-42bd-ae99-b50864191949\browser_evidence\cc9b329e-3351-4746-8878-4776dea5aba1\final_step_117.png`.

### What Already Works Well
- Cohesive, restrained **institutional archival palette** (`#F4F6F9` canvas, `#FFFFFF` surfaces, `#143A5E` slate-navy, `#185C45` forest, `#A03025` oxblood, `#82550A` ochre) — **no generic purple gradients, no glassmorphism blobs, no emoji clutter**.
- Strong editorial page headers, semantic pills, `tabular-nums`, crisp SVG sidebar icons, `prefers-reduced-motion` support, and zero browser console errors.
- Genuinely useful interactive widgets: live 3-profile simulator on `Overview`, client-side 91-cutoff threshold/confusion-matrix explorer, sibling-masking explorer, 4-method feature ranker, and 95% Wilson CI subgroup explorer.

### Verified Visual, Functional & UX Defects

| # | Severity | Area / Page | Exact Defect | Verification |
| --- | :---: | --- | --- | --- |
| U1 | **P0** | All iframe widgets (Mobile `390px` & Narrow Desktop `~862px`) | **Hard vertical clipping** inside fixed-height `components.html(..., height=..., scrolling=False)` iframes: on `Fairness & Responsible AI` mobile, the FPR/Recall panel is sliced mid-row after `2 · University` (dropping `3 · High School` through `6 · Undoc` and x-axis); on `Overview`, KPI cards clip 3 of 4 stacked tiles, preview hides driver bars, and pipeline hides stages `04`–`05` + detail; on `Model Insights`, the entire 2×2 Confusion Matrix and cost bars are clipped! | Host-verified (`final_step_117.png`) + live-observed + source (`app.py#L279,L307,L421,L520,L601,L883,L928`) |
| U2 | **P0** | `Credit Assessment` (`st.form` + Preset state) | **Stale `"live preview"` sparkline, stale Tab 5 `Review`, and observed stale submission:** editing `LIMIT_BAL` inside `st.form` does not update sparkline or Tab 5 until submit; pressing Enter submits the whole form immediately; switching to Example B after typing `500000` visually showed `60000` yet submitted stale `500000` (`69.58%` instead of `65.85%`). Also switching pages/resizing reset inputs while leaving an old report visible. | Verified in source (`app.py#L815-L915`) + live-observed |
| U3 | **P1** | `Credit Assessment` (Preset dropdown) | Dropdown initializes to `index=0` (`"Custom Input"`) while `_ensure_input_session_defaults()` pre-fills Example A (`200,000`, `PAY_* = -1`), confusing first-time visitors. | Verified in source (`app.py#L774`, `src/app/config.py#L253`) + live-observed |
| U4 | **P1** | `Credit Assessment` & `Explainability` (Saabas Step Waterfall) | Waterfall plots `Root prior` + top `<= 10` features → `Final estimate`, **omitting the residual `"Other 33+ features"` bar** and clamping `Math.max(0, run + r.c)` — so bars do **not** sum visually to `Final estimate` (Example B gap `~3.1 pp`!) despite the footnote claiming `Additivity error: 9.99e-16`. | Verified in source (`src/app/interactive_widgets.py#L673-L756`) + live-observed |
| U5 | **P1** | `Credit Assessment` (Gauge SVG) | Semicircular gauge needle (`y1=134` to `y2=32`) **slices straight through the `rg-pct` readout text** (`x=140, y=110`) for probabilities around `35%–65%` (e.g., `65.85%`). | Verified in source (`src/app/interactive_widgets.py#L569-L576`) + live-observed |
| U6 | **P1** | `Model Insights` (Feature Ablation Bar Chart) | Bar chart axis starts at **`minV = 0.50`** instead of `0.00`, exaggerating ~5% PR-AUC differences into ~5× visual bar length differences. | Verified in source (`src/app/interactive_analytics.py#L365`) + live-observed |
| U7 | **P1** | `Fairness & Responsible AI` (Explorer & Table) | (a) `fe-svg-1` caps `maxPct = 50`, clipping `MARRIAGE=0` upper 95% Wilson CI (`78.5%`)! (b) Table caption promises `"Asterisks (*) mark small-sample groups"` but table has **zero `*`** (only badges). (c) Disparity table truncates `"Validation"` to `"Vali"` (`[:4]`). (d) Chart subtitle stays stuck on `"0.80 DPR line..."` on DPD/EOD/FPR/Calib tabs. (e) Toggling `Validation` inside the iframe doesn't sync the table below (still Test, unlabeled). (f) Tick labels on `0–50%` show uneven `0%, 13%, 25%, 38%, 50%`. | Verified in source (`app.py#L1317,L1423`, `interactive_analytics.py#L665,L779`) + host-verified (`final_step_117.png`) |
| U8 | **P1** | Codebase hygiene (`src/app/charts.py` + hardcoded UI numbers) | `src/app/charts.py` (583 lines, 20 KB) is **dead code** (0 imports). Hardcoded literals in UI: `app.py#L1170` (`value: 9.99, suffix: "e-16"`), `app.py#L552` (`"FPR 14.5% · FNR 44.7%"`), `app.py#L862` (`300 trees`, `85.7%`, `1.08 MB`), `app.py#L474` (`0.221333`), `interactive_analytics.py#L113,L118,L207` (`n=3,505` and `n=995`). | Verified in source + grep |
| U9 | **P2** | Tooltip clipping, SVG scaling & mobile tables | Iframe tooltips clip at iframe edges (`KPI` row at `132px`). Desktop `viewBox='0 0 760 ...'` SVGs shrink labels to `~5–6px` on `390px` phones. Wide tables scroll horizontally with no visual fade/scroll cue on mobile. | Host-verified (`final_step_117.png`) + live-observed |
| U10 | **P2** | Product copy leaks dev jargon | Labels like `"(zero-collision horizontal bars)"`, `"Runs client-side at 60fps"`, `"91 cutoffs loaded"` expose implementation details rather than analyst intent. | Host-verified (`final_step_117.png`) + source |
| U11 | **P2** | `Model Insights` duplicate slider | Two threshold sliders exist (interactive iframe slider + Python `st.slider` inside expander kept only for `AppTest` compatibility). | Verified in source (`app.py#L900`) |
| U12 | **P3** | `Explainability` KPI formatting & `About` deliverable map | `Validation sample` prints `4500` without comma; deliverable map (`355px`) clips `~2px` bottom border; repo map omits `tests/` and `notebooks/`. `GOOGLE_FONTS_LINK` is injected in iframes (potentially making external font requests outside air-gapped environments, though `0` requests/errors appeared in the sandbox) — verify/self-host fonts if claiming 100% offline. | Verified in source (`interactive_widgets.py#L367`, `design_tokens.py#L77`) + live-observed |

---

## 8. Security, Privacy & Reliability Concerns

- **Secrets scan:** `0` secrets, tokens, keys, or `.env` files found in code/configs/JSONs.
- **Privacy:** Stateless local runtime — zero DB, auth, uploads, cookies, PII collection, or input logging; `gatherUsageStats = false`.
- **Serialization (`joblib.load`):** Properly gated by SHA-256 + strict filename validation in `src/app/model_loader.py` and `src/explainability/explainer.py`. **Gap (`P2`):** `src/utils/model_persistence.py#L52` lacks SHA-256 checking — document or add optional digest check.
- **XSS / HTML safety:** All dynamic strings pass through `html.escape()` or `safe_json_for_script()` (`<`, `>`, `&`, `\u2028`, `\u2029` escaped). Good defense-in-depth.
- **DevContainer security (`P1`):** `.devcontainer/devcontainer.json#L20` launches Streamlit with **`--server.enableCORS false --server.enableXsrfProtection false`**, weakening cross-origin and CSRF protections (should only be used when strictly required by a reverse-proxy Codespace tunnel, and documented as dev-only).
- **Host/environment reliability (`P1`):** `C:` has `0.04 GB` free and virtual memory commit headroom hit `385 MB`, causing `MemoryError` on `import pydoc` until `OPENBLAS_NUM_THREADS=1` / `OMP_NUM_THREADS=1` / `MKL_NUM_THREADS=1` were set. `README.md` should note thread-cap env vars alongside `TMP`/`MPLCONFIGDIR` redirection for low-RAM hosts.
- **Dependency vulnerability audit:** Not executed (`pip-audit` not installed offline). Recommend adding `pip-audit` as an optional CI check.
- **Offline font claim:** Clarify `"zero external JS"` vs. `GOOGLE_FONTS_LINK` CSS link (or vendor `IBM Plex Sans`/`Mono` `.woff2` files locally for true air-gapped operation).

---

## 9. Deployment Readiness

| Aspect | Status | Notes |
| --- | :---: | --- |
| Fresh-clone runnable? | **Yes** | `models/final/final_credit_scoring_pipeline.joblib` (`1.13 MB`) and `artifacts/explainability/*` are allowlisted in `.gitignore`. |
| `.github/workflows/ci.yml` | **Good** | Runs structure check, import smoke test, `ruff`, `mypy`, `pytest` on `ubuntu-latest` / Python `3.14`. *(Note: `ci.yml` does not run `pip-audit` or Streamlit boot/health check.)* |
| `.devcontainer/devcontainer.json` | **BROKEN (`P1`)** | Uses `python:1-3.11-bookworm`, incompatible with `pyproject.toml` (`>=3.12`) and pinned package versions (`numpy>=2.5.2`, `pandas>=3.0.5`, `scikit-learn>=1.9.0`, `streamlit>=1.69.0`). Also runs insecure `--server.enableCORS false --server.enableXsrfProtection false`. |
| Static UI screenshots in repo | **Missing (`P2`)** | `README.md` states screenshots are `"not yet committed"`. |
| External Font / Air-gapped safety | **Partial (`P3`)** | No external JS; `GOOGLE_FONTS_LINK` remains in `design_tokens.py`. |
| Cross-platform artifact portability | **Minor Gap (`P2`)** | Hardcoded `D:\ML-01\...` paths in `reproducibility_config.json` and `final_test_evaluation_metrics.json` (non-runtime). |
| Streamlit Community Cloud / Docker | **Ready with minor config** | Needs `runtime.txt` or confirmed Python `3.12+`/`3.14` target and a `Dockerfile` if containerized deployment is showcased. |

---

## 10. Premium FinTech Product Design Direction

**Positioning:** *An institutional Credit Risk Research Workbench — closer to a Moody's / Stripe Radar / FICO Risk Lab analytical briefing than a student ML dashboard.*

- **Visual System (Keep & Sharpen):** Retain the excellent cool archival canvas (`#F4F6F9`), slate-navy accent (`#143A5E`), forest/oxblood/ochre semantic triad, and hairline borders. **Fix the container architecture first:** replace fixed-height `components.html(..., scrolling=False)` iframes with **auto-resizing iframe messaging (`ResizeObserver` → `postMessage` height)** or **Streamlit Custom Components v2 / native responsive HTML + Plotly/Altair interactive charts** so zero clipping occurs at *any* viewport width (`360px` to `1920px+`).
- **Typography & Micro-Craft:** Self-host `IBM Plex Sans` + `IBM Plex Mono` (`woff2`) so typography never falls back inconsistently; enforce a strict `>= 11px` readable label floor on mobile SVGs (swap horizontal SVGs for stacked mini-cards or CSS flex bars on `<= 640px`!).
- **Purposeful, Subtle Motion:** Keep the rule-draw header, smooth needle sweep (repositioned below the arc center so text is 100% unobstructed!), staggered KPI count-ups, and `prefers-reduced-motion: reduce`. Add **smooth state transitions** when toggling between validation/test fairness splits or scenario presets.
- **High-Impact Signature Features (Real Data Only):**
  1. **Executive Brief Hero (`Overview`):** Instant 1-sentence plain-English takeaway + real `"What this model can / cannot see"` card (highlighting absence of income/DTI) + crisp live profile switcher with unclipped tooltips.
  2. **True Reactive Credit Assessment:** Replace `st.form` batching with **live reactive inputs** (or a clean `st.fragment` + instant validation badges!) so the 6-month timeline sparkline, derived indicators (`utilization_m1`, `pay-to-bill`, `delayed months`), and `Review` tab update *as you type*, with a `"Score Profile"` CTA that triggers the full Analytical Report + **What-If Sensitivity Drawer** (*"What if `PAY_0` improves from `2` to `0`?"* computed live by the frozen RF!).
  3. **Mathematically Honest Saabas Waterfall:** Always append the `"Other remaining features"` residual bar (and remove `Math.max(0, ...)`) so `Root prior + sum(all bars) == Final estimate` visibly to the pixel!
  4. **FinTech Risk Analytics (`Model Insights`):** Add **KS Statistic**, **Cumulative Gains / Lift Chart** (top 10% / 20% default capture rate — huge FinTech credibility boost!), **Score Distribution by Class (0 vs 1)** with draggable `t*` line, and **0-anchored bar charts** (keep zoomed axes strictly for dot/dumbbell plots with explicit axis-break labels!).
  5. **Synchronized Fairness Cockpit:** Move the `Test / Validation` toggle into native Streamlit state above both chart and table so they **always stay synchronized**, fix `maxPct` dynamically (e.g., `ceil(max(ci_high)/10)*10`), add real `*` markers in the table, and display full `"Validation"` text.
  6. **Guided Onboarding & Glossary Tooltips:** Subtle first-visit context card (*"New here? Try switching Example A → B → C to see how recent delinquency shifts default risk."*) and one-click plain-language metric definitions (`PR-AUC`, `Brier`, `ECE`, `DPR`, `Saabas`).

---

## 11. Competitive Product Review

| Benchmark Dimension | Typical CodeAlpha / Kaggle Submission | **This Repo Today (`672f600`)** | **After Executing Roadmap** |
| --- | --- | --- | --- |
| Leakage Prevention & Lock | Single `train_test_split`, scaler on full data | **Top 1%** (two-stage stratified, `Pipeline`, locked SHA-256 test) | Top 1% + profile-overlap sensitivity check |
| Model Depth & Tuning | 1–3 default fits, accuracy only | Strong (`8` baselines, `6` tuned, calibration, `t*`) | **Outstanding** (`core_33+OHE`, expanded RF grid, `HistGBT`, KS/Lift) |
| Explainability | `feature_importances_` bar chart | Very Strong (4 methods + exact Saabas `9.99e-16`) | **Outstanding** (honest residual waterfall + live What-If counterfactuals) |
| Fairness & Responsible AI | Ignored or `"dropped gender = fair"` | **Top 1%** (Wilson CIs, proxy proof, impossibility theorem) | Top 1% + synced UI + clear adverse-outcome DPR phrasing |
| Live App UI/UX | Stock Streamlit widgets | Distinctive desktop aesthetic, **broken on mobile/tablet** | **Award-level** (zero-clipping responsive, true live sparkline, zero bugs) |
| Repo Polish & Readiness | Messy notebook + thin README | Very Good (CI, ruff, mypy, Model Card) — stale devcontainer & docs | **Flawless** (verified Docker/DevContainer, real screenshots, live demo link) |

**What will make this genuinely memorable & prize-defensible:** The combination of **(1) auditable, honest ML science** (locked one-shot test, calibration, proxy disparities openly surfaced instead of hidden) + **(2) real FinTech analytics** (KS, Lift/Gains, live counterfactual What-If simulator computed by the frozen model) + **(3) flawless zero-clipping editorial craft** across desktop and mobile.

---

## 12. Missing Features, Incorrect Implementations & Consolidated Findings

### Missing Features (Verified Absent)
- Real-time reactive preview & `Review` tab while editing inputs (`Credit Assessment`).
- Residual `"Other features"` bar in Saabas Step Waterfall.
- KS statistic, Lift / Cumulative Gains curve, and Score-by-Class distribution chart.
- Live `"What-If"` counterfactual sensitivity explorer (real model inference).
- Committed genuine UI screenshots (`docs/` / `README.md`).
- Income / DTI / employment attributes (absent in UCI 350; cannot be fabricated).
- `HistGradientBoostingClassifier` benchmark & `core_33 + onehot` tuning (`P1`/`P2`).
- Containerfile (`Dockerfile`) & compatible DevContainer Python `3.12+`/`3.14` image.

### Incorrect / Defect Implementations (Verified)
- Fixed-height `scrolling=False` iframes clipping UI vertically at `<= 900px` and `390px` (`U1`).
- `st.form` stale sparkline / stale Tab 5 / dirty preset submit (`U2`).
- Gauge needle crossing probability readout text (`U5`).
- Bar chart axis truncated at `0.50` in `Feature ablation` (`U6`).
- Fairness `fe-svg-1` `maxPct=50` clipping upper Wilson CI; `"Vali"` truncation; missing `*` in table; stale DPR subtitle; unsynced chart/table split toggle; uneven `0/13/25/38/50` ticks (`U7`).
- Initial preset dropdown mismatch (`"Custom Input"` while pre-filled with Example A) (`U3`).
- Hardcoded literals (`9.99e-16`, `n=3,505/995`, `14.5%/44.7%`, `300 trees`, `85.7%`, `1.08 MB`, `0.221333`, `selection_rationale` metrics) (`U8`, ML#4).
- `.devcontainer/devcontainer.json` Python `3.11` mismatch + disabled CORS/XSRF.
- `src/app/charts.py` dead code (583 lines); stale `docs/design_system.md`, `docs/project_requirements.md`, and `README.md` counts/descriptions.
- `engineer_features()` inconsistent `NaN` propagation across `sum` vs. `max`.

---

## 13. Prioritized Improvement Roadmap

### Priority Definitions
- **P0:** Critical correctness, functional, or visual-integrity defect.
- **P1:** Important requirement, ML quality, portability, or major UX gap.
- **P2:** Significant product, analytics, or engineering improvement.
- **P3:** Optional polish / extension.

| ID | Pri | Change | Expected Benefit | Likely Files | Dependencies | Complexity | Risks & Validation Criteria |
| --- | :---: | --- | --- | --- | --- | :---: | --- |
| R1 | **P0** | Eliminate iframe vertical clipping (add `ResizeObserver` → height sync OR convert responsive grids/charts to native CSS/HTML / Plotly / Streamlit Custom Component v2) | Zero clipped KPIs, confusion matrices, pipelines, or fairness panels on desktop, tablet, and `390px` mobile | `src/app/ui_components.py`, `src/app/interactive_widgets.py`, `src/app/interactive_analytics.py`, `src/app/design_tokens.py`, `app.py` | None | Medium–High | Risk: Streamlit iframe sandboxing. Validate visually at `1440×900`, `1024×768`, `820×1180`, and `390×844` with 0 clipped pixels. |
| R2 | **P0** | Fix `Credit Assessment` state architecture (replace batched `st.form` with `st.fragment` reactive inputs + explicit `Score Profile` action; sync default preset dropdown to Example A; clear stale report when switching preset / invalidating inputs) | Live sparkline and Tab 5 `Review` truly update live; eliminates stale `LIMIT_BAL` submit bug & Enter-key premature submit | `app.py`, `src/app/config.py`, `tests/test_streamlit_app.py` | None | Medium | Risk: `AppTest` button indexing changes. Validate editing `LIMIT_BAL`, switching presets, submitting invalid values, and verifying exact `65.85%` output every time. |
| R3 | **P1** | Fix chart integrity & correctness bugs: (a) Saabas residual `"Other features"` bar & remove `Math.max(0, ...)`; (b) move gauge readout below needle hub; (c) start `Feature ablation` bar chart at `0.00`; (d) dynamic `maxPct` + even ticks + synced `Test/Val` split + real `*` + full `"Validation"` + dynamic subtitle on Fairness; (e) replace all hardcoded UI metrics (`9.99e-16`, `n=3505/995`, etc.) | Every number and visual proportion becomes mathematically honest and artifact-driven | `src/app/interactive_widgets.py`, `src/app/interactive_analytics.py`, `app.py`, `src/app/prediction_service.py` | R1 (recommended) | Low–Medium | Verify `base + sum(bars) == pred` within `1e-4` on Example A/B/C & `LC-01..06`; assert zero hardcoded counts in SVG JS; test `MARRIAGE` `0` whisker unclipped. |
| R4 | **P1** | Fix `.devcontainer/devcontainer.json` (upgrade image to `python:1-3.12-bookworm` or `3.14-bookworm`, remove unsafe CORS/XSRF flags or document proxy-only rationale) & verify CI alignment | Codespaces / DevContainers actually install and launch securely | `.devcontainer/devcontainer.json` | None | Low | Verify image Python version satisfies `>=3.12` and `requirements.txt` wheel availability. |
| R5 | **P1** | Remove dead code & sync docs: delete or archive `src/app/charts.py`; update `docs/design_system.md` (v2 tokens & widgets), `docs/project_requirements.md`, `README.md` (`65` tests, `66` mypy files, interactive SVG widgets, apples-to-apples `t=0.50` note, thread-cap env tip, honest `"What this model cannot see"` scope note) | Eliminates code/doc contradiction and stale onboarding | `src/app/charts.py`, `docs/design_system.md`, `docs/project_requirements.md`, `README.md` | None | Low | Confirm `grep charts` has no dead refs, `ruff`/`mypy`/`pytest` pass cleanly. |
| R6 | **P2** | **ML v2 Experiment Branch** (keep locked v1 intact as baseline!): tune `core_33 + onehot`, expand RF search interior (`max_depth=[4..10]`, `min_samples_split=[20..80]`, `max_features=[0.25..0.6]`, `n_estimators=[300..500]`), benchmark `HistGradientBoostingClassifier`, run duplicate-profile sensitivity check, fix `engineer_features()` partial-`NaN` consistency, make `final_evaluation.py` paths relative & rationale dynamic | Tests whether genuine CV/val gains exist beyond boundary-clipped RF & tests modern boosting; removes `final_evaluation.py` hardcoding | `configs/`, `src/features/feature_engineering.py`, `src/models/model_factory.py`, `src/models/optimization.py`, `src/models/final_evaluation.py` | User approval; **new v2 output dir (never overwrite locked v1)** | Medium–High | Require strict train/val CV comparison first; only run a single fresh v2 test eval if CV/val beats v1 cleanly. |
| R7 | **P2** | Add FinTech analytical depth (real data only): **KS statistic**, **Lift / Cumulative Gains chart**, **Predicted Score Histogram by Class (0 vs 1)**, **Live What-If Counterfactual Drawer** on Assessment report, mobile horizontal-scroll cue on tables, clean analyst-facing copy (remove dev jargon) | Elevates project from good ML dashboard to unmistakable FinTech Risk Workbench | `src/evaluation/`, `src/app/interactive_analytics.py`, `src/app/interactive_widgets.py`, `app.py` | R1, R2 | Medium | Every curve/metric computed directly from saved validation/test outputs or live frozen model; zero fake data. |
| R8 | **P2** | Security, QA & Portfolio Proof: add optional SHA-256 check to `src/utils/model_persistence.py`; add Playwright E2E/visual regression check across `1440px`/`390px`; capture and commit genuine UI screenshots; clean host-specific `"drive C:"` text from `explainer.py`; run `pip-audit` when online | Hardened reliability, automated visual QA, and polished GitHub presentation | `src/utils/model_persistence.py`, `src/explainability/explainer.py`, `tests/`, `docs/screenshots/`, `README.md` | R1–R5 | Low–Medium | Confirm screenshots match live app post-fixes; `pip-audit` clean; `pytest` full suite green on host with adequate RAM/swap or CI. |
| R9 | **P3** | Optional Enhancements: self-hosted `IBM Plex` `.woff2` (100% air-gapped), `Dockerfile`, **TreeSHAP** comparison (once `shap` is installed in CI/cloud), and an optional **secondary broader-creditworthiness track** (e.g., UCI German Credit ID `144` or Home Credit sample) strictly separate from UCI 350 | Achieves 100% offline typography, broader creditworthiness coverage, and TreeSHAP vs. Saabas verification | `assets/fonts/`, `Dockerfile`, `src/explainability/`, optional `experiments/` | Adequate disk / online install | High | Must never mix datasets or weaken UCI 350 provenance; keep core ML-01 flow fast and crisp. |

### Recommended Phased Execution Order
1. **Phase A — Correctness & Zero-Clipping Foundation (`R1` + `R2` + `R3`):** Fixes all `P0` and visual `P1` defects first so every number, chart, form, and mobile viewport is rock-solid.
2. **Phase B — Repo Hygiene, DevContainer & Docs Sync (`R4` + `R5` + `R8` cleanup):** Removes dead code, fixes broken DevContainer, clears host-specific comments, syncs `README.md` and `docs/design_system.md`, and commits real post-fix screenshots.
3. **Phase C — FinTech Analytics & Product Polish (`R7`):** Adds KS, Lift/Gains, Score Distribution, and real-model What-If counterfactual explorer + polished analyst copy.
4. **Phase D — Versioned ML v2 Benchmark (`R6`, optional):** Runs `core_33 + onehot`, expanded RF grid, `HistGradientBoostingClassifier`, and `engineer_features()` NaN hardening on a separate v2 artifact namespace while keeping locked v1 untouched for comparison.
5. **Phase E — Optional Extensions (`R9`):** Self-hosted fonts, `Dockerfile`, TreeSHAP verification, and/or separate broader-creditworthiness dataset track.

---

*Audit complete. No existing project files were modified, deleted, or overwritten. Awaiting user approval before implementing any changes.*
