# Phase 05 — Baseline Model Report

**Project:** CodeAlpha Machine Learning Internship — Credit Scoring Model (`CodeAlpha_CreditScoringModel`)  
**Dataset:** [UCI Default of Credit Card Clients (ID: 350)](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) | **DOI:** `10.24432/C55S3H` | **License:** CC BY 4.0  
**Scope:** Baseline model training, validation comparison, 5-fold train-only CV, class-weighting baseline experiments, and artifact persistence. **No hyperparameter tuning, no threshold optimization (`t = 0.50` fixed), and zero final test-set evaluation.**

---

## 1. Problem Definition & Experimental Design

- **Task:** Supervised binary classification predicting `default_payment_next_month` (`1` = default next month, positive class; `0` = no default).
- **Educational Scope:** Historical 2005 Taiwanese single-bank credit card data (NT\$). **Not** a production lending, credit-bureau, or legally compliant underwriting tool.
- **Data Partitions (`RANDOM_STATE = 42`):**
  - **Train:** `21,000` rows × `43` features (`16,355` class `0`, `4,645` class `1`, `22.1190%`).
  - **Validation:** `4,500` rows × `43` features (`3,505` class `0`, `995` class `1`, `22.1111%`).
  - **Test (`X_test.csv`, `y_test.csv`):** **Quarantined and never loaded** during Phase 05 (`test_set_loaded_or_evaluated: false`).
- **Pipeline Integration:** Every model is wrapped inside one unfitted `sklearn.pipeline.Pipeline([("preprocessor", ...), ("classifier", ...)])` reusing Phase 04's **Config A (`logreg`, `101` transformed cols)** or **Config B (`tree`, `43` unscaled cols)**. `ID` and all `4` demographics (`SEX`, `EDUCATION`, `MARRIAGE`, `AGE`) are strictly excluded.
- **Threshold Policy:** Fixed `threshold = 0.50` for all hard-label metrics. Probability-based metrics (`ROC-AUC`, `PR-AUC`, `Brier`) use continuous `predict_proba()[:, 1]`.

---

## 2. Baseline Model Configurations (`configs/model_baselines.json`)

| ID | Model | Preprocessing | Key Fixed Params | Role & Rationale |
| --- | --- | --- | --- | --- |
| `P05-01` | `DummyClassifier (most_frequent)` | Config B | `strategy='most_frequent'` | Minimum accuracy-paradox floor (`0%` default recall) |
| `P05-02` | `DummyClassifier (prior)` | Config B | `strategy='prior'` | Prior-probability reference (`p = 0.2212` for Brier context) |
| `P05-03` | `LogisticRegression (unweighted)` | Config A | `solver='lbfgs', C=1.0, max_iter=2000, class_weight=None, seed=42` | Interpretable linear log-odds baseline |
| `P05-04` | `LogisticRegression (balanced)` | Config A | Same + `class_weight='balanced'` | Separate imbalance-weighting experiment |
| `P05-05` | `DecisionTree (unweighted, depth=8)` | Config B | `gini, max_depth=8, min_split=20, min_leaf=10, seed=42` | Controlled interpretable single-tree baseline |
| `P05-06` | `DecisionTree (balanced, depth=8)` | Config B | Same + `class_weight='balanced'` | Separate imbalance-weighting experiment |
| `P05-07` | `RandomForest (unweighted, 200 trees)` | Config B | `200 trees, gini, max_depth=12, min_split=10, min_leaf=5, sqrt, seed=42` | Bagged non-linear tabular ensemble baseline |
| `P05-08` | `RandomForest (balanced, 200 trees)` | Config B | Same + `class_weight='balanced'` | Separate imbalance-weighting experiment |

*Convergence & deprecation notes:* Both Logistic Regression models converged smoothly (`153` and `166` iterations `< max_iter=2000`). Scikit-learn `1.10.0` emitted a captured `FutureWarning` noting `'C'` is deprecated in favor of `alpha=1/C` (recorded verbatim in `reports/phase_05_experiments.csv`).

---

## 3. Actual Training Metrics (`n = 21,000`, `t = 0.50`)

Source: [phase_05_train_comparison.csv](model_comparison/phase_05_train_comparison.csv)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Bal. Acc | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Dummy (most_frequent)` | 0.7788 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2212 | 0.5000 | 0.2212 |
| `Dummy (prior)` | 0.7788 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2212 | 0.5000 | 0.1723 |
| `LogReg (unweighted)` | 0.8223 | 0.6837 | 0.3658 | 0.4766 | 0.7860 | 0.5622 | 0.6589 | 0.1330 |
| `LogReg (balanced)` | 0.7607 | 0.4698 | 0.6379 | 0.5411 | 0.7871 | 0.5567 | 0.7167 | 0.1797 |
| `DecisionTree (d=8)` | 0.8336 | 0.7213 | 0.4039 | 0.5178 | 0.8127 | 0.6144 | 0.6798 | 0.1242 |
| `DecisionTree (bal, d=8)` | 0.7725 | 0.4899 | 0.6926 | 0.5738 | 0.8226 | 0.5924 | 0.7439 | 0.1676 |
| `RandomForest (200t)` | 0.8633 | 0.8383 | 0.4732 | 0.6049 | 0.9115 | 0.7851 | 0.7236 | 0.0985 |
| `RandomForest (bal, 200t)` | 0.8585 | 0.6423 | 0.8131 | 0.7177 | 0.9222 | 0.7930 | 0.8423 | 0.1247 |

---

## 4. Actual Validation Metrics (`n = 4,500`, `t = 0.50`)

Source: [phase_05_validation_comparison.csv](model_comparison/phase_05_validation_comparison.csv)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Bal. Acc | Spec. | MCC | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Dummy (most_frequent)` | 0.7789 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2211 | 0.5000 | 1.0000 | 0.0000 | 0.2211 |
| `Dummy (prior)` | 0.7789 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2211 | 0.5000 | 1.0000 | 0.0000 | 0.1722 |
| `LogReg (unweighted)` | 0.8116 | 0.6384 | 0.3407 | 0.4443 | 0.7698 | 0.5277 | 0.6430 | 0.9452 | 0.3678 | 0.1379 |
| `LogReg (balanced)` | 0.7582 | 0.4649 | **0.6181** | 0.5306 | 0.7715 | 0.5227 | **0.7080** | 0.7980 | 0.3790 | 0.1839 |
| `DecisionTree (d=8)` | 0.8071 | 0.6152 | 0.3407 | 0.4386 | 0.7431 | 0.4961 | 0.6401 | 0.9395 | 0.3548 | 0.1445 |
| `DecisionTree (bal, d=8)` | 0.7347 | 0.4286 | 0.6000 | 0.5000 | 0.7402 | 0.5010 | 0.6864 | 0.7729 | 0.3347 | 0.1928 |
| `RandomForest (200t)` | **0.8138** | **0.6456** | 0.3497 | 0.4537 | 0.7758 | 0.5486 | 0.6476 | 0.9455 | 0.3774 | **0.1367** |
| `RandomForest (bal, 200t)` | 0.7769 | 0.4962 | 0.5829 | **0.5360** | **0.7761** | **0.5499** | 0.7074 | 0.8320 | **0.3926** | 0.1698 |

### Validation Confusion Matrices (`TN / FP / FN / TP`, `t = 0.50`)

- `Dummy (most_frequent / prior)`: `3,505 / 0 / 995 / 0`
- `LogReg (unweighted)`: `3,313 / 192 / 656 / 339` (`531` predicted positives, `11.80%`)
- `LogReg (balanced)`: `2,797 / 708 / 380 / 615` (`1,323` predicted positives, `29.40%`)
- `DecisionTree (d=8)`: `3,293 / 212 / 656 / 339` (`551` predicted positives, `12.24%`)
- `DecisionTree (bal, d=8)`: `2,709 / 796 / 398 / 597` (`1,393` predicted positives, `30.96%`)
- `RandomForest (200t)`: `3,314 / 191 / 647 / 348` (`539` predicted positives, `11.98%`)
- `RandomForest (bal, 200t)`: `2,916 / 589 / 415 / 580` (`1,169` predicted positives, `25.98%`)

![Validation Confusion Matrices](figures/phase_05/confusion_matrices.png)

---

## 5. 5-Fold Stratified Cross-Validation (Train Split Only, Fresh Pipeline per Fold)

Source: [phase_05_cv_results.csv](metrics/phase_05_cv_results.csv)

| Model | CV Accuracy | CV Recall | CV F1 | CV ROC-AUC | CV PR-AUC | CV Bal. Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Dummy (most_frequent / prior)` | `0.7788 ± 0.0000` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `0.5000 ± 0.0000` | `0.2212 ± 0.0000` | `0.5000 ± 0.0000` |
| `LogReg (unweighted)` | `0.8202 ± 0.0049` | `0.3602 ± 0.0142` | `0.4697 ± 0.0142` | `0.7801 ± 0.0093` | `0.5505 ± 0.0132` | `0.6555 ± 0.0071` |
| `LogReg (balanced)` | `0.7581 ± 0.0056` | `0.6338 ± 0.0237` | `0.5368 ± 0.0125` | `0.7809 ± 0.0087` | `0.5471 ± 0.0128` | `0.7136 ± 0.0104` |
| `DecisionTree (d=8)` | `0.8092 ± 0.0061` | `0.3503 ± 0.0261` | `0.4479 ± 0.0250` | `0.7546 ± 0.0136` | `0.5032 ± 0.0185` | `0.6449 ± 0.0125` |
| `DecisionTree (bal, d=8)` | `0.7300 ± 0.0211` | `0.6254 ± 0.0411` | `0.5063 ± 0.0117` | `0.7484 ± 0.0115` | `0.5142 ± 0.0139` | `0.6925 ± 0.0091` |
| `RandomForest (200t)` | `0.8220 ± 0.0064` | `0.3740 ± 0.0198` | `0.4815 ± 0.0206` | `0.7850 ± 0.0106` | `0.5610 ± 0.0158` | `0.6616 ± 0.0105` |
| `RandomForest (bal, 200t)` | `0.7759 ± 0.0076` | `0.5944 ± 0.0136` | `0.5399 ± 0.0123` | `0.7839 ± 0.0113` | `0.5604 ± 0.0162` | `0.7109 ± 0.0085` |

All validation metrics align within ~`1`–`2` standard deviations of 5-fold train-only CV means — confirming zero split leakage and stable generalization.

---

## 6. Class Imbalance & Overfitting Analysis

- **Why Accuracy Fails:** Both Dummy baselines score **`77.89%`** accuracy while missing all `995` validation defaults (`0.00%` recall). Worse, `RandomForest (balanced)` scores *lower* accuracy (`77.69%`) than the Dummy baseline at `t = 0.50`, yet catches **`580` defaults** (`58.29%` recall) and delivers **`+0.2761` ROC-AUC** and **`+0.3288` PR-AUC** above dummy!
- **Effect of `class_weight='balanced'` at `t = 0.50`:** Across every model family, balanced weighting nearly **doubles minority recall** (`+23` to `+28` pp: LogReg `34.07%`→`61.81%`, DTree `34.07%`→`60.00%`, RF `34.97%`→`58.29%`), raises F1 (`+0.06` to `+0.09`) and balanced accuracy (`+0.046` to `+0.065`), leaves **ROC-AUC and PR-AUC nearly unchanged** (`±0.005`), and **severely worsens Brier score** (`+0.033` to `+0.048`, because up-weighting shifts predicted probabilities upward!). This proves **threshold tuning + calibration** on well-ranked probabilities should be evaluated head-to-head against `class_weight='balanced'` in Phase 06 — **before** considering SMOTE.
- **Overfitting / Generalization Gaps (Train minus Validation):**
  - `LogReg (unweighted)`: ROC-AUC gap **`+0.0161`**, PR-AUC gap **`+0.0345`**, F1 gap **`+0.0323`** — **tightest generalization**.
  - `LogReg (balanced)`: ROC-AUC gap **`+0.0157`**, PR-AUC gap **`+0.0340`**, F1 gap **`+0.0105`** — **very stable**.
  - `DecisionTree (d=8)` (`136` leaves, `271` nodes): ROC-AUC gap **`+0.0695`**, PR-AUC gap **`+0.1183`** — **moderate overfitting**.
  - `DecisionTree (bal, d=8)` (`145` leaves, `289` nodes): ROC-AUC gap **`+0.0824`**, CV recall std `±0.0411` — **highest variance / overfitting among depth-limited trees**.
  - `RandomForest (200t)` (`217,364` nodes, avg depth `12`): ROC-AUC gap **`+0.1357`**, PR-AUC gap **`+0.2365`**, F1 gap **`+0.1512`** — **substantial overfitting at default depth=12**.
  - `RandomForest (bal, 200t)` (`240,192` nodes): ROC-AUC gap **`+0.1462`**, PR-AUC gap **`+0.2432`**, Recall gap **`+0.2302`** — **clear overfitting**, yet still achieves the highest validation ROC-AUC/PR-AUC/F1/MCC! Regularization (`max_depth`, `min_samples_leaf`, `max_features`) should yield strong gains in stability during Phase 06.

![Train vs Validation Comparison](figures/phase_05/train_vs_validation_comparison.png)

---

## 7. Limitations

- Historical single-bank 2005 Taiwan credit-card portfolio (NT\$); performance does **not** establish modern real-world lending suitability, fairness, or regulatory compliance.
- Metrics reflect fixed `t = 0.50` without cost-sensitive threshold selection or calibration.
- Baseline models use `43` features; Phase 06 should ablate `19` raw vs. `43` engineered features and `PAY_*` one-hot vs. ordinal for trees.
- Model fairness across `SEX`, `EDUCATION`, `MARRIAGE`, and `AGE` has **not** been evaluated yet (belongs to the dedicated fairness evaluation phase).
