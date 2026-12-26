# Global Model Explainability Report

**Project:** CodeAlpha Credit Scoring Model (`CodeAlpha_CreditScoringModel`)  
**Frozen Model:** `P06-05-rf-opt-unweighted` (v`1.0.0`, `RandomForestClassifier`, `300` trees, `max_depth=6`, `criterion="entropy"`)  
**Evaluation Dataset:** **Held-out validation set** (`X_validation.csv`, `n = 4,500`, `995` defaults, `43` financial features) — `X_test.csv` was **not** accessed for explainability.  
**Validation Proof:** [saabas_validation.json](../../artifacts/explainability/explanation_outputs/saabas_validation.json) (`max_additivity_error = 9.992e-16 <= 1e-10`, `schema_matches_frozen = true`, `forbidden_features_absent = true`).

---

## 1. Methodology & SHAP Availability Disclosure

The `shap` library is **not installed** in `.venv`, and host drive `C:` reports `0.00 GB` free. To preserve the frozen runtime environment unchanged, we implemented three complementary, zero-dependency, reproducible explainability methods (`random_state = 42`):

1. **Permutation Feature Importance (`10` repeats, validation):** Measures drop in **PR-AUC** (`average_precision`) and **ROC-AUC** when each feature column is randomly shuffled independently.
2. **Grouped Permutation Importance (`10` repeats, validation):** Shuffles correlated feature families jointly to reveal true family-level contribution when individual siblings mask one another.
3. **Model-Specific Entropy MDI (`feature_importances_`):** Included for comparison to highlight training-set impurity bias toward continuous / split-friendly features.
4. **Exact Pure-NumPy Saabas Tree-Path Decomposition (`300` trees):** Decomposes every prediction into `base_value (0.221303) + sum(feature_contributions) == predict_proba(X)[:, 1]` with maximum error `9.99e-16` across all `4,500` rows.  
   *Important distinction vs. TreeSHAP:* Saabas assigns probability deltas sequentially along each tree's realized split path (greedy conditioning), whereas TreeSHAP averages marginal contributions over feature-coalition orderings. Saabas is exact for path additivity and fast, though sensitive to split order among collinear features.

---

## 2. Top 15 Features — Multi-Method Comparison

| Rank (PR) | Feature | Family | Perm PR-AUC Drop (Mean ± SD) | Perm ROC-AUC Drop (Mean ± SD) | MDI Rank | Saabas Mean \|Contrib\| | Saabas Rank |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `PAY_0` | `repayment_status_raw` | `0.064435 ± 0.005931` | `0.013978 ± 0.001002` | 1 | `0.044134` | 1 |
| 2 | `num_severe_delay_months` | `repayment_engineered` | `0.022117 ± 0.003474` | `0.005113 ± 0.002048` | 2 | `0.041657` | 2 |
| 3 | `max_pay_delay` | `repayment_engineered` | `0.015026 ± 0.003404` | `0.002879 ± 0.002065` | 3 | `0.041078` | 3 |
| 4 | `recent_delay_flag` | `repayment_engineered` | `0.012051 ± 0.004755` | `0.001497 ± 0.000511` | 5 | `0.022119` | 5 |
| 5 | `num_delayed_months` | `repayment_engineered` | `0.006675 ± 0.002117` | `0.002363 ± 0.001472` | 4 | `0.022318` | 4 |
| 6 | `utilization_m1` | `limit_and_utilization` | `0.006434 ± 0.002027` | `0.007590 ± 0.001196` | 8 | `0.007524` | 8 |
| 7 | `lagged_pay_to_bill_mean` | `trends_and_pay_ratios` | `0.004568 ± 0.006158` | `0.000146 ± 0.000469` | 12 | `0.004692` | 13 |
| 8 | `total_pay_to_bill_ratio` | `trends_and_pay_ratios` | `0.003924 ± 0.004231` | `0.000179 ± 0.000490` | 16 | `0.003170` | 19 |
| 9 | `avg_utilization` | `limit_and_utilization` | `0.003535 ± 0.001536` | `0.003112 ± 0.000761` | 17 | `0.004329` | 14 |
| 10 | `max_bill_amt` | `bill_engineered` | `0.002417 ± 0.000478` | `0.002939 ± 0.001021` | 11 | `0.004810` | 12 |
| 11 | `bill_amt_range` | `bill_engineered` | `0.002271 ± 0.000748` | `0.002062 ± 0.000770` | 9 | `0.005974` | 10 |
| 12 | `avg_pay_amt` | `pay_engineered` | `0.001895 ± 0.000789` | `0.002374 ± 0.001029` | 7 | `0.008615` | 6 |
| 13 | `bill_amt_trend_apr_to_sep` | `trends_and_pay_ratios` | `0.001789 ± 0.001895` | `0.000625 ± 0.000388` | 14 | `0.003909` | 15 |
| 14 | `max_pay_amt` | `pay_engineered` | `0.001382 ± 0.000650` | `0.001333 ± 0.000597` | 10 | `0.005638` | 11 |
| 15 | `LIMIT_BAL` | `limit_and_utilization` | `0.001175 ± 0.000423` | `0.002355 ± 0.000677` | 13 | `0.006612` | 9 |

*(Complete 43-feature table: [feature_importance.csv](../../artifacts/explainability/feature_importance.csv).)*

---

## 3. Grouped Permutation Importance (Correlated Feature Families)

Baseline validation scores: `PR-AUC = 0.557666`, `ROC-AUC = 0.779392`.

| Feature Group | Features | PR-AUC Drop (Mean ± SD) | ROC-AUC Drop (Mean ± SD) |
| --- | ---: | ---: | ---: |
| `repayment_engineered` | 4 | **`0.187123 ± 0.007891`** | **`0.101793 ± 0.007460`** |
| `repayment_status_raw` | 6 | `0.073057 ± 0.005811` | `0.017584 ± 0.002964` |
| `trends_and_pay_ratios` | 6 | `0.017100 ± 0.006682` | `0.002545 ± 0.000697` |
| `limit_and_utilization` | 4 | `0.015212 ± 0.002639` | `0.020061 ± 0.002668` |
| `bill_engineered` | 6 | `0.008840 ± 0.001294` | `0.010593 ± 0.001648` |
| `pay_engineered` | 5 | `0.006960 ± 0.001302` | `0.006970 ± 0.001215` |
| `bill_amounts_raw` | 6 | `0.001156 ± 0.001699` | `0.002902 ± 0.000819` |
| `pay_amounts_raw` | 6 | `-0.000116 ± 0.001197` | `0.001579 ± 0.001009` |

*(Full CSV: [grouped_feature_importance.csv](../../artifacts/explainability/grouped_feature_importance.csv).)*

---

## 4. Key Insights & Methodological Caveats

1. **Repayment history dominates overwhelmingly:** All 3 methods agree on the exact top 5 features (`PAY_0`, `num_severe_delay_months`, `max_pay_delay`, `recent_delay_flag`, `num_delayed_months`). Notice **grouped masking**: permuting the 4 `repayment_engineered` features jointly drops PR-AUC by `0.1871` — over **3×** the sum of their individual drops (`0.0559`) — because correlated siblings compensate under single-column permutation!
2. **Engineered summaries outperform raw monthly bill/payment series:** Raw `BILL_AMT1..6` and `PAY_AMT1..6` individually show near-zero or slightly negative permutation PR-AUC drops (`<= 0.0008`), whereas their engineered aggregates (`utilization_m1`, `lagged_pay_to_bill_mean`, `avg_utilization`, `max_bill_amt`) carry clearer out-of-sample ranking signal.
3. **MDI vs. Permutation divergence:** `PAY_2` ranks `#6` in entropy MDI (`#7` in Saabas) but only `#19` in held-out permutation PR-AUC (`0.0004`), and `bill_amt_mom_change_latest` ranks `#20` in MDI vs. `#40` in permutation PR-AUC (`-0.0004`). Relying on impurity MDI alone overstates correlated historical columns.
4. **Interpretation note on `global_tree_contributions_summary.png`:** Because `PAY_0` is zero-inflated/discrete (`-2, -1, 0, 1, 2+`), value `0` sits high in percentile rank yet yields a **negative** delta when evaluated inside branches where prior severe delays pushed node risk up (e.g., `LC-05`).
5. **Non-causal caveat:** High importance confirms statistical predictive reliance inside this 2005 Taiwan dataset, **not** causal drivers of default.

## 5. Visualizations

- [permutation_importance_pr_auc.png](../../visualizations/explainability/permutation_importance_pr_auc.png)
- [permutation_vs_impurity_importance.png](../../visualizations/explainability/permutation_vs_impurity_importance.png)
- [grouped_permutation_importance.png](../../visualizations/explainability/grouped_permutation_importance.png)
- [global_tree_contributions_summary.png](../../visualizations/explainability/global_tree_contributions_summary.png)
