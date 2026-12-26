# Phase 05 — Baseline Model Comparison Report

**Reference split:** Validation set (`n = 4,500`, `995` defaults = `22.1111%`), fixed `threshold = 0.50`.  
**No final production model is selected in Phase 05.** Final test set remains untouched.

---

## 1. Unified Validation Leaderboard

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Bal. Acc | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `DummyClassifier (most_frequent)` | 0.7789 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2211 | 0.5000 | 0.2211 |
| `DummyClassifier (prior)` | 0.7789 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2211 | 0.5000 | 0.1722 |
| `LogisticRegression (unweighted)` | 0.8116 | 0.6384 | 0.3407 | 0.4443 | 0.7698 | 0.5277 | 0.6430 | 0.1379 |
| `LogisticRegression (balanced)` | 0.7582 | 0.4649 | **0.6181** | 0.5306 | 0.7715 | 0.5227 | **0.7080** | 0.1839 |
| `DecisionTree (unweighted, depth=8)` | 0.8071 | 0.6152 | 0.3407 | 0.4386 | 0.7431 | 0.4961 | 0.6401 | 0.1445 |
| `DecisionTree (balanced, depth=8)` | 0.7347 | 0.4286 | 0.6000 | 0.5000 | 0.7402 | 0.5010 | 0.6864 | 0.1928 |
| `RandomForest (unweighted, 200 trees)` | **0.8138** | **0.6456** | 0.3497 | 0.4537 | 0.7758 | 0.5486 | 0.6476 | **0.1367** |
| `RandomForest (balanced, 200 trees)` | 0.7769 | 0.4962 | 0.5829 | **0.5360** | **0.7761** | **0.5499** | 0.7074 | 0.1698 |

![Validation Accuracy](figures/phase_05/accuracy_comparison.png)
![Validation ROC-AUC](figures/phase_05/roc_auc_comparison.png)
![Validation PR-AUC](figures/phase_05/pr_auc_comparison.png)
![Validation F1](figures/phase_05/f1_comparison.png)
![Validation Precision](figures/phase_05/precision_comparison.png)
![Validation Recall](figures/phase_05/recall_comparison.png)

---

## 2. Best Baseline by Criterion

- **Highest Accuracy (`0.8138`), Precision (`0.6456`), & lowest Brier (`0.1367`):** `RandomForest (unweighted, 200 trees)` — closely followed by `LogisticRegression (unweighted)` (`0.8116`, `0.6384`, `0.1379`, only `0.0012` worse Brier with far better generalization!).
- **Strongest default detection / Recall (`0.6181`, `615 / 995` caught) & Balanced Accuracy (`0.7080`):** `LogisticRegression (balanced)` — at the cost of `708` false positives (`20.2%` FPR) and miscalibrated Brier (`0.1839`).
- **Best overall ranking (ROC-AUC `0.7761`, PR-AUC `0.5499`) & F1 (`0.5360`) / MCC (`0.3926`):** `RandomForest (balanced, 200 trees)` — though nearly tied with unweighted RF on ranking (`0.7758` / `0.5486`).
- **Most severe overfitting:** `RandomForest (balanced, 200 trees)` (train–val ROC-AUC gap `+0.1462`, PR-AUC gap `+0.2432`) and `RandomForest (unweighted)` (`+0.1357` / `+0.2365`).
- **Weakest real classifier:** `DecisionTree (depth=8)` (unweighted & balanced lag RF by `~0.033–0.036` ROC-AUC and `~0.049–0.052` PR-AUC with higher CV variance).

## 3. Recommended Candidates for Phase 06 Optimization

1. **Random Forest (`unweighted` & `balanced`) — Primary Ensemble Candidate:** Strongest baseline PR-AUC (`~0.550` vs. `0.528` LogReg), clear headroom to curb `depth=12` overfitting via tuned `max_depth`, `min_samples_leaf`, `max_features`, and `n_estimators`.
2. **Logistic Regression (`unweighted` & `balanced`) — Primary Interpretable & Calibrated Candidate:** Trails RF by only **`0.006` ROC-AUC** (`0.7698` vs. `0.7758`) and **`0.0012` Brier** (`0.1379` vs. `0.1367`) while exhibiting minimal overfitting (`+0.016` gap) and `3×` faster fitting (`0.74s`). Test `alpha` regularization (`1/C`, updating sklearn 1.10 API!), elastic-net/L1 sparsity (given bill collinearity), and `19`-raw vs. `43`-engineered ablation.
3. **Decision Tree — Optional Interpretability Benchmark:** Keep a heavily pruned/cost-complexity-pruned (`ccp_alpha`) Decision Tree as a transparent rule-based comparator rather than primary candidate.
4. **SMOTE / Resampling:** **Defer unless CV shows gains over `class_weight` + validation threshold tuning**, since `class_weight` already raises recall from `34%` to `62%` while preserving ranking (`AUC`).
