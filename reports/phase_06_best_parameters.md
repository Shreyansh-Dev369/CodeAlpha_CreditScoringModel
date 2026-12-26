# Phase 06 — Best Hyperparameters & Complexity Report

All winners selected strictly by **5-fold train-only `StratifiedKFold` mean `PR-AUC` (`average_precision`)**. Final test set never loaded.

| Experiment ID | Search | Best Parameters | Model Complexity | Warnings |
| --- | --- | --- | --- | --- |
| `P06-01-logreg-opt-unweighted` | `GridSearchCV` (11) | `solver='saga', l1_ratio=1.0 (L1), alpha=1.0, class_weight=None, max_iter=3000, tol=0.001` | `101` transformed cols, `254` iters, L2 coef norm `2.451` (down from `2.849` baseline!) | None |
| `P06-02-logreg-opt-balanced` | `GridSearchCV` (11) | `solver='saga', l1_ratio=1.0 (L1), alpha=1.0, class_weight='balanced', max_iter=3000, tol=0.001` | `101` transformed cols, `386` iters, L2 coef norm `2.3813` (down from `2.780`!) | None |
| `P06-03-dtree-opt-unweighted` | `RandomizedSearchCV` (24) | `criterion='entropy', max_depth=8, max_features=0.6, min_samples_leaf=80, min_samples_split=40, ccp_alpha=0.0` | Depth `8`, **`105` leaves** (down from `136`), **`209` nodes** (down from `271`) | None |
| `P06-04-dtree-opt-balanced` | `RandomizedSearchCV` (24) | `criterion='entropy', max_depth=8, max_features=0.6, min_samples_leaf=80, min_samples_split=40, ccp_alpha=0.0` | Depth `8`, **`98` leaves** (down from `145`), **`195` nodes** (down from `289`) | None |
| `P06-05-rf-opt-unweighted` | `RandomizedSearchCV` (18) | `n_estimators=300, criterion='entropy', max_depth=6, max_features=0.4, min_samples_leaf=20, min_samples_split=40, bootstrap=True` | `300` trees, depth `6.0`, **`52.4` avg leaves**, **`31,160` nodes** (`1.08 MB`, down from `5.36 MB`!) | None |
| `P06-06-rf-opt-balanced` | `RandomizedSearchCV` (18) | `n_estimators=300, criterion='entropy', max_depth=6, max_features=0.4, min_samples_leaf=20, min_samples_split=40, bootstrap=True` | `300` trees, depth `6.0`, **`54.3` avg leaves**, **`32,270` nodes** (`1.14 MB`, down from `6.02 MB`!) | None |

## Why These Parameter Choices Make Analytical Sense

1. **L1 sparsity (`l1_ratio=1.0`, `saga`) won both Logistic Regression searches:** Phase 03 found `12` `BILL_AMT*` pairs with Pearson `r >= 0.85`; L1 regularization shrinks redundant coefficients, lowering coefficient norm (`2.85 → 2.45`) and nudging PR-AUC/ROC-AUC upward cleanly — independently agreeing with the `core_33` ablation!
2. **Higher `min_samples_leaf=80` + `max_features=0.6` stabilized Decision Trees:** Rather than aggressive post-pruning (`ccp_alpha=0.0`), larger leaf sizes dramatically cut variance (CV PR-AUC std `±0.0185 → ±0.0064`!) while reducing leaf count from `136` to `105` and boosting validation PR-AUC `+0.0165`.
3. **Shallower Random Forest (`max_depth=6`, `min_samples_leaf=20`, `max_features=0.4`, `300` trees) eliminated severe overfitting:** Cutting depth in half (`12 → 6`) and increasing `min_samples_leaf` (`5 → 20`) reduced total nodes by **`85.7%`** (`217k → 31k`), slashed model size `80%`, collapsed the train–val PR-AUC gap from **`+0.2365` to `+0.0518`**, and raised **every** validation ranking and precision metric. Higher `max_features=0.4` helps each shallow tree reliably find the dominant `PAY_*` and utilization splits.
