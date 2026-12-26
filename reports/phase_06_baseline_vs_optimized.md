# Phase 06 — Baseline vs. Optimized Comparison

Reference split: Validation (`n = 4,500`, `995` defaults = `22.1111%`), fixed `threshold = 0.50`. Source: [phase_06_baseline_vs_optimized.csv](model_comparison/phase_06_baseline_vs_optimized.csv). Phase 05 artifacts preserved unchanged.

| Model | Version | Precision | Recall | F1 | ROC-AUC | PR-AUC | Bal. Acc | Brier | ROC-AUC Gap | PR-AUC Gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LogReg (unweighted)` | Baseline (`P05-03`) | 0.6384 | 0.3407 | 0.4443 | 0.7698 | 0.5277 | 0.6430 | 0.1379 | +0.0161 | +0.0345 |
| `LogReg (unweighted)` | **Optimized (`P06-01`)** | **0.6418** | **0.3457** | **0.4494** | **0.7704** | **0.5302** | **0.6455** | **0.1377** | **+0.0155** | **+0.0318** |
| `LogReg (balanced)` | Baseline (`P05-04`) | **0.4649** | **0.6181** | **0.5306** | 0.7715 | 0.5227 | **0.7080** | 0.1839 | +0.0157 | +0.0340 |
| `LogReg (balanced)` | Optimized (`P06-02`) | 0.4644 | 0.6171 | 0.5300 | **0.7719** | **0.5245** | 0.7075 | **0.1837** | **+0.0151** | **+0.0324** |
| `DTree (unweighted)` | Baseline (`P05-05`) | 0.6152 | 0.3407 | 0.4386 | 0.7431 | 0.4961 | 0.6401 | 0.1445 | +0.0695 | +0.1183 |
| `DTree (unweighted)` | **Optimized (`P06-03`)** | **0.6369** | **0.3508** | **0.4524** | **0.7583** | **0.5126** | **0.6470** | **0.1418** | **+0.0516** | **+0.0800** |
| `DTree (balanced)` | Baseline (`P05-06`) | **0.4286** | 0.6000 | **0.5000** | 0.7402 | 0.5010 | 0.6864 | 0.1928 | +0.0824 | +0.0914 |
| `DTree (balanced)` | Optimized (`P06-04`) | 0.4154 | **0.6271** | 0.4998 | **0.7509** | **0.5102** | **0.6883** | **0.1904** | **+0.0587** | **+0.0768** |
| `RF (unweighted)` | Baseline (`P05-07`) | 0.6456 | 0.3497 | 0.4537 | 0.7758 | 0.5486 | 0.6476 | 0.1367 | +0.1357 | +0.2365 |
| `RF (unweighted)` | **Optimized (`P06-05`)** | **0.6629** | **0.3518** | **0.4596** | **0.7794** | **0.5577** | **0.6505** | **0.1358** | **+0.0323** | **+0.0518** |
| `RF (balanced)` | Baseline (`P05-08`) | **0.4962** | 0.5829 | **0.5360** | 0.7761 | 0.5499 | **0.7074** | **0.1698** | +0.1462 | +0.2432 |
| `RF (balanced)` | Optimized (`P06-06`) | 0.4695 | **0.6040** | 0.5284 | **0.7794** | **0.5573** | 0.7051 | 0.1799 | **+0.0337** | **+0.0512** |

![Baseline vs Optimized F1](figures/phase_06/f1_baseline_vs_optimized.png)
![Baseline vs Optimized Recall](figures/phase_06/recall_baseline_vs_optimized.png)
![Baseline vs Optimized Precision](figures/phase_06/precision_baseline_vs_optimized.png)
![ROC-AUC Comparison](figures/phase_06/roc_auc_comparison.png)
![PR-AUC Comparison](figures/phase_06/pr_auc_comparison.png)

## Honest Trade-Off Summary

- **Every single model family improved on both threshold-free ranking metrics (`ROC-AUC`, `PR-AUC`) and tightened generalization gaps.**
- Note truthfully: on `RF (balanced)` at the fixed `t = 0.50` cutoff, **F1 dipped `-0.0076`** (`0.5360 → 0.5284`) and **Brier rose `+0.0101`** (`0.1698 → 0.1799`), because shallower balanced trees output slightly broader probabilities around `0.50` — even though CV & Val ranking (`PR-AUC +0.0074`, `ROC-AUC +0.0033`) and overfitting (`+0.243 → +0.051` gap!) improved substantially.
- Similarly, `LogReg (balanced)` moved minimally (`Δ PR-AUC +0.0018`, `Δ F1 -0.0006`) because the Phase 05 baseline `alpha=1.0` was already near the optimum.
- Note that differences of `~0.001`–`0.004` fall well within 5-fold CV standard deviation (`±0.008`–`0.013`); avoid over-claiming statistical superiority between close configurations.
