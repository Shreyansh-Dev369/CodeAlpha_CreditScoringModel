# Phase 06 — Provisional Model Recommendation (Not Final Approval)

**Status:** Provisional candidates recommended for **Phase 07** (probability calibration, cost-sensitive/F1 threshold tuning on validation, explainability, fairness auditing, and — only after locking the winner — **single untouched final test evaluation**). **No final production model is selected here.**

---

## 1. Leading Candidate: `P06-05-rf-opt-unweighted` (Regularized Random Forest)

- **Why:** Strongest overall validation performance across ranking & probability quality:
  - Validation **PR-AUC `0.5577`** (highest; `+0.0275` over LogReg, `+0.0451` over DTree).
  - Validation **ROC-AUC `0.7794`** (tied highest; `CV 0.7870 ± 0.0099`).
  - Validation **Precision `0.6629`** and **Brier `0.1358`** (lowest error, mean `p = 0.2201` vs. true `0.2211`!).
  - Compact & well-regularized: `31,160` nodes (`1.08 MB`, `80%` smaller than baseline RF) with tight generalization (`+0.0323` ROC-AUC gap, `+0.0518` PR-AUC gap).
- **Phase 07 enhancement to test on validation/CV only:** Pair `P06-05`'s regularized hyperparameters with **`core_33`** (which scored highest in our feature-set ablation!) and evaluate **validation threshold tuning** (`t*`) rather than relying on `class_weight='balanced'` + `t=0.50`.

## 2. Secondary Candidate: `P06-01-logreg-opt-unweighted` (L1 Sparse Logistic Regression)

- **Why:** Best **interpretability, calibration alignment, simplicity, and inference footprint (`4.4 KB`)**.
  - Trails RF by only **`0.0090` ROC-AUC** (`0.7704` vs. `0.7794`) and **`0.0019` Brier** (`0.1377` vs. `0.1358`), with the tightest generalization gap of all models (`+0.0155` ROC-AUC, `+0.0318` PR-AUC).
  - Provides exact, transparent standardized log-odds coefficients for stakeholder explanation and behavioral sanity checks.

## 3. Keep as Optional Benchmark: `P06-03-dtree-opt-unweighted`

- Solidly improved (`PR-AUC 0.4961 → 0.5126`, CV std `±0.0064`), useful as an interpretable rule-based comparison benchmark, though clearly trailing RF (`-0.0451` PR-AUC) and LogReg (`-0.0176` PR-AUC).

## 4. Why Unweighted + Threshold Tuning Is Preferred Over `class_weight='balanced'`

Unweighted and balanced versions of both RF (`0.7794` vs `0.7794` AUC; `0.5577` vs `0.5573` PR-AUC) and LogReg (`0.7704` vs `0.7719` AUC) achieve virtually **identical ranking quality**, while `balanced` destroys probability calibration (`Brier +0.044` to `+0.046`, mean `p ≈ 0.42–0.43` vs `0.2211`!). In credit-risk applications where probabilities are displayed to users, **keeping unweighted calibrated probabilities and adjusting the decision threshold `t*` on validation** preserves both meaningful risk probabilities AND high recall.
