# Evaluation & Testing Strategy

> **Status Update (Phase 10 — Final):** Originally authored as the Phase 00 evaluation plan. Final locked validation and untouched test results are recorded in [../reports/phase_07_final_evaluation_report.md](../reports/phase_07_final_evaluation_report.md) and [../reports/phase_10_master_audit_report.md](../reports/phase_10_master_audit_report.md).

---

## 1. Evaluation Principles

- **Positive class:** `1` (`default payment next month`).
- **No fabricated targets:** Do not promise a specific accuracy, F1, or ROC-AUC before experiments run.
- **No test-set peeking:** All model selection, feature-set selection, calibration checks, and operating-threshold selection occur on **training CV + validation set (`4,500` rows)** only.
- **Single untouched test evaluation:** Execute the final selected pipeline **exactly once** on the held-out test set (`4,500` rows) and report results verbatim, even if lower than validation.

## 2. Evaluation Metrics Suite

### Required CodeAlpha Metrics

| Metric | Definition / Role | Why It Matters Here |
| --- | --- | --- |
| **Accuracy** | `(TP + TN) / N` | Baseline familiarity only; **misleading alone** (`77.88%` from always predicting `0`) |
| **Precision** | `TP / (TP + FP)` | Share of flagged high-risk accounts that truly defaulted (controls false alarms) |
| **Recall (Sensitivity / TPR)** | `TP / (TP + FN)` | Share of true defaulters successfully caught (controls missed credit losses) |
| **F1-Score** | `2 * P * R / (P + R)` | Harmonic balance of Precision and Recall at a chosen threshold |
| **ROC-AUC** | Area under TPR vs. FPR curve | Threshold-free ranking/discrimination quality across all operating points |

### Supplemental Engineering & Risk Metrics

| Metric | Purpose |
| --- | --- |
| **Confusion Matrix** (`TN, FP, FN, TP`) | Exact count breakdown of errors for business intuition |
| **Specificity (TNR)** | `TN / (TN + FP)` — share of reliable accounts correctly cleared |
| **Balanced Accuracy** | `(TPR + TNR) / 2` — accounts for 3.52:1 class imbalance |
| **PR-AUC / Average Precision (AP)** | More informative than ROC-AUC on imbalanced positive-class retrieval |
| **Brier Score** | Mean squared probability error $\frac{1}{N}\sum(p_i - y_i)^2$ (lower is better; combines calibration & sharpness) |
| **Calibration Curve (Reliability Diagram)** | Compares predicted probability bins against observed empirical default rates (critical for risk probability communication!) |

## 3. Error Consequences & Threshold Selection

- **False Positive (FP):** Reliable client flagged as elevated risk → potential lost business, unnecessary friction, unfair denial/restriction if misused.
- **False Negative (FN):** Defaulting client missed → unpaid credit loss, collections burden.
- **Why default `0.50` is arbitrary:** With a `22.12%` base default rate, a calibrated model yields fewer predictions above `0.50`, trading Recall for Precision.
- **Threshold protocol (validation set ONLY):**
  - Sweep thresholds `t ∈ [0.05, 0.95]` on validation predicted probabilities.
  - Plot Precision/Recall/F1 and cost-ratio trade-off curves.
  - Report results at **both**:
    1. Standard reference threshold `t = 0.50` (for apples-to-apples comparison).
    2. **Validation-selected operating threshold** `t*` (e.g., maximizing F1 subject to acceptable Precision, or documenting sensitivity under explicit illustrative FP:FN cost ratios such as `1:2` and `1:5` — without pretending those represent a specific bank's real economics).

## 4. Model Selection Criteria (Validation Set)

Models will be compared in a reproducible table (`reports/model_comparison/`), reporting mean ± std across 5-fold training CV **and** validation metrics. Final model selection weighs:

1. **Primary discrimination:** ROC-AUC and PR-AUC / Average Precision (threshold-free).
2. **Probability quality:** Brier score & calibration curve (prefer calibrated or easily calibratable probabilities).
3. **Classification quality at `t*`:** Recall, Precision, F1, Balanced Accuracy.
4. **Interpretability, stability & simplicity:** If two models tie within CV noise (e.g., `±0.005` ROC-AUC), prefer the simpler, better-calibrated, more interpretable model (e.g., Logistic Regression over a complex ensemble).

### Calibration Protocol

1. Measure raw Brier score and 10-bin quantile reliability diagram on validation predictions.
2. Note: Models trained with `class_weight="balanced"` deliberately distort prior odds and **must** be evaluated for miscalibration.
3. If miscalibration is material, evaluate `CalibratedClassifierCV` (`sigmoid`/Platt vs. `isotonic`) **using training CV folds**, comparing validation Brier score & calibration curve before deciding whether to wrap the final estimator.

## 5. Automated Testing Strategy (Pytest)

All planned test modules live under `tests/` and run offline on small synthetic fixtures (plus optional marked integration test when the local CSV exists):

| Test Area | What It Verifies |
| --- | --- |
| **Dataset loading** | CSV loads cleanly, expected row/column counts, SHA-256 verification helper catches tampered files |
| **Schema validation** | Exact required columns, dtypes, rejection of missing/extra/corrupted columns, `X1..X23` → semantic rename mapping |
| **Target encoding** | Target strictly binary `{0, 1}`; no `NaN`; `ID` and 4 demographic columns strictly excluded from `X` |
| **Feature transformations** | Exact hand-calculated outputs for totals, averages, delay counts, lagged payment-to-bill ratio, over-limit counts, zero/negative bill division-by-zero guards, `all_zero_bill_flag`, no `inf`/`NaN` blowups |
| **Preprocessing consistency** | Train-only fitting, `handle_unknown="ignore"` on unseen `PAY_*` codes, identical column width between train/val/test/single-row inference, Pandas 3.x CoW safety |
| **Pipeline training** | Small synthetic dataset completes `fit()` and `predict_proba()` for all 4 model types cleanly |
| **Prediction output & shape** | Correct binary class labels `{0, 1}`, consistent output length, single-row inference works cleanly |
| **Probability range** | `predict_proba` finite, strictly within `[0.0, 1.0]`, rows sum to `1.0 ± 1e-9` |
| **Invalid inputs** | Negative payments, zero/negative `LIMIT_BAL`, out-of-domain `PAY_*`, strings/wrong types raise explicit validation errors |
| **Missing input values** | Defensive imputation handles optional `NaN` inside pipeline; Streamlit input validator rejects incomplete forms with clear messages |
| **Model persistence & loading** | Joblib round-trip preserves predictions bit-for-bit (`np.allclose`) alongside metadata JSON schema check |
| **Reproducibility** | Repeated runs with `RANDOM_STATE = 42` produce identical splits and deterministic estimator outputs |
| **Interface input validation** | Unit tests against `app/components/` validator/payload builder (independent of Streamlit runtime) confirming exact 19-column contract |