"""CodeAlpha Credit Scoring Model — Interactive Educational Streamlit Application.

Launch locally from the repository root:
    streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.app.config import (  # noqa: E402
    APP_SUBTITLE,
    APP_TITLE,
    BILL_AMOUNT_LABELS,
    DATASET_METADATA,
    DEFAULT_INPUT_VALUES,
    DEMO_PRESETS,
    EXPLAINABILITY_VIS_DIR,
    FAIRNESS_DISPARITY_PATH,
    FAIRNESS_METRICS_PATH,
    FAIRNESS_VIS_DIR,
    FEATURE_IMPORTANCE_PATH,
    GROUPED_IMPORTANCE_PATH,
    PAY_AMOUNT_LABELS,
    PAY_STATUS_LABELS,
    PHASE_07_METRICS_PATH,
    PHASE_07_VIS_DIR,
    REPAYMENT_CODE_DESCRIPTIONS,
    SAABAS_VALIDATION_PATH,
)
from src.app.model_loader import (  # noqa: E402
    ModelBundle,
    ModelLoadError,
    get_cached_model_bundle,
)
from src.app.prediction_service import (  # noqa: E402
    PredictionError,
    PredictionResult,
    predict_credit_risk,
)
from src.app.ui_components import (  # noqa: E402
    inject_theme,
    render_disclaimer,
    render_footer,
    render_hero,
    render_local_drivers_figure,
    render_metric_card,
    render_probability_bar_figure,
)
from src.config import (  # noqa: E402
    BILL_AMOUNT_COLUMNS,
    PAY_ALLOWED_CODES,
    PAY_AMOUNT_COLUMNS,
    PAY_STATUS_COLUMNS,
    PRIMARY_FEATURE_COLUMNS,
)

PAGES: tuple[str, ...] = (
    "Overview",
    "Credit Default Prediction",
    "Model Information",
    "Explainability",
    "Responsible AI",
)


@st.cache_data(show_spinner=False)
def _load_json_safe(path_str: str) -> dict[str, Any] | None:
    p = Path(path_str)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


@st.cache_data(show_spinner=False)
def _load_csv_safe(path_str: str) -> pd.DataFrame | None:
    p = Path(path_str)
    if not p.is_file():
        return None
    try:
        return pd.read_csv(p)
    except Exception:
        return None


def _ensure_input_session_defaults() -> None:
    for col, val in DEFAULT_INPUT_VALUES.items():
        key = f"input_{col}"
        if key not in st.session_state:
            st.session_state[key] = float(val) if col not in PAY_STATUS_COLUMNS else int(val)


def _apply_preset_callback() -> None:
    preset_name = st.session_state.get("selected_preset", "Custom Input")
    preset = DEMO_PRESETS.get(preset_name, {})
    for col, val in preset.items():
        key = f"input_{col}"
        st.session_state[key] = float(val) if col not in PAY_STATUS_COLUMNS else int(val)


def _render_overview(bundle: ModelBundle) -> None:
    render_hero(APP_TITLE, APP_SUBTITLE)
    render_disclaimer()

    p07 = _load_json_safe(str(PHASE_07_METRICS_PATH)) or {}
    tm = p07.get("test_metrics_at_frozen_threshold", {})

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card(
            "Selected Model",
            f"v{bundle.model_version}",
            bundle.experiment_id,
        )
    with c2:
        render_metric_card(
            "Frozen Threshold",
            f"{bundle.threshold:.2f}",
            f"Calibration: {bundle.calibration_method}",
        )
    with c3:
        roc_txt = f"{tm['roc_auc']:.4f}" if "roc_auc" in tm else "N/A"
        pr_txt = f"{tm['pr_auc']:.4f}" if "pr_auc" in tm else "N/A"
        render_metric_card("Test ROC-AUC", roc_txt, f"PR-AUC: {pr_txt}")
    with c4:
        f1_txt = f"{tm['f1']:.4f}" if "f1" in tm else "N/A"
        brier_txt = f"{tm['brier_score']:.4f}" if "brier_score" in tm else "N/A"
        render_metric_card(
            f"Test F1 (t*={bundle.threshold:.2f})",
            f1_txt,
            f"Brier: {brier_txt}",
        )

    col_left, col_right = st.columns([1.3, 1.0])
    with col_left:
        st.markdown("#### Project Objective & ML Workflow")
        st.write(
            "This application provides an interactive interface to the frozen Phase 07 "
            "credit-default risk model trained on historical 2005 credit-card account records. "
            "It estimates next-month default probability strictly from financial and repayment "
            "history — excluding identifiers and sensitive demographic attributes."
        )
        st.markdown(
            "- **Phases 01–02:** Architecture, SHA-256 verified UCI acquisition, schema audit.\n"
            "- **Phase 03:** Exploratory data analysis & proxy-correlation investigation.\n"
            "- **Phase 04:** Stratified 70/15/15 split & 24 stateless engineered features.\n"
            "- **Phases 05–06:** Baselines & 5-fold train-only CV hyperparameter optimization.\n"
            "- **Phase 07:** Calibration check, validation F1 threshold freeze, single test run.\n"
            "- **Phase 08:** Saabas/permutation explainability, fairness audit, Model Card."
        )
    with col_right:
        st.markdown("#### Dataset & Model Summary")
        st.markdown(
            f"- **Source:** [{DATASET_METADATA['name']}]({DATASET_METADATA['url']})\n"
            f"- **DOI:** [{DATASET_METADATA['doi_url']}]({DATASET_METADATA['doi_url']})\n"
            f"- **License:** {DATASET_METADATA['license']}\n"
            f"- **Window:** {DATASET_METADATA['period']}\n"
            f"- **Cohort:** {DATASET_METADATA['region']}\n"
            f"- **Primary Features:** `19` raw + `24` engineered = `43` total\n"
            f"- **Excluded from Model:** `ID`, `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`"
        )
        st.info(
            "Use the **Sidebar** to explore **Credit Default Prediction**, **Model Information**, "
            "**Explainability**, and **Responsible AI**."
        )

    st.markdown("#### Key Limitations at a Glance")
    st.markdown(
        "- Historical 2005 single-bank data (NT$) cannot establish suitability "
        "for modern lending.\n"
        "- Even at frozen `t* = 0.29`, substantial false positives and false negatives remain.\n"
        "- Excluding demographics does **not** eliminate proxy disparities (see Responsible AI)."
    )


def _render_prediction_result(result: PredictionResult) -> None:
    st.markdown("---")
    st.markdown("### Prediction Output (Educational Estimate)")

    badge_cls = "cs-badge-high" if result.predicted_class == 1 else "cs-badge-low"
    st.markdown(
        f'<span class="{badge_cls}">{result.risk_label}</span>',
        unsafe_allow_html=True,
    )
    st.write("")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card(
            "Estimated Default Prob.",
            f"{result.probability * 100.0:.2f}%",
            "Continuous model estimate",
        )
    with c2:
        render_metric_card(
            "Predicted Class",
            f"Class {result.predicted_class}",
            "1 = Higher risk · 0 = Lower risk",
        )
    with c3:
        render_metric_card(
            "Frozen Threshold (t*)",
            f"{result.threshold:.2f}",
            f"Calibration: {result.calibration_method}",
        )
    with c4:
        render_metric_card(
            "Model Version",
            f"v{result.model_version}",
            result.experiment_id,
        )

    fig_bar = render_probability_bar_figure(result.probability, result.threshold)
    st.pyplot(fig_bar, width="stretch")
    plt.close(fig_bar)

    if result.warnings:
        with st.expander(f"Input Notices & Range Warnings ({len(result.warnings)})", expanded=True):
            for w in result.warnings:
                st.warning(w)

    st.markdown("#### Computed Financial Summary (Phase 04 Stateless Features)")
    es = result.engineered_summary
    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("Delayed Months", f"{int(es['num_delayed_months'] or 0)} / 6")
    sc2.metric("Severe Delays", f"{int(es['num_severe_delay_months'] or 0)} / 6")
    sc3.metric(
        "Latest Utilization",
        f"{es['utilization_m1'] * 100.0:.1f}%" if es["utilization_m1"] is not None else "Imputed",
    )
    sc4.metric(
        "Pay-to-Bill Ratio",
        f"{es['total_pay_to_bill_ratio'] * 100.0:.1f}%"
        if es["total_pay_to_bill_ratio"] is not None
        else "Imputed",
    )

    if result.base_value is not None and (result.top_risk_increasing or result.top_risk_decreasing):
        st.markdown("#### Local Feature Contributions (Exact Saabas Tree-Path Decomposition)")
        fig_loc = render_local_drivers_figure(
            result.top_risk_increasing,
            result.top_risk_decreasing,
            result.base_value,
            result.probability,
        )
        st.pyplot(fig_loc, width="stretch")
        plt.close(fig_loc)
        st.caption(
            f"Saabas root prior: `{result.base_value:.4f}` · "
            f"Additivity check error: `{(result.additivity_error or 0.0):.2e}`. "
            "Contributions describe associative tree splits for this profile only — "
            "**not** proof of causation or legal adverse-action reason codes."
        )

    with st.expander("How to Interpret This Result & Error Consequences"):
        st.markdown(
            f"- **Probability vs. Class:** `{result.probability * 100.0:.1f}%` is a cohort-level "
            "historical frequency estimate, **not** a certainty about an individual. Because "
            f"`{result.probability:.4f}` is "
            f"{'≥' if result.predicted_class == 1 else '<'} the frozen threshold "
            f"`{result.threshold:.2f}`, the label shown is **{result.risk_label}**.\n"
            "- **False Positives (FP):** Lowering the threshold catches more defaults but flags "
            "more accounts that would have repaid (14.5% FPR on untouched Phase 07 test set).\n"
            "- **False Negatives (FN):** Even at `t* = 0.29`, 44.7% of actual test defaults were "
            "not flagged — sudden shocks and missing income/bureau context limit predictability."
        )


def _render_prediction_page(bundle: ModelBundle) -> None:
    render_hero(
        "Credit Default Prediction",
        "Enter the 19 historical financial & repayment fields (no demographic inputs collected). "
        "Values are validated strictly with zero silent clipping.",
    )
    render_disclaimer()
    _ensure_input_session_defaults()

    st.selectbox(
        "Load a synthetic, non-personal demonstration profile (optional)",
        options=list(DEMO_PRESETS.keys()),
        index=0,
        key="selected_preset",
        on_change=_apply_preset_callback,
        help="Presets are synthetic educational examples, not real customer records.",
    )

    with st.form("credit_scoring_form", border=True):
        # 1. Credit Information
        st.markdown("#### 1. Credit Information")
        st.number_input(
            "Credit Limit — LIMIT_BAL (NT$)",
            step=10_000.0,
            format="%.0f",
            key="input_LIMIT_BAL",
            help="Total credit line granted in New Taiwan Dollars. Observed UCI range: "
            "NT$10,000 to NT$1,000,000. Must be > 0.",
        )

        # 2. Repayment History
        st.markdown("#### 2. Repayment Status History (Sep 2005 → Apr 2005)")
        st.caption(
            "Official UCI codes list `-1` (paid duly) and `1–9` (months delayed). "
            "Extended codes `-2` (no consumption/inactive) and `0` (revolving balance) also "
            "occur in the dataset and are accepted verbatim."
        )
        pay_options = sorted(PAY_ALLOWED_CODES)
        pcols = st.columns(3)
        for idx, col in enumerate(PAY_STATUS_COLUMNS):
            with pcols[idx % 3]:
                st.selectbox(
                    PAY_STATUS_LABELS[col],
                    options=pay_options,
                    format_func=lambda code: REPAYMENT_CODE_DESCRIPTIONS.get(int(code), str(code)),
                    key=f"input_{col}",
                    help="Monthly repayment status code documented in UCI ID 350.",
                )

        # 3. Bill Statement Information
        st.markdown("#### 3. Bill Statement Amounts (NT$, Sep 2005 → Apr 2005)")
        st.caption(
            "Negative bill amounts are permitted because credits/overpayments exist in "
            "~2% of UCI 350 statements."
        )
        bcols = st.columns(3)
        for idx, col in enumerate(BILL_AMOUNT_COLUMNS):
            with bcols[idx % 3]:
                st.number_input(
                    BILL_AMOUNT_LABELS[col],
                    step=1_000.0,
                    format="%.0f",
                    key=f"input_{col}",
                    help="Statement balance in NT$ for that month. May be negative (credit).",
                )

        # 4. Previous Payment Information
        st.markdown("#### 4. Previous Payment Amounts (NT$, Sep 2005 → Apr 2005)")
        st.caption("Must be 0 or greater (negative payments are rejected by validation).")
        acols = st.columns(3)
        for idx, col in enumerate(PAY_AMOUNT_COLUMNS):
            with acols[idx % 3]:
                st.number_input(
                    PAY_AMOUNT_LABELS[col],
                    step=500.0,
                    format="%.0f",
                    key=f"input_{col}",
                    help="Amount paid in NT$ during that month. Must be >= 0.",
                )

        submitted = st.form_submit_button(
            "Estimate Default Risk",
            type="primary",
            width="stretch",
        )

    if submitted:
        raw_inputs = {col: st.session_state[f"input_{col}"] for col in PRIMARY_FEATURE_COLUMNS}
        try:
            result = predict_credit_risk(raw_inputs, bundle, include_local_explanation=True)
            st.session_state["last_prediction"] = result
        except PredictionError as exc:
            st.session_state.pop("last_prediction", None)
            st.error(f"Validation / Inference Error: {exc}")

    last_res = st.session_state.get("last_prediction")
    if isinstance(last_res, PredictionResult):
        _render_prediction_result(last_res)


def _render_model_info_page(bundle: ModelBundle) -> None:
    render_hero(
        "Model Information",
        "Verified architecture, frozen Phase 07 evaluation results, calibration, and threshold.",
    )
    p07 = _load_json_safe(str(PHASE_07_METRICS_PATH))
    meta = bundle.metadata

    c1, c2, c3 = st.columns(3)
    with c1:
        render_metric_card(
            "Estimator",
            "RandomForest",
            f"{bundle.experiment_id} (v{bundle.model_version})",
        )
    with c2:
        render_metric_card(
            "Calibration",
            bundle.calibration_method,
            "Lowest validation ECE (0.0166)",
        )
    with c3:
        render_metric_card(
            "Frozen Threshold",
            f"{bundle.threshold:.2f}",
            "Max validation F1 objective",
        )

    if p07:
        tm = p07["test_metrics_at_frozen_threshold"]
        tr = p07["test_metrics_at_reference_0_50"]
        cis = p07["bootstrap_95_ci_at_frozen_threshold"]
        vm = meta.get("validation_metrics_at_selected_threshold", {})
        st.markdown("#### Final Evaluation Metrics (Untouched Test Set, n = 4,500)")
        rows = []
        for label, key in (
            ("ROC-AUC", "roc_auc"),
            ("PR-AUC (Avg Precision)", "pr_auc"),
            ("F1-Score (Class 1)", "f1"),
            ("Recall (Class 1)", "recall"),
            ("Precision (Class 1)", "precision"),
            ("Balanced Accuracy", "balanced_accuracy"),
            ("Accuracy", "accuracy"),
            ("Specificity (Class 0)", "specificity"),
            ("MCC", "mcc"),
            ("Brier Score", "brier_score"),
        ):
            ci = cis.get(key, {})
            rows.append(
                {
                    "Metric": label,
                    "Validation (t*=0.29)": f"{vm[key]:.4f}" if key in vm else "—",
                    "Untouched Test (t*=0.29)": f"{tm[key]:.4f}",
                    "95% Bootstrap CI": f"[{ci['ci_low']:.4f}, {ci['ci_high']:.4f}]"
                    if ci
                    else "—",
                    "Ref. Test (t=0.50)": f"{tr[key]:.4f}",
                }
            )
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            height=392,
        )
        st.caption(
            f"Test confusion matrix at `t* = 0.29`: `TN = {tm['tn']:,}`, `FP = {tm['fp']:,}`, "
            f"`FN = {tm['fn']:,}`, `TP = {tm['tp']:,}` | "
            f"Test ECE (10 quantile bins): `{p07['test_ece_10_quantile']:.4f}`."
        )

    st.markdown("#### Frozen Hyperparameters & Feature Scope")
    params_display = bundle.config.get("best_params", {})
    st.json(params_display)
    st.write(
        "**Excluded columns (not used in prediction):** `ID`, `default_payment_next_month`, "
        "`SEX`, `EDUCATION`, `MARRIAGE`, `AGE`."
    )

    st.markdown("#### Phase 07 Evaluation Figures")
    fig_cols = st.columns(2)
    for idx, (fname, cap) in enumerate(
        (
            ("final_test_confusion_matrix.png", "Final Test Confusion Matrix (t* = 0.29)"),
            ("final_test_roc_curve.png", "Final Untouched Test ROC Curve"),
        )
    ):
        fpath = PHASE_07_VIS_DIR / fname
        if fpath.is_file():
            with fig_cols[idx]:
                st.image(str(fpath), caption=cap, width="stretch")

    for fname, cap in (
        ("final_test_pr_curve.png", "Final Untouched Test Precision-Recall Curve"),
        ("final_test_calibration_curve.png", "Final Test Calibration & Score Distribution"),
    ):
        fpath = PHASE_07_VIS_DIR / fname
        if fpath.is_file():
            st.image(str(fpath), caption=cap, width="stretch")


def _render_explainability_page() -> None:
    render_hero(
        "Model Explainability",
        "Held-out validation findings from Phase 08 (exact Saabas tree-path decomposition, "
        "permutation importance, and grouped feature families).",
    )
    saabas_meta = _load_json_safe(str(SAABAS_VALIDATION_PATH))
    if saabas_meta:
        c1, c2, c3 = st.columns(3)
        with c1:
            render_metric_card(
                "Evaluation Split",
                "Validation",
                f"n = {saabas_meta['n_samples']:,} (test untouched)",
            )
        with c2:
            render_metric_card(
                "Additivity Error",
                f"{saabas_meta['max_additivity_error']:.2e}",
                "Exact across all 300 trees",
            )
        with c3:
            render_metric_card(
                "Root Prior (Base)",
                f"{saabas_meta['base_value']:.4f}",
                "10-repeat permutation",
            )
        st.info(
            "**SHAP Availability Note:** `shap` is not installed in this environment. "
            "Exact pure-NumPy Saabas tree-path decomposition plus permutation and grouped "
            "permutation importance are used instead. Feature contributions reflect associative "
            "model splits — **not** causal effects."
        )

    fi_df = _load_csv_safe(str(FEATURE_IMPORTANCE_PATH))
    grp_df = _load_csv_safe(str(GROUPED_IMPORTANCE_PATH))

    if grp_df is not None:
        st.markdown("#### Correlated Feature Families (Grouped Permutation Importance)")
        grp_disp = grp_df[
            [
                "feature_group",
                "n_features",
                "pr_auc_drop_mean",
                "pr_auc_drop_std",
                "roc_auc_drop_mean",
                "roc_auc_drop_std",
            ]
        ].rename(
            columns={
                "feature_group": "Family",
                "n_features": "n",
                "pr_auc_drop_mean": "PR-AUC Drop",
                "pr_auc_drop_std": "PR SD",
                "roc_auc_drop_mean": "ROC-AUC Drop",
                "roc_auc_drop_std": "ROC SD",
            }
        )
        st.dataframe(grp_disp, hide_index=True, width="stretch", height=320)

    if fi_df is not None:
        st.markdown("#### Top 15 Individual Features")
        fi_disp = fi_df.head(15)[
            [
                "perm_pr_auc_rank",
                "feature",
                "feature_group",
                "perm_pr_auc_mean",
                "perm_pr_auc_std",
                "perm_roc_auc_mean",
                "mdi_rank",
                "saabas_mean_abs_contrib",
                "saabas_rank",
            ]
        ].rename(
            columns={
                "perm_pr_auc_rank": "PR#",
                "feature": "Feature",
                "feature_group": "Family",
                "perm_pr_auc_mean": "PR Drop",
                "perm_pr_auc_std": "PR SD",
                "perm_roc_auc_mean": "ROC Drop",
                "mdi_rank": "MDI#",
                "saabas_mean_abs_contrib": "Saabas |Δ|",
                "saabas_rank": "Saabas#",
            }
        )
        st.dataframe(fi_disp, hide_index=True, width="stretch", height=565)

    for fname, cap in (
        ("grouped_permutation_importance.png", "Grouped Permutation Importance (8 Families)"),
        ("permutation_importance_pr_auc.png", "Global Permutation Importance (Top 20)"),
        ("global_tree_contributions_summary.png", "Global Saabas Tree-Path Summary (n=1,000)"),
        ("local_explanations_cases.png", "6 Representative Anonymized Validation Cases"),
    ):
        fpath = EXPLAINABILITY_VIS_DIR / fname
        if fpath.is_file():
            st.image(str(fpath), caption=cap, width="stretch")

    last_res = st.session_state.get("last_prediction")
    if isinstance(last_res, PredictionResult) and last_res.base_value is not None:
        st.markdown("#### Current Session Prediction Explanation")
        fig_loc = render_local_drivers_figure(
            last_res.top_risk_increasing,
            last_res.top_risk_decreasing,
            last_res.base_value,
            last_res.probability,
        )
        st.pyplot(fig_loc, width="stretch")
        plt.close(fig_loc)


def _render_responsible_ai_page() -> None:
    render_hero(
        "Responsible AI & Fairness Audit",
        "Independent Phase 08 audit findings on excluded demographic attributes (read-only "
        "evaluation of frozen Phase 07 predictions at t* = 0.29).",
    )
    render_disclaimer()

    disp_df = _load_csv_safe(str(FAIRNESS_DISPARITY_PATH))
    if disp_df is not None:
        st.markdown("#### Powered-Group Disparity Summary (Test vs. Validation)")
        raw_disp = disp_df.loc[disp_df["grouping_type"].isin(["raw", "banded_raw"])].copy()
        disp_view = raw_disp[
            [
                "split",
                "attribute",
                "n_powered_groups",
                "demographic_parity_diff",
                "demographic_parity_ratio",
                "equal_opportunity_diff",
                "fpr_diff",
                "fnr_diff",
                "equalized_odds_max_diff",
                "calibration_gap_range",
            ]
        ].rename(
            columns={
                "split": "Split",
                "attribute": "Attribute",
                "n_powered_groups": "Groups",
                "demographic_parity_diff": "DPD",
                "demographic_parity_ratio": "DPR",
                "equal_opportunity_diff": "EOD",
                "fpr_diff": "FPR Δ",
                "fnr_diff": "FNR Δ",
                "equalized_odds_max_diff": "EOdds",
                "calibration_gap_range": "Calib Δ",
            }
        )
        st.dataframe(disp_view, hide_index=True, width="stretch", height=320)
        st.caption(
            "Small-sample or absent groups (`n < 100` or `pos/neg < 20`) are excluded from "
            "max-min spans to avoid unstable estimates. The `0.80` DP ratio line is shown "
            "for context only — **not** as a legal compliance threshold."
        )

    met_df = _load_csv_safe(str(FAIRNESS_METRICS_PATH))
    if met_df is not None:
        with st.expander("View Complete Group-Level Test Metrics (incl. Small/Absent Codes)"):
            st.dataframe(
                met_df.loc[met_df["split"] == "test"][
                    [
                        "attribute",
                        "group",
                        "n",
                        "n_pos",
                        "small_sample_flag",
                        "default_prevalence",
                        "predicted_default_rate",
                        "calibration_gap",
                        "recall_tpr",
                        "fpr",
                        "fnr",
                        "precision",
                    ]
                ],
                hide_index=True,
                width="stretch",
            )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Appropriate Uses")
        st.markdown(
            "- Educational study of credit-risk ML workflows.\n"
            "- Portfolio demonstrations of leakage-safe pipelines & fairness audits.\n"
            "- Classroom discussion of proxy bias and threshold trade-offs."
        )
    with col_b:
        st.markdown("#### Prohibited Uses")
        st.markdown(
            "- Approving, rejecting, or pricing real loans or credit cards.\n"
            "- Automated adverse-action reason codes or bureau scoring.\n"
            "- Deploying to modern/non-Taiwan cohorts without full redevelopment & review."
        )

    st.markdown("#### Proxy Discrimination & Human Oversight")
    st.markdown(
        "- **Fairness through unawareness fails:** Even with `EDUCATION` excluded, High School "
        "clients experienced higher flagging rates and FPR (`18.3%` vs. `12.1%` Graduate, "
        "`DPR = 0.72` Test / `0.67` Val) due to correlated financial variables (`LIMIT_BAL`, "
        "`PAY_*`).\n"
        "- **No single metric guarantees fairness:** When base rates differ across groups, "
        "demographic parity, equalized odds, and calibration conflict mathematically.\n"
        "- **Human review mandatory:** Real-world lending requires representative contemporary "
        "data, institution-specific loss modeling, legal compliance, appeals, and monitoring."
    )

    for fname, cap in (
        ("fairness_disparity_summary.png", "Fairness Disparity Summary (Test vs. Validation)"),
        ("predicted_default_rate_by_group.png", "Observed vs. Predicted Default Rates (Test)"),
        ("fpr_by_group.png", "False Positive Rate by Group (Test, 95% Wilson CI)"),
        ("recall_by_group.png", "Recall / TPR by Group (Test, 95% Wilson CI)"),
    ):
        fpath = FAIRNESS_VIS_DIR / fname
        if fpath.is_file():
            st.image(str(fpath), caption=cap, width="stretch")


def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()

    with st.sidebar:
        st.markdown(f"### {APP_TITLE}")
        st.caption("Educational Demo · UCI ID 350")
        page = st.radio("Navigation", options=PAGES, index=0)
        st.markdown("---")
        st.caption(
            "Model: `P06-05-rf-opt-unweighted`\n\n"
            "Threshold: `0.29` (frozen)\n\n"
            "Calibration: `none_raw`\n\n"
            "Data privacy: No DB, no auth, no input storage."
        )

    try:
        bundle = get_cached_model_bundle()
    except ModelLoadError as exc:
        render_hero(APP_TITLE, APP_SUBTITLE)
        st.error(f"Model unavailable: {exc}")
        render_footer()
        return

    if page == "Overview":
        _render_overview(bundle)
    elif page == "Credit Default Prediction":
        _render_prediction_page(bundle)
    elif page == "Model Information":
        _render_model_info_page(bundle)
    elif page == "Explainability":
        _render_explainability_page()
    elif page == "Responsible AI":
        _render_responsible_ai_page()

    render_footer()


if __name__ == "__main__":
    main()
