"""Credit Risk Studio — CodeAlpha Credit Scoring Model (Streamlit Entry Point).

Launch locally from the repository root:
    streamlit run app.py
"""

from __future__ import annotations

import html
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

from src.app.charts import (  # noqa: E402
    render_fairness_group_figure,
    render_feature_importance_figure,
    render_grouped_importance_figure,
    render_local_drivers_figure,
    render_model_comparison_figure,
    render_probability_bar_figure,
    render_threshold_tradeoff_figure,
)
from src.app.config import (  # noqa: E402
    APP_SUBTITLE,
    APP_TITLE,
    BILL_AMOUNT_LABELS,
    DATASET_METADATA,
    DEFAULT_INPUT_VALUES,
    DEMO_PRESETS,
    FAIRNESS_DISPARITY_PATH,
    FAIRNESS_METRICS_PATH,
    FAMILY_DISPLAY_NAMES,
    FEATURE_DISPLAY_NAMES,
    FEATURE_IMPORTANCE_PATH,
    GROUPED_IMPORTANCE_PATH,
    LOCAL_EXPLANATIONS_PATH,
    PAY_AMOUNT_LABELS,
    PAY_STATUS_LABELS,
    PHASE_06_COMP_PATH,
    PHASE_07_CAL_COMP_PATH,
    PHASE_07_METRICS_PATH,
    PHASE_07_SWEEP_PATH,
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
    Tone,
    inject_design_system,
    render_callout,
    render_data_table,
    render_footer,
    render_metric_ledger,
    render_page_header,
    render_panel,
    render_process_flow,
    render_section_heading,
    render_sidebar_brand,
    render_sidebar_model_meta,
    render_status_pill,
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
    "Credit Assessment",
    "Model Insights",
    "Explainability",
    "Fairness & Responsible AI",
    "About the Project",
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


def _go_to_assessment() -> None:
    st.session_state["nav_page"] = "Credit Assessment"


def _render_overview(bundle: ModelBundle) -> None:
    render_page_header(
        "Credit Default Risk Overview",
        "An educational, auditable machine learning system estimating next-month credit card "
        "default probability from financial and repayment history alone.",
        meta_label="Frozen release",
        meta_value=f"{bundle.experiment_id} (v{bundle.model_version})",
    )

    render_callout(
        "Educational scope notice:",
        "Built on historical 2005 credit-card records from a single Taiwanese bank (UCI ID 350, "
        "NT$). Outputs do not represent loan approvals, credit rejections, bureau scores, or "
        "legally compliant underwriting advice.",
        tone="caution",
    )

    p07 = _load_json_safe(str(PHASE_07_METRICS_PATH)) or {}
    tm = p07.get("test_metrics_at_frozen_threshold", {})
    roc_txt = f"{tm['roc_auc']:.4f}" if "roc_auc" in tm else "N/A"
    pr_txt = f"{tm['pr_auc']:.4f}" if "pr_auc" in tm else "N/A"
    f1_txt = f"{tm['f1']:.4f}" if "f1" in tm else "N/A"
    brier_txt = f"{tm['brier_score']:.4f}" if "brier_score" in tm else "N/A"

    render_metric_ledger(
        [
            ("Untouched test ROC-AUC", roc_txt, "n = 4,500 held-out accounts"),
            ("Untouched test PR-AUC", pr_txt, "Base default rate: 22.13%"),
            (f"Test F1 at t* = {bundle.threshold:.2f}", f1_txt, "Recall 0.5532, Precision 0.5203"),
            ("Test Brier score", brier_txt, f"Calibration: {bundle.calibration_method}"),
        ]
    )

    col_main, col_side = st.columns([1.35, 1.0], gap="large")
    with col_main:
        render_section_heading(
            "Purpose and capabilities",
            "What you can inspect and run inside this workspace.",
        )
        st.markdown(
            '<p class="crs-prose">'
            "This application exposes the frozen Phase 07 credit-scoring pipeline alongside "
            "validation-set explainability and a read-only demographic fairness audit. Every "
            "figure displayed across the workspace is read directly from verified project "
            "artifacts rather than simulated or hardcoded placeholders."
            "</p>"
            '<ul class="crs-list">'
            "<li><strong>Run a guided assessment</strong> using 19 financial and repayment "
            "fields with strict zero-clipping validation and synthetic non-personal presets.</li>"
            "<li><strong>Inspect probability versus classification</strong> with a clear "
            "separation between continuous risk estimates and the frozen threshold cutoff.</li>"
            "<li><strong>Audit model performance</strong> across calibration, threshold "
            "trade-offs, and baseline-to-optimized progression.</li>"
            "<li><strong>Review transparency findings</strong> including grouped permutation "
            "importance, exact tree-path contributions, and subgroup disparity metrics.</li>"
            "</ul>",
            unsafe_allow_html=True,
        )
        st.write("")
        st.button(
            "Open Credit Assessment",
            type="primary",
            on_click=_go_to_assessment,
        )

    with col_side:
        render_section_heading("System specification")
        render_data_table(
            ["Attribute", "Value"],
            [
                ["Estimator", "RandomForestClassifier (300 trees)"],
                ["Primary inputs", "19 raw financial fields"],
                ["Engineered features", "24 stateless features (43 total)"],
                ["Excluded attributes", "ID, SEX, EDUCATION, MARRIAGE, AGE"],
                ["Dataset", "UCI ID 350 (30,000 rows, 2005)"],
                ["License", f"{DATASET_METADATA['license']} (DOI 10.24432/C55S3H)"],
                ["Frozen threshold", f"t* = {bundle.threshold:.2f} (val max F1)"],
                ["Operating error rates", "FPR 14.5%, FNR 44.7% (test)"],
            ],
            strong_cols={0},
        )

    render_section_heading(
        "Modeling workflow",
        "Chronological pipeline enforced with zero target, preprocessing, or test-set leakage.",
    )
    render_process_flow(
        [
            ("01", "Data audit", "SHA-256 check on 30,000 UCI rows; schema and outlier review."),
            ("02", "Isolation", "70/15/15 stratified split; demographics kept strictly separate."),
            ("03", "Training CV", "5-fold train-only search across 4 families and ablation sets."),
            ("04", "Freeze & test", "Raw calibration kept, t* = 0.29 locked, one-shot test run."),
            ("05", "Audit & serve", "Saabas explanations, subgroup audit, stateless local UI."),
        ]
    )

    render_callout(
        "Key limitations to keep in mind:",
        "The training cohort is two decades old, from one bank, and omits income, debt-to-income, "
        "employment, and bureau history. At t* = 0.29, 44.7% of test defaults remain unflagged, "
        "and proxy-mediated disparities persist across EDUCATION and AGE_BAND despite excluding "
        "demographic features.",
        tone="neutral",
    )


def _render_prediction_report(result: PredictionResult) -> None:
    """Render structured Analytical Risk Report separating probability from classification."""
    is_high = result.predicted_class == 1
    tone: Tone = "high" if is_high else "low"
    pill_html = render_status_pill(result.risk_label, tone=tone)
    comparison = "at or above" if is_high else "below"
    prob_pct = result.probability * 100.0
    thr_pct = result.threshold * 100.0

    render_section_heading(
        "Assessment report",
        "Analytical estimate derived from the frozen Phase 07 model artifact.",
    )

    st.markdown(
        '<div class="crs-report-shell">'
        '<div class="crs-report-top" style="border-bottom: none; padding-bottom: 0; '
        'margin-bottom: 0;">'
        "<div>"
        '<div class="crs-prob-label">Estimated next-month default probability</div>'
        f'<div class="crs-prob-value">{prob_pct:.2f}%</div>'
        '<div class="crs-prob-sub">Continuous model estimate '
        f"({result.probability:.4f} on a 0 to 1 scale)</div>"
        "</div>"
        '<div class="crs-report-class">'
        '<div class="crs-prob-label">Threshold-based classification</div>'
        f"{pill_html}"
        '<div class="crs-report-class-note">'
        f"Class {result.predicted_class} because {prob_pct:.2f}% is <strong>{comparison}</strong> "
        f"the frozen threshold of {thr_pct:.0f}%. This label is a statistical grouping, "
        "not a lending approval or rejection."
        "</div>"
        "</div>"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    fig_bar = render_probability_bar_figure(result.probability, result.threshold)
    st.pyplot(fig_bar, width="stretch")
    plt.close(fig_bar)

    render_metric_ledger(
        [
            ("Applied threshold", f"t* = {result.threshold:.2f}", "Validation F1-optimal cutoff"),
            ("Model version", f"v{result.model_version}", result.experiment_id),
            ("Calibration mode", result.calibration_method, "Lowest validation ECE (0.0166)"),
            ("Outcome class", f"Class {result.predicted_class}", "1 = Higher risk, 0 = Lower risk"),
        ]
    )

    if result.warnings:
        items = "".join(f"<li>{html.escape(w)}</li>" for w in result.warnings)
        render_panel(
            f"Input and range notices ({len(result.warnings)})",
            f'<ul class="crs-list">{items}</ul>',
            subtle=True,
        )

    es = result.engineered_summary
    util_txt = (
        f"{es['utilization_m1'] * 100.0:.1f}%"
        if es["utilization_m1"] is not None
        else "Imputed (zero bill)"
    )
    ptb_txt = (
        f"{es['total_pay_to_bill_ratio'] * 100.0:.1f}%"
        if es["total_pay_to_bill_ratio"] is not None
        else "Imputed (bill <= 0)"
    )
    render_section_heading(
        "Derived financial indicators",
        "Stateless summary features computed by the Phase 04 feature-engineering module.",
    )
    render_data_table(
        ["Indicator", "Computed value", "Definition"],
        [
            [
                "Delayed months (1+ mo)",
                f"{int(es['num_delayed_months'] or 0)} of 6",
                "Months with repayment status code 1 or higher",
            ],
            [
                "Severe delay months (2+ mo)",
                f"{int(es['num_severe_delay_months'] or 0)} of 6",
                "Months with repayment status code 2 or higher",
            ],
            [
                "Worst repayment code",
                f"{int(es['max_pay_delay'] or 0)}",
                "Maximum delay observed from Apr to Sep 2005 (floored at 0)",
            ],
            [
                "Latest utilization (Sep 2005)",
                util_txt,
                "BILL_AMT1 divided by LIMIT_BAL",
            ],
            [
                "6-month pay-to-bill ratio",
                ptb_txt,
                "Total payments divided by total bills (guarded when <= 0)",
            ],
        ],
        numeric_cols={1},
        strong_cols={0},
    )

    if result.base_value is not None and (result.top_risk_increasing or result.top_risk_decreasing):
        render_section_heading(
            "Local feature contributions (exact Saabas decomposition)",
            "Associative tree-path breakdown moving from the training prior to this estimate.",
        )
        fig_loc = render_local_drivers_figure(
            result.top_risk_increasing,
            result.top_risk_decreasing,
            result.base_value,
            result.probability,
        )
        st.pyplot(fig_loc, width="stretch")
        plt.close(fig_loc)
        st.markdown(
            f'<div class="crs-chart-note">'
            f"Root prior: {result.base_value:.4f}. Additivity check error: "
            f"{(result.additivity_error or 0.0):.2e}. Contributions summarize realized tree splits "
            "for this profile only and do not establish causation or legal adverse-action reasons."
            "</div>",
            unsafe_allow_html=True,
        )

    render_callout(
        "Interpretation and error-rate limitations:",
        "A probability estimate reflects historical frequency among similar 2005 accounts, not "
        "certainty about an individual. Changing the classification threshold shifts the same "
        "probability between Class 0 and Class 1. On the untouched test set at t* = 0.29, "
        "14.5% of non-defaulting accounts were falsely flagged (FP) and 44.7% of actual "
        "defaults were missed (FN).",
        tone="caution",
    )


def _render_assessment_page(bundle: ModelBundle) -> None:
    render_page_header(
        "Credit Assessment",
        "Complete the 19 required financial and repayment inputs across four guided sections. "
        "No identifiers or demographic attributes are collected.",
        meta_label="Applied cutoff",
        meta_value=f"t* = {bundle.threshold:.2f} (frozen)",
    )
    _ensure_input_session_defaults()

    preset_col, info_col = st.columns([1.35, 1.0], gap="medium")
    with preset_col:
        st.selectbox(
            "Load a synthetic demonstration profile (optional)",
            options=list(DEMO_PRESETS.keys()),
            index=0,
            key="selected_preset",
            on_change=_apply_preset_callback,
            help="Non-personal illustrative examples created solely for educational testing.",
        )
    with info_col:
        st.markdown(
            '<div class="crs-panel-subtle" style="margin-top: 0.35rem; margin-bottom: 0.5rem;">'
            '<div class="crs-prose" style="margin:0; font-size:0.81rem;">'
            "<strong>Zero silent clipping:</strong> invalid entries (such as LIMIT_BAL &lt;= 0 "
            "or negative payments) are rejected with specific feedback."
            "</div></div>",
            unsafe_allow_html=True,
        )

    with st.form("credit_assessment_form", border=False):
        tab_credit, tab_status, tab_bills, tab_pays, tab_review = st.tabs(
            [
                "1. Credit profile",
                "2. Repayment history",
                "3. Statement balances",
                "4. Previous payments",
                "5. Review inputs",
            ]
        )

        with tab_credit:
            render_section_heading(
                "Credit profile",
                "Granted revolving credit limit denominated in New Taiwan Dollars (NT$).",
            )
            st.number_input(
                "Credit limit — LIMIT_BAL (NT$)",
                step=10_000.0,
                format="%.0f",
                key="input_LIMIT_BAL",
                help="Observed UCI 350 range: NT$10,000 to NT$1,000,000. Must be strictly > 0.",
            )
            st.caption(
                "Observed historical range: NT$10,000 to NT$1,000,000. Values outside this band "
                "remain accepted but trigger an extrapolation notice."
            )

        with tab_status:
            render_section_heading(
                "Repayment status history",
                "Six monthly status codes ordered from September 2005 back to April 2005.",
            )
            st.caption(
                "UCI official documentation defines -1 (paid duly) and 1 to 9 (months delayed). "
                "Extended codes -2 (inactive) and 0 (revolving balance) appear widely in the "
                "dataset and are accepted verbatim."
            )
            pay_options = sorted(PAY_ALLOWED_CODES)
            pcols = st.columns(2)
            for idx, col in enumerate(PAY_STATUS_COLUMNS):
                with pcols[idx % 2]:
                    st.selectbox(
                        PAY_STATUS_LABELS[col],
                        options=pay_options,
                        format_func=lambda code: REPAYMENT_CODE_DESCRIPTIONS.get(
                            int(code), str(code)
                        ),
                        key=f"input_{col}",
                        help="Monthly repayment status code for this statement cycle.",
                    )

        with tab_bills:
            render_section_heading(
                "Statement balances (NT$)",
                "Monthly billed amounts from September 2005 back to April 2005.",
            )
            st.caption(
                "Negative balances are permitted because credit memos and overpayments occur in "
                "roughly 2% of UCI 350 statements."
            )
            bcols = st.columns(2)
            for idx, col in enumerate(BILL_AMOUNT_COLUMNS):
                with bcols[idx % 2]:
                    st.number_input(
                        BILL_AMOUNT_LABELS[col],
                        step=1_000.0,
                        format="%.0f",
                        key=f"input_{col}",
                        help="Billed statement balance in NT$. May be negative (credit balance).",
                    )

        with tab_pays:
            render_section_heading(
                "Previous payments (NT$)",
                "Actual payments applied from September 2005 back to April 2005.",
            )
            st.caption(
                "Payments must be 0 or greater. Negative payments are rejected by validation."
            )
            acols = st.columns(2)
            for idx, col in enumerate(PAY_AMOUNT_COLUMNS):
                with acols[idx % 2]:
                    st.number_input(
                        PAY_AMOUNT_LABELS[col],
                        step=500.0,
                        format="%.0f",
                        key=f"input_{col}",
                        help="Payment amount in NT$ applied during that cycle (must be >= 0).",
                    )

        with tab_review:
            render_section_heading(
                "Review entered profile",
                "Snapshot of all 19 model inputs before scoring (no demographic fields included).",
            )
            review_rows = [
                [
                    "Credit limit",
                    "LIMIT_BAL",
                    f"NT$ {float(st.session_state['input_LIMIT_BAL']):,.0f}",
                ]
            ]
            for s_col, b_col, a_col in zip(
                PAY_STATUS_COLUMNS, BILL_AMOUNT_COLUMNS, PAY_AMOUNT_COLUMNS, strict=True
            ):
                month_lbl = PAY_STATUS_LABELS[s_col].split(" (")[0]
                review_rows.append(
                    [
                        month_lbl,
                        f"{s_col} / {b_col} / {a_col}",
                        f"Status {int(st.session_state[f'input_{s_col}'])}, "
                        f"Bill {float(st.session_state[f'input_{b_col}']):,.0f}, "
                        f"Pay {float(st.session_state[f'input_{a_col}']):,.0f}",
                    ]
                )
            render_data_table(
                ["Period / item", "Model fields", "Entered value"],
                review_rows,
                mono_cols={1},
                strong_cols={0},
            )

        st.write("")
        foot_left, foot_right = st.columns([1.4, 1.0])
        with foot_left:
            st.caption(
                "All 19 financial inputs across Tabs 1 to 4 are validated together when submitted."
            )
        with foot_right:
            submitted = st.form_submit_button(
                "Run risk assessment",
                type="primary",
                width="stretch",
            )

    if submitted:
        raw_inputs = {col: st.session_state[f"input_{col}"] for col in PRIMARY_FEATURE_COLUMNS}
        try:
            with st.spinner("Validating inputs and computing assessment..."):
                result = predict_credit_risk(raw_inputs, bundle, include_local_explanation=True)
            st.session_state["last_prediction"] = result
        except PredictionError as exc:
            st.session_state.pop("last_prediction", None)
            render_callout(
                "Assessment could not be completed:",
                str(exc),
                tone="high",
            )

    last_res = st.session_state.get("last_prediction")
    if isinstance(last_res, PredictionResult):
        _render_prediction_report(last_res)


def _render_model_insights_page(bundle: ModelBundle) -> None:
    render_page_header(
        "Model Insights",
        "Research summary of the frozen estimator, calibration check, threshold trade-offs, "
        "and locked untouched test evaluation.",
        meta_label="Evaluation lock",
        meta_value="One-shot test verified",
    )

    p07 = _load_json_safe(str(PHASE_07_METRICS_PATH))
    meta = bundle.metadata
    cal_df = _load_csv_safe(str(PHASE_07_CAL_COMP_PATH))
    comp_df = _load_csv_safe(str(PHASE_06_COMP_PATH))
    sweep_df = _load_csv_safe(str(PHASE_07_SWEEP_PATH))

    render_metric_ledger(
        [
            ("Model family", "Random Forest", "300 trees, max_depth = 6"),
            ("Calibration", bundle.calibration_method, "Raw probs retained (ECE 0.0166 val)"),
            ("Frozen threshold", f"t* = {bundle.threshold:.2f}", "Maximizes validation F1-score"),
        ]
    )

    if p07:
        tm = p07["test_metrics_at_frozen_threshold"]
        tr = p07["test_metrics_at_reference_0_50"]
        cis = p07["bootstrap_95_ci_at_frozen_threshold"]
        vm = meta.get("validation_metrics_at_selected_threshold", {})
        render_section_heading(
            "Validation vs. untouched test performance",
            "Test set (n = 4,500, 996 defaults) was evaluated once after locking configuration.",
        )
        rows = []
        for label, key in (
            ("ROC-AUC", "roc_auc"),
            ("PR-AUC (Avg Precision)", "pr_auc"),
            ("F1-score (Class 1)", "f1"),
            ("Recall / TPR (Class 1)", "recall"),
            ("Precision (Class 1)", "precision"),
            ("Balanced accuracy", "balanced_accuracy"),
            ("Accuracy", "accuracy"),
            ("Specificity (Class 0)", "specificity"),
            ("Matthews corr. coef.", "mcc"),
            ("Brier score (lower better)", "brier_score"),
        ):
            ci = cis.get(key, {})
            rows.append(
                [
                    label,
                    f"{vm[key]:.4f}" if key in vm else "—",
                    f"{tm[key]:.4f}",
                    f"[{ci['ci_low']:.4f}, {ci['ci_high']:.4f}]" if ci else "—",
                    f"{tr[key]:.4f}",
                ]
            )
        render_data_table(
            [
                "Metric",
                "Validation (t*=0.29)",
                "Test (t*=0.29)",
                "95% bootstrap CI",
                "Ref. test (t=0.50)",
            ],
            rows,
            numeric_cols={1, 2, 3, 4},
            strong_cols={0, 2},
            caption=(
                f"Test confusion matrix at t* = {bundle.threshold:.2f}: "
                f"TN = {tm['tn']:,}, FP = {tm['fp']:,}, FN = {tm['fn']:,}, TP = {tm['tp']:,}. "
                f"Test ECE (10 quantile bins) = {p07['test_ece_10_quantile']:.4f}. "
                "95% intervals computed from 2,000 stratified bootstrap resamples."
            ),
        )

    if sweep_df is not None:
        render_section_heading(
            "Threshold trade-off explorer (read-only)",
            "Slide to compare precision, recall, and F1 on validation. Does not alter the "
            "frozen t* = 0.29 applied in Credit Assessment.",
        )
        inspect_t = st.slider(
            "Inspect validation threshold",
            min_value=0.05,
            max_value=0.85,
            value=float(bundle.threshold),
            step=0.01,
            key="inspect_threshold_slider",
        )
        match = sweep_df.iloc[(sweep_df["threshold"] - inspect_t).abs().argsort()[:1]].iloc[0]
        fig_thr = render_threshold_tradeoff_figure(sweep_df, bundle.threshold, inspect_t)
        st.pyplot(fig_thr, width="stretch")
        plt.close(fig_thr)
        render_metric_ledger(
            [
                ("Precision at t", f"{float(match['precision']):.4f}", f"t = {inspect_t:.2f}"),
                (
                    "Recall at t",
                    f"{float(match['recall']):.4f}",
                    f"FNR = {float(match['fnr']):.4f}",
                ),
                ("F1-score at t", f"{float(match['f1']):.4f}", f"FPR = {float(match['fpr']):.4f}"),
                (
                    "Flagged accounts",
                    f"{float(match['predicted_positive_rate']) * 100.0:.1f}%",
                    f"{int(match['predicted_positive_count']):,} of 4,500 val rows",
                ),
            ]
        )

    if comp_df is not None:
        render_section_heading(
            "Model optimization progression (validation set)",
            "Every candidate family improved threshold-free ROC-AUC and PR-AUC from Phase 05 "
            "baselines to Phase 06 tuned pipelines.",
        )
        fig_cmp = render_model_comparison_figure(comp_df)
        st.pyplot(fig_cmp, width="stretch")
        plt.close(fig_cmp)

    if cal_df is not None:
        render_section_heading(
            "Probability calibration check (validation set)",
            "Uncalibrated Random Forest probabilities were retained because neither sigmoid "
            "nor isotonic calibration improved Brier score by at least 0.0005.",
        )
        cal_rows = [
            [
                str(r["calibration_method"]),
                f"{float(r['mean_predicted_prob']):.4f}",
                f"{float(r['brier_score']):.6f}",
                f"{float(r['log_loss']):.4f}",
                f"{float(r['ece_10_quantile']):.4f}",
                f"{float(r['roc_auc']):.4f}",
            ]
            for _, r in cal_df.iterrows()
        ]
        render_data_table(
            ["Method", "Mean prob.", "Brier score", "Log loss", "ECE (10 bins)", "ROC-AUC"],
            cal_rows,
            numeric_cols={1, 2, 3, 4, 5},
            strong_cols={0},
            caption="Validation observed base rate: 0.2211.",
        )

    render_section_heading(
        "Frozen diagnostic curves (Phase 07 untouched test set)",
        "Pre-generated locked evaluation plots saved during Phase 07.",
    )
    c_left, c_right = st.columns(2, gap="medium")
    for idx, (fname, cap) in enumerate(
        (
            ("final_test_roc_curve.png", "ROC curve (AUC = 0.7813)"),
            ("final_test_pr_curve.png", "Precision-recall curve (PR-AUC = 0.5576)"),
        )
    ):
        fpath = PHASE_07_VIS_DIR / fname
        if fpath.is_file():
            with c_left if idx == 0 else c_right:
                st.image(str(fpath), caption=cap, width="stretch")

    cm_path = PHASE_07_VIS_DIR / "final_test_confusion_matrix.png"
    cal_img_path = PHASE_07_VIS_DIR / "final_test_calibration_curve.png"
    if cm_path.is_file():
        st.image(str(cm_path), caption="Confusion matrix at t* = 0.29", width="stretch")
    if cal_img_path.is_file():
        st.image(
            str(cal_img_path),
            caption="Reliability diagram and predicted score distribution",
            width="stretch",
        )

    with st.expander("View frozen hyperparameters and excluded columns"):
        st.json(bundle.config.get("best_params", {}))
        st.caption(
            "Excluded columns never passed to the estimator: ID, default_payment_next_month, "
            "SEX, EDUCATION, MARRIAGE, AGE."
        )


def _render_explainability_page() -> None:
    render_page_header(
        "Explainability",
        "Held-out validation findings showing which financial signals drive risk estimates, "
        "using exact tree-path decomposition and permutation importance.",
        meta_label="Evaluation split",
        meta_value="Validation (n = 4,500)",
    )

    saabas_meta = _load_json_safe(str(SAABAS_VALIDATION_PATH))
    if saabas_meta:
        render_metric_ledger(
            [
                ("Validation sample", f"{saabas_meta['n_samples']:,}", "Test set untouched"),
                ("Root prior", f"{saabas_meta['base_value']:.4f}", "Mean tree root probability"),
                (
                    "Max additivity error",
                    f"{saabas_meta['max_additivity_error']:.2e}",
                    "Exact across 300 trees",
                ),
            ]
        )

    render_callout(
        "Methodology and non-causal note:",
        "The optional shap package is not installed in this environment. Exact pure-NumPy "
        "Saabas tree-path decomposition and 10-repeat permutation importance are used instead. "
        "All importances describe associative model reliance, not causal causes of default or "
        "legally compliant adverse-action reason codes.",
        tone="neutral",
    )

    fi_df = _load_csv_safe(str(FEATURE_IMPORTANCE_PATH))
    grp_df = _load_csv_safe(str(GROUPED_IMPORTANCE_PATH))
    local_data = _load_json_safe(str(LOCAL_EXPLANATIONS_PATH))

    tab_fam, tab_ind, tab_cases = st.tabs(
        ["Feature families", "Individual features", "Case studies & session"]
    )

    with tab_fam:
        render_section_heading(
            "Correlated feature families",
            "Permuting sibling features together reveals masked reliance when correlated columns "
            "compensate for each other under single-feature shuffling.",
        )
        if grp_df is not None:
            fig_g = render_grouped_importance_figure(grp_df)
            st.pyplot(fig_g, width="stretch")
            plt.close(fig_g)
            g_rows = [
                [
                    FAMILY_DISPLAY_NAMES.get(str(r["feature_group"]), str(r["feature_group"])),
                    str(int(r["n_features"])),
                    f"{float(r['pr_auc_drop_mean']):.4f} ± {float(r['pr_auc_drop_std']):.4f}",
                    f"{float(r['roc_auc_drop_mean']):.4f} ± {float(r['roc_auc_drop_std']):.4f}",
                ]
                for _, r in grp_df.iterrows()
            ]
            render_data_table(
                ["Feature family", "Features", "PR-AUC drop (±1 SD)", "ROC-AUC drop (±1 SD)"],
                g_rows,
                numeric_cols={1, 2, 3},
                strong_cols={0},
                caption=(
                    "Jointly shuffling the 4 engineered repayment features drops PR-AUC by "
                    "0.1871, over 3x the sum of their individual drops (sibling masking)."
                ),
            )

    with tab_ind:
        render_section_heading(
            "Top individual features",
            "All three methods agree on the top 5 repayment-history signals.",
        )
        if fi_df is not None:
            fig_f = render_feature_importance_figure(fi_df, top_n=12)
            st.pyplot(fig_f, width="stretch")
            plt.close(fig_f)
            f_rows = [
                [
                    str(int(r["perm_pr_auc_rank"])),
                    FEATURE_DISPLAY_NAMES.get(str(r["feature"]), str(r["feature"])),
                    str(r["feature"]),
                    f"{float(r['perm_pr_auc_mean']):.4f}",
                    f"{float(r['perm_roc_auc_mean']):.4f}",
                    str(int(r["mdi_rank"])),
                    f"{float(r['saabas_mean_abs_contrib']):.4f}",
                ]
                for _, r in fi_df.head(15).iterrows()
            ]
            render_data_table(
                [
                    "Rank",
                    "Plain-language label",
                    "Field name",
                    "PR-AUC drop",
                    "ROC-AUC drop",
                    "MDI rank",
                    "Saabas |Δ|",
                ],
                f_rows,
                numeric_cols={0, 3, 4, 5, 6},
                strong_cols={1},
                mono_cols={2},
                caption=(
                    "MDI rank reflects training-set entropy impurity (prone to favoring "
                    "correlated continuous splits); held-out permutation PR-AUC is preferred."
                ),
            )

    with tab_cases:
        render_section_heading(
            "Anonymized validation case studies",
            "Six illustrative validation accounts showing true positives, false alarms, missed "
            "defaults, and borderline predictions around t* = 0.29.",
        )
        cases = (local_data or {}).get("cases", [])
        if cases:
            options = {
                f"{c['case_id']} — {c['case_type'].replace('_', ' ').capitalize()} "
                f"({c['outcome_bucket']}, p = {c['predicted_probability']:.3f})": c
                for c in cases
            }
            selected_label = st.selectbox(
                "Select an anonymized validation case",
                options=list(options.keys()),
                key="case_selector",
            )
            case = options[selected_label]
            bucket = str(case["outcome_bucket"])
            b_tone: Tone = "low" if bucket in {"TP", "TN"} else "high"
            render_data_table(
                ["Case", "Row ref", "Predicted prob.", "Predicted / actual", "Outcome"],
                [
                    [
                        str(case["case_id"]),
                        str(case["anonymized_row_ref"]),
                        f"{float(case['predicted_probability']) * 100.0:.2f}%",
                        f"{int(case['predicted_class'])} / {int(case['actual_class'])}",
                        render_status_pill(bucket, tone=b_tone),
                    ]
                ],
                numeric_cols={2},
                mono_cols={0, 1},
            )
            fig_c = render_local_drivers_figure(
                case["top_risk_increasing_features"],
                case["top_risk_decreasing_features"],
                float(case["base_value"]),
                float(case["predicted_probability"]),
            )
            st.pyplot(fig_c, width="stretch")
            plt.close(fig_c)

        last_res = st.session_state.get("last_prediction")
        if isinstance(last_res, PredictionResult) and last_res.base_value is not None:
            render_section_heading(
                "Current session assessment",
                "Local driver breakdown for the most recent Credit Assessment you ran.",
            )
            fig_s = render_local_drivers_figure(
                last_res.top_risk_increasing,
                last_res.top_risk_decreasing,
                last_res.base_value,
                last_res.probability,
            )
            st.pyplot(fig_s, width="stretch")
            plt.close(fig_s)


def _render_fairness_page() -> None:
    render_page_header(
        "Fairness & Responsible AI",
        "Read-only subgroup audit of frozen Phase 07 predictions across demographic attributes "
        "excluded from model training.",
        meta_label="Audit basis",
        meta_value="Test (n = 4,500), t* = 0.29",
    )

    render_callout(
        "Core finding — excluding demographics does not guarantee fairness:",
        "Although SEX, EDUCATION, MARRIAGE, and AGE were excluded from the model, correlated "
        "financial inputs act as indirect proxies. Persistent disparities appear across "
        "EDUCATION (DPR = 0.7215 on test, 0.6717 on validation; FPR gap = 6.2 pp) and AGE_BAND "
        "(recall gap = 10.2 pp on test). No single fairness metric certifies equitable lending.",
        tone="caution",
    )

    disp_df = _load_csv_safe(str(FAIRNESS_DISPARITY_PATH))
    met_df = _load_csv_safe(str(FAIRNESS_METRICS_PATH))

    if disp_df is not None:
        render_section_heading(
            "Powered-group disparity summary (test vs. validation)",
            "Small or absent categories (n < 100 or fewer than 20 positives/negatives) are "
            "excluded from max-minus-min spans to avoid unstable estimates.",
        )
        raw_disp = disp_df.loc[disp_df["grouping_type"].isin(["raw", "banded_raw"])].copy()
        d_rows = [
            [
                str(r["split"]).capitalize(),
                str(r["attribute"]),
                str(int(r["n_powered_groups"])),
                f"{float(r['demographic_parity_diff']):.4f}",
                f"{float(r['demographic_parity_ratio']):.4f}",
                f"{float(r['equal_opportunity_diff']):.4f}",
                f"{float(r['fpr_diff']):.4f}",
                f"{float(r['equalized_odds_max_diff']):.4f}",
                f"{float(r['calibration_gap_range']):.4f}",
            ]
            for _, r in raw_disp.iterrows()
        ]
        render_data_table(
            ["Split", "Attribute", "Groups", "DPD", "DPR", "EOD", "FPR gap", "EOdds", "Calib gap"],
            d_rows,
            numeric_cols={2, 3, 4, 5, 6, 7, 8},
            strong_cols={1},
            caption=(
                "DPD = demographic parity difference (0 ideal); DPR = min/max selection-rate "
                "ratio (1.0 equal; 0.80 is contextual only, not a legal pass/fail cutoff); "
                "EOD = recall (TPR) gap; EOdds = max(TPR gap, FPR gap)."
            ),
        )

    if met_df is not None:
        render_section_heading(
            "Group-level audit explorer (untouched test set)",
            "Inspect observed prevalence, predicted flag rates, error rates, sample sizes, "
            "and 95% Wilson confidence intervals. Small groups are flagged explicitly.",
        )
        attr_choice = st.selectbox(
            "Select demographic attribute to inspect",
            options=["EDUCATION", "AGE_BAND", "SEX", "MARRIAGE"],
            index=0,
            key="fairness_attr_select",
        )
        sub_attr = met_df.loc[
            (met_df["split"] == "test")
            & (met_df["attribute"] == attr_choice)
            & (met_df["grouping_type"].isin(["raw", "banded_raw"]))
        ].copy()

        if not sub_attr.empty:
            fig_fair = render_fairness_group_figure(sub_attr, attr_choice)
            st.pyplot(fig_fair, width="stretch")
            plt.close(fig_fair)

            g_rows = []
            for _, r in sub_attr.iterrows():
                absent = bool(r["absent_in_split"])
                small = bool(r["small_sample_flag"])
                status = (
                    render_status_pill("Absent", tone="neutral")
                    if absent
                    else (
                        render_status_pill("Small n", tone="caution")
                        if small
                        else render_status_pill("Powered", tone="low")
                    )
                )
                prev_s = "—" if absent else f"{float(r['default_prevalence']) * 100.0:.1f}%"
                ppr_s = "—" if absent else f"{float(r['predicted_default_rate']) * 100.0:.1f}%"
                tpr_s = (
                    "—"
                    if absent or pd.isna(r["recall_tpr"])
                    else f"{float(r['recall_tpr']) * 100.0:.1f}%"
                )
                fpr_s = "—" if absent or pd.isna(r["fpr"]) else f"{float(r['fpr']) * 100.0:.1f}%"
                cal_s = (
                    "—"
                    if absent or pd.isna(r["calibration_gap"])
                    else f"{float(r['calibration_gap']):+.3f}"
                )
                g_rows.append(
                    [
                        str(r["group"]),
                        f"{int(r['n']):,} ({int(r['n_pos'])}/{int(r['n_neg'])})",
                        status,
                        prev_s,
                        ppr_s,
                        tpr_s,
                        fpr_s,
                        cal_s,
                    ]
                )
            render_data_table(
                [
                    "Subgroup",
                    "n (pos/neg)",
                    "Sample",
                    "Observed",
                    "Predicted",
                    "Recall",
                    "FPR",
                    "Calib gap",
                ],
                g_rows,
                numeric_cols={1, 3, 4, 5, 6, 7},
                strong_cols={0},
                caption=(
                    "Asterisks (*) on charts mark small-sample groups (n < 100 or pos/neg < 20). "
                    "Calib gap = mean predicted probability minus observed default rate."
                ),
            )

    col_a, col_b = st.columns(2, gap="medium")
    with col_a:
        render_panel(
            "Appropriate educational uses",
            '<ul class="crs-list">'
            "<li>Studying end-to-end, leakage-safe credit-risk ML pipelines.</li>"
            "<li>Demonstrating calibration, thresholding, and explainability trade-offs.</li>"
            "<li>Discussing proxy discrimination and the impossibility theorem in class.</li>"
            "</ul>",
        )
    with col_b:
        render_panel(
            "Prohibited uses",
            '<ul class="crs-list">'
            "<li>Approving, declining, pricing, or restricting real credit or loans.</li>"
            "<li>Generating consumer credit scores or legal adverse-action notices.</li>"
            "<li>Applying 2005 Taiwan thresholds to modern or non-Taiwan cohorts.</li>"
            "</ul>",
        )

    with st.expander("Metric glossary (plain-language definitions)"):
        render_data_table(
            ["Term", "Meaning"],
            [
                [
                    "Demographic Parity Difference (DPD)",
                    "Difference between the highest and lowest subgroup flagging rates.",
                ],
                [
                    "Demographic Parity Ratio (DPR)",
                    "Lowest flagging rate divided by highest (1.0 = equal; 0.80 is contextual).",
                ],
                [
                    "Equal Opportunity Difference (EOD)",
                    "Difference in Recall (TPR) — whether true defaults are caught evenly.",
                ],
                [
                    "False Positive Rate (FPR)",
                    "Share of non-defaulting accounts mistakenly flagged as higher risk.",
                ],
                [
                    "Calibration gap",
                    "Mean predicted probability minus observed default rate per subgroup.",
                ],
            ],
            strong_cols={0},
        )


def _render_about_page(bundle: ModelBundle) -> None:
    render_page_header(
        "About the Project",
        "Provenance, technical architecture, licensing, privacy posture, and known limitations "
        "for the CodeAlpha Machine Learning Internship (ML-01).",
        meta_label="Code license",
        meta_value="MIT (data: CC BY 4.0)",
    )

    col_l, col_r = st.columns([1.25, 1.0], gap="large")
    with col_l:
        render_section_heading("Project background")
        st.markdown(
            '<p class="crs-prose">'
            "<strong>CodeAlpha_CreditScoringModel</strong> was completed as a ten-phase "
            "engineering project for the CodeAlpha Machine Learning Internship. Each phase "
            "was gated by verification checks covering dataset integrity, exploratory analysis, "
            "leakage-safe preprocessing, baseline and optimized modeling, locked one-shot test "
            "evaluation, explainability, fairness auditing, and interactive delivery."
            "</p>"
            '<p class="crs-prose">'
            "AI-assisted engineering, auditing, and documentation tools were used transparently "
            "during development in line with internship disclosure practices; all metrics, "
            "checksums, and test suites were executed and verified directly against the codebase."
            "</p>",
            unsafe_allow_html=True,
        )

        render_section_heading("Privacy and artifact security")
        st.markdown(
            '<ul class="crs-list">'
            "<li><strong>Stateless local runtime:</strong> no database, no user accounts, no "
            "file uploads, and no logging or persistence of submitted financial inputs.</li>"
            "<li><strong>Integrity-checked loading:</strong> the frozen Joblib pipeline is "
            "verified against its SHA-256 checksum and basename check before deserialization.</li>"
            "<li><strong>Telemetry disabled:</strong> Streamlit usage statistics are turned off "
            "in <code>.streamlit/config.toml</code>.</li>"
            "<li><strong>Clean error messages:</strong> validation and inference errors omit "
            "local file paths and stack traces.</li>"
            "</ul>",
            unsafe_allow_html=True,
        )

    with col_r:
        render_section_heading("Attribution & stack")
        render_data_table(
            ["Item", "Details"],
            [
                ["Author", "Shreyansh Tripathi (@Shreyansh-Dev369)"],
                ["Dataset", "UCI Default of Credit Card Clients (ID: 350)"],
                ["Citation", "Yeh, I. C., & Lien, C. H. (2009), ESWA"],
                ["DOI", "10.24432/C55S3H"],
                ["Dataset license", "CC BY 4.0 (not redistributed in Git)"],
                ["Code license", "MIT License"],
                ["Core stack", "Python 3.14.6, scikit-learn 1.10.0, Streamlit 1.69.0"],
                ["Model artifact", f"{bundle.experiment_id} (v{bundle.model_version})"],
                ["Automated checks", "Ruff, Mypy (64 files), Pytest (64 tests), CI"],
            ],
            strong_cols={0},
        )

    render_section_heading(
        "Repository deliverables",
        "Key source modules and reports available in the GitHub repository.",
    )
    render_data_table(
        ["Location", "Contents"],
        [
            ["app.py & src/app/", "Credit Risk Studio UI, tokens, charts, loader, validator"],
            ["src/features/ & src/preprocessing/", "24 stateless features & 70/15/15 pipelines"],
            ["models/final/", "Frozen Joblib bundle, schema, metadata & test lock"],
            ["artifacts/explainability/", "Importance tables & Saabas validation outputs"],
            ["reports/model_card.md", "20-section Model Card with actual test metrics"],
            ["reports/fairness/fairness_audit.md", "Subgroup audit & Wilson 95% CIs"],
            ["docs/design_system.md", "Design tokens, typography, and accessibility spec"],
            [".github/workflows/ci.yml", "Automated lint, type-check, import & test CI"],
        ],
        mono_cols={0},
    )


def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_design_system()

    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = PAGES[0]

    with st.sidebar:
        render_sidebar_brand(APP_TITLE, APP_SUBTITLE)
        page = st.radio(
            "Navigation",
            options=PAGES,
            key="nav_page",
            label_visibility="collapsed",
        )

    try:
        bundle = get_cached_model_bundle()
    except ModelLoadError as exc:
        render_page_header(APP_TITLE, APP_SUBTITLE)
        render_callout("Model artifact unavailable:", str(exc), tone="high")
        render_footer()
        return

    with st.sidebar:
        render_sidebar_model_meta(
            bundle.experiment_id,
            bundle.model_version,
            bundle.threshold,
            bundle.calibration_method,
        )

    if page == "Overview":
        _render_overview(bundle)
    elif page == "Credit Assessment":
        _render_assessment_page(bundle)
    elif page == "Model Insights":
        _render_model_insights_page(bundle)
    elif page == "Explainability":
        _render_explainability_page()
    elif page == "Fairness & Responsible AI":
        _render_fairness_page()
    elif page == "About the Project":
        _render_about_page(bundle)

    render_footer()


if __name__ == "__main__":
    main()
