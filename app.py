"""Credit Risk Studio — CodeAlpha Credit Scoring Model (Streamlit Entry Point, v2).

Launch locally from the repository root:
    streamlit run app.py
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any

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
    FAIRNESS_DISPARITY_PATH,
    FAIRNESS_METRICS_PATH,
    FAMILY_DISPLAY_NAMES,
    FEATURE_DISPLAY_NAMES,
    FEATURE_IMPORTANCE_PATH,
    GROUPED_IMPORTANCE_PATH,
    LOCAL_EXPLANATIONS_PATH,
    PAY_AMOUNT_LABELS,
    PAY_STATUS_LABELS,
    PHASE_06_ABLATION_PATH,
    PHASE_06_COMP_PATH,
    PHASE_07_CAL_COMP_PATH,
    PHASE_07_METRICS_PATH,
    PHASE_07_SENSITIVITY_PATH,
    PHASE_07_SWEEP_PATH,
    PHASE_07_VIS_DIR,
    REPAYMENT_CODE_DESCRIPTIONS,
    SAABAS_VALIDATION_PATH,
)
from src.app.input_validation import validate_raw_inputs  # noqa: E402
from src.app.interactive_analytics import (  # noqa: E402
    build_deliverables_map_html,
    build_disparity_chart_html,
    build_fairness_explorer_html,
    build_feature_ranking_html,
    build_grouped_masking_html,
    build_model_comparison_html,
    build_threshold_simulator_html,
)
from src.app.interactive_widgets import (  # noqa: E402
    build_kpi_ledger_html,
    build_overview_simulator_html,
    build_pipeline_explorer_html,
    build_risk_gauge_html,
    build_saabas_waterfall_html,
    build_scenario_benchmark_html,
    build_six_month_sparkline_html,
    format_feature_value_human,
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
    render_equal_panel_pair,
    render_footer,
    render_html_widget,
    render_metric_ledger,
    render_page_header,
    render_panel,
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

_DEFAULT_PRESET_NAME: str = "Synthetic Example A — Active, On-Time Profile"
_P05_RF_META_PATH: Path = _ROOT / "models" / "baseline" / "P05-07-rf-baseline.metadata.json"

_PRESET_SUMMARIES: dict[str, tuple[str, str]] = {
    "Synthetic Example A — Active, On-Time Profile": (
        "Example A · On-time",
        "Consistent on-time full repayments with modest utilization (~6%).",
    ),
    "Synthetic Example C — Revolving Balance, Cured Earlier Delay": (
        "Example C · Cured",
        "Revolving balance around 48% utilization with one resolved July delay.",
    ),
    "Synthetic Example B — Recent & Prior Delays": (
        "Example B · Delayed",
        "Repeated 2-month delays, 90% utilization, and zero recent payments.",
    ),
}

_SHORT_GROUP_LABELS: dict[str, str] = {
    "0: Undocumented (0)": "0 · Undoc (0)",
    "1: Graduate": "1 · Graduate",
    "2: University": "2 · University",
    "3: High School": "3 · High School",
    "4: Others": "4 · Others",
    "5: Undocumented (5)": "5 · Undoc (5)",
    "6: Undocumented (6)": "6 · Undoc (6)",
    "1: Married": "1 · Married",
    "2: Single": "2 · Single",
    "3: Others": "3 · Others",
    "1: Male": "1 · Male",
    "2: Female": "2 · Female",
}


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


@st.cache_data(show_spinner=False)
def _compute_preset_results(_bundle: ModelBundle, _cache_key: str) -> dict[str, PredictionResult]:
    """Compute real frozen-model predictions for the three non-personal synthetic presets."""
    out: dict[str, PredictionResult] = {}
    for name in _PRESET_SUMMARIES:
        raw = DEMO_PRESETS.get(name)
        if raw:
            out[name] = predict_credit_risk(raw, _bundle, include_local_explanation=True)
    return out


def _format_drivers_payload(
    top_inc: list[dict[str, Any]],
    top_dec: list[dict[str, Any]],
    *,
    limit_each: int = 5,
) -> list[dict[str, Any]]:
    combined = list(top_inc[:limit_each]) + list(top_dec[:limit_each])
    out: list[dict[str, Any]] = []
    for d in combined:
        feat = str(d["feature"])
        c_val = float(str(d["contribution"]))
        if abs(c_val) < 1e-6:
            continue
        fv = d.get("feature_value")
        num_v: float | int | None = float(fv) if isinstance(fv, (int, float)) else None
        out.append(
            {
                "feat": feat,
                "label": FEATURE_DISPLAY_NAMES.get(feat, feat),
                "val": format_feature_value_human(feat, num_v),
                "c": c_val,
            }
        )
    return out


def _ensure_input_session_defaults() -> None:
    if "selected_preset" not in st.session_state:
        st.session_state["selected_preset"] = _DEFAULT_PRESET_NAME
    for col, val in DEFAULT_INPUT_VALUES.items():
        key = f"input_{col}"
        if key not in st.session_state:
            st.session_state[key] = float(val) if col not in PAY_STATUS_COLUMNS else int(val)


def _current_raw_inputs() -> dict[str, float | int]:
    return {
        col: (
            int(st.session_state[f"input_{col}"])
            if col in PAY_STATUS_COLUMNS
            else float(st.session_state[f"input_{col}"])
        )
        for col in PRIMARY_FEATURE_COLUMNS
    }


def _apply_preset_callback() -> None:
    preset_name = st.session_state.get("selected_preset", _DEFAULT_PRESET_NAME)
    preset = DEMO_PRESETS.get(preset_name, {})
    if preset:
        for col, val in preset.items():
            key = f"input_{col}"
            st.session_state[key] = float(val) if col not in PAY_STATUS_COLUMNS else int(val)
        st.session_state.pop("last_prediction", None)
        st.session_state.pop("last_submitted_inputs", None)


def _reset_assessment_callback() -> None:
    st.session_state["selected_preset"] = _DEFAULT_PRESET_NAME
    for col, val in DEMO_PRESETS[_DEFAULT_PRESET_NAME].items():
        key = f"input_{col}"
        st.session_state[key] = float(val) if col not in PAY_STATUS_COLUMNS else int(val)
    st.session_state.pop("last_prediction", None)
    st.session_state.pop("last_submitted_inputs", None)


def _go_to_assessment() -> None:
    st.session_state["nav_page"] = "Credit Assessment"


def _render_overview(bundle: ModelBundle) -> None:
    render_page_header(
        "Credit Default Risk Overview",
        "An interactive, auditable machine learning workbench estimating next-month credit card "
        "default probability strictly from financial and repayment history.",
        meta_label="Frozen release",
        meta_value=f"{bundle.experiment_id} · v{bundle.model_version}",
    )

    p07 = _load_json_safe(str(PHASE_07_METRICS_PATH)) or {}
    tm = p07.get("test_metrics_at_frozen_threshold", {})
    cis = p07.get("bootstrap_95_ci_at_frozen_threshold", {})
    base_rate = float(p07.get("test_base_rate", 0.221333))

    def _ci_str(key: str) -> str:
        c = cis.get(key)
        return f"95% CI [{c['ci_low']:.4f}, {c['ci_high']:.4f}]" if c else ""

    # Animated KPI count-up strip with CI hover tooltips
    kpi_items = [
        {
            "label": "Untouched test ROC-AUC",
            "value": float(tm.get("roc_auc", 0.0)),
            "decimals": 4,
            "note": "n = 4,500 held-out accounts",
            "detail": f"{_ci_str('roc_auc')} · Threshold-free ranking quality.",
            "progress": float(tm.get("roc_auc", 0.0)),
            "color": "#143A5E",
        },
        {
            "label": "Untouched test PR-AUC",
            "value": float(tm.get("pr_auc", 0.0)),
            "decimals": 4,
            "note": f"Base default rate: {base_rate * 100:.2f}%",
            "detail": f"{_ci_str('pr_auc')} · More informative under 22% imbalance.",
            "progress": float(tm.get("pr_auc", 0.0)),
            "color": "#246E7D",
        },
        {
            "label": f"Test F1 at t* = {bundle.threshold:.2f}",
            "value": float(tm.get("f1", 0.0)),
            "decimals": 4,
            "note": f"Recall {tm.get('recall', 0):.3f} · Precision {tm.get('precision', 0):.3f}",
            "detail": f"{_ci_str('f1')} · Balanced cutoff chosen on validation.",
            "progress": float(tm.get("f1", 0.0)),
            "color": "#185C45",
        },
        {
            "label": "Test Brier score",
            "value": float(tm.get("brier_score", 0.0)),
            "decimals": 4,
            "note": f"ECE = {float(p07.get('test_ece_10_quantile', 0.01)):.4f} (raw)",
            "detail": f"{_ci_str('brier_score')} · Lower is better (0 = perfect).",
            "progress": max(0.05, 1.0 - float(tm.get("brier_score", 0.14)) * 3.0),
            "color": "#143A5E",
        },
    ]
    render_html_widget(
        build_kpi_ledger_html(kpi_items),
        alt="Locked untouched test performance metrics",
    )

    # Interactive live 3-profile simulator powered by the REAL frozen model artifact
    presets = _compute_preset_results(bundle, f"{bundle.experiment_id}:{bundle.artifact_sha256}")
    sim_profiles: list[dict[str, Any]] = []
    for full_name, (short_lbl, desc) in _PRESET_SUMMARIES.items():
        res = presets[full_name]
        es = res.engineered_summary
        raw = DEMO_PRESETS[full_name]
        util_v = es.get("utilization_m1")
        util_s = f"{float(util_v) * 100.0:.0f}%" if util_v is not None else "Imputed"
        drvs = _format_drivers_payload(
            res.top_risk_increasing, res.top_risk_decreasing, limit_each=3
        )
        drvs = sorted(drvs, key=lambda x: abs(float(x["c"])), reverse=True)[:5]
        sim_profiles.append(
            {
                "short": short_lbl,
                "label": full_name.replace("Synthetic ", ""),
                "summary": desc,
                "prob": float(res.probability),
                "limit": f"NT$ {float(raw['LIMIT_BAL']):,.0f}",
                "delays": f"{int(es.get('num_delayed_months') or 0)} / 6",
                "util": util_s,
                "drivers": drvs,
            }
        )
    render_html_widget(
        build_overview_simulator_html(
            sim_profiles, threshold=bundle.threshold, base_rate=base_rate
        ),
        alt="Interactive live model preview comparing synthetic profiles",
    )

    col_main, col_side = st.columns([1.22, 1.0], gap="large")
    with col_main:
        render_section_heading(
            "Purpose and capabilities",
            "Every metric, curve, and contribution is read live from verified project artifacts.",
        )
        st.markdown(
            '<ul class="crs-list">'
            "<li><strong>Run a guided assessment</strong> using 19 financial inputs with live "
            "6-month timeline, strict zero-clipping checks, and instant benchmarks.</li>"
            "<li><strong>Explore zero-lag threshold trade-offs</strong> client-side across 91 "
            "cutoffs with an animated 2×2 confusion matrix and hypothetical cost ratios.</li>"
            "<li><strong>Inspect real transparency</strong> via grouped permutation masking, "
            "4-method feature ranking, and exact Saabas tree-path waterfall charts.</li>"
            "<li><strong>Audit subgroup fairness</strong> with zero-collision horizontal plots "
            "and 95% Wilson confidence intervals across Validation and Test.</li>"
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
        tn = int(tm.get("tn", 0))
        fp = int(tm.get("fp", 0))
        fn = int(tm.get("fn", 0))
        tp = int(tm.get("tp", 0))
        fpr_txt = f"{(fp / (tn + fp)) * 100.0:.1f}%" if (tn + fp) > 0 else "—"
        fnr_txt = f"{(fn / (fn + tp)) * 100.0:.1f}%" if (fn + tp) > 0 else "—"
        clf_params = bundle.config.get("best_params", {})
        n_trees = int(clf_params.get("n_estimators", 0))
        max_d = clf_params.get("max_depth", "—")
        render_section_heading("System specification")
        render_data_table(
            ["Attribute", "Value"],
            [
                ["Estimator", f"RandomForest ({n_trees} trees, depth {max_d})"],
                ["Inputs", f"{len(bundle.raw_primary_names)} raw → {len(bundle.feature_names)}"],
                ["Excluded", "ID, SEX, EDUCATION, MARRIAGE, AGE"],
                ["Dataset", "UCI ID 350 · 30,000 rows (2005)"],
                ["License", f"{DATASET_METADATA['license']} · DOI 10.24432/C55S3H"],
                ["Cutoff", f"t* = {bundle.threshold:.2f} (val max F1)"],
                ["Test error rates", f"FPR {fpr_txt} · FNR {fnr_txt}"],
            ],
            strong_cols={0},
            nowrap_cols={0},
        )

    render_equal_panel_pair(
        (
            "What this model sees (UCI 350)",
            '<ul class="crs-list">'
            "<li>Granted revolving credit limit (<code>LIMIT_BAL</code>, NT$ — not income).</li>"
            "<li>Six monthly repayment status codes (<code>PAY_0</code>, "
            "<code>PAY_2..6</code>).</li>"
            "<li>Six monthly statement balances and payments (Apr–Sep 2005).</li>"
            "<li>24 stateless ratios, delay counts, utilization proxies, and trends.</li>"
            "</ul>",
        ),
        (
            "What this model cannot see",
            '<ul class="crs-list">'
            "<li>Income, savings, assets, or debt-to-income ratio (DTI).</li>"
            "<li>Employment status, tenure, or household expenses.</li>"
            "<li>External credit bureau scores, inquiries, or non-card loans.</li>"
            "<li>Macroeconomic shocks or post-2005 lending conditions.</li>"
            "</ul>",
        ),
    )

    render_section_heading(
        "Interactive modeling workflow",
        "Select any stage to inspect its leakage guard, dataset role, and source module.",
    )
    render_html_widget(
        build_pipeline_explorer_html(
            [
                {
                    "idx": "01",
                    "title": "Data audit",
                    "short": "SHA-256 & schema",
                    "detail": (
                        "Verified the official UCI 350 CSV (30,000 × 25, 0 missing values), "
                        "audited undocumented codes, credit-balance negatives, and outliers."
                    ),
                    "module": "src/data/",
                    "guard": "SHA-256 integrity verified",
                },
                {
                    "idx": "02",
                    "title": "Isolation",
                    "short": "70/15/15 stratified",
                    "detail": (
                        "Split once into 21k train / 4.5k validation / 4.5k quarantined test. "
                        "ID and demographic columns were separated into fairness-only files."
                    ),
                    "module": "src/preprocessing/",
                    "guard": "0 ID overlap, demographics isolated",
                },
                {
                    "idx": "03",
                    "title": "Training CV",
                    "short": "5-fold search",
                    "detail": (
                        "Evaluated Dummy, LogReg, Decision Tree, and Random Forest across "
                        "ablation sets (raw_19, core_33, engineered_43) optimizing PR-AUC."
                    ),
                    "module": "src/models/",
                    "guard": "Imputers fit inside CV folds only",
                },
                {
                    "idx": "04",
                    "title": "Freeze & test",
                    "short": f"t* = {bundle.threshold:.2f} locked",
                    "detail": (
                        f"Kept raw probabilities, locked t* = {bundle.threshold:.2f} and "
                        "model SHA-256, then ran one-shot untouched test evaluation."
                    ),
                    "module": "final_evaluation.py",
                    "guard": "test_evaluation_lock.json",
                },
                {
                    "idx": "05",
                    "title": "Audit & serve",
                    "short": "Saabas & fairness",
                    "detail": (
                        "Generated validation-only Saabas explanations, subgroup fairness "
                        "audit with 95% Wilson CIs, and this stateless Streamlit workbench."
                    ),
                    "module": "src/app/",
                    "guard": "No DB, no auth, no input logging",
                },
            ]
        ),
        alt="Interactive five-stage modeling pipeline explorer",
    )

    fnr_pct = (
        (int(tm.get("fn", 0)) / max(1, int(tm.get("fn", 0)) + int(tm.get("tp", 0)))) * 100.0
    )
    render_callout(
        "Educational scope & key limitations:",
        "Trained on 2005 records from a single Taiwanese bank (NT$). Predicts next-month "
        "credit-card default only — omits income, debt-to-income, employment, and bureau "
        f"history. At t* = {bundle.threshold:.2f}, {fnr_pct:.1f}% of test defaults go "
        "unflagged, and proxy-mediated disparities persist across EDUCATION and AGE_BAND.",
        tone="caution",
    )


def _render_prediction_report(result: PredictionResult, bundle: ModelBundle) -> None:
    """Render Analytical Risk Report separating probability from classification."""
    p07 = _load_json_safe(str(PHASE_07_METRICS_PATH)) or {}
    tm = p07.get("test_metrics_at_frozen_threshold", {})
    base_rate = float(p07.get("test_base_rate", 0.221333))
    val_ece = None
    cal_df = _load_csv_safe(str(PHASE_07_CAL_COMP_PATH))
    if cal_df is not None:
        m_row = cal_df.loc[cal_df["calibration_method"] == result.calibration_method]
        if not m_row.empty:
            val_ece = float(m_row.iloc[0]["ece_10_quantile"])
    cal_note = f"Validation ECE = {val_ece:.4f}" if val_ece is not None else "Frozen calibration"

    is_high = result.predicted_class == 1
    tone: Tone = "high" if is_high else "low"
    pill_html = render_status_pill(result.risk_label, tone=tone)
    comparison = "at or above" if is_high else "below"
    prob_pct = result.probability * 100.0
    thr_pct = result.threshold * 100.0

    render_section_heading(
        "Assessment report",
        "Analytical estimate computed live from the frozen Phase 07 model artifact.",
    )

    submitted_snapshot = st.session_state.get("last_submitted_inputs")
    if isinstance(submitted_snapshot, dict) and submitted_snapshot != _current_raw_inputs():
        render_callout(
            "Inputs changed:",
            "One or more fields were edited after this assessment ran. Click "
            "'Run risk assessment' to recompute for the latest inputs.",
            tone="caution",
        )

    st.markdown(
        '<div class="crs-report-shell">'
        '<div class="crs-report-top">'
        "<div>"
        '<div class="crs-prob-label">Estimated next-month default probability</div>'
        f'<div class="crs-prob-value">{prob_pct:.2f}%</div>'
        f'<div class="crs-prob-sub">Continuous estimate ({result.probability:.4f} on 0–1)</div>'
        "</div>"
        '<div class="crs-report-class">'
        '<div class="crs-prob-label">Threshold-based classification</div>'
        f"{pill_html}"
        '<div class="crs-report-class-note">'
        f"Class {result.predicted_class} because {prob_pct:.2f}% is <strong>{comparison}</strong> "
        f"frozen threshold {thr_pct:.0f}%. Statistical grouping only, not a credit decision."
        "</div>"
        "</div>"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    # Animated semicircular gauge + linear probability zone indicator
    render_html_widget(
        build_risk_gauge_html(result.probability, result.threshold, base_rate=base_rate),
        alt="Default probability gauge relative to frozen threshold",
    )

    render_metric_ledger(
        [
            ("Applied threshold", f"t* = {result.threshold:.2f}", "Validation F1-optimal cutoff"),
            ("Model version", f"v{result.model_version}", result.experiment_id),
            ("Calibration mode", result.calibration_method, cal_note),
            ("Outcome class", f"Class {result.predicted_class}", "1 = Higher, 0 = Lower risk"),
        ]
    )

    # Interactive scenario benchmark comparing this profile to A, C, B & test base rate
    presets = _compute_preset_results(bundle, f"{bundle.experiment_id}:{bundle.artifact_sha256}")
    n_test_rows = int(p07.get("test_row_count", 0))
    n_test_pos = int(p07.get("test_positive_count", 0))
    base_note = (
        f"{n_test_pos:,} defaults out of {n_test_rows:,} untouched test rows"
        if n_test_rows > 0
        else "Untouched test cohort base rate"
    )
    bm_rows: list[dict[str, Any]] = [
        {
            "label": "Your assessed profile",
            "prob": float(result.probability),
            "isMe": True,
            "isBase": False,
            "note": f"Class {result.predicted_class} ({result.risk_label})",
        },
        {
            "label": "Test cohort base rate",
            "prob": base_rate,
            "isMe": False,
            "isBase": True,
            "note": base_note,
        },
    ]
    for pname, (short_lbl, desc) in _PRESET_SUMMARIES.items():
        pr = presets[pname]
        bm_rows.append(
            {
                "label": f"Preset · {short_lbl.split(' · ')[1]}",
                "prob": float(pr.probability),
                "isMe": False,
                "isBase": False,
                "note": desc,
            }
        )
    bm_rows = sorted(bm_rows, key=lambda r: float(r["prob"]))
    render_html_widget(
        build_scenario_benchmark_html(bm_rows, threshold=result.threshold),
        alt="Benchmark comparison against synthetic presets and base rate",
    )

    if result.warnings:
        items = "".join(f"<li>{html.escape(w)}</li>" for w in result.warnings)
        render_panel(
            f"Input and range notices ({len(result.warnings)})",
            f'<ul class="crs-list">{items}</ul>',
            subtle=True,
        )

    if result.base_value is not None and (result.top_risk_increasing or result.top_risk_decreasing):
        render_section_heading(
            "Local feature contributions (interactive Saabas decomposition)",
            "Toggle between diverging impact bars and reconciled step waterfall.",
        )
        drvs = _format_drivers_payload(result.top_risk_increasing, result.top_risk_decreasing)
        other_cnt = max(0, len(bundle.feature_names) - len(drvs))
        render_html_widget(
            build_saabas_waterfall_html(
                drvs,
                base_value=result.base_value,
                predicted_prob=result.probability,
                other_count=other_cnt,
            ),
            alt="Interactive local Saabas feature contribution chart",
        )
        st.markdown(
            f'<div class="crs-chart-note">'
            f"Root prior: {result.base_value:.4f} · Additivity error: "
            f"{(result.additivity_error or 0.0):.2e}. Remaining {other_cnt} smaller contributions "
            "are grouped into the residual bar so totals reconcile exactly. Associative tree "
            "splits only — not causal causes or legal adverse-action reason codes."
            "</div>",
            unsafe_allow_html=True,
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
        else "Imputed (bill ≤ 0)"
    )
    render_section_heading(
        "Derived financial indicators",
        "Stateless summary features computed by Phase 04 feature engineering.",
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
                "Maximum delay observed Apr–Sep 2005 (floored at 0)",
            ],
            [
                "Latest utilization (Sep 2005)",
                util_txt,
                "BILL_AMT1 divided by LIMIT_BAL",
            ],
            [
                "6-month pay-to-bill ratio",
                ptb_txt,
                "Total payments divided by total bills (guarded when ≤ 0)",
            ],
        ],
        numeric_cols={1},
        strong_cols={0},
        nowrap_cols={1},
    )

    tn_r = int(tm.get("tn", 0))
    fp_r = int(tm.get("fp", 0))
    fn_r = int(tm.get("fn", 0))
    tp_r = int(tm.get("tp", 0))
    fpr_r = (fp_r / (tn_r + fp_r)) * 100.0 if (tn_r + fp_r) > 0 else 0.0
    fnr_r = (fn_r / (fn_r + tp_r)) * 100.0 if (fn_r + tp_r) > 0 else 0.0
    render_callout(
        "Interpretation & error-rate note:",
        "A probability reflects historical frequency among similar 2005 accounts, not individual "
        f"certainty. On the untouched test set at t* = {result.threshold:.2f}, {fpr_r:.1f}% of "
        f"non-defaults were falsely flagged (FP) and {fnr_r:.1f}% of actual defaults were "
        "missed (FN). This educational estimate is not a regulated lending decision.",
        tone="caution",
    )


def _render_assessment_page(bundle: ModelBundle) -> None:
    render_page_header(
        "Credit Assessment",
        "Complete 19 financial and repayment inputs with live timeline feedback. "
        "No identifiers or demographic attributes are collected.",
        meta_label="Applied cutoff",
        meta_value=f"t* = {bundle.threshold:.2f} (frozen)",
    )
    _ensure_input_session_defaults()

    preset_col, info_col = st.columns([1.45, 1.0], gap="medium")
    with preset_col:
        preset_options = list(DEMO_PRESETS.keys())
        st.selectbox(
            "Load a synthetic demonstration profile (optional)",
            options=preset_options,
            key="selected_preset",
            on_change=_apply_preset_callback,
            help=(
                "Non-personal illustrative examples for educational testing. "
                "Selecting 'Custom Input' keeps the current values ready to edit."
            ),
        )
    with info_col:
        st.markdown(
            '<div class="crs-panel-subtle" style="margin-top:0.25rem;margin-bottom:0.4rem;">'
            '<div class="crs-prose" style="margin:0;font-size:0.79rem;">'
            "<strong>Zero silent clipping:</strong> invalid entries (LIMIT_BAL &lt;= 0 or "
            "negative payments) are rejected with clear guidance."
            "</div></div>",
            unsafe_allow_html=True,
        )

    active_inputs = _current_raw_inputs()
    live_validation = validate_raw_inputs(active_inputs)
    selected_name = str(st.session_state.get("selected_preset", _DEFAULT_PRESET_NAME))
    preset_ref = DEMO_PRESETS.get(selected_name, {})
    if preset_ref and any(
        float(active_inputs[k]) != float(v) for k, v in preset_ref.items()
    ):
        st.caption("Modified from selected preset — click Reset to restore defaults.")

    # Live 6-month Apr->Sep sparkline reflecting current widget state immediately
    chronological = list(
        reversed(
            list(
                zip(
                    PAY_STATUS_COLUMNS,
                    BILL_AMOUNT_COLUMNS,
                    PAY_AMOUNT_COLUMNS,
                    strict=True,
                )
            )
        )
    )
    short_names = ("Apr", "May", "Jun", "Jul", "Aug", "Sep")
    spark_months: list[dict[str, Any]] = []
    for short_m, (s_col, b_col, a_col) in zip(short_names, chronological, strict=True):
        code = int(active_inputs[s_col])
        spark_months.append(
            {
                "short": f"{short_m} '05",
                "label": PAY_STATUS_LABELS[s_col],
                "status": code,
                "statusText": REPAYMENT_CODE_DESCRIPTIONS.get(code, str(code)).split(" · ")[-1],
                "bill": float(active_inputs[b_col]),
                "pay": float(active_inputs[a_col]),
            }
        )
    render_html_widget(
        build_six_month_sparkline_html(spark_months, float(active_inputs["LIMIT_BAL"])),
        alt="Live six-month bill, payment, and repayment status timeline",
    )

    with st.container(border=True):
        tab_credit, tab_status, tab_bills, tab_pays, tab_review = st.tabs(
            [
                "1. Limit",
                "2. Status",
                "3. Bills",
                "4. Payments",
                "5. Review",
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
                "Observed historical range: NT$10,000–1,000,000. Values outside trigger an "
                "extrapolation notice without silent clipping."
            )

        with tab_status:
            render_section_heading(
                "Repayment status history (Sep → Apr 2005)",
                "Ordered top-to-bottom from most recent statement so labels never truncate.",
            )
            st.caption(
                "Official UCI codes: -1 (paid duly), 1–9 (months delayed). Extended dataset codes "
                "-2 (inactive) and 0 (revolving balance) are accepted verbatim."
            )
            pay_options = sorted(PAY_ALLOWED_CODES)
            for col in PAY_STATUS_COLUMNS:
                st.selectbox(
                    PAY_STATUS_LABELS[col],
                    options=pay_options,
                    format_func=lambda code: REPAYMENT_CODE_DESCRIPTIONS.get(int(code), str(code)),
                    key=f"input_{col}",
                    help="Monthly repayment status code for this statement cycle.",
                )

        with tab_bills:
            render_section_heading(
                "Statement balances (NT$)",
                "Negative balances are valid (credit memos / overpayments in ~2% of UCI rows).",
            )
            b_left, b_right = st.columns(2, gap="medium")
            for idx, col in enumerate(BILL_AMOUNT_COLUMNS):
                target_col = b_left if idx < 3 else b_right
                with target_col:
                    st.number_input(
                        BILL_AMOUNT_LABELS[col],
                        step=1_000.0,
                        format="%.0f",
                        key=f"input_{col}",
                        help="Billed statement balance in NT$. May be negative.",
                    )

        with tab_pays:
            render_section_heading(
                "Previous payments (NT$)",
                "Payments must be 0 or greater; negative values are rejected by validation.",
            )
            a_left, a_right = st.columns(2, gap="medium")
            for idx, col in enumerate(PAY_AMOUNT_COLUMNS):
                target_col = a_left if idx < 3 else a_right
                with target_col:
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
                "Live snapshot of all 19 financial model inputs before scoring.",
            )
            if live_validation.is_valid:
                st.markdown(
                    render_status_pill("All 19 inputs valid — ready to score", tone="low"),
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    render_status_pill(
                        f"{len(live_validation.errors)} validation issue(s) found",
                        tone="high",
                    ),
                    unsafe_allow_html=True,
                )
                err_html = "".join(f"<li>{html.escape(e)}</li>" for e in live_validation.errors)
                render_panel("Fix before scoring", f'<ul class="crs-list">{err_html}</ul>',
                             subtle=True)
            st.write("")
            review_rows = [
                [
                    "Credit limit",
                    "LIMIT_BAL",
                    f"NT$ {float(active_inputs['LIMIT_BAL']):,.0f}",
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
                        f"Status {int(active_inputs[s_col])}, "
                        f"Bill NT$ {float(active_inputs[b_col]):,.0f}, "
                        f"Pay NT$ {float(active_inputs[a_col]):,.0f}",
                    ]
                )
            render_data_table(
                ["Period", "Model fields", "Entered values"],
                review_rows,
                mono_cols={1},
                strong_cols={0},
                nowrap_cols={0},
            )

        st.write("")
        foot_left, foot_reset, foot_run = st.columns([1.45, 0.72, 1.0], gap="small")
        with foot_left:
            st.caption(
                "Sparkline and Review update live. Click Run risk assessment to score."
            )
        with foot_reset:
            st.button(
                "Reset inputs",
                type="secondary",
                width="stretch",
                on_click=_reset_assessment_callback,
            )
        with foot_run:
            submitted = st.button(
                "Run risk assessment",
                type="primary",
                width="stretch",
                key="run_assessment_btn",
            )

    if submitted:
        raw_inputs = _current_raw_inputs()
        try:
            with st.spinner("Validating inputs and computing assessment..."):
                result = predict_credit_risk(raw_inputs, bundle, include_local_explanation=True)
            st.session_state["last_prediction"] = result
            st.session_state["last_submitted_inputs"] = dict(raw_inputs)
            st.toast(
                f"Assessment complete — {result.probability * 100.0:.2f}% ({result.risk_label})"
            )
        except PredictionError as exc:
            st.session_state.pop("last_prediction", None)
            st.session_state.pop("last_submitted_inputs", None)
            render_callout(
                "Assessment could not be completed:",
                str(exc),
                tone="high",
            )

    last_res = st.session_state.get("last_prediction")
    if isinstance(last_res, PredictionResult):
        _render_prediction_report(last_res, bundle)


def _render_model_insights_page(bundle: ModelBundle) -> None:
    render_page_header(
        "Model Insights",
        "Interactive research cockpit for the frozen estimator, zero-lag threshold simulation, "
        "ablation results, calibration, and locked untouched test evaluation.",
        meta_label="Evaluation lock",
        meta_value="One-shot test verified",
    )

    p07 = _load_json_safe(str(PHASE_07_METRICS_PATH))
    meta = bundle.metadata
    cal_df = _load_csv_safe(str(PHASE_07_CAL_COMP_PATH))
    comp_df = _load_csv_safe(str(PHASE_06_COMP_PATH))
    abl_df = _load_csv_safe(str(PHASE_06_ABLATION_PATH))
    sweep_df = _load_csv_safe(str(PHASE_07_SWEEP_PATH))
    sens_df = _load_csv_safe(str(PHASE_07_SENSITIVITY_PATH))

    clf_params = bundle.config.get("best_params", {})
    n_trees = int(clf_params.get("n_estimators", 0))
    max_d = clf_params.get("max_depth", "—")
    size_mb = float(bundle.config.get("artifact_size_bytes", 0)) / (1024.0 * 1024.0)
    p05_meta = _load_json_safe(str(_P05_RF_META_PATH)) or {}
    p05_nodes = int(p05_meta.get("complexity", {}).get("total_nodes", 0))
    rf_clf = bundle.pipeline.named_steps.get("classifier")
    final_nodes = (
        sum(int(est.tree_.node_count) for est in rf_clf.estimators_)
        if hasattr(rf_clf, "estimators_")
        else 0
    )
    node_note = (
        f"Shrank total tree nodes by {(1.0 - final_nodes / p05_nodes) * 100.0:.1f}% "
        f"vs. depth-12 baseline ({size_mb:.2f} MiB)."
        if p05_nodes > 0 and final_nodes > 0
        else f"Compact frozen bundle ({size_mb:.2f} MiB)."
    )
    val_ece_val = float(
        cal_df.loc[cal_df["calibration_method"] == bundle.calibration_method, "ece_10_quantile"]
        .iloc[0]
    ) if cal_df is not None else 0.0

    render_html_widget(
        build_kpi_ledger_html(
            [
                {
                    "label": "Selected estimator",
                    "value": n_trees,
                    "decimals": 0,
                    "suffix": " trees",
                    "note": f"Random Forest · max_depth = {max_d}",
                    "detail": node_note,
                    "progress": 0.85,
                    "color": "#143A5E",
                },
                {
                    "label": "Frozen threshold",
                    "value": float(bundle.threshold),
                    "decimals": 2,
                    "badge": "t*",
                    "note": "Validation F1-optimal cutoff",
                    "detail": "Locked prior to accessing untouched test rows.",
                    "progress": float(bundle.threshold),
                    "color": "#185C45",
                },
                {
                    "label": "Test ECE (10 quantile)",
                    "value": float((p07 or {}).get("test_ece_10_quantile", 0.0)),
                    "decimals": 4,
                    "note": f"Calibration: {bundle.calibration_method} (val {val_ece_val:.4f})",
                    "detail": "Raw probabilities kept; wrappers did not beat 0.0005 Brier gain.",
                    "progress": max(
                        0.1, 1.0 - float((p07 or {}).get("test_ece_10_quantile", 0.01)) * 10.0
                    ),
                    "color": "#246E7D",
                },
            ]
        ),
        alt="Selected model summary metrics",
    )

    if sweep_df is not None:
        sweep_payload = [
            {
                "t": round(float(r["threshold"]), 2),
                "prec": round(float(r["precision"]), 4),
                "rec": round(float(r["recall"]), 4),
                "f1": round(float(r["f1"]), 4),
                "fpr": round(float(r["fpr"]), 4),
                "bacc": round(float(r["balanced_accuracy"]), 4),
                "ppr": round(float(r["predicted_positive_rate"]), 4),
                "tn": int(r["tn"]),
                "fp": int(r["fp"]),
                "fn": int(r["fn"]),
                "tp": int(r["tp"]),
                "c2": round(float(r["hyp_cost_fn2_fp1_per_1k"]), 2),
                "c3": round(float(r["hyp_cost_fn3_fp1_per_1k"]), 2),
                "c5": round(float(r["hyp_cost_fn5_fp1_per_1k"]), 2),
            }
            for _, r in sweep_df.iterrows()
        ]
        scenario_labels = {
            "reference_0_50": "Default",
            "max_f1_primary": "Frozen t* (max F1)",
            "max_balanced_accuracy": "Max Bal. Acc",
            "max_f2_recall_emphasis": "Max F2",
            "hyp_cost_fn2_fp1": "Cost 2:1",
            "hyp_cost_fn5_fp1": "Cost 5:1",
        }
        scenarios: list[dict[str, Any]] = []
        if sens_df is not None:
            for _, sr in sens_df.iterrows():
                sc_id = str(sr["scenario"])
                if sc_id in scenario_labels:
                    scenarios.append({"label": scenario_labels[sc_id], "t": float(sr["threshold"])})
        render_html_widget(
            build_threshold_simulator_html(
                sweep_payload,
                scenarios,
                frozen_threshold=float(bundle.threshold),
                initial_threshold=float(bundle.threshold),
            ),
            alt="Interactive validation threshold and confusion matrix explorer",
        )

        # Accessible Python-side reference slider for exact table lookup
        with st.expander("Accessible exact-row lookup (validation set)"):
            inspect_t = st.slider(
                "Inspect validation threshold",
                min_value=0.05,
                max_value=0.85,
                value=float(bundle.threshold),
                step=0.01,
                key="inspect_threshold_slider",
            )
            match = sweep_df.iloc[(sweep_df["threshold"] - inspect_t).abs().argsort()[:1]].iloc[0]
            render_metric_ledger(
                [
                    ("Precision", f"{float(match['precision']):.4f}", f"t = {inspect_t:.2f}"),
                    (
                        "Recall",
                        f"{float(match['recall']):.4f}",
                        f"FNR = {float(match['fnr']):.4f}",
                    ),
                    ("F1-score", f"{float(match['f1']):.4f}", f"FPR = {float(match['fpr']):.4f}"),
                    (
                        "Flagged",
                        f"{float(match['predicted_positive_rate']) * 100.0:.1f}%",
                        f"{int(match['predicted_positive_count']):,} of 4,500",
                    ),
                ]
            )

    if comp_df is not None:
        render_section_heading(
            "Optimization & feature ablation explorer",
            "Switch metrics to inspect Phase 05 → Phase 06 gains, overfitting drop, and ablation.",
        )
        comp_payload = [
            {
                "label": str(r["pair_label"]),
                "b_roc": float(r["baseline_roc_auc"]),
                "o_roc": float(r["optimized_roc_auc"]),
                "b_pr": float(r["baseline_pr_auc"]),
                "o_pr": float(r["optimized_pr_auc"]),
                "b_brier": float(r["baseline_brier"]),
                "o_brier": float(r["optimized_brier"]),
                "b_gap": float(r["baseline_gap_pr_auc"]),
                "o_gap": float(r["optimized_gap_pr_auc"]),
            }
            for _, r in comp_df.iterrows()
        ]
        abl_payload: list[dict[str, Any]] = []
        if abl_df is not None:
            for _, r in abl_df.iterrows():
                abl_payload.append(
                    {
                        "id": str(r["ablation_id"]),
                        "family": str(r["family"]),
                        "enc": str(r["tree_pay_encoding"]),
                        "n": int(r["input_feature_count"]),
                        "val_pr": float(r["val_pr_auc"]),
                        "val_roc": float(r["val_roc_auc"]),
                        "cv_pr": float(r["cv_pr_auc_mean"]),
                    }
                )
        render_html_widget(
            build_model_comparison_html(comp_payload, abl_payload),
            alt="Interactive baseline versus optimized comparison and ablation chart",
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
            ("PR-AUC", "pr_auc"),
            ("F1 (Class 1)", "f1"),
            ("Recall (TPR)", "recall"),
            ("Precision", "precision"),
            ("Balanced acc.", "balanced_accuracy"),
            ("Accuracy", "accuracy"),
            ("Specificity", "specificity"),
            ("MCC", "mcc"),
            ("Brier (↓)", "brier_score"),
        ):
            ci = cis.get(key, {})
            rows.append(
                [
                    label,
                    f"{vm[key]:.4f}" if key in vm else "—",
                    f"{tm[key]:.4f}",
                    f"[{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]" if ci else "—",
                    f"{tr[key]:.4f}",
                ]
            )
        render_data_table(
            ["Metric", "Val (0.29)", "Test (0.29)", "95% CI", "Ref (0.50)"],
            rows,
            numeric_cols={1, 2, 3, 4},
            strong_cols={0, 2},
            nowrap_cols={0},
            caption=(
                f"Test confusion at t* = {bundle.threshold:.2f}: "
                f"TN = {tm['tn']:,}, FP = {tm['fp']:,}, FN = {tm['fn']:,}, TP = {tm['tp']:,}. "
                f"95% intervals from 2,000 stratified bootstrap resamples."
            ),
        )

    if cal_df is not None:
        render_section_heading(
            "Probability calibration check (validation set)",
            "Uncalibrated RF probabilities were kept (neither wrapper improved Brier >= 0.0005).",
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
            ["Method", "Mean p", "Brier", "Log loss", "ECE", "ROC-AUC"],
            cal_rows,
            numeric_cols={1, 2, 3, 4, 5},
            strong_cols={0},
            caption="Validation observed base rate: 0.2211.",
        )

    render_section_heading(
        "Locked diagnostic curves (Phase 07 untouched test set)",
        "Tabbed full-width views keep every curve crisp and readable.",
    )
    t_roc, t_pr, t_cm, t_cal = st.tabs(
        ["ROC curve", "Precision-recall", "Confusion matrix", "Calibration"]
    )
    for tab_obj, fname, cap in (
        (t_roc, "final_test_roc_curve.png", "Untouched test ROC curve (AUC = 0.7813)"),
        (t_pr, "final_test_pr_curve.png", "Untouched test precision-recall curve (0.5576)"),
        (t_cm, "final_test_confusion_matrix.png", "Locked test confusion matrix at t* = 0.29"),
        (t_cal, "final_test_calibration_curve.png", "Reliability diagram and score histogram"),
    ):
        fpath = PHASE_07_VIS_DIR / fname
        with tab_obj:
            if fpath.is_file():
                st.image(str(fpath), caption=cap, width="stretch")

    with st.expander("View frozen hyperparameters and excluded columns"):
        st.json(bundle.config.get("best_params", {}))
        st.caption(
            "Excluded columns never passed to the estimator: ID, default_payment_next_month, "
            "SEX, EDUCATION, MARRIAGE, AGE."
        )


def _render_explainability_page() -> None:
    render_page_header(
        "Explainability",
        "Interactive validation findings showing which financial signals drive risk estimates, "
        "using grouped permutation masking and exact pure-NumPy Saabas decomposition.",
        meta_label="Evaluation split",
        meta_value="Validation (n = 4,500)",
    )

    saabas_meta = _load_json_safe(str(SAABAS_VALIDATION_PATH))
    if saabas_meta:
        raw_err = float(saabas_meta["max_additivity_error"])
        sci = f"{raw_err:.2e}"
        mant_str, exp_str = sci.split("e")
        n_trees = int(saabas_meta.get("n_estimators", 0))
        render_html_widget(
            build_kpi_ledger_html(
                [
                    {
                        "label": "Validation sample",
                        "value": float(saabas_meta["n_samples"]),
                        "decimals": 0,
                        "note": "Test set remained untouched",
                        "progress": 1.0,
                        "color": "#143A5E",
                    },
                    {
                        "label": "Root prior",
                        "value": float(saabas_meta["base_value"]) * 100.0,
                        "decimals": 2,
                        "suffix": "%",
                        "note": "Mean tree root probability",
                        "progress": float(saabas_meta["base_value"]),
                        "color": "#246E7D",
                    },
                    {
                        "label": "Max additivity error",
                        "value": float(mant_str),
                        "decimals": 2,
                        "suffix": f"e{exp_str}",
                        "note": f"Exact across all {n_trees} trees",
                        "detail": f"Exact value: {sci}",
                        "progress": 0.99,
                        "color": "#185C45",
                    },
                ]
            ),
            alt="Explainability validation summary metrics",
        )

    render_callout(
        "Methodology & non-causal note:",
        "The optional shap package is not installed here, so exact pure-NumPy Saabas tree-path "
        "decomposition and 10-repeat permutation importance are used. Saabas assigns greedy "
        "split-path deltas (unlike coalition-averaged TreeSHAP). Findings reflect associative "
        "model reliance, not causal causes or legal adverse-action reason codes.",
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
            "Correlated feature families & sibling masking",
            "White inner bar shows sum of individual drops; full bar shows joint shuffle drop.",
        )
        if grp_df is not None:
            ind_map: dict[str, float] = {}
            if fi_df is not None:
                for _, fr in fi_df.iterrows():
                    ind_map[str(fr["feature"])] = float(fr["perm_pr_auc_mean"])
            grp_payload: list[dict[str, Any]] = []
            for _, r in grp_df.sort_values("pr_auc_drop_mean", ascending=False).iterrows():
                members = [m.strip() for m in str(r["features"]).split(",") if m.strip()]
                ind_sum = sum(ind_map.get(m, 0.0) for m in members)
                grp_payload.append(
                    {
                        "label": FAMILY_DISPLAY_NAMES.get(
                            str(r["feature_group"]), str(r["feature_group"])
                        ),
                        "n": int(r["n_features"]),
                        "drop": float(r["pr_auc_drop_mean"]),
                        "sd": float(r["pr_auc_drop_std"]),
                        "ind_sum": ind_sum,
                        "members": members,
                    }
                )
            render_html_widget(
                build_grouped_masking_html(grp_payload),
                alt="Grouped permutation importance and sibling masking chart",
            )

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
                ["Feature family", "Count", "PR-AUC drop", "ROC-AUC drop"],
                g_rows,
                numeric_cols={1, 2, 3},
                strong_cols={0},
            )

    with tab_ind:
        render_section_heading(
            "Top individual features (multi-method comparison)",
            "Switch ranking method to verify agreement on the top 5 repayment-history signals.",
        )
        if fi_df is not None:
            fi_payload = [
                {
                    "feat": str(r["feature"]),
                    "label": FEATURE_DISPLAY_NAMES.get(str(r["feature"]), str(r["feature"])),
                    "pr": float(r["perm_pr_auc_mean"]),
                    "pr_sd": float(r["perm_pr_auc_std"]),
                    "roc": float(r["perm_roc_auc_mean"]),
                    "roc_sd": float(r["perm_roc_auc_std"]),
                    "mdi": float(r["mdi_impurity_importance"]),
                    "saabas": float(r["saabas_mean_abs_contrib"]),
                    "r_pr": int(r["perm_pr_auc_rank"]),
                    "r_mdi": int(r["mdi_rank"]),
                    "r_saabas": int(r["saabas_rank"]),
                }
                for _, r in fi_df.iterrows()
            ]
            render_html_widget(
                build_feature_ranking_html(fi_payload),
                alt="Top 12 individual features ranked across four methods",
            )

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
                ["#", "Label", "Field", "PR drop", "ROC drop", "MDI #", "Saabas |Δ|"],
                f_rows,
                numeric_cols={0, 3, 4, 5, 6},
                strong_cols={1},
                mono_cols={2},
                nowrap_cols={1},
                caption=(
                    "MDI reflects training-set entropy impurity; held-out permutation PR-AUC "
                    "is preferred for correlated continuous features."
                ),
            )

    with tab_cases:
        render_section_heading(
            "Anonymized validation case studies",
            "Six illustrative validation accounts (true positives, false alarms, missed defaults).",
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
                ["Case", "Row ref", "Predicted p", "Pred / Actual", "Outcome"],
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
            drvs = _format_drivers_payload(
                case["top_risk_increasing_features"], case["top_risk_decreasing_features"]
            )
            n_feats = int((saabas_meta or {}).get("n_features", 43))
            render_html_widget(
                build_saabas_waterfall_html(
                    drvs,
                    base_value=float(case["base_value"]),
                    predicted_prob=float(case["predicted_probability"]),
                    title=f"{case['case_id']} local contributions ({bucket})",
                    other_count=max(0, n_feats - len(drvs)),
                ),
                alt=f"Local feature contribution chart for case {case['case_id']}",
            )

        last_res = st.session_state.get("last_prediction")
        if isinstance(last_res, PredictionResult) and last_res.base_value is not None:
            render_section_heading(
                "Current session assessment",
                "Local driver breakdown for the most recent Credit Assessment you ran.",
            )
            s_drvs = _format_drivers_payload(
                last_res.top_risk_increasing, last_res.top_risk_decreasing
            )
            n_feats_s = int((saabas_meta or {}).get("n_features", 43))
            render_html_widget(
                build_saabas_waterfall_html(
                    s_drvs,
                    base_value=last_res.base_value,
                    predicted_prob=last_res.probability,
                    title="Your latest Credit Assessment drivers",
                    other_count=max(0, n_feats_s - len(s_drvs)),
                ),
                alt="Local feature contributions for latest session assessment",
            )


def _render_fairness_page() -> None:
    render_page_header(
        "Fairness & Responsible AI",
        "Read-only subgroup audit of frozen Phase 07 predictions across demographic attributes "
        "excluded from model training.",
        meta_label="Audit basis",
        meta_value="Test (n = 4,500) · t* = 0.29",
    )

    render_callout(
        "Core finding — excluding demographics does not guarantee fairness:",
        "Correlated financial inputs act as indirect proxies. Persistent disparities remain across "
        "EDUCATION (DPR = 0.7215 test, 0.6717 val; FPR gap = 6.2 pp) and AGE_BAND (recall gap = "
        "10.2 pp test). No single fairness metric certifies equitable lending.",
        tone="caution",
    )

    disp_df = _load_csv_safe(str(FAIRNESS_DISPARITY_PATH))
    met_df = _load_csv_safe(str(FAIRNESS_METRICS_PATH))

    if disp_df is not None:
        raw_disp = disp_df.loc[disp_df["grouping_type"].isin(["raw", "banded_raw"])].copy()
        render_section_heading(
            "Powered-group disparity comparison (test vs. validation)",
            "Switch disparity metric; dark bar = Test, gray bar = Validation.",
        )
        disp_payload = [
            {
                "split": str(r["split"]),
                "attr": str(r["attribute"]),
                "n_grp": int(r["n_powered_groups"]),
                "dpd": float(r["demographic_parity_diff"]),
                "dpr": float(r["demographic_parity_ratio"]),
                "eod": float(r["equal_opportunity_diff"]),
                "fpr": float(r["fpr_diff"]),
                "cal": float(r["calibration_gap_range"]),
            }
            for _, r in raw_disp.iterrows()
        ]
        render_html_widget(
            build_disparity_chart_html(disp_payload),
            alt="Subgroup disparity comparison across Test and Validation",
        )

        d_rows = [
            [
                str(r["split"]).capitalize(),
                str(r["attribute"]),
                str(int(r["n_powered_groups"])),
                f"{float(r['demographic_parity_diff']):.3f}",
                f"{float(r['demographic_parity_ratio']):.3f}",
                f"{float(r['equal_opportunity_diff']):.3f}",
                f"{float(r['fpr_diff']):.3f}",
                f"{float(r['calibration_gap_range']):.3f}",
            ]
            for _, r in raw_disp.iterrows()
        ]
        render_data_table(
            ["Split", "Attribute", "Grp", "DPD", "DPR", "EOD", "FPR gap", "Calib"],
            d_rows,
            numeric_cols={2, 3, 4, 5, 6, 7},
            strong_cols={1},
            nowrap_cols={0, 1},
            caption=(
                "DPD = flag-rate diff (0 ideal); DPR = min/max adverse flag-rate ratio "
                "(1.0 equal, 0.80 contextual); EOD = recall (TPR) gap; Calib = gap range."
            ),
        )

    if met_df is not None:
        render_section_heading(
            "Group-level audit explorer (untouched test & validation)",
            "Both chart and table update together; hover any bar for exact 95% Wilson CIs.",
        )
        ctrl_l, ctrl_r = st.columns([1.3, 1.0], gap="medium")
        with ctrl_l:
            attr_choice = st.selectbox(
                "Select demographic attribute to inspect",
                options=["EDUCATION", "AGE_BAND", "SEX", "MARRIAGE"],
                index=0,
                key="fairness_attr_select",
            )
        with ctrl_r:
            split_choice = st.radio(
                "Audit split",
                options=["test", "validation"],
                format_func=lambda s: (
                    "Test (n = 4,500)" if s == "test" else "Validation (n = 4,500)"
                ),
                horizontal=True,
                key="fairness_split_radio",
            )
        split_label = (
            "Test (n = 4,500)" if split_choice == "test" else "Validation (n = 4,500)"
        )
        sub_all = met_df.loc[
            (met_df["attribute"] == attr_choice)
            & (met_df["grouping_type"].isin(["raw", "banded_raw"]))
        ].copy()

        if not sub_all.empty:
            grp_payload: list[dict[str, Any]] = []
            for _, r in sub_all.iterrows():
                g_name = str(r["group"])
                grp_payload.append(
                    {
                        "split": str(r["split"]),
                        "group": g_name,
                        "short": _SHORT_GROUP_LABELS.get(g_name, g_name),
                        "n": int(r["n"]),
                        "pos": int(r["n_pos"]),
                        "neg": int(r["n_neg"]),
                        "absent": bool(r["absent_in_split"]),
                        "small": bool(r["small_sample_flag"]),
                        "prev": None if pd.isna(r["default_prevalence"])
                        else float(r["default_prevalence"]),
                        "prev_lo": 0.0 if pd.isna(r["prev_ci_low"]) else float(r["prev_ci_low"]),
                        "prev_hi": 0.0 if pd.isna(r["prev_ci_high"])
                        else float(r["prev_ci_high"]),
                        "ppr": None if pd.isna(r["predicted_default_rate"])
                        else float(r["predicted_default_rate"]),
                        "ppr_lo": 0.0 if pd.isna(r["ppr_ci_low"]) else float(r["ppr_ci_low"]),
                        "ppr_hi": 0.0 if pd.isna(r["ppr_ci_high"]) else float(r["ppr_ci_high"]),
                        "fpr": None if pd.isna(r["fpr"]) else float(r["fpr"]),
                        "fpr_lo": 0.0 if pd.isna(r["fpr_ci_low"]) else float(r["fpr_ci_low"]),
                        "fpr_hi": 0.0 if pd.isna(r["fpr_ci_high"]) else float(r["fpr_ci_high"]),
                        "tpr": None if pd.isna(r["recall_tpr"]) else float(r["recall_tpr"]),
                        "tpr_lo": 0.0 if pd.isna(r["tpr_ci_low"]) else float(r["tpr_ci_low"]),
                        "tpr_hi": 0.0 if pd.isna(r["tpr_ci_high"]) else float(r["tpr_ci_high"]),
                    }
                )
            render_html_widget(
                build_fairness_explorer_html(
                    grp_payload,
                    attribute=attr_choice,
                    split_label=split_label,
                    active_split=split_choice,
                ),
                alt=f"Subgroup fairness default and error rates for {attr_choice}",
            )

            sub_active = sub_all.loc[sub_all["split"] == split_choice].copy()
            g_rows = []
            for _, r in sub_active.iterrows():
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
                g_name = str(r["group"])
                short_lbl = _SHORT_GROUP_LABELS.get(g_name, g_name)
                if small and not absent:
                    short_lbl = f"{short_lbl} *"
                g_rows.append(
                    [
                        short_lbl,
                        f"{int(r['n']):,} ({int(r['n_pos'])}/{int(r['n_neg'])})",
                        status,
                        "—" if absent else f"{float(r['default_prevalence']) * 100.0:.1f}%",
                        "—" if absent else f"{float(r['predicted_default_rate']) * 100.0:.1f}%",
                        "—"
                        if absent or pd.isna(r["recall_tpr"])
                        else f"{float(r['recall_tpr']) * 100.0:.1f}%",
                        "—" if absent or pd.isna(r["fpr"]) else f"{float(r['fpr']) * 100.0:.1f}%",
                        "—"
                        if absent or pd.isna(r["calibration_gap"])
                        else f"{float(r['calibration_gap']):+.3f}",
                    ]
                )
            render_data_table(
                ["Subgroup", "n (p/n)", "Sample", "Obs.", "Pred.", "Recall", "FPR", "Calib"],
                g_rows,
                numeric_cols={1, 3, 4, 5, 6, 7},
                strong_cols={0},
                nowrap_cols={0, 1, 2},
                caption=(
                    f"Showing {split_label}. Asterisks (*) mark small-sample groups "
                    "(n < 100 or pos/neg < 20). Calib = mean predicted probability minus observed."
                ),
            )

    render_equal_panel_pair(
        (
            "Appropriate educational uses",
            '<ul class="crs-list">'
            "<li>Studying end-to-end, leakage-safe credit-risk ML pipelines.</li>"
            "<li>Demonstrating calibration, thresholding, and explainability trade-offs.</li>"
            "<li>Discussing proxy discrimination and the impossibility theorem in class.</li>"
            "</ul>",
        ),
        (
            "Prohibited uses",
            '<ul class="crs-list">'
            "<li>Approving, declining, pricing, or restricting real credit or loans.</li>"
            "<li>Generating consumer credit scores or legal adverse-action notices.</li>"
            "<li>Applying 2005 Taiwan thresholds to modern or non-Taiwan cohorts.</li>"
            "</ul>",
        ),
    )

    with st.expander("Metric glossary (plain-language definitions)"):
        render_data_table(
            ["Term", "Meaning"],
            [
                [
                    "Demographic Parity Difference (DPD)",
                    "Difference between highest and lowest subgroup flagging rates.",
                ],
                [
                    "Demographic Parity Ratio (DPR)",
                    "Lowest flagging rate ÷ highest (1.0 = equal; 0.80 is contextual).",
                ],
                [
                    "Equal Opportunity Difference (EOD)",
                    "Difference in Recall (TPR) — whether true defaults are caught evenly.",
                ],
                [
                    "False Positive Rate (FPR)",
                    "Share of non-defaults mistakenly flagged as higher risk.",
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
        "Provenance, technical architecture, licensing, privacy posture, and repository map "
        "for the CodeAlpha Machine Learning Internship (ML-01).",
        meta_label="Code license",
        meta_value="MIT (data: CC BY 4.0)",
    )

    col_l, col_r = st.columns([1.22, 1.0], gap="large")
    with col_l:
        render_section_heading("Project background")
        st.markdown(
            '<p class="crs-prose">'
            "<strong>CodeAlpha_CreditScoringModel</strong> was engineered as a ten-phase project "
            "for the CodeAlpha Machine Learning Internship, gated by checksum checks, exploratory "
            "analysis, leakage-safe splitting, optimization, locked one-shot test evaluation, "
            "explainability, fairness auditing, and interactive delivery."
            "</p>"
            '<p class="crs-prose">'
            "AI-assisted engineering and auditing tools were used transparently in line with "
            "internship disclosure practices; every metric, checksum, and test suite was run "
            "and verified directly on the repository."
            "</p>",
            unsafe_allow_html=True,
        )
        render_section_heading("Privacy & artifact security")
        st.markdown(
            '<ul class="crs-list">'
            "<li><strong>Stateless local runtime:</strong> zero DB, auth, uploads, or logging.</li>"
            "<li><strong>SHA-256 verified loading:</strong> bundle checked before joblib.load.</li>"
            "<li><strong>Offline-safe UI:</strong> zero external JS or font CDN calls; "
            "crisp system typography fallback.</li>"
            "<li><strong>Telemetry disabled:</strong> stats turned off in config.toml.</li>"
            "</ul>",
            unsafe_allow_html=True,
        )

    with col_r:
        render_section_heading("Attribution & stack")
        render_data_table(
            ["Item", "Details"],
            [
                ["Author", "Shreyansh Tripathi (@Shreyansh-Dev369)"],
                ["Dataset", "UCI Credit Card Clients (ID: 350)"],
                ["Citation", "Yeh & Lien (2009), ESWA"],
                ["DOI", "10.24432/C55S3H"],
                ["Licenses", "MIT code · CC BY 4.0 dataset"],
                ["Stack", "Python 3.14, sklearn 1.10, Streamlit 1.69"],
                ["Model", f"{bundle.experiment_id} (v{bundle.model_version})"],
                ["QA & CI", "Ruff · Mypy · Pytest · GitHub Actions"],
            ],
            strong_cols={0},
            nowrap_cols={0},
        )

    render_section_heading(
        "Interactive repository map",
        "Filter key modules, frozen artifacts, audits, and documentation.",
    )
    render_html_widget(
        build_deliverables_map_html(
            [
                {
                    "cat": "App",
                    "path": "app.py",
                    "desc": "6-page Credit Risk Studio Streamlit entry point.",
                },
                {
                    "cat": "App",
                    "path": "src/app/design_tokens.py",
                    "desc": "3-layer CSS tokens, slim sidebar, motion safety & responsive rules.",
                },
                {
                    "cat": "App",
                    "path": "src/app/interactive_widgets.py",
                    "desc": "Animated gauge, live preview, sparkline, Saabas waterfall & pipeline.",
                },
                {
                    "cat": "App",
                    "path": "src/app/interactive_analytics.py",
                    "desc": "Zero-lag threshold simulator, masking bars & fairness explorer.",
                },
                {
                    "cat": "ML",
                    "path": "src/features/ & src/preprocessing/",
                    "desc": "24 stateless engineered features & leakage-safe 70/15/15 pipelines.",
                },
                {
                    "cat": "ML",
                    "path": "src/explainability/ & src/fairness/",
                    "desc": "Exact pure-NumPy Saabas decomposition & Wilson CI fairness audit.",
                },
                {
                    "cat": "Models",
                    "path": "models/final/",
                    "desc": "Frozen Joblib bundle, SHA-256 config, schema & test evaluation lock.",
                },
                {
                    "cat": "Reports",
                    "path": "reports/model_card.md",
                    "desc": "20-section Model Card grounded in locked untouched test metrics.",
                },
                {
                    "cat": "Reports",
                    "path": "reports/fairness/fairness_audit.md",
                    "desc": "Subgroup disparity audit with powered vs. small-sample caveats.",
                },
                {
                    "cat": "Docs",
                    "path": "docs/design_system.md",
                    "desc": "v2 token architecture, contrast checks, and component specs.",
                },
                {
                    "cat": "ML",
                    "path": "notebooks/03_exploratory_data_analysis.ipynb",
                    "desc": "Executed 31-cell EDA notebook (0 errors, 0 unexecuted).",
                },
                {
                    "cat": "QA",
                    "path": "tests/ & .github/workflows/ci.yml",
                    "desc": "Automated Pytest suite, Ruff, Mypy, and CI checks.",
                },
            ]
        ),
        alt="Filterable repository deliverable map",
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
