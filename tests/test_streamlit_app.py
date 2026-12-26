"""End-to-end Streamlit AppTest and widget tests for Credit Risk Studio (v2)."""

from __future__ import annotations

from pathlib import Path

from src.app.interactive_analytics import (
    build_deliverables_map_html,
    build_disparity_chart_html,
    build_fairness_explorer_html,
    build_feature_ranking_html,
    build_grouped_masking_html,
    build_model_comparison_html,
    build_threshold_simulator_html,
)
from src.app.interactive_widgets import (
    build_kpi_ledger_html,
    build_overview_simulator_html,
    build_pipeline_explorer_html,
    build_risk_gauge_html,
    build_saabas_waterfall_html,
    build_scenario_benchmark_html,
    build_six_month_sparkline_html,
    format_feature_value_human,
    safe_json_for_script,
)
from streamlit.testing.v1 import AppTest

APP_FILE = str(Path(__file__).resolve().parents[1] / "app.py")

EXPECTED_PAGES = (
    "Overview",
    "Credit Assessment",
    "Model Insights",
    "Explainability",
    "Fairness & Responsible AI",
    "About the Project",
)


def test_streamlit_all_pages_render_without_exception() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.radio) == 1

    for page_name in EXPECTED_PAGES:
        at.radio[0].set_value(page_name).run()
        assert not at.exception, f"Exception on page {page_name}: {at.exception}"


def test_streamlit_prediction_workflow_valid_and_invalid() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=30).run()
    at.radio[0].set_value("Credit Assessment").run()
    assert not at.exception
    # Initial dropdown matches pre-filled Example A
    assert at.selectbox[0].value == "Synthetic Example A — Active, On-Time Profile"

    # Default valid profile submission -> renders Assessment report & probability
    run_btn = next(b for b in at.button if b.label == "Run risk assessment")
    run_btn.click().run()
    assert not at.exception
    assert any("Assessment report" in m.value for m in at.markdown)
    assert any("6.59%" in m.value for m in at.markdown)

    # Modify LIMIT_BAL directly -> stale-input notice appears immediately
    at.number_input[0].set_value(500_000.0).run()
    assert not at.exception
    assert any("Inputs changed:" in m.value for m in at.markdown)

    # Switch to Example B after dirty edit -> clears stale report & submits 60,000 cleanly (65.85%)
    at.selectbox[0].set_value("Synthetic Example B — Recent & Prior Delays").run()
    assert at.number_input[0].value == 60_000.0
    assert not any("Assessment report" in m.value for m in at.markdown)
    run_btn = next(b for b in at.button if b.label == "Run risk assessment")
    run_btn.click().run()
    assert not at.exception
    assert any("65.85%" in m.value for m in at.markdown)
    assert any("Higher estimated default risk" in m.value for m in at.markdown)

    # Reset button restores Example A & clears previous report
    reset_btn = next(b for b in at.button if b.label == "Reset inputs")
    reset_btn.click().run()
    assert not at.exception
    assert at.selectbox[0].value == "Synthetic Example A — Active, On-Time Profile"
    assert at.number_input[0].value == 200_000.0
    assert not any("Assessment report" in m.value for m in at.markdown)

    # Invalid LIMIT_BAL = 0 -> rejected with clean callout error (no stack trace)
    at.number_input[0].set_value(0.0).run()
    run_btn = next(b for b in at.button if b.label == "Run risk assessment")
    run_btn.click().run()
    assert not at.exception
    assert any("LIMIT_BAL" in m.value for m in at.markdown)


def test_streamlit_interactive_explorers_work() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=30).run()

    # Model Insights threshold slider (exact row lookup)
    at.radio[0].set_value("Model Insights").run()
    assert not at.exception
    assert len(at.slider) == 1
    at.slider[0].set_value(0.40).run()
    assert not at.exception

    # Explainability case selector
    at.radio[0].set_value("Explainability").run()
    assert not at.exception
    assert len(at.selectbox) == 1

    # Fairness & Responsible AI attribute & synced split selector
    at.radio[0].set_value("Fairness & Responsible AI").run()
    assert not at.exception
    assert len(at.selectbox) == 1
    assert len(at.radio) == 2
    at.selectbox[0].set_value("AGE_BAND").run()
    assert not at.exception
    at.radio(key="fairness_split_radio").set_value("validation").run()
    assert not at.exception
    assert any("Validation (n = 4,500)" in m.value for m in at.markdown)
    assert any("AGE_BAND" in m.value for m in at.markdown)
    assert not any(">Vali<" in m.value for m in at.markdown)


def test_chart_correctness_and_regression_guards() -> None:
    # Waterfall reconciles residual & never clamps negative running steps
    wf_html = build_saabas_waterfall_html(
        [{"label": "PAY_0", "val": "Code 2", "c": 0.25}],
        base_value=0.2213,
        predicted_prob=0.6585,
        other_count=42,
    )
    assert "Other features (" in wf_html
    assert "Math.max(0,run+r.c)" not in wf_html

    # Gauge keeps readout below needle hub (y=168 vs needle pivot y=134)
    gauge_html = build_risk_gauge_html(0.6585, 0.29, base_rate=0.2213)
    assert "y='168'" in gauge_html

    # Threshold simulator derives n_neg/n_pos dynamically (zero hardcoded 3505/995)
    ts_html = build_threshold_simulator_html(
        [
            {
                "t": 0.29, "prec": 0.54, "rec": 0.55, "f1": 0.54, "fpr": 0.13,
                "bacc": 0.71, "ppr": 0.23, "tn": 3036, "fp": 469, "fn": 451,
                "tp": 544, "c2": 304.7, "c3": 404.9, "c5": 605.3,
            }
        ],
        [{"label": "Frozen t*", "t": 0.29}],
        frozen_threshold=0.29,
        initial_threshold=0.29,
    )
    assert "3505" not in ts_html and "995" not in ts_html
    assert "r.tn+r.fp" in ts_html and "r.fn+r.tp" in ts_html

    # Feature ablation bar chart starts at 0.0
    mc_html = build_model_comparison_html([], [])
    assert "const minV=0.0" in mc_html

    # Fairness explorer computes dynamic maxPct and uses synced split
    fe_html = build_fairness_explorer_html([], attribute="MARRIAGE", split_label="Test (n = 4,500)")
    assert "Math.ceil(rawMax/20)*20" in fe_html
    assert "zero-collision" not in fe_html

    # Disparity chart updates subtitle dynamically per tab
    dp_html = build_disparity_chart_html([])
    assert "dp-sub" in dp_html and "0.00 = identical flagging rates" in dp_html

    # KPI count-up uses locale thousands separators
    kpi_html = build_kpi_ledger_html(
        [{"label": "Validation sample", "value": 4500, "decimals": 0, "note": "n", "progress": 1.0}]
    )
    assert "toLocaleString" in kpi_html


def test_interactive_widget_safety_and_formatting() -> None:
    assert format_feature_value_human("BILL_AMT1", 54000.0) == "NT$ 54,000"
    assert format_feature_value_human("BILL_AMT2", -1250.0) == "-NT$ 1,250"
    assert format_feature_value_human("utilization_m1", 0.483) == "48.3%"
    assert format_feature_value_human("PAY_0", 2) == "Code 2"
    assert format_feature_value_human("recent_delay_flag", 1) == "Yes"
    assert format_feature_value_human("total_pay_to_bill_ratio", None) == "Imputed"

    injected = safe_json_for_script({"x": "</script><img src=x onerror=alert(1)>"})
    assert "</script>" not in injected
    assert "\\u003c/script\\u003e" in injected

    docs = [
        build_overview_simulator_html(
            [
                {
                    "short": "A",
                    "label": "Test <script>",
                    "summary": "s",
                    "prob": 0.12,
                    "limit": "NT$ 100,000",
                    "delays": "0 / 6",
                    "util": "10%",
                    "drivers": [{"label": "PAY_0", "val": "Code -1", "c": -0.05}],
                }
            ],
            threshold=0.29,
            base_rate=0.2213,
        ),
        build_kpi_ledger_html(
            [{"label": "ROC", "value": 0.7813, "decimals": 4, "note": "n", "progress": 0.78}]
        ),
        build_pipeline_explorer_html(
            [{"idx": "01", "title": "A", "short": "s", "detail": "d", "module": "m", "guard": "g"}]
        ),
        build_six_month_sparkline_html(
            [{"short": "Sep", "label": "Sep", "status": 0, "statusText": "rev",
              "bill": 1000.0, "pay": 500.0}],
            10000.0,
        ),
        build_risk_gauge_html(0.6585, 0.29),
        build_saabas_waterfall_html(
            [{"label": "PAY_0", "val": "Code 2", "c": 0.19}],
            base_value=0.2213,
            predicted_prob=0.6585,
        ),
        build_scenario_benchmark_html(
            [{"label": "Me", "prob": 0.6585, "isMe": True, "isBase": False, "note": "n"}],
            threshold=0.29,
        ),
        build_threshold_simulator_html(
            [
                {
                    "t": 0.29, "prec": 0.54, "rec": 0.55, "f1": 0.54, "fpr": 0.13,
                    "bacc": 0.71, "ppr": 0.23, "tn": 3036, "fp": 469, "fn": 451,
                    "tp": 544, "c2": 304.7, "c3": 404.9, "c5": 605.3,
                }
            ],
            [{"label": "Frozen t*", "t": 0.29}],
            frozen_threshold=0.29,
            initial_threshold=0.29,
        ),
        build_model_comparison_html(
            [
                {
                    "label": "RF (unweighted)", "b_roc": 0.77, "o_roc": 0.78,
                    "b_pr": 0.55, "o_pr": 0.56, "b_brier": 0.14, "o_brier": 0.136,
                    "b_gap": 0.24, "o_gap": 0.05,
                }
            ],
            [
                {
                    "id": "AB-RF", "family": "random_forest", "enc": "ord",
                    "n": 43, "val_pr": 0.55, "val_roc": 0.78, "cv_pr": 0.56,
                }
            ],
        ),
        build_grouped_masking_html(
            [
                {
                    "label": "Repayment", "n": 4, "drop": 0.187, "sd": 0.008,
                    "ind_sum": 0.056, "members": ["max_pay_delay"],
                }
            ]
        ),
        build_feature_ranking_html(
            [
                {
                    "feat": "PAY_0", "label": "Sep status", "pr": 0.064, "pr_sd": 0.006,
                    "roc": 0.014, "roc_sd": 0.001, "mdi": 0.189, "saabas": 0.044,
                    "r_pr": 1, "r_mdi": 1, "r_saabas": 1,
                }
            ]
        ),
        build_fairness_explorer_html(
            [
                {
                    "split": "test", "group": "1: Graduate", "short": "1 · Graduate",
                    "n": 1580, "pos": 320, "neg": 1260, "absent": False, "small": False,
                    "prev": 0.20, "prev_lo": 0.18, "prev_hi": 0.22,
                    "ppr": 0.20, "ppr_lo": 0.18, "ppr_hi": 0.22,
                    "fpr": 0.12, "fpr_lo": 0.10, "fpr_hi": 0.14,
                    "tpr": 0.52, "tpr_lo": 0.46, "tpr_hi": 0.57,
                }
            ],
            attribute="EDUCATION",
        ),
        build_disparity_chart_html(
            [
                {"split": "test", "attr": "EDUCATION", "n_grp": 3,
                 "dpd": 0.077, "dpr": 0.722, "eod": 0.063, "fpr": 0.062, "cal": 0.017},
                {"split": "validation", "attr": "EDUCATION", "n_grp": 3,
                 "dpd": 0.090, "dpr": 0.672, "eod": 0.035, "fpr": 0.063, "cal": 0.040},
            ]
        ),
        build_deliverables_map_html([{"cat": "App", "path": "app.py", "desc": "Entry point"}]),
    ]
    for doc in docs:
        assert "<!doctype html>" in doc
        assert "prefers-reduced-motion" in doc
        assert "https://cdn." not in doc
