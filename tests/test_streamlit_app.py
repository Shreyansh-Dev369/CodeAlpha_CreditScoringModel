"""End-to-end Streamlit AppTest suite for Credit Risk Studio (6 pages & interactions)."""

from __future__ import annotations

from pathlib import Path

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

    # Default valid profile submission -> renders Assessment report & probability
    at.button[0].click().run()
    assert not at.exception
    assert any("Assessment report" in m.value for m in at.markdown)
    assert any("Threshold-based classification" in m.value for m in at.markdown)

    # Synthetic Example B preset -> higher estimated default risk
    at.selectbox[0].set_value("Synthetic Example B — Recent & Prior Delays").run()
    at.button[0].click().run()
    assert not at.exception
    assert any("65.85%" in m.value for m in at.markdown)
    assert any("Higher estimated default risk" in m.value for m in at.markdown)

    # Invalid LIMIT_BAL = 0 -> rejected with clean callout error (no stack trace)
    at.number_input[0].set_value(0.0)
    at.button[0].click().run()
    assert not at.exception
    assert any("LIMIT_BAL" in m.value for m in at.markdown)


def test_streamlit_interactive_explorers_work() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=30).run()

    # Model Insights threshold slider (read-only explorer)
    at.radio[0].set_value("Model Insights").run()
    assert not at.exception
    assert len(at.slider) == 1
    at.slider[0].set_value(0.40).run()
    assert not at.exception

    # Explainability case selector
    at.radio[0].set_value("Explainability").run()
    assert not at.exception
    assert len(at.selectbox) == 1

    # Fairness & Responsible AI attribute selector
    at.radio[0].set_value("Fairness & Responsible AI").run()
    assert not at.exception
    assert len(at.selectbox) == 1
    at.selectbox[0].set_value("AGE_BAND").run()
    assert not at.exception
    assert any("AGE_BAND" in m.value for m in at.markdown)
