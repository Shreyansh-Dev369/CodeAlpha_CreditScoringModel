"""Phase 09 end-to-end tests using Streamlit AppTest across all 5 pages."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_FILE = str(Path(__file__).resolve().parents[1] / "app.py")


def test_streamlit_all_pages_render_without_exception() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.radio) == 1

    for page_name in (
        "Overview",
        "Credit Default Prediction",
        "Model Information",
        "Explainability",
        "Responsible AI",
    ):
        at.radio[0].set_value(page_name).run()
        assert not at.exception, f"Exception on page {page_name}: {at.exception}"


def test_streamlit_prediction_workflow_valid_and_invalid() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=30).run()
    at.radio[0].set_value("Credit Default Prediction").run()
    assert not at.exception

    # Default valid profile submission -> renders Prediction Output & probability
    at.button[0].click().run()
    assert not at.exception
    assert any("Prediction Output" in m.value for m in at.markdown)

    # Invalid LIMIT_BAL = 0 -> rejected with clean error message (no stack trace)
    at.number_input[0].set_value(0.0)
    at.button[0].click().run()
    assert not at.exception
    assert any("LIMIT_BAL" in e.value for e in at.error)
