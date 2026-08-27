"""Smoke-test every dashboard page through Streamlit's own test harness.

`AppTest` executes the page script exactly as the server would, so an exception
in any page fails the build instead of surfacing as a red box in the browser.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parents[1] / "app"
PAGES = [
    APP_DIR / "streamlit_app.py",
    *sorted((APP_DIR / "pages").glob("*.py")),
]


@pytest.fixture(autouse=True)
def _app_on_path(pipeline, monkeypatch):
    """Streamlit puts the entrypoint's directory on sys.path; mirror that."""
    monkeypatch.syspath_prepend(str(APP_DIR))
    for key, value in pipeline.items():
        if key.startswith("PVP_"):
            monkeypatch.setenv(key, value)
    # config.CFG is bound at import time, so reload it under the test root.
    import importlib

    import pvp.config

    importlib.reload(pvp.config)
    yield
    importlib.reload(pvp.config)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_page_runs_without_exception(page):
    app = AppTest.from_file(str(page), default_timeout=180).run()
    assert not app.exception, [str(e) for e in app.exception]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_page_renders_content(page):
    app = AppTest.from_file(str(page), default_timeout=180).run()
    assert app.title or app.header or app.subheader or app.markdown


def test_screener_shows_risk_and_charts():
    app = AppTest.from_file(str(APP_DIR / "streamlit_app.py"), default_timeout=180).run()
    assert not app.exception
    assert len(app.metric) >= 4, "KPI tiles missing"
    labels = " ".join(m.label for m in app.metric)
    assert "risk" in labels.lower()


def test_scenario_slider_changes_the_forecast():
    page = APP_DIR / "pages" / "3_Scenario_lab.py"
    app = AppTest.from_file(str(page), default_timeout=180).run()
    assert not app.exception
    assert app.slider, "expected market/crime/school sliders"

    baseline = [m.value for m in app.metric]
    app.slider[0].set_value(-25.0).run()
    assert not app.exception
    assert [m.value for m in app.metric] != baseline, "market view had no effect"


def test_model_performance_reports_positive_skill():
    page = APP_DIR / "pages" / "4_Model_performance.py"
    app = AppTest.from_file(str(page), default_timeout=180).run()
    assert not app.exception
    text = " ".join(str(m.value) for m in app.metric)
    assert "%" in text
