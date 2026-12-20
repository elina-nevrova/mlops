from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_app_renders_example_report():
    app = AppTest.from_file(str(APP), default_timeout=60).run()

    assert not app.exception
    assert not app.error
    labels = [metric.label for metric in app.metric]
    assert labels.count("Объектов") == 2
    assert "PSI по классам" in labels
    assert len(app.get("vega_lite_chart")) >= 2
