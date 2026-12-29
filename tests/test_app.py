from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def risk(app):
    return float(app.metric[0].value.rstrip("%"))


def test_app_updates_when_inputs_change():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    before = risk(app)

    app.slider[0].set_value(85)
    app.multiselect[0].set_value(["heart_failure"])
    app.checkbox[0].uncheck()
    app.run()
    assert not app.exception
    assert risk(app) > before
    assert "high risk" in app.error[0].value
