from pathlib import Path

from streamlit.testing.v1 import AppTest

from app.fixtures import list_personas

APP = str(Path(__file__).resolve().parents[1] / "ui" / "app.py")


def test_starter_app_runs_placeholder_graph():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert at.subheader, "recommendation headline should render"


def test_all_profiles_render_and_run():
    at = AppTest.from_file(APP, default_timeout=60).run()
    for persona_id in list_personas():
        at.sidebar.selectbox[0].select(persona_id).run()
        assert not at.exception
        at.sidebar.button[0].click().run()
        assert not at.exception
        assert not at.error
        assert len(at.tabs) == 5


def test_switching_profiles_hides_previous_results():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.button[0].click().run()
    at.sidebar.selectbox[0].select("new_grad").run()
    assert not at.exception
    assert not at.tabs


def test_run_error_is_visible(monkeypatch):
    def fail(persona):
        raise RuntimeError("private diagnostic")

    monkeypatch.setattr("app.graph.build.run", fail)
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert at.error
    assert "private diagnostic" not in at.error[0].value
