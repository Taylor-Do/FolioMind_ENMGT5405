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
        assert len(at.tabs) == 7


def test_switching_profiles_hides_previous_results():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.button[0].click().run()
    at.sidebar.selectbox[0].select("new_grad").run()
    assert not at.exception
    assert not at.tabs


def test_run_error_is_visible(monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("private diagnostic")

    monkeypatch.setattr("app.graph.build.stream_run", fail)
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert at.error
    assert "private diagnostic" not in at.error[0].value


def test_interactive_mode_pauses_for_plan_and_recommendation():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.selectbox[0].select("new_grad").run()
    at.sidebar.checkbox[0].check().run()
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert at.subheader[0].value == "Approve the plan"
    next(b for b in at.button if b.label == "Approve plan").click().run()
    assert not at.exception
    assert at.subheader[0].value == "Review the recommendation"
    next(b for b in at.button if b.label == "Accept").click().run()
    assert not at.exception
    assert len(at.tabs) == 7


def test_stopping_at_the_plan_shows_no_recommendation():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.checkbox[0].check().run()
    at.sidebar.button[0].click().run()
    next(b for b in at.button if b.label == "Stop here").click().run()
    assert not at.exception
    assert any("Stopped from the dashboard" in w.value for w in at.warning)


def test_blocked_recommendation_is_explained():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.selectbox[0].select("cash_constrained").run()
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert any("Blocked by guardrails" in w.value for w in at.warning)
