from pathlib import Path

from streamlit.testing.v1 import AppTest

from app.fixtures import list_personas
from app.schemas import RiskTolerance
from ui.report import REPORT_TABS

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
        assert len(at.tabs) == 9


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
    at = AppTest.from_file(APP, default_timeout=180).run()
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
    assert len(at.tabs) == 9


def test_stopping_at_the_plan_shows_no_recommendation():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.checkbox[0].check().run()
    at.sidebar.button[0].click().run()
    next(b for b in at.button if b.label == "Stop here").click().run()
    assert not at.exception
    assert any("Stopped from the dashboard" in w.value for w in at.warning)


def test_blocked_recommendation_is_explained(monkeypatch):
    monkeypatch.setattr("app.graph.human.guardrail_failures", lambda state: ["Risk veto still standing (test)"])
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.selectbox[0].select("cash_constrained").run()
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert any("Blocked by guardrails" in w.value for w in at.warning)


def test_review_screen_shows_the_full_report_before_the_decision():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.selectbox[0].select("new_grad").run()
    at.sidebar.checkbox[0].check().run()
    at.sidebar.button[0].click().run()
    next(b for b in at.button if b.label == "Approve plan").click().run()
    assert not at.exception
    assert [t.label for t in at.tabs] == list(REPORT_TABS)
    assert any(m.label == "Emergency fund" for m in at.metric)
    assert any(b.label == "Accept" for b in at.button)


def test_what_if_alternative_can_be_tested_from_the_results():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.selectbox[0].select("new_grad").run()
    at.sidebar.button[0].click().run()
    next(s for s in at.selectbox if s.label == "Fund").select("AAPL").run()
    next(b for b in at.button if b.label == "Test it").click().run()
    assert not at.exception
    assert any("risk-cap-AAPL" in e.value or "AAPL" in e.value for e in at.error)


def test_results_offer_pdf_reports():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.selectbox[0].select("new_grad").run()
    at.sidebar.button[0].click().run()
    assert not at.exception
    labels = [b.proto.label for b in at.get("download_button")]
    assert any("Portfolio review" in x for x in labels) and any("Agent analysis" in x for x in labels)


def test_profile_form_changes_what_the_agents_receive():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.selectbox[0].select("new_grad").run()
    next(s for s in at.select_slider if s.label == "Risk tolerance").set_value(RiskTolerance.AGGRESSIVE).run()
    next(m for m in at.multiselect if m.label == "Lean towards").set_value(["Technology"]).run()
    at.sidebar.button[0].click().run()
    assert not at.exception
    state = at.session_state["result"]
    assert state.profile.risk_tolerance == RiskTolerance.AGGRESSIVE
    assert state.profile.preferences.preferred_sectors == ["Technology"]
    assert any(c.id == "pref-lean-technology" for c in state.constraints)


def test_ask_foliomind_answers_with_tools():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.sidebar.selectbox[0].select("new_grad").run()
    at.sidebar.button[0].click().run()
    next(b for b in at.button if b.label == "Why was this recommended?").click().run()
    assert not at.exception
    from ui.chat import _key

    history = at.session_state[_key(at.session_state["result"])]
    assert history[-1]["role"] == "assistant" and history[-1]["tools"]
    assert history[-1]["tools"][0][0].startswith("review_summary")
