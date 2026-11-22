"""What-if isolation, honest evaluation denominators, exports, and UI workflows."""

import json

import pytest
from pydantic import ValidationError

from app.fixtures import load_persona
from app.schemas import FolioState
from eval.harness import csv_report, evaluate, score
from ui.scenarios import effective_limits, fingerprint, scenario


def modified(persona, **overrides):
    args = dict(monthly_savings=2000, monthly_expenses=3500, emergency_months=3, drawdown_tolerance=0.15)
    return scenario(persona, **(args | overrides))


def test_scenario_isolated_and_constraints_follow_profile():
    original = load_persona("new_grad")
    snapshot = original.model_dump_json()
    changed = modified(original)
    assert original.model_dump_json() == snapshot
    assert fingerprint(changed) != fingerprint(original)
    assert changed.profile.emergency_fund_months == 3
    assert next(c.value for c in changed.constraints if c.kind == "emergency_fund") == 3
    assert next(c.value for c in changed.constraints if c.kind == "max_drawdown") == 0.15
    assert changed.profile.planned_purchases == original.profile.planned_purchases
    assert changed.accounts == original.accounts


def test_invalid_scenario_rejected():
    with pytest.raises(ValidationError):
        modified(load_persona("new_grad"), monthly_expenses=0)


def test_missing_guardrails_are_not_passes():
    metrics = score(FolioState.from_persona(load_persona("new_grad")))
    assert not metrics["constraints_passed"]
    assert metrics["unchecked_hard_constraints"]
    assert metrics["verifier_passed"] is None
    assert metrics["stress_within_tolerance"] is None
    assert metrics["token_usage"] is None


def test_failure_retained_and_baseline_failure_does_not_drop_graph_metrics():
    def runner(persona):
        if persona.id == "mid_career":
            raise RuntimeError("private diagnostic")
        return FolioState.from_persona(persona)

    def comparator(state):
        raise ValueError("private baseline diagnostic")

    report = evaluate(["new_grad", "mid_career"], runner=runner, comparator=comparator)
    assert report["summary"]["cases"] == 2
    assert report["summary"]["errors"] == 1
    assert report["summary"]["baseline_errors"] == 1
    assert report["summary"]["constraint_pass_rate"] == 0
    assert report["cases"][0]["metrics"] is not None
    assert "private" not in json.dumps(report)
    assert "mid_career,error" in csv_report(report)


def test_empty_evaluation_has_no_fabricated_rates():
    report = evaluate([], runner=lambda p: None, include_baselines=False)
    assert report["summary"]["verifier_pass_rate"] is None
    assert csv_report(report) == ""


def test_what_if_ui_runs_without_changing_original():
    from streamlit.testing.v1 import AppTest

    from tests.test_ui import APP

    at = AppTest.from_file(APP, default_timeout=300).run()
    at.sidebar.selectbox[0].select("new_grad").run()
    at.sidebar.button[0].click().run()
    original = at.session_state["result"].model_dump_json()
    next(n for n in at.number_input if n.label == "Monthly savings ($)").set_value(1800)
    next(b for b in at.button if b.label == "Compare scenario").click().run()
    assert not at.exception
    assert at.session_state["scenario_result"][2].profile.monthly_savings == 1800
    assert at.session_state["result"].model_dump_json() == original


def test_evaluation_ui_exports(monkeypatch):
    from streamlit.testing.v1 import AppTest

    from tests.test_ui import APP

    report = evaluate(["new_grad"], runner=FolioState.from_persona, include_baselines=False)
    monkeypatch.setattr("ui.workbench.evaluate", lambda **kwargs: report)
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.button[0].click().run()
    next(b for b in at.button if b.label == "Evaluate all personas").click().run()
    assert not at.exception
    assert at.session_state["evaluation_report"]["summary"]["cases"] == 1


@pytest.mark.parametrize("edited", ["not JSON", "{}", "null"])
def test_invalid_constraint_edit_keeps_plan_pending(edited):
    from streamlit.testing.v1 import AppTest

    from tests.test_ui import APP

    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.checkbox[0].check().run()
    at.sidebar.button[0].click().run()
    next(t for t in at.text_area if t.label == "Constraint JSON").set_value(edited)
    next(b for b in at.button if b.label == "Approve plan").click().run()
    assert not at.exception
    assert at.error
    assert at.session_state["pending"]["step"] == "plan"


def test_what_if_defaults_respect_approved_limits():
    persona = load_persona("new_grad")
    next(c for c in persona.constraints if c.kind == "emergency_fund").value = 9
    next(c for c in persona.constraints if c.kind == "max_drawdown").value = 0.125
    assert effective_limits(persona) == (9, 0.125)
