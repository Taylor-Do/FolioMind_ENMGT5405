"""Suitability check: historical losses against the user's stated drawdown tolerance."""

import pytest

from app.engines.suitability import check_suitability, drawdown_constraint_ids, drawdown_tolerance, suitability_veto
from app.fixtures import load_persona
from app.schemas import Constraint, ConstraintKind


def test_tolerance_uses_tightest_hard_limit():
    profile = load_persona("new_grad").profile  # states 30%
    constraints = [
        Constraint(id="dd", kind=ConstraintKind.MAX_DRAWDOWN, hard=True, value=0.25, description="Max 25%"),
        Constraint(id="soft", kind=ConstraintKind.MAX_DRAWDOWN, hard=False, value=0.10, description="Prefer 10%"),
    ]
    assert drawdown_tolerance(profile, constraints) == pytest.approx(0.25)
    assert drawdown_tolerance(profile) == pytest.approx(0.30)
    assert drawdown_constraint_ids(constraints) == ["dd"]


def test_limits_added_after_a_risk_veto_are_not_the_users_tolerance():
    # Regression: the optimizer turns a Risk veto into a hard max_drawdown constraint with source "risk".
    # Reading it back as the user's tolerance made each round's veto ask for a tighter limit than the last.
    profile = load_persona("mid_career").profile  # states 20%
    constraints = [
        Constraint(id="dd", kind=ConstraintKind.MAX_DRAWDOWN, hard=True, value=0.20, description="Max 20%"),
        Constraint(
            id="veto-r1-1",
            kind=ConstraintKind.MAX_DRAWDOWN,
            hard=True,
            value=0.12,
            description="Risk veto (round 1)",
            source="risk",
        ),
    ]
    assert drawdown_tolerance(profile, constraints) == pytest.approx(0.20)
    assert drawdown_constraint_ids(constraints) == ["dd"]


def test_persona_constraints():
    persona = load_persona("mid_career")
    assert drawdown_tolerance(persona.profile, persona.constraints) == pytest.approx(0.20)


def test_passes_within_tolerance():
    result = check_suitability(tolerance=0.20, max_drawdown=0.18, stress_loss=0.15, history_start="2015-01-02")
    assert result.passed
    assert result.issues == []


def test_fails_on_historical_drawdown():
    result = check_suitability(tolerance=0.20, max_drawdown=0.31, stress_loss=0.15, history_start="2015-01-02")
    assert not result.passed
    assert result.issues == [
        "This portfolio historically fell 31% at its worst; you said you could tolerate about 20%."
    ]


def test_fails_on_2022_stress_loss():
    result = check_suitability(tolerance=0.20, max_drawdown=0.15, stress_loss=0.25, label="The proposal")
    assert not result.passed
    assert "The proposal would have lost 25% in the 2022 decline (2022-01-03 to 2022-10-12)" in result.issues[0]


def test_short_history_is_flagged_but_judged_on_data():
    result = check_suitability(tolerance=0.30, max_drawdown=0.12, history_start="2021-06-01")
    assert result.passed
    assert len(result.issues) == 1
    assert "Jun 01, 2021" in result.issues[0] and "2020" in result.issues[0] and "2022" not in result.issues[0]


def test_no_data_fails():
    result = check_suitability(tolerance=0.20, max_drawdown=None, stress_loss=None)
    assert not result.passed
    assert "could not be checked" in result.issues[0]


def test_veto_only_when_failed():
    failed = check_suitability(tolerance=0.20, max_drawdown=0.31)
    veto = suitability_veto(failed, 0.20, ["dd"])
    assert veto is not None
    assert veto.kind == "suitability"
    assert veto.constraint_ids == ["dd"]
    assert "20%" in veto.required_changes[0]
    assert suitability_veto(check_suitability(tolerance=0.20, max_drawdown=0.1), 0.20) is None
