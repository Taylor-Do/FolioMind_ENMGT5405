"""Guardrails (Merge #11): deterministic constraint checker, fact-checking verifier, human approvals."""

from functools import cache

import pytest

from app.fixtures import load_persona
from app.graph.build import resume_run, run, start_run
from app.graph.human import approve_recommendation_node, guardrail_failures
from app.guardrails.constraint_checker import check_constraints
from app.guardrails.verifier import Known, figures, match, verify
from app.schemas import (
    Constraint,
    ConstraintKind,
    FolioState,
    RecommendationAction,
    Trade,
    TradeAction,
    Veto,
    View,
)

# ---------------------------------------------------------------------------
# Helpers: real end-to-end states, then change one thing
# ---------------------------------------------------------------------------


@cache
def _final(persona_id: str) -> FolioState:
    return run(load_persona(persona_id))


def final(persona_id: str = "mid_career") -> FolioState:
    return _final(persona_id).model_copy(deep=True)


def with_constraints(state: FolioState, *constraints: Constraint) -> FolioState:
    return state.model_copy(update={"constraints": list(constraints)})


def with_trades(state: FolioState, trades: list[Trade], weights: dict[str, float] | None = None) -> FolioState:
    update = {"trades": trades}
    if weights is not None:
        update["target_weights"] = weights
    return state.model_copy(update={"proposal": state.proposal.model_copy(update=update)})


def with_security() -> FolioState:
    """A final state whose recommendation includes at least one sized security (a buy)."""
    for pid in ("new_grad", "employer_concentrated", "near_term_purchase", "mid_career"):
        state = final(pid)
        if state.recommendation.securities:
            return state
    raise AssertionError("no persona currently recommends a buy")


def status(report, cid):
    return next(s for s in report.statuses if s.constraint_id == cid)


def taxable_id(state: FolioState) -> str:
    return next(a.id for a in state.accounts if a.type.value == "taxable")


# ---------------------------------------------------------------------------
# Constraint checker
# ---------------------------------------------------------------------------


def test_checker_passes_every_persona(persona):
    state = run(persona)
    report = state.constraint_check
    assert report.passed, [s.detail for s in report.statuses if not s.met]
    assert {s.constraint_id for s in report.statuses} == {c.id for c in state.constraints}
    assert all("placeholder check" not in s.detail for s in report.statuses)


def test_checker_marks_optimizer_binding_constraints():
    state = final("mid_career")
    report = check_constraints(state)
    for cid in state.proposal.binding_constraints:
        if any(c.id == cid for c in state.constraints):
            assert status(report, cid).binding


def test_spending_the_emergency_fund_fails():
    state = final("mid_career")
    big_buy = Trade(account_id=taxable_id(state), ticker="VTI", action=TradeAction.BUY, dollars=200_000)
    state = with_trades(state, state.proposal.trades + [big_buy])
    report = check_constraints(state)
    assert not report.passed
    assert not status(report, "ef").met
    assert not status(report, "house").met


def test_buying_an_excluded_ticker_fails():
    state = final("mid_career")
    no_vti = Constraint(id="no-vti", kind=ConstraintKind.EXCLUDE_TICKER, hard=True, ticker="VTI", description="No VTI")
    buy = Trade(account_id=taxable_id(state), ticker="VTI", action=TradeAction.BUY, dollars=500)
    report = check_constraints(with_constraints(with_trades(state, [buy]), no_vti))
    assert not report.passed and "buys $500" in status(report, "no-vti").detail


def test_holding_an_excluded_ticker_without_buying_passes():
    state = final("mid_career")
    no_vti = Constraint(id="no-vti", kind=ConstraintKind.EXCLUDE_TICKER, hard=True, ticker="VTI", description="No VTI")
    report = check_constraints(with_constraints(state, no_vti))
    assert report.passed


def test_position_cap_is_look_through_for_a_company():
    state = final("employer_concentrated")
    weights = dict(state.proposal.target_weights)
    tight = Constraint(
        id="aapl-1", kind=ConstraintKind.MAX_POSITION_WEIGHT, hard=True, value=0.01, ticker="AAPL", description="cap"
    )
    report = check_constraints(with_constraints(state, tight))
    assert not report.passed
    assert "look-through" in status(report, "aapl-1").detail
    assert weights.get("AAPL", 0) > 0.01


def test_soft_constraint_failure_does_not_fail_the_check():
    state = final("mid_career")
    soft = Constraint(id="t", kind=ConstraintKind.MAX_TURNOVER, hard=False, value=0.001, description="tiny turnover")
    report = check_constraints(with_constraints(state, soft))
    assert report.passed and not status(report, "t").met


def test_turnover_tax_and_min_cash_are_recomputed():
    state = final("mid_career")
    cons = [
        Constraint(id="to", kind=ConstraintKind.MAX_TURNOVER, hard=True, value=0.01, description="turnover"),
        Constraint(id="tax", kind=ConstraintKind.MAX_TAX_COST, hard=True, value=1, description="tax"),
        Constraint(id="cash", kind=ConstraintKind.MIN_CASH, hard=True, value=10_000_000, description="cash"),
    ]
    report = check_constraints(with_constraints(state, *cons))
    assert not report.passed
    assert all(not s.met for s in report.statuses)
    assert "Turnover 25.0%" in status(report, "to").detail


def test_unverifiable_hard_constraint_fails_and_custom_is_reported():
    state = final("mid_career")
    cons = [
        Constraint(
            id="energy", kind=ConstraintKind.MAX_SECTOR_WEIGHT, hard=True, value=0.1, sector="Energy", description="e"
        ),
        Constraint(id="note", kind=ConstraintKind.CUSTOM, hard=True, description="Prefer index funds"),
    ]
    report = check_constraints(with_constraints(state, *cons))
    assert not status(report, "energy").met and "not verified" in status(report, "energy").detail
    assert status(report, "note").met and "Advisor" in status(report, "note").detail


def test_no_proposal_fails_hard_constraints():
    state = final("mid_career").model_copy(update={"proposal": None})
    report = check_constraints(state)
    assert not report.passed and all(not s.met for s in report.statuses)


# ---------------------------------------------------------------------------
# Verifier: figures and matching
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, value, kind",
    [
        ("could lose about $1,600", 1600, "dollar"),
        ("a $2.5k buy", 2500, "dollar"),
        ("7.5% of the portfolio", 7.5, "percent"),
        ("1.4 months of expenses", 1.4, "unit"),
    ],
)
def test_figures_are_parsed(text, value, kind):
    (fig,) = figures(text)
    assert fig.value == pytest.approx(value) and fig.kind == kind


def test_years_and_dates_without_units_are_ignored():
    assert figures("a 2022-style decline, merged Nov 20") == []


@pytest.mark.parametrize(
    "text, computed, ok",
    [
        ("$1,600", 1612.4, True),  # written to the nearest $100
        ("$1,612", 1612.4, True),
        ("$1,612", 1650.0, False),
        ("$20,000", 15_000.0, False),  # trailing zeros never loosen past 2.5%
        ("7.5%", 0.0749, True),
        ("7%", 0.0749, True),
        ("8%", 0.0749, False),
        ("lose 22%", 0.22, True),
    ],
)
def test_matching_respects_written_precision(text, computed, ok):
    (fig,) = figures(text)
    assert (match(fig, [Known(computed, "x")]) is not None) is ok


# ---------------------------------------------------------------------------
# Verifier: end to end
# ---------------------------------------------------------------------------


def test_verifier_passes_every_persona(persona):
    state = run(persona)
    assert state.verification.passed, [c for c in state.verification.checks if c.status != "supported"]


def test_real_sizing_explanations_are_grounded():
    state = with_security()
    grounded = [c for c in state.verification.checks if c.claim.startswith("[") and c.status == "supported"]
    assert grounded, "expected sizing sentences with figures"
    assert all("recommendation.securities" in c.evidence or "proposal" in c.evidence for c in grounded)


def test_invented_number_is_unsupported():
    state = final("mid_career")
    rec = state.recommendation.model_copy(update={"summary": "This plan returns 42.7% a year with no risk."})
    report = verify(state.model_copy(update={"recommendation": rec}))
    assert not report.passed
    bad = [c for c in report.checks if c.status == "unsupported"]
    assert any("42.7%" in c.evidence for c in bad)


def test_grounded_number_in_summary_is_supported():
    state = final("mid_career")
    to = state.proposal.turnover
    rec = state.recommendation.model_copy(update={"summary": f"You would trade {to:.0%} of the portfolio."})
    report = verify(state.model_copy(update={"recommendation": rec}))
    check = next(c for c in report.checks if c.claim.startswith("[summary]"))
    assert check.status == "supported" and "proposal.turnover" in check.evidence


@pytest.mark.parametrize(
    "field, value",
    [
        ("target_weights", {"VTI": 1.0}),
        ("expected_return", 0.5),
        ("disclaimer", "Guaranteed returns."),
        ("constraint_statuses", []),
    ],
)
def test_recommendation_fields_must_match_the_tools(field, value):
    state = final("mid_career")
    rec = state.recommendation.model_copy(update={field: value})
    report = verify(state.model_copy(update={"recommendation": rec}))
    assert not report.passed
    assert any(c.status == "contradicted" for c in report.checks)


def test_security_action_must_match_a_trade():
    state = with_security()
    sec = state.recommendation.securities[0].model_copy(update={"action": RecommendationAction.SELL})
    rec = state.recommendation.model_copy(update={"securities": [sec]})
    report = verify(state.model_copy(update={"recommendation": rec}))
    assert any(c.status == "contradicted" and "action 'sell'" in c.claim for c in report.checks)


def test_failed_hard_constraint_fails_verification():
    state = final("mid_career")
    cc = state.constraint_check.model_copy(update={"passed": False})
    report = verify(state.model_copy(update={"constraint_check": cc}))
    assert not report.passed


def test_views_must_respect_caps_and_cite_evidence():
    state = final("mid_career")
    hype = View(
        id="hype",
        kind="absolute",
        long=["NVDA"],
        expected_return=0.9,
        confidence=0.99,
        rationale="to the moon",
        source_agent="equity_analyst",
    )
    shortlist = state.vehicle_shortlist.model_copy(update={"views": [hype]})
    report = verify(state.model_copy(update={"vehicle_shortlist": shortlist}))
    statuses = {c.claim: c.status for c in report.checks if "View hype" in c.claim}
    assert statuses == {
        "View hype (NVDA) is within the caps": "contradicted",
        "View hype cites evidence": "unsupported",
    }


def test_missing_recommendation_fails():
    report = verify(final().model_copy(update={"recommendation": None}))
    assert not report.passed


# ---------------------------------------------------------------------------
# Human approvals
# ---------------------------------------------------------------------------


def test_auto_approve_records_both_steps(persona):
    state = run(persona)
    vetoed = state.risk_post is not None and state.risk_post.veto is not None
    expected = "rejected" if vetoed else "auto_approved"
    assert [(a.step, a.status) for a in state.approvals] == [("plan", "auto_approved"), ("recommendation", expected)]


def test_unresolved_risk_veto_blocks_the_recommendation():
    state = final("mid_career")
    veto = Veto(kind="suitability", reason="test: too risky for this investor")
    state = state.model_copy(update={"risk_post": state.risk_post.model_copy(update={"veto": veto})})
    reasons = guardrail_failures(state)
    assert any("veto still standing" in r and "too risky" in r for r in reasons)
    (record,) = approve_recommendation_node(state)["approvals"]
    assert record.status == "rejected" and "veto" in record.note


def test_vetoed_personas_are_blocked_end_to_end(persona):
    state = run(persona)
    if state.risk_post.veto is None:
        pytest.skip("Risk accepted this persona's proposal")
    assert state.negotiation_round == 3
    assert state.approvals[-1].status == "rejected" and "veto" in state.approvals[-1].note


def test_failed_guardrails_block_the_recommendation():
    state = final("mid_career")
    state = state.model_copy(update={"verification": state.verification.model_copy(update={"passed": False})})
    assert guardrail_failures(state)
    update = approve_recommendation_node(state)
    (record,) = update["approvals"]
    assert record.status == "rejected" and "Blocked by guardrails" in record.note


def test_interactive_run_pauses_twice_and_logs_decisions():
    step = start_run(load_persona("new_grad"))
    assert step.pending["step"] == "plan" and step.state.proposal is None
    assert {c["id"] for c in step.pending["constraints"]} == {c.id for c in step.state.constraints}

    step = resume_run(step.thread_id, {"approved": True, "note": "looks right"})
    assert step.pending["step"] == "recommendation"
    assert step.pending["verification_passed"] is True
    assert "never places trades" in step.pending["question"]

    step = resume_run(step.thread_id, {"approved": False, "note": "not now"})
    assert step.done
    assert [(a.step, a.status, a.note) for a in step.state.approvals] == [
        ("plan", "approved", "looks right"),
        ("recommendation", "rejected", "not now"),
    ]


def test_rejecting_the_plan_stops_the_run():
    step = start_run(load_persona("new_grad"))
    step = resume_run(step.thread_id, False)
    assert step.done
    assert step.state.proposal is None and step.state.recommendation is None
    assert step.state.approvals[-1].status == "rejected"


def test_user_can_edit_constraints_at_the_plan_step():
    step = start_run(load_persona("mid_career"))
    edited = step.pending["constraints"] + [
        {"id": "no-nvda", "kind": "exclude_ticker", "hard": True, "ticker": "NVDA", "description": "No NVDA"}
    ]
    step = resume_run(step.thread_id, {"approved": True, "constraints": edited})
    assert "no-nvda" in {c.id for c in step.state.constraints}
    assert "1 added" in step.state.approvals[0].note
    step = resume_run(step.thread_id, True)
    assert step.done
    assert "no-nvda" in {s.constraint_id for s in step.state.constraint_check.statuses}


def test_invalid_constraint_edits_are_ignored():
    step = start_run(load_persona("new_grad"))
    original = {c.id for c in step.state.constraints}
    step = resume_run(step.thread_id, {"approved": True, "constraints": [{"id": "bad", "kind": "max_drawdown"}]})
    user_ids = {c.id for c in step.state.constraints if c.source != "risk"}  # Risk vetoes may add more later
    assert user_ids == original and "bad" not in user_ids
    assert "ignored" in step.state.approvals[0].note


def test_unrecognized_resume_value_is_not_approval():
    step = start_run(load_persona("new_grad"))
    step = resume_run(step.thread_id, "yes")
    assert step.done and step.state.approvals[-1].status == "rejected"


def test_resume_requires_a_paused_run():
    step = start_run(load_persona("new_grad"))
    step = resume_run(step.thread_id, False)
    with pytest.raises(ValueError, match="not waiting"):
        resume_run(step.thread_id, True)


def test_sources_are_required_on_securities():
    state = with_security()
    sec = state.recommendation.securities[0]
    bare = sec.model_copy(update={"sources": [], "sizing": sec.sizing.model_copy(update={"sources": []})})
    rec = state.recommendation.model_copy(update={"securities": [bare]})
    report = verify(state.model_copy(update={"recommendation": rec}))
    assert any(c.status == "unsupported" and "cites a source" in c.claim for c in report.checks)
