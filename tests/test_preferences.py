"""User goals and preferences: schema, rules derived from them, and the agents acting on them."""

from datetime import date
from functools import cache

import pytest
from pydantic import ValidationError

from app.engines import preferences as prefs_engine
from app.fixtures import load_persona
from app.graph.build import run
from app.report import insights as ins
from app.schemas import ConstraintKind, FolioState, GoalType, InvestorPreferences, RiskTolerance, TradeAction


def with_prefs(pid: str, profile: dict | None = None, **prefs):
    p = load_persona(pid)
    update = {"preferences": InvestorPreferences(**prefs), **(profile or {})}
    return p.model_copy(update={"profile": p.profile.model_copy(update=update)})


@cache
def ambitious() -> FolioState:
    """A young, aggressive investor who wants tech, 12% a year and $1M by 2033."""
    return run(
        with_prefs(
            "new_grad",
            profile={"risk_tolerance": RiskTolerance.AGGRESSIVE, "max_drawdown_tolerance": 0.5},
            goal_type=GoalType.WEALTH_GROWTH,
            target_annual_return=0.12,
            preferred_sectors=["Technology"],
            target_amount=1_000_000,
            target_date=date(2033, 1, 1),
        )
    )


@cache
def no_tech() -> FolioState:
    return run(with_prefs("mid_career", avoid_sectors=["Technology"], allow_single_stocks=False))


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def test_preferences_default_to_empty_and_existing_personas_are_unchanged():
    assert load_persona("new_grad").profile.preferences.is_empty
    state = run(load_persona("new_grad"))
    assert not [c for c in state.constraints if c.id.startswith(prefs_engine.PREFIX)]


@pytest.mark.parametrize(
    "bad",
    [
        {"preferred_sectors": ["Crypto"]},
        {"preferred_sectors": ["Gold"], "avoid_sectors": ["Gold"]},
        {"target_amount": 100000},  # a target needs a date
        {"target_annual_return": 0.9},
    ],
)
def test_invalid_preferences_are_rejected(bad):
    with pytest.raises(ValidationError):
        InvestorPreferences(**bad)


# ---------------------------------------------------------------------------
# Preferences -> rules
# ---------------------------------------------------------------------------


def test_each_preference_becomes_a_visible_rule():
    state = ambitious()
    rules = {c.id: c for c in state.constraints if c.id.startswith(prefs_engine.PREFIX)}
    assert (
        rules["pref-lean-technology"].kind == ConstraintKind.MIN_SECTOR_WEIGHT
        and not rules["pref-lean-technology"].hard
    )
    assert rules["pref-growth"].kind == ConstraintKind.MIN_EXPECTED_RETURN and rules["pref-growth"].value == 0.12
    assert any("preferences became" in f.title for f in state.activity)


def test_avoided_areas_and_no_stocks_become_never_buy_rules():
    excluded = {c.ticker for c in no_tech().constraints if c.kind == ConstraintKind.EXCLUDE_TICKER}
    assert {"QQQ", "QQQM", "AAPL", "MSFT", "NVDA"} <= excluded


def test_invest_cap_keeps_the_rest_as_cash():
    state = run(with_prefs("near_retirement", invest_amount=10_000))
    rule = next(c for c in state.constraints if c.id == "pref-invest-cap")
    assert rule.value == pytest.approx(state.cashflow.investable_now - 10_000)
    assert state.proposal.target_weights.get("CASH", 0) * ins.portfolio_value(state) >= rule.value - 1


# ---------------------------------------------------------------------------
# Agents act on them
# ---------------------------------------------------------------------------


def test_optimizer_leans_towards_the_preferred_area():
    state = ambitious()
    tech = sum(state.proposal.target_weights.get(t, 0) for t in prefs_engine.sector_tickers("Technology"))
    assert tech >= 0.10 - 1e-4
    from app.agents.advisor import universe_stocks

    best_tech = [t for t in prefs_engine.sector_tickers("Technology") if t in universe_stocks()][:3]
    assert set(best_tech) <= set(state.plan.tickers_to_research)  # today's best-scored tech stocks get researched


def test_unreachable_growth_target_is_relaxed_and_explained():
    state = ambitious()
    status = next(s for s in state.constraint_check.statuses if s.constraint_id == "pref-growth")
    assert not status.met and status.relaxed and state.constraint_check.passed  # soft: the plan still stands
    assert any("aim for at least 12%" in t for t in state.recommendation.tradeoffs)
    assert state.verification.passed


def test_avoided_area_is_never_bought():
    state = no_tech()
    banned = set(prefs_engine.sector_tickers("Technology"))
    assert not [t for t in state.proposal.trades if t.ticker in banned and t.action == TradeAction.BUY]


def test_goal_type_sets_the_optimizer_objective():
    assert run(with_prefs("mid_career", goal_type=GoalType.PRESERVE)).proposal.objective == "min_variance"
    assert ambitious().proposal.objective == "mean_variance"


def test_goal_check_flags_an_out_of_reach_target():
    goal = ins.goal_check(ambitious())
    assert goal.out_of_reach and goal.probability < 0.01 and goal.required_return is None


def test_goal_check_finds_the_growth_needed_for_a_reachable_target():
    state = run(with_prefs("mid_career", target_amount=400_000, target_date=date(2036, 1, 1)))
    goal = ins.goal_check(state)
    assert goal.required_return is not None and 0 < goal.required_return < goal.expected_return
    assert goal.probability > 0.4  # needs 6.5%/yr, the plan expects 7.2%: roughly even odds


def test_reports_include_goals_and_preferences():
    from app.report import latex

    tex = latex.portfolio_review_tex(ambitious())
    assert r"\subsection{Your goals and preferences}" in tex and "Target unlikely" in tex
    assert "Lean towards: Technology" in latex.agent_analysis_tex(ambitious())


# ---------------------------------------------------------------------------
# New asset classes, and the optimizer enforcing the Risk agent's own 2022 measure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("area", "funds"),
    [
        ("Gold", {"IAU", "GLD"}),
        ("Commodities", {"PDBC", "DBC"}),
        ("Municipal bonds (tax-exempt)", {"VTEB", "MUB"}),
        ("Corporate bonds", {"VCIT", "LQD"}),
        ("High-yield bonds", {"USHY", "HYG"}),
        ("Short-term Treasuries", {"VGSH", "SCHO"}),
        ("Long-term Treasuries", {"VGLT", "TLT"}),
    ],
)
def test_new_investment_areas_map_to_curated_funds(area, funds):
    assert funds <= set(prefs_engine.sector_tickers(area))  # plus whatever today's scan found in the area


def test_leaning_towards_gold_buys_gold_and_risk_accepts_it():
    state = run(with_prefs("new_grad", preferred_sectors=["Gold"]))
    gold = sum(state.proposal.target_weights.get(t, 0) for t in ("IAU", "GLD"))
    assert gold >= 0.10 - 1e-4
    assert state.risk_post.veto is None and state.approvals[-1].status == "auto_approved"


def test_a_preference_gives_way_to_an_existing_rule_and_says_so():
    state = run(with_prefs("mid_career", preferred_sectors=["Gold"]))  # this profile trades at most 25%
    status = next(s for s in state.constraint_check.statuses if s.constraint_id == "pref-lean-gold")
    assert status.relaxed and 0 < state.proposal.target_weights.get("IAU", 0) < 0.10
    assert any("Gold" in t for t in state.recommendation.tradeoffs)


def test_every_persona_passes_risk_in_one_round(persona):
    """The optimizer limits the same 2022 replay the Risk agent checks, so no veto loop is needed."""
    state = run(persona)
    assert state.risk_post.veto is None and state.negotiation_round == 1
    limits = [c.value for c in state.constraints if c.kind == ConstraintKind.MAX_DRAWDOWN]
    assert state.risk_post.stress_test.portfolio_loss <= min(limits) + 1e-3
