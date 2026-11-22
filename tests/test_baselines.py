"""Evaluation baselines (spec §5.3): fixed-weight portfolios, rule-based pipeline, view ablation, scoring."""

from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd
import pytest

from app.agents.optimizer import build_accounts
from app.fixtures import load_persona
from app.graph.build import NODES, run
from app.schemas import AgentName, FolioState, View
from app.tools.market_inputs import load_market_inputs
from app.tools.optimize import AccountInput
from eval.baselines import (
    BASELINES,
    backtest_stats,
    compare,
    rebalance_to,
    target_date_fund,
    three_fund_weights,
)

BEFORE_OPTIMIZER = [
    "sanitize",
    "cashflow",
    "advisor_plan",
    "approve_plan",
    "exposure",
    "risk_pre",
    "vehicle_scout",
    "equity_analyst",
]


@cache
def researched(persona_id: str) -> FolioState:
    state = FolioState.from_persona(load_persona(persona_id))
    for name in BEFORE_OPTIMIZER:
        state = state.model_copy(update=NODES[name](state))
    return state


@cache
def final(persona_id: str) -> FolioState:
    return run(load_persona(persona_id))


def by_name(results):
    return {r.name: r for r in results}


def test_three_fund_is_age_in_bonds_with_60_40_stocks():
    assert three_fund_weights(30) == pytest.approx({"VTI": 0.42, "VXUS": 0.28, "BND": 0.30})
    assert three_fund_weights(95)["BND"] == 0.9  # capped


def test_target_date_fund_picks_nearest_vintage():
    assert target_date_fund(2061) == ("VLXVX", 2065)
    assert target_date_fund(2031) == ("VFIFX", 2050)


def test_rebalance_reaches_target_and_sells_in_the_ira_before_the_taxable_account():
    inputs = load_market_inputs(["VTI", "BND"])
    accounts = [
        AccountInput("tax", {"VTI": 50_000, "CASH": 0}, taxable=True, sell_tax_rate={"VTI": 0.10}),
        AccountInput("ira", {"VTI": 50_000, "CASH": 0}),
    ]
    res = rebalance_to({"VTI": 0.6, "BND": 0.4}, accounts, inputs)
    assert res.weights["VTI"] == pytest.approx(0.6, abs=1e-5) and res.weights["BND"] == pytest.approx(0.4, abs=1e-5)
    sells = {(t.account_id, t.ticker): t.dollars for t in res.trades if t.dollars < 0}
    assert sells == {("ira", "VTI"): pytest.approx(-40_000, abs=1)}  # all selling done tax-free
    assert res.est_tax == pytest.approx(0, abs=0.01)


def test_compare_scores_every_baseline_on_the_same_money():
    results = by_name(compare(final("near_term_purchase")))
    assert set(results) == set(BASELINES)
    dn = results["do_nothing"]
    assert dn.turnover == 0 and dn.est_tax == 0 and dn.trades == []
    for r in results.values():
        assert sum(r.weights.values()) == pytest.approx(1.0, abs=1e-4)
        assert r.cvar_95 is not None and r.volatility >= 0
        assert r.drawdown_tolerance == 0.15  # the user's own limit, not a veto-tightened one
    assert results["sixty_forty"].weights == pytest.approx({"VTI": 0.6, "BND": 0.4}, abs=1e-4)
    row = results["foliomind"].row("near_term_purchase")
    assert row["persona"] == "near_term_purchase" and row["label"] == "FolioMind (final proposal)"


def test_foliomind_row_matches_the_proposal():
    state = final("mid_career")
    fm = by_name(compare(state, include=("foliomind",)))["foliomind"]
    assert fm.est_tax == pytest.approx(state.proposal.total_tax_cost, abs=1.0)
    assert fm.turnover == pytest.approx(state.proposal.turnover, abs=1e-3)


def test_baselines_report_broken_user_constraints():
    results = by_name(compare(researched("employer_concentrated"), include=("do_nothing", "sixty_forty")))
    assert "employer-cap" in results["do_nothing"].violated_user  # holding only AAPL breaks the 10% cap
    assert not results["do_nothing"].goals_met
    assert results["sixty_forty"].goals_met


def test_tax_unaware_optimizer_pays_at_least_as_much_tax():
    results = by_name(compare(researched("mid_career"), include=("rule_based", "tax_unaware")))
    assert results["tax_unaware"].est_tax >= results["rule_based"].est_tax - 1.0


def _with_view(state: FolioState, view: View) -> FolioState:
    shortlist = state.vehicle_shortlist.model_copy(update={"views": [view]})
    return state.model_copy(update={"vehicle_shortlist": shortlist})


def test_view_ablation_identical_without_views_and_different_with_one():
    # new_grad: no binding constraint holds VTI/VXUS in place (for near_term_purchase the drawdown limit binds and
    # a view barely moves the weights, which is itself a finding the ablation should report).
    state = researched("new_grad")
    no_views = state.model_copy(
        update={
            "equity_reports": [r.model_copy(update={"views": []}) for r in state.equity_reports],
            "vehicle_shortlist": state.vehicle_shortlist.model_copy(update={"views": []}),
        }
    )
    same = by_name(compare(no_views, include=("rule_based", "bl_with_views")))
    assert same["rule_based"].weights == pytest.approx(same["bl_with_views"].weights, abs=1e-6)

    bullish = View(
        id="vti-up", kind="relative", long=["VTI"], short=["VXUS"], expected_return=0.05, confidence=0.6,
        rationale="test", source_agent=AgentName.VEHICLE_SCOUT,
    )  # fmt: skip
    diff = by_name(compare(_with_view(no_views, bullish), include=("rule_based", "bl_with_views")))
    from app.tools.market_inputs import asset_class_of

    def us_stocks(weights):  # the view may be expressed through VTI or a cheaper same-exposure fund from the scan
        return sum(w for t, w in weights.items() if t != "CASH" and asset_class_of(t) == "us_equity")

    assert us_stocks(diff["bl_with_views"].weights) > us_stocks(diff["rule_based"].weights) + 1e-3
    assert diff["bl_with_views"].expected_return_views > diff["bl_with_views"].expected_return_prior


def test_backtest_stats_by_hand():
    r = pd.DataFrame({"A": [0.10, -0.50, 0.20], "B": [0.0, 0.0, 0.0]})
    stats = backtest_stats({"A": 0.5, "CASH": 0.5}, r, periods_per_year=3)
    wealth = np.cumprod([1.05, 0.75, 1.10])
    assert stats["total_return"] == pytest.approx(wealth[-1] - 1)
    assert stats["annual_return"] == pytest.approx(wealth[-1] - 1)  # exactly one "year"
    assert stats["max_drawdown"] == pytest.approx(1 - 0.75)


def test_accounts_exclude_reserves():
    state = researched("near_term_purchase")
    accounts, _ = build_accounts(state, load_market_inputs(state.all_tickers))
    total_cash = sum(a.holdings.get("CASH", 0) for a in accounts)
    assert total_cash <= state.cashflow.investable_now + 1e-6
