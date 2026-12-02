"""Dashboard v3 data layer (app/report/insights.py) and figures (ui/charts.py).

Every number the dashboard draws must reconcile with what the graph computed: allocations add up to the portfolio,
money flows add up to the trades, sold lots add up to the sales, the comparison's volatility matches the proposal.
"""

from functools import cache

import pytest

from app.fixtures import list_personas, load_persona
from app.graph.build import run
from app.report import insights as ins
from app.schemas import Constraint, ConstraintKind, FolioState, TradeAction
from ui import charts


@cache
def _final(pid: str) -> FolioState:
    return run(load_persona(pid))


def final(pid: str) -> FolioState:
    return _final(pid).model_copy(deep=True)


@cache
def comparison(pid: str):
    return ins.comparison(_final(pid))


TRADING = [p for p in list_personas() if _final(p).proposal and _final(p).proposal.trades]


# ---------------------------------------------------------------------------
# Health and cash
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pid", list_personas())
def test_health_metrics_come_from_the_state(pid):
    state = final(pid)
    m = {x.key: x for x in ins.health(state)}
    if state.risk_pre and state.risk_post:
        assert m["vol"].before == state.risk_pre.annual_volatility
        assert m["vol"].after == state.risk_post.annual_volatility
        assert m["stress"].after == state.risk_post.stress_test.portfolio_loss_dollars
    assert m["tax"].after == state.proposal.total_tax_cost
    assert m["savings_rate"].after == pytest.approx(state.profile.monthly_savings * 12 / state.profile.annual_income)
    assert 0 <= m["ef_months"].after <= m["ef_months"].target + 1e-9


def test_concentration_falls_for_the_employer_stock_persona():
    m = {x.key: x for x in ins.health(final("employer_concentrated"))}
    assert m["concentration"].before > 0.8 and m["concentration"].after == pytest.approx(0.10, abs=1e-3)
    assert m["single_stocks"].after < m["single_stocks"].before


@pytest.mark.parametrize("pid", list_personas())
def test_cash_waterfall_adds_up_to_investable_now(pid):
    state = final(pid)
    steps = ins.cash_today(state)
    assert steps[0].kind == "absolute" and steps[-1].kind == "absolute"
    assert sum(s.amount for s in steps[:-1]) == pytest.approx(state.cashflow.investable_now, abs=1)
    assert steps[-1].amount == state.cashflow.investable_now


def test_monthly_budget_adds_up():
    state = final("new_grad")
    steps = ins.monthly_budget(state)
    assert sum(s.amount for s in steps[:-1]) == pytest.approx(state.profile.monthly_savings)


# ---------------------------------------------------------------------------
# Allocation, stress, flows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pid", TRADING)
def test_allocation_before_and_after_add_up_to_the_portfolio(pid):
    state = final(pid)
    df = ins.allocation(state)
    V = ins.portfolio_value(state)
    assert df["before"].sum() == pytest.approx(V, rel=1e-6)
    assert df["after"].sum() == pytest.approx(V, rel=1e-3)
    after = df.groupby("ticker")["after_weight"].sum()
    for t, w in state.proposal.target_weights.items():
        assert after.get(t, 0.0) == pytest.approx(w, abs=2e-3)


@pytest.mark.parametrize("pid", TRADING)
def test_money_flows_match_the_trades(pid):
    state = final(pid)
    links = ins.money_flows(state)
    for t in state.proposal.trades:
        side = f"Buy {t.ticker}" if t.action == TradeAction.BUY else f"Sell {t.ticker}"
        col = "target" if t.action == TradeAction.BUY else "source"
        total = sum(t2.dollars for t2 in state.proposal.trades if t2.ticker == t.ticker and t2.action == t.action)
        assert sum(lk["dollars"] for lk in links if lk[col] == side) == pytest.approx(total, abs=1)


def test_stress_rows_use_the_risk_agent_rates():
    state = final("employer_concentrated")
    df = ins.stress_by_holding(state).set_index("ticker")
    V = ins.portfolio_value(state)
    assert df.loc["AAPL", "before"] == pytest.approx(V * ins.current_weights(state)["AAPL"] * 0.35)
    assert df.loc["AAPL", "after"] < df.loc["AAPL", "before"]


# ---------------------------------------------------------------------------
# Guardrails
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pid", list_personas())
def test_constraint_gauges_agree_with_the_checker(pid):
    state = final(pid)
    rows = {r["id"]: r for r in ins.constraint_gauges(state)}
    assert set(rows) == {c.id for c in state.constraints}
    for s in state.constraint_check.statuses:
        assert rows[s.constraint_id]["met"] == s.met


def test_risk_story_reports_a_standing_veto():
    from app.schemas import Veto

    state = final("mid_career")
    veto = Veto(kind="suitability", reason="test: worst loss above tolerance")
    state = state.model_copy(update={"risk_post": state.risk_post.model_copy(update={"veto": veto})})
    state = state.model_copy(
        update={
            "constraints": [
                *state.constraints,
                state.constraints[0].model_copy(
                    update={"id": "veto-r1-1", "source": "risk", "description": "Risk veto (round 1): test"}
                ),
            ]
        }
    )
    story = ins.risk_story(state)
    assert story["standing"] is not None and not story["approved"] and story["vetoes"]
    assert ins.risk_story(final("new_grad"))["approved"]


# ---------------------------------------------------------------------------
# Comparison and alternatives
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pid", TRADING)
def test_comparison_scores_foliomind_with_the_proposal_volatility(pid):
    comp = comparison(pid)
    fm = comp.option("foliomind")
    # Same assets, but the comparison's assumed covariance is projected to a valid matrix over the much wider
    # universe (curated + today's scan), which shifts volatility slightly.
    assert fm.volatility == pytest.approx(_final(pid).proposal.expected_volatility, abs=6e-3)
    assert {o.name for o in comp.options} >= {"do_nothing", "target_date", "three_fund", "sixty_forty"}
    assert len(comp.frontier_prior) >= 10


@pytest.mark.parametrize("pid", TRADING)
def test_every_curated_fund_is_listed_with_a_reason(pid):
    state = _final(pid)
    comp = comparison(pid)
    tickers = {a.ticker for a in comp.alternatives}
    assert set(ins.instruments()) <= tickers
    chosen = {t for t, w in state.proposal.target_weights.items() if w > 5e-5 and t != "CASH"}
    assert {a.ticker for a in comp.alternatives if a.status == "recommended"} == chosen
    assert all(a.reason for a in comp.alternatives)


def test_same_exposure_funds_point_at_the_fund_in_the_proposal():
    comp = comparison("new_grad")
    itot = next(a for a in comp.alternatives if a.ticker == "ITOT")
    assert itot.status == "not chosen" and "Same exposure as VTI" in itot.reason


def test_excluded_tickers_are_explained_as_the_users_rule():
    state = final("new_grad")
    rule = Constraint(id="no-bnd", kind=ConstraintKind.EXCLUDE_TICKER, hard=True, ticker="BND", description="No BND")
    state = state.model_copy(update={"constraints": [*state.constraints, rule]})
    alts = {a.ticker: a for a in ins.comparison(state).alternatives}
    assert "BND" not in alts or alts["BND"].reason == "Excluded by your own rule."


def test_forcing_a_capped_stock_reports_the_rule_it_breaks():
    res = ins.force_include(final("new_grad"), "AAPL", 0.10)
    assert not res.feasible and "risk-cap-AAPL" in res.conflicts


def test_forcing_a_fund_reports_the_change():
    res = ins.force_include(final("mid_career"), "VXUS", 0.20)
    assert res.feasible and res.forced["weights"].get("VXUS", 0) >= 0.20 - 1e-4
    assert "VXUS" in res.message


# ---------------------------------------------------------------------------
# Future and taxes
# ---------------------------------------------------------------------------


def test_projection_bands_are_ordered_and_reproducible():
    state = final("new_grad")
    opts = {"A": (0.04, 0.15), "B": (0.02, 0.08)}
    p1, p2 = ins.projection(state, opts, years=10), ins.projection(state, opts, years=10)
    assert p1.bands == p2.bands and len(p1.years) == 11
    for band in p1.bands.values():
        assert all(lo <= mid <= hi for lo, mid, hi in zip(band["p10"], band["p50"], band["p90"], strict=True))
    assert p1.delay_months == 9  # $2,700 emergency-fund gap at $308/month


def test_timeline_has_the_rebalance_and_planned_purchases():
    lanes = {e["lane"] for e in ins.timeline(final("mid_career"))}
    assert "Rebalance" in lanes and "House down payment" in lanes


@pytest.mark.parametrize("pid", TRADING)
def test_sold_lots_add_up_to_the_sales(pid):
    state = final(pid)
    lots = ins.tax_detail(state)["lots"]
    for t in state.proposal.trades:
        if t.action != TradeAction.SELL:
            continue
        sold = sum(r["proceeds"] for r in lots if r["ticker"] == t.ticker and r["account"] == t.account_id)
        assert sold == pytest.approx(t.dollars, abs=0.5)
        taxes = {r["sale_tax"] for r in lots if r["ticker"] == t.ticker and r["account"] == t.account_id}
        assert len(taxes) == 1 and taxes.pop() == pytest.approx(t.est_tax_cost, abs=1.0)


def test_trade_rationale_says_whole_portfolio():
    for t in final("new_grad").proposal.trades:
        assert "whole portfolio" in t.rationale or t.rationale.startswith("Sell all")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pal", [charts.LIGHT, charts.DARK])
def test_every_figure_builds(pal):
    state = final("new_grad")
    comp = comparison("new_grad")
    alloc = ins.allocation(state)
    sec = state.recommendation.securities[0]
    proj = ins.projection(state, {"A": (0.04, 0.15)}, years=5)
    figs = [
        charts.emergency_gauge(5.2, 6, pal),
        charts.waterfall(ins.cash_today(state), pal, "Cash"),
        charts.before_after_bars(alloc, "ticker", pal),
        charts.allocation_sunburst(alloc, pal),
        charts.sankey(ins.money_flows(state), pal),
        charts.stress_bars(ins.stress_by_holding(state), pal),
        charts.exposure_bars(*ins.exposure_before_after(state), pal),
        charts.constraint_chart(ins.constraint_gauges(state), pal),
        charts.verification_donut(ins.verification_counts(state), pal),
        charts.sizing_chart(sec.sizing, pal),
        charts.risk_return(comp, False, pal),
        charts.risk_return(comp, True, pal, highlight="VXUS"),
        charts.options_bars(comp, False, pal),
        charts.projection_fan(proj, pal),
        charts.timeline_chart(ins.timeline(state), pal),
        charts.lots_chart(ins.tax_detail(state)["lots"], pal),
    ]
    assert all(f.data for f in figs)


def test_colour_follows_the_asset_class_group():
    assert charts.group_color("Bonds", charts.LIGHT) == charts.LIGHT.series[2]
    assert charts.group_of("International bonds") == charts.group_of("Us bonds") == "Bonds"
    assert len(charts.GROUP_ORDER) <= len(charts.LIGHT.series)
