"""Optimizer agent node (merge #8): veto -> constraint, formulation, market inputs, proposal, sizing."""

from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd
import pytest

from app.agents import optimizer as opt_agent
from app.agents.optimizer import (
    Formulation,
    FormulationChoice,
    apply_penalties,
    build_run,
    optimizer_node,
    rule_formulation,
    solved_run,
    validate_choice,
    veto_constraints,
)
from app.fixtures import list_personas, load_persona
from app.graph.build import NODES
from app.report.sizing import funding_sources, size_positions
from app.schemas import (
    AgentName,
    Constraint,
    ConstraintKind,
    FolioState,
    ProposedTrades,
    RiskTolerance,
    Severity,
    Trade,
    TradeAction,
    Veto,
)
from app.tools import market_inputs as mi
from app.tools.optimize import CASH, OptConstraint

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
def _prepared(persona_id: str) -> FolioState:
    state = FolioState.from_persona(load_persona(persona_id))
    for name in BEFORE_OPTIMIZER:
        state = state.model_copy(update=NODES[name](state))
    return state


def prepared(persona_id: str, **update) -> FolioState:
    return _prepared(persona_id).model_copy(update=update, deep=True)


def apply(state: FolioState, update: dict) -> FolioState:
    return state.model_copy(update=update)


def proposal(weights: dict[str, float]) -> ProposedTrades:
    return ProposedTrades(
        round=1, objective="mean_variance", target_weights=weights, expected_return=0.05, expected_volatility=0.1,
        turnover=0.0, total_tax_cost=0.0,
    )  # fmt: skip


def vetoed(persona_id: str, veto: Veto, weights: dict[str, float]) -> FolioState:
    state = prepared(persona_id, negotiation_round=1, proposal=proposal(weights))
    risk_post = state.risk_pre.model_copy(update={"stage": "post", "veto": veto})
    return state.model_copy(update={"risk_post": risk_post})


# ---------------------------------------------------------------------------
# Veto -> constraint
# ---------------------------------------------------------------------------


def test_veto_cap_is_parsed_into_a_hard_position_cap():
    state = vetoed(
        "mid_career", Veto(kind="risk", reason="NVDA too large", required_changes=["cap NVDA at 5%"]), {"NVDA": 0.1}
    )
    [c] = veto_constraints(state)
    expected = (ConstraintKind.MAX_POSITION_WEIGHT, "NVDA", 0.05, True, "risk")
    assert (c.kind, c.ticker, c.value, c.hard, c.source) == expected
    assert c.id == "veto-r1-1"


def test_veto_drawdown_is_parsed():
    v = Veto(kind="suitability", reason="too risky", required_changes=["keep worst drawdown under 15.5%"])
    [c] = veto_constraints(vetoed("mid_career", v, {"VOO": 0.9}))
    assert c.kind == ConstraintKind.MAX_DRAWDOWN and c.value == pytest.approx(0.155)


def test_veto_naming_a_constraint_tightens_it_by_20_percent():
    v = Veto(kind="risk", reason="over the limit", constraint_ids=["dd", "not-a-constraint"])
    [c] = veto_constraints(vetoed("mid_career", v, {"VOO": 0.9}))
    assert c.kind == ConstraintKind.MAX_DRAWDOWN and c.value == pytest.approx(0.2 * 0.8)


def test_generic_risk_veto_caps_the_largest_single_stock():
    v = Veto(kind="risk", reason="Reduce single-stock weight", required_changes=["Reduce single-stock weight"])
    [c] = veto_constraints(vetoed("mid_career", v, {"MSFT": 0.08, "NVDA": 0.09, "VOO": 0.5, CASH: 0.33}))
    assert c.ticker == "NVDA" and c.value == pytest.approx(0.09 * 0.8)


def test_generic_veto_without_stocks_tightens_drawdown_instead_of_capping_a_fund():
    v = Veto(kind="risk", reason="too much risk")
    [c] = veto_constraints(vetoed("near_retirement", v, {"BND": 0.6, "VXUS": 0.2, CASH: 0.2}))
    assert c.kind == ConstraintKind.MAX_DRAWDOWN and c.value == pytest.approx(0.12 * 0.8)


def test_no_veto_no_constraints():
    assert veto_constraints(prepared("mid_career")) == []


# ---------------------------------------------------------------------------
# Formulation
# ---------------------------------------------------------------------------


def _soft(*ids: str) -> list[OptConstraint]:
    return [OptConstraint(i, "max_turnover", 0.2, hard=False) for i in ids]


def test_rules_pick_objective_from_profile():
    state = prepared("mid_career")
    assert rule_formulation(state, [], state.constraints).objective == "mean_variance"
    short = state.profile.model_copy(update={"investment_horizon_years": 2})
    assert rule_formulation(state.model_copy(update={"profile": short}), [], []).objective == "min_variance"
    old = state.profile.model_copy(update={"age": 66})
    assert rule_formulation(state.model_copy(update={"profile": old}), [], []).objective == "income"
    cons = state.profile.model_copy(update={"risk_tolerance": RiskTolerance.CONSERVATIVE})
    assert rule_formulation(state.model_copy(update={"profile": cons}), [], []).risk_multiplier == 2.0


def test_default_relax_order_puts_system_defaults_first_then_later_user_goals():
    state = prepared("mid_career")  # user order: ef, house, dd, tax, turnover
    order = rule_formulation(state, _soft("tax", "turnover", "default-fund-cap"), state.constraints).relax_order
    assert order == ["default-fund-cap", "turnover", "tax"]


def test_model_choice_is_validated():
    fallback = Formulation("mean_variance", 1.0, ["a", "b", "c"], "rules")
    choice = FormulationChoice(
        objective="income", risk_multiplier=9.0, relax_order=["c", "zzz", "c"], rationale="**Steady** <b>income</b>"
    )
    f = validate_choice(choice, fallback)
    assert (f.objective, f.risk_multiplier, f.relax_order, f.mode) == ("income", 3.0, ["c", "a", "b"], "llm")
    assert f.rationale == "Steady income"


class _FakeLLM:
    def __init__(self, answer):
        self.answer = answer

    def with_structured_output(self, _schema):
        return self

    def invoke(self, _messages):
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def test_llm_formulation_used_when_valid_and_rules_on_failure():
    state = prepared("mid_career")
    rules = Formulation("mean_variance", 1.0, ["tax"], "rules")
    good = _FakeLLM(FormulationChoice(objective="min_variance", risk_multiplier=1.5, relax_order=["tax"]))
    assert opt_agent.llm_formulation(state, _soft("tax"), rules, False, good).objective == "min_variance"
    broken = _FakeLLM(RuntimeError("API down"))
    assert opt_agent.llm_formulation(state, _soft("tax"), rules, False, broken) is rules


def test_penalties_double_along_relax_order_and_tax_is_per_dollar():
    cs = [*_soft("a", "b"), OptConstraint("t", "max_tax_cost", 100, hard=False), OptConstraint("h", "max_turnover", 1)]
    apply_penalties(cs, ["a", "b", "t"], total_value=50_000)
    pen = {c.id: c.penalty for c in cs}
    assert pen["a"] == 1.0 and pen["b"] == 2.0 and pen["t"] == pytest.approx(4.0 / 50_000)
    assert pen["h"] == 10.0  # hard constraints keep the default (unused)


# ---------------------------------------------------------------------------
# Market inputs
# ---------------------------------------------------------------------------


def test_assumed_covariance_is_valid():
    tickers = ["VTI", "VOO", "BND", "AAPL", "NVDA", "SGOV"]
    cov = mi.assumed_cov(tickers)
    assert np.allclose(cov, cov.T)
    assert np.linalg.eigvalsh(cov.to_numpy()).min() > -1e-12
    assert cov.loc["VTI", "VTI"] == pytest.approx(0.16**2, rel=1e-3)
    assert cov.loc["AAPL", "NVDA"] / np.sqrt(cov.loc["AAPL", "AAPL"] * cov.loc["NVDA", "NVDA"]) == pytest.approx(
        0.55, abs=0.02
    )


def test_reference_weights_sum_to_one_and_split_classes():
    w = mi.reference_weights(["VTI", "VOO", "BND", "QQQ"], market_caps={})
    assert w.sum() == pytest.approx(1.0)
    assert w["VTI"] == pytest.approx(w["VOO"])
    assert w["QQQ"] == 0.0  # repackaged class: implied return comes through the covariance


def test_rolling_scenarios_compound():
    daily = pd.DataFrame({"A": [0.1, 0.1, -0.5, 0.0]})
    out = mi.rolling_scenarios(daily, horizon_days=2, step_days=2)
    assert out["A"].tolist() == pytest.approx([1.1 * 1.1 - 1, 0.5 * 1.0 - 1])


def test_offline_inputs_fall_back_to_labelled_assumptions():
    inputs = mi.load_market_inputs(["VTI", "BND", "XYZ"])
    assert inputs.uses_assumptions
    assert any("covariance" in a for a in inputs.assumed)
    assert any(s.is_placeholder and s.name == "market_assumptions" for s in inputs.sources)
    assert inputs.prices["XYZ"] == 100.0 and inputs.asset_class["XYZ"] == "technology_stocks"
    assert inputs.scenarios.shape == (500, 3)


def test_real_history_gives_ledoit_wolf_and_rolling_scenarios(monkeypatch):
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2021-01-01", periods=700).strftime("%Y-%m-%d")

    def fake_history(tickers, start, end):
        rows = {}
        for t in tickers:
            closes = 100 * np.cumprod(1 + rng.normal(0.0003, 0.01, len(dates)))
            rows[t] = [{"Date": d, "Close": float(c)} for d, c in zip(dates, closes, strict=True)]
        return rows, [mi.tool_source("fake history")]

    monkeypatch.setattr(mi, "_fetch_history", fake_history)
    mi._load.cache_clear()
    try:
        inputs = mi.load_market_inputs(["VTI", "BND"])
    finally:
        mi._load.cache_clear()
    assert not any("covariance" in a for a in inputs.assumed)
    assert not any("prices" in a for a in inputs.assumed)
    assert inputs.cov.loc["VTI", "VTI"] == pytest.approx(0.01**2 * 252, rel=0.25)
    assert len(inputs.scenarios) == len(range(62, 699, 5))


# ---------------------------------------------------------------------------
# The node
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("persona_id", list_personas())
def test_node_produces_a_consistent_proposal(persona_id):
    state = prepared(persona_id)
    update = optimizer_node(state)
    p = update["proposal"]
    assert update["negotiation_round"] == 1 and p.round == 1
    assert "constraints" not in update  # no veto in round 1
    assert p.objective in opt_agent.OBJECTIVE_LABELS
    assert sum(p.target_weights.values()) == pytest.approx(1.0, abs=1e-3)
    investment_accounts = {a.id for a in state.accounts if a.type != "cash"}
    assert {t.account_id for t in p.trades} <= investment_accounts
    assert all(t.dollars >= 100 and t.shares > 0 for t in p.trades)
    sells = {(t.account_id, t.ticker): t.dollars for t in p.trades if t.action == TradeAction.SELL}
    for (aid, ticker), dollars in sells.items():  # never sell more than is held
        acct = next(a for a in state.accounts if a.id == aid)
        held = sum(lot.shares for lot in acct.lots if lot.ticker == ticker)
        assert held > 0 and dollars / (held * mi.load_market_inputs([ticker]).prices[ticker]) <= 1 + 1e-6
    assert p.total_tax_cost == pytest.approx(sum(t.est_tax_cost for t in p.trades), abs=0.05)
    known = {c.id for c in solved_run(apply(state, update)).problem.constraints}
    assert set(p.binding_constraints) | set(p.relaxed_constraints) <= known
    assert all(f.agent == AgentName.OPTIMIZER for f in update["activity"])
    assert any("assumed market inputs" in f.title for f in update["activity"])  # offline: labelled


def test_buys_never_exceed_investable_cash_plus_sales():
    state = prepared("near_term_purchase")
    p = optimizer_node(state)["proposal"]
    buys = sum(t.dollars for t in p.trades if t.action == TradeAction.BUY)
    sells = sum(t.dollars for t in p.trades if t.action == TradeAction.SELL)
    retirement_cash = sum(a.cash_balance for a in state.accounts if a.type not in ("cash", "taxable"))
    assert buys <= state.cashflow.investable_now + retirement_cash + sells + 1.0


def test_excluded_ticker_is_never_bought():
    state = prepared("near_term_purchase")
    no_vxus = Constraint(id="no-vxus", kind=ConstraintKind.EXCLUDE_TICKER, hard=True, ticker="VXUS", description="x")
    p = optimizer_node(state.model_copy(update={"constraints": [*state.constraints, no_vxus]}))["proposal"]
    assert "VXUS" not in p.target_weights
    assert all(t.ticker != "VXUS" for t in p.trades)


def test_conflicting_hard_constraints_report_the_minimal_set_and_no_trades():
    state = prepared("employer_concentrated")  # AAPL is ~all of the taxable account, with gains
    no_tax = Constraint(id="no-tax", kind=ConstraintKind.MAX_TAX_COST, hard=True, value=0.0, description="No tax")
    update = optimizer_node(state.model_copy(update={"constraints": [*state.constraints, no_tax]}))
    p = update["proposal"]
    assert p.trades == []
    critical = [f for f in update["activity"] if f.severity == Severity.CRITICAL]
    assert critical and "no-tax" in critical[0].constraint_ids
    assert any(cid in critical[0].constraint_ids for cid in ("employer-cap", "risk-cap-AAPL"))


def test_veto_round_adds_constraint_and_the_new_proposal_respects_it():
    veto = Veto(kind="risk", reason="AAPL too concentrated", required_changes=["cap AAPL at 4%"])
    state = vetoed("new_grad", veto, {"AAPL": 0.2, "VTI": 0.8})
    update = optimizer_node(state)
    assert update["negotiation_round"] == 2
    added = [c for c in update["constraints"] if c.source == "risk"]
    assert [(c.ticker, c.value) for c in added] == [("AAPL", 0.04)]
    run = solved_run(apply(state, update))
    w = run.result.weights
    effective = w.get("AAPL", 0) + sum(w.get(f, 0) * h.get("AAPL", 0) for f, h in run.inputs.fund_holdings.items())
    assert effective <= 0.04 + 1e-4
    assert any("Risk veto turned into" in f.title for f in update["activity"])


def test_income_objective_adds_soft_yield_floor():
    state = prepared("near_retirement")
    assert rule_formulation(state, [], state.constraints).objective == "income"
    run = build_run(state)
    income = next(c for c in run.problem.constraints if c.id == "income-target")
    assert not income.hard and income.type == "min_income_yield"


# ---------------------------------------------------------------------------
# Sizing from the cached run
# ---------------------------------------------------------------------------


def test_size_positions_uses_the_solved_problem():
    state = prepared("near_term_purchase")
    state = apply(state, optimizer_node(state))
    buys = {t.ticker for t in state.proposal.trades if t.action == TradeAction.BUY}
    sizings = size_positions(state)
    assert {s.ticker for s in sizings} == buys
    for s in sizings:
        bought = sum(t.dollars for t in state.proposal.trades if t.ticker == s.ticker and t.action == TradeAction.BUY)
        assert s.trade_dollars == pytest.approx(bought, abs=1.0)
        lo, hi = s.near_optimal_range
        assert lo - 1 <= s.dollars <= hi + 1
        assert s.waterfall and s.waterfall[0].name == "Investable cash"
        assert sum(f.dollars for f in s.funding) == pytest.approx(bought, abs=0.05)
        assert all(not (r.binding and r.cap_dollars < s.dollars - 1) for r in s.waterfall)  # binding = AT the cap
        assert any(src.is_placeholder for src in s.sources)  # offline: assumed inputs labelled

    opt_agent._RUNS.clear()  # state reloaded elsewhere: rebuilt from state, same answer
    assert [s.dollars for s in size_positions(state)] == pytest.approx([s.dollars for s in sizings], abs=1.0)


def test_funding_splits_sales_pro_rata_then_cash():
    trades = [
        Trade(account_id="a", ticker="X", action=TradeAction.BUY, dollars=600),
        Trade(account_id="a", ticker="Y", action=TradeAction.BUY, dollars=400),
        Trade(account_id="a", ticker="Z", action=TradeAction.SELL, dollars=500),
    ]
    out = funding_sources(trades, "X")
    assert [(f.source, f.dollars) for f in out] == [("sell:Z", 300.0), ("cash", 300.0)]
