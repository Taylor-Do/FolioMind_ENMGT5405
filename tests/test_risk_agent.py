"""Risk agent nodes on controlled data: exposure, pre review with caps, post review with structured vetoes.

The data loaders are replaced with small in-memory fakes, so these tests never touch the network and do not
depend on the offline recordings.
"""

import math
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app.agents import risk
from app.fixtures import load_persona
from app.schemas import (
    Constraint,
    ConstraintKind,
    ExposureReport,
    FolioState,
    ProposedTrades,
    Severity,
    Trade,
    TradeAction,
    UnderlyingExposure,
)

PRICES = {"VTI": 300.0, "AAPL": 200.0, "QQQ": 500.0, "VFIFX": 50.0, "NVDA": 100.0, "BND": 70.0, "MSFT": 400.0}
HOLDINGS = {"VTI": {"AAPL": 0.06, "MSFT": 0.05, "NVDA": 0.06}, "QQQ": {"AAPL": 0.09, "NVDA": 0.08}}
PROFILES = {"AAPL": {"sector": "Technology"}, "MSFT": {"sector": "Technology"}, "NVDA": {"sector": "Technology"}}


def fake_market(tickers):
    names = [t for t in tickers if t != "CASH"]
    vol = {"BND": 0.05}
    cov = pd.DataFrame(
        [[(vol.get(a, 0.2) * vol.get(b, 0.2)) * (1.0 if a == b else 0.5) for b in names] for a in names],
        index=names,
        columns=names,
    )
    return SimpleNamespace(
        prices={t: PRICES.get(t, 100.0) for t in names},
        fund_holdings={f: h for f, h in HOLDINGS.items() if f in names},
        cov=cov,
        assumed=[],
        sources=[],
    )


def no_history(tickers):
    return risk.History(pd.DataFrame(), ())


def use_fakes(monkeypatch, history=no_history):
    monkeypatch.setattr(risk, "load_market", fake_market)
    monkeypatch.setattr(risk, "load_history", history)
    monkeypatch.setattr(risk, "load_profile", lambda t: PROFILES.get(t.upper(), {}))


def state_for(persona_id, **updates):
    return FolioState.from_persona(load_persona(persona_id)).model_copy(update=updates)


def proposal(weights, trades=(), rnd=1):
    return ProposedTrades(
        round=rnd,
        objective="max_sharpe",
        trades=list(trades),
        target_weights=weights,
        expected_return=0.05,
        expected_volatility=0.12,
        turnover=0.1,
        total_tax_cost=0.0,
    )


def exposure_report(total, weights, underlying=()):
    return ExposureReport(total_value=total, holdings_weights=weights, top_underlying=list(underlying))


# ---------------------------------------------------------------------------
# exposure node
# ---------------------------------------------------------------------------


def test_exposure_node_values_holdings_and_looks_inside_funds(monkeypatch):
    use_fakes(monkeypatch)
    state = state_for("new_grad")  # VTI 12, AAPL 15, QQQ 3, VFIFX 60; works at Apple
    update = risk.exposure_node(state)
    report = update["exposure"]
    assert report.total_value == pytest.approx(12 * 300 + 15 * 200 + 3 * 500 + 60 * 50)
    assert sum(report.holdings_weights.values()) == pytest.approx(1.0)
    total = report.total_value
    aapl = report.top_underlying[0]
    assert aapl.ticker == "AAPL"
    assert aapl.total_weight == pytest.approx(3000 / total + 3600 / total * 0.06 + 1500 / total * 0.09, rel=1e-4)
    assert report.job_risk_flag is not None and report.job_risk_flag.severity == Severity.CRITICAL
    assert any("VFIFX" in f.title for f in report.findings)  # no look-through data: unavailable, not zero
    assert update["activity"] and set(update) == {"exposure", "activity"}


def test_exposure_node_with_no_holdings(monkeypatch):
    use_fakes(monkeypatch)
    state = state_for("new_grad")
    state = state.model_copy(update={"accounts": [a.model_copy(update={"lots": []}) for a in state.accounts]})
    report = risk.exposure_node(state)["exposure"]
    assert report.total_value == 0
    assert report.holdings_weights == {}


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------


def synthetic_history(tickers):
    """~2 years of prices: A falls 30% across the 2022 window, B is flat with small noise, SPY tracks A."""
    dates = pd.bdate_range("2021-06-01", "2023-06-30")
    in_2022 = (dates >= "2022-01-03") & (dates <= "2022-10-12")
    steps = in_2022.sum()
    a = np.ones(len(dates)) * 100.0
    idx = np.where(in_2022)[0]
    a[idx] = 100 * np.linspace(1.0, 0.7, steps)
    a[idx[-1] + 1 :] = 70.0
    rng = np.random.default_rng(3)
    a = a * (1 + rng.normal(0, 0.002, len(dates)))
    b = 50 * (1 + rng.normal(0, 0.001, len(dates)))
    frame = pd.DataFrame({"A": a, "B": b, "SPY": a * 4}, index=dates)
    return risk.History(frame[[t for t in frame.columns if t in tickers]], ())


def test_analyze_uses_real_history_when_available(monkeypatch):
    use_fakes(monkeypatch, history=synthetic_history)
    a = risk.analyze({"A": 0.5, "B": 0.4, "CASH": 0.1}, 10_000)
    assert a.estimated == []
    assert a.history_start.isoformat() == "2021-06-02"
    loss_a = a.stress.per_ticker_loss["A"]
    assert 0.25 < loss_a < 0.35
    assert a.stress.portfolio_loss == pytest.approx(
        max(0.0, 0.5 * loss_a + 0.4 * a.stress.per_ticker_loss["B"]), abs=1e-6
    )
    assert a.stress.portfolio_loss_dollars == pytest.approx(a.stress.portfolio_loss * 10_000, abs=0.01)
    assert a.annual_volatility > 0 and a.var_95 > 0 and a.cvar_95 >= a.var_95
    assert a.beta == pytest.approx(0.5, abs=0.15)  # half the portfolio is A, which SPY tracks


def test_analyze_falls_back_to_labeled_estimates(monkeypatch):
    use_fakes(monkeypatch)
    a = risk.analyze({"VTI": 0.5, "BND": 0.5}, 20_000)
    w = np.array([0.5, 0.5])
    cov = fake_market(["VTI", "BND"]).cov.to_numpy()
    assert a.annual_volatility == pytest.approx(math.sqrt(w @ cov @ w), rel=1e-5)
    assert a.max_drawdown == pytest.approx(0.5 * 0.25 + 0.5 * 0.16)  # asset-class 2022 losses
    assert a.stress.per_ticker_loss == {"VTI": 0.25, "BND": 0.16}
    assert a.beta is None and a.sharpe is None
    assert a.estimated and any(s.is_placeholder for s in a.sources)


def test_analyze_all_cash_is_zero_risk(monkeypatch):
    use_fakes(monkeypatch)
    a = risk.analyze({"CASH": 1.0}, 5_000)
    assert (a.annual_volatility, a.var_95, a.max_drawdown, a.stress.portfolio_loss) == (0.0, 0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# pre review
# ---------------------------------------------------------------------------


def test_position_caps_subtract_what_funds_already_hold(monkeypatch):
    use_fakes(monkeypatch)
    exposure = exposure_report(
        10_000,
        {"AAPL": 0.3, "VTI": 0.7},
        [UnderlyingExposure(ticker="AAPL", total_weight=0.342, via={"AAPL": 0.3, "VTI": 0.042})],
    )
    state = state_for("new_grad", exposure=exposure)
    assert risk.position_caps(state) == {"AAPL": pytest.approx(0.058)}


def test_risk_pre_node_reports_current_portfolio(monkeypatch):
    use_fakes(monkeypatch)
    state = state_for("mid_career", exposure=exposure_report(50_000, {"VTI": 0.6, "NVDA": 0.4}))
    update = risk.risk_pre_node(state)
    report = update["risk_pre"]
    assert report.stage == "pre" and report.veto is None
    assert report.position_caps == {"NVDA": pytest.approx(0.10)}
    # 0.6 x 25% + 0.4 x 35% = 29% estimated 2022 loss, above mid-career's 20% tolerance
    assert report.stress_test.portfolio_loss == pytest.approx(0.29)
    assert not report.suitability.passed
    assert any("estimated" in i for i in report.suitability.issues)
    assert update["activity"]


# ---------------------------------------------------------------------------
# post review and vetoes
# ---------------------------------------------------------------------------


def test_proposal_total_includes_trades_and_cash_share():
    state = state_for(
        "new_grad",
        exposure=exposure_report(10_000, {"VTI": 1.0}),
        proposal=proposal(
            {"VTI": 0.9, "CASH": 0.1},
            [
                Trade(account_id="taxable-1", ticker="VTI", action=TradeAction.BUY, dollars=2_000),
                Trade(account_id="taxable-1", ticker="VTI", action=TradeAction.SELL, dollars=500),
            ],
        ),
    )
    assert risk.proposal_total(state) == pytest.approx(11_500 / 0.9)


def test_drawdown_target_tightens_by_the_miss():
    assert risk.drawdown_target(0.20, 0.35) == pytest.approx(0.20 * 0.20 / 0.35, abs=1e-4)
    assert risk.drawdown_target(0.20, 0.0) == 0.20
    assert risk.drawdown_target(0.05, 5.0) == risk.MIN_DRAWDOWN_TARGET


def test_risk_post_vetoes_lookthrough_concentration(monkeypatch):
    use_fakes(monkeypatch)
    state = state_for(
        "new_grad",  # tolerance 30%
        exposure=exposure_report(10_000, {"VTI": 1.0}),
        proposal=proposal({"NVDA": 0.15, "VTI": 0.15, "BND": 0.6, "CASH": 0.1}),
        negotiation_round=1,
    )
    update = risk.risk_post_node(state)
    veto = update["risk_post"].veto
    assert veto is not None and veto.kind == "risk"
    # NVDA: 15% direct + 15% x 6% inside VTI = 15.9% > 10% cap -> direct cap 10% - 0.9% = 9.1%
    assert veto.required_changes == ["cap NVDA at 9.1%"]
    assert "15.9%" in veto.reason
    assert update["activity"][0].severity == Severity.WARNING


def test_risk_post_suitability_veto_asks_for_a_tighter_limit(monkeypatch):
    use_fakes(monkeypatch)
    state = state_for(
        "mid_career",  # tolerance 20% (profile and hard constraint "dd")
        exposure=exposure_report(10_000, {"VTI": 1.0}),
        proposal=proposal({"VTI": 0.9, "CASH": 0.1}),
        negotiation_round=2,
    )
    veto = risk.risk_post_node(state)["risk_post"].veto
    # VTI estimated 2022 loss 25% x 0.9 = 22.5% > 20% -> ask for 20% x 20% / 22.5% = 17.8%
    assert veto is not None and veto.kind == "suitability"
    assert veto.constraint_ids == ["dd"]
    assert veto.required_changes == ["Keep historical max drawdown and the 2022 stress loss at or below 17.8%"]


def test_repeat_veto_uses_the_users_tolerance_not_the_last_veto(monkeypatch):
    use_fakes(monkeypatch)
    base = state_for("mid_career")  # tolerance 20%
    earlier_veto = Constraint(
        id="veto-r1-1",
        kind=ConstraintKind.MAX_DRAWDOWN,
        hard=True,
        value=0.15,
        description="Risk veto (round 1)",
        source="risk",
    )
    state = base.model_copy(
        update={
            "constraints": [*base.constraints, earlier_veto],
            "exposure": exposure_report(10_000, {"VTI": 1.0}),
            "proposal": proposal({"VTI": 0.9, "CASH": 0.1}, rnd=2),
            "negotiation_round": 2,
        }
    )
    veto = risk.risk_post_node(state)["risk_post"].veto
    # Same ask as round 1 (20% x 20% / 22.5% = 17.8%), not one derived from the 15% the veto itself created
    assert veto.required_changes == ["Keep historical max drawdown and the 2022 stress loss at or below 17.8%"]
    assert veto.constraint_ids == ["dd"]
    assert "tolerance of 20%" in veto.reason


def test_risk_post_does_not_veto_fund_only_concentration(monkeypatch):
    use_fakes(monkeypatch)
    monkeypatch.setitem(HOLDINGS, "XLK", {"AAPL": 0.2})
    monkeypatch.setitem(PROFILES, "XLK", {"quoteType": "ETF"})  # not in the universe: detected from its profile
    state = state_for(
        "new_grad",  # tolerance 30%
        exposure=exposure_report(10_000, {"XLK": 1.0}),
        proposal=proposal({"XLK": 0.6, "BND": 0.3, "CASH": 0.1}),  # AAPL 12% only through XLK
        negotiation_round=1,
    )
    update = risk.risk_post_node(state)
    assert update["risk_post"].veto is None  # nothing direct to cap
    assert update["activity"][0].title.startswith("Proposal approved by Risk")
    assert any("only through funds" in f.title for f in update["risk_post"].findings)


def test_veto_text_matches_the_optimizer_parser(monkeypatch):
    optimizer = pytest.importorskip("app.agents.optimizer")
    use_fakes(monkeypatch)
    state = state_for(
        "mid_career",
        exposure=exposure_report(10_000, {"VTI": 1.0}),
        proposal=proposal({"NVDA": 0.3, "VTI": 0.6, "CASH": 0.1}),
        negotiation_round=1,
    )
    veto = risk.risk_post_node(state)["risk_post"].veto
    cap_text, drawdown_text = veto.required_changes
    cap = optimizer._CAP.search(cap_text)
    assert cap and cap.group(1) == "NVDA" and float(cap.group(2)) == pytest.approx(6.4)  # 10% cap - 60% x 6% inside VTI
    drawdown = optimizer._DRAWDOWN.search(drawdown_text)
    assert drawdown and 0 < float(drawdown.group(1)) < 20
    assert re.search(r"\d%", drawdown_text)
