"""Optimizer agent. Owner: Anastasia Patrikiadou (tools merge Nov 14, agent merges Nov 18).

Planned: pick an objective, combine Views via tools/black_litterman.py, solve with tools/optimize.py
(cvxpy, turnover + tax costs, risk_pre.position_caps), relax soft constraints only when needed,
and on a veto (state.risk_post.veto) re-solve honoring `required_changes`.
"""

from __future__ import annotations

from app.placeholders import holdings_values, individual_stocks, price
from app.schemas import (
    PLACEHOLDER_SOURCE,
    AgentFinding,
    AgentName,
    FolioState,
    ProposedTrades,
    Trade,
    TradeAction,
)


def optimizer_node(state: FolioState) -> dict:
    """Graph node `optimizer`. Writes: proposal, negotiation_round, activity.

    PLACEHOLDER: splits investable cash between the Vehicle Scout's first pick and the first
    researched stock; each later round shifts more toward the fund.
    """
    rnd = state.negotiation_round + 1
    cash = state.cashflow.investable_now if state.cashflow else 0.0
    account_id = state.accounts[0].id
    fund = (
        state.vehicle_shortlist.candidates[0].ticker
        if state.vehicle_shortlist and state.vehicle_shortlist.candidates
        else "VTI"
    )
    stocks = individual_stocks(state)
    stock_share = 0.3 / rnd if stocks else 0.0

    trades = []
    if cash > 0:
        buys = {fund: cash * (1 - stock_share)}
        if stocks:
            buys[stocks[0]] = cash * stock_share
        trades = [
            Trade(
                account_id=account_id,
                ticker=t,
                action=TradeAction.BUY,
                dollars=round(d, 2),
                shares=round(d / price(t), 4),
                rationale="Placeholder allocation",
            )
            for t, d in buys.items()
            if d > 0
        ]

    values = holdings_values(state)
    for tr in trades:
        values[tr.ticker] = values.get(tr.ticker, 0.0) + tr.dollars
    total = sum(values.values()) or 1.0
    target = {t: round(v / total, 4) for t, v in values.items()}

    proposal = ProposedTrades(
        round=rnd,
        objective="max_sharpe",
        trades=trades,
        target_weights=target,
        expected_return=0.065,
        expected_volatility=0.15,
        turnover=round(sum(t.dollars for t in trades) / total, 4),
        total_tax_cost=0.0,
        binding_constraints=[c.id for c in state.constraints[:1]],
        notes=[f"Placeholder proposal, round {rnd}"],
        sources=[PLACEHOLDER_SOURCE],
    )
    return {
        "proposal": proposal,
        "negotiation_round": rnd,
        "activity": [
            AgentFinding(
                agent=AgentName.OPTIMIZER,
                title=f"Proposal round {rnd}: {len(trades)} trade(s) (placeholder)",
                tickers=[t.ticker for t in trades],
            )
        ],
    }
