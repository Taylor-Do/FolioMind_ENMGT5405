"""Position sizing: how much, and which limit sets that amount. Owner: Anastasia Patrikiadou (Nov 14).

Planned: for each proposed buy, compute dollars, months of expenses, 2022-style stress loss and the
binding limit (LimitingFactor), expressed in personal terms.
"""

from __future__ import annotations

from app.schemas import FolioState, LimitingFactor, PositionSizing, TradeAction


def size_positions(state: FolioState) -> list[PositionSizing]:
    """PLACEHOLDER: one PositionSizing per buy in the current proposal."""
    if state.proposal is None:
        return []
    total = state.exposure.total_value if state.exposure else 0.0
    stress = state.risk_post.stress_test.per_ticker_loss if state.risk_post else {}
    out = []
    for tr in state.proposal.trades:
        if tr.action != TradeAction.BUY:
            continue
        months = tr.dollars / state.profile.monthly_expenses
        loss = tr.dollars * stress.get(tr.ticker, 0.25)
        out.append(
            PositionSizing(
                ticker=tr.ticker,
                dollars=tr.dollars,
                weight=state.proposal.target_weights.get(tr.ticker, 0.0),
                months_of_expenses=round(months, 2),
                stress_loss_dollars=round(loss, 2),
                limiting_factor=LimitingFactor.INVESTABLE_CASH,
                explanation=(
                    f"{months:.1f} months of expenses; could lose about ${loss:,.0f} "
                    f"in a 2022-style decline (placeholder; portfolio ${total:,.0f})"
                ),
            )
        )
    return out
