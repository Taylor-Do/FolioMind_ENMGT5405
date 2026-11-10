"""Cash-flow engine. Owner: Anastasia Patrikiadou (real version merges Nov 14).

Planned: emergency-fund target and gap, cash reserved for planned purchases (by date),
monthly surplus, and how much can be invested now without breaking a goal.
"""

from __future__ import annotations

from app.schemas import (
    PLACEHOLDER_SOURCE,
    AccountType,
    AgentFinding,
    AgentName,
    CashFlowSummary,
    FolioState,
)


def compute_cashflow(state: FolioState) -> CashFlowSummary:
    """PLACEHOLDER: simple arithmetic, no dates or taxes. Replace with the real engine."""
    p = state.profile
    target = p.emergency_fund_months * p.monthly_expenses
    current = sum(a.cash_balance for a in state.accounts if a.type == AccountType.CASH)
    gap = max(0.0, target - current)
    reserved = sum(pp.amount for pp in p.planned_purchases)
    brokerage_cash = sum(a.cash_balance for a in state.accounts if a.type != AccountType.CASH)
    excess_savings = max(0.0, current - target - reserved)
    return CashFlowSummary(
        monthly_surplus=p.monthly_savings,
        emergency_fund_target=target,
        emergency_fund_current=current,
        emergency_fund_gap=gap,
        reserved_for_purchases=reserved,
        investable_now=round(brokerage_cash + excess_savings, 2),
        notes=["Placeholder cash-flow math"],
        sources=[PLACEHOLDER_SOURCE],
    )


def cashflow_node(state: FolioState) -> dict:
    """Graph node `cashflow`. Writes: cashflow, activity."""
    summary = compute_cashflow(state)
    return {
        "cashflow": summary,
        "activity": [
            AgentFinding(
                agent=AgentName.CASHFLOW,
                title=f"Investable now: ${summary.investable_now:,.0f}",
                detail=f"Emergency fund gap ${summary.emergency_fund_gap:,.0f}",
                sources=summary.sources,
            )
        ],
    }
