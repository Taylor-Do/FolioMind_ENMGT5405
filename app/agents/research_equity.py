"""Equity Analyst agent. Owner: Nishitha Bodipati (tools merge Nov 13, agent merges Nov 17).

Planned: for each ticker in `state.plan.tickers_to_research`, build an EquityReport from
tools/filings.py and tools/valuation.py, and emit Views capped by config/thresholds.yaml `views`.
"""

from __future__ import annotations

from app.placeholders import fake_float, price
from app.schemas import (
    PLACEHOLDER_SOURCE,
    AgentFinding,
    AgentName,
    AnalystSignals,
    DCFValuation,
    EquityReport,
    FolioState,
    QualityScores,
    RiskFactor,
    View,
)


def _placeholder_report(ticker: str) -> EquityReport:
    p = price(ticker)
    return EquityReport(
        ticker=ticker,
        company_name=f"{ticker} Inc. (placeholder)",
        summary="Placeholder deep dive.",
        quality=QualityScores(piotroski_f=6, altman_z=4.2, roic=fake_float("roic" + ticker, 0.08, 0.3)),
        valuation=DCFValuation(
            current_price=p,
            bear_value=round(p * 0.7, 2),
            base_value=round(p * 1.05, 2),
            bull_value=round(p * 1.4, 2),
            reverse_dcf_implied_growth=0.09,
        ),
        risk_factors=[RiskFactor(title="Competition", summary="Placeholder risk factor", category="market")],
        analyst_signals=AnalystSignals(consensus="buy", target_price_mean=round(p * 1.1, 2), num_analysts=30),
        views=[
            View(
                id=f"eq-{ticker}-1",
                kind="absolute",
                long=[ticker],
                expected_return=0.06,
                confidence=0.4,
                rationale="Placeholder view",
                source_agent=AgentName.EQUITY_ANALYST,
                sources=[PLACEHOLDER_SOURCE],
            )
        ],
        sources=[PLACEHOLDER_SOURCE],
    )


def equity_analyst_node(state: FolioState) -> dict:
    """Graph node `equity_analyst`. Writes: equity_reports, activity."""
    tickers = state.plan.tickers_to_research if state.plan else []
    reports = [_placeholder_report(t) for t in tickers]
    return {
        "equity_reports": reports,
        "activity": [
            AgentFinding(
                agent=AgentName.EQUITY_ANALYST,
                title=f"Deep-dived {len(reports)} stock(s) (placeholder)",
                tickers=tickers,
            )
        ],
    }
