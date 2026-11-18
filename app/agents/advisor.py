"""Financial Advisor agent: plans the run, then explains the final recommendation.

Owner: Taylor Do (real LLM version merges Nov 19, Merge #12).
"""

from __future__ import annotations

from app.placeholders import individual_stocks
from app.report.sizing import size_positions
from app.schemas import (
    PLACEHOLDER_SOURCE,
    AdvisorPlan,
    AgentFinding,
    AgentName,
    FolioState,
    PortfolioRecommendation,
    RecommendationAction,
    SecurityRecommendation,
    TradeAction,
)


def advisor_plan_node(state: FolioState) -> dict:
    """Graph node `advisor_plan`. Writes: plan, activity."""
    plan = AdvisorPlan(
        goal_summary=f"Placeholder plan for {state.profile.name}: {state.sanitized_request or state.request}",
        steps=["Check exposure", "Review risk", "Scout vehicles", "Research stocks", "Optimize", "Explain"],
        tickers_to_research=individual_stocks(state),
    )
    return {
        "plan": plan,
        "activity": [AgentFinding(agent=AgentName.ADVISOR, title="Plan drafted (placeholder)")],
    }


def advisor_explain_node(state: FolioState) -> dict:
    """Graph node `advisor_explain`. Writes: recommendation, activity."""
    assert state.proposal is not None, "advisor_explain needs a proposal"
    researched = {r.ticker for r in state.equity_reports}
    securities = [
        SecurityRecommendation(
            ticker=s.ticker,
            name=s.ticker,
            action=RecommendationAction.BUY,
            account_id=next(
                (t.account_id for t in state.proposal.trades if t.ticker == s.ticker and t.action == TradeAction.BUY),
                None,
            ),
            sizing=s,
            rationale="Placeholder rationale",
            has_equity_report=s.ticker in researched,
            sources=[PLACEHOLDER_SOURCE],
        )
        for s in size_positions(state)
    ]
    stress = state.risk_post.stress_test.portfolio_loss_dollars if state.risk_post else 0.0
    rec = PortfolioRecommendation(
        headline="Placeholder recommendation",
        summary="This is fake scaffold output. Real explanations arrive with the Nov 19 integration merge.",
        securities=securities,
        target_weights=state.proposal.target_weights,
        expected_return=state.proposal.expected_return,
        expected_volatility=state.proposal.expected_volatility,
        stress_loss_dollars=stress,
        constraint_statuses=state.constraint_check.statuses if state.constraint_check else [],
        tradeoffs=["Placeholder trade-off"],
        sources=[PLACEHOLDER_SOURCE],
    )
    return {
        "recommendation": rec,
        "activity": [AgentFinding(agent=AgentName.ADVISOR, title="Recommendation explained (placeholder)")],
    }
