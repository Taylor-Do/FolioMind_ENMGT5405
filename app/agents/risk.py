"""Risk agent: exposure, pre-optimization review, post-proposal review with veto.

Owner: Max Charles. Tools merge Nov 12 (tools/risk_metrics.py, tools/exposure.py,
engines/suitability.py); agent nodes merge Nov 19.
"""

from __future__ import annotations

from app.config import load_config
from app.placeholders import FUNDS, fake_float, holdings_weights, individual_stocks
from app.schemas import (
    PLACEHOLDER_SOURCE,
    AgentFinding,
    AgentName,
    ExposureReport,
    FolioState,
    FundOverlap,
    RiskReport,
    Severity,
    StressTestResult,
    SuitabilityResult,
    UnderlyingExposure,
    Veto,
)


def exposure_node(state: FolioState) -> dict:
    """Graph node `exposure`. Writes: exposure, activity. PLACEHOLDER look-through."""
    total, weights = holdings_weights(state)
    funds = [t for t in weights if t in FUNDS]
    overlaps = [
        FundOverlap(fund_a=a, fund_b=b, overlap=fake_float(a + b, 0.1, 0.9))
        for i, a in enumerate(funds)
        for b in funds[i + 1 :]
    ]
    job_flag = None
    emp = state.profile.employer_ticker
    if emp and emp in weights:
        job_flag = AgentFinding(
            agent=AgentName.RISK,
            severity=Severity.WARNING,
            title=f"Job risk: {weights[emp]:.0%} of portfolio in your employer ({emp})",
            tickers=[emp],
            sources=[PLACEHOLDER_SOURCE],
        )
    report = ExposureReport(
        total_value=round(total, 2),
        holdings_weights=weights,
        top_underlying=[
            UnderlyingExposure(ticker="AAPL", total_weight=0.06, via={f: 0.02 for f in funds[:3]} or {"AAPL": 0.06})
        ],
        sector_weights={"Technology": 0.32, "Financials": 0.12, "Health Care": 0.11, "Other": 0.45},
        asset_class_weights={"us_equity": 0.8, "international_equity": 0.05, "bonds": 0.15},
        fund_overlaps=overlaps,
        job_risk_flag=job_flag,
        exposure_gaps=["international_equity"],
        sources=[PLACEHOLDER_SOURCE],
    )
    return {
        "exposure": report,
        "activity": [AgentFinding(agent=AgentName.RISK, title="Look-through exposure computed (placeholder)")]
        + ([job_flag] if job_flag else []),
    }


def _placeholder_risk_report(state: FolioState, stage: str, weights: dict[str, float]) -> RiskReport:
    total = state.exposure.total_value if state.exposure else 0.0
    loss = fake_float(stage + state.persona_id, 0.12, 0.25)
    cap = load_config("thresholds")["position_limits"]["max_single_stock_weight"]
    return RiskReport(
        stage=stage,
        annual_volatility=fake_float("vol" + stage, 0.12, 0.2),
        var_95=fake_float("var" + stage, 0.01, 0.02),
        cvar_95=fake_float("cvar" + stage, 0.02, 0.03),
        max_drawdown=fake_float("mdd" + stage, 0.2, 0.35),
        beta=1.0,
        sharpe=0.6,
        stress_test=StressTestResult(
            scenario="2022",
            portfolio_loss=loss,
            portfolio_loss_dollars=round(loss * total, 2),
            per_ticker_loss={t: fake_float("st" + t, 0.1, 0.4) for t in weights if t != "CASH"},
        ),
        suitability=SuitabilityResult(passed=True),
        position_caps={t: cap for t in individual_stocks(state)},
        sources=[PLACEHOLDER_SOURCE],
    )


def risk_pre_node(state: FolioState) -> dict:
    """Graph node `risk_pre`: review current holdings, set caps. Writes: risk_pre, activity."""
    weights = state.exposure.holdings_weights if state.exposure else {}
    report = _placeholder_risk_report(state, "pre", weights)
    return {
        "risk_pre": report,
        "activity": [AgentFinding(agent=AgentName.RISK, title="Pre-optimization risk review (placeholder)")],
    }


def risk_post_node(state: FolioState) -> dict:
    """Graph node `risk_post`: review the proposal, may veto. Writes: risk_post, activity.

    PLACEHOLDER: vetoes round 1 so the negotiation loop runs end to end, approves round 2+.
    """
    assert state.proposal is not None, "risk_post needs a proposal"
    report = _placeholder_risk_report(state, "post", state.proposal.target_weights)
    if state.negotiation_round == 1:
        report.veto = Veto(
            kind="risk",
            reason="Placeholder veto to exercise the negotiation loop",
            required_changes=["Reduce single-stock weight"],
        )
    title = "Proposal vetoed (placeholder)" if report.veto else "Proposal approved by Risk (placeholder)"
    severity = Severity.WARNING if report.veto else Severity.INFO
    return {"risk_post": report, "activity": [AgentFinding(agent=AgentName.RISK, severity=severity, title=title)]}
