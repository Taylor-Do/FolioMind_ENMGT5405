"""What each agent and engine produces. These are the contracts between parts.

Owner: Taylor Do. Producers and consumers are noted on each model.
Money values are USD; returns, weights and losses are decimals (0.07 = 7%, losses are positive numbers).
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import Field, model_validator

from app.schemas.common import AgentName, FolioModel, Severity, Source

# ---------------------------------------------------------------------------
# Generic finding: also the item type of the dashboard's agent activity feed.
# ---------------------------------------------------------------------------


class AgentFinding(FolioModel):
    """One observation by one agent. Every node appends at least one to `FolioState.activity`."""

    agent: AgentName
    severity: Severity = Severity.INFO
    title: str
    detail: str = ""
    tickers: list[str] = Field(default_factory=list)
    constraint_ids: list[str] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Cash flow (producer: Anastasia, engines/cashflow.py; consumers: optimizer, sizing, risk)
# ---------------------------------------------------------------------------


class CashFlowSummary(FolioModel):
    monthly_surplus: float
    emergency_fund_target: float = Field(ge=0)
    emergency_fund_current: float = Field(ge=0)
    emergency_fund_gap: float = Field(ge=0, description="How much more cash is needed to reach the target.")
    reserved_for_purchases: float = Field(ge=0, description="Cash set aside for planned purchases.")
    investable_now: float = Field(ge=0, description="Cash that can be invested today without breaking a goal.")
    notes: list[str] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Advisor planner (producer: Taylor, agents/advisor.py)
# ---------------------------------------------------------------------------


class AdvisorPlan(FolioModel):
    goal_summary: str
    steps: list[str]
    tickers_to_research: list[str] = Field(
        default_factory=list, description="Individual stocks the Equity Analyst should deep-dive."
    )
    questions_for_user: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Black-Litterman views (producers: Equity Analyst, Vehicle Scout; consumer: optimizer)
# ---------------------------------------------------------------------------


class View(FolioModel):
    """A Black-Litterman view. Absolute: `long` returns X. Relative: `long` beats `short` by X."""

    id: str
    kind: Literal["absolute", "relative"]
    long: list[str] = Field(min_length=1)
    short: list[str] = Field(default_factory=list)
    expected_return: float = Field(description="Annual expected (excess) return, decimal. Capped by config.")
    confidence: float = Field(ge=0, le=1)
    rationale: str
    source_agent: AgentName
    sources: list[Source] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_kind(self) -> View:
        if self.kind == "relative" and not self.short:
            raise ValueError("relative views need at least one `short` ticker")
        if self.kind == "absolute" and self.short:
            raise ValueError("absolute views must not have `short` tickers")
        return self


# ---------------------------------------------------------------------------
# Exposure (producer: Max, tools/exposure.py; consumers: risk, vehicle scout, optimizer, cards)
# ---------------------------------------------------------------------------


class UnderlyingExposure(FolioModel):
    ticker: str
    total_weight: float = Field(ge=0, description="Look-through weight in the whole portfolio.")
    via: dict[str, float] = Field(
        default_factory=dict, description="Holding (fund or direct) -> weight contributed through it."
    )


class FundOverlap(FolioModel):
    fund_a: str
    fund_b: str
    overlap: float = Field(ge=0, le=1, description="Share of holdings by weight the two funds have in common.")


class ExposureReport(FolioModel):
    total_value: float = Field(ge=0)
    holdings_weights: dict[str, float] = Field(description="Direct holdings, ticker -> weight.")
    top_underlying: list[UnderlyingExposure] = Field(default_factory=list)
    sector_weights: dict[str, float] = Field(default_factory=dict)
    asset_class_weights: dict[str, float] = Field(default_factory=dict)
    fund_overlaps: list[FundOverlap] = Field(default_factory=list)
    job_risk_flag: AgentFinding | None = Field(
        default=None, description="Set when the portfolio is concentrated in the user's employer or industry."
    )
    exposure_gaps: list[str] = Field(
        default_factory=list, description="Under-represented asset classes, e.g. 'international_equity'."
    )
    findings: list[AgentFinding] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Risk (producer: Max, agents/risk.py; consumers: optimizer, advisor, cards)
# ---------------------------------------------------------------------------


class StressTestResult(FolioModel):
    scenario: str = Field(default="2022", description="e.g. '2022' (Jan 3 - Oct 12, 2022 drawdown).")
    portfolio_loss: float = Field(ge=0, description="Loss as a decimal of portfolio value.")
    portfolio_loss_dollars: float = Field(ge=0)
    per_ticker_loss: dict[str, float] = Field(default_factory=dict)


class SuitabilityResult(FolioModel):
    passed: bool
    issues: list[str] = Field(default_factory=list)


class Veto(FolioModel):
    reason: str
    kind: Literal["risk", "suitability"]
    constraint_ids: list[str] = Field(default_factory=list)
    required_changes: list[str] = Field(
        default_factory=list, description="Concrete asks for the optimizer, e.g. 'cap NVDA at 5%'."
    )


class RiskReport(FolioModel):
    stage: Literal["pre", "post"] = Field(description="'pre' reviews current holdings; 'post' reviews a proposal.")
    annual_volatility: float = Field(ge=0)
    var_95: float = Field(ge=0, description="1-day 95% value at risk, decimal.")
    cvar_95: float = Field(ge=0)
    max_drawdown: float = Field(ge=0, description="Historical max drawdown, decimal.")
    beta: float | None = None
    sharpe: float | None = None
    stress_test: StressTestResult
    suitability: SuitabilityResult
    position_caps: dict[str, float] = Field(
        default_factory=dict, description="ticker -> max weight the optimizer must respect."
    )
    veto: Veto | None = None
    findings: list[AgentFinding] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Vehicle Scout (producer: Lakshmi, agents/research_vehicle.py; consumer: optimizer)
# ---------------------------------------------------------------------------


class CandidateInstrument(FolioModel):
    ticker: str
    name: str
    asset_class: str = Field(description="Matches the asset classes in config/universe.yaml.")
    expense_ratio: float | None = Field(default=None, ge=0)
    fills_gap: str | None = Field(default=None, description="Which exposure gap this fills.")
    lens: str | None = Field(default=None, description="Asset-class lens applied, e.g. 'cost', 'tracking'.")
    rationale: str
    sources: list[Source] = Field(default_factory=list)


class VehicleShortlist(FolioModel):
    gaps: list[str] = Field(default_factory=list)
    candidates: list[CandidateInstrument] = Field(default_factory=list)
    views: list[View] = Field(default_factory=list)
    findings: list[AgentFinding] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Equity research (producer: Nishitha, agents/research_equity.py; consumers: optimizer, cards)
# ---------------------------------------------------------------------------


class QualityScores(FolioModel):
    piotroski_f: int | None = Field(default=None, ge=0, le=9)
    altman_z: float | None = None
    roic: float | None = None


class DCFValuation(FolioModel):
    current_price: float = Field(gt=0)
    bear_value: float
    base_value: float
    bull_value: float
    reverse_dcf_implied_growth: float | None = Field(
        default=None, description="Growth rate the current price implies, decimal."
    )
    assumptions: dict[str, float] = Field(default_factory=dict)


class RiskFactor(FolioModel):
    title: str
    summary: str
    category: str | None = None


class AnalystSignals(FolioModel):
    consensus: Literal["strong_buy", "buy", "hold", "sell", "strong_sell"] | None = None
    target_price_mean: float | None = None
    num_analysts: int | None = Field(default=None, ge=0)
    insider_net_shares_90d: float | None = Field(default=None, description="Net insider buying (+) / selling (-).")


class EquityReport(FolioModel):
    ticker: str
    company_name: str
    summary: str
    quality: QualityScores
    valuation: DCFValuation | None = None
    risk_factors: list[RiskFactor] = Field(default_factory=list)
    analyst_signals: AnalystSignals | None = None
    views: list[View] = Field(default_factory=list)
    findings: list[AgentFinding] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Optimizer (producer: Anastasia, agents/optimizer.py; consumers: risk post-review, advisor, cards)
# ---------------------------------------------------------------------------


class TradeAction(StrEnum):
    BUY = "buy"
    SELL = "sell"


class Trade(FolioModel):
    account_id: str
    ticker: str
    action: TradeAction
    dollars: float = Field(gt=0)
    shares: float | None = Field(default=None, gt=0)
    est_tax_cost: float = Field(default=0, ge=0)
    rationale: str = ""


class ProposedTrades(FolioModel):
    round: int = Field(ge=1, description="Negotiation round that produced this proposal.")
    objective: str = Field(description="e.g. 'max_sharpe', 'min_variance', 'risk_parity'.")
    trades: list[Trade] = Field(default_factory=list)
    target_weights: dict[str, float] = Field(description="Ticker -> weight after trades (incl. 'CASH').")
    expected_return: float
    expected_volatility: float = Field(ge=0)
    turnover: float = Field(ge=0)
    total_tax_cost: float = Field(ge=0)
    binding_constraints: list[str] = Field(default_factory=list, description="Constraint ids that bind.")
    relaxed_constraints: list[str] = Field(default_factory=list, description="Soft constraint ids relaxed.")
    notes: list[str] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
