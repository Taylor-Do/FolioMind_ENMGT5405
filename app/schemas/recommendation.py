"""The recommendation itself, plus the guardrail outputs that gate it.

Owner: Taylor Do. Producers: report/sizing.py (Anastasia), agents/advisor.py and guardrails (Taylor).
Consumer: the dashboard (Anjana).
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import Field

from app.schemas.common import FolioModel, Source


class LimitingFactor(StrEnum):
    """What set a position's size. Shown to the user as 'why not more?'."""

    INVESTABLE_CASH = "investable_cash"
    EMERGENCY_FUND = "emergency_fund"
    PLANNED_PURCHASE = "planned_purchase"
    POSITION_CAP = "position_cap"
    EXPOSURE_CAP = "exposure_cap"  # look-through cap from hidden overlap
    DRAWDOWN = "drawdown"
    TAX_COST = "tax_cost"
    TURNOVER = "turnover"
    RISK_VETO = "risk_veto"
    OPTIMIZER = "optimizer"  # unconstrained optimum; nothing bound


class SizingLimit(FolioModel):
    """One row of the sizing waterfall (spec §4.3.2): the largest position this limit allows on its own."""

    name: str = Field(description="e.g. 'Investable cash', 'Look-through company cap (7%)', 'Risk budget'.")
    cap_dollars: float = Field(ge=0, description="Position value this limit allows, other positions fixed.")
    factor: LimitingFactor
    constraint_id: str | None = None
    binding: bool = Field(default=False, description="True for the limit that sets the recommended size.")


class StagingStep(FolioModel):
    """One month of an optional plan to buy from the monthly surplus (spec §4.3.5)."""

    month: int = Field(ge=1)
    dollars: float = Field(gt=0)


class FundingSource(FolioModel):
    """Where the money for a buy comes from (spec §4.3.5)."""

    source: str = Field(description="'cash', 'surplus', or 'sell:<TICKER>' (e.g. 'sell:QQQ').")
    account_id: str | None = None
    dollars: float = Field(gt=0)


class PositionSizing(FolioModel):
    ticker: str
    dollars: float = Field(ge=0)
    weight: float = Field(ge=0, le=1)
    months_of_expenses: float = Field(ge=0, description="dollars / monthly_expenses.")
    stress_loss_dollars: float = Field(ge=0, description="Loss on this position in a 2022-style decline.")
    limiting_factor: LimitingFactor
    limiting_constraint_id: str | None = None
    explanation: str = Field(
        description="e.g. '1.4 months of expenses; could lose about $1,600 in a 2022-style decline'."
    )
    # Full sizing panel (spec §4.3, §4.6). All optional so producers can fill them as they become available.
    current_dollars: float = Field(default=0, ge=0, description="Value already held before the trade.")
    trade_dollars: float | None = Field(default=None, description="dollars - current_dollars (negative = sell).")
    pct_of_investable: float | None = Field(default=None, ge=0, description="Trade / investable cash, decimal.")
    near_optimal_range: tuple[float, float] | None = Field(
        default=None, description="(low, high) position value within 1% of the optimizer's best objective."
    )
    max_allowed_dollars: float | None = Field(default=None, ge=0, description="Tightest cap in `waterfall`.")
    waterfall: list[SizingLimit] = Field(default_factory=list, description="Each limit alone, loosest first.")
    risk_contribution: float | None = Field(
        default=None, ge=0, le=1, description="Share of portfolio risk, w_i (Sigma w)_i / w' Sigma w."
    )
    size_by_confidence: dict[str, float] = Field(
        default_factory=dict, description="Position value with views at 'none', 'current', 'high' confidence."
    )
    funding: list[FundingSource] = Field(default_factory=list)
    staging_plan: list[StagingStep] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)


class RecommendationAction(StrEnum):
    BUY = "buy"
    ADD = "add"
    HOLD = "hold"
    TRIM = "trim"
    SELL = "sell"


class SecurityRecommendation(FolioModel):
    ticker: str
    name: str
    action: RecommendationAction
    account_id: str | None = None
    sizing: PositionSizing
    rationale: str
    risk_summary: str = ""
    exposure_notes: str = ""
    tax_impact: float = Field(default=0, description="Estimated tax from this action, USD (negative = savings).")
    peers: list[str] = Field(default_factory=list)
    has_equity_report: bool = False
    sources: list[Source] = Field(default_factory=list)


class ConstraintStatus(FolioModel):
    constraint_id: str
    met: bool
    binding: bool = False
    relaxed: bool = False
    detail: str


class ConstraintCheckReport(FolioModel):
    passed: bool = Field(description="False if any hard constraint is violated.")
    statuses: list[ConstraintStatus] = Field(default_factory=list)


class VerificationCheck(FolioModel):
    claim: str
    status: Literal["supported", "unsupported", "contradicted"]
    evidence: str = ""
    source: Source | None = None


class VerificationReport(FolioModel):
    passed: bool
    checks: list[VerificationCheck] = Field(default_factory=list)


class ApprovalRecord(FolioModel):
    step: Literal["plan", "recommendation"]
    status: Literal["pending", "approved", "rejected", "auto_approved"]
    note: str = ""


class PortfolioRecommendation(FolioModel):
    headline: str
    summary: str
    securities: list[SecurityRecommendation] = Field(default_factory=list)
    target_weights: dict[str, float] = Field(default_factory=dict)
    expected_return: float
    expected_volatility: float = Field(ge=0)
    stress_loss_dollars: float = Field(ge=0)
    constraint_statuses: list[ConstraintStatus] = Field(default_factory=list)
    tradeoffs: list[str] = Field(default_factory=list)
    benchmark_ticker: str | None = Field(default=None, description="Target-date fund used as the baseline.")
    benchmark_expected_return: float | None = None
    benchmark_expected_volatility: float | None = None
    disclaimer: str = (
        "FolioMind is educational decision support, not investment advice. "
        "It never places trades; you make the final call."
    )
    sources: list[Source] = Field(default_factory=list)
