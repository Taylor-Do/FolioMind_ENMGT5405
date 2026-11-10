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
