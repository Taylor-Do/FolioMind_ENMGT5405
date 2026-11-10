"""FolioState: the single object that flows through the LangGraph graph.

Owner: Taylor Do. Each node reads what it needs and returns a dict with ONLY the fields it owns
(see the comment next to each field). `activity` is append-only: return a list of new findings and
LangGraph adds them to the existing feed.
"""

from __future__ import annotations

import operator
from typing import Annotated

from pydantic import Field

from app.schemas.agents import (
    AdvisorPlan,
    AgentFinding,
    CashFlowSummary,
    EquityReport,
    ExposureReport,
    ProposedTrades,
    RiskReport,
    VehicleShortlist,
)
from app.schemas.common import FolioModel
from app.schemas.recommendation import (
    ApprovalRecord,
    ConstraintCheckReport,
    PortfolioRecommendation,
    VerificationReport,
)
from app.schemas.user import Account, Constraint, Persona, UserProfile


class FolioState(FolioModel):
    # --- Inputs (from the user / persona) -----------------------------------
    persona_id: str
    profile: UserProfile
    accounts: list[Account]
    constraints: list[Constraint] = Field(default_factory=list)
    request: str = ""
    auto_approve: bool = Field(default=True, description="Skip human approval pauses (tests, eval harness).")

    # --- Written by nodes (owner in brackets) -------------------------------
    sanitized_request: str | None = None  # sanitize [Max]
    cashflow: CashFlowSummary | None = None  # cashflow [Anastasia]
    plan: AdvisorPlan | None = None  # advisor_plan [Taylor]
    exposure: ExposureReport | None = None  # exposure [Max]
    risk_pre: RiskReport | None = None  # risk_pre [Max]
    vehicle_shortlist: VehicleShortlist | None = None  # vehicle_scout [Lakshmi]
    equity_reports: list[EquityReport] = Field(default_factory=list)  # equity_analyst [Nishitha]
    proposal: ProposedTrades | None = None  # optimizer [Anastasia]
    risk_post: RiskReport | None = None  # risk_post [Max]
    negotiation_round: int = 0  # optimizer increments [Anastasia]
    constraint_check: ConstraintCheckReport | None = None  # constraint_checker [Taylor]
    recommendation: PortfolioRecommendation | None = None  # advisor_explain [Taylor]
    verification: VerificationReport | None = None  # verifier [Taylor]
    approvals: Annotated[list[ApprovalRecord], operator.add] = Field(default_factory=list)  # human [Taylor]

    # --- Append-only activity feed (every node) -----------------------------
    activity: Annotated[list[AgentFinding], operator.add] = Field(default_factory=list)

    @classmethod
    def from_persona(cls, persona: Persona, *, auto_approve: bool = True) -> FolioState:
        return cls(
            persona_id=persona.id,
            profile=persona.profile,
            accounts=persona.accounts,
            constraints=persona.constraints,
            request=persona.request,
            auto_approve=auto_approve,
        )

    @property
    def all_tickers(self) -> list[str]:
        return sorted({t for a in self.accounts for t in a.tickers})

    @property
    def total_cash(self) -> float:
        return sum(a.cash_balance for a in self.accounts)
