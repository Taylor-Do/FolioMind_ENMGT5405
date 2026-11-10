"""User and account data: who the user is, what they own, and what they will not accept.

Owner: Taylor Do. Money values are in USD; rates and weights are decimals (0.07 = 7%).
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum

from pydantic import Field, model_validator

from app.schemas.common import FolioModel


class RiskTolerance(StrEnum):
    CONSERVATIVE = "conservative"
    MODERATE = "moderate"
    GROWTH = "growth"
    AGGRESSIVE = "aggressive"


class FilingStatus(StrEnum):
    SINGLE = "single"
    MARRIED_JOINT = "married_joint"
    HEAD_OF_HOUSEHOLD = "head_of_household"


class AccountType(StrEnum):
    TAXABLE = "taxable"
    TRADITIONAL_401K = "traditional_401k"
    ROTH_401K = "roth_401k"
    TRADITIONAL_IRA = "traditional_ira"
    ROTH_IRA = "roth_ira"
    HSA = "hsa"
    CASH = "cash"  # checking / high-yield savings; counts toward the emergency fund


class PlannedPurchase(FolioModel):
    name: str
    amount: float = Field(gt=0)
    target_date: date


class UserProfile(FolioModel):
    name: str
    age: int = Field(ge=16, le=110)
    annual_income: float = Field(ge=0, description="Gross annual income.")
    monthly_expenses: float = Field(gt=0, description="Essential monthly spending (rent, food, debt payments).")
    monthly_savings: float = Field(ge=0, description="Amount the user can invest each month.")
    emergency_fund_months: float = Field(default=6, ge=0, description="Target emergency fund, in months of expenses.")
    risk_tolerance: RiskTolerance
    max_drawdown_tolerance: float = Field(
        gt=0, le=1, description="Largest peak-to-trough portfolio loss the user can stomach, e.g. 0.25."
    )
    investment_horizon_years: int = Field(ge=0)
    filing_status: FilingStatus = FilingStatus.SINGLE
    state: str = Field(default="NY", description="Two-letter US state code, for state tax.")
    employer: str | None = None
    employer_ticker: str | None = Field(default=None, description="Used by the job-risk flag.")
    employer_industry: str | None = None
    planned_purchases: list[PlannedPurchase] = Field(default_factory=list)


class TaxLot(FolioModel):
    ticker: str
    shares: float = Field(gt=0)
    cost_basis_per_share: float = Field(ge=0)
    acquired: date

    @property
    def cost_basis(self) -> float:
        return self.shares * self.cost_basis_per_share


class Account(FolioModel):
    id: str = Field(description="Stable id referenced by trades, e.g. 'taxable-1'.")
    name: str
    type: AccountType
    institution: str | None = None
    cash_balance: float = Field(default=0, ge=0)
    lots: list[TaxLot] = Field(default_factory=list)
    annual_contribution_room: float | None = Field(
        default=None, ge=0, description="Remaining contribution room this year (tax-advantaged accounts)."
    )

    @property
    def tickers(self) -> list[str]:
        return sorted({lot.ticker for lot in self.lots})


class ConstraintKind(StrEnum):
    EMERGENCY_FUND = "emergency_fund"  # keep N months of expenses in cash
    PLANNED_PURCHASE = "planned_purchase"  # reserve cash for a dated purchase
    MAX_DRAWDOWN = "max_drawdown"  # stress-test loss must stay under value (decimal)
    MAX_POSITION_WEIGHT = "max_position_weight"  # single security cap, look-through (decimal)
    MAX_SECTOR_WEIGHT = "max_sector_weight"  # sector cap (decimal); set `sector`
    EXCLUDE_TICKER = "exclude_ticker"  # never buy `ticker`
    MAX_TURNOVER = "max_turnover"  # fraction of portfolio traded (decimal)
    MAX_TAX_COST = "max_tax_cost"  # realized-gains tax budget (USD)
    MIN_CASH = "min_cash"  # minimum investable cash left over (USD)
    CUSTOM = "custom"  # free-text; checked by the Advisor, not the optimizer


class Constraint(FolioModel):
    id: str
    kind: ConstraintKind
    hard: bool = Field(description="Hard constraints can never be relaxed; soft ones can, with an explanation.")
    value: float | None = None
    ticker: str | None = None
    sector: str | None = None
    description: str
    source: str = Field(default="user", description="'user', 'default' (from config), or the agent that added it.")

    @model_validator(mode="after")
    def _check_fields(self) -> Constraint:
        needs_value = {
            ConstraintKind.MAX_DRAWDOWN,
            ConstraintKind.MAX_POSITION_WEIGHT,
            ConstraintKind.MAX_SECTOR_WEIGHT,
            ConstraintKind.MAX_TURNOVER,
            ConstraintKind.MAX_TAX_COST,
            ConstraintKind.MIN_CASH,
            ConstraintKind.EMERGENCY_FUND,
            ConstraintKind.PLANNED_PURCHASE,
        }
        if self.kind in needs_value and self.value is None:
            raise ValueError(f"Constraint {self.id!r} of kind {self.kind.value} needs a value")
        if self.kind == ConstraintKind.EXCLUDE_TICKER and not self.ticker:
            raise ValueError(f"Constraint {self.id!r} of kind exclude_ticker needs a ticker")
        if self.kind == ConstraintKind.MAX_SECTOR_WEIGHT and not self.sector:
            raise ValueError(f"Constraint {self.id!r} of kind max_sector_weight needs a sector")
        return self


class Persona(FolioModel):
    """Everything the user provides. This is what tests/fixtures/personas/*.json contain."""

    id: str
    profile: UserProfile
    accounts: list[Account]
    constraints: list[Constraint] = Field(default_factory=list)
    request: str = Field(
        default="Review my portfolio and tell me where to invest my next savings.",
        description="The user's question in their own words. Untrusted: sanitized before any LLM sees it.",
    )
