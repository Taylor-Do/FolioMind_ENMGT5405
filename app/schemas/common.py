"""Shared building blocks used by every other schema module.

Owner: Taylor Do. Changing anything in app/schemas/ needs its own small PR (see CONTRIBUTING.md).
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class FolioModel(BaseModel):
    """Base class for every FolioMind schema.

    `extra="forbid"` makes typos in field names fail loudly instead of being silently dropped.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class AgentName(StrEnum):
    ADVISOR = "advisor"
    VEHICLE_SCOUT = "vehicle_scout"
    EQUITY_ANALYST = "equity_analyst"
    RISK = "risk"
    OPTIMIZER = "optimizer"
    VERIFIER = "verifier"
    CONSTRAINT_CHECKER = "constraint_checker"
    SANITIZER = "sanitizer"
    CASHFLOW = "cashflow"
    HUMAN = "human"
    SYSTEM = "system"


class Severity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class Source(FolioModel):
    """Where a number or claim came from. Every number shown to the user must trace to one."""

    name: str = Field(description="Data source or tool, e.g. 'yfinance', 'SEC EDGAR 10-K', 'risk_metrics'.")
    url: str | None = None
    retrieved_at: datetime | None = None
    detail: str | None = Field(default=None, description="e.g. filing accession number or query used.")
    is_placeholder: bool = Field(default=False, description="True for fake scaffold data.")


PLACEHOLDER_SOURCE = Source(name="placeholder", detail="Fake scaffold data", is_placeholder=True)
