"""Card builder: turns final state into one display card per security. Owner: Anjana Solipuram (Nov 15).

Planned card sections: risk, hidden exposure, price history, peers, tax impact, sizing, deep dive.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.schemas import EquityReport, FolioState, SecurityRecommendation


@dataclass
class SecurityCard:
    recommendation: SecurityRecommendation
    equity_report: EquityReport | None = None
    stress_loss_pct: float | None = None
    exposure_notes: list[str] = field(default_factory=list)


def build_security_cards(state: FolioState) -> list[SecurityCard]:
    """PLACEHOLDER: joins each recommendation with its equity report and stress loss."""
    if state.recommendation is None:
        return []
    reports = {r.ticker: r for r in state.equity_reports}
    stress = state.risk_post.stress_test.per_ticker_loss if state.risk_post else {}
    return [
        SecurityCard(
            recommendation=sec,
            equity_report=reports.get(sec.ticker),
            stress_loss_pct=stress.get(sec.ticker),
        )
        for sec in state.recommendation.securities
    ]
