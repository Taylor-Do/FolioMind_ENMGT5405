"""Card builder: turns final state into one display card per security. Owner: Anjana Solipuram (Nov 15).

Planned card sections: risk, hidden exposure, price history, peers, tax impact, sizing, deep dive.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.schemas import EquityReport, FolioState, SecurityRecommendation, Source


@dataclass
class SecurityCard:
    recommendation: SecurityRecommendation
    equity_report: EquityReport | None = None
    stress_loss_pct: float | None = None
    exposure_notes: list[str] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)


def build_security_cards(state: FolioState) -> list[SecurityCard]:
    """Join existing agent evidence without fetching data or inventing missing values.

    Preserve recommendation order and account-specific rows. Post-trade stress is
    intentionally not replaced with current-portfolio risk when unavailable.
    """
    if state.recommendation is None:
        return []
    reports = {r.ticker: r for r in state.equity_reports}
    stress = state.risk_post.stress_test.per_ticker_loss if state.risk_post else {}
    cards = []
    for sec in state.recommendation.securities:
        report = reports.get(sec.ticker)
        notes = [sec.exposure_notes] if sec.exposure_notes else []
        sources = [*sec.sources, *sec.sizing.sources]
        if report:
            sources.extend(report.sources)
        if state.risk_post:
            sources.extend(state.risk_post.sources)
        if state.exposure:
            for underlying in state.exposure.top_underlying:
                if underlying.ticker == sec.ticker:
                    via = ", ".join(f"{ticker}: {weight:.1%}" for ticker, weight in underlying.via.items())
                    notes.append(f"Current look-through exposure: {underlying.total_weight:.1%} ({via}).")
            sources.extend(state.exposure.sources)
        unique = {s.model_dump_json(): s for s in sources}
        cards.append(SecurityCard(sec, report, stress.get(sec.ticker), notes, list(unique.values())))
    return cards
