"""Research agent, Vehicle Scout mode. Owner: Lakshmi Anupama Tamarapalli (merges Nov 16).

Planned: read exposure gaps, apply asset-class lenses (cost, tracking, liquidity, tax efficiency),
and shortlist instruments from config/universe.yaml only.
"""

from __future__ import annotations

from app.schemas import (
    PLACEHOLDER_SOURCE,
    AgentFinding,
    AgentName,
    CandidateInstrument,
    FolioState,
    VehicleShortlist,
)


def vehicle_scout_node(state: FolioState) -> dict:
    """Graph node `vehicle_scout`. Writes: vehicle_shortlist, activity."""
    gaps = state.exposure.exposure_gaps if state.exposure else []
    shortlist = VehicleShortlist(
        gaps=gaps,
        candidates=[
            CandidateInstrument(
                ticker="VXUS",
                name="Vanguard Total International Stock ETF",
                asset_class="international_equity",
                expense_ratio=0.0005,
                fills_gap="international_equity",
                lens="cost",
                rationale="Placeholder: low-cost broad international exposure",
                sources=[PLACEHOLDER_SOURCE],
            )
        ],
    )
    return {
        "vehicle_shortlist": shortlist,
        "activity": [
            AgentFinding(
                agent=AgentName.VEHICLE_SCOUT,
                title=f"Shortlisted {len(shortlist.candidates)} instrument(s) (placeholder)",
                tickers=[c.ticker for c in shortlist.candidates],
            )
        ],
    }
