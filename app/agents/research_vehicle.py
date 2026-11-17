"""Build a Vehicle Scout shortlist from the curated instrument universe."""

from app.schemas import AgentFinding, AgentName, FolioState
from app.tools.vehicle_scout import build_shortlist


def vehicle_scout_node(state: FolioState) -> dict:
    """Graph node: read exposure and publish the shortlist plus attributed activity."""
    shortlist, sources = build_shortlist(state.exposure)
    return {
        "vehicle_shortlist": shortlist,
        "activity": [
            AgentFinding(
                agent=AgentName.VEHICLE_SCOUT,
                title=f"Shortlisted {len(shortlist.candidates)} instrument(s)",
                tickers=[candidate.ticker for candidate in shortlist.candidates],
                sources=sources,
            )
        ],
    }
