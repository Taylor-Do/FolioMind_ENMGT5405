"""Conditional edges. Owner: Taylor Do."""

from __future__ import annotations

from app.config import load_config
from app.schemas import FolioState


def after_risk_post(state: FolioState) -> str:
    """Loop back to the optimizer on a veto, until the round limit; then move on and explain."""
    max_rounds = load_config("thresholds")["negotiation"]["max_rounds"]
    vetoed = state.risk_post is not None and state.risk_post.veto is not None
    if vetoed and state.negotiation_round < max_rounds:
        return "optimizer"
    return "constraint_checker"
