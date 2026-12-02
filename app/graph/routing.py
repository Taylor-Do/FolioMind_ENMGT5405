"""Conditional edges. Owner: Taylor Do."""

from __future__ import annotations

from app.config import load_config
from app.graph.human import plan_rejected
from app.guardrails.verifier import grounding_failed, verifier_runs
from app.schemas import FolioState


def after_risk_post(state: FolioState) -> str:
    """Loop back to the optimizer on a veto, until the round limit; then move on and explain."""
    max_rounds = load_config("thresholds")["negotiation"]["max_rounds"]
    vetoed = state.risk_post is not None and state.risk_post.veto is not None
    if vetoed and state.negotiation_round < max_rounds:
        return "optimizer"
    return "constraint_checker"


def after_approve_plan(state: FolioState) -> str:
    """Stop if the user rejected the plan; otherwise start the analysis."""
    return "end" if plan_rejected(state) else "exposure"


def after_verifier(state: FolioState) -> str:
    """Rewrite the explanation when a narrative figure is unsupported, at most `advisor.max_regenerations` times.

    Other failures (a failed hard constraint, a standing veto) are not fixed by rewording; they go straight to
    the approval step, which blocks the recommendation.
    """
    limit = load_config("thresholds").get("advisor", {}).get("max_regenerations", 2)
    if grounding_failed(state.verification) and verifier_runs(state) <= limit:
        return "advisor_explain"
    return "approve_recommendation"
