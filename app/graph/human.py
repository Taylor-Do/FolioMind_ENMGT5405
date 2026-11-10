"""Human approval steps. Owner: Taylor Do.

PLACEHOLDER: always auto-approves. The Nov 20 integration merge replaces this with LangGraph
`interrupt()` pauses (requires a checkpointer) when `state.auto_approve` is False.
"""

from __future__ import annotations

from app.schemas import AgentFinding, AgentName, ApprovalRecord, FolioState


def _approve(step: str, state: FolioState) -> dict:
    note = "auto_approve=True" if state.auto_approve else "placeholder: interactive approval not built yet"
    return {
        "approvals": [ApprovalRecord(step=step, status="auto_approved", note=note)],
        "activity": [AgentFinding(agent=AgentName.HUMAN, title=f"{step.capitalize()} approved ({note})")],
    }


def approve_plan_node(state: FolioState) -> dict:
    """Graph node `approve_plan`: user confirms the plan and constraints before analysis."""
    return _approve("plan", state)


def approve_recommendation_node(state: FolioState) -> dict:
    """Graph node `approve_recommendation`: user reviews the final recommendation."""
    return _approve("recommendation", state)
