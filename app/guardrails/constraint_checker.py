"""Constraint checker: deterministic check of the final proposal against every user constraint.

Owner: Taylor Do (real version merges Nov 20). No LLM: pure arithmetic over FolioState.
"""

from __future__ import annotations

from app.schemas import AgentFinding, AgentName, ConstraintCheckReport, ConstraintStatus, FolioState


def check_constraints(state: FolioState) -> ConstraintCheckReport:
    """PLACEHOLDER: marks every constraint as met; flags binding/relaxed from the proposal."""
    binding = set(state.proposal.binding_constraints) if state.proposal else set()
    relaxed = set(state.proposal.relaxed_constraints) if state.proposal else set()
    statuses = [
        ConstraintStatus(
            constraint_id=c.id,
            met=True,
            binding=c.id in binding,
            relaxed=c.id in relaxed,
            detail=f"{c.description} (placeholder check)",
        )
        for c in state.constraints
    ]
    hard_ids = {c.id for c in state.constraints if c.hard}
    passed = all(s.met for s in statuses if s.constraint_id in hard_ids)
    return ConstraintCheckReport(passed=passed, statuses=statuses)


def constraint_checker_node(state: FolioState) -> dict:
    """Graph node `constraint_checker`. Writes: constraint_check, activity."""
    report = check_constraints(state)
    n_met = sum(s.met for s in report.statuses)
    return {
        "constraint_check": report,
        "activity": [
            AgentFinding(
                agent=AgentName.CONSTRAINT_CHECKER,
                title=f"{n_met}/{len(report.statuses)} constraints met (placeholder)",
            )
        ],
    }
