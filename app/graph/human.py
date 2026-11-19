"""Human approval steps. Owner: Taylor Do. Design spec §3.2.4 (human-in-the-loop) and §3.3 (human oversight).

Two pauses, each a LangGraph `interrupt()`:

1. `approve_plan`: the user sees the Advisor's plan and their constraints, and approves, edits the constraints,
   or stops the run. Only the user can change constraints; agents never can.
2. `approve_recommendation`: the user sees the final recommendation with the guardrail results and records a
   decision. FolioMind never places trades; the decision is only logged.

`interrupt()` needs a checkpointer. Run interactively with `start_run` / `resume_run` in app/graph/build.py.
With `state.auto_approve=True` (tests, eval harness, the v1 dashboard) both steps record `auto_approved`
and never pause.

Guardrails come first: if the constraint checker or the verifier failed, or the Risk agent's veto is still
standing when the negotiation loop runs out of rounds, the recommendation is blocked. It is recorded as
`rejected` without asking the user to approve it, and the dashboard shows why.

Resume values (what the UI passes to `resume_run`):

    plan:            {"approved": bool, "note": str, "constraints": [Constraint-like dicts]}   # constraints optional
    recommendation:  {"approved": bool, "note": str}

A bare `True` / `False` is accepted as shorthand for {"approved": ...}.
"""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from app.schemas import AgentFinding, AgentName, ApprovalRecord, Constraint, FolioState, Severity

NOTE_LIMIT = 500


def _decision(raw: Any) -> dict:
    """Normalize a resume value. Anything unrecognized counts as NOT approved."""
    if isinstance(raw, bool):
        return {"approved": raw, "note": ""}
    if isinstance(raw, dict):
        return {**raw, "approved": raw.get("approved") is True, "note": str(raw.get("note") or "")[:NOTE_LIMIT]}
    return {"approved": False, "note": f"Unrecognized response {type(raw).__name__}; treated as not approved"}


def _finding(title: str, detail: str = "", severity: Severity = Severity.INFO) -> AgentFinding:
    return AgentFinding(agent=AgentName.HUMAN, title=title, detail=detail, severity=severity)


def _record(step: str, status: str, note: str, title: str, severity: Severity = Severity.INFO, **extra) -> dict:
    return {
        "approvals": [ApprovalRecord(step=step, status=status, note=note)],
        "activity": [_finding(title, note, severity)],
        **extra,
    }


# ---------------------------------------------------------------------------
# Payloads shown to the user (JSON-serializable)
# ---------------------------------------------------------------------------


def plan_payload(state: FolioState) -> dict:
    plan = state.plan
    return {
        "step": "plan",
        "question": "Does this plan match what you want? You can edit your constraints before the analysis runs.",
        "goal_summary": plan.goal_summary if plan else "",
        "steps": plan.steps if plan else [],
        "tickers_to_research": plan.tickers_to_research if plan else [],
        "questions_for_user": plan.questions_for_user if plan else [],
        "constraints": [c.model_dump(mode="json") for c in state.constraints],
        "investable_now": state.cashflow.investable_now if state.cashflow else None,
    }


def recommendation_payload(state: FolioState) -> dict:
    rec = state.recommendation
    return {
        "step": "recommendation",
        "question": "Do you accept this recommendation? FolioMind never places trades; you act on it yourself.",
        "headline": rec.headline if rec else "",
        "summary": rec.summary if rec else "",
        "trades": [t.model_dump(mode="json") for t in (state.proposal.trades if state.proposal else [])],
        "constraint_statuses": [s.model_dump(mode="json") for s in (rec.constraint_statuses if rec else [])],
        "verification_passed": bool(state.verification and state.verification.passed),
        "disclaimer": rec.disclaimer if rec else "",
    }


# ---------------------------------------------------------------------------
# Guardrail gate
# ---------------------------------------------------------------------------


def guardrail_failures(state: FolioState) -> list[str]:
    """Why the recommendation may not be presented for approval (empty list = it may)."""
    reasons = []
    if state.recommendation is None:
        reasons.append("no recommendation was produced")
    cc = state.constraint_check
    if cc is None or not cc.passed:
        failed = [s.constraint_id for s in cc.statuses if not s.met] if cc else []
        reasons.append("hard constraint check failed" + (f" ({', '.join(failed)})" if failed else ""))
    v = state.verification
    if v is None or not v.passed:
        n = sum(c.status != "supported" for c in v.checks) if v else 0
        reasons.append(f"fact-check failed ({n} claim(s) not supported)" if v else "fact-check did not run")
    veto = state.risk_post.veto if state.risk_post else None
    if veto is not None:
        reasons.append(
            f"Risk {veto.kind} veto still standing after {state.negotiation_round} negotiation round(s): {veto.reason}"
        )
    return reasons


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


def approve_plan_node(state: FolioState) -> dict:
    """Graph node `approve_plan`: user confirms the plan and constraints before analysis.

    Writes: approvals, activity, and constraints if the user edited them.
    """
    if state.auto_approve:
        return _record("plan", "auto_approved", "auto_approve=True", "Plan approved automatically (auto_approve)")

    decision = _decision(interrupt(plan_payload(state)))
    if not decision["approved"]:
        note = decision["note"] or "User stopped the run at the plan step"
        return _record("plan", "rejected", note, "Plan rejected by the user; analysis stopped", Severity.WARNING)

    extra: dict = {}
    edited = decision.get("constraints")
    if edited is not None:
        try:
            constraints = [c if isinstance(c, Constraint) else Constraint.model_validate(c) for c in edited]
        except Exception as exc:  # noqa: BLE001 - invalid edit: keep the original constraints, say so
            note = f"Constraint edits were invalid and ignored: {exc}"[:NOTE_LIMIT]
            return _record("plan", "approved", note, "Plan approved; constraint edits ignored", Severity.WARNING)
        extra["constraints"] = constraints
        before = {c.id for c in state.constraints}
        after = {c.id for c in constraints}
        changes = f"{len(after - before)} added, {len(before - after)} removed, {len(after & before)} kept"
        decision["note"] = (decision["note"] + f" (constraints edited: {changes})").strip()
    return _record("plan", "approved", decision["note"], "Plan approved by the user", **extra)


def approve_recommendation_node(state: FolioState) -> dict:
    """Graph node `approve_recommendation`: guardrails gate, then the user's decision. Writes: approvals, activity."""
    blocked = guardrail_failures(state)
    if blocked:
        note = "Blocked by guardrails: " + "; ".join(blocked)
        return _record("recommendation", "rejected", note, "Recommendation blocked by guardrails", Severity.CRITICAL)
    if state.auto_approve:
        return _record("recommendation", "auto_approved", "auto_approve=True", "Recommendation approved automatically")

    decision = _decision(interrupt(recommendation_payload(state)))
    if decision["approved"]:
        return _record("recommendation", "approved", decision["note"], "Recommendation accepted by the user")
    note = decision["note"] or "User declined the recommendation"
    return _record("recommendation", "rejected", note, "Recommendation declined by the user")


def plan_rejected(state: FolioState) -> bool:
    """True if the user stopped the run at the plan step (used by routing)."""
    plans = [a for a in state.approvals if a.step == "plan"]
    return bool(plans) and plans[-1].status == "rejected"
