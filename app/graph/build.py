"""Builds the FolioMind LangGraph. Owner: Taylor Do.

Flow:
    sanitize -> cashflow -> advisor_plan -> approve_plan -> (rejected? END) -> exposure -> risk_pre
    -> vehicle_scout -> equity_analyst -> optimizer -> risk_post
    -> (veto and rounds left? back to optimizer) -> constraint_checker
    -> advisor_explain -> verifier -> approve_recommendation -> END

Every node is `fn(state: FolioState) -> dict` returning only the fields it owns.
To replace a placeholder, keep the function name and signature in your module; this file
should not need to change.

Human approval: `run()` is the non-interactive path (auto-approves; tests, eval, dashboard v1).
`start_run()` / `resume_run()` pause at each approval step with LangGraph `interrupt()` and resume with the
user's decision; they keep checkpoints in memory, keyed by `thread_id`.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.agents.advisor import advisor_explain_node, advisor_plan_node
from app.agents.optimizer import optimizer_node
from app.agents.research_equity import equity_analyst_node
from app.agents.research_vehicle import vehicle_scout_node
from app.agents.risk import exposure_node, risk_post_node, risk_pre_node
from app.engines.cashflow import cashflow_node
from app.graph.human import approve_plan_node, approve_recommendation_node
from app.graph.routing import after_approve_plan, after_risk_post
from app.guardrails.constraint_checker import constraint_checker_node
from app.guardrails.sanitize import sanitize_node
from app.guardrails.verifier import verifier_node
from app.schemas import FolioState, Persona

NODES = {
    "sanitize": sanitize_node,
    "cashflow": cashflow_node,
    "advisor_plan": advisor_plan_node,
    "approve_plan": approve_plan_node,
    "exposure": exposure_node,
    "risk_pre": risk_pre_node,
    "vehicle_scout": vehicle_scout_node,
    "equity_analyst": equity_analyst_node,
    "optimizer": optimizer_node,
    "risk_post": risk_post_node,
    "constraint_checker": constraint_checker_node,
    "advisor_explain": advisor_explain_node,
    "verifier": verifier_node,
    "approve_recommendation": approve_recommendation_node,
}

LINEAR_EDGES = [
    (START, "sanitize"),
    ("sanitize", "cashflow"),
    ("cashflow", "advisor_plan"),
    ("advisor_plan", "approve_plan"),
    ("exposure", "risk_pre"),
    ("risk_pre", "vehicle_scout"),
    ("vehicle_scout", "equity_analyst"),
    ("equity_analyst", "optimizer"),
    ("optimizer", "risk_post"),
    ("constraint_checker", "advisor_explain"),
    ("advisor_explain", "verifier"),
    ("verifier", "approve_recommendation"),
    ("approve_recommendation", END),
]


def build_graph(checkpointer: Any | None = None):
    graph = StateGraph(FolioState)
    for name, fn in NODES.items():
        graph.add_node(name, fn)
    for a, b in LINEAR_EDGES:
        graph.add_edge(a, b)
    graph.add_conditional_edges(
        "risk_post",
        after_risk_post,
        {"optimizer": "optimizer", "constraint_checker": "constraint_checker"},
    )
    graph.add_conditional_edges("approve_plan", after_approve_plan, {"exposure": "exposure", "end": END})
    return graph.compile(checkpointer=checkpointer)


def run(persona: Persona) -> FolioState:
    """Run the whole graph for one persona, approving automatically, and return the final state."""
    app = build_graph()
    result = app.invoke(FolioState.from_persona(persona, auto_approve=True))
    return FolioState.model_validate(result)


# ---------------------------------------------------------------------------
# Interactive runs (human-in-the-loop)
# ---------------------------------------------------------------------------

_CHECKPOINTER = InMemorySaver()
_INTERACTIVE = None


def _interactive_graph():
    global _INTERACTIVE
    if _INTERACTIVE is None:
        _INTERACTIVE = build_graph(checkpointer=_CHECKPOINTER)
    return _INTERACTIVE


@dataclass
class RunStep:
    """Where an interactive run stands: paused at an approval (`pending` set) or finished (`pending` None)."""

    thread_id: str
    state: FolioState
    pending: dict | None = None

    @property
    def done(self) -> bool:
        return self.pending is None


def _step(thread_id: str) -> RunStep:
    snapshot = _interactive_graph().get_state({"configurable": {"thread_id": thread_id}})
    pending = snapshot.interrupts[0].value if snapshot.interrupts else None
    return RunStep(thread_id=thread_id, state=FolioState.model_validate(snapshot.values), pending=pending)


def start_run(persona: Persona, thread_id: str | None = None) -> RunStep:
    """Start a run that pauses for the user at the plan and recommendation steps."""
    thread_id = thread_id or uuid.uuid4().hex
    config = {"configurable": {"thread_id": thread_id}}
    _interactive_graph().invoke(FolioState.from_persona(persona, auto_approve=False), config)
    return _step(thread_id)


def resume_run(thread_id: str, decision: dict | bool) -> RunStep:
    """Resume a paused run with the user's decision (see app/graph/human.py for its shape)."""
    config = {"configurable": {"thread_id": thread_id}}
    graph = _interactive_graph()
    if not graph.get_state(config).interrupts:
        raise ValueError(f"Run {thread_id} is not waiting for a decision")
    graph.invoke(Command(resume=decision), config)
    return _step(thread_id)
