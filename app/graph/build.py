"""Builds the FolioMind LangGraph. Owner: Taylor Do.

Flow:
    sanitize -> cashflow -> advisor_plan -> approve_plan -> (rejected? END) -> exposure -> risk_pre
    -> vehicle_scout -> equity_analyst -> optimizer -> risk_post
    -> (veto and rounds left? back to optimizer) -> constraint_checker
    -> advisor_explain -> verifier -> (unsupported figure and retries left? back to advisor_explain)
    -> approve_recommendation -> END

Every node is `fn(state: FolioState) -> dict` returning only the fields it owns.
To replace a placeholder, keep the function name and signature in your module; this file
should not need to change.

Human approval: `run()` is the non-interactive path (auto-approves; tests, eval, dashboard v1).
`stream_run()` yields live events for the dashboard's activity feed (node started / finished, then paused or
done). With `interactive=True` it pauses at each approval step with LangGraph `interrupt()`; resume with
`stream_run(thread_id=..., resume=decision)`, or use the blocking `start_run()` / `resume_run()`. Interactive
checkpoints are kept in memory, keyed by `thread_id`.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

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
from app.graph.routing import after_approve_plan, after_risk_post, after_verifier
from app.guardrails.constraint_checker import constraint_checker_node
from app.guardrails.sanitize import sanitize_node
from app.guardrails.verifier import verifier_node
from app.schemas import AgentFinding, FolioState, Persona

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
    graph.add_conditional_edges(
        "verifier",
        after_verifier,
        {"advisor_explain": "advisor_explain", "approve_recommendation": "approve_recommendation"},
    )
    return graph.compile(checkpointer=checkpointer)


def run(persona: Persona) -> FolioState:
    """Run the whole graph for one persona, approving automatically, and return the final state."""
    app = build_graph()
    result = app.invoke(FolioState.from_persona(persona, auto_approve=True))
    return FolioState.model_validate(result)


# ---------------------------------------------------------------------------
# Streaming and interactive runs (human-in-the-loop)
# ---------------------------------------------------------------------------

NODE_LABELS = {
    "sanitize": "Checking your request for prompt injection",
    "cashflow": "Working out how much you can safely invest",
    "advisor_plan": "Advisor planning the analysis",
    "approve_plan": "Waiting for your OK on the plan",
    "exposure": "Measuring look-through exposure",
    "risk_pre": "Risk agent reviewing current holdings",
    "vehicle_scout": "Vehicle Scout shortlisting funds",
    "equity_analyst": "Equity Analyst researching stocks",
    "optimizer": "Optimizer proposing trades",
    "risk_post": "Risk agent reviewing the proposal",
    "constraint_checker": "Checking every constraint",
    "advisor_explain": "Advisor writing the explanation",
    "verifier": "Fact-checking the explanation",
    "approve_recommendation": "Final review",
}

_CHECKPOINTER = InMemorySaver()
_GRAPHS: dict[bool, Any] = {}


def _graph(interactive: bool):
    """Interactive runs need a checkpointer (to pause and resume); automatic runs do not keep any history."""
    if interactive not in _GRAPHS:
        _GRAPHS[interactive] = build_graph(checkpointer=_CHECKPOINTER if interactive else None)
    return _GRAPHS[interactive]


@dataclass
class RunStep:
    """Where a run stands: paused at an approval (`pending` set) or finished (`pending` None)."""

    thread_id: str
    state: FolioState
    pending: dict | None = None

    @property
    def done(self) -> bool:
        return self.pending is None


@dataclass
class StreamEvent:
    """One event for the live activity feed.

    kind: "started" / "finished" (a node), then exactly one "paused" (waiting for the user) or "done".
    """

    kind: Literal["started", "finished", "paused", "done"]
    node: str | None = None
    label: str = ""
    findings: list[AgentFinding] = field(default_factory=list)
    step: RunStep | None = None


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _step(thread_id: str) -> RunStep:
    snapshot = _graph(True).get_state(_config(thread_id))
    pending = snapshot.interrupts[0].value if snapshot.interrupts else None
    return RunStep(thread_id=thread_id, state=FolioState.model_validate(snapshot.values), pending=pending)


def stream_run(
    persona: Persona | None = None,
    *,
    interactive: bool = False,
    thread_id: str | None = None,
    resume: dict | bool | None = None,
) -> Iterator[StreamEvent]:
    """Run the graph and yield live events: node started / finished (with its new findings), then paused or done.

    Start: `stream_run(persona, interactive=...)`. Resume a paused interactive run:
    `stream_run(thread_id=..., resume=decision)`. Non-interactive runs approve automatically.
    """
    if resume is not None:
        if thread_id is None or not _graph(True).get_state(_config(thread_id)).interrupts:
            raise ValueError(f"Run {thread_id} is not waiting for a decision")
        interactive, payload = True, Command(resume=resume)
    else:
        if persona is None:
            raise ValueError("stream_run needs a persona to start a run")
        payload = FolioState.from_persona(persona, auto_approve=not interactive)
    thread_id = thread_id or uuid.uuid4().hex
    config = _config(thread_id) if interactive else None
    final = None
    for mode, chunk in _graph(interactive).stream(payload, config, stream_mode=["tasks", "updates", "values"]):
        if mode == "tasks" and "result" not in chunk:
            yield StreamEvent("started", chunk["name"], NODE_LABELS.get(chunk["name"], chunk["name"]))
        elif mode == "updates":
            for node, update in chunk.items():
                if node.startswith("__"):
                    continue
                found = list((update or {}).get("activity", []))
                yield StreamEvent("finished", node, NODE_LABELS.get(node, node), found)
        elif mode == "values":
            final = chunk
    if interactive:
        step = _step(thread_id)
    else:
        step = RunStep(thread_id=thread_id, state=FolioState.model_validate(final))
    yield StreamEvent("paused" if step.pending else "done", step=step)


def _last_step(events: Iterator[StreamEvent]) -> RunStep:
    step = None
    for event in events:
        step = event.step or step
    return step


def start_run(persona: Persona, thread_id: str | None = None) -> RunStep:
    """Start a run that pauses for the user at the plan and recommendation steps."""
    return _last_step(stream_run(persona, interactive=True, thread_id=thread_id))


def resume_run(thread_id: str, decision: dict | bool) -> RunStep:
    """Resume a paused run with the user's decision (see app/graph/human.py for its shape)."""
    return _last_step(stream_run(thread_id=thread_id, resume=decision))
