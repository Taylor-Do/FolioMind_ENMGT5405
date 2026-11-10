from app.config import load_config
from app.graph import build as build_mod
from app.graph.build import NODES, build_graph, run
from app.schemas import FolioState, Veto


def test_runs_end_to_end(persona):
    state = run(persona)
    assert state.recommendation is not None
    assert state.verification is not None and state.verification.passed
    assert state.constraint_check is not None
    assert [a.step for a in state.approvals] == ["plan", "recommendation"]


def test_every_node_reports_activity(persona):
    graph = build_graph()
    seen = []
    for chunk in graph.stream(FolioState.from_persona(persona), stream_mode="updates"):
        for node, update in chunk.items():
            seen.append(node)
            assert update.get("activity"), f"{node} added nothing to the activity feed"
            unknown = set(update) - set(FolioState.model_fields)
            assert not unknown, f"{node} returned unknown fields {unknown}"
    assert set(seen) == set(NODES)
    assert seen[0] == "sanitize" and seen[-1] == "approve_recommendation"


def test_negotiation_loop_stops_at_max_rounds(persona, monkeypatch):
    original = build_mod.risk_post_node

    def always_veto(state):
        update = original(state)
        update["risk_post"].veto = Veto(kind="risk", reason="test veto")
        return update

    monkeypatch.setitem(build_mod.NODES, "risk_post", always_veto)
    state = FolioState.model_validate(build_graph().invoke(FolioState.from_persona(persona)))
    assert state.negotiation_round == load_config("thresholds")["negotiation"]["max_rounds"]
    assert state.recommendation is not None
