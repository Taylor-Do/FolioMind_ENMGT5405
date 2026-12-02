"""Usage tracking for Claude calls (app/llm.py) and the harness's Claude-or-rules labels (eval/harness.py)."""

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from app import llm
from app.fixtures import load_persona
from app.schemas import AgentFinding, AgentName, FolioState
from eval.harness import llm_modes


def _response(tokens_in: int, tokens_out: int) -> LLMResult:
    message = AIMessage(
        "ok",
        usage_metadata={"input_tokens": tokens_in, "output_tokens": tokens_out, "total_tokens": tokens_in + tokens_out},
    )
    return LLMResult(generations=[[ChatGeneration(message=message)]])


def test_usage_tracker_counts_calls_tokens_and_errors_per_agent():
    llm.reset_usage()
    advisor, scout = llm._usage_handler("advisor"), llm._usage_handler("vehicle_scout")
    advisor.on_llm_end(_response(100, 20))
    advisor.on_llm_end(_response(50, 10))
    scout.on_llm_error(TimeoutError())
    usage = llm.usage_snapshot()
    assert usage["advisor"] == {"calls": 2, "errors": 0, "input_tokens": 150, "output_tokens": 30}
    assert usage["vehicle_scout"] == {"calls": 0, "errors": 1, "input_tokens": 0, "output_tokens": 0}
    llm.reset_usage()
    assert llm.usage_snapshot() == {}


def _state_with(*titles: str) -> FolioState:
    state = FolioState.from_persona(load_persona("mid_career"))
    return state.model_copy(update={"activity": [AgentFinding(agent=AgentName.ADVISOR, title=t) for t in titles]})


def test_llm_modes_reads_claude_and_fallback_markers():
    modes = llm_modes(
        _state_with(
            "Plan drafted (Claude): 4 steps",
            "Recommendation explained (Claude)",
            "Recommendation explained (template), attempt 3",  # the last attempt wins
        )
    )
    assert modes["advisor_plan"] == "claude"
    assert modes["advisor_explain"] == "rules"
    assert modes["explain_attempts"] == 2
    assert modes["optimizer_setup"] is None  # no marker: the step did not report a mode


def test_llm_modes_without_claude():
    modes = llm_modes(_state_with("Plan drafted (rules): 4 steps", "Recommendation explained (template)"))
    assert modes["advisor_plan"] == "rules" and modes["advisor_explain"] == "rules"
