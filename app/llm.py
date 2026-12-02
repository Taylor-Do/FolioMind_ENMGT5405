"""One place that hands each agent its model. Owner: Taylor Do.

Usage inside an agent:
    from app.llm import get_llm
    llm = get_llm("equity_analyst")
    report = llm.with_structured_output(EquityReport).invoke(messages)

Models and limits live in config/models.yaml; override per agent with FOLIOMIND_MODEL_<AGENT>.
"""

from __future__ import annotations

import os
import threading
from collections import defaultdict
from typing import Any

from app.config import load_config

# ---------------------------------------------------------------------------
# Usage tracking: every model handed out by get_llm() counts its calls, errors and tokens per agent, so the
# evaluation harness can report which agents really used Claude and what a review costs in tokens.
# ---------------------------------------------------------------------------

_USAGE_LOCK = threading.Lock()
_USAGE: dict[str, dict[str, int]] = defaultdict(
    lambda: {"calls": 0, "errors": 0, "input_tokens": 0, "output_tokens": 0}
)


def reset_usage() -> None:
    with _USAGE_LOCK:
        _USAGE.clear()


def usage_snapshot() -> dict[str, dict[str, int]]:
    """Per-agent totals since the last reset_usage(): calls, errors, input_tokens, output_tokens."""
    with _USAGE_LOCK:
        return {agent: dict(counts) for agent, counts in _USAGE.items()}


def _usage_handler(agent: str):
    from langchain_core.callbacks import BaseCallbackHandler

    class UsageTracker(BaseCallbackHandler):
        def on_llm_end(self, response, **kwargs: Any) -> None:
            tokens_in = tokens_out = 0
            for generations in response.generations:
                for gen in generations:
                    meta = getattr(getattr(gen, "message", None), "usage_metadata", None) or {}
                    tokens_in += int(meta.get("input_tokens", 0))
                    tokens_out += int(meta.get("output_tokens", 0))
            with _USAGE_LOCK:
                counts = _USAGE[agent]
                counts["calls"] += 1
                counts["input_tokens"] += tokens_in
                counts["output_tokens"] += tokens_out

        def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
            with _USAGE_LOCK:
                _USAGE[agent]["errors"] += 1

    return UsageTracker()


def model_settings(agent: str) -> dict[str, Any]:
    cfg = load_config("models")
    settings = dict(cfg.get("default", {}))
    settings.update(cfg.get("agents", {}).get(agent, {}))
    override = os.getenv(f"FOLIOMIND_MODEL_{agent.upper()}")
    if override:
        settings["model"] = override
    return settings


def get_llm(agent: str, **overrides: Any):
    """Return a LangChain chat model for `agent`. Raises if no API key is configured."""
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key, "
            "or keep FOLIOMIND_PLACEHOLDER=1 to run without an LLM."
        )
    from langchain_anthropic import ChatAnthropic  # imported lazily so tests don't need the key

    settings = {**model_settings(agent), **overrides}
    kwargs: dict[str, Any] = {"model": settings["model"], "max_tokens": settings.get("max_tokens", 4096)}
    # Claude 5 models reject a non-default temperature, so send one only if config sets it explicitly.
    if settings.get("temperature") is not None:
        kwargs["temperature"] = settings["temperature"]
    return ChatAnthropic(**kwargs, callbacks=[_usage_handler(agent)])
