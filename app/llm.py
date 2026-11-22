"""One place that hands each agent its model. Owner: Taylor Do.

Usage inside an agent:
    from app.llm import get_llm
    llm = get_llm("equity_analyst")
    report = llm.with_structured_output(EquityReport).invoke(messages)

Models and limits live in config/models.yaml; override per agent with FOLIOMIND_MODEL_<AGENT>.
"""

from __future__ import annotations

import os
from typing import Any

from app.config import load_config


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
    return ChatAnthropic(**kwargs)
