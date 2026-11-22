"""Synchronous access to the FolioMind MCP server from inside FolioMind. Owner: Taylor Do (Nov 22).

The Ask FolioMind chat and the research agents (Advisor, Vehicle Scout, Equity Analyst) talk to the server
through a real MCP client session (in-process transport: same protocol as Claude Desktop, no subprocess).
`FolioMindTools` hides the async API:

    tools = FolioMindTools(ReviewContext(state), allowed=("what_if", "goal_check"))
    tools.specs()                       # tool definitions for Claude (name, description, input_schema)
    tools.call("what_if", {"ticker": "VXUS", "min_weight": 0.2})   # -> dict (or {"error": ...})
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterable
from typing import Any

from mcp.client.client import Client

from app.mcp.server import ReviewContext, build_server

MAX_RESULT_CHARS = 8000  # what a model sees of one tool result


def _run(coro):
    """Run a coroutine from sync code, also when the caller already has an event loop (run it in a thread)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    box: dict[str, Any] = {}

    def target():
        try:
            box["value"] = asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller's thread
            box["error"] = exc

    t = threading.Thread(target=target)
    t.start()
    t.join()
    if "error" in box:
        raise box["error"]
    return box["value"]


class FolioMindTools:
    def __init__(self, ctx: ReviewContext | None = None, allowed: Iterable[str] | None = None):
        self.ctx = ctx or ReviewContext()
        self.server = build_server(self.ctx)
        self.allowed = set(allowed) if allowed else None
        self._specs: list[dict] | None = None

    def specs(self) -> list[dict]:
        """Tool definitions in the shape Claude's tool use expects."""
        if self._specs is None:

            async def go():
                async with Client(self.server) as c:
                    return (await c.list_tools()).tools

            self._specs = [
                {"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
                for t in _run(go())
                if self.allowed is None or t.name in self.allowed
            ]
        return self._specs

    def call(self, name: str, arguments: dict | None = None) -> dict:
        """Call one tool over MCP. Errors come back as {"error": message}, never as exceptions."""
        if self.allowed is not None and name not in self.allowed:
            return {"error": f"Tool {name!r} is not available here."}

        async def go():
            async with Client(self.server) as c:
                return await c.call_tool(name, arguments or {})

        try:
            res = _run(go())
        except Exception as exc:  # noqa: BLE001 - transport or validation failure: report, don't crash
            return {"error": f"{type(exc).__name__}: {exc}"[:500]}
        text = "".join(getattr(c, "text", "") for c in res.content)
        if res.is_error:
            return {"error": text[:500] or "Tool failed"}
        try:
            out = json.loads(text)
        except ValueError:
            out = {"text": text}
        return out if isinstance(out, dict) else {"result": out}


def as_text(result: dict) -> str:
    """A tool result as the compact JSON a model reads."""
    return json.dumps(result, default=str)[:MAX_RESULT_CHARS]


def research(llm, tools: FolioMindTools, system: str, brief: str, max_calls: int, timeout: float = 60) -> list[dict]:
    """The agents' tool loop: the model may call up to `max_calls` allowed tools, then stops.

    Returns [{"tool", "arguments", "result"}] in call order. Tool results go back to the model as ToolMessages;
    callers treat them as untrusted data (fenced, sanitized) wherever they reach another prompt.
    """
    from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

    bound = llm.bind_tools(tools.specs())
    messages = [SystemMessage(system), HumanMessage(brief)]
    results: list[dict] = []
    while len(results) < max_calls:
        reply = bound.invoke(messages, config={"timeout": timeout})
        calls = (getattr(reply, "tool_calls", None) or [])[: max_calls - len(results)]
        if not calls:
            break
        messages.append(reply)
        for call in calls:
            args = call.get("args") or {}
            result = tools.call(call["name"], args)
            results.append({"tool": call["name"], "arguments": args, "result": result})
            messages.append(ToolMessage(as_text(result), tool_call_id=call["id"]))
    return results
