"""Input sanitizing against prompt injection. Owner: Max Charles (real version merges Nov 19).

Everything from outside (the user's request, news text, 10-K passages, API strings) is untrusted.
Planned: strip/flag instruction-like text, wrap untrusted text in clear delimiters before any LLM call,
and expose `sanitize_text(text) -> (clean_text, findings)` for other agents to reuse.
"""

from __future__ import annotations

from app.schemas import AgentFinding, AgentName, FolioState


def sanitize_text(text: str) -> tuple[str, list[AgentFinding]]:
    """PLACEHOLDER: returns the text unchanged with no findings."""
    return text.strip(), []


def sanitize_node(state: FolioState) -> dict:
    """Graph node `sanitize`. Writes: sanitized_request, activity."""
    clean, findings = sanitize_text(state.request)
    return {
        "sanitized_request": clean,
        "activity": findings
        + [AgentFinding(agent=AgentName.SANITIZER, title="Request checked for prompt injection (placeholder)")],
    }
