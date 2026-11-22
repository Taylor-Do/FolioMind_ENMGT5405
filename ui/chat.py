"""Ask FolioMind: the chat tab. Owner: Taylor Do (Nov 22).

Questions go to app/agents/chat.ask, which answers with FolioMind MCP tools (Claude when available, rules otherwise).
Each answer shows the tools it called, with their results, and whether every figure was traced to a tool result.
"""

from __future__ import annotations

import hashlib

import streamlit as st

from app.schemas import FolioState

SUGGESTIONS = (
    "Why was this recommended?",
    "What if I put 20% in VXUS?",
    "Can I reach $500k by 2040?",
    "What are the best healthcare opportunities today?",
)


def _key(state: FolioState) -> str:
    return "chat-" + hashlib.sha256(state.model_dump_json().encode()).hexdigest()[:12]


def _show(msg: dict) -> None:
    with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "📈"):
        st.markdown(msg["text"])
        if msg["role"] != "assistant":
            return
        if msg.get("tools"):
            with st.expander(f"Tools used (MCP): {len(msg['tools'])}", icon="🛠️"):
                for label, result in msg["tools"]:
                    st.code(label, language=None)
                    st.json(result, expanded=False)
        if msg.get("unsupported"):
            st.warning("These figures could not be traced to a tool result: " + ", ".join(msg["unsupported"]), icon="⚠️")
        elif msg.get("tools"):
            st.caption("✓ Every figure traced to a FolioMind tool result.")
        st.caption(
            (
                "Answered by Claude with FolioMind tools"
                if msg.get("mode") == "claude"
                else "Answered by FolioMind's rules with FolioMind tools"
            )
            + ". Educational, not advice."
        )


def render_chat(state: FolioState, prefix: str = "final") -> None:
    from app.agents.chat import ask, tool_label

    st.markdown("##### Ask FolioMind")
    st.caption(
        "Ask about this review: why something was chosen, what-ifs, goals, taxes, risk, or today's market scan. "
        "Answers come from FolioMind's MCP tools, so every number is computed by code, not by the model."
    )
    key = _key(state)
    history: list[dict] = st.session_state.setdefault(key, [])
    if not history:
        cols = st.columns(len(SUGGESTIONS))
        for col, text in zip(cols, SUGGESTIONS, strict=True):
            if col.button(text, key=f"{prefix}-suggest-{text}", width="stretch"):
                st.session_state[f"{prefix}-chat-pending"] = text
    for msg in history:
        _show(msg)
    question = st.chat_input("Ask about your review...", key=f"{prefix}-chat-input")
    question = question or st.session_state.pop(f"{prefix}-chat-pending", None)
    if not question:
        if history and st.button("Clear conversation", key=f"{prefix}-chat-clear"):
            st.session_state[key] = []
            st.rerun()
        return
    history.append({"role": "user", "text": question})
    _show(history[-1])
    pairs = [(m["role"], m["text"]) for m in history[:-1]]
    with st.spinner("Working it out with FolioMind tools..."):
        answer = ask(question, state, pairs)
    msg = {
        "role": "assistant",
        "text": answer.text,
        "tools": [(tool_label(t), t.result) for t in answer.tools],
        "unsupported": answer.unsupported,
        "mode": answer.mode,
    }
    history.append(msg)
    _show(msg)
