"""FolioMind dashboard v2. Run from the repository root with Streamlit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from app.engines.preferences import merge, preference_constraints  # noqa: E402
from app.engines.preferences import summary as preference_summary  # noqa: E402
from app.fixtures import list_personas, load_persona  # noqa: E402
from app.graph.build import stream_run  # noqa: E402
from app.schemas import Constraint, FolioState  # noqa: E402
from ui.profile_form import fingerprint, render_profile_form  # noqa: E402
from ui.report import render_downloads, render_report, render_scan_status  # noqa: E402
from ui.workbench import render_evaluation, render_what_if  # noqa: E402


def show_sources(sources):
    if not sources:
        st.caption("Sources unavailable.")
    for source in sources:
        st.write(f"{source.name} {'(placeholder)' if source.is_placeholder else ''}")
        if source.detail:
            st.caption(source.detail)
        if source.retrieved_at:
            st.caption(f"Retrieved {source.retrieved_at.isoformat()}")
        if source.url and source.url.startswith(("https://", "http://")):
            st.link_button("View source", source.url)


def run_live(**kwargs):
    """Stream the graph into a live activity feed; return the final RunStep (paused or done)."""
    step = None
    with st.status("Reviewing your portfolio...", expanded=True) as feed:
        for event in stream_run(**kwargs):
            if event.kind == "started":
                feed.update(label=f"{event.label}...")
            elif event.kind == "finished":
                for finding in event.findings[:3]:
                    feed.write(f"**{event.label}**: {finding.title}")
            else:
                step = event.step
        feed.update(
            label="Paused for your review" if step and step.pending else "Review complete",
            state="complete",
            expanded=False,
        )
    return step


def keep(step, persona_id):
    st.session_state["thread_id"] = step.thread_id
    st.session_state["pending"] = step.pending
    st.session_state["pending_persona"] = persona_id
    st.session_state["pending_state"] = step.state if step.pending else None
    st.session_state["result"] = None if step.pending else step.state


def resume(decision, persona_id):
    try:
        keep(run_live(thread_id=st.session_state["thread_id"], resume=decision), persona_id)
    except Exception:
        st.session_state.pop("pending", None)
        st.error("The portfolio review could not finish. Check your data configuration and try again.")
        return
    st.rerun()


def render_pending(pending, persona_id):
    if pending["step"] == "plan":
        st.subheader("Approve the plan")
        st.write(pending["goal_summary"])
        for i, step_text in enumerate(pending["steps"], 1):
            st.write(f"{i}. {step_text}")
        for question in pending["questions_for_user"]:
            st.info(question)
        st.caption("Your constraints")
        st.dataframe(pending["constraints"], hide_index=True)
        with st.expander("Edit constraints before approving"):
            st.caption("Optional: edit the JSON list. Only your explicit approval applies these changes.")
            edited = st.text_area("Constraint JSON", json.dumps(pending["constraints"], indent=2))
        cols = st.columns(2)
        if cols[0].button("Approve plan", type="primary"):
            try:
                parsed = json.loads(edited)
                if not isinstance(parsed, list):
                    raise ValueError("Constraints must be a JSON list")
                constraints = [Constraint.model_validate(c).model_dump(mode="json") for c in parsed]
                if len({c["id"] for c in constraints}) != len(constraints):
                    raise ValueError("Duplicate constraint identifiers")
            except (ValueError, TypeError):
                st.error("Constraint edits are invalid. Use a JSON list of constraints with unique IDs.")
            else:
                resume({"approved": True, "constraints": constraints}, persona_id)
        if cols[1].button("Stop here"):
            resume({"approved": False, "note": "Stopped from the dashboard"}, persona_id)
    else:
        st.subheader("Review the recommendation")
        st.markdown(f"#### {pending['headline']}")
        st.write(pending["summary"])
        st.caption(pending["question"])
        cols = st.columns([1, 1, 4])
        if cols[0].button("Accept", type="primary"):
            resume({"approved": True}, persona_id)
        if cols[1].button("Decline"):
            resume({"approved": False}, persona_id)
        paused = st.session_state.get("pending_state")
        if paused is not None and paused.recommendation is not None:
            render_downloads(paused, persona_id, prefix="review")
            render_report(paused, prefix="review")
        st.caption(pending["disclaimer"])


st.set_page_config(page_title="FolioMind | Portfolio review", layout="wide")
st.title("FolioMind")
st.caption("Your portfolio, in context. Educational decision support; you make the final call.")
st.sidebar.title("Portfolio review")
persona_id = st.sidebar.selectbox("Start from an example profile", list_personas())
shown = st.session_state.get("result")
has_output = (shown is not None and shown.persona_id == persona_id) or (
    st.session_state.get("pending") and st.session_state.get("pending_persona") == persona_id
)
persona = render_profile_form(load_persona(persona_id), expanded=not has_output)
p = persona.profile
st.sidebar.write(f"{p.name}, age {p.age}")
st.sidebar.write(f"Income: ${p.annual_income:,.0f}/year")
st.sidebar.write(f"Essential expenses: ${p.monthly_expenses:,.0f}/month")
st.sidebar.write(f"Monthly savings: ${p.monthly_savings:,.0f}")
st.sidebar.write(
    f"Risk: {p.risk_tolerance.value}, worst loss {p.max_drawdown_tolerance:.0%}, {p.investment_horizon_years} years"
)
for line in preference_summary(p):
    st.sidebar.caption(line)
st.sidebar.caption("Fictional example profile; edit it under 'Your profile and goals'.")
render_scan_status()
interactive = st.sidebar.checkbox("Let me approve the plan and the result", value=False)
if st.sidebar.button("Run FolioMind", type="primary"):
    for key in ("result", "pending", "thread_id"):
        st.session_state.pop(key, None)
    st.session_state["run_fingerprint"] = fingerprint(persona)
    try:
        keep(run_live(persona=persona, interactive=interactive), persona_id)
    except Exception:
        st.error("The portfolio review could not finish. Check your data configuration and try again.")

pending = st.session_state.get("pending")
if pending and st.session_state.get("pending_persona") == persona_id:
    render_pending(pending, persona_id)
    st.stop()

state = st.session_state.get("result")
if state is None or state.persona_id != persona_id:
    st.info("Fill in your profile and goals above, then select Run FolioMind.")
    st.subheader("Your goals & guardrails")
    preview = FolioState.from_persona(persona)
    rules = merge(persona.constraints, preference_constraints(preview))
    st.dataframe(
        [
            {
                "Rule": c.description,
                "Type": "hard (never broken)" if c.hard else "soft (may give way)",
                "From": "your preferences" if c.id.startswith("pref-") else "your profile",
            }
            for c in rules
        ],
        hide_index=True,
    )
    st.caption("A cap on how much to invest now is added once your investable cash is known.")
    st.stop()
if st.session_state.get("run_fingerprint") not in (None, fingerprint(persona)):
    st.info("You changed your profile since this review. Select Run FolioMind to update it.", icon="🔄")
rec = state.recommendation
final_approval = state.approvals[-1] if state.approvals else None
if final_approval and final_approval.status == "rejected":
    st.warning(final_approval.note or "The recommendation was not approved.")
estimated = any(s.is_placeholder for f in state.activity for s in f.sources)
if estimated:
    st.caption("Some inputs are estimates or illustrative data; they are marked in the sources.")
if rec is None:
    st.warning("Review incomplete: no recommendation is available yet.")
else:
    st.subheader(rec.headline)
    st.write(rec.summary)
if rec is not None:
    render_downloads(state, persona_id)
extra = ("Agent activity", "What-if lab", "Evaluation")
if rec is not None:
    activity, what_if, evaluation = render_report(state, extra=extra)
else:
    st.info("No recommendation to show.")
    activity, what_if, evaluation = st.tabs(list(extra))
with activity:
    if not state.activity:
        st.info("No agent activity available.")
    for finding in state.activity:
        with st.expander(f"{finding.agent.value} | {finding.severity.value} | {finding.title}"):
            st.write(finding.detail)
            show_sources(finding.sources)
with what_if:
    render_what_if(persona, state)
with evaluation:
    render_evaluation()
if rec:
    st.caption(rec.disclaimer)
