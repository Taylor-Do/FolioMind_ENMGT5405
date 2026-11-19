"""FolioMind dashboard v2. Run from the repository root with Streamlit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.fixtures import list_personas, load_persona  # noqa: E402
from app.graph.build import stream_run  # noqa: E402
from app.report.card_builder import build_security_cards  # noqa: E402
from app.schemas import Constraint  # noqa: E402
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


def render_card(card):
    sec = card.recommendation
    size = sec.sizing
    with st.container(border=True):
        st.subheader(f"{sec.ticker} | {sec.action.value.upper()}")
        st.caption(f"{sec.name} | Account: {sec.account_id or 'not specified'}")
        cols = st.columns(3)
        cols[0].metric("Target position", f"${size.dollars:,.0f}")
        cols[1].metric("Portfolio weight", f"{size.weight:.1%}")
        cols[2].metric("Position stress loss", f"${size.stress_loss_dollars:,.0f}")
        st.write(sec.rationale)
        st.write(size.explanation)
        st.caption(f"Why not more? {size.limiting_factor.value.replace('_', ' ').title()}")
        with st.expander("Sizing & funding"):
            st.write(f"Equivalent to {size.months_of_expenses:.1f} months of essential expenses.")
            if size.trade_dollars is not None:
                st.write(f"Change in position: ${size.trade_dollars:+,.0f}")
            if size.near_optimal_range is not None:
                low, high = size.near_optimal_range
                st.write(f"Near-optimal range: ${low:,.0f} to ${high:,.0f}")
            if size.waterfall:
                st.dataframe([r.model_dump(mode="json") for r in size.waterfall], hide_index=True)
            if size.size_by_confidence:
                st.write("Position size by research confidence", size.size_by_confidence)
            if size.funding:
                st.dataframe([r.model_dump() for r in size.funding], hide_index=True)
            if size.staging_plan:
                st.dataframe([r.model_dump() for r in size.staging_plan], hide_index=True)
        with st.expander("Risk, exposure & tax"):
            st.write(sec.risk_summary or "Security risk summary unavailable.")
            if card.stress_loss_pct is not None:
                st.write(f"Post-trade scenario decline: {card.stress_loss_pct:.1%}")
            else:
                st.caption("Post-trade scenario decline unavailable.")
            for note in card.exposure_notes:
                st.write(note)
            if not card.exposure_notes:
                st.caption("Look-through exposure unavailable.")
            st.write(f"Estimated action tax impact: ${sec.tax_impact:,.2f} (negative means savings).")
        with st.expander("Research & peers"):
            st.write("Comparison peers: " + (", ".join(sec.peers) or "unavailable"))
            report = card.equity_report
            if report is None:
                st.info("Company research unavailable; funds may not have an equity report.")
            else:
                st.write(report.summary)
                st.write({k: v if v is not None else "Unavailable" for k, v in report.quality.model_dump().items()})
                if report.valuation:
                    v = report.valuation
                    st.write(
                        f"DCF bear / base / bull: ${v.bear_value:,.2f} / ${v.base_value:,.2f} / ${v.bull_value:,.2f}"
                    )
                    st.caption(f"Reported current price: ${v.current_price:,.2f}")
                    st.write("Valuation assumptions", v.assumptions)
                for risk in report.risk_factors:
                    st.write(f"{risk.title}: {risk.summary}")
            st.caption("Price history unavailable in the current dashboard input.")
        with st.expander("Evidence sources"):
            show_sources(card.sources)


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
        st.write(f"**{pending['headline']}**")
        st.write(pending["summary"])
        if pending["trades"]:
            st.dataframe(pending["trades"], hide_index=True)
        st.caption(pending["question"])
        cols = st.columns(2)
        if cols[0].button("Accept", type="primary"):
            resume({"approved": True}, persona_id)
        if cols[1].button("Decline"):
            resume({"approved": False}, persona_id)
        st.caption(pending["disclaimer"])


st.set_page_config(page_title="FolioMind | Portfolio review", layout="wide")
st.title("FolioMind")
st.caption("Your portfolio, in context. Educational decision support; you make the final call.")
st.sidebar.title("Portfolio review")
persona_id = st.sidebar.selectbox("Persona", list_personas())
persona = load_persona(persona_id)
st.sidebar.write(f"{persona.profile.name}, age {persona.profile.age}")
st.sidebar.write(f"Income: ${persona.profile.annual_income:,.0f}/year")
st.sidebar.write(f"Essential expenses: ${persona.profile.monthly_expenses:,.0f}/month")
st.sidebar.write(f"Monthly savings: ${persona.profile.monthly_savings:,.0f}")
st.sidebar.caption("Fictional test profile; amounts supplied by the persona fixture.")
st.sidebar.write(persona.request)
interactive = st.sidebar.checkbox("Let me approve the plan and the result", value=False)
if st.sidebar.button("Run FolioMind", type="primary"):
    for key in ("result", "pending", "thread_id"):
        st.session_state.pop(key, None)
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
    st.info("Choose a test profile, then select Run FolioMind.")
    st.subheader("Your goals & guardrails")
    st.dataframe([c.model_dump(mode="json") for c in persona.constraints], hide_index=True)
    st.stop()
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
cols = st.columns(4)
cols[0].metric("Investable now", f"${state.cashflow.investable_now:,.0f}" if state.cashflow else "Unavailable")
cols[1].metric("Expected annual return", f"{rec.expected_return:.1%}" if rec else "Unavailable")
cols[2].metric("Expected volatility", f"{rec.expected_volatility:.1%}" if rec else "Unavailable")
cols[3].metric("Scenario loss", f"${rec.stress_loss_dollars:,.0f}" if rec else "Unavailable")
st.download_button(
    "Download portfolio review",
    state.model_dump_json(indent=2),
    file_name=f"{persona_id}-review.json",
    mime="application/json",
)
overview, recommendations, allocation, constraints, activity, what_if, evaluation = st.tabs(
    [
        "Overview",
        "Recommendations",
        "Allocation & exposure",
        "Constraints & checks",
        "Agent activity",
        "What-if lab",
        "Evaluation",
    ]
)
with overview:
    st.subheader("Cash flow & goals")
    if state.cashflow:
        cf = state.cashflow
        st.dataframe(
            [
                {
                    "Monthly surplus": cf.monthly_surplus,
                    "Emergency fund target": cf.emergency_fund_target,
                    "Emergency fund gap": cf.emergency_fund_gap,
                    "Reserved for purchases": cf.reserved_for_purchases,
                }
            ],
            hide_index=True,
        )
        for note in cf.notes:
            st.write(note)
        with st.expander("Cash-flow sources"):
            show_sources(cf.sources)
    else:
        st.info("Cash-flow analysis unavailable.")
    for purchase in state.profile.planned_purchases:
        st.write(f"{purchase.name}: ${purchase.amount:,.0f} by {purchase.target_date.isoformat()}")
    if rec:
        for tradeoff in rec.tradeoffs:
            st.write(tradeoff)
        with st.expander("Recommendation sources"):
            show_sources(rec.sources)
with recommendations:
    cards = build_security_cards(state)
    if not cards:
        st.info("No security recommendations available.")
    for card in cards:
        render_card(card)
with allocation:
    if state.risk_pre or state.risk_post:
        st.subheader("Risk before and after the proposal")
        st.dataframe(
            [
                {
                    "Stage": label,
                    "Annual volatility": risk.annual_volatility,
                    "Daily VaR 95%": risk.var_95,
                    "Daily CVaR 95%": risk.cvar_95,
                    "Historical drawdown": risk.max_drawdown,
                    "Stress loss": risk.stress_test.portfolio_loss,
                    "Suitability passed": risk.suitability.passed,
                    "Veto": risk.veto.reason if risk.veto else None,
                }
                for label, risk in (("Current", state.risk_pre), ("Proposed", state.risk_post))
                if risk
            ],
            hide_index=True,
        )
        st.caption("Rates are decimals: 0.10 means 10%. Historical stress and daily tail-risk metrics differ.")
    if state.proposal:
        st.subheader("Proposed trades")
        st.dataframe([t.model_dump(mode="json") for t in state.proposal.trades], hide_index=True)
        st.caption(f"Turnover: {state.proposal.turnover:.1%} | Estimated tax: ${state.proposal.total_tax_cost:,.2f}")
    if rec and rec.target_weights:
        st.subheader("Proposed portfolio weights")
        st.bar_chart(pd.Series(rec.target_weights, name="Weight"))
    if state.exposure:
        st.subheader("Current underlying exposure")
        st.dataframe([x.model_dump() for x in state.exposure.top_underlying], hide_index=True)
        st.write("Current sector weights", state.exposure.sector_weights)
        if state.exposure.job_risk_flag:
            st.warning(state.exposure.job_risk_flag.detail or state.exposure.job_risk_flag.title)
        with st.expander("Exposure sources"):
            show_sources(state.exposure.sources)
    else:
        st.info("Current exposure analysis unavailable.")
with constraints:
    st.subheader("Your constraints")
    st.dataframe([c.model_dump(mode="json") for c in state.constraints], hide_index=True)
    if state.constraint_check:
        (st.success if state.constraint_check.passed else st.error)(
            "Constraint checks passed" if state.constraint_check.passed else "Constraint checks failed"
        )
        st.dataframe([s.model_dump() for s in state.constraint_check.statuses], hide_index=True)
    else:
        st.info("Constraint checks pending.")
    if state.verification:
        (st.success if state.verification.passed else st.error)(
            "Evidence verification passed" if state.verification.passed else "Evidence verification failed"
        )
        for check in state.verification.checks:
            st.write(f"{check.status}: {check.claim}")
            st.caption(check.evidence)
    else:
        st.info("Evidence verification pending.")
    for approval in state.approvals:
        st.write(f"{approval.step.title()}: {approval.status.replace('_', ' ')}")
with activity:
    if not state.activity:
        st.info("No agent activity available.")
    for finding in state.activity:
        with st.expander(f"{finding.agent.value} | {finding.severity.value} | {finding.title}"):
            st.write(finding.detail)
            show_sources(finding.sources)
if rec:
    st.caption(rec.disclaimer)
with what_if:
    render_what_if(persona, state)
with evaluation:
    render_evaluation()
