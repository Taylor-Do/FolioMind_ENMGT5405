"""FolioMind dashboard v1. Run from the repository root with Streamlit."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.fixtures import list_personas, load_persona  # noqa: E402
from app.graph.build import run  # noqa: E402
from app.report.card_builder import build_security_cards  # noqa: E402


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


st.set_page_config(page_title="FolioMind | Portfolio review", layout="wide")
st.title("FolioMind")
st.caption("Your portfolio, in context. Educational decision support; you make the final call.")
st.warning("Demo integration: several agents still produce illustrative placeholder recommendations.")
st.sidebar.title("Portfolio review")
persona_id = st.sidebar.selectbox("Persona", list_personas())
persona = load_persona(persona_id)
st.sidebar.write(f"{persona.profile.name}, age {persona.profile.age}")
st.sidebar.write(f"Income: ${persona.profile.annual_income:,.0f}/year")
st.sidebar.write(f"Essential expenses: ${persona.profile.monthly_expenses:,.0f}/month")
st.sidebar.write(f"Monthly savings: ${persona.profile.monthly_savings:,.0f}")
st.sidebar.caption("Fictional test profile; amounts supplied by the persona fixture.")
st.sidebar.write(persona.request)
if st.sidebar.button("Run FolioMind", type="primary"):
    st.session_state.pop("result", None)
    try:
        with st.spinner("Reviewing your portfolio..."):
            st.session_state["result"] = run(persona)
    except Exception:
        st.error("The portfolio review could not finish. Check your data configuration and try again.")

state = st.session_state.get("result")
if state is None or state.persona_id != persona_id:
    st.info("Choose a test profile, then select Run FolioMind.")
    st.subheader("Your goals & guardrails")
    st.dataframe([c.model_dump(mode="json") for c in persona.constraints], hide_index=True)
    st.stop()
rec = state.recommendation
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
overview, recommendations, allocation, constraints, activity = st.tabs(
    ["Overview", "Recommendations", "Allocation & exposure", "Constraints & checks", "Agent activity"]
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
