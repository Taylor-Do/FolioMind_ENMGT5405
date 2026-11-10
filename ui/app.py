"""Starter Streamlit page: pick a persona, run the graph, show the result.

Run from the repo root:  streamlit run ui/app.py
Owner of the real dashboard: Anjana Solipuram (v1 Nov 15, v2 Nov 22).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make `app` importable

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.config import placeholder_mode  # noqa: E402
from app.fixtures import list_personas, load_persona  # noqa: E402
from app.graph.build import run  # noqa: E402
from app.report.card_builder import build_security_cards  # noqa: E402

st.set_page_config(page_title="FolioMind", layout="wide")
st.title("FolioMind")
st.caption("Educational decision support. FolioMind never places trades; you make the final call.")

if placeholder_mode():
    st.warning("Placeholder mode: every number on this page is fake scaffold data.")

persona_id = st.sidebar.selectbox("Persona", list_personas())
persona = load_persona(persona_id)
st.sidebar.write(f"**{persona.profile.name}**, {persona.profile.age}")
st.sidebar.write(f"Income ${persona.profile.annual_income:,.0f} / yr")
st.sidebar.write(f"Expenses ${persona.profile.monthly_expenses:,.0f} / mo")
st.sidebar.write(f"Request: _{persona.request}_")

if st.sidebar.button("Run FolioMind", type="primary"):
    with st.spinner("Agents working..."):
        st.session_state["result"] = run(persona)

state = st.session_state.get("result")
if state is None or state.persona_id != persona_id:
    st.info("Pick a persona and press **Run FolioMind**.")
    st.stop()

rec = state.recommendation
st.subheader(rec.headline)
st.write(rec.summary)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Investable now", f"${state.cashflow.investable_now:,.0f}")
c2.metric("Expected return", f"{rec.expected_return:.1%}")
c3.metric("Expected volatility", f"{rec.expected_volatility:.1%}")
c4.metric("2022-style loss", f"${rec.stress_loss_dollars:,.0f}")

tab_recs, tab_weights, tab_constraints, tab_activity = st.tabs(
    ["Recommendations", "Target weights", "Constraints", "Agent activity"]
)

with tab_recs:
    for card in build_security_cards(state):
        sec = card.recommendation
        with st.expander(f"{sec.action.value.upper()} {sec.ticker}: ${sec.sizing.dollars:,.0f}", expanded=True):
            st.write(sec.sizing.explanation)
            st.caption(f"Limited by: {sec.sizing.limiting_factor.value}")
            st.write(sec.rationale)
            if card.equity_report and card.equity_report.valuation:
                v = card.equity_report.valuation
                st.write(f"DCF bear / base / bull: ${v.bear_value:,.0f} / ${v.base_value:,.0f} / ${v.bull_value:,.0f}")

with tab_weights:
    weights = pd.DataFrame({"ticker": list(rec.target_weights), "weight": list(rec.target_weights.values())}).set_index(
        "ticker"
    )
    st.bar_chart(weights)

with tab_constraints:
    st.dataframe(
        pd.DataFrame([s.model_dump() for s in rec.constraint_statuses]),
        width="stretch",
        hide_index=True,
    )

with tab_activity:
    for f in state.activity:
        st.write(f"**{f.agent.value}** · {f.severity.value} · {f.title}")

st.caption(rec.disclaimer)
