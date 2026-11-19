"""Dashboard v2 what-if and evaluation panels."""

from __future__ import annotations

import json

import streamlit as st

from app.schemas import FolioState, Persona
from eval.harness import csv_report, evaluate
from ui.scenarios import comparison_rows, effective_limits, fingerprint, scenario


def render_what_if(persona, original: FolioState):
    persona = Persona.model_validate(
        {
            "id": original.persona_id,
            "profile": original.profile.model_dump(),
            "accounts": [a.model_dump() for a in original.accounts],
            "constraints": [c.model_dump() for c in original.constraints],
            "request": original.request,
        }
    )
    st.subheader("What-if lab")
    st.write("Adjust your budget and risk limits, then rerun the analysis. Your original review stays unchanged.")
    st.caption("Scenario runs approve automatically for comparison. They never place trades.")
    profile = persona.profile
    reserve_default, tolerance_default = effective_limits(persona)
    with st.form(f"scenario-{persona.id}"):
        savings = st.number_input("Monthly savings ($)", min_value=0.0, value=float(profile.monthly_savings))
        expenses = st.number_input(
            "Monthly essential expenses ($)", min_value=1.0, value=float(profile.monthly_expenses)
        )
        months = st.number_input("Emergency reserve (months)", min_value=0.0, value=float(reserve_default))
        tolerance = st.number_input(
            "Maximum drawdown tolerance (%)",
            min_value=0.01,
            max_value=100.0,
            value=float(tolerance_default * 100),
            step=0.01,
        )
        submitted = st.form_submit_button("Compare scenario", type="primary")
    modified = scenario(
        persona,
        monthly_savings=savings,
        monthly_expenses=expenses,
        emergency_months=months,
        drawdown_tolerance=tolerance / 100,
    )
    key = fingerprint(modified)
    if submitted:
        st.session_state.pop("scenario_result", None)
        try:
            from app.graph.build import run

            with st.spinner("Recomputing the scenario..."):
                result = run(modified)
            st.session_state["scenario_result"] = (key, original.model_dump_json(), result)
        except Exception:
            st.error("Scenario analysis could not finish. Your original review is still available.")
    saved = st.session_state.get("scenario_result")
    if not saved:
        return
    if saved[0] != key or saved[1] != original.model_dump_json():
        st.info("Inputs or the original review changed. Compare again to refresh the scenario.")
        return
    changed = saved[2]
    st.caption(
        "Results reflect the last submitted scenario. Select Compare scenario after editing inputs. "
        "Return, volatility and turnover values are decimals: 0.10 means 10%."
    )
    st.dataframe(comparison_rows(original, changed), hide_index=True)
    for label, state in (("Original", original), ("What-if", changed)):
        final = next((a for a in reversed(state.approvals) if a.step == "recommendation"), None)
        if final and final.status == "rejected":
            st.warning(f"{label}: {final.note or 'Recommendation rejected'}")
        if state.recommendation:
            st.write(f"{label} target weights", state.recommendation.target_weights)
    st.download_button(
        "Download scenario comparison",
        json.dumps(
            {
                "inputs": modified.model_dump(mode="json"),
                "comparison": comparison_rows(original, changed),
                "original": original.model_dump(mode="json"),
                "scenario": changed.model_dump(mode="json"),
            },
            indent=2,
        ),
        file_name=f"{persona.id}-what-if.json",
        mime="application/json",
    )


def render_evaluation():
    st.subheader("Evaluation")
    st.write("Run all six test personas and compare the team's investment baselines on shared market inputs.")
    st.caption("Runs use the current offline and placeholder settings. Live configurations may call paid model APIs.")
    include = st.checkbox("Include investment baselines", value=True)
    if st.button("Evaluate all personas"):
        st.session_state.pop("evaluation_report", None)
        try:
            with st.spinner("Evaluating personas and baselines..."):
                st.session_state["evaluation_report"] = evaluate(include_baselines=include)
        except Exception:
            st.error("Evaluation could not start. Check the application dependencies and configuration.")
    report = st.session_state.get("evaluation_report")
    if report is None:
        return
    st.caption(
        f"Generated {report['generated_at']} | Offline: {report['offline_mode']} | "
        f"Placeholder: {report['placeholder_mode']}"
    )
    summary = report["summary"]
    columns = st.columns(4)
    columns[0].metric("Profiles completed", f"{summary['completed']}/{summary['cases']}")
    columns[1].metric("Execution errors", summary["errors"])
    columns[2].metric("Blocked recommendations", summary["blocked_recommendations"])
    columns[3].metric("Within stress tolerance", f"{summary['stress_within_tolerance_count']}/{summary['cases']}")
    st.caption("Completed means the analysis ran; a blocked recommendation is still unsuitable to act on.")
    with st.expander("Detailed evaluation summary"):
        st.write(summary)
    st.dataframe(
        [
            {
                "persona": c["persona"],
                "status": c["status"],
                **(c["metrics"] or {}),
                "elapsed_seconds": c["elapsed_seconds"],
                "error": c.get("error"),
                "baseline_status": c.get("baseline_status"),
                "baseline_error": c.get("baseline_error"),
            }
            for c in report["cases"]
        ],
        hide_index=True,
    )
    baselines = [row for case in report["cases"] for row in case["baselines"]]
    if baselines:
        st.subheader("Investment baseline comparisons")
        st.dataframe(baselines, hide_index=True)
    for note in report["limitations"]:
        st.caption(note)
    st.download_button(
        "Download evaluation JSON", json.dumps(report, indent=2), file_name="evaluation.json", mime="application/json"
    )
    st.download_button("Download evaluation CSV", csv_report(report), file_name="evaluation.csv", mime="text/csv")
