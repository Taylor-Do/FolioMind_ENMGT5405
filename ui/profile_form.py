"""Profile and goals form. Owner: Taylor Do (Nov 22).

Starts from an example persona (sidebar) and lets the user state who they are, how much risk they accept, what they
want to achieve and where they want to invest. Returns a validated Persona; the agents receive it unchanged. The
free-text goal goes into the request, so the sanitizer screens it before any agent sees it.
"""

from __future__ import annotations

import hashlib
from datetime import date

import streamlit as st
from pydantic import ValidationError

from app.schemas import GoalType, InvestorPreferences, Persona, RiskTolerance
from app.schemas.user import SECTORS

GOAL_OPTIONS = {
    None: "No specific goal",
    GoalType.RETIREMENT: "Save for retirement",
    GoalType.WEALTH_GROWTH: "Grow my wealth (higher risk is OK)",
    GoalType.MAJOR_PURCHASE: "Save for a house, car or other purchase",
    GoalType.EDUCATION: "Save for education",
    GoalType.INCOME: "Steady income from my investments",
    GoalType.PRESERVE: "Protect what I have",
}
RISK_LABELS = {
    RiskTolerance.CONSERVATIVE: "Conservative",
    RiskTolerance.MODERATE: "Moderate",
    RiskTolerance.GROWTH: "Growth",
    RiskTolerance.AGGRESSIVE: "Aggressive",
}


def fingerprint(persona: Persona) -> str:
    return hashlib.sha256(persona.model_dump_json().encode()).hexdigest()


def render_profile_form(example: Persona, expanded: bool) -> Persona:
    """The editable profile. Returns the edited persona, or the example if the edits are invalid."""
    p, prefs = example.profile, example.profile.preferences
    k = f"pf-{example.id}-"
    with st.expander("Your profile and goals", expanded=expanded, icon=":material/person:"):
        st.caption(f"Prefilled from the example profile '{example.id}'. Change anything, then select Run FolioMind.")
        about, risk, goals = st.columns(3)
        with about:
            st.markdown("**About you**")
            name = st.text_input("Name", p.name, key=k + "name")
            age = st.number_input("Age", 16, 110, p.age, key=k + "age")
            income = st.number_input(
                "Gross income per year ($)", 0.0, value=float(p.annual_income), step=5000.0, key=k + "income"
            )
            expenses = st.number_input(
                "Essential expenses per month ($)", 1.0, value=float(p.monthly_expenses), step=100.0, key=k + "expenses"
            )
            savings = st.number_input(
                "Amount you can invest each month ($)",
                0.0,
                value=float(p.monthly_savings),
                step=100.0,
                key=k + "savings",
            )
            ef_months = st.number_input(
                "Emergency fund to keep (months of expenses)",
                0.0,
                24.0,
                float(p.emergency_fund_months),
                0.5,
                key=k + "ef",
            )
        with risk:
            st.markdown("**Risk**")
            tolerance = st.select_slider(
                "Risk tolerance", list(RISK_LABELS), value=p.risk_tolerance, format_func=RISK_LABELS.get, key=k + "risk"
            )
            max_loss = (
                st.slider(
                    "Largest loss you could live with in a bad year",
                    5,
                    70,
                    int(round(p.max_drawdown_tolerance * 100)),
                    1,
                    format="%d%%",
                    key=k + "loss",
                    help="A 2022-style market fall. The Risk agent holds the plan to this.",
                )
                / 100
            )
            horizon = st.number_input(
                "Years until you need most of the money", 0, 60, p.investment_horizon_years, key=k + "horizon"
            )
            single = st.toggle("Individual stocks are OK", prefs.allow_single_stocks, key=k + "stocks")
            invest_all = st.toggle("Invest all available cash", prefs.invest_amount is None, key=k + "invest-all")
            invest_amount = None
            if not invest_all:
                invest_amount = st.number_input(
                    "Most you want invested now ($)",
                    0.0,
                    value=float(prefs.invest_amount or 0.0),
                    step=1000.0,
                    key=k + "invest",
                )
        with goals:
            st.markdown("**Goals**")
            goal = st.selectbox(
                "Main goal",
                list(GOAL_OPTIONS),
                index=list(GOAL_OPTIONS).index(prefs.goal_type),
                format_func=GOAL_OPTIONS.get,
                key=k + "goal",
            )
            has_target = st.toggle("I have a target amount", prefs.target_amount is not None, key=k + "has-target")
            target_amount = target_date = None
            if has_target:
                target_amount = st.number_input(
                    "Target amount ($)", 1.0, value=float(prefs.target_amount or 100000), step=10000.0, key=k + "target"
                )
                default_date = prefs.target_date or date(date.today().year + max(1, p.investment_horizon_years), 1, 1)
                target_date = st.date_input("Reach it by", default_date, min_value=date.today(), key=k + "target-date")
            has_growth = st.toggle(
                "I want a specific yearly growth", prefs.target_annual_return is not None, key=k + "has-growth"
            )
            growth = None
            if has_growth:
                growth = (
                    st.slider(
                        "Desired growth per year (total return)",
                        1.0,
                        25.0,
                        float(round((prefs.target_annual_return or 0.07) * 100, 1)),
                        0.5,
                        format="%.1f%%",
                        key=k + "growth",
                    )
                    / 100
                )
        st.markdown("**Where you want to invest**")
        c1, c2, c3 = st.columns([2, 2, 1])
        options = list(SECTORS)
        preferred = c1.multiselect("Lean towards", options, prefs.preferred_sectors, key=k + "prefer")
        avoid = c2.multiselect(
            "Avoid",
            [o for o in options if o not in preferred],
            [x for x in prefs.avoid_sectors if x not in preferred],
            key=k + "avoid",
        )
        lean = (
            c3.slider(
                "At least, per area",
                5,
                40,
                int(round(prefs.preferred_min_weight * 100)),
                5,
                format="%d%%",
                key=k + "lean",
                disabled=not preferred,
                help="Soft rule: it gives way if it conflicts with your risk limits.",
            )
            / 100
        )
        request = st.text_area(
            "Anything else? Your goals in your own words", example.request, height=80, key=k + "request", max_chars=1000
        )
    try:
        preferences = InvestorPreferences(
            goal_type=goal,
            target_amount=target_amount,
            target_date=target_date,
            target_annual_return=growth,
            invest_amount=invest_amount,
            preferred_sectors=preferred,
            avoid_sectors=avoid,
            preferred_min_weight=lean,
            allow_single_stocks=single,
        )
        data = example.model_dump(mode="json")
        data["profile"].update(
            name=name.strip() or p.name,
            age=int(age),
            annual_income=income,
            monthly_expenses=expenses,
            monthly_savings=savings,
            emergency_fund_months=ef_months,
            risk_tolerance=tolerance.value,
            max_drawdown_tolerance=max_loss,
            investment_horizon_years=int(horizon),
            preferences=preferences.model_dump(mode="json"),
        )
        for c in data["constraints"]:  # keep the example's own rules in step with the edited profile
            if c["kind"] == "emergency_fund":
                c["value"], c["description"] = ef_months, f"Keep {ef_months:g} months of expenses in cash"
            elif c["kind"] == "max_drawdown" and c.get("source", "user") in ("user", "default"):
                c["value"] = max_loss
                c["description"] = f"Portfolio should not lose more than {max_loss:.0%} in a 2022-style decline"
        data["request"] = request.strip() or example.request
        return Persona.model_validate(data)
    except ValidationError as exc:
        st.error(
            "Some profile values are invalid, so the example profile is used: "
            + "; ".join(e["msg"] for e in exc.errors()[:3])
        )
        return example
