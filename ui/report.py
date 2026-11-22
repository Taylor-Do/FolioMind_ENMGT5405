"""Recommendation dashboard v3: the full picture behind one recommendation. Owner: Taylor Do (Nov 21).

Used twice by ui/app.py: on the review screen (before the user accepts or declines) and on the final results.
Numbers come from app/report/insights.py, figures from ui/charts.py. Nothing here computes a financial figure.
"""

from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st

from app.report import insights as ins
from app.report.card_builder import build_security_cards
from app.schemas import FolioState, TradeAction
from ui import charts

REPORT_TABS = ["Summary", "How we got here", "Each position", "Alternatives", "Future & taxes", "Ask FolioMind"]
CHART_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["select2d", "lasso2d"]}


def palette() -> charts.Palette:
    try:
        return charts.DARK if st.context.theme.type == "dark" else charts.LIGHT
    except Exception:  # noqa: BLE001 - no theme information (tests, old browsers)
        return charts.LIGHT


def _key(state: FolioState) -> str:
    return hashlib.sha256(state.model_dump_json().encode()).hexdigest()[:16]


@st.cache_data(show_spinner=False, max_entries=16)
def _comparison(key: str, _state: FolioState):  # noqa: ARG001 - key is the cache key
    return ins.comparison(_state)


@st.cache_data(show_spinner=False, max_entries=64)
def _forced(key: str, ticker: str, weight: float, _state: FolioState):  # noqa: ARG001
    return ins.force_include(_state, ticker, weight)


@st.cache_data(show_spinner=False, max_entries=32)
def _projection(key: str, options: tuple, years: int, _state: FolioState):  # noqa: ARG001
    return ins.projection(_state, dict(options), years)


def plot(fig, key: str, **kw):
    return st.plotly_chart(fig, width="stretch", config=CHART_CONFIG, key=key, **kw)


def fmt(unit: str, v: float | None) -> str:
    if v is None:
        return "n/a"
    return {
        "usd": lambda x: f"${x:,.0f}",
        "pct": lambda x: f"{x:.1%}",
        "pct2": lambda x: f"{x:.2%}",
        "months": lambda x: f"{x:.1f} mo",
        "ratio": lambda x: f"{x:.1f}",
        "count": lambda x: f"{x:,.0f}",
    }.get(unit, lambda x: f"{x:,.2f}")(v)


def delta(m: ins.Metric) -> tuple[str | None, str]:
    if m.before is None or m.after is None:
        return None, "off"
    d = m.after - m.before
    if abs(d) < {"pct": 5e-4, "pct2": 5e-5, "usd": 0.5, "months": 0.05, "ratio": 0.05}.get(m.unit, 1e-9):
        return "no change", "off"
    sign = "+" if d > 0 else "-"
    text = {
        "usd": f"{sign}${abs(d):,.0f}",
        "pct": f"{sign}{abs(d) * 100:.1f} pts",
        "pct2": f"{sign}{abs(d) * 100:.2f} pts",
        "months": f"{sign}{abs(d):.1f} mo",
        "ratio": f"{sign}{abs(d):.1f}",
    }.get(m.unit, f"{d:+,.2f}")
    color = {"higher": "normal", "lower": "inverse"}.get(m.good or "", "off")
    return text + " vs now", color


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def render_report(state: FolioState, *, prefix: str = "final", extra: tuple[str, ...] = ()) -> list:
    """The five report tabs for one state, plus empty `extra` tabs the caller fills (returned in order)."""
    pal = palette()
    key = _key(state)
    tabs = st.tabs([*REPORT_TABS, *extra])
    with tabs[0]:
        summary_tab(state, pal, prefix)
    with tabs[1]:
        story_tab(state, pal, prefix)
    with tabs[2]:
        positions_tab(state, pal, prefix)
    with tabs[3]:
        alternatives_tab(state, pal, prefix, key)
    with tabs[4]:
        future_tab(state, pal, prefix, key)
    with tabs[5]:
        from ui.chat import render_chat

        render_chat(state, prefix)
    return tabs[len(REPORT_TABS) :]


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def health_strip(state: FolioState) -> None:
    metrics = ins.health(state)
    st.markdown("##### Financial health")
    for row in range(0, len(metrics), 5):
        cols = st.columns(5)
        for col, m in zip(cols, metrics[row : row + 5], strict=False):
            d, color = delta(m)
            help_text = m.help or None
            if m.target is not None:
                help_text = (help_text or "") + f" Target: {fmt(m.unit, m.target)}."
            col.metric(m.label, fmt(m.unit, m.after), d, delta_color=color, help=help_text, border=True)


def trades_table(state: FolioState) -> None:
    if not state.proposal or not state.proposal.trades:
        st.info("No trades proposed.")
        return
    names = {k: v.name for k, v in ins.instruments().items()}
    rows = [
        {
            "Account": t.account_id,
            "Action": "Buy" if t.action == TradeAction.BUY else "Sell",
            "Ticker": t.ticker,
            "Name": names.get(t.ticker, t.ticker),
            "Amount": t.dollars,
            "Shares": t.shares,
            "Estimated tax": t.est_tax_cost,
            "Whole-portfolio weight after": state.proposal.target_weights.get(t.ticker, 0.0),
            "Why": t.rationale,
        }
        for t in sorted(state.proposal.trades, key=lambda t: (t.account_id, t.action != TradeAction.SELL))
    ]
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        column_config={
            "Amount": st.column_config.NumberColumn(format="dollar"),
            "Shares": st.column_config.NumberColumn(format="%.2f"),
            "Estimated tax": st.column_config.NumberColumn(format="dollar"),
            "Whole-portfolio weight after": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
            "Why": st.column_config.TextColumn(width="large"),
        },
    )
    st.caption(
        "Weights are shares of everything FolioMind analysed, across all accounts. Sells come first in each account "
        "because they fund the buys."
    )


def goals_section(state: FolioState) -> None:
    """What the user asked for, whether the proposal honours it, and the chance of reaching their target."""
    from app.engines.preferences import summary as preference_summary

    wants = preference_summary(state.profile)
    goal = ins.goal_check(state)
    rules = ins.preference_rules(state)
    if not (wants or goal or rules):
        return
    st.markdown("##### Your goals")
    if wants:
        st.caption(" · ".join(wants))
    if goal:
        cols = st.columns(4)
        cols[0].metric(
            "Target", f"${goal.target_amount:,.0f}", f"by {goal.target_date:%b %Y}", delta_color="off", border=True
        )
        if goal.out_of_reach:
            need = "over 50%/yr"
        elif goal.required_return is None:
            need = "0% (savings alone)"
        else:
            need = f"{goal.required_return:.1%}/yr"
        cols[1].metric(
            "Growth needed", need, help="Steady annual return needed to hit the target on the date.", border=True
        )
        cols[2].metric(
            "This plan expects",
            f"{goal.expected_return:.1%}/yr",
            f"{goal.volatility:.1%} volatility",
            delta_color="off",
            border=True,
        )
        cols[3].metric(
            "Chance of reaching it",
            f"{goal.probability:.0%}",
            f"median ${goal.median:,.0f}",
            delta_color="off",
            border=True,
        )
        if goal.out_of_reach or goal.probability < 0.25:
            st.warning(
                "This target is very unlikely with this plan. Reaching it would need more savings, more time or a "
                "smaller target; taking more risk cannot close a gap this size within your limits.",
                icon="⚠️",
            )
        for note in goal.notes:
            st.caption(note)
    if rules:
        rows = []
        for r in rules:
            status = "✕ not met" if r["met"] is False else ("◐ relaxed" if r["relaxed"] else "✓ met")
            if r["relaxed"] and r["met"] is False:
                status = "◐ relaxed (soft rule gave way)"
            rows.append({"Your preference": r["rule"], "Result": status, "Detail": r["detail"]})
        st.dataframe(
            pd.DataFrame(rows), hide_index=True, column_config={"Detail": st.column_config.TextColumn(width="large")}
        )


def summary_tab(state: FolioState, pal: charts.Palette, prefix: str) -> None:
    rec = state.recommendation
    goals_section(state)
    health_strip(state)
    cf = state.cashflow
    if cf and state.profile.monthly_expenses:
        target = cf.emergency_fund_target / state.profile.monthly_expenses
        have = min(cf.emergency_fund_current, cf.emergency_fund_target) / state.profile.monthly_expenses
        plot(charts.emergency_gauge(have, target, pal), f"{prefix}-ef")

    alloc = ins.allocation(state)
    st.markdown("##### Before and after")
    left, right = st.columns([3, 2])
    with left:
        view = st.segmented_control(
            "Group by", ["Holding", "Asset class", "Account"], default="Holding", key=f"{prefix}-alloc-by"
        )
        by = {"Holding": "ticker", "Asset class": "asset_class", "Account": "account"}[view or "Holding"]
        plot(charts.before_after_bars(alloc, by, pal), f"{prefix}-alloc")
    with right:
        which = st.segmented_control(
            "Portfolio", ["Proposed", "Current"], default="Proposed", key=f"{prefix}-sun-which"
        )
        plot(charts.allocation_sunburst(alloc, pal, "before" if which == "Current" else "after"), f"{prefix}-sun")
        st.caption("Click a group to zoom in; click the centre to zoom out.")

    links = ins.money_flows(state)
    if links:
        st.markdown("##### Where the money goes")
        plot(charts.sankey(links, pal), f"{prefix}-sankey")
    st.markdown("##### Trades")
    trades_table(state)
    if rec and rec.tradeoffs:
        st.markdown("##### Trade-offs")
        for t in rec.tradeoffs:
            st.markdown(f"- {t}")


# ---------------------------------------------------------------------------
# How we got here
# ---------------------------------------------------------------------------


def story_tab(state: FolioState, pal: charts.Palette, prefix: str) -> None:
    st.markdown("##### 1. How much can be invested")
    c1, c2 = st.columns(2)
    with c1:
        plot(charts.waterfall(ins.monthly_budget(state), pal, "Each month"), f"{prefix}-budget")
    with c2:
        steps = ins.cash_today(state)
        if steps:
            plot(charts.waterfall(steps, pal, "Cash today"), f"{prefix}-cash")
    for note in state.cashflow.notes if state.cashflow else []:
        st.caption(note)

    st.markdown("##### 2. What the review found")
    before, after = ins.exposure_before_after(state)
    c1, c2 = st.columns([3, 2])
    with c1:
        if before or after:
            plot(charts.exposure_bars(before, after, pal), f"{prefix}-exposure")
            st.caption("Single companies, counting what sits inside your funds.")
    with c2:
        if state.exposure and state.exposure.job_risk_flag:
            st.warning(state.exposure.job_risk_flag.detail or state.exposure.job_risk_flag.title, icon="⚠️")
        if state.risk_pre:
            for issue in state.risk_pre.suitability.issues:
                st.warning(issue, icon="⚠️")
        stress = ins.stress_by_holding(state)
        if not stress.empty:
            plot(charts.stress_bars(stress, pal), f"{prefix}-stress")

    st.markdown("##### 3. What the Risk agent required")
    story = ins.risk_story(state)
    if story["caps"]:
        st.write(
            "Position caps given to the optimizer: " + ", ".join(f"**{t}** {v:.0%}" for t, v in story["caps"].items())
        )
    for v in story["vetoes"]:
        st.write(f"Round {v['round']}: {v['rule']}")
    if story["standing"]:
        st.warning(f"Veto still standing after {story['rounds']} round(s): {story['standing']['reason']}", icon="⛔")
    elif story["approved"]:
        st.success(f"Risk approved the proposal (round {max(story['rounds'], 1)}).", icon="✅")

    st.markdown("##### 4. Your rules, checked again")
    gauges = ins.constraint_gauges(state)
    if gauges:
        caps = [g for g in gauges if g["kind"] == "cap" and g["value"] is not None and g["limit"]]
        if caps:
            plot(charts.constraint_chart(gauges, pal), f"{prefix}-constraints")
            st.caption("Limits you must stay under. ✓ met, ● at its limit, ✕ not met. Dotted line = the limit.")
        for g in gauges:
            if g["kind"] != "floor":
                continue
            icon = "✕" if g["met"] is False else "✓"
            value = f"${g['value']:,.0f}" if g["value"] is not None else "n/a"
            need = f"${g['limit']:,.0f}" if g["limit"] is not None else "n/a"
            st.markdown(f"{icon} **{g['rule']}**: cash kept {value}, required {need}.")
        unchecked = [g for g in gauges if g["value"] is None and g["kind"] == "cap"]
        for g in unchecked:
            st.markdown(f"{'✕' if g['met'] is False else '✓'} **{g['rule']}**: {g['detail']}")
        with st.expander("Constraint details"):
            st.dataframe(
                pd.DataFrame(gauges)[["id", "rule", "owner", "hard", "value", "limit", "met", "binding", "detail"]],
                hide_index=True,
            )

    st.markdown("##### 5. Every number fact-checked")
    counts = ins.verification_counts(state)
    if sum(counts.values()):
        c1, c2 = st.columns([1, 2])
        with c1:
            plot(charts.verification_donut(counts, pal), f"{prefix}-verify")
        with c2:
            show = st.segmented_control("Show", ["All", "Problems only"], default="All", key=f"{prefix}-verify-show")
            checks = state.verification.checks
            if show == "Problems only":
                checks = [c for c in checks if c.status != "supported"]
            st.dataframe(
                pd.DataFrame([{"Status": c.status, "Claim": c.claim, "Evidence": c.evidence} for c in checks]),
                hide_index=True,
                height=260,
            )


# ---------------------------------------------------------------------------
# Each position
# ---------------------------------------------------------------------------


def positions_tab(state: FolioState, pal: charts.Palette, prefix: str) -> None:
    cards = build_security_cards(state)
    if not cards:
        st.info("No security recommendations available.")
        return
    for i, card in enumerate(cards):
        sec, size = card.recommendation, card.recommendation.sizing
        with st.container(border=True):
            st.markdown(f"#### {sec.ticker} · {sec.action.value.upper()}")
            st.caption(f"{sec.name} | account {sec.account_id or 'not specified'}")
            cols = st.columns(4)
            cols[0].metric("Now", f"${size.current_dollars:,.0f}")
            change = f"{size.dollars - size.current_dollars:+,.0f}"
            cols[1].metric("Recommended", f"${size.dollars:,.0f}", change, delta_color="off")
            cols[2].metric("Whole-portfolio weight", f"{size.weight:.1%}")
            cols[3].metric(
                "Loss in a 2022-style fall",
                f"${size.stress_loss_dollars:,.0f}",
                help=f"{size.months_of_expenses:.1f} months of essential expenses held in this position.",
            )
            st.write(sec.rationale)
            if size.waterfall:
                st.markdown("**What limits the size**")
                plot(charts.sizing_chart(size, pal), f"{prefix}-size-{i}")
                note = size.explanation.rstrip(". ") + "."
                if size.near_optimal_range:
                    note += " Shaded band: sizes that score within 1% of the best."
                st.caption(note)
            c1, c2 = st.columns(2)
            with c1:
                if size.size_by_confidence:
                    st.markdown("**Size if the research were more or less certain**")
                    plot(charts.confidence_chart(size.size_by_confidence, pal), f"{prefix}-conf-{i}")
                if size.funding:
                    st.markdown("**Paid for by**")
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "From": f.source.replace("sell:", "Selling "),
                                    "Account": f.account_id,
                                    "Amount": f.dollars,
                                }
                                for f in size.funding
                            ]
                        ),
                        hide_index=True,
                        column_config={"Amount": st.column_config.NumberColumn(format="dollar")},
                    )
            with c2:
                report = card.equity_report
                if report and report.valuation:
                    st.markdown("**Valuation**")
                    target = report.analyst_signals.target_price_mean if report.analyst_signals else None
                    plot(charts.valuation_chart(report.valuation, target, pal), f"{prefix}-dcf-{i}")
                if report:
                    q = report.quality
                    parts = [
                        f"Piotroski {q.piotroski_f}/9" if q.piotroski_f is not None else "",
                        f"Altman Z {q.altman_z:.1f}" if q.altman_z is not None else "",
                        f"ROIC {q.roic:.0%}" if q.roic is not None else "",
                    ]
                    if any(parts):
                        st.caption("Quality: " + " | ".join(x for x in parts if x))
            with st.expander("Risk, exposure, tax and peers"):
                st.write(sec.risk_summary or "Risk summary unavailable.")
                for note in card.exposure_notes:
                    st.write(note)
                st.write(f"Estimated tax from this action: ${sec.tax_impact:,.0f}.")
                st.write("Peers: " + (", ".join(sec.peers) or "none listed"))
                if card.equity_report:
                    st.write(card.equity_report.summary)
                    for rf in card.equity_report.risk_factors:
                        st.markdown(f"- **{rf.title}**: {rf.summary}")
            with st.expander("Evidence sources"):
                for s in card.sources:
                    st.write(
                        f"{s.name}{' (estimate)' if s.is_placeholder else ''}" + (f": {s.detail}" if s.detail else "")
                    )


# ---------------------------------------------------------------------------
# Alternatives
# ---------------------------------------------------------------------------


def alternatives_tab(state: FolioState, pal: charts.Palette, prefix: str, key: str) -> None:
    with st.spinner("Scoring the alternatives..."):
        comp = _comparison(key, state)
    if comp is None:
        st.info("No proposal to compare.")
        return
    render_scan_panel()
    yard = st.segmented_control(
        "Expected returns",
        ["Market-implied (neutral)", "With FolioMind's research views"],
        default="Market-implied (neutral)",
        key=f"{prefix}-yard",
        help="Neutral: what market prices imply, no opinions. With views: after the research agents' opinions.",
    )
    views = yard == "With FolioMind's research views"
    sel_key = f"{prefix}-whatif-ticker"
    st.markdown("##### Risk and return of every option")
    event = plot(
        charts.risk_return(comp, views, pal, st.session_state.get(sel_key)),
        f"{prefix}-rr",
        on_select="rerun",
        selection_mode="points",
    )
    picked = _picked_ticker(event, {a.ticker for a in comp.alternatives})
    if picked:
        st.session_state[sel_key] = picked
    st.caption(
        "Up and to the left is better. The dotted line is the best any mix of these funds could do, ignoring your "
        "rules, taxes and trading costs. Hover for details; click a fund to test it below. " + comp.notes[0]
    )
    if len(comp.notes) > 1:
        with st.expander("Which inputs are estimates"):
            for note in comp.notes[1:]:
                st.caption(note)

    st.markdown("##### Simple strategies compared")
    c1, c2 = st.columns([2, 3])
    with c1:
        plot(charts.options_bars(comp, views, pal), f"{prefix}-options")
    with c2:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Strategy": o.label,
                        "Return": o.return_views if views else o.return_prior,
                        "Volatility": o.volatility,
                        "Quarter loss (CVaR 95%)": o.cvar,
                        "Tax": o.tax,
                        "Turnover": o.turnover,
                        "Rules broken": ", ".join(o.violated) or "none",
                    }
                    for o in comp.options
                ]
            ),
            hide_index=True,
            column_config={
                "Return": st.column_config.NumberColumn(format="percent"),
                "Volatility": st.column_config.NumberColumn(format="percent"),
                "Quarter loss (CVaR 95%)": st.column_config.NumberColumn(format="percent"),
                "Tax": st.column_config.NumberColumn(format="dollar"),
                "Turnover": st.column_config.NumberColumn(format="percent"),
            },
        )

    st.markdown("##### Every fund considered, and why")
    show = st.segmented_control(
        "Show",
        ["Not chosen", "In the proposal", "All"],
        default="Not chosen",
        key=f"{prefix}-alt-show",
    )
    alts = comp.alternatives
    if show == "Not chosen":
        alts = [a for a in alts if a.status != "recommended"]
    elif show == "In the proposal":
        alts = [a for a in alts if a.status == "recommended"]
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Ticker": a.ticker,
                    "Why": a.reason,
                    "In proposal": a.weight_after,
                    "If every fund allowed": a.weight_if_allowed,
                    "Return": a.return_views if views else a.return_prior,
                    "Volatility": a.volatility,
                    "Fee/yr": None if a.expense_ratio is None else a.expense_ratio * 100,
                    "Moves with portfolio": a.correlation,
                    "Name": a.name,
                    "Type": a.asset_class,
                    "Today's scan": a.scan_note or "",
                }
                for a in alts
            ]
        ),
        hide_index=True,
        column_config={
            "Why": st.column_config.TextColumn(width="large"),
            "In proposal": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
            "If every fund allowed": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
            "Fee/yr": st.column_config.NumberColumn(format="%.2f%%"),
            "Return": st.column_config.NumberColumn(format="percent"),
            "Volatility": st.column_config.NumberColumn(format="percent"),
            "Moves with portfolio": st.column_config.NumberColumn(format="%.2f", help="Correlation, -1 to 1"),
        },
    )
    st.caption(
        "'If every fund allowed': the same optimizer, rules and taxes, but free to pick from every fund on the list. "
        "Fees are indicative (config/universe.yaml)."
    )

    st.markdown("##### What if I bought something else?")
    choices = [a.ticker for a in comp.alternatives]
    if st.session_state.get(sel_key) not in choices:
        st.session_state[sel_key] = next((a.ticker for a in comp.alternatives if a.status == "not chosen"), choices[0])
    c1, c2, c3 = st.columns([2, 2, 1])
    ticker = c1.selectbox("Fund", choices, key=sel_key)
    weight = c2.slider("Hold at least", 5, 50, 10, 5, format="%d%%", key=f"{prefix}-whatif-w") / 100
    c3.write("")
    if c3.button("Test it", key=f"{prefix}-whatif-go", type="primary"):
        st.session_state[f"{prefix}-whatif-run"] = (ticker, weight)
    run = st.session_state.get(f"{prefix}-whatif-run")
    if run:
        with st.spinner(f"Re-solving with {run[0]}..."):
            res = _forced(key, run[0], run[1], state)
        if res is None:
            st.info("No optimizer run to compare against.")
        elif not res.feasible:
            st.error(res.message, icon="⛔")
        else:
            st.info(res.message, icon="🔎")
            b, f = res.base, res.forced
            cols = st.columns(4)
            cols[0].metric(
                "Expected return",
                f"{f['expected_return']:.2%}",
                f"{(f['expected_return'] - b['expected_return']) * 100:+.2f} pts",
            )
            cols[1].metric(
                "Volatility",
                f"{f['volatility']:.1%}",
                f"{(f['volatility'] - b['volatility']) * 100:+.2f} pts",
                delta_color="inverse",
            )
            cols[2].metric("Tax", f"${f['tax']:,.0f}", f"{f['tax'] - b['tax']:+,.0f}", delta_color="inverse")
            cols[3].metric(
                "Turnover",
                f"{f['turnover']:.0%}",
                f"{(f['turnover'] - b['turnover']) * 100:+.1f} pts",
                delta_color="inverse",
            )
            plot(
                charts.weights_compare(
                    b["weights"],
                    f["weights"],
                    (f"Optimizer's choice with {res.ticker} allowed", f"At least {res.weight:.0%} {res.ticker}"),
                    pal,
                ),
                f"{prefix}-whatif-chart",
            )
            st.caption("Both portfolios use the same widened fund list, rules, taxes and market estimates.")


def _picked_ticker(event, valid: set[str]) -> str | None:
    try:
        points = event.selection.points if hasattr(event, "selection") else event["selection"]["points"]
    except Exception:  # noqa: BLE001 - no selection
        return None
    for p in points or []:
        cd = p.get("customdata") if isinstance(p, dict) else getattr(p, "customdata", None)
        if cd and cd[0] in valid:
            return cd[0]
    return None


# ---------------------------------------------------------------------------
# Future and taxes
# ---------------------------------------------------------------------------


def future_tab(state: FolioState, pal: charts.Palette, prefix: str, key: str) -> None:
    comp = _comparison(key, state)
    st.markdown("##### Where this could lead")
    if comp is not None:
        names = {o.name: o for o in comp.options}
        extra = [o for o in comp.options if o.name not in ("do_nothing", "foliomind")]
        c1, c2, c3 = st.columns([2, 2, 2])
        compare_with = c1.selectbox("Also show", ["Nothing"] + [o.label for o in extra], key=f"{prefix}-proj-extra")
        years = c2.slider(
            "Years", 1, 40, max(1, min(40, state.profile.investment_horizon_years or 10)), key=f"{prefix}-proj-years"
        )
        yard = c3.segmented_control("Returns", ["Neutral", "With views"], default="Neutral", key=f"{prefix}-proj-yard")
        views = yard == "With views"

        def pick(o):
            return (o.return_views if views else o.return_prior, o.volatility)

        options = []
        if "do_nothing" in names:
            options.append(("Current portfolio", pick(names["do_nothing"])))
        if "foliomind" in names:
            options.append(("FolioMind proposal", pick(names["foliomind"])))
        chosen = next((o for o in extra if o.label == compare_with), None)
        if chosen:
            options.append((chosen.label, pick(chosen)))
        proj = _projection(key, tuple(options), years, state)
        plot(charts.projection_fan(proj, pal), f"{prefix}-proj")
        for note in proj.notes:
            st.caption(note)

    events = ins.timeline(state)
    if events:
        st.markdown("##### Timeline")
        plot(charts.timeline_chart(events, pal), f"{prefix}-timeline")

    st.markdown("##### Taxes")
    tax = ins.tax_detail(state)
    st.caption(
        f"Your estimated rates: {tax['short_term_rate']:.1%} on short-term gains, {tax['long_term_rate']:.1%} on "
        "long-term gains (federal + state, approximate). Highest-cost lots are sold first."
    )
    if tax["lots"]:
        plot(charts.lots_chart(tax["lots"], pal), f"{prefix}-lots")
        lots = pd.DataFrame(tax["lots"]).drop(columns=["taxable"])
        lots = lots.rename(columns={"account": "Account", "ticker": "Ticker", "acquired": "Bought", "term": "Holding"})
        st.dataframe(
            lots,
            hide_index=True,
            column_config={
                "Bought": st.column_config.DateColumn(format="MMM D, YYYY"),
                "proceeds": st.column_config.NumberColumn("Proceeds", format="dollar"),
                "gain": st.column_config.NumberColumn("Gain", format="dollar"),
                "cost_per_share": st.column_config.NumberColumn("Cost/share", format="dollar"),
                "shares": st.column_config.NumberColumn("Shares sold", format="%.2f"),
                "rate": st.column_config.NumberColumn("Tax rate", format="percent"),
                "sale_tax": st.column_config.NumberColumn("Tax on the whole sale", format="dollar"),
            },
        )
        st.caption("Gains and losses within one sale are netted before tax, so tax is shown per sale.")
    else:
        st.write("No sales, so no tax lots are sold.")
    if tax["waits"]:
        st.markdown("**Lots that turn long-term soon** (cheaper to sell after that date)")
        st.dataframe(
            pd.DataFrame(tax["waits"]).rename(columns={"ticker": "Ticker", "account": "Account"}),
            hide_index=True,
            column_config={
                "long_term_on": st.column_config.DateColumn("Long-term on", format="MMM D, YYYY"),
                "days": st.column_config.NumberColumn("Days to wait"),
                "gain": st.column_config.NumberColumn("Gain", format="dollar"),
                "tax_saved": st.column_config.NumberColumn("Tax saved by waiting", format="dollar"),
            },
        )
    if tax["harvest"]:
        st.markdown("**Tax-loss harvesting candidates**")
        st.dataframe(
            pd.DataFrame(tax["harvest"]).rename(columns={"ticker": "Ticker", "account": "Account"}),
            hide_index=True,
            column_config={
                "loss": st.column_config.NumberColumn("Unrealized loss", format="dollar"),
                "benefit": st.column_config.NumberColumn("Est. tax benefit", format="dollar"),
                "replacements": st.column_config.TextColumn("Similar funds"),
                "warning": st.column_config.TextColumn("Wash-sale rule", width="large"),
            },
        )


# ---------------------------------------------------------------------------
# Downloads: PDF reports (LaTeX), with the sources and raw data as extras
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False, max_entries=16)
def _tex(key: str, kind: str, _state: FolioState) -> str:  # noqa: ARG001 - key is the cache key
    from app.report import latex

    if kind == "review":
        return latex.portfolio_review_tex(_state, _comparison(key, _state))
    return latex.agent_analysis_tex(_state)


@st.cache_data(show_spinner=False, max_entries=16)
def _pdf(key: str, kind: str, _state: FolioState) -> bytes:
    from app.report import latex

    return latex.compile_pdf(_tex(key, kind, _state))


def render_downloads(state: FolioState, persona_id: str, prefix: str = "final") -> None:
    """PDF reports built with LaTeX. Each PDF is compiled when its button is clicked."""
    from app.report import latex

    key = _key(state)
    cols = st.columns([1, 1, 2])
    if latex.find_engine() is not None:
        cols[0].download_button(
            "Portfolio review (PDF)",
            lambda: _pdf(key, "review", state),
            file_name=f"{persona_id}-portfolio-review.pdf",
            mime="application/pdf",
            icon=":material/picture_as_pdf:",
            type="primary",
            key=f"{prefix}-dl-review",
        )
        cols[1].download_button(
            "Agent analysis (PDF)",
            lambda: _pdf(key, "agents", state),
            file_name=f"{persona_id}-agent-analysis.pdf",
            mime="application/pdf",
            icon=":material/picture_as_pdf:",
            key=f"{prefix}-dl-agents",
        )
    else:
        cols[0].download_button(
            "Portfolio review (.tex)",
            lambda: _tex(key, "review", state),
            file_name=f"{persona_id}-portfolio-review.tex",
            mime="application/x-tex",
            key=f"{prefix}-dl-review",
        )
        cols[1].download_button(
            "Agent analysis (.tex)",
            lambda: _tex(key, "agents", state),
            file_name=f"{persona_id}-agent-analysis.tex",
            mime="application/x-tex",
            key=f"{prefix}-dl-agents",
        )
        cols[2].caption("No LaTeX engine on this machine: compile the .tex in Overleaf, or install Tectonic.")
    with cols[2].popover("More formats", icon=":material/download:"):
        st.download_button(
            "Portfolio review, LaTeX source",
            lambda: _tex(key, "review", state),
            file_name=f"{persona_id}-portfolio-review.tex",
            mime="application/x-tex",
            key=f"{prefix}-dl-review-tex",
        )
        st.download_button(
            "Agent analysis, LaTeX source",
            lambda: _tex(key, "agents", state),
            file_name=f"{persona_id}-agent-analysis.tex",
            mime="application/x-tex",
            key=f"{prefix}-dl-agents-tex",
        )
        st.download_button(
            "Raw data (JSON)",
            state.model_dump_json(indent=2),
            file_name=f"{persona_id}-review.json",
            mime="application/json",
            key=f"{prefix}-dl-json",
        )


# ---------------------------------------------------------------------------
# Daily market scan
# ---------------------------------------------------------------------------


def render_scan_status() -> None:
    """Sidebar: start today's scan the first time the app opens each day, and say which snapshot is in use."""
    from app.discovery import store

    started = store.ensure_today()
    st_ = store.status()
    stats = st_.get("stats") or {}
    box = st.sidebar.container(border=True)
    box.markdown("**Daily market scan**")
    if st_["running"] or started == "started":
        box.caption(f"Today's scan is running in the background (started {(st_.get('started') or '')[11:16]}).")
    if st_.get("error") and not st_["running"]:
        box.caption("Today's scan failed; using the last good snapshot.")
    where = {
        "today": "today's scan",
        "recent": f"the scan of {st_.get('snapshot_date')}",
        "recorded": f"the recorded scan of {st_.get('snapshot_date')} (offline)",
        "none": "no scan: the curated list only",
    }[st_["where"]]
    box.caption(f"Using {where}.")
    if stats:
        box.caption(
            f"{stats.get('stocks_listed', 0):,} US stocks listed, {stats.get('stocks_scanned', 0):,} scored; "
            f"{stats.get('etfs_scanned', 0) + stats.get('mutual_funds_scanned', 0):,} funds searched; "
            f"{stats.get('candidates', 0)} candidates."
        )
    if st_["running"]:
        box.button("Check again", key="scan-refresh", on_click=lambda: None)


def render_scan_panel() -> None:
    """What today's scan searched, how it ranked, and what it found."""
    from app.discovery.universe import discovered, merged_universe

    info = merged_universe().get("discovery", {})
    if info.get("where", "none") == "none":
        return
    stats, method = info.get("stats", {}), info.get("method", {})
    with st.expander(f"Today's market scan ({info.get('date')}): what was searched and what it found", icon="🔭"):
        cols = st.columns(4)
        cols[0].metric("US stocks listed", f"{stats.get('stocks_listed', 0):,}")
        cols[1].metric("Stocks scored", f"{stats.get('stocks_scanned', 0):,}", help=method.get("stocks"))
        cols[2].metric("ETFs searched", f"{stats.get('etfs_scanned', 0):,}", help=method.get("funds"))
        cols[3].metric("Mutual funds searched", f"{stats.get('mutual_funds_scanned', 0):,}")
        st.caption("Stocks: " + method.get("stocks", "") + ". Funds: " + method.get("funds", "") + ".")
        if stats.get("by_sector"):
            st.bar_chart(pd.Series(stats["by_sector"], name="Stocks scored"), horizontal=True, height=280)
        stocks = sorted(discovered("stock"), key=lambda i: -(i.get("score") or 0))
        if stocks:
            st.markdown("**Stocks found** (top 5 per sector; ★ = Equity Analyst deep dive today)")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Ticker": ("★ " if i.get("deep_dive") else "") + i["ticker"],
                            "Name": i.get("name"),
                            "Sector": i.get("sector"),
                            "Score": i.get("score"),
                            "Why": i.get("why"),
                        }
                        for i in stocks
                    ]
                ),
                hide_index=True,
                height=300,
                column_config={
                    "Score": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                    "Why": st.column_config.TextColumn(width="large"),
                },
            )
        funds = sorted(discovered("fund"), key=lambda i: (i["asset_class"], i.get("rank_in_class") or 9))
        if funds:
            st.markdown("**Funds found** (cheapest large funds per asset class)")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Asset class": ins.label(i["asset_class"]),
                            "Ticker": i["ticker"],
                            "Name": i.get("name"),
                            "Fee/yr": None if i.get("expense_ratio") is None else i["expense_ratio"] * 100,
                            "Assets ($B)": None if not i.get("aum") else i["aum"] / 1e9,
                            "Why": i.get("why"),
                        }
                        for i in funds
                    ]
                ),
                hide_index=True,
                height=300,
                column_config={
                    "Fee/yr": st.column_config.NumberColumn(format="%.2f%%"),
                    "Assets ($B)": st.column_config.NumberColumn(format="%.1f"),
                    "Why": st.column_config.TextColumn(width="large"),
                },
            )
