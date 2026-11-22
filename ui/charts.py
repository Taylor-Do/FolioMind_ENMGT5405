"""Plotly figures for the recommendation dashboard. Owner: Taylor Do (Nov 21).

Pure functions: data in, figure out (no Streamlit), so they can be tested. Colours follow the data-viz reference
palette (validated categorical order, light and dark steps, fixed status colours). Colour follows the entity:
an asset-class group always has the same colour, whatever else is on the chart.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import plotly.graph_objects as go


@dataclass(frozen=True)
class Palette:
    series: tuple[str, ...]
    before: str  # neutral for "current" bars
    text: str
    muted: str
    grid: str
    surface: str
    good: str = "#0ca30c"
    warning: str = "#fab219"
    serious: str = "#ec835a"
    critical: str = "#d03b3b"


LIGHT = Palette(
    series=("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"),
    before="#b5b3ab",
    text="#0b0b0b",
    muted="#52514e",
    grid="#e6e5e0",
    surface="#fcfcfb",
)
DARK = Palette(
    series=("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"),
    before="#6b6a64",
    text="#f0efec",
    muted="#c3c2b7",
    grid="#383835",
    surface="#1a1a19",
)

# Asset classes fold into eight colour groups (never more than the eight validated slots).
GROUPS = {
    "Us equity": "US stocks",
    "International equity": "International stocks",
    "Us bonds": "Bonds",
    "International bonds": "Bonds",
    "Inflation protected bonds": "Bonds",
    "Short term treasuries": "Bonds",
    "Long term treasuries": "Bonds",
    "Corporate bonds": "Bonds",
    "High yield bonds": "Bonds",
    "Municipal bonds": "Bonds",
    "Cash equivalents": "Cash",
    "Cash": "Cash",
    "Target date": "Target-date funds",
    "Technology equity": "Tech funds",
    "Technology stocks": "Single stocks",
    "Real estate": "Real assets",
    "Gold": "Real assets",
    "Commodities": "Real assets",
    "Other": "Single stocks",
}
GROUP_ORDER = (
    "US stocks",
    "International stocks",
    "Bonds",
    "Cash",
    "Target-date funds",
    "Tech funds",
    "Single stocks",
    "Real assets",
)


def group_of(asset_class_label: str) -> str:
    return GROUPS.get(asset_class_label, "Single stocks")


def group_color(group: str, pal: Palette) -> str:
    return pal.series[GROUP_ORDER.index(group) % len(pal.series)] if group in GROUP_ORDER else pal.before


def _base(fig: go.Figure, pal: Palette, height: int = 360, **layout) -> go.Figure:
    """Shared layout; any keyword in `layout` replaces the default of the same name."""
    settings = {
        "height": height,
        "margin": dict(l=8, r=8, t=36, b=8),
        "font": dict(color=pal.text),
        "legend": dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
        "hoverlabel": dict(align="left"),
        "bargap": 0.25,
        "bargroupgap": 0.08,
    }
    settings.update(layout)
    fig.update_layout(**settings)
    fig.update_xaxes(gridcolor=pal.grid, zerolinecolor=pal.grid)
    fig.update_yaxes(gridcolor=pal.grid, zerolinecolor=pal.grid)
    return fig


def money(x: float) -> str:
    return f"-${-x:,.0f}" if x < 0 else f"${x:,.0f}"


# ---------------------------------------------------------------------------
# Health and cash
# ---------------------------------------------------------------------------


def emergency_gauge(current_months: float, target_months: float, pal: Palette) -> go.Figure:
    top = max(target_months * 1.25, current_months * 1.05, 1)
    full = current_months >= target_months - 1e-6
    fig = go.Figure(
        go.Indicator(
            mode="number+gauge",
            value=current_months,
            number=dict(suffix=f" of {target_months:g} months", valueformat=".1f", font=dict(size=20)),
            gauge=dict(
                shape="bullet",
                axis=dict(range=[0, top], ticksuffix=" mo"),
                bar=dict(color=pal.good if full else pal.warning, thickness=0.55),
                threshold=dict(line=dict(color=pal.text, width=3), thickness=0.9, value=target_months),
                bgcolor=pal.grid,
                borderwidth=0,
            ),
            domain=dict(x=[0.14, 0.78], y=[0.15, 0.85]),
            title=dict(
                text="Emergency fund<br><span style='font-size:11px'>vertical line = target</span>", font=dict(size=13)
            ),
        )
    )
    return _base(fig, pal, height=120, margin=dict(l=8, r=8, t=8, b=8))


def waterfall(steps, pal: Palette, title: str) -> go.Figure:
    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=[s.kind if s.kind == "relative" else "absolute" for s in steps],
            x=[s.label for s in steps],
            y=[s.amount for s in steps],
            text=[money(s.amount) for s in steps],
            textposition="outside",
            hovertemplate="%{x}: %{text}<extra></extra>",
            increasing=dict(marker=dict(color=pal.series[2])),
            decreasing=dict(marker=dict(color=pal.series[1])),
            totals=dict(marker=dict(color=pal.series[0])),
            connector=dict(line=dict(color=pal.grid, width=1)),
        )
    )
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    return _base(fig, pal, title=dict(text=title, font=dict(size=14)), showlegend=False)


# ---------------------------------------------------------------------------
# Allocation
# ---------------------------------------------------------------------------


def before_after_bars(df: pd.DataFrame, by: str, pal: Palette) -> go.Figure:
    """Grouped horizontal bars: current vs proposed weight per holding, asset class or account."""
    g = df.groupby(by, as_index=False)[["before", "after", "before_weight", "after_weight"]].sum()
    g = g.sort_values("after", ascending=True)
    fig = go.Figure()
    for col, wcol, name, color in (
        ("before", "before_weight", "Current", pal.before),
        ("after", "after_weight", "Proposed", pal.series[0]),
    ):
        fig.add_bar(
            y=g[by],
            x=g[wcol],
            name=name,
            orientation="h",
            marker=dict(color=color, cornerradius=4),
            customdata=g[[col]].to_numpy(),
            hovertemplate="%{y}<br>" + name + ": %{x:.1%} (%{customdata[0]:$,.0f})<extra></extra>",
        )
    fig.update_xaxes(tickformat=".0%", title="Share of the portfolio analysed")
    return _base(fig, pal, height=max(260, 46 * len(g) + 80), barmode="group")


def allocation_sunburst(df: pd.DataFrame, pal: Palette, column: str = "after") -> go.Figure:
    d = df[df[column] > 0.5].copy()
    d["group"] = d["asset_class"].map(group_of)
    g = d.groupby(["group", "ticker"], as_index=False)[column].sum()
    groups = g.groupby("group", as_index=False)[column].sum()
    ids = list(groups["group"]) + [f"{r.group}/{r.ticker}" for r in g.itertuples()]
    labels = list(groups["group"]) + list(g["ticker"])
    parents = [""] * len(groups) + list(g["group"])
    values = list(groups[column]) + list(g[column])
    colors = [group_color(x, pal) for x in groups["group"]] + [group_color(x, pal) for x in g["group"]]
    fig = go.Figure(
        go.Sunburst(
            ids=ids,
            labels=labels,
            parents=parents,
            values=values,
            branchvalues="total",
            marker=dict(colors=colors, line=dict(color=pal.surface, width=2)),
            hovertemplate="%{label}<br>%{value:$,.0f} (%{percentRoot:.1%})<extra></extra>",
            insidetextorientation="radial",
        )
    )
    return _base(fig, pal, height=360, margin=dict(l=8, r=8, t=8, b=8))


def sankey(links: list[dict], pal: Palette) -> go.Figure:
    nodes = list(dict.fromkeys([lk["source"] for lk in links] + [lk["target"] for lk in links]))
    idx = {n: i for i, n in enumerate(nodes)}

    def color(n: str) -> str:
        if n.startswith("Sell"):
            return pal.series[1]
        if n.startswith("Buy"):
            return pal.series[0]
        return pal.series[2]

    fig = go.Figure(
        go.Sankey(
            arrangement="snap",
            node=dict(
                label=nodes,
                color=[color(n) for n in nodes],
                pad=18,
                thickness=16,
                line=dict(color=pal.surface, width=1),
                hovertemplate="%{label}: %{value:$,.0f}<extra></extra>",
            ),
            link=dict(
                source=[idx[lk["source"]] for lk in links],
                target=[idx[lk["target"]] for lk in links],
                value=[lk["dollars"] for lk in links],
                color="rgba(128,128,128,0.25)",
                hovertemplate="%{source.label} -> %{target.label}: %{value:$,.0f}<extra></extra>",
            ),
        )
    )
    return _base(fig, pal, height=max(240, 60 * len(nodes)))


def stress_bars(df: pd.DataFrame, pal: Palette) -> go.Figure:
    d = df.sort_values("before", ascending=True)
    fig = go.Figure()
    for col, name, color in (("before", "Current", pal.before), ("after", "Proposed", pal.series[0])):
        fig.add_bar(
            y=d["ticker"],
            x=d[col],
            name=name,
            orientation="h",
            marker=dict(color=color, cornerradius=4),
            customdata=d[["loss_rate"]].to_numpy(),
            hovertemplate="%{y}: lose %{x:$,.0f}<br>(holding falls %{customdata[0]:.0%})<extra>" + name + "</extra>",
        )
    fig.update_xaxes(tickprefix="$", tickformat=",.0f", title="Loss in a 2022-style decline")
    return _base(fig, pal, height=max(240, 46 * len(d) + 80), barmode="group")


def exposure_bars(before: dict[str, float], after: dict[str, float], pal: Palette, top: int = 10) -> go.Figure:
    names = sorted(set(before) | set(after), key=lambda k: -max(before.get(k, 0), after.get(k, 0)))[:top][::-1]
    fig = go.Figure()
    for data, name, color in ((before, "Current", pal.before), (after, "Proposed", pal.series[0])):
        fig.add_bar(
            y=names,
            x=[data.get(n, 0.0) for n in names],
            name=name,
            orientation="h",
            marker=dict(color=color, cornerradius=4),
            hovertemplate="%{y}: %{x:.1%} of the portfolio<extra>" + name + "</extra>",
        )
    fig.update_xaxes(tickformat=".0%", title="Share of the portfolio, counting what sits inside funds")
    return _base(fig, pal, height=max(240, 40 * len(names) + 80), barmode="group")


# ---------------------------------------------------------------------------
# Guardrails
# ---------------------------------------------------------------------------


def short(text: str, n: int = 42) -> str:
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def constraint_chart(rows: list[dict], pal: Palette) -> go.Figure:
    """Caps only: how much of each limit the proposal uses (100% = exactly at the limit)."""
    rows = [r for r in rows if r["kind"] == "cap" and r["value"] is not None and r["limit"]]
    labels, used, colors, hover = [], [], [], []
    for r in rows:
        ratio = min(r["value"] / r["limit"], 1.6)
        status = "Not met" if r["met"] is False else ("At its limit" if r["binding"] or ratio >= 0.98 else "Met")
        icon = {"Not met": "✕", "At its limit": "●", "Met": "✓"}[status]
        colors.append({"Not met": pal.critical, "At its limit": pal.warning, "Met": pal.good}[status])
        labels.append(f"{icon} {short(r['rule'])}")
        used.append(ratio)
        fmt = money if r["unit"] == "usd" else (lambda v: f"{v:.1%}")
        hover.append(
            f"<b>{r['rule']}</b><br>{r['owner']}, {'hard' if r['hard'] else 'soft'} rule<br>"
            f"Proposal: {fmt(r['value'])} vs limit {fmt(r['limit'])}<br>{status}: uses {ratio:.0%} of the limit"
        )
    fig = go.Figure(
        go.Bar(
            y=labels,
            x=used,
            orientation="h",
            marker=dict(color=colors, cornerradius=4),
            text=[f"{u:.0%}" for u in used],
            textposition="outside",
            hovertext=hover,
            hoverinfo="text",
        )
    )
    fig.add_vline(x=1.0, line=dict(color=pal.text, width=2, dash="dot"))
    top = max(1.2, max(used, default=1) + 0.15)
    fig.update_xaxes(tickformat=".0%", range=[0, top], title="Share of the limit used")
    fig.update_yaxes(autorange="reversed")
    return _base(fig, pal, height=max(200, 44 * len(rows) + 80), showlegend=False)


def verification_donut(counts: dict[str, int], pal: Palette) -> go.Figure:
    names = ["supported", "unsupported", "contradicted"]
    fig = go.Figure(
        go.Pie(
            labels=[n.capitalize() for n in names],
            values=[counts.get(n, 0) for n in names],
            hole=0.62,
            marker=dict(colors=[pal.good, pal.warning, pal.critical], line=dict(color=pal.surface, width=2)),
            sort=False,
            textinfo="value",
            hovertemplate="%{label}: %{value} claim(s)<extra></extra>",
        )
    )
    total = sum(counts.values())
    fig.add_annotation(text=f"<b>{counts.get('supported', 0)}/{total}</b><br>verified", showarrow=False)
    return _base(fig, pal, height=260)


# ---------------------------------------------------------------------------
# Security cards
# ---------------------------------------------------------------------------


def sizing_chart(sizing, pal: Palette) -> go.Figure:
    """Every limit on the position size alone, the binding one highlighted, with current and recommended size."""
    rows = sorted(sizing.waterfall, key=lambda r: r.cap_dollars, reverse=True)
    fig = go.Figure(
        go.Bar(
            y=[r.name for r in rows],
            x=[r.cap_dollars for r in rows],
            orientation="h",
            marker=dict(color=[pal.series[1] if r.binding else pal.before for r in rows], cornerradius=4),
            text=["sets the size" if r.binding else "" for r in rows],
            textposition="inside",
            hovertemplate="%{y}: allows up to %{x:$,.0f}<extra></extra>",
            name="Limits",
        )
    )
    if sizing.near_optimal_range:
        lo, hi = sizing.near_optimal_range
        fig.add_vrect(x0=lo, x1=hi, fillcolor=pal.series[0], opacity=0.15, line_width=0)
    for x, name, dash in ((sizing.current_dollars, "Now", "dot"), (sizing.dollars, "Recommended", "solid")):
        fig.add_vline(x=x, line=dict(color=pal.series[0] if name == "Recommended" else pal.muted, width=2, dash=dash))
        fig.add_annotation(
            x=x,
            y=1.02,
            yref="paper",
            text=f"{name} {money(x)}",
            showarrow=False,
            font=dict(size=11, color=pal.muted),
            xanchor="left",
        )
    fig.update_xaxes(tickprefix="$", tickformat=",.0f", title="Position size each limit allows")
    return _base(fig, pal, height=max(200, 44 * len(rows) + 90), showlegend=False)


def confidence_chart(size_by_confidence: dict[str, float], pal: Palette) -> go.Figure:
    items = list(size_by_confidence.items())
    fig = go.Figure(
        go.Bar(
            x=[k for k, _ in items],
            y=[v for _, v in items],
            marker=dict(color=pal.series[0], cornerradius=4),
            hovertemplate="Confidence %{x}: %{y:$,.0f}<extra></extra>",
        )
    )
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    fig.update_xaxes(title="Research confidence")
    return _base(fig, pal, height=240, showlegend=False)


def valuation_chart(valuation, analyst_target: float | None, pal: Palette) -> go.Figure:
    points = [
        ("Bear case", valuation.bear_value),
        ("Base case", valuation.base_value),
        ("Bull case", valuation.bull_value),
    ]
    fig = go.Figure()
    fig.add_scatter(
        x=[v for _, v in points],
        y=["DCF value"] * 3,
        mode="markers+text",
        text=[k for k, _ in points],
        textposition="top center",
        marker=dict(
            size=14, color=[pal.series[1], pal.series[0], pal.series[2]], line=dict(color=pal.surface, width=2)
        ),
        hovertemplate="%{text}: $%{x:,.2f} per share<extra></extra>",
        name="DCF",
    )
    fig.add_vline(x=valuation.current_price, line=dict(color=pal.text, width=2))
    fig.add_annotation(
        x=valuation.current_price,
        y=1.05,
        yref="paper",
        showarrow=False,
        text=f"Price ${valuation.current_price:,.2f}",
        font=dict(size=11, color=pal.muted),
    )
    if analyst_target:
        fig.add_vline(x=analyst_target, line=dict(color=pal.muted, width=2, dash="dot"))
        fig.add_annotation(
            x=analyst_target,
            y=-0.25,
            yref="paper",
            showarrow=False,
            text=f"Analyst target ${analyst_target:,.2f}",
            font=dict(size=11, color=pal.muted),
        )
    fig.update_xaxes(tickprefix="$", title="Value per share")
    fig.update_yaxes(visible=False)
    return _base(fig, pal, height=200, showlegend=False)


# ---------------------------------------------------------------------------
# Alternatives
# ---------------------------------------------------------------------------

OPTION_SYMBOL = {
    "foliomind": "star",
    "do_nothing": "circle-open",
    "target_date": "diamond",
    "three_fund": "square",
    "sixty_forty": "triangle-up",
    "rule_based": "x",
    "bl_with_views": "cross",
    "tax_unaware": "triangle-down",
}


def risk_return(comp, views: bool, pal: Palette, highlight: str | None = None) -> go.Figure:
    """Expected return vs volatility: the best-possible line, every strategy and every curated fund."""
    fig = go.Figure()
    front = comp.frontier_views if views else comp.frontier_prior
    if front:
        fig.add_scatter(
            x=[v for v, _ in front],
            y=[r for _, r in front],
            mode="lines",
            line=dict(color=pal.muted, width=2, dash="dot"),
            name="Best possible mix (no rules, no tax)",
            hovertemplate="Volatility %{x:.1%}<br>Return %{y:.2%}<extra>Best possible</extra>",
        )
    alts = [a for a in comp.alternatives]
    styles = {  # colour + shape, so status never depends on colour alone
        "recommended": (pal.series[0], "circle", "Fund in the proposal"),
        "held, sold": (pal.series[0], "circle-open", "Held now, sold by the proposal"),
        "not chosen": (pal.before, "circle", "Fund not chosen"),
    }
    for status, (color, symbol, name) in styles.items():
        group = [a for a in alts if a.status == status]
        if not group:
            continue
        labelled = status != "not chosen"
        fig.add_scatter(
            x=[a.volatility for a in group],
            y=[a.return_views if views else a.return_prior for a in group],
            mode="markers+text" if labelled else "markers",
            text=[a.ticker for a in group] if labelled else None,
            textposition="top center",
            textfont=dict(size=11, color=pal.text),
            marker=dict(
                symbol=[symbol] * len(group),
                size=[16 if a.ticker == highlight else 10 for a in group],
                color=color,
                line=dict(color=color if symbol.endswith("open") else pal.surface, width=2),
            ),
            customdata=[[a.ticker, a.name, a.reason] for a in group],
            hovertemplate="<b>%{customdata[0]}</b> %{customdata[1]}<br>Return %{y:.2%} | volatility %{x:.1%}"
            "<br>%{customdata[2]}<extra></extra>",
            name=name,
        )
    for o in comp.options:
        fig.add_scatter(
            x=[o.volatility],
            y=[o.return_views if views else o.return_prior],
            mode="markers",
            marker=dict(
                symbol=OPTION_SYMBOL.get(o.name, "circle"),
                size=20 if o.name == "foliomind" else 13,
                color=pal.series[1] if o.name == "foliomind" else pal.series[2],
                line=dict(color=pal.surface, width=2),
            ),
            name=o.label,
            customdata=[[o.label, o.tax, ", ".join(o.violated) or "none"]],
            hovertemplate="<b>%{customdata[0]}</b><br>Return %{y:.2%} | volatility %{x:.1%}"
            "<br>Tax %{customdata[1]:$,.0f} | rules broken: %{customdata[2]}<extra></extra>",
        )
    fig.update_xaxes(tickformat=".0%", title="Volatility (risk per year)")
    fig.update_yaxes(tickformat=".1%", title="Expected return above cash per year")
    return _base(
        fig,
        pal,
        height=560,
        legend=dict(orientation="v", x=1.01, y=1, xanchor="left"),
        margin=dict(l=8, r=8, t=16, b=8),
    )


def options_bars(comp, views: bool, pal: Palette) -> go.Figure:
    opts = sorted(comp.options, key=lambda o: o.return_views if views else o.return_prior)
    fig = go.Figure(
        go.Bar(
            y=[o.label for o in opts],
            x=[o.return_views if views else o.return_prior for o in opts],
            orientation="h",
            marker=dict(
                color=[pal.series[1] if o.name == "foliomind" else pal.series[2] for o in opts], cornerradius=4
            ),
            customdata=[[o.volatility, o.tax, o.turnover] for o in opts],
            hovertemplate="%{y}<br>Return %{x:.2%} | volatility %{customdata[0]:.1%}"
            "<br>Tax %{customdata[1]:$,.0f} | turnover %{customdata[2]:.0%}<extra></extra>",
        )
    )
    fig.update_xaxes(tickformat=".1%", title="Expected return above cash per year")
    return _base(fig, pal, height=340, showlegend=False)


def weights_compare(a: dict[str, float], b: dict[str, float], names: tuple[str, str], pal: Palette) -> go.Figure:
    keys = sorted({k for k, v in {**a, **b}.items() if v > 5e-4}, key=lambda k: -max(a.get(k, 0), b.get(k, 0)))[::-1]
    fig = go.Figure()
    for data, name, color in ((a, names[0], pal.before), (b, names[1], pal.series[0])):
        fig.add_bar(
            y=keys,
            x=[data.get(k, 0.0) for k in keys],
            name=name,
            orientation="h",
            marker=dict(color=color, cornerradius=4),
            hovertemplate="%{y}: %{x:.1%}<extra>" + name + "</extra>",
        )
    fig.update_xaxes(tickformat=".0%")
    return _base(fig, pal, height=max(240, 40 * len(keys) + 80), barmode="group")


# ---------------------------------------------------------------------------
# Future
# ---------------------------------------------------------------------------


def projection_fan(proj, pal: Palette) -> go.Figure:
    fig = go.Figure()
    colors = [pal.before, pal.series[0], pal.series[2]]
    for i, (name, band) in enumerate(proj.bands.items()):
        c = colors[i % len(colors)]
        rgba = _rgba(c, 0.18)
        fig.add_scatter(
            x=proj.years,
            y=band["p90"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
            legendgroup=name,
        )
        fig.add_scatter(
            x=proj.years,
            y=band["p10"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=rgba,
            name=f"{name}: 10th-90th percentile",
            legendgroup=name,
            hovertemplate="Year %{x}: 10th percentile %{y:$,.0f}<extra>" + name + "</extra>",
        )
        fig.add_scatter(
            x=proj.years,
            y=band["p50"],
            mode="lines",
            line=dict(color=c, width=2),
            name=f"{name}: median",
            legendgroup=name,
            hovertemplate="Year %{x}: median %{y:$,.0f}<extra>" + name + "</extra>",
        )
    fig.add_scatter(
        x=proj.years,
        y=[proj.start + c for c in proj.contributions],
        mode="lines",
        line=dict(color=pal.muted, width=1, dash="dot"),
        name="Money put in (no growth)",
        hovertemplate="Year %{x}: %{y:$,.0f} contributed<extra></extra>",
    )
    fig.update_xaxes(title="Years from today")
    fig.update_yaxes(tickprefix="$", tickformat=",.0f", title="Portfolio value")
    return _base(fig, pal, height=440, hovermode="x unified")


def timeline_chart(events: list[dict], pal: Palette) -> go.Figure:
    fig = go.Figure()
    lanes = list(dict.fromkeys(e["lane"] for e in events))
    for e in events:
        start, end = pd.Timestamp(e["start"]), pd.Timestamp(e["end"])
        fig.add_bar(
            y=[e["lane"]],
            x=[(end - start).total_seconds() * 1000],
            base=[start],
            orientation="h",
            marker=dict(color=pal.series[lanes.index(e["lane"]) % len(pal.series)], cornerradius=4),
            text=[e["label"]],
            textposition="auto",
            insidetextanchor="start",
            cliponaxis=False,
            hovertemplate=f"<b>{e['lane']}</b><br>{e['label']}<br>{start:%b %d, %Y} to {end:%b %d, %Y}<extra></extra>",
            showlegend=False,
        )
    fig.update_xaxes(type="date")
    fig.update_yaxes(autorange="reversed")
    return _base(fig, pal, height=max(200, 56 * len(lanes) + 80))


def lots_chart(lots: list[dict], pal: Palette) -> go.Figure:
    fig = go.Figure()
    for term, color in (("Long-term", pal.series[0]), ("Short-term", pal.series[1])):
        rows = [r for r in lots if r["term"] == term]
        if not rows:
            continue
        fig.add_bar(
            x=[f"{r['ticker']} {r['acquired']:%b %Y}" for r in rows],
            y=[r["gain"] for r in rows],
            name=f"{term} gain",
            marker=dict(color=color, cornerradius=4),
            customdata=[[r["account"], r["shares"], r["proceeds"], r["sale_tax"]] for r in rows],
            hovertemplate="%{x} (%{customdata[0]})<br>%{customdata[1]:.2f} shares, proceeds %{customdata[2]:$,.0f}"
            "<br>Gain %{y:$,.0f}<br>Tax on the whole sale: %{customdata[3]:$,.0f}<extra></extra>",
        )
    fig.update_yaxes(tickprefix="$", tickformat=",.0f", title="Gain realized by the sale")
    return _base(fig, pal, height=300)


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"
