"""LaTeX / PDF reports from a finished run. Owner: Taylor Do (Nov 22).

Two documents, both built only from the run's state and app/report/insights.py (no LLM, nothing new computed):

    portfolio_review_tex(state)   the recommendation for the user: health, trades, why, alternatives, future, taxes
    agent_analysis_tex(state)     what every agent produced, in pipeline order, with its findings and sources

Charts are pgfplots, drawn inside the document, so the .tex compiles anywhere (Tectonic, pdflatex, Overleaf)
without image files. `compile_pdf` uses the first engine it finds: $FOLIOMIND_LATEX, tectonic, xelatex,
pdflatex (also ~/.local/bin/tectonic). Without one, callers fall back to offering the .tex.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path

from app.report import insights as ins
from app.schemas import AgentName, FolioState, TradeAction

# ---------------------------------------------------------------------------
# Escaping and small builders
# ---------------------------------------------------------------------------

_UNICODE = {
    "✓": r"\checkmark{}",
    "✕": r"$\times$",
    "●": r"$\bullet$",
    "…": r"\ldots{}",
    "−": "-",
    "–": "--",
    "—": "---",
    "’": "'",
    "‘": "`",
    "“": "``",
    "”": "''",
    "→": r"$\rightarrow$",
    "≥": r"$\geq$",
    "≤": r"$\leq$",
    "×": r"$\times$",
    "·": r"$\cdot$",
    "\u00a0": " ",
}
_SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "<": r"\textless{}",
    ">": r"\textgreater{}",
}


def esc(text) -> str:
    """Escape any value for LaTeX body text. Unknown symbols outside Latin script are dropped."""
    if text is None:
        return ""
    out = []
    for ch in str(text):
        if ch in _SPECIAL:
            out.append(_SPECIAL[ch])
        elif ch in _UNICODE:
            out.append(_UNICODE[ch])
        elif ch == "/":
            out.append(r"/\allowbreak{}")  # long paths and URLs may wrap
        elif ord(ch) < 0x250 or ch == "\n":
            out.append(ch)
    return re.sub(r"\n{2,}", "\n\n", "".join(out))


def usd(x: float | None, cents: bool = False) -> str:
    if x is None:
        return "--"
    s = f"{abs(x):,.2f}" if cents else f"{abs(x):,.0f}"
    return ("-" if x < 0 else "") + r"\$" + s


def pct(x: float | None, digits: int = 1) -> str:
    return "--" if x is None else f"{x * 100:.{digits}f}" + r"\%"


def fmt(unit: str, v: float | None) -> str:
    if v is None:
        return "--"
    return {
        "usd": usd,
        "pct": pct,
        "pct2": lambda x: pct(x, 2),
        "months": lambda x: f"{x:.1f} mo",
        "ratio": lambda x: f"{x:.1f}",
    }.get(unit, lambda x: f"{x:,.2f}")(v)


def table(headers: Sequence[str], rows: Iterable[Sequence[str]], spec: str, caption: str = "") -> str:
    """A booktabs longtable. Cells must already be escaped."""
    rows = list(rows)
    if not rows:
        return r"\emph{None.}" + "\n\n"
    head = " & ".join(rf"\textbf{{{h}}}" for h in headers) + r" \\"
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    cap = rf"\caption*{{\small {caption}}}\\" if caption else ""
    flex = "L" in spec or "X" in spec  # a flexible column: the table spans exactly the text width
    begin = rf"\begin{{xltabular}}{{\linewidth}}{{{spec}}}" if flex else rf"\begin{{longtable}}{{{spec}}}"
    end = r"\end{xltabular}" if flex else r"\end{longtable}"
    return (
        begin + "\n" + cap + "\n" + r"\toprule" + "\n" + head + "\n" + r"\midrule" + "\n"
        r"\endhead" + "\n" + body + "\n" + r"\bottomrule" + "\n" + end + "\n"
    )


def bullets(items: Iterable[str]) -> str:
    items = [i for i in items if i]
    if not items:
        return ""
    return (
        r"\begin{itemize}[leftmargin=*,itemsep=1pt]"
        + "\n"
        + "\n".join(rf"\item {i}" for i in items)
        + "\n"
        + (r"\end{itemize}" + "\n")
    )


def note_box(title: str, body: str, color: str = "fmblue") -> str:
    return (
        rf"\begin{{tcolorbox}}[colback={color}!6,colframe={color}!70,title={{{title}}},fonttitle=\bfseries\small,"
        r"left=4pt,right=4pt,top=2pt,bottom=2pt]" + "\n" + body + "\n" + r"\end{tcolorbox}" + "\n"
    )


def hbar_chart(
    names: Sequence[str],
    series: Sequence[tuple[str, Sequence[float], str]],
    xlabel: str,
    percent: bool = False,
    width: str = r"\dimexpr\linewidth-7cm\relax",
) -> str:
    """Horizontal grouped bar chart. series: (legend, values, colour).

    Rows are numeric positions labelled through yticklabels, so any text (parentheses, %, commas) is safe.
    """
    if not names:
        return ""
    n = len(names)
    height = max(3.2, (0.55 * max(1, len(series)) + 0.45) * n + 1.6)
    plots = []
    for legend, values, color in series:
        coords = " ".join(f"({(v * 100 if percent else v):.4f},{i})" for i, v in enumerate(values))
        plots.append(
            rf"\addplot[xbar,fill={color},draw=none,bar width=7pt] coordinates {{{coords}}};"
            + (rf"\addlegendentry{{{esc(legend)}}}" if len(series) > 1 else "")
        )
    ticks = ",".join(str(i) for i in range(n))
    labels = ",".join("{" + esc(x) + "}" for x in names)
    xfmt = r"xticklabel={\pgfmathprintnumber{\tick}\%}," if percent else r"xticklabel={\$\pgfmathprintnumber{\tick}},"
    return (
        r"\begin{center}\begin{adjustbox}{max width=\linewidth}\begin{tikzpicture}\begin{axis}["
        rf"scale only axis,width={width},height={height - 1.6:.1f}cm,xmin=0,ymin=-0.6,ymax={n - 0.4},"
        rf"ytick={{{ticks}}},yticklabels={{{labels}}},y dir=reverse,"
        r"xbar=1pt,xmajorgrids,grid style={gray!25},axis line style={gray!60},tick style={gray!60},"
        r"legend style={at={(0.5,1.02)},anchor=south,legend columns=-1,draw=none,font=\small},"
        rf"{xfmt}scaled x ticks=false,xlabel={{{esc(xlabel)}}},"
        r"yticklabel style={font=\small,align=right,text width=5.2cm},"
        r"xticklabel style={font=\small},label style={font=\small}]" + "\n" + "\n".join(plots) + "\n"
        r"\end{axis}\end{tikzpicture}\end{adjustbox}\end{center}" + "\n"
    )


PREAMBLE = r"""\documentclass[10.5pt]{article}
\usepackage[margin=2cm,headheight=14pt]{geometry}
\usepackage{lmodern}
\usepackage[T1]{fontenc}
\usepackage{microtype}
\usepackage{booktabs,longtable,array,tabularx,colortbl,xltabular}
\newcolumntype{L}{>{\raggedright\arraybackslash}X}
\usepackage[table]{xcolor}
\usepackage{caption}
\usepackage{fancyhdr,titlesec,enumitem,amssymb,etoolbox,adjustbox}
\AtBeginEnvironment{longtable}{\small}
\AtBeginEnvironment{xltabular}{\small}
\usepackage[most]{tcolorbox}
\usepackage{pgfplots}
\usepgfplotslibrary{fillbetween}
\pgfplotsset{compat=1.18}
\usepackage[hidelinks]{hyperref}
\definecolor{fmblue}{HTML}{2A78D6}
\definecolor{fmorange}{HTML}{EB6834}
\definecolor{fmaqua}{HTML}{1BAF7A}
\definecolor{fmgray}{HTML}{B5B3AB}
\definecolor{fmgood}{HTML}{0CA30C}
\definecolor{fmwarn}{HTML}{C98500}
\definecolor{fmbad}{HTML}{D03B3B}
\setlength{\parindent}{0pt}
\setlength{\emergencystretch}{3em}
\setlength{\parskip}{5pt}
\renewcommand{\arraystretch}{1.15}
\setlength{\LTpre}{4pt}\setlength{\LTpost}{6pt}
\titleformat{\section}{\Large\bfseries\color{fmblue}}{\thesection}{0.6em}{}
\titleformat{\subsection}{\large\bfseries}{\thesubsection}{0.6em}{}
\pagestyle{fancy}\fancyhf{}
\renewcommand{\headrulewidth}{0.3pt}
"""


def _doc(title: str, subtitle: str, state: FolioState, body: str) -> str:
    p = state.profile
    as_of = ins.today()
    header = (
        rf"\lhead{{\small FolioMind | {esc(title)}}}\rhead{{\small {esc(p.name)} | {as_of:%b %d, %Y}}}"
        r"\cfoot{\small\thepage}" + "\n"
    )
    estimated = any(s.is_placeholder for f in state.activity for s in f.sources)
    est = (
        note_box(
            "Estimated inputs",
            "Some inputs are estimates or illustrative data (marked in the sources). Treat the figures as "
            "illustrative, not as market data.",
            "fmwarn",
        )
        if estimated
        else ""
    )
    titleblock = (
        r"\begin{center}{\huge\bfseries\color{fmblue} FolioMind}\\[2pt]"
        rf"{{\Large {esc(title)}}}\\[4pt]{{\normalsize {esc(subtitle)}}}\\[2pt]"
        rf"{{\small {esc(p.name)}, age {p.age} \textbar{{}} prepared {as_of:%B %d, %Y} \textbar{{}} "
        rf"profile: {esc(state.persona_id)}}}\end{{center}}" + "\n"
    )
    disclaimer = (
        state.recommendation.disclaimer
        if state.recommendation
        else ("FolioMind is educational decision support, not personalized investment advice.")
    )
    return (
        PREAMBLE + header + r"\begin{document}" + "\n" + titleblock + est + body + "\n"
        r"\vfill\noindent\rule{\linewidth}{0.3pt}\\" + rf"{{\footnotesize {esc(disclaimer)}}}" + "\n"
        r"\end{document}" + "\n"
    )


# ---------------------------------------------------------------------------
# Portfolio review
# ---------------------------------------------------------------------------


def _health(state: FolioState) -> str:
    rows = []
    for m in ins.health(state):
        change = "--"
        if m.before is not None and m.after is not None:
            d = m.after - m.before
            if abs(d) < {"pct": 5e-4, "pct2": 5e-5, "usd": 0.5, "months": 0.05, "ratio": 0.05}.get(m.unit, 1e-9):
                d = 0.0
            change = fmt(m.unit if m.unit != "months" else "months", d) if abs(d) > 1e-9 else "no change"
            if m.unit in ("pct", "pct2") and abs(d) > 1e-9:
                change = f"{d * 100:+.{2 if m.unit == 'pct2' else 1}f} pts"
            elif m.unit == "usd" and abs(d) > 1e-9:
                change = ("+" if d > 0 else "-") + usd(abs(d))
        target = f" (target {fmt(m.unit, m.target)})" if m.target is not None else ""
        rows.append([esc(m.label), fmt(m.unit, m.before), fmt(m.unit, m.after) + target, change, esc(m.help)])
    return table(
        ["Measure", "Now", "After the trades", "Change", "What it means"],
        rows,
        r">{\raggedright\arraybackslash}p{3cm}rrrL",
    )


def _trades(state: FolioState) -> str:
    if not state.proposal or not state.proposal.trades:
        return r"\emph{No trades are proposed.}" + "\n\n"
    names = {k: v.name for k, v in ins.instruments().items()}
    trades = sorted(state.proposal.trades, key=lambda t: (t.account_id, t.action != TradeAction.SELL))
    rows = [
        [
            esc(t.account_id),
            "Sell" if t.action == TradeAction.SELL else "Buy",
            rf"\textbf{{{esc(t.ticker)}}}",
            esc(names.get(t.ticker, "")),
            usd(t.dollars),
            f"{t.shares:,.2f}" if t.shares else "--",
            usd(t.est_tax_cost),
            pct(state.proposal.target_weights.get(t.ticker, 0.0)),
        ]
        for t in trades
    ]
    return table(
        ["Account", "Action", "Ticker", "Name", "Amount", "Shares", "Est. tax", "Weight after"],
        rows,
        r"lllLrrrr",
        "Weight after = share of everything analysed, across all accounts. Sells come first: they fund the buys.",
    )


def _allocation_chart(state: FolioState) -> str:
    df = ins.allocation(state)
    if df.empty:
        return ""
    g = df.groupby("ticker", as_index=False)[["before_weight", "after_weight"]].sum()
    g = g.sort_values("after_weight", ascending=False)
    return hbar_chart(
        list(g["ticker"]),
        [("Now", list(g["before_weight"]), "fmgray"), ("Proposed", list(g["after_weight"]), "fmblue")],
        "Share of the portfolio analysed",
        percent=True,
    )


def _flows(state: FolioState) -> str:
    links = ins.money_flows(state)
    rows = [[esc(lk["source"]), r"$\rightarrow$", esc(lk["target"]), usd(lk["dollars"])] for lk in links]
    return table(["From", "", "To", "Amount"], rows, "llll")


def _story(state: FolioState) -> str:
    out = [r"\subsection{How much can be invested}"]
    out.append(
        table(
            ["Step", "Amount"],
            [[esc(s.label), usd(s.amount)] for s in ins.monthly_budget(state)],
            "lr",
            "Each month",
        )
    )
    cash = ins.cash_today(state)
    if cash:
        out.append(table(["Step", "Amount"], [[esc(s.label), usd(s.amount)] for s in cash], "lr", "Cash today"))
    out.append(bullets(esc(n) for n in (state.cashflow.notes if state.cashflow else [])))

    out.append(r"\subsection{What the review found}")
    before, after = ins.exposure_before_after(state)
    names = sorted(set(before) | set(after), key=lambda k: -max(before.get(k, 0), after.get(k, 0)))[:10]
    if names:
        out.append(
            hbar_chart(
                names,
                [
                    ("Now", [before.get(n, 0) for n in names], "fmgray"),
                    ("Proposed", [after.get(n, 0) for n in names], "fmblue"),
                ],
                "Single companies, counting what sits inside funds",
                percent=True,
            )
        )
    issues = []
    if state.exposure and state.exposure.job_risk_flag:
        issues.append(esc(state.exposure.job_risk_flag.detail or state.exposure.job_risk_flag.title))
    if state.risk_pre:
        issues += [esc(i) for i in state.risk_pre.suitability.issues]
    out.append(bullets(issues))
    stress = ins.stress_by_holding(state)
    if not stress.empty:
        out.append(
            table(
                ["Holding", "Falls by", "Loss now", "Loss after"],
                [[esc(r.ticker), pct(r.loss_rate, 0), usd(r.before), usd(r.after)] for r in stress.itertuples()],
                "lrrr",
                "Loss per holding in a 2022-style decline",
            )
        )

    out.append(r"\subsection{What the Risk agent required}")
    story = ins.risk_story(state)
    items = []
    if story["caps"]:
        items.append(
            "Position caps given to the optimizer: "
            + ", ".join(f"{esc(t)} {pct(v, 0)}" for t, v in story["caps"].items())
        )
    items += [f"Round {esc(v['round'])}: {esc(v['rule'])}" for v in story["vetoes"]]
    if story["standing"]:
        items.append(
            rf"\textcolor{{fmbad}}{{\textbf{{Veto still standing}} after {story['rounds']} round(s): "
            rf"{esc(story['standing']['reason'])}}}"
        )
    elif story["approved"]:
        items.append(rf"\textcolor{{fmgood}}{{Risk approved the proposal (round {max(story['rounds'], 1)}).}}")
    out.append(bullets(items))

    out.append(r"\subsection{Your rules, checked again}")
    rows = []
    for g in ins.constraint_gauges(state):
        status = (
            r"\textcolor{fmbad}{$\times$ not met}"
            if g["met"] is False
            else r"\textcolor{fmwarn}{$\bullet$ at limit}"
            if g["binding"]
            else r"\textcolor{fmgood}{\checkmark{} met}"
        )
        unit = g["unit"] or "pct"
        rows.append(
            [
                esc(g["rule"]),
                esc(g["owner"]),
                "hard" if g["hard"] else "soft",
                fmt(unit, g["value"]),
                fmt(unit, g["limit"]),
                status,
            ]
        )
    out.append(table(["Rule", "Set by", "Type", "Proposal", "Limit", "Status"], rows, r"Lllrrl"))

    out.append(r"\subsection{Every number fact-checked}")
    counts = ins.verification_counts(state)
    total = sum(counts.values())
    out.append(
        f"The fact-checker traced {counts['supported']} of {total} claims and checks to the agents' own numbers"
        + (
            f"; {counts['unsupported']} unsupported and {counts['contradicted']} contradicted."
            if total - counts["supported"]
            else "."
        )
        + " The full list is in the agent analysis report.\n\n"
    )
    return "\n".join(out)


def _positions(state: FolioState) -> str:
    from app.report.card_builder import build_security_cards

    out = []
    for card in build_security_cards(state):
        sec, size = card.recommendation, card.recommendation.sizing
        out.append(rf"\subsection{{{esc(sec.ticker)}: {esc(sec.action.value.upper())}}}")
        out.append(
            rf"{esc(sec.name)} \textbar{{}} account {esc(sec.account_id or 'n/a')} \textbar{{}} now {usd(size.current_dollars)}"
            rf" $\rightarrow$ recommended \textbf{{{usd(size.dollars)}}} ({pct(size.weight)} of the portfolio) \textbar{{}} "
            rf"2022-style loss {usd(size.stress_loss_dollars)}" + "\n\n"
        )
        out.append(esc(sec.rationale) + "\n\n")
        if size.waterfall:
            rows = sorted(size.waterfall, key=lambda r: -r.cap_dollars)
            out.append(
                hbar_chart(
                    [r.name for r in rows],
                    [("Allows up to", [r.cap_dollars for r in rows], "fmgray")],
                    "Position size each limit allows (binding limit: "
                    + next((r.name for r in rows if r.binding), "none")
                    + ")",
                    width=r"\dimexpr\linewidth-7.5cm\relax",
                )
            )
            out.append(r"{\small " + esc(size.explanation) + "}\n\n")
        extra = []
        if size.near_optimal_range:
            lo, hi = size.near_optimal_range
            extra.append(f"Near-optimal range: {usd(lo)} to {usd(hi)}.")
        if size.size_by_confidence:
            extra.append(
                "Size by research confidence: "
                + ", ".join(f"{esc(k)}: {usd(v)}" for k, v in size.size_by_confidence.items())
                + "."
            )
        if size.funding:
            extra.append(
                "Paid for by: "
                + ", ".join(f"{esc(f.source.replace('sell:', 'selling '))} {usd(f.dollars)}" for f in size.funding)
                + "."
            )
        if sec.risk_summary:
            extra.append(esc(sec.risk_summary))
        extra += [esc(n) for n in card.exposure_notes]
        extra.append(
            f"Estimated tax from this action: {usd(sec.tax_impact)}. Peers: {esc(', '.join(sec.peers) or 'none listed')}."
        )
        rep = card.equity_report
        if rep and rep.valuation:
            v = rep.valuation
            extra.append(
                f"DCF value per share: bear {usd(v.bear_value, True)}, base {usd(v.base_value, True)}, "
                f"bull {usd(v.bull_value, True)} vs price {usd(v.current_price, True)}."
            )
        out.append(bullets(extra))
    return "\n".join(out) or r"\emph{No positions to explain.}"


MARKS = {
    "do_nothing": "o",
    "target_date": "diamond*",
    "three_fund": "square*",
    "sixty_forty": "triangle*",
    "rule_based": "x",
    "bl_with_views": "+",
    "tax_unaware": "pentagon*",
}


def _risk_return_chart(comp) -> str:
    def coords(points):
        return " ".join(f"({v * 100:.3f},{r * 100:.3f})" for v, r in points)

    front = coords(comp.frontier_prior)
    chosen = [(a.volatility, a.return_prior) for a in comp.alternatives if a.status == "recommended"]
    others = [(a.volatility, a.return_prior) for a in comp.alternatives if a.status != "recommended"]
    plots = []
    if front:
        plots.append(
            rf"\addplot[gray,dashed,thick] coordinates {{{front}}};\addlegendentry{{Best possible mix (no rules, no tax)}}"
        )
    if others:
        plots.append(
            rf"\addplot[only marks,mark=*,mark size=1.6pt,fmgray] coordinates {{{coords(others)}}};\addlegendentry{{Funds not chosen}}"
        )
    if chosen:
        plots.append(
            rf"\addplot[only marks,mark=*,mark size=2.4pt,fmblue] coordinates {{{coords(chosen)}}};\addlegendentry{{Funds in the proposal}}"
        )
    for o in comp.options:
        if o.name == "foliomind":
            continue
        plots.append(
            rf"\addplot[only marks,mark={MARKS.get(o.name, '*')},mark size=3pt,thick,fmaqua!80!black] "
            rf"coordinates {{{coords([(o.volatility, o.return_prior)])}}};\addlegendentry{{{esc(o.label)}}}"
        )
    fm = comp.option("foliomind")
    if fm:
        plots.append(
            rf"\addplot[only marks,mark=star,mark size=6pt,very thick,fmorange] "
            rf"coordinates {{{coords([(fm.volatility, fm.return_prior)])}}};\addlegendentry{{\textbf{{FolioMind proposal}}}}"
        )
    return (
        r"\begin{center}\begin{adjustbox}{max width=\linewidth}\begin{tikzpicture}\begin{axis}[scale only axis,width=8.4cm,height=8cm,xmin=0,ymin=0,"
        r"xlabel={Volatility (\% per year)},ylabel={Expected return above cash (\% per year)},"
        r"grid=both,grid style={gray!20},legend style={font=\scriptsize,at={(1.02,1)},anchor=north west},"
        r"legend cell align=left,label style={font=\small},tick label style={font=\small}]"
        + "\n"
        + "\n".join(plots)
        + "\n"
        + r"\end{axis}\end{tikzpicture}\end{adjustbox}\end{center}"
        + "\n"
    )


def _scan_section(stocks_limit: int = 15) -> str:
    """What today's market scan searched and found (empty when no scan is in use)."""
    from app.discovery.universe import discovered, merged_universe

    info = merged_universe().get("discovery", {})
    if info.get("where", "none") == "none":
        return ""
    stats, method = info.get("stats", {}), info.get("method", {})
    where = {"today": "today's scan", "recent": "the most recent scan", "recorded": "the recorded scan (offline)"}
    out = [
        f"Investments considered come from {where.get(info['where'], 'the scan')} of {esc(info.get('date'))}: "
        f"{stats.get('stocks_listed', 0):,} US-listed stocks searched, {stats.get('stocks_scanned', 0):,} scored; "
        f"{stats.get('etfs_scanned', 0):,} ETFs and {stats.get('mutual_funds_scanned', 0):,} mutual funds searched in "
        f"{stats.get('categories', 0)} categories; {stats.get('candidates', 0)} candidates kept.\n\n",
        r"{\footnotesize Stocks: "
        + esc(method.get("stocks", ""))
        + ". Funds: "
        + esc(method.get("funds", ""))
        + ".}\n\n",
    ]
    stocks = sorted(discovered("stock"), key=lambda i: -(i.get("score") or 0))[:stocks_limit]
    if stocks:
        out.append(
            table(
                ["Stock", "Sector", "Score", "Why"],
                [
                    [
                        (r"$\star$ " if i.get("deep_dive") else "") + esc(i["ticker"]),
                        esc(i.get("sector")),
                        f"{i.get('score', 0):.2f}",
                        esc(i.get("why")),
                    ]
                    for i in stocks
                ],
                "llrL",
                f"Top {len(stocks)} stocks by score ($\\star$ = Equity Analyst deep dive)",
            )
        )
    funds = sorted(discovered("fund"), key=lambda i: (i["asset_class"], i.get("rank_in_class") or 9))
    best = [i for i in funds if i.get("rank_in_class") == 1]
    if best:
        out.append(
            table(
                ["Asset class", "Fund", "Fee", "Assets", "Why"],
                [
                    [
                        esc(ins.label(i["asset_class"])),
                        esc(i["ticker"]),
                        pct(i.get("expense_ratio"), 2),
                        f"\\${(i.get('aum') or 0) / 1e9:,.1f}B",
                        esc(i.get("why")),
                    ]
                    for i in best
                ],
                "llrrL",
                "Cheapest large fund per asset class",
            )
        )
    return "\n".join(out)


def _alternatives(state: FolioState, comp) -> str:
    if comp is None:
        return r"\emph{No proposal to compare.}" + "\n\n"
    out = [
        "Expected returns below are market-implied (neutral). " + esc(comp.notes[0]) + "\n\n",
        _risk_return_chart(comp),
        r"\subsection{Simple strategies compared}",
        table(
            ["Strategy", "Return", "Volatility", "Quarter loss (CVaR)", "Tax", "Turnover", "Rules broken"],
            [
                [
                    esc(o.label),
                    pct(o.return_prior, 2),
                    pct(o.volatility),
                    pct(o.cvar),
                    usd(o.tax),
                    pct(o.turnover, 0),
                    esc(", ".join(o.violated) or "none"),
                ]
                for o in comp.options
            ],
            r"Lrrrrr>{\raggedright\arraybackslash}p{2.6cm}",
        ),
        r"\subsection{Every fund considered, and why}",
        table(
            ["Fund", "In proposal", "If all allowed", "Return", "Vol.", "Fee", "Why"],
            [
                [
                    rf"\textbf{{{esc(a.ticker)}}}",
                    pct(a.weight_after),
                    pct(a.weight_if_allowed),
                    pct(a.return_prior, 2),
                    pct(a.volatility),
                    pct(a.expense_ratio, 2) if a.expense_ratio is not None else "--",
                    esc(a.reason),
                ]
                for a in sorted(comp.alternatives, key=lambda a: (a.status != "recommended", a.status, a.ticker))
            ],
            r"lrrrrrL",
            "'If all allowed': the same optimizer, rules and taxes, free to choose from every fund on the list.",
        ),
    ]
    if len(comp.notes) > 1:
        out.append(r"{\footnotesize " + esc(" ".join(comp.notes[1:])) + "}\n\n")
    return "\n".join(out)


def _projection(state: FolioState, comp) -> str:
    if comp is None or not comp.option("foliomind") or not comp.option("do_nothing"):
        return ""
    cur, fm = comp.option("do_nothing"), comp.option("foliomind")
    proj = ins.projection(
        state,
        {
            "Current portfolio": (cur.return_prior, cur.volatility),
            "FolioMind proposal": (fm.return_prior, fm.volatility),
        },
    )

    def line(values, style, legend=None):
        c = " ".join(f"({y},{v:.0f})" for y, v in zip(proj.years, values, strict=True))
        return rf"\addplot[{style}] coordinates {{{c}}};" + (
            rf"\addlegendentry{{{legend}}}" if legend else r"\addlegendimage{empty legend}"
        )

    plots = []
    for name, color in (("Current portfolio", "fmgray"), ("FolioMind proposal", "fmblue")):
        b = proj.bands[name]
        key = "cur" if color == "fmgray" else "fm"
        plots.append(
            rf"\addplot[draw=none,name path={key}hi,forget plot] coordinates {{{' '.join(f'({y},{v:.0f})' for y, v in zip(proj.years, b['p90'], strict=True))}}};"
        )
        plots.append(
            rf"\addplot[draw=none,name path={key}lo,forget plot] coordinates {{{' '.join(f'({y},{v:.0f})' for y, v in zip(proj.years, b['p10'], strict=True))}}};"
        )
        plots.append(rf"\addplot[{color},fill opacity=0.18,forget plot] fill between[of={key}hi and {key}lo];")
        plots.append(line(b["p50"], f"{color},very thick", f"{name}: median"))
    plots.append(line([proj.start + c for c in proj.contributions], "black,dashed", "Money put in"))
    chart = (
        r"\begin{center}\begin{adjustbox}{max width=\linewidth}\begin{tikzpicture}\begin{axis}[scale only axis,width=\dimexpr\linewidth-3cm\relax,height=6.5cm,xlabel={Years from today},"
        r"xmin=0,ymin=0,ylabel={Portfolio value},scaled y ticks=false,"
        r"yticklabel={\$\pgfmathprintnumber[fixed,precision=0,1000 sep={,}]{\tick}},"
        r"grid=major,grid style={gray!20},legend style={font=\scriptsize,at={(0.02,0.98)},anchor=north west},"
        r"label style={font=\small},tick label style={font=\small}]" + "\n" + "\n".join(plots) + "\n"
        r"\end{axis}\end{tikzpicture}\end{adjustbox}\end{center}" + "\n"
    )
    last = proj.years[-1]
    marks = sorted({y for y in (5, 10, 20) if y <= last - 3} | {last})
    rows = []
    for name in proj.bands:
        b = proj.bands[name]
        rows.append(
            [esc(name)]
            + [
                rf"\textbf{{{_k(b['p50'][y])}}}\newline{{\footnotesize {_k(b['p10'][y])}--{_k(b['p90'][y])}}}"
                for y in marks
            ]
        )
    tbl = table(
        ["Portfolio"] + [f"Year {y}" for y in marks],
        rows,
        "l" + "L" * len(marks),
        "Median value, with the 10th--90th percentile range below it",
    )
    return chart + tbl + r"{\footnotesize " + esc(" ".join(proj.notes)) + "}\n\n"


def _k(x: float) -> str:
    return r"\$" + (f"{x / 1e6:.2f}M" if x >= 1e6 else f"{x / 1e3:,.0f}k")


def _taxes(state: FolioState) -> str:
    tax = ins.tax_detail(state)
    out = [
        f"Estimated rates: {pct(tax['short_term_rate'])} on short-term gains, {pct(tax['long_term_rate'])} on long-term "
        "gains (federal + state, approximate). Highest-cost lots are sold first; gains and losses within one sale are "
        "netted.\n\n"
    ]
    out.append(
        table(
            ["Account", "Ticker", "Bought", "Shares", "Cost/share", "Proceeds", "Gain", "Holding", "Sale's tax"],
            [
                [
                    esc(r["account"]),
                    esc(r["ticker"]),
                    f"{r['acquired']:%b %Y}",
                    f"{r['shares']:,.2f}",
                    usd(r["cost_per_share"], True),
                    usd(r["proceeds"]),
                    usd(r["gain"]),
                    esc(r["term"]),
                    usd(r["sale_tax"]),
                ]
                for r in tax["lots"]
            ],
            "lllrrrrlr",
            "Lots sold",
        )
    )
    if tax["waits"]:
        out.append(
            table(
                ["Ticker", "Account", "Long-term on", "Days", "Gain", "Tax saved by waiting"],
                [
                    [
                        esc(w["ticker"]),
                        esc(w["account"]),
                        f"{w['long_term_on']:%b %d, %Y}",
                        str(w["days"]),
                        usd(w["gain"]),
                        usd(w["tax_saved"]),
                    ]
                    for w in tax["waits"]
                ],
                "lllrrr",
                "Lots that turn long-term soon",
            )
        )
    if tax["harvest"]:
        out.append(
            table(
                ["Ticker", "Account", "Loss", "Est. benefit", "Similar funds"],
                [
                    [esc(h["ticker"]), esc(h["account"]), usd(h["loss"]), usd(h["benefit"]), esc(h["replacements"])]
                    for h in tax["harvest"]
                ],
                "llrrl",
                "Tax-loss harvesting candidates (mind the wash-sale rule)",
            )
        )
    return "\n".join(out)


def _goals(state: FolioState) -> str:
    from app.engines.preferences import summary as preference_summary

    wants = preference_summary(state.profile)
    goal = ins.goal_check(state)
    rules = ins.preference_rules(state)
    if not (wants or goal or rules):
        return ""
    out = [r"\subsection{Your goals and preferences}", bullets(esc(w) for w in wants)]
    if goal:
        if goal.out_of_reach:
            need = r"more than 50\% a year"
        elif goal.required_return is None:
            need = "no growth at all (savings alone get there)"
        else:
            need = pct(goal.required_return) + " a year"
        out.append(
            table(
                ["Target", "By", "Growth needed", "Plan expects", "Chance of reaching it", "Median outcome"],
                [
                    [
                        usd(goal.target_amount),
                        f"{goal.target_date:%b %Y}",
                        need,
                        pct(goal.expected_return) + " a year",
                        pct(goal.probability, 0),
                        usd(goal.median),
                    ]
                ],
                "llllll",
            )
        )
        if goal.out_of_reach or goal.probability < 0.25:
            out.append(
                note_box(
                    "Target unlikely",
                    "This target is very unlikely with this plan. Reaching it would "
                    "need more savings, more time or a smaller target.",
                    "fmwarn",
                )
            )
        out.append(r"{\footnotesize " + esc(" ".join(goal.notes)) + "}\n\n")
    if rules:
        rows = []
        for r in rules:
            status = (
                r"\textcolor{fmwarn}{relaxed}"
                if r["relaxed"]
                else r"\textcolor{fmbad}{not met}"
                if r["met"] is False
                else r"\textcolor{fmgood}{\checkmark{} met}"
            )
            rows.append([esc(r["rule"]), status, esc(r["detail"])])
        out.append(table(["Your preference", "Result", "Detail"], rows, "LlL", "How each preference was applied"))
    return "\n".join(out)


def portfolio_review_tex(state: FolioState, comp=None) -> str:
    """The recommendation, for the user. `comp` = insights.comparison(state), if already computed."""
    rec = state.recommendation
    comp = comp if comp is not None else ins.comparison(state)
    approval = next((a for a in reversed(state.approvals) if a.step == "recommendation"), None)
    status = ""
    if approval and approval.status == "rejected":
        status = note_box("Recommendation not approved", esc(approval.note), "fmbad")
    body = [status]
    body.append(r"\section{Recommendation}")
    if rec:
        body.append(rf"{{\large\bfseries {esc(rec.headline)}}}" + "\n\n" + esc(rec.summary) + "\n\n")
        if rec.tradeoffs:
            body.append(r"\textbf{Trade-offs}" + "\n" + bullets(esc(t) for t in rec.tradeoffs))
    body.append(_goals(state))
    body.append(r"\subsection{Financial health}" + "\n" + _health(state))
    body.append(r"\subsection{Trades}" + "\n" + _trades(state))
    body.append(r"\subsection{Before and after}" + "\n" + _allocation_chart(state))
    flows = ins.money_flows(state)
    if flows:
        body.append(r"\subsection{Where the money goes}" + "\n" + _flows(state))
    body.append(r"\section{How we got here}" + "\n" + _story(state))
    body.append(r"\section{Each position}" + "\n" + _positions(state))
    scan = _scan_section()
    if scan:
        body.append(r"\section{Investments considered}" + "\n" + scan)
    body.append(r"\section{Alternatives that were not recommended}" + "\n" + _alternatives(state, comp))
    body.append(r"\section{Where this could lead}" + "\n" + _projection(state, comp))
    events = ins.timeline(state)
    if events:
        body.append(
            r"\subsection{Timeline}"
            + "\n"
            + table(
                ["What", "From", "To", "Detail"],
                [[esc(e["lane"]), f"{e['start']:%b %d, %Y}", f"{e['end']:%b %d, %Y}", esc(e["label"])] for e in events],
                "llll",
            )
        )
    body.append(r"\section{Taxes}" + "\n" + _taxes(state))
    return _doc("Portfolio review", rec.headline if rec else "Review incomplete", state, "\n".join(body))


# ---------------------------------------------------------------------------
# Agent analysis
# ---------------------------------------------------------------------------

SEVERITY_COLOR = {"info": "black", "warning": "fmwarn", "critical": "fmbad"}


def _findings(state: FolioState, agent: AgentName) -> str:
    rows = [f for f in state.activity if f.agent == agent]
    if not rows:
        return ""
    items = []
    for f in rows:
        color = SEVERITY_COLOR.get(f.severity.value, "black")
        text = rf"\textcolor{{{color}}}{{\textbf{{[{f.severity.value}]}}}} \textbf{{{esc(f.title)}}}"
        if f.detail:
            text += r"\\{\small " + esc(f.detail) + "}"
        items.append(text)
    srcs = {s.name + (" (estimate)" if s.is_placeholder else ""): s.detail for f in rows for s in f.sources}
    out = r"\textbf{Activity log}" + "\n" + bullets(items)
    if srcs:
        out += (
            r"{\footnotesize\textbf{Sources:} "
            + esc("; ".join(f"{k}" + (f" ({v})" if v else "") for k, v in srcs.items()))
            + "}\n\n"
        )
    return out


def _agent(title: str, owner: str, role: str, body: str, state: FolioState, *agents: AgentName) -> str:
    logs = "".join(_findings(state, a) for a in agents)
    return (
        rf"\section{{{esc(title)}}}"
        + "\n"
        + rf"{{\small\emph{{{esc(role)}}} \hfill Owner: {esc(owner)}}}"
        + "\n\n"
        + body
        + "\n"
        + logs
    )


def agent_analysis_tex(state: FolioState) -> str:
    """Everything each agent produced for this run, in pipeline order."""
    s = state
    parts = []

    # Overview
    rounds = s.negotiation_round
    overview = [
        f"Request: {esc(s.request) or '--'}",
        f"Sanitized request passed to the agents: {esc(s.sanitized_request) or '--'}",
        f"Optimizer-Risk negotiation rounds: {rounds}",
        "Approvals: " + "; ".join(f"{esc(a.step)} {esc(a.status.replace('_', ' '))}" for a in s.approvals),
    ]
    from app.engines.preferences import summary as preference_summary

    p = s.profile
    overview.append(
        f"Profile: age {p.age}, {esc(p.risk_tolerance.value)} risk tolerance, can stomach a {pct(p.max_drawdown_tolerance, 0)} "
        f"loss, {p.investment_horizon_years}-year horizon"
    )
    overview += [esc(w) for w in preference_summary(p)]
    parts.append(r"\section*{Run overview}" + "\n" + bullets(overview))
    parts.append(
        table(
            ["Agent", "Findings", "Warnings", "Critical"],
            [
                [
                    esc(a.value.replace("_", " ").title()),
                    str(sum(f.agent == a for f in s.activity)),
                    str(sum(f.agent == a and f.severity.value == "warning" for f in s.activity)),
                    str(sum(f.agent == a and f.severity.value == "critical" for f in s.activity)),
                ]
                for a in AgentName
                if any(f.agent == a for f in s.activity)
            ],
            "lrrr",
        )
    )

    # Daily market scan
    scan = _scan_section(stocks_limit=60)
    if scan:
        parts.append(
            _agent("Daily market scan", "Taylor", "Searches every US stock and fund each day for candidates.", scan, s)
        )

    # Sanitizer
    parts.append(
        _agent(
            "Input sanitizer",
            "Max",
            "Fences the user's free text so it cannot steer the agents.",
            f"Original: {esc(s.request) or '--'}\n\nSanitized: {esc(s.sanitized_request) or '--'}\n\n",
            s,
            AgentName.SANITIZER,
        )
    )

    # Cash flow
    cf = s.cashflow
    body = ""
    if cf:
        body = table(
            ["Item", "Amount"],
            [
                ["Monthly surplus after goals", usd(cf.monthly_surplus)],
                ["Emergency fund target", usd(cf.emergency_fund_target)],
                ["Liquid cash", usd(cf.emergency_fund_current)],
                ["Emergency fund gap", usd(cf.emergency_fund_gap)],
                ["Reserved for near-term purchases", usd(cf.reserved_for_purchases)],
                ["Investable now", usd(cf.investable_now)],
            ],
            "lr",
        ) + bullets(esc(n) for n in cf.notes)
    parts.append(
        _agent(
            "Cash-flow engine",
            "Anastasia",
            "Sets aside the emergency fund and near-term purchases first.",
            body,
            s,
            AgentName.CASHFLOW,
        )
    )

    # Advisor plan
    pl = s.plan
    body = ""
    if pl:
        body = (
            rf"\textbf{{Goal:}} {esc(pl.goal_summary)}"
            + "\n\n"
            + r"\textbf{Plan}"
            + "\n"
            + r"\begin{enumerate}[leftmargin=*,itemsep=1pt]"
            + "\n"
            + "\n".join(rf"\item {esc(x)}" for x in pl.steps)
            + "\n"
            + r"\end{enumerate}"
            + "\n"
            + f"Stocks to research: {esc(', '.join(pl.tickers_to_research) or 'none')}\n\n"
            + (
                r"\textbf{Questions for you}" + "\n" + bullets(esc(q) for q in pl.questions_for_user)
                if pl.questions_for_user
                else ""
            )
        )
    parts.append(_agent("Advisor: plan", "Taylor", "Plans which analyses to run for this person.", body, s))

    # Exposure
    ex = s.exposure
    body = ""
    if ex:
        body = (
            f"Portfolio value: {usd(ex.total_value)}\n\n"
            + table(
                ["Holding", "Weight"],
                [[esc(t), pct(w)] for t, w in sorted(ex.holdings_weights.items(), key=lambda kv: -kv[1])],
                "lr",
                "Direct holdings",
            )
            + table(
                ["Company", "Look-through weight", "Via"],
                [
                    [
                        esc(u.ticker),
                        pct(u.total_weight),
                        esc(", ".join(f"{k} {v * 100:.1f}%" for k, v in u.via.items())),
                    ]
                    for u in ex.top_underlying[:15]
                ],
                r"lrL",
                "Largest companies, counting fund holdings",
            )
            + table(
                ["Sector", "Weight"],
                [[esc(k), pct(v)] for k, v in sorted(ex.sector_weights.items(), key=lambda kv: -kv[1])],
                "lr",
                "Sectors",
            )
            + table(
                ["Asset class", "Weight"],
                [[esc(ins.label(k)), pct(v)] for k, v in ex.asset_class_weights.items()],
                "lr",
                "Asset classes",
            )
            + (
                table(
                    ["Fund A", "Fund B", "Overlap"],
                    [[esc(o.fund_a), esc(o.fund_b), pct(o.overlap, 0)] for o in ex.fund_overlaps],
                    "llr",
                    "Fund overlaps",
                )
                if ex.fund_overlaps
                else ""
            )
            + (r"\textbf{Gaps:} " + esc(", ".join(ex.exposure_gaps)) + "\n\n" if ex.exposure_gaps else "")
        )
    parts.append(
        _agent(
            "Exposure analysis", "Max", "Looks inside funds to measure real exposure to companies and sectors.", body, s
        )
    )

    # Risk pre/post
    def risk_table(r) -> str:
        return (
            table(
                ["Measure", "Value"],
                [
                    ["Annual volatility", pct(r.annual_volatility)],
                    ["1-day VaR 95\\%", pct(r.var_95, 2)],
                    ["1-day CVaR 95\\%", pct(r.cvar_95, 2)],
                    ["Historical max drawdown", pct(r.max_drawdown)],
                    ["Beta", f"{r.beta:.2f}" if r.beta is not None else "--"],
                    ["Sharpe ratio", f"{r.sharpe:.2f}" if r.sharpe is not None else "--"],
                    [
                        f"Stress test ({esc(r.stress_test.scenario)})",
                        f"{pct(r.stress_test.portfolio_loss)} ({usd(r.stress_test.portfolio_loss_dollars)})",
                    ],
                    ["Suitability", "passed" if r.suitability.passed else "failed"],
                ],
                "lr",
            )
            + bullets(esc(i) for i in r.suitability.issues)
            + (
                "Position caps: " + esc(", ".join(f"{t} {v * 100:.0f}%" for t, v in r.position_caps.items())) + "\n\n"
                if r.position_caps
                else ""
            )
            + (
                note_box(
                    f"Veto ({esc(r.veto.kind)})",
                    esc(r.veto.reason) + bullets(esc(c) for c in r.veto.required_changes),
                    "fmbad",
                )
                if r.veto
                else ""
            )
        )

    body = (r"\subsection*{Current holdings}" + "\n" + risk_table(s.risk_pre) if s.risk_pre else "") + (
        r"\subsection*{Final proposal}" + "\n" + risk_table(s.risk_post) if s.risk_post else ""
    )
    parts.append(
        _agent("Risk agent", "Max", "Measures risk before and after, and can veto a proposal.", body, s, AgentName.RISK)
    )

    # Vehicle scout
    vs = s.vehicle_shortlist
    body = r"\emph{No shortlist was produced.}" + "\n\n"
    if vs:
        body = (
            (r"\textbf{Gaps:} " + esc(", ".join(ins.label(g) for g in vs.gaps)) + "\n\n" if vs.gaps else "")
            + table(
                ["Ticker", "Name", "Class", "Fee", "Fills gap", "Why"],
                [
                    [
                        esc(c.ticker),
                        esc(c.name),
                        esc(ins.label(c.asset_class)),
                        pct(c.expense_ratio, 2) if c.expense_ratio is not None else "--",
                        esc(ins.label(c.fills_gap) if c.fills_gap else ""),
                        esc(c.rationale),
                    ]
                    for c in vs.candidates
                ],
                r"l>{\raggedright\arraybackslash}p{3.4cm}>{\raggedright\arraybackslash}p{2.2cm}r>{\raggedright\arraybackslash}p{2cm}L",
                "Shortlisted funds",
            )
            + _views(vs.views)
        )
    parts.append(
        _agent(
            "Vehicle Scout",
            "Lakshmi",
            "Shortlists low-cost funds that fill exposure gaps.",
            body,
            s,
            AgentName.VEHICLE_SCOUT,
        )
    )

    # Equity analyst
    body = ""
    for r in s.equity_reports:
        body += rf"\subsection*{{{esc(r.ticker)}: {esc(r.company_name)}}}" + "\n" + esc(r.summary) + "\n\n"
        q = r.quality
        body += f"Quality: Piotroski F {q.piotroski_f if q.piotroski_f is not None else '--'}/9, Altman Z {q.altman_z if q.altman_z is not None else '--'}, ROIC {pct(q.roic) if q.roic is not None else '--'}.\n\n"
        if r.valuation:
            v = r.valuation
            body += (
                f"DCF per share: bear {usd(v.bear_value, True)}, base {usd(v.base_value, True)}, bull {usd(v.bull_value, True)} "
                f"vs price {usd(v.current_price, True)}"
                + (
                    f"; reverse DCF implies {pct(v.reverse_dcf_implied_growth)} growth"
                    if v.reverse_dcf_implied_growth is not None
                    else ""
                )
                + ".\n\n"
            )
            if v.assumptions:
                body += (
                    r"{\small Assumptions: "
                    + esc(", ".join(f"{k} {val:.3g}" for k, val in v.assumptions.items()))
                    + "}\n\n"
                )
        if r.analyst_signals:
            a = r.analyst_signals
            body += f"Analysts: {esc(a.consensus or '--')}, mean target {usd(a.target_price_mean, True) if a.target_price_mean else '--'}, {a.num_analysts or '--'} analysts.\n\n"
        if r.risk_factors:
            body += (
                r"\textbf{Risk factors}"
                + "\n"
                + bullets(rf"\textbf{{{esc(f.title)}}}: {esc(f.summary)}" for f in r.risk_factors)
            )
        body += _views(r.views)
    parts.append(
        _agent(
            "Equity Analyst",
            "Nishitha",
            "Researches individual stocks: quality, valuation, risks and views.",
            body or r"\emph{No stocks were researched.}" + "\n\n",
            s,
            AgentName.EQUITY_ANALYST,
        )
    )

    # Optimizer
    p = s.proposal
    body = ""
    if p:
        body = (
            f"Round {p.round}, objective: {esc(p.objective)}. Expected return above cash {pct(p.expected_return, 2)}, "
            f"volatility {pct(p.expected_volatility)}, turnover {pct(p.turnover, 0)}, estimated tax {usd(p.total_tax_cost)}.\n\n"
            + f"Binding constraints: {esc(', '.join(p.binding_constraints) or 'none')}. Relaxed: {esc(', '.join(p.relaxed_constraints) or 'none')}.\n\n"
            + _trades(s)
            + table(
                ["Ticker", "Target weight"],
                [[esc(t), pct(w)] for t, w in sorted(p.target_weights.items(), key=lambda kv: -kv[1])],
                "lr",
                "Target weights",
            )
            + r"\textbf{Optimizer notes}"
            + "\n"
            + bullets(esc(n) for n in p.notes)
        )
    parts.append(
        _agent(
            "Portfolio Optimizer",
            "Anastasia",
            "Black-Litterman returns and a cvxpy optimizer that proposes the trades.",
            body,
            s,
            AgentName.OPTIMIZER,
        )
    )

    # Constraint checker
    cc = s.constraint_check
    body = ""
    if cc:
        body = (
            rf"Result: \textbf{{{'passed' if cc.passed else 'FAILED'}}}"
            + "\n\n"
            + table(
                ["Constraint", "Met", "Binding", "Relaxed", "Detail"],
                [
                    [
                        esc(x.constraint_id),
                        "yes" if x.met else r"\textcolor{fmbad}{no}",
                        "yes" if x.binding else "",
                        "yes" if x.relaxed else "",
                        esc(x.detail),
                    ]
                    for x in cc.statuses
                ],
                r"llllL",
            )
        )
    parts.append(
        _agent(
            "Constraint checker",
            "Taylor",
            "Recomputes every rule independently of the optimizer.",
            body,
            s,
            AgentName.CONSTRAINT_CHECKER,
        )
    )

    # Advisor explanation
    rec = s.recommendation
    body = ""
    if rec:
        body = (
            rf"\textbf{{{esc(rec.headline)}}}"
            + "\n\n"
            + esc(rec.summary)
            + "\n\n"
            + (r"\textbf{Trade-offs}" + "\n" + bullets(esc(t) for t in rec.tradeoffs) if rec.tradeoffs else "")
            + "".join(
                rf"\textbf{{{esc(x.ticker)} ({esc(x.action.value)})}}: {esc(x.rationale)}" + "\n\n"
                for x in rec.securities
            )
        )
    parts.append(
        _agent(
            "Advisor: explanation",
            "Taylor",
            "Writes the plain-English explanation; every number comes from code.",
            body,
            s,
            AgentName.ADVISOR,
        )
    )

    # Verifier
    v = s.verification
    body = ""
    if v:
        color = {"supported": "fmgood", "unsupported": "fmwarn", "contradicted": "fmbad"}
        body = (
            rf"Result: \textbf{{{'passed' if v.passed else 'FAILED'}}} ({sum(c.status == 'supported' for c in v.checks)}/{len(v.checks)} supported)"
            + "\n\n"
            + table(
                ["Status", "Claim", "Evidence"],
                [[rf"\textcolor{{{color[c.status]}}}{{{c.status}}}", esc(c.claim), esc(c.evidence)] for c in v.checks],
                r"lLL",
            )
        )
    parts.append(
        _agent(
            "Fact-checking verifier",
            "Taylor",
            "Traces every figure in the explanation back to the agents' numbers.",
            body,
            s,
            AgentName.VERIFIER,
        )
    )

    # Human approvals
    body = table(
        ["Step", "Status", "Note"],
        [[esc(a.step), esc(a.status.replace("_", " ")), esc(a.note)] for a in s.approvals],
        r"llL",
    )
    parts.append(
        _agent(
            "Human approvals",
            "Taylor",
            "The user's decisions; FolioMind never places trades.",
            body,
            s,
            AgentName.HUMAN,
        )
    )

    return _doc("Agent analysis", "What each agent found for this review", s, "\n".join(parts))


def _views(views) -> str:
    if not views:
        return ""
    return table(
        ["View", "Kind", "Long", "Short", "Excess return", "Confidence", "Rationale"],
        [
            [
                esc(v.id),
                esc(v.kind),
                esc(", ".join(v.long)),
                esc(", ".join(v.short)),
                pct(v.expected_return, 1),
                pct(v.confidence, 0),
                esc(v.rationale),
            ]
            for v in views
        ],
        r"lll>{\raggedright\arraybackslash}p{1.6cm}rrL",
        "Views passed to Black-Litterman",
    )


# ---------------------------------------------------------------------------
# Compiling
# ---------------------------------------------------------------------------


class LatexUnavailable(RuntimeError):
    """No LaTeX engine is installed (or it failed); offer the .tex instead."""


def find_engine() -> list[str] | None:
    """Command prefix for the first available engine."""
    custom = os.getenv("FOLIOMIND_LATEX", "").strip()
    if custom:
        return custom.split()
    local = Path.home() / ".local" / "bin" / "tectonic"
    tectonic = shutil.which("tectonic") or (str(local) if local.exists() else None)
    if tectonic:
        return [tectonic, "-X", "compile", "--keep-logs"]
    for name in ("xelatex", "pdflatex"):
        path = shutil.which(name)
        if path:
            return [path, "-interaction=nonstopmode", "-halt-on-error"]
    return None


def compile_pdf(tex: str, timeout: int = 240) -> bytes:
    """Compile LaTeX source to PDF bytes. Raises LatexUnavailable with the log tail on failure."""
    return compile_with_log(tex, timeout)[0]


def overfull_boxes(log: str, tolerance_pt: float = 2.0) -> list[float]:
    """Widths (pt) of every 'Overfull hbox' wider than `tolerance_pt`: content running into the margin."""
    return [float(w) for w in re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide\)", log) if float(w) > tolerance_pt]


def compile_with_log(tex: str, timeout: int = 240) -> tuple[bytes, str]:
    """Compile LaTeX source; return (PDF bytes, LaTeX log)."""
    engine = find_engine()
    if engine is None:
        raise LatexUnavailable("No LaTeX engine found (install Tectonic, or set FOLIOMIND_LATEX).")
    with tempfile.TemporaryDirectory(prefix="foliomind-tex-") as tmp:
        src = Path(tmp) / "report.tex"
        src.write_text(tex, encoding="utf-8")
        runs = 1 if "tectonic" in engine[0] else 2  # longtable needs two passes with classic engines
        for _ in range(runs):
            try:
                proc = subprocess.run([*engine, src.name], cwd=tmp, capture_output=True, text=True, timeout=timeout)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise LatexUnavailable(f"LaTeX engine failed to run: {exc}") from exc
        pdf = Path(tmp) / "report.pdf"
        if proc.returncode != 0 or not pdf.exists():
            log = (proc.stdout or "") + (proc.stderr or "")
            raise LatexUnavailable("LaTeX compile failed:\n" + log[-2000:])
        logfile = Path(tmp) / "report.log"
        log = logfile.read_text(errors="replace") if logfile.exists() else (proc.stdout or "")
        return pdf.read_bytes(), log
