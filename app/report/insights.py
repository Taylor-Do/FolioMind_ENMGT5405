"""Data behind the recommendation dashboard. Owner: Taylor Do (Nov 21).

Everything the dashboard draws comes from here: plain code, no LLM, no Streamlit, so every number can be tested.
Nothing is fetched or invented: the functions only reshape what the graph already computed (state, the cached
optimizer run, the eval baselines) or recompute it with the same tools the agents use.

    health(state)                 financial health metrics, before -> after the trades
    cash_today(state)             liquid cash -> emergency fund -> purchases -> investable now (waterfall)
    monthly_budget(state)         monthly income -> expenses -> savings (waterfall)
    allocation(state)             per ticker / asset class / account, before and after
    stress_by_holding(state)      2022-style loss per holding, before and after
    constraint_gauges(state)      each constraint's recomputed value against its limit
    risk_story(state)             Risk agent caps, vetoes and the negotiation outcome
    money_flows(state)            which sales pay for which purchases (Sankey links)
    comparison(state)             baselines + every curated alternative, scored on ONE set of inputs, with the
                                  reason each alternative was not chosen, and the best-possible frontier
    force_include(state, t, w)    re-solve the optimizer with `t` forced to at least `w` of the portfolio
    projection(state, options)    simulated range of portfolio values over the horizon (illustrative)
    timeline(state)               dated plan: trades, emergency fund, planned purchases, staged buys
    tax_detail(state)             lots sold per sale, long-term waits, harvesting candidates

Two yardsticks for expected return (see `comparison`): the market-implied prior (neutral, the default) and the
posterior with the research agents' views. The headline uses the optimizer's own, narrower universe, so its
expected return can differ from the comparison chart; volatility is the same.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import date

import numpy as np
import pandas as pd

from app.config import load_config
from app.engines.cashflow import analyze_cashflow
from app.engines.tax import harvest_candidates, is_taxable, long_term_waits, plan_sale, tax_rates
from app.schemas import ConstraintKind, FolioState, TradeAction
from app.tools.market_inputs import CASH, as_of_date

# ---------------------------------------------------------------------------
# Instrument metadata (config/universe.yaml)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Instrument:
    ticker: str
    name: str
    asset_class: str
    kind: str  # etf | mutual_fund | stock
    expense_ratio: float | None
    exposure: str  # comparison bucket: comparison_exposure if set, else the asset class
    scan_note: str | None = None  # why today's market scan picked it
    sector: str | None = None


def instruments() -> dict[str, Instrument]:
    """Every instrument FolioMind can consider: the curated list plus today's market scan."""
    universe = load_config("universe")
    if _memo.get("universe") is not universe:  # rebuild only when the universe (today's scan) changes
        _memo.update(universe=universe, index=_instrument_index(universe))
    return _memo["index"]


_memo: dict = {}


def _instrument_index(universe: dict) -> dict[str, Instrument]:
    out = {}
    for ac, body in universe.get("asset_classes", {}).items():
        for i in body.get("instruments", []):
            out[i["ticker"]] = Instrument(
                ticker=i["ticker"],
                name=i.get("name", i["ticker"]),
                asset_class=ac,
                kind=i.get("type", "etf"),
                expense_ratio=i.get("expense_ratio", 0.0 if i.get("type") == "stock" else None),
                exposure=i.get("comparison_exposure", ac),
                scan_note=i.get("why"),
                sector=i.get("sector"),
            )
    return out


def asset_class(ticker: str) -> str:
    if ticker == CASH:
        return "cash"
    info = instruments().get(ticker)
    return info.asset_class if info else "other"


def label(asset_class_name: str) -> str:
    return asset_class_name.replace("_", " ").capitalize()


def weighted_expense_ratio(weights: dict[str, float]) -> float | None:
    """Annual fund fees as a share of the portfolio. Cash and single stocks cost 0; unknown funds are skipped."""
    total, covered = 0.0, 0.0
    for t, w in weights.items():
        if t == CASH:
            covered += w
            continue
        er = instruments().get(t).expense_ratio if t in instruments() else None
        if er is not None:
            total += w * er
            covered += w
    return total / covered if covered > 0 else None


# ---------------------------------------------------------------------------
# The optimizer run behind the proposal (current and target weights on the same base V)
# ---------------------------------------------------------------------------


def _run(state: FolioState):
    from app.agents.optimizer import solved_run

    return solved_run(state)


def portfolio_value(state: FolioState) -> float:
    run = _run(state)
    if run is not None:
        return float(sum(v for a in run.problem.accounts for v in a.holdings.values()))
    return state.exposure.total_value if state.exposure else 0.0


def current_weights(state: FolioState) -> dict[str, float]:
    run = _run(state)
    if run is not None:
        from app.agents.optimizer import current_weights as cw

        return cw(run.problem)
    return dict(state.exposure.holdings_weights) if state.exposure else {}


def target_weights(state: FolioState) -> dict[str, float]:
    return dict(state.proposal.target_weights) if state.proposal else current_weights(state)


def lookthrough(weights: dict[str, float], fund_holdings: dict[str, dict[str, float]]) -> dict[str, float]:
    """Company -> share of the portfolio, counting what sits inside funds."""
    out: dict[str, float] = {}
    for t, w in weights.items():
        if t == CASH or w <= 0:
            continue
        if t in fund_holdings:
            for company, share in fund_holdings[t].items():
                out[company] = out.get(company, 0.0) + w * share
        elif instruments().get(t, None) is None or instruments()[t].kind == "stock":
            out[t] = out.get(t, 0.0) + w
    return out


def _fund_holdings(state: FolioState) -> dict[str, dict[str, float]]:
    run = _run(state)
    return run.inputs.fund_holdings if run is not None else {}


def single_stock_share(weights: dict[str, float]) -> float:
    def is_stock(t: str) -> bool:
        return t not in instruments() or instruments()[t].kind == "stock"

    return sum(w for t, w in weights.items() if t != CASH and is_stock(t))


def effective_holdings(weights: dict[str, float]) -> float | None:
    """1 / sum(w^2) over invested positions: '4.0' means as diversified as four equal positions."""
    w = np.array([v for t, v in weights.items() if t != CASH and v > 0])
    if w.sum() <= 0:
        return None
    w = w / w.sum()
    return float(1 / (w**2).sum())


# ---------------------------------------------------------------------------
# Financial health
# ---------------------------------------------------------------------------


@dataclass
class Metric:
    key: str
    label: str
    unit: str  # usd | pct | pct2 (two decimals) | months | ratio | count
    after: float | None
    before: float | None = None
    good: str | None = None  # "higher" | "lower": which direction is better (for the delta colour)
    target: float | None = None
    help: str = ""


def health(state: FolioState) -> list[Metric]:
    p, cf = state.profile, state.cashflow
    before_w, after_w = current_weights(state), target_weights(state)
    funds = _fund_holdings(state)
    out: list[Metric] = []
    if cf:
        months_target = cf.emergency_fund_target / p.monthly_expenses if p.monthly_expenses else None
        in_fund = min(cf.emergency_fund_current, cf.emergency_fund_target)
        out.append(
            Metric(
                "ef_months",
                "Emergency fund",
                "months",
                in_fund / p.monthly_expenses,
                target=months_target,
                good="higher",
                help=f"${in_fund:,.0f} of the ${cf.emergency_fund_target:,.0f} target"
                + (f" (${cf.emergency_fund_gap:,.0f} short)" if cf.emergency_fund_gap > 0 else " (fully funded)")
                + ". The trades never touch it.",
            )
        )
        out.append(Metric("surplus", "Monthly surplus", "usd", cf.monthly_surplus, good="higher"))
        out.append(
            Metric(
                "investable",
                "Investable today",
                "usd",
                cf.investable_now,
                help="Cash that can be invested without touching the emergency fund or planned purchases.",
            )
        )
    if p.annual_income > 0:
        out.append(
            Metric(
                "savings_rate",
                "Savings rate",
                "pct",
                p.monthly_savings * 12 / p.annual_income,
                good="higher",
                help="Monthly savings x 12 / gross income.",
            )
        )
    out.append(Metric("value", "Portfolio analysed", "usd", portfolio_value(state)))
    if state.risk_pre or state.risk_post:
        out.append(
            Metric(
                "vol",
                "Annual volatility",
                "pct",
                state.risk_post.annual_volatility if state.risk_post else None,
                state.risk_pre.annual_volatility if state.risk_pre else None,
                good="lower",
                help="How much the portfolio's value typically swings in a year.",
            )
        )
        pre = state.risk_pre.stress_test.portfolio_loss_dollars if state.risk_pre else None
        post = state.risk_post.stress_test.portfolio_loss_dollars if state.risk_post else None
        out.append(
            Metric(
                "stress",
                "2022-style loss",
                "usd",
                post,
                pre,
                good="lower",
                help="Estimated loss if markets fell like Jan-Oct 2022.",
            )
        )
        if p.monthly_expenses:
            out.append(
                Metric(
                    "stress_months",
                    "Loss in months of expenses",
                    "months",
                    post / p.monthly_expenses if post is not None else None,
                    pre / p.monthly_expenses if pre is not None else None,
                    good="lower",
                )
            )
    lt_before, lt_after = lookthrough(before_w, funds), lookthrough(after_w, funds)
    if lt_before or lt_after:
        top_b = max(lt_before.items(), key=lambda kv: kv[1], default=(None, None))
        top_a = max(lt_after.items(), key=lambda kv: kv[1], default=(None, None))
        out.append(
            Metric(
                "concentration",
                "Largest single company",
                "pct",
                top_a[1],
                top_b[1],
                good="lower",
                help=f"Counting what sits inside funds. Before: {top_b[0] or 'none'}; after: {top_a[0] or 'none'}.",
            )
        )
    out.append(
        Metric(
            "single_stocks",
            "In single stocks",
            "pct",
            single_stock_share(after_w),
            single_stock_share(before_w),
            good="lower",
            help="Share of the portfolio held in individual companies rather than funds.",
        )
    )
    fee_b, fee_a = weighted_expense_ratio(before_w), weighted_expense_ratio(after_w)
    if fee_a is not None or fee_b is not None:
        out.append(
            Metric(
                "fees",
                "Fund fees per year",
                "pct2",
                fee_a,
                fee_b,
                good="lower",
                help="Weighted expense ratio from config/universe.yaml (indicative fees).",
            )
        )
    out.append(Metric("cash", "Cash share", "pct", after_w.get(CASH, 0.0), before_w.get(CASH, 0.0)))
    if state.proposal:
        out.append(Metric("tax", "Estimated tax", "usd", state.proposal.total_tax_cost, good="lower"))
        out.append(
            Metric(
                "turnover",
                "Turnover",
                "pct",
                state.proposal.turnover,
                good="lower",
                help="Dollars traded / portfolio value.",
            )
        )
    return out


# ---------------------------------------------------------------------------
# Cash flow waterfalls
# ---------------------------------------------------------------------------


@dataclass
class Step:
    label: str
    amount: float
    kind: str  # "absolute" (a starting or ending total) | "relative" (a change)


def cash_today(state: FolioState) -> list[Step]:
    """Liquid cash -> emergency fund -> planned purchases -> investable now."""
    cf = state.cashflow
    if cf is None:
        return []
    detail = analyze_cashflow(state, as_of_date())
    steps = [Step("Cash in bank and brokerage", detail.liquid_cash, "absolute")]
    to_fund = min(detail.liquid_cash, cf.emergency_fund_target)
    if to_fund:
        steps.append(Step("Kept as emergency fund", -to_fund, "relative"))
    for b in detail.near_term:
        if b.funded >= 1:
            steps.append(Step(f"Set aside: {b.purchase.name}", -b.funded, "relative"))
    if detail.retirement_cash >= 1:
        steps.append(Step("Cash inside retirement accounts", detail.retirement_cash, "relative"))
    steps.append(Step("Investable now", cf.investable_now, "absolute"))
    return steps


def monthly_budget(state: FolioState) -> list[Step]:
    p = state.profile
    gross = p.annual_income / 12
    other = gross - p.monthly_expenses - p.monthly_savings
    steps = [Step("Gross income", gross, "absolute"), Step("Essential expenses", -p.monthly_expenses, "relative")]
    if other > 0:
        steps.append(Step("Taxes and other spending", -other, "relative"))
    steps.append(Step("Saved each month", p.monthly_savings, "absolute"))
    return steps


# ---------------------------------------------------------------------------
# Allocation and stress, before and after
# ---------------------------------------------------------------------------


def allocation(state: FolioState) -> pd.DataFrame:
    """One row per (account, ticker): dollars and whole-portfolio weight, before and after the trades."""
    run = _run(state)
    V = portfolio_value(state) or 1.0
    rows = []
    if run is not None:
        targets = run.result.account_targets if run.result.status == "optimal" else {}
        for a in run.problem.accounts:
            after = targets.get(a.id, a.holdings)
            for t in sorted(set(a.holdings) | set(after)):
                b, f = a.holdings.get(t, 0.0), after.get(t, 0.0)
                if b < 0.5 and f < 0.5:
                    continue
                rows.append({"account": a.id, "ticker": t, "before": b, "after": f})
    else:
        for t, w in target_weights(state).items():
            rows.append(
                {"account": "portfolio", "ticker": t, "before": current_weights(state).get(t, 0.0) * V, "after": w * V}
            )
    df = pd.DataFrame(rows, columns=["account", "ticker", "before", "after"])
    df["asset_class"] = df["ticker"].map(lambda t: label(asset_class(t)))
    df["before_weight"] = df["before"] / V
    df["after_weight"] = df["after"] / V
    df["change"] = df["after"] - df["before"]
    return df


def stress_by_holding(state: FolioState) -> pd.DataFrame:
    """Dollar loss per holding in the 2022-style scenario, before and after (rates from the Risk agent)."""
    V = portfolio_value(state)
    rates = {}
    for r in (state.risk_pre, state.risk_post):
        if r:
            rates.update(r.stress_test.per_ticker_loss)
    before, after = current_weights(state), target_weights(state)
    rows = []
    for t in sorted(set(before) | set(after)):
        if t == CASH or t not in rates:
            continue
        rows.append(
            {
                "ticker": t,
                "loss_rate": rates[t],
                "before": before.get(t, 0.0) * V * rates[t],
                "after": after.get(t, 0.0) * V * rates[t],
            }
        )
    return pd.DataFrame(rows, columns=["ticker", "loss_rate", "before", "after"])


# ---------------------------------------------------------------------------
# Constraints, Risk agent, fact-check
# ---------------------------------------------------------------------------

UNITS = {
    ConstraintKind.EMERGENCY_FUND: "usd",
    ConstraintKind.PLANNED_PURCHASE: "usd",
    ConstraintKind.MAX_DRAWDOWN: "pct",
    ConstraintKind.MAX_POSITION_WEIGHT: "pct",
    ConstraintKind.MAX_SECTOR_WEIGHT: "pct",
    ConstraintKind.MAX_TURNOVER: "pct",
    ConstraintKind.MAX_TAX_COST: "usd",
    ConstraintKind.MIN_CASH: "usd",
    ConstraintKind.MIN_SECTOR_WEIGHT: "pct",
    ConstraintKind.MIN_EXPECTED_RETURN: "pct",
}


def constraint_gauges(state: FolioState) -> list[dict]:
    """Each constraint: the checker's recomputed value vs its limit, and its status."""
    from app.guardrails.constraint_checker import CHECKS, build_context

    ctx = build_context(state)
    statuses = {s.constraint_id: s for s in (state.constraint_check.statuses if state.constraint_check else [])}
    rows = []
    for c in state.constraints:
        outcome = CHECKS[c.kind](c, ctx) if ctx is not None else None
        s = statuses.get(c.id)
        unit = UNITS.get(c.kind, "")
        value, limit = (outcome.value if outcome else None), c.value
        if c.kind in (ConstraintKind.EMERGENCY_FUND, ConstraintKind.PLANNED_PURCHASE) and ctx is not None:
            from app.guardrails.constraint_checker import _liquid_cash_after

            before, _ = _liquid_cash_after(ctx)
            reserve = ctx.cashflow.emergency_fund_target
            if c.kind == ConstraintKind.PLANNED_PURCHASE:
                reserve += ctx.cashflow.reserved_for_purchases
            limit = min(reserve, before)
        lower_is_better = c.kind not in (
            ConstraintKind.EMERGENCY_FUND,
            ConstraintKind.PLANNED_PURCHASE,
            ConstraintKind.MIN_CASH,
            ConstraintKind.MIN_SECTOR_WEIGHT,
            ConstraintKind.MIN_EXPECTED_RETURN,
        )
        rows.append(
            {
                "id": c.id,
                "rule": c.description,
                "owner": {"user": "You", "default": "Default", "risk": "Risk agent"}.get(c.source, c.source),
                "hard": c.hard,
                "unit": unit,
                "value": value,
                "limit": limit,
                "kind": "cap" if lower_is_better else "floor",
                "met": s.met if s else (outcome.met if outcome else None),
                "binding": bool(s and s.binding),
                "relaxed": bool(s and s.relaxed),
                "detail": outcome.detail if outcome else "",
            }
        )
    return rows


def risk_story(state: FolioState) -> dict:
    caps = dict(state.risk_pre.position_caps) if state.risk_pre else {}
    vetoes = [c for c in state.constraints if c.source == "risk" and c.id.startswith("veto-")]
    standing = state.risk_post.veto if state.risk_post else None
    pre_issues = state.risk_pre.suitability.issues if state.risk_pre else []
    return {
        "caps": caps,
        "pre_issues": pre_issues,
        "vetoes": [{"round": c.id.split("-")[1].lstrip("r"), "rule": c.description} for c in vetoes],
        "rounds": state.negotiation_round,
        "standing": standing.model_dump() if standing else None,
        "approved": state.risk_post is not None and standing is None,
    }


def verification_counts(state: FolioState) -> dict[str, int]:
    out = {"supported": 0, "unsupported": 0, "contradicted": 0}
    for c in state.verification.checks if state.verification else []:
        out[c.status] += 1
    return out


# ---------------------------------------------------------------------------
# Money flows
# ---------------------------------------------------------------------------


def money_flows(state: FolioState) -> list[dict]:
    """Links {source, target, dollars}: sales -> purchases (from sizing), cash -> purchases, leftover sales -> cash."""
    if not state.proposal or not state.proposal.trades:
        return []
    links: dict[tuple[str, str], float] = {}
    funded_from: dict[str, float] = {}
    secs = {s.ticker: s for s in state.recommendation.securities} if state.recommendation else {}
    buys = [t for t in state.proposal.trades if t.action == TradeAction.BUY]
    sells = [t for t in state.proposal.trades if t.action == TradeAction.SELL]
    for b in buys:
        sec = secs.get(b.ticker)
        funding = sec.sizing.funding if sec else []
        covered = 0.0
        for f in funding:
            if f.account_id not in (None, b.account_id):
                continue
            src = (
                f"Sell {f.source[5:]}"
                if f.source.startswith("sell:")
                else ("Cash on hand" if f.source == "cash" else "Monthly savings")
            )
            amount = min(f.dollars, b.dollars - covered)
            if amount <= 0:
                continue
            links[(src, f"Buy {b.ticker}")] = links.get((src, f"Buy {b.ticker}"), 0.0) + amount
            covered += amount
            if f.source.startswith("sell:"):
                funded_from[f.source[5:]] = funded_from.get(f.source[5:], 0.0) + amount
        if b.dollars - covered >= 1:
            key = ("Cash on hand", f"Buy {b.ticker}")
            links[key] = links.get(key, 0.0) + b.dollars - covered
    sold: dict[str, float] = {}
    for s in sells:
        sold[s.ticker] = sold.get(s.ticker, 0.0) + s.dollars
    for t, total in sold.items():
        left = total - funded_from.get(t, 0.0)
        if left >= 1:
            links[(f"Sell {t}", "Kept as cash")] = links.get((f"Sell {t}", "Kept as cash"), 0.0) + left
    return [{"source": s, "target": t, "dollars": round(v, 2)} for (s, t), v in links.items() if v >= 1]


# ---------------------------------------------------------------------------
# Comparison: baselines, alternatives not chosen, frontier
# ---------------------------------------------------------------------------


@dataclass
class Option:
    name: str
    label: str
    return_prior: float
    return_views: float
    volatility: float
    cvar: float | None
    tax: float
    turnover: float
    violated: list[str]
    weights: dict[str, float]
    notes: list[str]


@dataclass
class Alternative:
    ticker: str
    name: str
    asset_class: str
    kind: str
    expense_ratio: float | None
    return_prior: float
    return_views: float
    volatility: float
    correlation: float | None  # with the proposed portfolio
    status: str  # "recommended" | "held, sold" | "not chosen"
    weight_after: float  # in the proposal
    weight_if_allowed: float | None  # optimizer's weight when it may choose from every curated fund
    reason: str
    scan_note: str | None = None


@dataclass
class Comparison:
    options: list[Option]
    alternatives: list[Alternative]
    frontier_prior: list[tuple[float, float]]
    frontier_views: list[tuple[float, float]]
    notes: list[str] = field(default_factory=list)

    def option(self, name: str) -> Option | None:
        return next((o for o in self.options if o.name == name), None)


def _frontier(mu: np.ndarray, cov: np.ndarray, points: int = 25) -> list[tuple[float, float]]:
    """Long-only, fully invested minimum-variance frontier (cash included as a zero-risk asset)."""
    import cvxpy as cp

    n = len(mu)
    lo, hi = max(0.0, float(mu.min())), float(mu.max())
    out = []
    w = cp.Variable(n, nonneg=True)
    target = cp.Parameter()
    prob = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(cov))), [cp.sum(w) == 1, mu @ w >= target])
    for r in np.linspace(lo, hi, points):
        target.value = float(r)
        try:
            prob.solve(solver=cp.CLARABEL)
        except Exception:  # noqa: BLE001 - a failed point is skipped, never invented
            continue
        if w.value is not None and prob.status == "optimal":
            x = np.clip(w.value, 0, None)
            out.append((float(np.sqrt(max(0.0, x @ cov @ x))), float(mu @ x)))
    return out


def _caps(state: FolioState) -> dict[str, tuple[float, str]]:
    """ticker -> (tightest cap, who set it), from the user's rules and the Risk agent."""
    out: dict[str, tuple[float, str]] = {}
    for t, v in (state.risk_pre.position_caps if state.risk_pre else {}).items():
        out[t.upper()] = (v, "the Risk agent")
    for c in state.constraints:
        if c.kind == ConstraintKind.MAX_POSITION_WEIGHT and c.ticker and c.value is not None:
            who = "your rule" if c.source == "user" else "the Risk agent"
            t = c.ticker.upper()
            if t not in out or c.value < out[t][0]:
                out[t] = (c.value, who)
    return out


def _reason(
    t: str,
    info: Instrument,
    status: str,
    excluded: set[str],
    chosen: dict[str, float],
    caps: dict[str, tuple[float, str]],
    if_allowed: float | None,
) -> str:
    """Why an alternative is (or is not) in the proposal. Every branch states a computed fact."""
    if status == "recommended":
        return f"In the proposal at {chosen[t]:.1%} of your portfolio."
    if t in excluded:
        return "Excluded by your own rule."
    cap = caps.get(t)
    if info.kind == "stock":
        if cap is not None:
            return f"A single company, capped at {cap[0]:.0%} by {cap[1]}; funds spread the same risk more widely."
        return "A single company: adds company-specific risk that funds spread out."
    if status == "held, sold":
        return "You hold it; the optimizer sold it to make room for the funds in the proposal."
    same = [
        c
        for c in chosen
        if c != t and c in instruments() and instruments()[c].exposure == info.exposure and chosen[c] > 0
    ]
    if same:
        other = instruments()[same[0]]
        fee = ""
        if info.expense_ratio is not None and other.expense_ratio is not None:
            if info.expense_ratio > other.expense_ratio:
                fee = f", and costs {info.expense_ratio:.2%}/yr vs {other.expense_ratio:.2%}"
            elif info.expense_ratio == other.expense_ratio:
                fee = " at the same fee"
            else:
                fee = (
                    f"; it costs less ({info.expense_ratio:.2%}/yr vs {other.expense_ratio:.2%}), but switching "
                    f"means selling {other.ticker}"
                )
        return f"Same exposure as {other.ticker}, already in the proposal{fee}."
    if info.asset_class == "target_date" and len([c for c in chosen if c != CASH]) > 1:
        return "An all-in-one fund: it would duplicate the stock and bond funds already in the proposal."
    if if_allowed is not None and if_allowed >= 0.005:
        return (
            "Not on the short list the optimizer searched (your holdings and the research picks). Allowed to "
            f"choose from every fund, it would hold {if_allowed:.0%}: test it below."
        )
    if if_allowed is not None:
        return "Even when allowed to choose from every fund, the optimizer gives it 0% under your objective and limits."
    return "Not on the short list the optimizer searched."


def comparison(state: FolioState) -> Comparison | None:
    """Every baseline and every curated alternative on one shared set of market inputs."""
    if state.proposal is None or state.proposal.objective == "none":
        return None
    from app.agents.optimizer import excluded_tickers
    from eval.baselines import compare_with_context

    extra = tuple(t for t in instruments() if t not in excluded_tickers(state.constraints))
    ctx, results = compare_with_context(state, extra_tickers=extra)
    options = [
        Option(
            name=r.name,
            label=r.label,
            return_prior=r.expected_return_prior,
            return_views=r.expected_return_views,
            volatility=r.volatility,
            cvar=r.cvar_95,
            tax=r.est_tax,
            turnover=r.turnover,
            violated=list(r.violated),
            weights=dict(r.weights),
            notes=list(r.notes),
        )
        for r in results
    ]
    tickers = list(ctx.inputs.tickers)
    cov = ctx.inputs.cov.reindex(index=tickers, columns=tickers).to_numpy()
    prior = ctx.prior.reindex(tickers).fillna(0.0).to_numpy()
    post = ctx.posterior.reindex(tickers).fillna(0.0).to_numpy()
    chosen = {t: w for t, w in state.proposal.target_weights.items() if w > 5e-5}
    wp = np.array([chosen.get(t, 0.0) for t in tickers])
    var_p = float(wp @ cov @ wp)
    vol_p = math.sqrt(max(var_p, 0.0))
    held = set(current_weights(state))
    excluded = excluded_tickers(state.constraints)
    caps = _caps(state)
    wide = _widened(state, [t for t in tickers if t not in excluded])
    if_allowed = wide[1].weights if wide is not None and wide[1].status == "optimal" else None

    alts = []
    for i, t in enumerate(tickers):
        info = instruments().get(t) or Instrument(t, t, asset_class(t), "stock", 0.0, asset_class(t))
        vol_i = math.sqrt(max(cov[i, i], 0.0))
        cov_ip = float(cov[i] @ wp)
        corr = cov_ip / (vol_i * vol_p) if vol_i > 0 and vol_p > 0 else None

        in_prop = chosen.get(t, 0.0) > 0
        status = "recommended" if in_prop else ("held, sold" if t in held else "not chosen")
        allowed = if_allowed.get(t, 0.0) if if_allowed is not None else None
        alts.append(
            Alternative(
                ticker=t,
                name=info.name,
                asset_class=label(info.asset_class),
                kind=info.kind,
                expense_ratio=info.expense_ratio,
                return_prior=float(prior[i]),
                return_views=float(post[i]),
                volatility=vol_i,
                correlation=corr,
                status=status,
                weight_after=chosen.get(t, 0.0),
                weight_if_allowed=allowed,
                reason=_reason(t, info, status, excluded, chosen, caps, allowed),
                scan_note=info.scan_note,
            )
        )
    # Frontier over the same assets plus cash (zero return, zero risk)
    n = len(tickers)
    cov_c = np.zeros((n + 1, n + 1))
    cov_c[:n, :n] = cov
    notes = [
        "Every option here is scored on one shared set of market estimates over the wider fund list, so "
        "FolioMind's expected return on this chart can differ from the headline, which uses only the funds the "
        "optimizer considered. Volatility is the same.",
    ]
    if ctx.inputs.uses_assumptions:
        notes.append("Some market inputs are illustrative assumptions: " + "; ".join(ctx.inputs.assumed) + ".")
    return Comparison(
        options=options,
        alternatives=alts,
        frontier_prior=_frontier(np.append(prior, 0.0), cov_c),
        frontier_views=_frontier(np.append(post, 0.0), cov_c),
        notes=notes,
    )


# ---------------------------------------------------------------------------
# What if I bought X instead?
# ---------------------------------------------------------------------------


@dataclass
class ForcedResult:
    ticker: str
    weight: float
    feasible: bool
    base: dict
    forced: dict
    message: str
    conflicts: list[str] = field(default_factory=list)


def _summary(res, problem, posterior: pd.Series) -> dict:
    er = float(sum(posterior.get(t, 0.0) * w for t, w in res.weights.items() if t != CASH))
    return {
        "expected_return": er,
        "volatility": res.volatility,
        "cvar": res.cvar,
        "tax": res.est_tax,
        "turnover": res.turnover,
        "weights": {t: w for t, w in res.weights.items() if w > 5e-5},
        "binding": res.binding,
        "trades": [(tl.account_id, tl.ticker, tl.dollars) for tl in res.trades],
    }


def _widened(state: FolioState, extra: list[str]):
    """The proposal's optimization with `extra` tickers added to the universe: same constraints, same
    formulation, same tax rates. Returns (problem, result, posterior) or None."""
    from app.agents.optimizer import (
        apply_penalties,
        build_accounts,
        collect_views,
        income_constraint,
        map_constraints,
        min_trade,
        return_constraints,
        universe,
    )
    from app.tools.black_litterman import bl_posterior
    from app.tools.market_inputs import load_market_inputs
    from app.tools.optimize import OptimizationProblem, optimize

    run = _run(state)
    if run is None:
        return None
    constraints = list(state.constraints)
    views = collect_views(state)
    tickers = list(dict.fromkeys([*universe(state, constraints, views), *[t.upper() for t in extra]]))
    inputs = load_market_inputs(tickers)
    accounts, _ = build_accounts(state, inputs)
    opt, _ = map_constraints(state, constraints, inputs, accounts)
    f = run.formulation
    relax = list(f.relax_order)
    if f.objective == "income":
        opt.append(income_constraint(inputs))
        relax = ["income-target"] + [c for c in relax if c != "income-target"]
    V = sum(v for a in accounts for v in a.holdings.values())
    bl = bl_posterior(inputs.cov, inputs.market_weights, views)
    opt += return_constraints(constraints, bl.posterior)
    apply_penalties(opt, relax, V)
    mu = bl.posterior * 0.0 if f.objective == "min_variance" else bl.posterior
    problem = OptimizationProblem(
        expected_returns=mu,
        cov=inputs.cov,
        accounts=accounts,
        constraints=opt,
        risk_aversion=bl.risk_aversion / 2 * f.risk_multiplier,
        scenarios=inputs.scenarios,
        min_trade=min_trade(V),
    )
    return problem, optimize(problem), bl.posterior


def force_include(state: FolioState, ticker: str, weight: float = 0.10) -> ForcedResult | None:
    """Re-solve the optimizer with `ticker` added to its universe, with and without a floor of `weight`.

    Both solves use the same widened universe, constraints and formulation as the proposal, so the
    difference is the effect of forcing the alternative in (not of changing the data).
    """
    from app.tools.optimize import OptConstraint, optimize

    ticker = ticker.upper()
    wide = _widened(state, [ticker])
    if wide is None:
        return None
    problem, base, posterior = wide
    if base.status != "optimal":
        return ForcedResult(ticker, weight, False, {}, {}, "The optimizer could not solve the widened problem.")
    floor = OptConstraint(
        id="what-if",
        type="min_group_weight",
        tickers=[ticker],
        value=weight,
        hard=True,
        description=f"What-if: at least {weight:.0%} in {ticker}",
    )
    forced = optimize(replace(problem, constraints=[*problem.constraints, floor]))
    b = _summary(base, problem, posterior)
    if forced.status != "optimal":
        conflicts = [c for c in forced.conflicting if c != "what-if"]
        rules = {c.id: c.description for c in state.constraints}
        why = "; ".join(rules.get(c, c) for c in conflicts) or "a hard limit"
        return ForcedResult(
            ticker, weight, False, b, {}, f"Holding {weight:.0%} in {ticker} would break: {why}.", conflicts
        )
    fz = _summary(forced, problem, posterior)
    natural = b["weights"].get(ticker, 0.0)
    if natural >= weight - 1e-4:
        msg = (
            f"Added to the optimizer's short list, {ticker} gets {natural:.1%} without any push, "
            f"so a {weight:.0%} floor changes nothing."
        )
    else:
        d_ret = fz["expected_return"] - b["expected_return"]
        d_vol = fz["volatility"] - b["volatility"]
        d_tax = fz["tax"] - b["tax"]
        msg = (
            f"Added to the optimizer's short list, {ticker} gets {natural:.1%}. Forcing {weight:.0%} changes "
            f"expected return by {d_ret * 100:+.2f} pts and volatility by {d_vol * 100:+.2f} pts, "
            f"with ${d_tax:+,.0f} of tax."
        )
    return ForcedResult(ticker, weight, True, b, fz, msg)


# ---------------------------------------------------------------------------
# Projection (illustrative Monte Carlo)
# ---------------------------------------------------------------------------


def cash_rate() -> float:
    from app.engines.preferences import cash_rate as rate

    return rate()


@dataclass
class Projection:
    years: list[int]
    bands: dict[str, dict[str, list[float]]]  # label -> {"p10","p50","p90"} per year
    contributions: list[float]  # cumulative dollars added per year
    start: float
    monthly: float
    delay_months: int
    rate: float
    notes: list[str]


def projection(
    state: FolioState, options: dict[str, tuple[float, float]], years: int | None = None, paths: int = 2000
) -> Projection:
    """Simulated portfolio value: start value V, monthly surplus added once the emergency fund is full.

    `options` maps a label to (expected excess return, volatility). Returns are normal monthly draws around
    cash rate + excess return; the same random draws are used for every option, so the bands are comparable.
    """
    p, cf = state.profile, state.cashflow
    horizon = max(1, min(40, years or p.investment_horizon_years or 10))
    V = portfolio_value(state)
    monthly = max(0.0, cf.monthly_surplus if cf else p.monthly_savings)
    gap = cf.emergency_fund_gap if cf else 0.0
    delay = math.ceil(gap / monthly) if monthly > 0 and gap > 0 else 0
    rf = cash_rate()
    months = horizon * 12
    rng = np.random.default_rng(11)
    z = rng.standard_normal((paths, months))
    contrib = np.array([0.0 if m < delay else monthly for m in range(months)])
    bands = {}
    for name, (er, vol) in options.items():
        r = (rf + er) / 12 + vol / math.sqrt(12) * z
        value = np.full(paths, V)
        yearly = [np.percentile(value, [10, 50, 90])]
        for m in range(months):
            value = value * (1 + r[:, m]) + contrib[m]
            if (m + 1) % 12 == 0:
                yearly.append(np.percentile(value, [10, 50, 90]))
        arr = np.array(yearly)
        bands[name] = {"p10": arr[:, 0].tolist(), "p50": arr[:, 1].tolist(), "p90": arr[:, 2].tolist()}
    cum = np.concatenate([[0.0], np.cumsum(contrib).reshape(horizon, 12)[:, -1]])
    notes = [
        f"Illustrative simulation: {paths:,} paths, cash return {rf:.1%} (assumed) plus each option's expected "
        "excess return, normal monthly returns. Not a forecast or a promise.",
        f"Adds ${monthly:,.0f}/month" + (f" after the emergency fund fills (month {delay})." if delay else "."),
        "Nominal dollars, before inflation, fees and taxes on future gains.",
    ]
    return Projection(list(range(horizon + 1)), bands, cum.tolist(), V, monthly, delay, rf, notes)


# ---------------------------------------------------------------------------
# Timeline
# ---------------------------------------------------------------------------


def timeline(state: FolioState) -> list[dict]:
    """Dated events: {start, end, lane, label, dollars}."""
    today = as_of_date()
    out = []
    if state.proposal and state.proposal.trades:
        sells = sum(t.dollars for t in state.proposal.trades if t.action == TradeAction.SELL)
        buys = sum(t.dollars for t in state.proposal.trades if t.action == TradeAction.BUY)
        out.append(
            {
                "start": today,
                "end": _add_months(today, 1),
                "lane": "Rebalance",
                "label": f"Sell ${sells:,.0f}, buy ${buys:,.0f}",
                "dollars": sells + buys,
            }
        )
    cf = state.cashflow
    if cf and cf.emergency_fund_gap > 0 and cf.monthly_surplus > 0:
        n = math.ceil(cf.emergency_fund_gap / cf.monthly_surplus)
        out.append(
            {
                "start": today,
                "end": _add_months(today, n),
                "lane": "Emergency fund",
                "label": f"Save ${cf.emergency_fund_gap:,.0f} ({n} months)",
                "dollars": cf.emergency_fund_gap,
            }
        )
    for sec in state.recommendation.securities if state.recommendation else []:
        for s in sec.sizing.staging_plan:
            start = _add_months(today, s.month - 1)
            out.append(
                {
                    "start": start,
                    "end": _add_months(start, 1),
                    "lane": f"Stage {sec.ticker}",
                    "label": f"Buy ${s.dollars:,.0f}",
                    "dollars": s.dollars,
                }
            )
    for pp in state.profile.planned_purchases:
        out.append(
            {
                "start": today,
                "end": pp.target_date,
                "lane": pp.name,
                "label": f"${pp.amount:,.0f} by {pp.target_date:%b %Y}",
                "dollars": pp.amount,
            }
        )
    return out


def _add_months(d: date, n: int) -> date:
    y, m = divmod(d.month - 1 + n, 12)
    return date(d.year + y, m + 1, min(d.day, 28))


# ---------------------------------------------------------------------------
# Taxes
# ---------------------------------------------------------------------------


def tax_detail(state: FolioState) -> dict:
    """Lots sold for every sale in a taxable account, long-term waits and harvesting candidates."""
    run = _run(state)
    prices = dict(run.inputs.prices) if run is not None else {}
    rates = tax_rates(state.profile)
    as_of = as_of_date()
    accounts = {a.id: a for a in state.accounts}
    lots = []
    for t in state.proposal.trades if state.proposal else []:
        a = accounts.get(t.account_id)
        if t.action != TradeAction.SELL or a is None or t.ticker not in prices:
            continue
        try:
            plan = plan_sale(a, t.ticker, t.dollars, prices[t.ticker], rates, as_of)
        except ValueError:
            continue
        for ls in plan.lots:
            lots.append(
                {
                    "account": a.id,
                    "taxable": is_taxable(a),
                    "ticker": t.ticker,
                    "acquired": ls.lot.acquired,
                    "shares": ls.shares,
                    "cost_per_share": ls.lot.cost_basis_per_share,
                    "proceeds": ls.proceeds,
                    "gain": ls.gain,
                    "term": "Long-term" if ls.long_term else "Short-term",
                    "rate": rates.rate(ls.long_term) if is_taxable(a) else 0.0,
                    "sale_tax": plan.est_tax,  # tax on the whole sale, after netting gains and losses
                }
            )
    waits = [
        {
            "ticker": w.ticker,
            "account": w.account_id,
            "long_term_on": w.long_term_on,
            "days": w.days_to_wait,
            "gain": w.gain,
            "tax_saved": w.tax_saved,
        }
        for w in long_term_waits(state.accounts, prices, rates, as_of)
    ]
    harvest = [
        {
            "ticker": h.ticker,
            "account": h.account_id,
            "loss": h.loss,
            "benefit": h.est_tax_benefit,
            "replacements": ", ".join(h.replacements[:3]),
            "warning": h.wash_sale_warning,
        }
        for h in harvest_candidates(state.accounts, prices, rates, as_of)
    ]
    return {
        "lots": lots,
        "waits": waits,
        "harvest": harvest,
        "short_term_rate": rates.short_term,
        "long_term_rate": rates.long_term,
    }


def today() -> date:
    return as_of_date()


def exposure_before_after(state: FolioState) -> tuple[dict[str, float], dict[str, float]]:
    """Look-through company weights (counting fund holdings), current and proposed."""
    funds = _fund_holdings(state)
    return lookthrough(current_weights(state), funds), lookthrough(target_weights(state), funds)


# ---------------------------------------------------------------------------
# Goals and preferences
# ---------------------------------------------------------------------------


@dataclass
class GoalCheck:
    target_amount: float
    target_date: date
    years: float
    start: float
    monthly: float
    delay_months: int
    required_return: float | None  # total annual return needed (None: unreachable even at 50%/yr, or already met)
    expected_return: float  # the proposal's expected total return (cash + excess)
    volatility: float
    probability: float  # share of simulated paths at or above the target on the date
    median: float
    p10: float
    p90: float
    notes: list[str]
    out_of_reach: bool = False  # even 50% a year would not get there


def _future_value(start: float, monthly: float, delay: int, months: int, annual: float) -> float:
    r = (1 + annual) ** (1 / 12) - 1
    value = start
    for m in range(months):
        value = value * (1 + r) + (monthly if m >= delay else 0.0)
    return value


def goal_check(state: FolioState, paths: int = 4000) -> GoalCheck | None:
    """Can the proposal reach the user's target amount by the target date? Illustrative Monte Carlo."""
    prefs = state.profile.preferences
    if not (prefs.target_amount and prefs.target_date and state.proposal):
        return None
    months = int(round((prefs.target_date - as_of_date()).days / 30.4375))
    if months <= 0:
        return None
    cf = state.cashflow
    start = portfolio_value(state)
    monthly = max(0.0, cf.monthly_surplus if cf else state.profile.monthly_savings)
    gap = cf.emergency_fund_gap if cf else 0.0
    delay = min(months, math.ceil(gap / monthly)) if monthly > 0 and gap > 0 else 0
    target = prefs.target_amount
    required = None
    if _future_value(start, monthly, delay, months, 0.0) < target:
        lo, hi = -0.5, 0.5
        if _future_value(start, monthly, delay, months, hi) >= target:
            for _ in range(60):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if _future_value(start, monthly, delay, months, mid) < target else (lo, mid)
            required = hi
    er = state.proposal.expected_return + cash_rate()
    vol = state.proposal.expected_volatility
    rng = np.random.default_rng(23)
    z = rng.standard_normal((paths, months))
    value = np.full(paths, start)
    for m in range(months):
        value = value * (1 + er / 12 + vol / math.sqrt(12) * z[:, m]) + (monthly if m >= delay else 0.0)
    notes = [
        f"Illustrative: {paths:,} simulated paths at the proposal's expected {er:.1%} a year with {vol:.1%} "
        f"volatility, adding ${monthly:,.0f}/month" + (f" from month {delay}" if delay else "") + ". Not a promise.",
    ]
    if required is None and _future_value(start, monthly, delay, months, 0.0) >= target:
        notes.append("Savings alone reach the target without any growth.")
    return GoalCheck(
        target_amount=target,
        target_date=prefs.target_date,
        years=months / 12,
        start=start,
        monthly=monthly,
        delay_months=delay,
        required_return=required,
        expected_return=er,
        volatility=vol,
        probability=float((value >= target).mean()),
        median=float(np.median(value)),
        p10=float(np.percentile(value, 10)),
        p90=float(np.percentile(value, 90)),
        notes=notes,
        out_of_reach=required is None and _future_value(start, monthly, delay, months, 0.0) < target,
    )


def preference_rules(state: FolioState) -> list[dict]:
    """The rules that came from the profile form, with how the proposal did against each."""
    from app.engines.preferences import PREFIX

    return [g for g in constraint_gauges(state) if g["id"].startswith(PREFIX)]
