"""Constraint checker: deterministic check of the final proposal against every user constraint.

Owner: Taylor Do. Design spec §3.3 ("where we stay non-agentic") and §5.4 ("failing outputs are blocked").

No LLM, and no trust in the optimizer's own labels: every limit is recomputed from the proposal's trades
and target weights, the user's accounts and the same market inputs the optimizer saw
(tools/market_inputs.py is memoized, so this costs nothing extra). Each constraint gets a
`ConstraintStatus`:

* `met`      the recomputed value respects the limit (within a small tolerance),
* `binding`  met, but the optimizer reported it as binding or the value sits at the limit,
* `relaxed`  a soft constraint the optimizer relaxed (reported, never a hard failure).

`passed` is False if any HARD constraint is not met, or cannot be verified. The recommendation is then
blocked at the approval step (app/graph/human.py).

How each kind is checked:

| kind                 | recomputed from                                                              |
|----------------------|------------------------------------------------------------------------------|
| emergency_fund       | liquid cash (cash + taxable accounts) after trades vs the reserve target      |
| planned_purchase     | same, with the cash-flow engine's purchase reserve on top                     |
| max_drawdown         | 2022 stress loss from the post-trade risk review; CVaR-95 of the optimizer's  |
|                      | scenarios when that review uses estimated inputs                               |
| max_position_weight  | look-through weight (direct + through funds); one ticker, or every stock      |
| max_sector_weight    | look-through weight of the sector's members (technology only, like optimizer) |
| exclude_ticker       | no buy trade, and the weight does not grow                                    |
| max_turnover         | traded dollars / portfolio value                                              |
| max_tax_cost         | tax engine's estimate for every sell in a taxable account                     |
| min_cash             | cash weight after trades x portfolio value                                    |
| custom               | free text: left to the Advisor, reported as not checked numerically          |
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np

from app.agents.optimizer import collect_views, universe
from app.engines.cashflow import LIQUID_ACCOUNT_TYPES, compute_cashflow
from app.engines.preferences import cash_rate, sector_tickers
from app.engines.tax import is_taxable, plan_sale, tax_rates
from app.schemas import (
    AgentFinding,
    AgentName,
    CashFlowSummary,
    Constraint,
    ConstraintCheckReport,
    ConstraintKind,
    ConstraintStatus,
    FolioState,
    ProposedTrades,
    Severity,
    Source,
    TradeAction,
)
from app.tools.exposure import fund_tickers
from app.tools.market_inputs import MarketInputs, as_of_date, load_market_inputs
from app.tools.optimize import CASH, historical_cvar

WEIGHT_TOL = 1e-4  # weights: 0.01 percentage point
DOLLAR_TOL = 1.0  # dollars
AT_LIMIT = 0.98  # a met cap is labelled binding when the value is at least 98% of the limit

CHECKER_SOURCE = Source(name="constraint_checker", detail="Deterministic recomputation from the proposal and accounts")


@dataclass
class Outcome:
    """Result of one check before it becomes a ConstraintStatus."""

    met: bool
    detail: str
    value: float | None = None  # the recomputed quantity, in the constraint's units
    verified: bool = True  # False: the data needed was missing


@dataclass
class CheckContext:
    """Everything the checks need, computed once."""

    state: FolioState
    proposal: ProposedTrades
    cashflow: CashFlowSummary
    weights: dict[str, float]  # ticker -> target weight, CASH included
    total_value: float  # value of the optimized portfolio (V in the optimizer)
    inputs: MarketInputs | None
    as_of: date
    notes: list[str] = field(default_factory=list)

    def lookthrough(self, company: str) -> float:
        """Direct weight of `company` plus its share of every fund in the portfolio."""
        company = company.upper()
        total = self.weights.get(company, 0.0) if company not in fund_tickers() else 0.0
        if self.inputs is not None:
            for fund, rows in self.inputs.fund_holdings.items():
                total += self.weights.get(fund, 0.0) * rows.get(company, 0.0)
        return total


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------


def _market_inputs(state: FolioState, proposal: ProposedTrades) -> MarketInputs | None:
    """The optimizer's own universe, so prices, scenarios and fund holdings are the very inputs it used."""
    tickers = universe(state, state.constraints, collect_views(state))
    tickers += [t for t in proposal.target_weights if t != CASH and t not in tickers]
    if not tickers:
        return None
    try:
        return load_market_inputs(tickers)
    except Exception:  # noqa: BLE001 - no market data: checks that need it report "not verified"
        return None


def _portfolio_value(state: FolioState, cashflow: CashFlowSummary, inputs: MarketInputs | None) -> float:
    """Holdings at market prices, cash inside retirement accounts, and the liquid cash that is investable.

    Same accounting as the optimizer: the emergency fund and purchase reserves stay outside the portfolio.
    """
    prices = inputs.prices if inputs is not None else {}
    holdings = sum(
        lot.shares * prices.get(lot.ticker.upper(), lot.cost_basis_per_share) for a in state.accounts for lot in a.lots
    )
    retirement_cash = sum(a.cash_balance for a in state.accounts if a.type not in LIQUID_ACCOUNT_TYPES)
    liquid_investable = max(0.0, cashflow.investable_now - retirement_cash)
    return holdings + retirement_cash + liquid_investable


def build_context(state: FolioState) -> CheckContext | None:
    if state.proposal is None:
        return None
    proposal = state.proposal
    cashflow = state.cashflow or compute_cashflow(state)
    inputs = _market_inputs(state, proposal)
    weights = {t.upper() if t != CASH else CASH: w for t, w in proposal.target_weights.items()}
    return CheckContext(
        state=state,
        proposal=proposal,
        cashflow=cashflow,
        weights=weights,
        total_value=_portfolio_value(state, cashflow, inputs),
        inputs=inputs,
        as_of=as_of_date(),
    )


# ---------------------------------------------------------------------------
# One function per constraint kind
# ---------------------------------------------------------------------------


def _liquid_cash_after(ctx: CheckContext) -> tuple[float, float]:
    """(liquid cash before, liquid cash after the trades). Buys in taxable accounts spend it; sells refill it."""
    liquid_ids = {a.id for a in ctx.state.accounts if a.type in LIQUID_ACCOUNT_TYPES}
    before = sum(a.cash_balance for a in ctx.state.accounts if a.type in LIQUID_ACCOUNT_TYPES)
    spent = sum(
        t.dollars if t.action == TradeAction.BUY else -t.dollars
        for t in ctx.proposal.trades
        if t.account_id in liquid_ids
    )
    return before, before - spent


def check_reserve(c: Constraint, ctx: CheckContext) -> Outcome:
    """Emergency fund / planned purchase: the trades must not spend cash the cash-flow engine set aside.

    If liquid cash is already below the reserve, the proposal must not draw it down further.
    """
    before, after = _liquid_cash_after(ctx)
    reserve = ctx.cashflow.emergency_fund_target
    what = f"emergency fund ${reserve:,.0f}"
    if c.kind == ConstraintKind.PLANNED_PURCHASE:
        reserve += ctx.cashflow.reserved_for_purchases
        what = f"emergency fund + near-term purchases ${reserve:,.0f}"
    required = min(reserve, before)
    met = after >= required - DOLLAR_TOL
    detail = f"Liquid cash after trades ${after:,.0f} vs required {what}"
    if before < reserve:
        detail += f" (already short by ${reserve - before:,.0f}; the proposal must not draw it down)"
    return Outcome(met, detail, after)


def check_drawdown(c: Constraint, ctx: CheckContext) -> Outcome:
    """Stress-test loss must stay under the limit. Uses the post-trade risk review when it is real data."""
    rp = ctx.state.risk_post
    real = rp is not None and rp.stress_test is not None and not any(s.is_placeholder for s in rp.sources)
    if real:
        loss = rp.stress_test.portfolio_loss
        return Outcome(
            loss <= c.value + WEIGHT_TOL,
            f"{rp.stress_test.scenario} stress loss {loss:.1%} vs limit {c.value:.1%} (post-trade risk review)",
            loss,
        )
    if ctx.inputs is None or ctx.inputs.scenarios is None or ctx.inputs.scenarios.empty:
        return Outcome(False, "No stress test or scenarios available to check the drawdown limit", verified=False)
    tickers = [t for t in ctx.weights if t != CASH and t in ctx.inputs.scenarios.columns]
    R = ctx.inputs.scenarios.reindex(columns=tickers).fillna(0.0).to_numpy()
    w = np.array([ctx.weights[t] for t in tickers])
    cvar = historical_cvar(-R @ w, 0.95) if tickers else 0.0
    label = "assumed" if ctx.inputs.uses_assumptions else "historical"
    return Outcome(
        cvar <= c.value + WEIGHT_TOL,
        f"CVaR-95 of {label} quarterly scenarios {cvar:.1%} vs limit {c.value:.1%} "
        "(proxy: the post-trade stress test uses estimated inputs)",
        cvar,
    )


def check_position(c: Constraint, ctx: CheckContext) -> Outcome:
    """Look-through cap for one company, a plain cap for one fund, or the cap on every individual stock."""
    if c.ticker:
        t = c.ticker.upper()
        if t in fund_tickers():
            w = ctx.weights.get(t, 0.0)
            return Outcome(w <= c.value + WEIGHT_TOL, f"{t} weight {w:.1%} vs cap {c.value:.1%}", w)
        w = ctx.lookthrough(t)
        return Outcome(w <= c.value + WEIGHT_TOL, f"{t} look-through weight {w:.1%} vs cap {c.value:.1%}", w)
    stocks = [t for t, w in ctx.weights.items() if t != CASH and w > 0 and t not in fund_tickers()]
    if not stocks:
        return Outcome(True, f"No individual stocks in the proposal (cap {c.value:.1%})", 0.0)
    top = max(stocks, key=ctx.lookthrough)
    w = ctx.lookthrough(top)
    return Outcome(w <= c.value + WEIGHT_TOL, f"Largest stock {top} at {w:.1%} look-through vs cap {c.value:.1%}", w)


def check_sector(c: Constraint, ctx: CheckContext) -> Outcome:
    """Sector cap. Only technology can be mapped today (asset classes in universe.yaml), as in the optimizer."""
    sector = (c.sector or "").lower()
    if "tech" not in sector or ctx.inputs is None:
        return Outcome(False, f"No sector data for {c.sector}; the limit could not be verified", verified=False)
    members = [t for t, ac in ctx.inputs.asset_class.items() if ac.startswith("technology")]
    w = sum(ctx.weights.get(t, 0.0) for t in members)
    return Outcome(
        w <= c.value + WEIGHT_TOL,
        f"{c.sector} weight {w:.1%} vs cap {c.value:.1%} (technology funds and stocks: {', '.join(members) or 'none'})",
        w,
    )


def check_exclusion(c: Constraint, ctx: CheckContext) -> Outcome:
    """'Never buy': no buy trade for the ticker, and its weight does not grow."""
    t = c.ticker.upper()
    buys = [tr for tr in ctx.proposal.trades if tr.ticker.upper() == t and tr.action == TradeAction.BUY]
    if buys:
        return Outcome(False, f"Proposal buys ${sum(b.dollars for b in buys):,.0f} of excluded {t}")
    w = ctx.weights.get(t, 0.0)
    return Outcome(True, f"No purchase of {t}" + (f" (existing {w:.1%} kept or reduced)" if w else ""), w)


def check_turnover(c: Constraint, ctx: CheckContext) -> Outcome:
    traded = sum(t.dollars for t in ctx.proposal.trades)
    turnover = traded / ctx.total_value if ctx.total_value > 0 else 0.0
    return Outcome(
        turnover <= c.value + WEIGHT_TOL * 10,  # trades are rounded to cents; allow 0.1 pp
        f"Turnover {turnover:.1%} (${traded:,.0f} traded of ${ctx.total_value:,.0f}) vs limit {c.value:.1%}",
        turnover,
    )


def recompute_tax(ctx: CheckContext) -> float:
    """Tax engine estimate for every sell in a taxable account, highest-cost lots first."""
    accounts = {a.id: a for a in ctx.state.accounts}
    rates = tax_rates(ctx.state.profile)
    total = 0.0
    for t in ctx.proposal.trades:
        a = accounts.get(t.account_id)
        if t.action != TradeAction.SELL or a is None or not is_taxable(a):
            continue
        price = ctx.inputs.prices.get(t.ticker.upper()) if ctx.inputs else None
        if not price:
            total += t.est_tax_cost  # no price: fall back to the optimizer's own estimate
            continue
        total += plan_sale(a, t.ticker, t.dollars, price, rates, ctx.as_of).est_tax
    return total


def check_tax(c: Constraint, ctx: CheckContext) -> Outcome:
    tax = recompute_tax(ctx)
    return Outcome(tax <= c.value + DOLLAR_TOL, f"Estimated tax on sales ${tax:,.0f} vs budget ${c.value:,.0f}", tax)


def check_min_cash(c: Constraint, ctx: CheckContext) -> Outcome:
    cash = ctx.weights.get(CASH, 0.0) * ctx.total_value
    return Outcome(
        cash >= c.value - DOLLAR_TOL, f"Cash left after trades ${cash:,.0f} vs minimum ${c.value:,.0f}", cash
    )


def check_min_sector(c: Constraint, ctx: CheckContext) -> Outcome:
    """Preferred area: direct weight of its curated funds and stocks (soft: may be relaxed)."""
    members = sector_tickers(c.sector or "")
    held = [t for t in members if ctx.weights.get(t, 0.0) > 0]
    w = sum(ctx.weights.get(t, 0.0) for t in members)
    return Outcome(
        w >= c.value - WEIGHT_TOL,
        f"{c.sector} weight {w:.1%} vs at least {c.value:.1%} ({', '.join(held) or 'nothing held'})",
        w,
    )


def check_min_return(c: Constraint, ctx: CheckContext) -> Outcome:
    """Desired growth: proposal's expected excess return plus the assumed cash return (soft: may be relaxed)."""
    rf = cash_rate()
    total = ctx.proposal.expected_return + rf
    return Outcome(
        total >= c.value - 1e-4,
        f"Expected total return {total:.1%} ({ctx.proposal.expected_return:.1%} above cash + {rf:.1%} cash) "
        f"vs at least {c.value:.1%}",
        total,
    )


def check_custom(c: Constraint, ctx: CheckContext) -> Outcome:  # noqa: ARG001 - same signature as the others
    return Outcome(True, "Free-text goal: reviewed by the Advisor, not checked numerically")


CHECKS = {
    ConstraintKind.MIN_SECTOR_WEIGHT: check_min_sector,
    ConstraintKind.MIN_EXPECTED_RETURN: check_min_return,
    ConstraintKind.EMERGENCY_FUND: check_reserve,
    ConstraintKind.PLANNED_PURCHASE: check_reserve,
    ConstraintKind.MAX_DRAWDOWN: check_drawdown,
    ConstraintKind.MAX_POSITION_WEIGHT: check_position,
    ConstraintKind.MAX_SECTOR_WEIGHT: check_sector,
    ConstraintKind.EXCLUDE_TICKER: check_exclusion,
    ConstraintKind.MAX_TURNOVER: check_turnover,
    ConstraintKind.MAX_TAX_COST: check_tax,
    ConstraintKind.MIN_CASH: check_min_cash,
    ConstraintKind.CUSTOM: check_custom,
}

CAPS = {  # kinds where "value close to the limit" means binding
    ConstraintKind.MAX_DRAWDOWN,
    ConstraintKind.MAX_POSITION_WEIGHT,
    ConstraintKind.MAX_SECTOR_WEIGHT,
    ConstraintKind.MAX_TURNOVER,
    ConstraintKind.MAX_TAX_COST,
}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _status(c: Constraint, outcome: Outcome, ctx: CheckContext) -> ConstraintStatus:
    at_limit = (
        c.kind in CAPS and outcome.met and outcome.value is not None and c.value and outcome.value >= AT_LIMIT * c.value
    )
    binding = outcome.met and (c.id in ctx.proposal.binding_constraints or bool(at_limit))
    relaxed = not c.hard and c.id in ctx.proposal.relaxed_constraints
    tag = "hard" if c.hard else "soft"
    if not outcome.verified:
        tag += ", not verified"
    return ConstraintStatus(
        constraint_id=c.id,
        met=outcome.met,
        binding=binding,
        relaxed=relaxed,
        detail=f"{c.description}: {outcome.detail} [{tag}]",
    )


def check_constraints(state: FolioState) -> ConstraintCheckReport:
    """Recompute every constraint on the final proposal. `passed` is False if any hard one fails."""
    ctx = build_context(state)
    if ctx is None:
        statuses = [
            ConstraintStatus(constraint_id=c.id, met=False, detail=f"{c.description}: no proposal to check")
            for c in state.constraints
        ]
        return ConstraintCheckReport(passed=not any(c.hard for c in state.constraints), statuses=statuses)
    statuses = [_status(c, CHECKS[c.kind](c, ctx), ctx) for c in state.constraints]
    hard = {c.id for c in state.constraints if c.hard}
    passed = all(s.met for s in statuses if s.constraint_id in hard)
    return ConstraintCheckReport(passed=passed, statuses=statuses)


def constraint_checker_node(state: FolioState) -> dict:
    """Graph node `constraint_checker`. Writes: constraint_check, activity."""
    report = check_constraints(state)
    by_id = {c.id: c for c in state.constraints}
    n_met = sum(s.met for s in report.statuses)
    title = f"{n_met}/{len(report.statuses)} constraints met"
    activity = [
        AgentFinding(
            agent=AgentName.CONSTRAINT_CHECKER,
            severity=Severity.INFO if report.passed else Severity.CRITICAL,
            title=title + ("" if report.passed else "; a hard constraint failed, the recommendation is blocked"),
            detail="; ".join(f"{s.constraint_id}: {'met' if s.met else 'NOT met'}" for s in report.statuses),
            constraint_ids=[s.constraint_id for s in report.statuses if s.binding],
            sources=[CHECKER_SOURCE],
        )
    ]
    for s in report.statuses:
        if not s.met:
            hard = by_id[s.constraint_id].hard
            activity.append(
                AgentFinding(
                    agent=AgentName.CONSTRAINT_CHECKER,
                    severity=Severity.CRITICAL if hard else Severity.WARNING,
                    title=f"{'Hard' if hard else 'Soft'} constraint {s.constraint_id} not met",
                    detail=s.detail,
                    constraint_ids=[s.constraint_id],
                    sources=[CHECKER_SOURCE],
                )
            )
    return {"constraint_check": report, "activity": activity}
