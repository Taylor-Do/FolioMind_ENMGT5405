"""Position sizing: how much, and which limit sets that amount. Owner: Anastasia Patrikiadou.

Design spec §4.3. For one security, given a solved optimization:

- Recommended amount: target weight w* x V, minus what is already held (the trade).
- Near-optimal range: min and max w_i over all allocations that satisfy every constraint and score within
  epsilon (1%) of the optimum, f(w) >= f* - eps |f*|. Many sizes are nearly as good; the range is honest.
- Sizing waterfall: each limit re-solved alone for this security, other positions fixed, so every row is a
  real computed cap: investable cash, each user constraint that involves the security, and the risk budget
  (max share of portfolio risk). The tightest one is the maximum allowed and, if the target reaches it,
  the binding limit; otherwise the optimizer's own trade-off set the size.
- Personal-finance checks: months of essential expenses, bad-case loss in dollars (2022 drawdown or worst
  historical drawdown, whichever is larger), and share of portfolio risk RC_i = w_i (Sigma w)_i / w' Sigma w.
- Size by confidence: the recommended size with the agent's views on this security at no confidence
  (market prior only), at their current confidence, and at the confidence cap.
- Staging: an optional plan to buy from the monthly surplus instead of all at once.

Everything here is computed; the LLM only explains the binding limit in words (spec §4.2, section 3).
`to_position_sizing` maps the result onto today's `PositionSizing` schema; fields the schema does not
have yet (range, waterfall, size by confidence, staging) stay in `SizingDetail` until the schema grows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import cvxpy as cp
import numpy as np
import pandas as pd

from app.config import load_config
from app.schemas import FolioState, LimitingFactor, PositionSizing, Source, TradeAction, View
from app.tools.black_litterman import bl_posterior
from app.tools.optimize import (
    CASH,
    OptimizationProblem,
    OptimizationResult,
    _build,
    optimize,
)

SIZING_SOURCE = Source(name="sizing", detail="Re-solved optimizer limits, cash-flow engine and risk metrics")

# Default mapping from optimizer constraint type to the user-facing "why not more?" reason.
FACTOR_BY_TYPE = {
    "max_weight": LimitingFactor.POSITION_CAP,
    "exclude": LimitingFactor.POSITION_CAP,
    "group_bounds": LimitingFactor.POSITION_CAP,
    "lookthrough_cap": LimitingFactor.EXPOSURE_CAP,
    "max_cvar": LimitingFactor.DRAWDOWN,
    "max_turnover": LimitingFactor.TURNOVER,
    "max_tax_cost": LimitingFactor.TAX_COST,
    "min_group_weight": LimitingFactor.PLANNED_PURCHASE,
    "min_income_yield": LimitingFactor.OPTIMIZER,
}


def _settings() -> dict:
    cfg = load_config("thresholds").get("sizing", {})
    return {
        "near_optimal_epsilon": float(cfg.get("near_optimal_epsilon", 0.01)),
        "max_risk_contribution": float(cfg.get("max_risk_contribution", 0.25)),
        "staging_months": int(cfg.get("staging_months", 3)),
    }


# ---------------------------------------------------------------------------
# Personal-finance checks
# ---------------------------------------------------------------------------


def risk_contributions(weights: dict[str, float], cov: pd.DataFrame) -> dict[str, float]:
    """RC_i = w_i (Sigma w)_i / (w' Sigma w). Sums to 1 over risky assets; cash contributes 0."""
    tickers = [t for t in weights if t in cov.index]
    w = np.array([weights[t] for t in tickers])
    sigma = cov.reindex(index=tickers, columns=tickers).to_numpy()
    total = float(w @ sigma @ w)
    if total <= 0:
        return {t: 0.0 for t in tickers}
    marginal = sigma @ w
    return {t: float(w[i] * marginal[i] / total) for i, t in enumerate(tickers)}


def stress_loss(position_dollars: float, loss_2022: float | None, worst_drawdown: float | None) -> float:
    """Bad-case loss: position x the larger of its 2022 drawdown and worst historical drawdown (decimals)."""
    rates = [r for r in (loss_2022, worst_drawdown) if r is not None]
    return position_dollars * max(rates) if rates else 0.0


def staging_plan(amount: float, monthly_surplus: float, max_months: int | None = None) -> list[dict] | None:
    """Buy `amount` from the monthly surplus instead of at once, e.g. [{'month': 1, 'usd': 1500}, ...].

    None when there is no surplus to stage from or it would take longer than `max_months`.
    """
    limit = _settings()["staging_months"] if max_months is None else max_months
    if amount <= 0 or monthly_surplus <= 0:
        return None
    months = math.ceil(round(amount / monthly_surplus, 9))
    if months > limit:
        return None
    plan = [{"month": m + 1, "usd": round(monthly_surplus, 2)} for m in range(months - 1)]
    plan.append({"month": months, "usd": round(amount - monthly_surplus * (months - 1), 2)})
    return plan


# ---------------------------------------------------------------------------
# Re-solves: range and waterfall
# ---------------------------------------------------------------------------


def _aggregate(model, ticker: str):
    idx = [j for j, (_, t) in enumerate(model.slots) if t == ticker]
    return cp.sum(model.x[idx]) if idx else None


def near_optimal_range(
    problem: OptimizationProblem, result: OptimizationResult, ticker: str, epsilon: float | None = None
) -> tuple[float, float]:
    """Smallest and largest weight of `ticker` with all constraints met and objective >= f* - eps |f*|."""
    eps = _settings()["near_optimal_epsilon"] if epsilon is None else epsilon
    f_star = result.objective
    bounds = []
    for sense in (cp.Minimize, cp.Maximize):
        model = _build(problem)
        wi = _aggregate(model, ticker)
        if wi is None:
            return (0.0, 0.0)
        cons = list(model.base) + [k for _, cs, _ in model.user.values() for k in cs]
        cons.append(model.objective >= f_star - eps * abs(f_star) - 1e-9)
        prob = cp.Problem(sense(wi), cons)
        prob.solve(solver=cp.CLARABEL)
        bounds.append(max(0.0, float(prob.value)) if prob.value is not None else result.weights.get(ticker, 0.0))
    return bounds[0], bounds[1]


def _max_weight_alone(
    problem: OptimizationProblem, result: OptimizationResult, ticker: str, active: set[str]
) -> float | None:
    """Max weight of `ticker` with only `active` constraints and every other non-cash position fixed."""
    model = _build(problem, active)
    wi = _aggregate(model, ticker)
    if wi is None:
        return None
    cons = list(model.base) + [k for _, cs, _ in model.user.values() for k in cs]
    for t in model.tickers:
        if t not in (ticker, CASH):
            other = _aggregate(model, t)
            if other is not None:
                cons.append(other == result.weights.get(t, 0.0))
    prob = cp.Problem(cp.Maximize(wi), cons)
    prob.solve(solver=cp.CLARABEL)
    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        return None
    return max(0.0, float(prob.value))


def _involves(c, ticker: str) -> bool:
    if c.type in ("max_weight", "exclude", "group_bounds", "min_group_weight"):
        return ticker in c.tickers
    if c.type == "lookthrough_cap":
        return any(ticker in shares for shares in c.exposures.values())
    if c.type == "min_income_yield":
        return ticker in c.yields
    return c.type in ("max_cvar", "max_turnover", "max_tax_cost")  # portfolio-wide limits


def risk_budget_cap(result: OptimizationResult, cov: pd.DataFrame, ticker: str, upper: float, budget: float) -> float:
    """Largest weight of `ticker` (others fixed, cash absorbing) whose risk contribution stays <= budget."""

    def rc(v: float) -> float:
        w = dict(result.weights)
        w[CASH] = w.get(CASH, 0.0) - (v - w.get(ticker, 0.0))
        w[ticker] = v
        return risk_contributions(w, cov).get(ticker, 0.0)

    if rc(upper) <= budget:
        return upper
    lo, hi = 0.0, upper
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if rc(mid) <= budget else (lo, mid)
    return lo


@dataclass
class WaterfallRow:
    name: str
    cap_usd: float  # largest position value this limit allows on its own
    factor: LimitingFactor
    constraint_id: str | None = None
    binding: bool = False


def sizing_waterfall(
    problem: OptimizationProblem,
    result: OptimizationResult,
    ticker: str,
    factor_overrides: dict[str, LimitingFactor] | None = None,
    risk_budget: float | None = None,
) -> list[WaterfallRow]:
    """Each limit on its own, as a position-value cap in dollars, loosest first (spec §4.3.2)."""
    overrides = factor_overrides or {}
    budget = _settings()["max_risk_contribution"] if risk_budget is None else risk_budget
    V = result.total_value
    rows = []

    investable = _max_weight_alone(problem, result, ticker, set())
    if investable is None:
        return rows
    rows.append(WaterfallRow("Investable cash", investable * V, LimitingFactor.INVESTABLE_CASH))

    for c in problem.constraints:
        if not c.hard or not _involves(c, ticker):
            continue
        cap = _max_weight_alone(problem, result, ticker, {c.id})
        if cap is None or cap >= investable - 1e-6:
            continue  # this limit does not restrict the security
        factor = overrides.get(c.id, FACTOR_BY_TYPE.get(c.type, LimitingFactor.OPTIMIZER))
        rows.append(WaterfallRow(c.description or c.id, cap * V, factor, c.id))

    rb = risk_budget_cap(result, problem.cov, ticker, investable, budget)
    if rb < investable - 1e-6:
        rows.append(WaterfallRow(f"Risk budget ({budget:.0%} of portfolio risk)", rb * V, LimitingFactor.OPTIMIZER))

    return sorted(rows, key=lambda r: -r.cap_usd)


# ---------------------------------------------------------------------------
# Size by confidence
# ---------------------------------------------------------------------------


def size_by_confidence(
    problem: OptimizationProblem,
    cov: pd.DataFrame,
    market_weights: pd.Series,
    views: list[View],
    ticker: str,
    risk_aversion: float | None = None,
) -> dict[str, float]:
    """Position value of `ticker` with its views at no / current / capped confidence (spec §4.3.4).

    Only views that mention `ticker` change; other views stay as they are.
    """
    max_conf = float(load_config("thresholds").get("views", {}).get("max_confidence", 0.8))
    mine = lambda v: ticker in v.long or ticker in v.short  # noqa: E731
    settings = {
        "none": [v for v in views if not mine(v)],
        "current": views,
        "high": [v.model_copy(update={"confidence": max_conf}) if mine(v) else v for v in views],
    }
    out = {}
    for label, vs in settings.items():
        mu = bl_posterior(cov, market_weights, vs, risk_aversion=risk_aversion).posterior
        res = optimize(replace(problem, expected_returns=mu))
        out[label] = round(res.weights.get(ticker, 0.0) * res.total_value, 2) if res.status == "optimal" else 0.0
    return out


# ---------------------------------------------------------------------------
# Putting it together
# ---------------------------------------------------------------------------


@dataclass
class SizingDetail:
    ticker: str
    current_usd: float
    target_usd: float
    trade_usd: float  # positive = buy, negative = sell
    weight: float
    pct_of_investable: float | None
    near_optimal_range_usd: tuple[float, float]
    max_allowed_usd: float
    waterfall: list[WaterfallRow]
    limiting_factor: LimitingFactor
    limiting_constraint_id: str | None
    months_of_expenses: float
    stress_loss_usd: float
    risk_contribution: float
    size_by_confidence: dict[str, float] | None = None
    staging: list[dict] | None = None
    sources: list[Source] = field(default_factory=lambda: [SIZING_SOURCE])


def size_security(
    problem: OptimizationProblem,
    result: OptimizationResult,
    ticker: str,
    monthly_expenses: float,
    investable_cash: float | None = None,
    loss_2022: float | None = None,
    worst_drawdown: float | None = None,
    monthly_surplus: float | None = None,
    factor_overrides: dict[str, LimitingFactor] | None = None,
) -> SizingDetail:
    """Full sizing panel numbers for one security from a solved optimization (size by confidence is separate)."""
    if result.status != "optimal":
        raise ValueError("Sizing needs an optimal result")
    V = result.total_value
    current = sum(a.holdings.get(ticker, 0.0) for a in problem.accounts)
    weight = result.weights.get(ticker, 0.0)
    target = weight * V
    trade = target - current

    lo, hi = near_optimal_range(problem, result, ticker)
    rows = sizing_waterfall(problem, result, ticker, factor_overrides)
    tightest = rows[-1] if rows else None
    max_allowed = tightest.cap_usd if tightest else target
    if tightest and target >= tightest.cap_usd - max(1.0, 1e-4 * V):
        tightest.binding = True
        factor, cid = tightest.factor, tightest.constraint_id
    else:
        factor, cid = LimitingFactor.OPTIMIZER, None

    rc = risk_contributions(result.weights, problem.cov).get(ticker, 0.0)
    return SizingDetail(
        ticker=ticker,
        current_usd=round(current, 2),
        target_usd=round(target, 2),
        trade_usd=round(trade, 2),
        weight=round(weight, 6),
        pct_of_investable=round(trade / investable_cash, 4) if investable_cash and trade > 0 else None,
        near_optimal_range_usd=(round(lo * V, 2), round(hi * V, 2)),
        max_allowed_usd=round(max_allowed, 2),
        waterfall=rows,
        limiting_factor=factor,
        limiting_constraint_id=cid,
        months_of_expenses=round(target / monthly_expenses, 2) if monthly_expenses > 0 else 0.0,
        stress_loss_usd=round(stress_loss(target, loss_2022, worst_drawdown), 2),
        risk_contribution=round(rc, 4),
        staging=staging_plan(trade, monthly_surplus) if monthly_surplus is not None else None,
    )


def explain(detail: SizingDetail) -> str:
    """Plain-language one-liner built only from computed numbers (the verifier can match every figure)."""
    parts = [
        f"{detail.months_of_expenses:.1f} months of expenses",
        f"could lose about ${detail.stress_loss_usd:,.0f} in a 2022-style decline",
        f"{detail.weight:.0%} of dollars but {detail.risk_contribution:.0%} of portfolio risk",
    ]
    if detail.limiting_factor != LimitingFactor.OPTIMIZER:
        parts.append(f"capped at ${detail.max_allowed_usd:,.0f} by {detail.limiting_factor.value.replace('_', ' ')}")
    return "; ".join(parts)


def to_position_sizing(detail: SizingDetail) -> PositionSizing:
    """Map onto the current `PositionSizing` schema (range, waterfall etc. stay in SizingDetail)."""
    return PositionSizing(
        ticker=detail.ticker,
        dollars=max(0.0, detail.target_usd),
        weight=min(1.0, max(0.0, detail.weight)),
        months_of_expenses=detail.months_of_expenses,
        stress_loss_dollars=detail.stress_loss_usd,
        limiting_factor=detail.limiting_factor,
        limiting_constraint_id=detail.limiting_constraint_id,
        explanation=explain(detail),
    )


def size_positions(state: FolioState) -> list[PositionSizing]:
    """Graph-facing entry point used by the Advisor.

    PLACEHOLDER until the optimizer node (Merge #9) stores its OptimizationProblem/Result in state; then this
    calls `size_security` for every buy. For now: one PositionSizing per buy in the current proposal.
    """
    if state.proposal is None:
        return []
    total = state.exposure.total_value if state.exposure else 0.0
    stress = state.risk_post.stress_test.per_ticker_loss if state.risk_post else {}
    out = []
    for tr in state.proposal.trades:
        if tr.action != TradeAction.BUY:
            continue
        months = tr.dollars / state.profile.monthly_expenses
        loss = tr.dollars * stress.get(tr.ticker, 0.25)
        out.append(
            PositionSizing(
                ticker=tr.ticker,
                dollars=tr.dollars,
                weight=state.proposal.target_weights.get(tr.ticker, 0.0),
                months_of_expenses=round(months, 2),
                stress_loss_dollars=round(loss, 2),
                limiting_factor=LimitingFactor.INVESTABLE_CASH,
                explanation=(
                    f"{months:.1f} months of expenses; could lose about ${loss:,.0f} "
                    f"in a 2022-style decline (placeholder; portfolio ${total:,.0f})"
                ),
            )
        )
    return out
