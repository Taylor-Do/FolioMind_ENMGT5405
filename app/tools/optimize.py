"""Portfolio optimizer (cvxpy). Owner: Anastasia Patrikiadou.

Design spec §3.5.1, step 2: optimize FROM the current portfolio, with turnover and tax costs.

    max   mu' w - lambda w' Sigma w - kappa 1'(b + s) - sum_j theta_j s_j - sum_c pi_c sigma_c
    s.t.  w = aggregate of x,   x = x0 + b - s,   x, b, s >= 0
          each account keeps its own total (money cannot move between accounts by trading)
          + the user's constraints (position caps, exclusions, liquidity, asset-class bounds, income,
            CVaR drawdown proxy, look-through company caps, turnover, tax budget)

Positions are modelled per account slot (account, ticker), so theta_j is the tax per dollar sold in a taxable
account and 0 in IRAs/Roth/401(k): the optimizer prefers to rebalance where selling is free. Every account
has a CASH slot (0 excess return, 0 variance); moving cash is not a trade and costs nothing.

All weights are fractions of the total value V of the accounts passed in (the caller sets aside emergency
fund and goal buckets first, or adds them as a liquidity constraint).

Soft constraints get a slack variable sigma_c >= 0 with penalty pi_c; after solving, each constraint is
labelled satisfied, binding (nonzero dual value) or relaxed (soft, with the amount). If the hard constraints
are infeasible, `minimal_conflict` drops them one at a time and re-solves to find a minimal conflicting set.
No solution is fabricated. Trades below `min_trade` dollars are dropped afterwards (the cash stays in that
account) and the constraints are re-checked.

Maximum drawdown is not convex, so historical CVaR (Rockafellar-Uryasev, linear) is the proxy: pass
`scenarios` as returns over the horizon you care about (e.g. rolling quarterly returns); losses are -r'w.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

import cvxpy as cp
import numpy as np
import pandas as pd

from app.schemas import Source

CASH = "CASH"
TOL = 1e-6

ConstraintType = Literal[
    "max_weight",  # each of `tickers` <= value
    "exclude",  # each of `tickers` == 0
    "min_group_weight",  # sum of `tickers` >= value (e.g. liquidity bucket: cash equivalents >= L/V)
    "group_bounds",  # lower <= sum of `tickers` <= upper (asset-class bounds)
    "min_income_yield",  # sum_i yields_i w_i >= value
    "max_cvar",  # CVaR at `confidence` of scenario losses <= value
    "lookthrough_cap",  # for each company k in `exposures`: sum_i exposures[k][i] w_i <= value
    "max_turnover",  # sum of buys + sells (excluding cash) <= value
    "max_tax_cost",  # estimated tax of sells <= value (USD)
]


def tool_source(detail: str) -> Source:
    return Source(name="optimizer", detail=detail)


@dataclass
class OptConstraint:
    id: str
    type: ConstraintType
    value: float | None = None
    hard: bool = True
    penalty: float = 10.0  # pi_c per unit of slack (soft constraints only)
    tickers: list[str] = field(default_factory=list)
    lower: float | None = None
    upper: float | None = None
    yields: dict[str, float] = field(default_factory=dict)
    exposures: dict[str, dict[str, float]] = field(default_factory=dict)  # company -> {ticker: share of ticker}
    confidence: float = 0.95
    description: str = ""


@dataclass
class AccountInput:
    id: str
    holdings: dict[str, float]  # ticker -> current dollars; cash under "CASH"
    taxable: bool = False
    sell_tax_rate: dict[str, float] = field(default_factory=dict)  # theta per dollar sold (taxable accounts)
    allowed: list[str] | None = None  # tickers this account may hold; None = whole universe


@dataclass
class OptimizationProblem:
    expected_returns: pd.Series  # mu, annual excess returns (e.g. Black-Litterman posterior)
    cov: pd.DataFrame  # Sigma, annual
    accounts: list[AccountInput]
    constraints: list[OptConstraint] = field(default_factory=list)
    risk_aversion: float = 1.25  # lambda in the objective (delta / 2 for a mean-variance investor)
    turnover_penalty: float = 0.001  # kappa: trading costs and spreads per unit traded
    scenarios: pd.DataFrame | None = None  # returns per scenario (rows) and ticker (columns), for CVaR
    min_trade: float = 100.0


@dataclass
class ConstraintStatus:
    id: str
    type: str
    hard: bool
    status: Literal["satisfied", "binding", "relaxed", "violated"]
    slack: float = 0.0  # how much a soft constraint was relaxed (in the constraint's own units)
    dual: float = 0.0
    description: str = ""


@dataclass
class TradeLine:
    account_id: str
    ticker: str
    dollars: float  # positive = buy, negative = sell
    est_tax: float = 0.0


@dataclass
class OptimizationResult:
    status: str  # "optimal", "infeasible", or the solver's status
    total_value: float
    weights: dict[str, float] = field(default_factory=dict)  # ticker -> weight (incl. CASH)
    account_targets: dict[str, dict[str, float]] = field(default_factory=dict)  # account -> ticker -> dollars
    trades: list[TradeLine] = field(default_factory=list)
    expected_return: float = 0.0
    volatility: float = 0.0
    cvar: float | None = None
    turnover: float = 0.0
    est_tax: float = 0.0
    objective: float | None = None
    constraints: list[ConstraintStatus] = field(default_factory=list)
    conflicting: list[str] = field(default_factory=list)  # minimal set of hard constraint ids, if infeasible
    notes: list[str] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)

    @property
    def binding(self) -> list[str]:
        return [c.id for c in self.constraints if c.status == "binding"]

    @property
    def relaxed(self) -> list[str]:
        return [c.id for c in self.constraints if c.status == "relaxed"]


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------


@dataclass
class _Model:
    tickers: list[str]
    slots: list[tuple[str, str]]  # (account_id, ticker)
    V: float
    x0: np.ndarray
    x: cp.Variable
    b: cp.Variable
    s: cp.Variable
    w: cp.Expression
    theta: np.ndarray
    traded: np.ndarray  # 1 for non-cash slots
    base: list[cp.Constraint]
    user: dict[str, tuple[OptConstraint, list[cp.Constraint], cp.Variable | None]]
    objective: cp.Expression
    problem: cp.Problem | None = None


def _universe(problem: OptimizationProblem) -> list[str]:
    tickers = [t for t in problem.expected_returns.index if t != CASH]
    missing = [t for t in tickers if t not in problem.cov.index]
    if missing:
        raise ValueError(f"No covariance for: {', '.join(missing)}")
    held = {t for a in problem.accounts for t, v in a.holdings.items() if v > 0 and t != CASH}
    unknown = held - set(tickers)
    if unknown:
        raise ValueError(f"Held tickers missing from expected_returns: {', '.join(sorted(unknown))}")
    return tickers + [CASH]


def _build(problem: OptimizationProblem, active: set[str] | None = None) -> _Model:
    tickers = _universe(problem)
    pos = {t: i for i, t in enumerate(tickers)}
    V = sum(v for a in problem.accounts for v in a.holdings.values())
    if V <= 0:
        raise ValueError("Total portfolio value must be positive")

    slots, x0, theta = [], [], []
    for a in problem.accounts:
        allowed = set(a.allowed) | {CASH} if a.allowed is not None else set(tickers)
        names = [t for t in tickers if t in allowed or a.holdings.get(t, 0) > 0]
        for t in names:
            slots.append((a.id, t))
            x0.append(a.holdings.get(t, 0.0) / V)
            theta.append(a.sell_tax_rate.get(t, 0.0) if a.taxable and t != CASH else 0.0)
    x0, theta = np.array(x0), np.array(theta)
    traded = np.array([0.0 if t == CASH else 1.0 for _, t in slots])

    n, m = len(tickers), len(slots)
    agg = np.zeros((n, m))
    for j, (_, t) in enumerate(slots):
        agg[pos[t], j] = 1.0

    x, b, s = cp.Variable(m, nonneg=True), cp.Variable(m, nonneg=True), cp.Variable(m, nonneg=True)
    w = agg @ x
    base = [x == x0 + b - s]
    for a in problem.accounts:
        idx = [j for j, (aid, _) in enumerate(slots) if aid == a.id]
        base.append(cp.sum(x[idx]) == sum(x0[idx]))

    mu = problem.expected_returns.reindex(tickers).fillna(0.0).to_numpy()
    sigma = problem.cov.reindex(index=tickers, columns=tickers).fillna(0.0).to_numpy()
    sigma = (sigma + sigma.T) / 2
    objective = (
        mu @ w
        - problem.risk_aversion * cp.quad_form(w, cp.psd_wrap(sigma))
        - problem.turnover_penalty * traded @ (b + s)
        - theta @ s
    )

    user = {}
    for c in problem.constraints:
        if active is not None and c.id not in active:
            continue
        slack = None if c.hard else cp.Variable(nonneg=True)
        cons = _constraint(c, w, b, s, traded, theta, V, pos, problem, slack)
        if slack is not None:
            objective = objective - c.penalty * slack
        user[c.id] = (c, cons, slack)

    return _Model(tickers, slots, V, x0, x, b, s, w, theta, traded, base, user, objective)


def _idx(tickers: list[str], pos: dict[str, int], cid: str) -> list[int]:
    unknown = [t for t in tickers if t not in pos]
    if unknown:
        raise ValueError(f"Constraint {cid!r} uses tickers outside the universe: {', '.join(unknown)}")
    return [pos[t] for t in tickers]


def _constraint(c, w, b, s, traded, theta, V, pos, problem, slack) -> list[cp.Constraint]:
    sl = 0 if slack is None else slack
    if c.type == "max_weight":
        return [w[_idx(c.tickers, pos, c.id)] <= c.value + sl]
    if c.type == "exclude":
        return [w[_idx(c.tickers, pos, c.id)] <= sl]
    if c.type == "min_group_weight":
        return [cp.sum(w[_idx(c.tickers, pos, c.id)]) >= c.value - sl]
    if c.type == "group_bounds":
        total = cp.sum(w[_idx(c.tickers, pos, c.id)])
        out = []
        if c.lower is not None:
            out.append(total >= c.lower - sl)
        if c.upper is not None:
            out.append(total <= c.upper + sl)
        return out
    if c.type == "min_income_yield":
        y = np.array([c.yields.get(t, 0.0) for t in pos])
        return [y @ w >= c.value - sl]
    if c.type == "max_turnover":
        return [traded @ (b + s) <= c.value + sl]
    if c.type == "max_tax_cost":
        return [V * (theta @ s) <= c.value + sl]
    if c.type == "lookthrough_cap":
        out = []
        for company, shares in c.exposures.items():
            e = np.zeros(len(pos))
            for t, share in shares.items():
                e[_idx([t], pos, f"{c.id}:{company}")[0]] = share
            out.append(e @ w <= c.value + sl)
        return out
    if c.type == "max_cvar":
        if problem.scenarios is None or problem.scenarios.empty:
            raise ValueError(f"Constraint {c.id!r} needs `scenarios`")
        R = problem.scenarios.reindex(columns=list(pos)).fillna(0.0).to_numpy()
        alpha, u = cp.Variable(), cp.Variable(len(R), nonneg=True)
        return [
            u >= -R @ w - alpha,
            alpha + cp.sum(u) / ((1 - c.confidence) * len(R)) <= c.value + sl,
        ]
    raise ValueError(f"Unknown constraint type {c.type!r}")


def _solve(model: _Model) -> str:
    cons = list(model.base) + [k for _, cs, _ in model.user.values() for k in cs]
    prob = cp.Problem(cp.Maximize(model.objective), cons)
    try:
        prob.solve(solver=cp.CLARABEL)
    except cp.SolverError:
        prob.solve(solver=cp.SCS)
    model.problem = prob
    return prob.status


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


def historical_cvar(losses: np.ndarray, confidence: float = 0.95) -> float:
    """Mean of the worst (1 - confidence) share of losses (same definition the constraint uses)."""
    losses = np.sort(np.asarray(losses))[::-1]
    # round() first: (1 - 0.95) * 100 is 5.000000000000004 in floating point, which would ceil to 6.
    k = max(1, int(np.ceil(round((1 - confidence) * len(losses), 9))))
    return float(losses[:k].mean())


def _metrics(problem, tickers, weights: np.ndarray) -> tuple[float, float, float | None]:
    mu = problem.expected_returns.reindex(tickers).fillna(0.0).to_numpy()
    sigma = problem.cov.reindex(index=tickers, columns=tickers).fillna(0.0).to_numpy()
    ret = float(mu @ weights)
    vol = float(np.sqrt(max(0.0, weights @ sigma @ weights)))
    cvar = None
    if problem.scenarios is not None and not problem.scenarios.empty:
        conf = next((c.confidence for c in problem.constraints if c.type == "max_cvar"), 0.95)
        R = problem.scenarios.reindex(columns=tickers).fillna(0.0).to_numpy()
        cvar = historical_cvar(-R @ weights, conf)
    return ret, vol, cvar


def check_constraint(
    c: OptConstraint, weights: Mapping[str, float], turnover: float, est_tax: float, problem: OptimizationProblem
) -> float:
    """Amount by which final weights violate `c` (0 if satisfied). Used after small trades are dropped."""
    w = lambda t: weights.get(t, 0.0)  # noqa: E731
    if c.type == "max_weight":
        return max(0.0, max(w(t) - c.value for t in c.tickers))
    if c.type == "exclude":
        return max(0.0, max(w(t) for t in c.tickers))
    if c.type == "min_group_weight":
        return max(0.0, c.value - sum(w(t) for t in c.tickers))
    if c.type == "group_bounds":
        total = sum(w(t) for t in c.tickers)
        lo = (c.lower - total) if c.lower is not None else 0.0
        hi = (total - c.upper) if c.upper is not None else 0.0
        return max(0.0, lo, hi)
    if c.type == "min_income_yield":
        return max(0.0, c.value - sum(c.yields.get(t, 0.0) * v for t, v in weights.items()))
    if c.type == "max_turnover":
        return max(0.0, turnover - c.value)
    if c.type == "max_tax_cost":
        return max(0.0, est_tax - c.value)
    if c.type == "lookthrough_cap":
        return max(0.0, *(sum(sh * w(t) for t, sh in e.items()) - c.value for e in c.exposures.values()))
    if c.type == "max_cvar":
        tickers = list(weights)
        R = problem.scenarios.reindex(columns=tickers).fillna(0.0).to_numpy()
        return max(0.0, historical_cvar(-R @ np.array([weights[t] for t in tickers]), c.confidence) - c.value)
    return 0.0


def _dual(cons: list[cp.Constraint]) -> float:
    vals = [np.max(np.abs(np.atleast_1d(k.dual_value))) for k in cons if k.dual_value is not None]
    return float(max(vals)) if vals else 0.0


def _round_trades(model: _Model, problem: OptimizationProblem) -> tuple[np.ndarray, list[str]]:
    """Drop trades below min_trade; the difference stays in that account's CASH slot."""
    x = np.maximum(model.x.value, 0.0)
    delta = (x - model.x0) * model.V
    notes = []
    for j, (aid, t) in enumerate(model.slots):
        if t != CASH and 0 < abs(delta[j]) < problem.min_trade:
            cash_j = next(k for k, (a2, t2) in enumerate(model.slots) if a2 == aid and t2 == CASH)
            x[cash_j] += x[j] - model.x0[j]
            x[j] = model.x0[j]
            if abs(delta[j]) >= 0.5:  # below 50 cents is solver noise, not a trade worth mentioning
                notes.append(f"Dropped ${abs(delta[j]):,.0f} {'buy' if delta[j] > 0 else 'sell'} of {t} in {aid}.")
    return x, notes


def _small_slots(model: _Model, problem: OptimizationProblem) -> set[int]:
    x = np.maximum(model.x.value, 0.0)
    delta = (x - model.x0) * model.V
    return {j for j, (_, t) in enumerate(model.slots) if t != CASH and 0.5 <= abs(delta[j]) < problem.min_trade}


def _resolve_without_small_trades(problem: OptimizationProblem, model: _Model, passes: int = 3) -> _Model:
    """Re-solve with positions whose trade is too small to place held where they are.

    Dropping small trades after the solve can break a floor (e.g. 'at least 10% in an area'); re-solving with those
    positions frozen lets the optimizer make up the difference elsewhere. If a re-solve fails, the previous model
    is kept and `_round_trades` drops the small trades as before.
    """
    frozen: set[int] = set()
    for _ in range(passes):
        small = _small_slots(model, problem) - frozen
        if not small:
            break
        frozen |= small
        again = _build(problem)
        again.base += [again.x[j] == again.x0[j] for j in sorted(frozen)]
        if _solve(again) not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            break
        model = again
    return model


def optimize(problem: OptimizationProblem) -> OptimizationResult:
    """Solve from the current portfolio. On infeasibility, report the minimal conflicting set instead."""
    model = _build(problem)
    status = _solve(model)
    result = OptimizationResult(status=status, total_value=model.V, sources=[tool_source("cvxpy (CLARABEL)")])

    if status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
        result.status = "infeasible"
        result.conflicting = minimal_conflict(problem)
        result.notes.append(
            "No allocation satisfies all hard constraints together. Conflicting: " + ", ".join(result.conflicting)
        )
        return result
    if status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        result.notes.append(f"Solver returned {status}; no proposal made.")
        return result

    model = _resolve_without_small_trades(problem, model)
    result.status = "optimal"
    result.objective = float(model.problem.value)

    # Constraint labels come from the solved model (before small trades are dropped).
    for cid, (c, cons, slack) in model.user.items():
        amount = float(slack.value) if slack is not None and slack.value is not None else 0.0
        dual = _dual(cons[-1:] if c.type == "max_cvar" else cons)  # CVaR: only the limit row
        label = "relaxed" if amount > TOL else ("binding" if dual > TOL else "satisfied")
        result.constraints.append(ConstraintStatus(cid, c.type, c.hard, label, round(amount, 6), dual, c.description))

    x, notes = _round_trades(model, problem)
    result.notes += notes
    pos = {t: i for i, t in enumerate(model.tickers)}
    weights = np.zeros(len(model.tickers))
    for j, (aid, t) in enumerate(model.slots):
        weights[pos[t]] += x[j]
        result.account_targets.setdefault(aid, {})[t] = round(x[j] * model.V, 2)
        trade = (x[j] - model.x0[j]) * model.V
        if t != CASH and abs(trade) >= max(problem.min_trade, 0.5):  # 0.5: ignore solver noise
            tax = -trade * model.theta[j] if trade < 0 else 0.0
            result.trades.append(TradeLine(aid, t, round(trade, 2), round(tax, 2)))

    result.weights = {t: round(float(weights[i]), 6) for t, i in pos.items()}
    result.turnover = round(sum(abs(tr.dollars) for tr in result.trades) / model.V, 6)
    result.est_tax = round(sum(tr.est_tax for tr in result.trades), 2)
    result.expected_return, result.volatility, result.cvar = _metrics(problem, model.tickers, weights)

    # Re-check hard constraints after rounding small trades away.
    for cs in result.constraints:
        c = next(k for k in problem.constraints if k.id == cs.id)
        if c.hard and check_constraint(c, result.weights, result.turnover, result.est_tax, problem) > 1e-4:
            cs.status = "violated"
            result.notes.append(f"Constraint {cs.id} is violated after dropping trades under ${problem.min_trade:g}.")
    return result


def minimal_conflict(problem: OptimizationProblem) -> list[str]:
    """Deletion filter over hard constraints: drop each one; keep it out if the rest stay infeasible.

    What remains is a minimal set of hard constraints that cannot all hold (removing any one makes it feasible).
    """
    hard = [c.id for c in problem.constraints if c.hard]
    soft = {c.id for c in problem.constraints if not c.hard}
    keep = list(hard)
    for cid in hard:
        trial = set(keep) - {cid}
        if _solve(_build(problem, trial | soft)) in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
            keep.remove(cid)
    return keep
