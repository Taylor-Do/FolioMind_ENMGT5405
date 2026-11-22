"""Evaluation baselines and the Black-Litterman view ablation. Owner: Anastasia Patrikiadou (support task for
Anjana's eval harness). Design spec §5.3.

Every baseline is applied to the SAME money as FolioMind: the investment accounts after the cash-flow engine has
set aside the emergency fund and near-term purchases (agents/optimizer.build_accounts). All are scored on one
common set of market inputs, so differences come from the allocation, not from the data.

Baselines (spec §5.3, "honest investment baselines" + ablation A + the view ablation):
    do_nothing         current portfolio, investable cash left idle
    target_date        100% in the target-date fund whose vintage is closest to today + horizon
    three_fund         VTI / VXUS / BND at age-appropriate weights: bonds = age%, stocks 60/40 US/international
    sixty_forty        60% VTI / 40% BND
    rule_based         ablation A: same deterministic screens and optimizer, Black-Litterman prior only (no views),
                       formulation from rules (no LLM), no negotiation loop
    bl_with_views      same as rule_based but WITH the agents' Views: the pair (rule_based, bl_with_views) isolates
                       what the Equity Analyst / Vehicle Scout views change (with no views the two are identical)
    tax_unaware        the optimizer with tax per dollar sold set to 0; its tax is then measured with the real
                       rates (spec §5.2 "tax and turnover vs. a tax-unaware optimizer")
    foliomind          the graph's final proposal, when the state has one

Fixed-weight baselines (target_date, three_fund, sixty_forty) are reached with the cheapest trades: a small LP
with the target weights as equality constraints chooses which accounts to trade in (selling inside IRAs first,
since that is tax-free). This is the most favourable way to implement a baseline, so the comparison is fair to it.

Each result reports expected excess return under the market prior (the neutral yardstick) and under the views,
volatility, one-quarter CVaR 95% vs. the user's drawdown tolerance (the optimizer's convex proxy), turnover,
estimated tax (real rates, highest-cost lots first), and which hard constraints the allocation breaks.

Walk-forward backtests (estimation through 2021, test 2022-2025) need recorded price history; `backtest_stats`
computes the statistics once a returns frame is available. Backtests are a sanity check, not evidence of future
returns (look-ahead and survivorship bias; spec "Backtest honesty").

Usage:  python -m eval.baselines [--csv eval/results/baselines.csv]
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from app.agents.optimizer import build_accounts, build_run, map_constraints, rule_formulation, universe
from app.config import load_config
from app.schemas import FolioState
from app.tools.black_litterman import bl_posterior
from app.tools.market_inputs import MarketInputs, as_of_date, load_market_inputs
from app.tools.optimize import (
    CASH,
    AccountInput,
    OptConstraint,
    OptimizationProblem,
    OptimizationResult,
    TradeLine,
    check_constraint,
    historical_cvar,
    optimize,
)

BASELINES = (
    "do_nothing",
    "target_date",
    "three_fund",
    "sixty_forty",
    "rule_based",
    "bl_with_views",
    "tax_unaware",
    "foliomind",
)
LABELS = {
    "do_nothing": "Do nothing (current portfolio)",
    "target_date": "Target-date fund",
    "three_fund": "Three-fund (age in bonds)",
    "sixty_forty": "60/40",
    "rule_based": "Rule-based pipeline (BL prior, no views)",
    "bl_with_views": "Black-Litterman with agent views",
    "tax_unaware": "Tax-unaware optimizer",
    "foliomind": "FolioMind (final proposal)",
}
US, INTL, BONDS = "VTI", "VXUS", "BND"


@dataclass
class BaselineResult:
    name: str
    weights: dict[str, float]  # ticker -> weight of the investable portfolio (incl. CASH)
    trades: list[TradeLine] = field(default_factory=list)
    expected_return_prior: float = 0.0  # Black-Litterman prior (market-implied), excess over cash
    expected_return_views: float = 0.0  # posterior with the agents' views (equals prior without views)
    volatility: float = 0.0
    cvar_95: float | None = None  # one-quarter scenario loss, decimal
    drawdown_tolerance: float = 0.0
    turnover: float = 0.0
    est_tax: float = 0.0
    violated: list[str] = field(default_factory=list)  # hard constraints broken (user + risk + veto)
    violated_user: list[str] = field(default_factory=list)  # ...of which the user's own
    notes: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return LABELS.get(self.name, self.name)

    @property
    def within_tolerance(self) -> bool | None:
        return None if self.cvar_95 is None else self.cvar_95 <= self.drawdown_tolerance + 1e-6

    @property
    def goals_met(self) -> bool:
        return not self.violated_user

    def row(self, persona_id: str = "") -> dict:
        """Flat dict for CSV / dataframes in the eval harness."""
        return {
            "persona": persona_id,
            "baseline": self.name,
            "label": self.label,
            "expected_return_prior": round(self.expected_return_prior, 6),
            "expected_return_views": round(self.expected_return_views, 6),
            "volatility": round(self.volatility, 6),
            "cvar_95_quarter": None if self.cvar_95 is None else round(self.cvar_95, 6),
            "drawdown_tolerance": self.drawdown_tolerance,
            "within_tolerance": self.within_tolerance,
            "turnover": round(self.turnover, 6),
            "est_tax": round(self.est_tax, 2),
            "trades": len(self.trades),
            "goals_met": self.goals_met,
            "violated": ";".join(self.violated),
            "weights": ";".join(f"{t}={w:.4f}" for t, w in sorted(self.weights.items()) if w > 5e-5),
            "notes": " | ".join(self.notes),
        }


# ---------------------------------------------------------------------------
# Fixed-weight baselines
# ---------------------------------------------------------------------------


def target_date_fund(target_year: int) -> tuple[str, int]:
    """(ticker, vintage) of the universe's target-date fund with the vintage closest to `target_year`."""
    funds = [
        (item["ticker"], int(item["target_year"]))
        for item in load_config("universe")["asset_classes"]["target_date"]["instruments"]
        if "target_year" in item
    ]
    if not funds:
        raise ValueError("No target-date funds with a target_year in config/universe.yaml")
    return min(funds, key=lambda f: (abs(f[1] - target_year), f[1]))


def three_fund_weights(age: int) -> dict[str, float]:
    """'Age in bonds': bonds = age% (capped at 90%), stocks split 60/40 between US and international."""
    bonds = min(0.9, max(0.0, age / 100))
    stocks = 1 - bonds
    return {US: round(stocks * 0.6, 6), INTL: round(stocks * 0.4, 6), BONDS: round(bonds, 6)}


SIXTY_FORTY = {US: 0.6, BONDS: 0.4}


def rebalance_to(
    target: dict[str, float], accounts: list[AccountInput], inputs: MarketInputs, turnover_penalty: float = 0.001
) -> OptimizationResult:
    """Cheapest trades (tax + turnover) that reach `target` aggregate weights; leftover weight stays in cash."""
    tickers = inputs.tickers
    goal = {t: target.get(t, 0.0) for t in tickers}
    goal[CASH] = max(0.0, 1.0 - sum(goal.values()))
    constraints = [OptConstraint(f"target-{t}", "group_bounds", tickers=[t], lower=w, upper=w) for t, w in goal.items()]
    problem = OptimizationProblem(
        expected_returns=pd.Series(0.0, index=tickers),
        cov=inputs.cov,
        accounts=accounts,
        constraints=constraints,
        risk_aversion=0.0,
        turnover_penalty=turnover_penalty,
        min_trade=0.0,  # reach the target exactly; small trades are part of the baseline
    )
    return optimize(problem)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


@dataclass
class _Context:
    state: FolioState
    inputs: MarketInputs
    accounts: list[AccountInput]
    hard: list[OptConstraint]
    user_ids: set[str]
    scoring_problem: OptimizationProblem
    prior: pd.Series
    posterior: pd.Series
    theta: dict[tuple[str, str], float]  # (account, ticker) -> real tax per dollar sold
    tolerance: float


def _context(state: FolioState, extra_tickers: list[str]) -> _Context:
    from app.agents.optimizer import collect_views

    views = collect_views(state)
    tickers = list(dict.fromkeys(universe(state, state.constraints, views) + extra_tickers))
    inputs = load_market_inputs(tickers)
    accounts, _ = build_accounts(state, inputs)
    opt, _ = map_constraints(state, state.constraints, inputs, accounts)
    hard = [c for c in opt if c.hard]
    prior_bl = bl_posterior(inputs.cov, inputs.market_weights, [])
    post_bl = bl_posterior(inputs.cov, inputs.market_weights, views)
    # The user's own tolerance (not a limit the Risk agent tightened during negotiation).
    dd = [
        c.value
        for c in state.constraints
        if c.kind == "max_drawdown" and c.value is not None and c.source in ("user", "default")
    ]
    scoring = OptimizationProblem(
        expected_returns=prior_bl.posterior,
        cov=inputs.cov,
        accounts=accounts,
        constraints=hard,
        scenarios=inputs.scenarios,
    )
    theta = {(a.id, t): r for a in accounts for t, r in a.sell_tax_rate.items()}
    return _Context(
        state=state,
        inputs=inputs,
        accounts=accounts,
        hard=hard,
        user_ids={c.id for c in state.constraints if c.source == "user"},
        scoring_problem=scoring,
        prior=prior_bl.posterior,
        posterior=post_bl.posterior,
        theta=theta,
        tolerance=min(dd) if dd else state.profile.max_drawdown_tolerance,
    )


def _score(ctx: _Context, name: str, weights: dict[str, float], trades: list[TradeLine], notes=None) -> BaselineResult:
    V = sum(v for a in ctx.accounts for v in a.holdings.values())
    tickers = ctx.inputs.tickers
    w = np.array([weights.get(t, 0.0) for t in tickers])
    cov = ctx.inputs.cov.reindex(index=tickers, columns=tickers).to_numpy()
    losses = -ctx.inputs.scenarios.reindex(columns=tickers).fillna(0.0).to_numpy() @ w
    # Real tax on every sale, whatever the baseline assumed when choosing trades.
    tax = sum(-tr.dollars * ctx.theta.get((tr.account_id, tr.ticker), 0.0) for tr in trades if tr.dollars < 0)
    turnover = sum(abs(tr.dollars) for tr in trades) / V if V else 0.0
    violated = [c.id for c in ctx.hard if check_constraint(c, weights, turnover, tax, ctx.scoring_problem) > 1e-4]
    return BaselineResult(
        name=name,
        weights={t: round(v, 6) for t, v in weights.items() if abs(v) > 5e-7},
        trades=trades,
        expected_return_prior=float(ctx.prior.reindex(tickers).fillna(0.0).to_numpy() @ w),
        expected_return_views=float(ctx.posterior.reindex(tickers).fillna(0.0).to_numpy() @ w),
        volatility=float(np.sqrt(max(0.0, w @ cov @ w))),
        cvar_95=historical_cvar(losses, 0.95),
        drawdown_tolerance=ctx.tolerance,
        turnover=turnover,
        est_tax=round(tax, 2),
        violated=violated,
        violated_user=[c for c in violated if c in ctx.user_ids],
        notes=list(notes or []),
    )


def _current_weights(accounts: list[AccountInput]) -> dict[str, float]:
    total: dict[str, float] = {}
    for a in accounts:
        for t, v in a.holdings.items():
            total[t] = total.get(t, 0.0) + v
    V = sum(total.values()) or 1.0
    return {t: v / V for t, v in total.items()}


def _fixed(ctx: _Context, name: str, target: dict[str, float], notes: list[str]) -> BaselineResult:
    res = rebalance_to(target, ctx.accounts, ctx.inputs)
    if res.status != "optimal":
        return _score(ctx, name, _current_weights(ctx.accounts), [], [*notes, f"Rebalance failed: {res.status}"])
    return _score(ctx, name, res.weights, res.trades, notes)


def _optimized(ctx: _Context, name: str, state: FolioState, notes: list[str], tax_aware: bool = True) -> BaselineResult:
    objective = rule_formulation(state, [], state.constraints).objective
    run = build_run(state, objective=objective)  # rules formulation, no LLM, one round (no veto loop)
    problem = run.problem
    if not tax_aware:
        problem = replace(problem, accounts=[replace(a, sell_tax_rate={}) for a in problem.accounts])
        res = optimize(problem)
    else:
        res = run.result
    if res.status != "optimal":
        return _score(
            ctx,
            name,
            _current_weights(ctx.accounts),
            [],
            [*notes, f"No feasible allocation: {', '.join(res.conflicting)}"],
        )
    return _score(ctx, name, res.weights, res.trades, [*notes, f"Objective: {objective} (rules)"])


def compare(state: FolioState, include: tuple[str, ...] = BASELINES) -> list[BaselineResult]:
    """Score every baseline for one persona. `state` should be a graph state after research (or a final state)."""
    return compare_with_context(state, include)[1]


def compare_with_context(
    state: FolioState, include: tuple[str, ...] = BASELINES, extra_tickers: tuple[str, ...] = ()
) -> tuple[_Context, list[BaselineResult]]:
    """`compare`, plus the shared scoring context. `extra_tickers` widens the common universe (the dashboard
    scores every curated alternative on the same inputs as the baselines)."""
    p = state.profile
    target_year = as_of_date().year + p.investment_horizon_years
    tdf, vintage = target_date_fund(target_year)
    ctx = _context(state, [US, INTL, BONDS, tdf, *extra_tickers])
    out = []
    for name in include:
        if name == "do_nothing":
            out.append(_score(ctx, name, _current_weights(ctx.accounts), [], ["Investable cash stays in cash."]))
        elif name == "target_date":
            note = f"{tdf} (vintage {vintage}) for a target year of {target_year}"
            if abs(vintage - target_year) > 5:
                note += f"; nearest vintage in the universe is {abs(vintage - target_year)} years off"
            out.append(_fixed(ctx, name, {tdf: 1.0}, [note]))
        elif name == "three_fund":
            out.append(_fixed(ctx, name, three_fund_weights(p.age), [f"Bonds = age ({p.age}%), stocks 60/40 US/intl"]))
        elif name == "sixty_forty":
            out.append(_fixed(ctx, name, SIXTY_FORTY, ["60% VTI / 40% BND"]))
        elif name == "rule_based":
            no_views = _without_views(state)
            out.append(_optimized(ctx, name, no_views, ["Black-Litterman prior only (no agent views)"]))
        elif name == "bl_with_views":
            from app.agents.optimizer import collect_views

            n = len(collect_views(state))
            out.append(_optimized(ctx, name, state, [f"{n} agent view(s)"]))
        elif name == "tax_unaware":
            out.append(_optimized(ctx, name, state, ["Tax ignored when choosing trades"], tax_aware=False))
        elif name == "foliomind" and state.proposal is not None and state.proposal.objective != "none":
            out.append(_foliomind(ctx, state))
    return ctx, out


def _without_views(state: FolioState) -> FolioState:
    reports = [r.model_copy(update={"views": []}) for r in state.equity_reports]
    shortlist = state.vehicle_shortlist.model_copy(update={"views": []}) if state.vehicle_shortlist else None
    return state.model_copy(update={"equity_reports": reports, "vehicle_shortlist": shortlist})


def _foliomind(ctx: _Context, state: FolioState) -> BaselineResult:
    p = state.proposal
    trades = [
        TradeLine(t.account_id, t.ticker, t.dollars if t.action == "buy" else -t.dollars, t.est_tax_cost)
        for t in p.trades
    ]
    return _score(ctx, "foliomind", dict(p.target_weights), trades, [f"Round {p.round}, objective {p.objective}"])


# ---------------------------------------------------------------------------
# Walk-forward backtest statistics (needs recorded history)
# ---------------------------------------------------------------------------


def backtest_stats(weights: dict[str, float], daily_returns: pd.DataFrame, periods_per_year: int = 252) -> dict:
    """Buy-and-hold-with-daily-rebalance stats of fixed `weights` over `daily_returns` (CASH earns 0)."""
    cols = [t for t in weights if t != CASH]
    r = daily_returns.reindex(columns=cols).fillna(0.0).to_numpy() @ np.array([weights[t] for t in cols])
    wealth = np.cumprod(1 + r)
    years = len(r) / periods_per_year
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    return {
        "annual_return": float(wealth[-1] ** (1 / years) - 1) if years > 0 else 0.0,
        "annual_volatility": float(np.std(r, ddof=1) * np.sqrt(periods_per_year)) if len(r) > 1 else 0.0,
        "max_drawdown": float(np.max(1 - wealth / peak)),
        "total_return": float(wealth[-1] - 1),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    from app.fixtures import list_personas, load_persona
    from app.graph.build import run

    parser = argparse.ArgumentParser(description="Score FolioMind against the spec §5.3 baselines.")
    parser.add_argument("--csv", help="write one row per persona x baseline to this file")
    parser.add_argument("--persona", action="append", help="persona id (repeatable); default: all")
    args = parser.parse_args(argv)

    rows = []
    for pid in args.persona or list_personas():
        state = run(load_persona(pid))
        for res in compare(state):
            rows.append(res.row(pid))
            flag = "ok " if res.goals_met else "BREAKS " + ",".join(res.violated_user)
            print(
                f"{pid:22s} {res.name:14s} E[r]={res.expected_return_prior:6.2%} vol={res.volatility:6.2%} "
                f"CVaR={res.cvar_95:6.2%}/{res.drawdown_tolerance:.0%} turnover={res.turnover:5.2f} "
                f"tax=${res.est_tax:>9,.0f}  {flag}"
            )
    if args.csv and rows:
        from pathlib import Path

        path = Path(args.csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
