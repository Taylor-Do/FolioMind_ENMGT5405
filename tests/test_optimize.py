"""cvxpy optimizer checked against hand-derived optima.

Reference setup: assets A, B, C with mu = 6%, 4%, 2% and a diagonal covariance (variances 0.04, 0.0225, 0.01),
lambda = 3, no trading cost, $100k starting in cash in one IRA. With a riskless cash asset and separable risk,
the optimum is w_i = mu_i / (2 lambda sigma_i^2): A 0.25, B 0.2963, C 0.3333, cash 0.1204.
"""

import numpy as np
import pandas as pd
import pytest

from app.tools.optimize import (
    CASH,
    AccountInput,
    OptConstraint,
    OptimizationProblem,
    historical_cvar,
    optimize,
)

T = ["A", "B", "C"]
MU = pd.Series([0.06, 0.04, 0.02], index=T)
COV = pd.DataFrame(np.diag([0.04, 0.0225, 0.01]), index=T, columns=T)
OPT = {"A": 0.25, "B": 0.04 / 0.135, "C": 0.02 / 0.06}


def problem(constraints=(), accounts=None, **kw):
    accounts = accounts or [AccountInput(id="ira", holdings={CASH: 100_000})]
    args = dict(risk_aversion=3.0, turnover_penalty=0.0, min_trade=0.0) | kw
    return OptimizationProblem(MU, COV, accounts, list(constraints), **args)


def status(res, cid):
    return next(c for c in res.constraints if c.id == cid)


def test_unconstrained_matches_closed_form():
    res = optimize(problem())
    assert res.status == "optimal"
    for t, w in OPT.items():
        assert res.weights[t] == pytest.approx(w, abs=1e-5)
    assert res.weights[CASH] == pytest.approx(1 - sum(OPT.values()), abs=1e-5)
    assert res.expected_return == pytest.approx(sum(MU[t] * w for t, w in OPT.items()), abs=1e-6)
    assert {tr.ticker for tr in res.trades} == set(T) and all(tr.dollars > 0 for tr in res.trades)


def test_position_cap_binds_with_hand_dual():
    res = optimize(problem([OptConstraint("cap-C", "max_weight", 0.2, tickers=["C"])]))
    assert res.weights["C"] == pytest.approx(0.2, abs=1e-6)
    assert res.weights["A"] == pytest.approx(0.25, abs=1e-5)  # separable: others unchanged
    s = status(res, "cap-C")
    assert s.status == "binding"
    assert s.dual == pytest.approx(0.02 - 2 * 3 * 0.01 * 0.2, abs=1e-5)  # marginal value = 0.008


def test_slack_constraint_is_satisfied_not_binding():
    res = optimize(problem([OptConstraint("cap-A", "max_weight", 0.9, tickers=["A"])]))
    assert status(res, "cap-A").status == "satisfied"


def test_exclusion_and_liquidity_bucket():
    res = optimize(
        problem(
            [
                OptConstraint("no-B", "exclude", tickers=["B"]),
                OptConstraint("liquid", "min_group_weight", 0.5, tickers=["C", CASH]),
            ]
        )
    )
    assert res.weights["B"] == pytest.approx(0, abs=1e-6)
    assert res.weights["C"] + res.weights[CASH] >= 0.5 - 1e-6


def test_turnover_limit():
    res = optimize(problem([OptConstraint("turn", "max_turnover", 0.3)]))
    assert res.turnover <= 0.3 + 1e-5
    assert status(res, "turn").status == "binding"


def test_income_yield():
    # Unconstrained yield: 0.01*0.25 + 0.03*0.2963 + 0.05*0.3333 = 2.81% < 3%.
    y = {"A": 0.01, "B": 0.03, "C": 0.05}
    res = optimize(problem([OptConstraint("inc", "min_income_yield", 0.03, yields=y)]))
    assert sum(y[t] * res.weights[t] for t in T) >= 0.03 - 1e-6
    assert status(res, "inc").status == "binding"


def test_lookthrough_cap_counts_fund_holdings():
    # Fund A holds 40% company C. Unconstrained effective C = 0.3333 + 0.4*0.25 = 0.433 > 0.2.
    cap = OptConstraint("lt", "lookthrough_cap", 0.2, exposures={"C": {"C": 1.0, "A": 0.4}})
    res = optimize(problem([cap]))
    assert res.weights["C"] + 0.4 * res.weights["A"] <= 0.2 + 1e-6
    assert status(res, "lt").status == "binding"


def test_cvar_drawdown_proxy():
    # A gains 2% in 95 scenarios and loses 30% in 5: CVaR95 = 0.30 * w_A, so a 3% limit means w_A <= 0.10.
    scen = pd.DataFrame({"A": [0.02] * 95 + [-0.30] * 5, "B": 0.0, "C": 0.0})
    res = optimize(problem([OptConstraint("dd", "max_cvar", 0.03)], scenarios=scen))
    assert res.weights["A"] == pytest.approx(0.10, abs=1e-4)
    assert res.cvar == pytest.approx(0.03, abs=1e-4)
    assert status(res, "dd").status == "binding"
    assert historical_cvar(np.array([0.3, 0.1, 0.0, -0.1]), 0.5) == pytest.approx(0.2)


def test_infeasible_reports_minimal_conflicting_set():
    cons = [
        OptConstraint("cap-A", "max_weight", 0.5, tickers=["A"]),
        OptConstraint("no-C", "exclude", tickers=["C"]),  # irrelevant to the conflict
        OptConstraint("min-A", "group_bounds", tickers=["A"], lower=0.9),
    ]
    res = optimize(problem(cons))
    assert res.status == "infeasible"
    assert res.conflicting == ["cap-A", "min-A"]
    assert res.trades == [] and "cap-A" in res.notes[0]


def test_soft_constraint_is_relaxed_by_the_needed_amount():
    cons = [
        OptConstraint("cap-A", "max_weight", 0.5, hard=False, tickers=["A"]),
        OptConstraint("min-A", "group_bounds", tickers=["A"], lower=0.9),
    ]
    res = optimize(problem(cons))
    assert res.status == "optimal"
    assert status(res, "cap-A").status == "relaxed"
    assert status(res, "cap-A").slack == pytest.approx(0.4, abs=1e-5)
    assert res.relaxed == ["cap-A"]


def tax_accounts(theta):
    return [
        AccountInput("taxable", {"A": 50_000, CASH: 0}, taxable=True, sell_tax_rate={"A": theta}),
        AccountInput("ira", {"A": 50_000}),
    ]


def test_sells_in_ira_first_and_tax_awareness_lowers_tax():
    aware = optimize(problem(accounts=tax_accounts(0.15)))
    unaware = optimize(problem(accounts=tax_accounts(0.0)))

    def sold(res, acct):
        return -sum(tr.dollars for tr in res.trades if tr.account_id == acct and tr.ticker == "A" and tr.dollars < 0)

    assert sold(aware, "ira") == pytest.approx(50_000, rel=1e-4)  # everything free to sell goes first
    assert sold(aware, "taxable") < sold(unaware, "taxable")
    assert aware.est_tax == pytest.approx(0.15 * sold(aware, "taxable"), abs=1)
    for res in (aware, unaware):  # money never moves between accounts
        assert sum(res.account_targets["taxable"].values()) == pytest.approx(50_000, abs=0.5)
        assert sum(res.account_targets["ira"].values()) == pytest.approx(50_000, abs=0.5)


def test_tax_budget():
    res = optimize(problem([OptConstraint("tax", "max_tax_cost", 500)], accounts=tax_accounts(0.15)))
    assert res.est_tax <= 500 + 1


def test_small_trades_are_dropped_and_cash_absorbs_them():
    # Start at the optimum except B is $50 over: the $50 sell is too small to place. The optimizer re-solves with B
    # held where it is (so floors elsewhere still hold), and no trade is proposed.
    holdings = {"A": 25_000, "B": 29_679.63, "C": 33_333.33}
    holdings[CASH] = 100_000 - sum(holdings.values())
    res = optimize(problem(accounts=[AccountInput("ira", holdings)], min_trade=100))
    assert res.trades == []
    assert res.weights["B"] == pytest.approx(0.2967963, abs=1e-6)
    assert sum(res.account_targets["ira"].values()) == pytest.approx(100_000, abs=0.01)


def test_unknown_tickers_are_rejected():
    with pytest.raises(ValueError, match="ZZZ"):
        optimize(problem(accounts=[AccountInput("ira", {"ZZZ": 1000})]))
    with pytest.raises(ValueError, match="outside the universe"):
        optimize(problem([OptConstraint("x", "max_weight", 0.1, tickers=["ZZZ"])]))
