"""Position sizing checked against hand-derived values.

Same reference portfolio as test_optimize.py: A, B, C with mu = 6/4/2%, diagonal variances 0.04/0.0225/0.01,
lambda = 3, $100k starting in cash. Unconstrained optimum: A 0.25, B 0.2963, C 0.3333, cash 0.1204.
"""

import numpy as np
import pandas as pd
import pytest

from app.report.sizing import (
    near_optimal_range,
    risk_contributions,
    size_by_confidence,
    size_security,
    sizing_waterfall,
    staging_plan,
    stress_loss,
    to_position_sizing,
)
from app.schemas import AgentName, LimitingFactor, PositionSizing, View
from app.tools.black_litterman import market_weights
from app.tools.optimize import CASH, AccountInput, OptConstraint, OptimizationProblem, optimize

T = ["A", "B", "C"]
MU = pd.Series([0.06, 0.04, 0.02], index=T)
COV = pd.DataFrame(np.diag([0.04, 0.0225, 0.01]), index=T, columns=T)
W_A, W_B = 0.25, 0.04 / 0.135


def problem(constraints=(), mu=MU):
    accounts = [AccountInput(id="ira", holdings={CASH: 100_000})]
    return OptimizationProblem(mu, COV, accounts, list(constraints), risk_aversion=3.0, turnover_penalty=0.0)


def solved(constraints=()):
    p = problem(constraints)
    return p, optimize(p)


# --- personal-finance checks -------------------------------------------------------


def test_risk_contributions_hand_values():
    rc = risk_contributions({"A": 0.5, "B": 0.5, CASH: 0.0}, COV.loc[["A", "B"], ["A", "B"]])
    # total variance 0.04*0.25 + 0.0225*0.25 = 0.015625 -> A 0.01/0.015625 = 0.64, B 0.36
    assert rc == pytest.approx({"A": 0.64, "B": 0.36})


def test_stress_loss_uses_the_worse_drawdown():
    assert stress_loss(10_000, 0.20, 0.35) == pytest.approx(3_500)
    assert stress_loss(10_000, 0.20, None) == pytest.approx(2_000)
    assert stress_loss(10_000, None, None) == 0


@pytest.mark.parametrize(
    "amount, surplus, expected",
    [
        (4500, 1500, [1500, 1500, 1500]),
        (4000, 1500, [1500, 1500, 1000]),
        (10_000, 1500, None),  # 7 months > 3-month limit
        (4500, 0, None),
    ],
)
def test_staging_plan(amount, surplus, expected):
    plan = staging_plan(amount, surplus)
    assert (None if plan is None else [p["usd"] for p in plan]) == expected


# --- range and waterfall -----------------------------------------------------------------


def test_near_optimal_range_hand_value():
    # Only C's deviation d costs anything: lambda * var_C * d^2 = 0.03 d^2.
    # f* = sum mu^2 / (4 lambda var) = 0.0167593; 1% of it -> d = sqrt(0.000167593 / 0.03) = 0.074742.
    p, res = solved()
    lo, hi = near_optimal_range(p, res, "C")
    assert lo == pytest.approx(1 / 3 - 0.074742, abs=2e-4)
    assert hi == pytest.approx(1 / 3 + 0.074742, abs=2e-4)
    lo0, hi0 = near_optimal_range(p, res, "C", epsilon=0.0)
    assert lo0 == pytest.approx(1 / 3, abs=1e-3) and hi0 == pytest.approx(1 / 3, abs=1e-3)


def test_unconstrained_size_is_set_by_the_optimizer():
    # Investable cap: others fixed, C can take all remaining cash: 1 - 0.25 - 0.2963 = 0.4537.
    # Risk budget 25%: 0.01 v^2 <= 0.25 (0.0025 + 0.0019753 + 0.01 v^2) -> v <= 0.38623.
    p, res = solved()
    d = size_security(p, res, "C", monthly_expenses=5_000, investable_cash=50_000)
    caps = {r.factor: r.cap_usd for r in d.waterfall}
    assert caps[LimitingFactor.INVESTABLE_CASH] == pytest.approx((1 - W_A - W_B) * 100_000, abs=5)
    assert d.max_allowed_usd == pytest.approx(38_623, abs=5)
    assert d.target_usd == pytest.approx(33_333.33, abs=2)
    assert d.limiting_factor == LimitingFactor.OPTIMIZER  # target is below every cap
    assert not any(r.binding for r in d.waterfall)
    assert d.months_of_expenses == pytest.approx(6.67, abs=0.01)
    assert d.pct_of_investable == pytest.approx(0.6667, abs=1e-3)


def test_position_cap_is_the_binding_row():
    p, res = solved([OptConstraint("cap-C", "max_weight", 0.2, tickers=["C"], description="Single-position cap")])
    d = size_security(p, res, "C", monthly_expenses=5_000)
    assert [round(r.cap_usd) for r in d.waterfall] == [45_370, 38_623, 20_000]  # loosest first
    assert d.waterfall[-1].binding and d.waterfall[-1].name == "Single-position cap"
    assert (d.limiting_factor, d.limiting_constraint_id) == (LimitingFactor.POSITION_CAP, "cap-C")
    assert d.max_allowed_usd == pytest.approx(20_000, abs=2)


def test_lookthrough_cap_counts_the_fund_already_held():
    # Fund A holds 40% C: with A fixed at its optimum a*, C alone may reach 0.2 - 0.4 a*.
    lt = OptConstraint("lt", "lookthrough_cap", 0.2, exposures={"C": {"C": 1.0, "A": 0.4}})
    p, res = solved([lt])
    d = size_security(p, res, "C", monthly_expenses=5_000)
    expected = (0.2 - 0.4 * res.weights["A"]) * 100_000
    row = next(r for r in d.waterfall if r.constraint_id == "lt")
    assert row.cap_usd == pytest.approx(expected, abs=5)
    assert d.limiting_factor == LimitingFactor.EXPOSURE_CAP


def test_factor_override_and_irrelevant_constraints():
    cap = OptConstraint("veto-1", "max_weight", 0.2, tickers=["C"])
    other = OptConstraint("cap-A", "max_weight", 0.9, tickers=["A"])  # does not involve C
    p, res = solved([cap, other])
    rows = sizing_waterfall(p, res, "C", factor_overrides={"veto-1": LimitingFactor.RISK_VETO})
    assert "cap-A" not in {r.constraint_id for r in rows}
    assert rows[-1].factor == LimitingFactor.RISK_VETO


# --- confidence, schema mapping ------------------------------------------------------------


def test_size_grows_with_view_confidence():
    w = market_weights({"A": 500, "B": 300, "C": 200})
    v = View(
        id="eq-A",
        kind="absolute",
        long=["A"],
        expected_return=0.05,
        confidence=0.4,
        rationale="test",
        source_agent=AgentName.EQUITY_ANALYST,
    )
    sizes = size_by_confidence(problem(), COV, w, [v], "A", risk_aversion=2.5)
    assert sizes["none"] < sizes["current"] < sizes["high"]


def test_maps_onto_position_sizing_schema():
    p, res = solved([OptConstraint("cap-C", "max_weight", 0.2, tickers=["C"])])
    d = size_security(p, res, "C", monthly_expenses=5_000, loss_2022=0.18, worst_drawdown=0.25)
    ps = to_position_sizing(d)
    assert isinstance(ps, PositionSizing)
    assert ps.stress_loss_dollars == pytest.approx(5_000, abs=1)  # 20,000 x 25%
    assert ps.limiting_factor == LimitingFactor.POSITION_CAP
    assert "4.0 months of expenses" in ps.explanation and "$5,000" in ps.explanation


def test_sizing_needs_an_optimal_result():
    p, res = solved(
        [
            OptConstraint("cap-A", "max_weight", 0.5, tickers=["A"]),
            OptConstraint("min-A", "group_bounds", tickers=["A"], lower=0.9),
        ]
    )
    with pytest.raises(ValueError):
        size_security(p, res, "A", monthly_expenses=5_000)
