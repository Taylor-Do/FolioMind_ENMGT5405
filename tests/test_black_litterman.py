"""Black-Litterman checked against the closed-form formula and hand-computed values.

Reference setup: three assets with a diagonal annual covariance (vol 20%, 15%, 10%), market weights 50/30/20,
delta = 2.5, tau = 0.05. Prior Pi = delta * Sigma * w:
    A: 2.5 * 0.04   * 0.5 = 0.05
    B: 2.5 * 0.0225 * 0.3 = 0.016875
    C: 2.5 * 0.01   * 0.2 = 0.005
"""

import numpy as np
import pandas as pd
import pytest

from app.schemas import AgentName, View
from app.tools.black_litterman import (
    bl_posterior,
    build_view_matrix,
    cap_view,
    implied_risk_aversion,
    ledoit_wolf_cov,
    market_prior,
    market_weights,
)

TICKERS = ["A", "B", "C"]
COV = pd.DataFrame(np.diag([0.04, 0.0225, 0.01]), index=TICKERS, columns=TICKERS)
W = market_weights({"A": 500, "B": 300, "C": 200})


def view(id_="v1", kind="absolute", long=("A",), short=(), ret=0.03, conf=0.4):
    return View(
        id=id_,
        kind=kind,
        long=list(long),
        short=list(short),
        expected_return=ret,
        confidence=conf,
        rationale="test",
        source_agent=AgentName.EQUITY_ANALYST,
    )


def closed_form(cov, prior, P, Q, omega, tau):
    ts_inv = np.linalg.inv(tau * cov)
    o_inv = np.linalg.inv(omega)
    return np.linalg.solve(ts_inv + P.T @ o_inv @ P, ts_inv @ prior + P.T @ o_inv @ Q)


# --- inputs -------------------------------------------------------------------


def test_market_weights_normalize_and_reject_bad_input():
    assert W.tolist() == pytest.approx([0.5, 0.3, 0.2])
    with pytest.raises(ValueError):
        market_weights({"A": 0, "B": 0})


def test_market_prior_hand_values():
    prior = market_prior(COV, W, risk_aversion=2.5)
    assert prior.tolist() == pytest.approx([0.05, 0.016875, 0.005])


def test_ledoit_wolf_is_annualized_symmetric_and_positive_definite():
    rng = np.random.default_rng(7)
    returns = pd.DataFrame(rng.normal(0.0003, 0.01, (750, 3)), columns=TICKERS)
    cov = ledoit_wolf_cov(returns)
    assert list(cov.index) == TICKERS
    assert np.allclose(cov, cov.T)
    assert np.all(np.linalg.eigvalsh(cov) > 0)
    # Daily vol 1% -> annual variance about 0.0252; shrinkage keeps the diagonal close.
    assert np.diag(cov) == pytest.approx([0.0252] * 3, rel=0.15)


def test_implied_risk_aversion_matches_formula():
    rng = np.random.default_rng(1)
    prices = pd.Series(100 * np.cumprod(1 + rng.normal(0.0005, 0.01, 1000)))
    r = prices.pct_change().dropna()
    expected = (r.mean() * 252 - 0.02) / (r.var() * 252)
    assert implied_risk_aversion(prices, risk_free_rate=0.02) == pytest.approx(expected, rel=1e-6)


# --- views ----------------------------------------------------------------------


def test_views_are_capped_by_config():
    v = cap_view(view(ret=0.30, conf=0.95))
    assert (v.expected_return, v.confidence) == (0.15, 0.8)
    assert cap_view(view(ret=-0.40)).expected_return == -0.15
    same = view()
    assert cap_view(same) is same


def test_absolute_view_is_excess_over_the_market_and_relative_view_is_long_minus_short():
    vm = build_view_matrix([view(), view("v2", "relative", ("A", "B"), ("C",), 0.02)], TICKERS, W)
    assert vm.P[0].tolist() == pytest.approx([0.5, -0.3, -0.2])  # e_A - w_mkt
    assert vm.P[1].tolist() == pytest.approx([0.5, 0.5, -1.0])
    assert vm.Q.tolist() == [0.03, 0.02]


def test_unusable_views_are_dropped_with_a_reason():
    vm = build_view_matrix([view("x", long=("ZZZ",)), view("z", conf=0.0)], TICKERS, W)
    assert vm.used == []
    assert "ZZZ" in vm.dropped["x"] and vm.dropped["z"] == "zero confidence"


# --- posterior --------------------------------------------------------------------


def test_no_views_posterior_equals_prior():
    res = bl_posterior(COV, W, [], risk_aversion=2.5, tau=0.05)
    assert res.posterior.equals(res.prior)
    assert (res.view_impact == 0).all()


def test_posterior_matches_closed_form():
    views = [view(ret=0.03, conf=0.4), view("v2", "relative", ("B",), ("C",), 0.02, 0.6)]
    res = bl_posterior(COV, W, views, risk_aversion=2.5, tau=0.05)
    expected = closed_form(COV.to_numpy(), res.prior.to_numpy(), res.views.P, res.views.Q, res.omega, 0.05)
    assert res.posterior.to_numpy() == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("conf", [0.2, 0.4, 0.8])
def test_idzorek_confidence_moves_view_that_fraction_of_the_way(conf):
    # A view says A beats the market by 3%. The prior already has A beating it by
    # P.Pi = 0.05 - (0.5*0.05 + 0.3*0.016875 + 0.2*0.005) = 0.05 - 0.0310625 = 0.0189375.
    res = bl_posterior(COV, W, [view(ret=0.03, conf=conf)], risk_aversion=2.5, tau=0.05)
    p = res.views.P[0]
    prior_gap = p @ res.prior.to_numpy()
    assert prior_gap == pytest.approx(0.0189375, abs=1e-9)
    moved = p @ res.posterior.to_numpy() - prior_gap
    assert moved == pytest.approx(conf * (0.03 - prior_gap), rel=1e-6)


def test_bullish_view_raises_that_asset_and_sources_are_kept():
    res = bl_posterior(COV, W, [view(ret=0.10, conf=0.5)], risk_aversion=2.5, tau=0.05)
    assert res.view_impact["A"] > 0
    assert res.sources[0].name == "black_litterman"
    assert "1 view(s) used" in res.sources[0].detail
