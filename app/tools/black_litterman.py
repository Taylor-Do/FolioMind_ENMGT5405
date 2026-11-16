"""Black-Litterman expected returns from the market prior plus agent Views. Owner: Anastasia Patrikiadou.

Design spec §3.5.1, step 1. Raw historical means are noisy, so we start from the returns the market implicitly
expects and move them only as far as the agents' evidence justifies:

    Pi    = delta * Sigma * w_mkt                                  (market-implied excess returns)
    mu_BL = [(tau Sigma)^-1 + P' Omega^-1 P]^-1 [(tau Sigma)^-1 Pi + P' Omega^-1 Q]

- Sigma: Ledoit-Wolf shrunk covariance of daily returns, annualized (PyPortfolioOpt `CovarianceShrinkage`).
- w_mkt: market reference portfolio, from market capitalizations (or fund assets) of the candidate assets.
- delta: risk aversion (config `black_litterman.risk_aversion`, or implied from a market index).
- P, Q: the Views. Following the View schema and spec Appendix B, `expected_return` is return in excess of
  the market: an "absolute" view on NVDA means "NVDA beats the market reference portfolio by Q"
  (P row = e_NVDA - w_mkt); a "relative" view means "long beats short by Q" (equal weights inside each leg).
- Omega: from each view's confidence with Idzorek's method (PyPortfolioOpt), so a 0.4-confidence view moves
  the posterior about 40% of the way toward what the view alone would imply.

Views are capped (config `views`) before use. With no usable views, mu_BL = Pi exactly, which is what the
"with vs. without agent views" ablation compares. All returns here are annual EXCESS returns (over cash).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pypfopt import black_litterman as pypfopt_bl
from pypfopt import risk_models

from app.config import load_config
from app.schemas import Source, View

TRADING_DAYS = 252


def tool_source(detail: str) -> Source:
    return Source(name="black_litterman", detail=detail)


def _settings() -> dict:
    cfg = load_config("thresholds")
    bl = cfg.get("black_litterman", {})
    caps = cfg.get("views", {})
    return {
        "risk_aversion": float(bl.get("risk_aversion", 2.5)),
        "tau": float(bl.get("tau", 0.05)),
        "max_abs_expected_return": float(caps.get("max_abs_expected_return", 0.15)),
        "max_confidence": float(caps.get("max_confidence", 0.8)),
    }


# ---------------------------------------------------------------------------
# Inputs: covariance, market weights, risk aversion
# ---------------------------------------------------------------------------


def ledoit_wolf_cov(returns: pd.DataFrame) -> pd.DataFrame:
    """Annualized Ledoit-Wolf shrunk covariance from daily returns (one column per ticker)."""
    clean = returns.dropna(how="any")
    if len(clean) < 2 or clean.shape[1] == 0:
        raise ValueError("Need at least two rows of overlapping daily returns")
    shrink = risk_models.CovarianceShrinkage(clean, returns_data=True, frequency=TRADING_DAYS)
    return shrink.ledoit_wolf()


def market_weights(market_caps: Mapping[str, float]) -> pd.Series:
    """Normalize market caps (or fund assets) into reference weights that sum to 1."""
    caps = pd.Series({t: float(v) for t, v in market_caps.items()}, dtype=float)
    if (caps < 0).any() or caps.sum() <= 0:
        raise ValueError("Market caps must be non-negative with a positive total")
    return caps / caps.sum()


def implied_risk_aversion(market_prices: pd.Series, risk_free_rate: float = 0.0) -> float:
    """delta = (market excess return) / (market variance), from daily index prices (e.g. SPY)."""
    return float(
        pypfopt_bl.market_implied_risk_aversion(market_prices, frequency=TRADING_DAYS, risk_free_rate=risk_free_rate)
    )


def market_prior(cov: pd.DataFrame, weights: pd.Series, risk_aversion: float | None = None) -> pd.Series:
    """Pi = delta * Sigma * w_mkt: the excess returns that make the market portfolio optimal."""
    delta = _settings()["risk_aversion"] if risk_aversion is None else risk_aversion
    w = weights.reindex(cov.index).fillna(0.0)
    return delta * cov.dot(w)


# ---------------------------------------------------------------------------
# Views -> P, Q, confidences
# ---------------------------------------------------------------------------


def cap_view(view: View) -> View:
    """Clamp a View's expected return and confidence to the config caps (spec: views are capped before BL)."""
    s = _settings()
    ret = max(-s["max_abs_expected_return"], min(s["max_abs_expected_return"], view.expected_return))
    conf = min(s["max_confidence"], view.confidence)
    if ret == view.expected_return and conf == view.confidence:
        return view
    return view.model_copy(update={"expected_return": ret, "confidence": conf})


@dataclass
class ViewMatrix:
    P: np.ndarray  # (k views x n assets)
    Q: np.ndarray  # (k,)
    confidences: list[float]
    used: list[View]
    dropped: dict[str, str] = field(default_factory=dict)  # view id -> reason


def build_view_matrix(views: list[View], tickers: list[str], weights: pd.Series) -> ViewMatrix:
    """Turn capped Views into P and Q. Views on tickers outside `tickers`, or with zero confidence, are dropped."""
    index = {t: i for i, t in enumerate(tickers)}
    w = weights.reindex(tickers).fillna(0.0).to_numpy()
    rows, q, conf, used, dropped = [], [], [], [], {}
    for raw in views:
        v = cap_view(raw)
        missing = [t for t in v.long + v.short if t not in index]
        if missing:
            dropped[v.id] = f"tickers not in the optimization universe: {', '.join(missing)}"
            continue
        if v.confidence <= 0:
            dropped[v.id] = "zero confidence"
            continue
        row = np.zeros(len(tickers))
        for t in v.long:
            row[index[t]] += 1.0 / len(v.long)
        if v.kind == "relative":
            for t in v.short:
                row[index[t]] -= 1.0 / len(v.short)
        else:  # absolute: excess over the market reference portfolio
            row -= w
        if np.allclose(row, 0):
            dropped[v.id] = "view has no net exposure (e.g. on the whole market)"
            continue
        rows.append(row)
        q.append(v.expected_return)
        conf.append(v.confidence)
        used.append(v)
    P = np.array(rows) if rows else np.zeros((0, len(tickers)))
    return ViewMatrix(P=P, Q=np.array(q), confidences=conf, used=used, dropped=dropped)


# ---------------------------------------------------------------------------
# Posterior
# ---------------------------------------------------------------------------


@dataclass
class BLResult:
    prior: pd.Series  # Pi, annual excess returns
    posterior: pd.Series  # mu_BL, annual excess returns
    posterior_cov: pd.DataFrame
    risk_aversion: float
    tau: float
    views: ViewMatrix
    omega: np.ndarray | None
    sources: list[Source] = field(default_factory=list)

    @property
    def view_impact(self) -> pd.Series:
        """How much the agents' views moved each asset's expected return (posterior - prior)."""
        return self.posterior - self.prior


def bl_posterior(
    cov: pd.DataFrame,
    weights: pd.Series,
    views: list[View],
    risk_aversion: float | None = None,
    tau: float | None = None,
) -> BLResult:
    """Black-Litterman posterior expected returns. With no usable views the posterior equals the prior."""
    s = _settings()
    delta = s["risk_aversion"] if risk_aversion is None else risk_aversion
    tau = s["tau"] if tau is None else tau
    tickers = list(cov.index)
    w = weights.reindex(tickers).fillna(0.0)
    prior = market_prior(cov, w, delta)
    vm = build_view_matrix(views, tickers, w)

    detail = f"delta={delta:g}, tau={tau:g}, {len(vm.used)} view(s) used, {len(vm.dropped)} dropped"
    sources = [tool_source(detail)] + [src for v in vm.used for src in v.sources]

    if not vm.used:
        return BLResult(prior, prior.copy(), cov.copy(), delta, tau, vm, None, sources)

    model = pypfopt_bl.BlackLittermanModel(
        cov, pi=prior, P=vm.P, Q=vm.Q, omega="idzorek", view_confidences=vm.confidences, tau=tau
    )
    posterior = pd.Series(model.bl_returns(), index=tickers)
    post_cov = pd.DataFrame(model.bl_cov(), index=tickers, columns=tickers)
    return BLResult(prior, posterior, post_cov, delta, tau, vm, np.asarray(model.omega), sources)
