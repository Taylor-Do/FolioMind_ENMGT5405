"""Market inputs for the optimizer: prices, covariance, CVaR scenarios, market weights, fund holdings.

Owner: Anastasia Patrikiadou. Feeds tools/black_litterman.py and tools/optimize.py (design spec §3.5.1).

Real data first (spec path):
    - 5 years of adjusted daily closes per ticker from the data layer (app/data/yfinance_client.py);
    - Sigma = Ledoit-Wolf shrunk covariance of the overlapping daily returns, annualized;
    - CVaR scenarios = rolling one-quarter compounded returns, sampled weekly;
    - price = last close; fund look-through = the provider's top holdings; stock market caps from profiles.

If any ticker lacks enough history (offline mode without a recording, or a provider failure), the covariance
and scenarios for the whole problem come from config/market_assumptions.yaml instead: per-asset-class
volatilities and correlations, with synthetic one-quarter scenarios drawn from that covariance (fixed seed).
Mixing real and assumed rows would give an inconsistent matrix, so it is all one or the other. Missing prices
fall back per ticker. Everything assumed is listed in `assumed` and carried as an `is_placeholder` Source, so
the dashboard and the verifier can tell the user these are illustrative inputs, not market data.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache

import numpy as np
import pandas as pd

from app.config import load_config, offline_mode
from app.schemas import Source
from app.tools.black_litterman import ledoit_wolf_cov
from app.tools.exposure import fund_tickers, universe_index
from app.tools.risk_metrics import lookback_window, prices_frame

CASH = "CASH"
TRADING_DAYS = 252


def tool_source(detail: str) -> Source:
    return Source(name="market_inputs", detail=detail)


def assumed_source(detail: str) -> Source:
    return Source(name="market_assumptions", detail=f"config/market_assumptions.yaml: {detail}", is_placeholder=True)


def _cfg() -> dict:
    return load_config("market_assumptions")


def as_of_date() -> date:
    """Analysis date: FOLIOMIND_AS_OF (YYYY-MM-DD) if set, so recorded demo data can be replayed; else today."""
    raw = os.getenv("FOLIOMIND_AS_OF", "").strip()
    return date.fromisoformat(raw) if raw else date.today()


@dataclass
class MarketInputs:
    tickers: list[str]  # risky assets only (no CASH), in a fixed order
    prices: dict[str, float]
    cov: pd.DataFrame  # annual
    scenarios: pd.DataFrame | None  # one-quarter returns, rows = scenarios
    market_weights: pd.Series  # Black-Litterman reference portfolio, sums to 1 over `tickers`
    asset_class: dict[str, str]
    fund_holdings: dict[str, dict[str, float]] = field(default_factory=dict)  # fund -> {company: share}
    assumed: list[str] = field(default_factory=list)  # human-readable list of what was assumed
    sources: list[Source] = field(default_factory=list)

    @property
    def uses_assumptions(self) -> bool:
        return bool(self.assumed)

    @property
    def funds(self) -> set[str]:
        return {t for t in self.tickers if t in fund_tickers()}


# ---------------------------------------------------------------------------
# Assumed inputs
# ---------------------------------------------------------------------------


def asset_class_of(ticker: str) -> str:
    entry = universe_index().get(ticker)
    return entry[0] if entry else _cfg()["assumed"]["default_class"]


def nearest_psd(matrix: np.ndarray, floor: float = 1e-10) -> np.ndarray:
    """Clip negative eigenvalues so a hand-built covariance is a valid covariance."""
    sym = (matrix + matrix.T) / 2
    vals, vecs = np.linalg.eigh(sym)
    if vals.min() >= floor:
        return sym
    fixed = vecs @ np.diag(np.maximum(vals, floor)) @ vecs.T
    return (fixed + fixed.T) / 2


def assumed_cov(tickers: list[str]) -> pd.DataFrame:
    """Annual covariance from the assumed class volatilities and correlations."""
    a = _cfg()["assumed"]
    order = {c: i for i, c in enumerate(a["classes"])}
    corr = np.array(a["correlation"], dtype=float)
    classes = [asset_class_of(t) for t in tickers]
    vol = np.array([a["volatility"][c] for c in classes])
    n = len(tickers)
    rho = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            ci, cj = classes[i], classes[j]
            r = a["within_class_correlation"][ci] if ci == cj else corr[order[ci], order[cj]]
            rho[i, j] = rho[j, i] = r
    cov = nearest_psd(np.outer(vol, vol) * rho)
    return pd.DataFrame(cov, index=tickers, columns=tickers)


def synthetic_scenarios(cov: pd.DataFrame, horizon_days: int, count: int, seed: int) -> pd.DataFrame:
    """Zero-mean normal one-horizon returns with covariance cov * horizon / 252 (fixed seed: reproducible)."""
    rng = np.random.default_rng(seed)
    scaled = cov.to_numpy() * horizon_days / TRADING_DAYS
    draws = rng.multivariate_normal(np.zeros(len(cov)), scaled, size=count, method="eigh")
    return pd.DataFrame(draws, columns=cov.index)


# ---------------------------------------------------------------------------
# Real inputs
# ---------------------------------------------------------------------------


def rolling_scenarios(daily: pd.DataFrame, horizon_days: int, step_days: int) -> pd.DataFrame:
    """Compounded returns over every `horizon_days` window, one window every `step_days`."""
    log = np.log1p(daily).rolling(horizon_days).sum().dropna(how="any")
    return np.expm1(log.iloc[::step_days]).reset_index(drop=True)


def _try(call):
    try:
        return call()
    except Exception:  # noqa: BLE001 - any provider failure means "unavailable", never a crash
        return None


def _fetch_history(tickers: list[str], start: str, end: str) -> tuple[dict[str, list], list[Source]]:
    from app.data.yfinance_client import history

    rows, sources = {}, []
    for t in tickers:
        result = _try(lambda t=t: history(t, start, end))
        if result and result.get("data"):
            rows[t] = result["data"]
            sources.append(Source.model_validate(result["source"]))
    return rows, sources


def _fetch_fund_holdings(funds: Iterable[str]) -> tuple[dict[str, dict[str, float]], list[Source]]:
    from app.data.yfinance_client import holdings

    out, sources = {}, []
    for f in funds:
        result = _try(lambda f=f: holdings(f))
        rows = (result or {}).get("data", {}).get("holdings") if result else None
        if rows:
            out[f] = {str(r["ticker"]).upper(): float(r["weight"]) for r in rows if r.get("weight")}
            sources.append(Source.model_validate(result["source"]))
    return out, sources


def _fetch_market_caps(stocks: Iterable[str]) -> dict[str, float]:
    from app.config import load_config
    from app.data.yfinance_client import profile

    scanned = {  # market caps the daily scan already fetched
        i["ticker"]: float(i["market_cap"])
        for block in load_config("universe").get("asset_classes", {}).values()
        for i in block.get("instruments", [])
        if i.get("market_cap")
    }
    caps = {}
    for s in stocks:
        if s in scanned:
            caps[s] = scanned[s]
            continue
        result = _try(lambda s=s: profile(s))
        cap = (result or {}).get("data", {}).get("marketCap") if result else None
        if isinstance(cap, int | float) and cap > 0:
            caps[s] = float(cap)
    return caps


def reference_weights(tickers: list[str], market_caps: dict[str, float]) -> pd.Series:
    """w_mkt: class weights split equally among the tickers of each class; stocks by market cap."""
    ref = _cfg()["market_reference"]
    classes = {t: asset_class_of(t) for t in tickers}
    funds = fund_tickers()
    counts: dict[str, int] = {}
    for t, c in classes.items():
        if (t in funds or t not in market_caps) and c in ref["class_weights"]:
            counts[c] = counts.get(c, 0) + 1
    w = {}
    for t, c in classes.items():
        if t in market_caps and t not in funds:
            w[t] = market_caps[t] / float(ref["world_market_value"])
        elif c in ref["class_weights"]:
            w[t] = float(ref["class_weights"][c]) / counts[c]
        else:
            w[t] = float(ref["default_stock_weight"])
    s = pd.Series(w, dtype=float).reindex(tickers)
    # Normalize over the problem's tickers: Pi = delta Sigma w assumes w is a whole portfolio.
    return s / s.sum() if s.sum() > 0 else pd.Series(1.0 / len(tickers), index=tickers)


def load_market_inputs(tickers: Iterable[str], as_of: date | None = None) -> MarketInputs:
    """Everything the optimizer needs about the market for `tickers` (CASH is added by the optimizer).

    Memoized per (tickers, date, offline flag) for the life of the process: every negotiation round and every
    sizing re-solve then sees identical inputs, and the data layer is not asked again. Treat the result as
    read-only.
    """
    names = tuple(dict.fromkeys(t.upper() for t in tickers if t and t.upper() != CASH))
    if not names:
        raise ValueError("No tickers to optimize over")
    return _load(names, as_of or as_of_date(), offline_mode())


@lru_cache(maxsize=16)
def _load(names_t: tuple[str, ...], as_of: date, offline: bool) -> MarketInputs:  # noqa: ARG001 - cache key
    cfg = _cfg()
    names = list(names_t)
    start, end = lookback_window(as_of)
    classes = {t: asset_class_of(t) for t in names}
    assumed: list[str] = []
    sources: list[Source] = []

    history_rows, hist_sources = _fetch_history(names, start, end)
    prices_df = prices_frame(history_rows) if history_rows else pd.DataFrame()
    sources += hist_sources

    # Prices: last close, else the assumed reference price.
    a = cfg["assumed"]
    prices, assumed_prices = {}, []
    for t in names:
        col = prices_df[t].dropna() if t in prices_df else pd.Series(dtype=float)
        if len(col):
            prices[t] = float(col.iloc[-1])
        else:
            prices[t] = float(a["prices"].get(t, a["default_price"]))
            assumed_prices.append(t)
    if assumed_prices:
        assumed.append(f"prices for {', '.join(assumed_prices)}")

    # Covariance and scenarios: real only if every ticker has enough overlapping history.
    rc = cfg["real_data"]
    daily = prices_df.reindex(columns=names).pct_change().dropna(how="any") if len(prices_df) else pd.DataFrame()
    if len(daily) >= int(rc["min_observations"]) and list(daily.columns) == names:
        cov = ledoit_wolf_cov(daily).reindex(index=names, columns=names)
        scenarios = rolling_scenarios(daily, int(rc["scenario_horizon_days"]), int(rc["scenario_step_days"]))
        sources.append(
            tool_source(
                f"Ledoit-Wolf covariance of {len(daily)} daily returns {daily.index[0]} to {daily.index[-1]}; "
                f"{len(scenarios)} rolling {rc['scenario_horizon_days']}-day scenarios"
            )
        )
    else:
        short = [t for t in names if t not in daily.columns] if len(daily) else names
        cov = assumed_cov(names)
        scenarios = synthetic_scenarios(
            cov, int(rc["scenario_horizon_days"]), int(a["scenario_count"]), int(a["scenario_seed"])
        )
        missing = ", ".join(short) if short and len(short) < len(names) else "all tickers"
        assumed.append(f"covariance and CVaR scenarios (not enough price history for {missing})")
        sources.append(assumed_source("asset-class volatilities and correlations; synthetic quarterly scenarios"))

    funds = [t for t in names if t in fund_tickers()]
    holdings, hold_sources = _fetch_fund_holdings(funds)
    sources += hold_sources
    stocks = [t for t in names if t not in fund_tickers()]
    caps = _fetch_market_caps(stocks)
    weights = reference_weights(names, caps)
    sources.append(
        tool_source("Black-Litterman reference weights: config class split, stock market caps where available")
    )

    return MarketInputs(
        tickers=names,
        prices=prices,
        cov=cov,
        scenarios=scenarios,
        market_weights=weights,
        asset_class=classes,
        fund_holdings=holdings,
        assumed=assumed,
        sources=sources,
    )
