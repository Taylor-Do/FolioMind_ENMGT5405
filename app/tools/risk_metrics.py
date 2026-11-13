"""Volatility, VaR/CVaR, drawdown, beta, covariance, 2022 stress test. Owner: Max Charles (Nov 12).

Pure functions over daily simple returns. No LLM and no network: callers pass the data in, so every
number is reproducible and unit-testable offline. Only `load_returns` and `load_prices` touch the data
layer (app.data.yfinance_client), which honors offline mode itself.

Conventions (same as app/schemas/agents.py):
- returns and weights are decimals (0.07 = 7%); losses are positive numbers;
- 252 trading days a year; volatility scales with sqrt(252);
- VaR and CVaR are 1-day historical (empirical) figures, using numpy's linear-interpolated quantile;
- "CASH" in a weights dict earns 0% (a simple, conservative assumption);
- weights are used as given (never renormalized), so a portfolio that holds CASH has lower risk.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from app.config import load_config
from app.schemas import Source, StressTestResult

TRADING_DAYS = 252
CASH = "CASH"

# Peak-to-trough windows (inclusive). 2022 is the configured stress scenario: US stocks and bonds fell
# together, so assets that usually diversify each other did not. 2020 is used to check history coverage.
STRESS_WINDOWS: dict[str, tuple[str, str]] = {
    "2022": ("2022-01-03", "2022-10-12"),
    "2020": ("2020-02-19", "2020-03-23"),
}
# A ticker counts as covered by a stress window only if its prices start and end this close to the window.
WINDOW_TOLERANCE_DAYS = 7


def tool_source(detail: str) -> Source:
    """Provenance for numbers this module computes (the verifier traces claims to a Source)."""
    return Source(name="risk_metrics", detail=detail)


def _risk_config() -> dict:
    return load_config("thresholds").get("risk", {})


# ---------------------------------------------------------------------------
# Shaping data
# ---------------------------------------------------------------------------


def returns_frame(returns_by_ticker: Mapping[str, Sequence[Mapping]]) -> pd.DataFrame:
    """{ticker: [{"date", "return"}, ...]} (the yfinance_client.returns format) -> date-indexed DataFrame.

    Keeps only dates every ticker has (inner join). Missing observations are never filled, so the result
    covers the longest history the tickers share.
    """
    columns = {
        ticker: pd.Series({row["date"]: float(row["return"]) for row in rows}, dtype=float)
        for ticker, rows in returns_by_ticker.items()
    }
    if not columns:
        return pd.DataFrame()
    frame = pd.concat(columns, axis=1, join="inner").sort_index()
    frame.index = pd.to_datetime(frame.index)
    return frame


def prices_frame(history_by_ticker: Mapping[str, Sequence[Mapping]], field: str = "Close") -> pd.DataFrame:
    """{ticker: [{"Date", "Close", ...}, ...]} (the yfinance_client.history format) -> date-indexed prices.

    Outer join: each ticker keeps its own history (NaN where it did not trade), which the stress test needs.
    """
    columns = {
        ticker: pd.Series({row["Date"]: float(row[field]) for row in rows}, dtype=float)
        for ticker, rows in history_by_ticker.items()
    }
    if not columns:
        return pd.DataFrame()
    frame = pd.concat(columns, axis=1, join="outer").sort_index()
    frame.index = pd.to_datetime(frame.index)
    return frame


def portfolio_returns(returns: pd.DataFrame, weights: Mapping[str, float]) -> pd.Series:
    """Daily returns of a fixed-weight portfolio (rebalanced daily). CASH earns 0.

    Raises KeyError naming any weighted ticker that has no return column, rather than silently dropping it.
    """
    invested = {t: float(w) for t, w in weights.items() if t != CASH and w}
    missing = sorted(set(invested) - set(returns.columns))
    if missing:
        raise KeyError(f"No returns for: {', '.join(missing)}")
    if not invested:
        return pd.Series(0.0, index=returns.index, name="portfolio")
    tickers = list(invested)
    values = returns[tickers].to_numpy() @ np.array([invested[t] for t in tickers])
    return pd.Series(values, index=returns.index, name="portfolio")


def _array(returns: Iterable[float]) -> np.ndarray:
    values = np.asarray(list(returns) if not isinstance(returns, np.ndarray | pd.Series) else returns, dtype=float)
    values = values[~np.isnan(values)]
    if values.size < 2:
        raise ValueError("Need at least 2 daily returns")
    return values


def _daily_rate(annual_rate: float) -> float:
    return (1 + annual_rate) ** (1 / TRADING_DAYS) - 1


# ---------------------------------------------------------------------------
# Single-series metrics
# ---------------------------------------------------------------------------


def annual_volatility(returns: Iterable[float]) -> float:
    """Sample standard deviation of daily returns, annualized with sqrt(252)."""
    return float(np.std(_array(returns), ddof=1) * math.sqrt(TRADING_DAYS))


def historical_var(returns: Iterable[float], confidence: float = 0.95) -> float:
    """1-day historical value at risk: the loss exceeded on (1 - confidence) of days. 0 if no such loss."""
    cutoff = float(np.quantile(_array(returns), 1 - confidence))
    return max(0.0, -cutoff)


def historical_cvar(returns: Iterable[float], confidence: float = 0.95) -> float:
    """1-day conditional VaR (expected shortfall): the average return on days at or below the VaR cutoff."""
    values = _array(returns)
    cutoff = np.quantile(values, 1 - confidence)
    return max(0.0, -float(values[values <= cutoff].mean()))


def max_drawdown(returns: Iterable[float]) -> float:
    """Largest peak-to-trough fall in value, starting from 1.0 (so a loss on day one counts)."""
    wealth = np.concatenate([[1.0], np.cumprod(1 + _array(returns))])
    drawdowns = 1 - wealth / np.maximum.accumulate(wealth)
    return max(0.0, float(drawdowns.max()))


def max_drawdown_from_prices(prices: Iterable[float]) -> float:
    """Largest peak-to-trough fall in a price series (adjusted closes)."""
    values = np.asarray(list(prices) if not isinstance(prices, np.ndarray | pd.Series) else prices, dtype=float)
    values = values[~np.isnan(values)]
    if values.size < 2:
        raise ValueError("Need at least 2 prices")
    return max(0.0, float((1 - values / np.maximum.accumulate(values)).max()))


def beta(returns: pd.Series | Sequence[float], benchmark: pd.Series | Sequence[float]) -> float | None:
    """Covariance with the benchmark (e.g. SPY) over the benchmark's variance. None if undefined.

    pandas Series are aligned on their dates first; plain sequences must already be aligned.
    """
    if isinstance(returns, pd.Series) and isinstance(benchmark, pd.Series):
        both = pd.concat([returns, benchmark], axis=1, join="inner").dropna()
        r, b = both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy()
    else:
        r, b = np.asarray(returns, dtype=float), np.asarray(benchmark, dtype=float)
        if r.size != b.size:
            raise ValueError("returns and benchmark must be the same length")
    if r.size < 2:
        return None
    variance = float(np.var(b, ddof=1))
    if variance == 0:
        return None
    return float(np.cov(r, b, ddof=1)[0, 1] / variance)


def sharpe_ratio(returns: Iterable[float], risk_free_annual: float = 0.0) -> float | None:
    """Annualized Sharpe ratio of daily excess returns. None when volatility is zero."""
    excess = _array(returns) - _daily_rate(risk_free_annual)
    sd = float(np.std(excess, ddof=1))
    if sd == 0:
        return None
    return float(excess.mean() / sd * math.sqrt(TRADING_DAYS))


def sortino_ratio(returns: Iterable[float], risk_free_annual: float = 0.0) -> float | None:
    """Annualized Sortino ratio: like Sharpe, but only below-target (downside) days count as risk."""
    excess = _array(returns) - _daily_rate(risk_free_annual)
    downside = math.sqrt(float(np.mean(np.minimum(excess, 0.0) ** 2)))
    if downside == 0:
        return None
    return float(excess.mean() / downside * math.sqrt(TRADING_DAYS))


# ---------------------------------------------------------------------------
# Many-asset metrics
# ---------------------------------------------------------------------------


def covariance_matrix(returns: pd.DataFrame, annualize: bool = True) -> pd.DataFrame:
    """Sample covariance of daily returns (annualized by 252 by default). Input for the optimizer."""
    if len(returns) < 2:
        raise ValueError("Need at least 2 rows of returns")
    cov = returns.cov(ddof=1)
    return cov * TRADING_DAYS if annualize else cov


def correlation_matrix(returns: pd.DataFrame, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Correlation of daily returns, optionally restricted to [start, end] (inclusive dates)."""
    window = returns.loc[start:end] if (start or end) else returns
    if len(window) < 2:
        raise ValueError("Need at least 2 rows of returns in the window")
    return window.corr()


@dataclass(frozen=True)
class CorrelationShift:
    """A pair that looked diversifying over the full history but moved together in the stress window."""

    ticker_a: str
    ticker_b: str
    full_period: float
    stress_period: float

    @property
    def increase(self) -> float:
        return self.stress_period - self.full_period


def correlation_shifts(
    returns: pd.DataFrame, scenario: str = "2022", min_increase: float | None = None
) -> list[CorrelationShift]:
    """Pairs whose correlation rose by at least `min_increase` in the stress window, largest rise first."""
    if min_increase is None:
        min_increase = float(_risk_config().get("correlation_shift_warning", 0.30))
    start, end = STRESS_WINDOWS[scenario]
    full = correlation_matrix(returns)
    stress = correlation_matrix(returns, start, end)
    tickers = list(returns.columns)
    shifts = [
        CorrelationShift(a, b, round(float(full.loc[a, b]), 4), round(float(stress.loc[a, b]), 4))
        for i, a in enumerate(tickers)
        for b in tickers[i + 1 :]
        if float(stress.loc[a, b]) - float(full.loc[a, b]) >= min_increase
    ]
    return sorted(shifts, key=lambda s: s.increase, reverse=True)


# ---------------------------------------------------------------------------
# Stress test
# ---------------------------------------------------------------------------


def stress_test(
    prices: pd.DataFrame, weights: Mapping[str, float], total_value: float, scenario: str = "2022"
) -> tuple[StressTestResult, list[str]]:
    """Replay a historical decline on today's weights (buy and hold from the window's first day to its last).

    Returns the result and the tickers that could not be tested because their prices do not cover the
    window (e.g. a fund launched later). Those tickers are left out of the loss, so callers must warn
    that the loss is understated when the list is not empty. `per_ticker_loss` is signed: a negative
    value means that holding gained. The portfolio loss is floored at 0 (the schema stores losses).
    """
    start, end = STRESS_WINDOWS[scenario]
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    slack = pd.Timedelta(days=WINDOW_TOLERANCE_DAYS)
    per_ticker: dict[str, float] = {}
    missing: list[str] = []
    for ticker, weight in weights.items():
        if ticker == CASH or not weight:
            continue
        series = prices[ticker].dropna() if ticker in prices.columns else pd.Series(dtype=float)
        window = series.loc[start_ts:end_ts]
        if window.empty or window.index[0] > start_ts + slack or window.index[-1] < end_ts - slack:
            missing.append(ticker)
            continue
        per_ticker[ticker] = round(1 - float(window.iloc[-1]) / float(window.iloc[0]), 6)
    loss = max(0.0, sum(weights[t] * per_ticker[t] for t in per_ticker))
    result = StressTestResult(
        scenario=scenario,
        portfolio_loss=round(loss, 6),
        portfolio_loss_dollars=round(loss * total_value, 2),
        per_ticker_loss=per_ticker,
    )
    return result, sorted(missing)


def history_start_covers(first_date: date | str, scenario: str) -> bool:
    """True if a price history starting on `first_date` includes the start of the scenario window."""
    first = pd.Timestamp(first_date)
    return first <= pd.Timestamp(STRESS_WINDOWS[scenario][0]) + pd.Timedelta(days=WINDOW_TOLERANCE_DAYS)


# ---------------------------------------------------------------------------
# Bundle for the Risk agent node (merges Nov 19)
# ---------------------------------------------------------------------------


def risk_summary(
    returns: pd.DataFrame,
    weights: Mapping[str, float],
    benchmark_returns: pd.Series | None = None,
    risk_free_annual: float | None = None,
    confidence: float | None = None,
) -> dict:
    """All single-number metrics for one set of weights, named like the RiskReport fields.

    `risk_free_is_assumed` is True when no rate was passed and the config fallback was used; the node
    should label Sharpe/Sortino as using an assumed rate in that case.
    """
    cfg = _risk_config()
    confidence = float(cfg.get("var_confidence", 0.95)) if confidence is None else confidence
    assumed = risk_free_annual is None
    rf = float(cfg.get("risk_free_rate", 0.0)) if assumed else float(risk_free_annual)
    port = portfolio_returns(returns, weights)
    return {
        "annual_volatility": round(annual_volatility(port), 6),
        "var_95": round(historical_var(port, confidence), 6),
        "cvar_95": round(historical_cvar(port, confidence), 6),
        "max_drawdown": round(max_drawdown(port), 6),
        "beta": None if benchmark_returns is None else _round(beta(port, benchmark_returns)),
        "sharpe": _round(sharpe_ratio(port, rf)),
        "sortino": _round(sortino_ratio(port, rf)),
        "risk_free_rate": rf,
        "risk_free_is_assumed": assumed,
        "confidence": confidence,
        "observations": int(port.size),
        "start": port.index[0].date().isoformat() if port.size else None,
        "end": port.index[-1].date().isoformat() if port.size else None,
    }


def _round(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(value, digits)


# ---------------------------------------------------------------------------
# Loading data (the only functions that call the data layer)
# ---------------------------------------------------------------------------


def lookback_window(as_of: date | None = None, years: int | None = None) -> tuple[str, str]:
    """(start, end) strings for the configured lookback. `end` is exclusive, matching yfinance_client."""
    years = int(_risk_config().get("lookback_years", 5)) if years is None else years
    end = as_of or date.today()
    try:
        start = end.replace(year=end.year - years)
    except ValueError:  # Feb 29 in a year that has none
        start = end.replace(year=end.year - years, day=28)
    return start.isoformat(), (end + timedelta(days=1)).isoformat()


def load_returns(tickers: Iterable[str], start: str, end: str) -> tuple[pd.DataFrame, list[Source]]:
    """Fetch daily returns for each ticker (CASH skipped) and align them. Raises the data layer's errors."""
    from app.data.yfinance_client import returns as fetch_returns

    rows, sources = {}, []
    for ticker in dict.fromkeys(t for t in tickers if t != CASH):
        result = fetch_returns(ticker, start, end)
        rows[ticker] = result["data"]
        sources.append(Source.model_validate(result["source"]))
    return returns_frame(rows), sources


def load_prices(tickers: Iterable[str], start: str, end: str) -> tuple[pd.DataFrame, list[Source]]:
    """Fetch adjusted closing prices for each ticker (CASH skipped); each keeps its own history."""
    from app.data.yfinance_client import history as fetch_history

    rows, sources = {}, []
    for ticker in dict.fromkeys(t for t in tickers if t != CASH):
        result = fetch_history(ticker, start, end)
        rows[ticker] = result["data"]
        sources.append(Source.model_validate(result["source"]))
    return prices_frame(rows), sources
