"""Helpers for scaffold stubs: deterministic fake numbers and simple portfolio math.

Fake values are seeded from strings (e.g. a ticker), so the same input always gives the same output
and tests stay stable. Delete uses of this module as real implementations land.
"""

from __future__ import annotations

import hashlib

from app.schemas import FolioState

# Rough prices so placeholder dollar values look sane. Unknown tickers default to $100.
FAKE_PRICES: dict[str, float] = {
    "VTI": 290.0,
    "VOO": 540.0,
    "VXUS": 66.0,
    "BND": 73.0,
    "QQQ": 510.0,
    "AAPL": 230.0,
    "MSFT": 430.0,
    "NVDA": 140.0,
    "AMZN": 200.0,
    "GOOGL": 175.0,
    "VFIFX": 55.0,
    "VTTSX": 30.0,
    "SCHD": 28.0,
    "VNQ": 92.0,
}
FUNDS = {"VTI", "VOO", "VXUS", "BND", "QQQ", "VFIFX", "VTTSX", "SCHD", "VNQ"}


def fake_float(seed: str, lo: float, hi: float) -> float:
    digest = hashlib.sha256(seed.encode()).hexdigest()
    frac = int(digest[:8], 16) / 0xFFFFFFFF
    return round(lo + (hi - lo) * frac, 4)


def price(ticker: str) -> float:
    return FAKE_PRICES.get(ticker, 100.0)


def holdings_values(state: FolioState) -> dict[str, float]:
    values: dict[str, float] = {}
    for account in state.accounts:
        for lot in account.lots:
            values[lot.ticker] = values.get(lot.ticker, 0.0) + lot.shares * price(lot.ticker)
    return values


def holdings_weights(state: FolioState) -> tuple[float, dict[str, float]]:
    values = holdings_values(state)
    total = sum(values.values())
    if total == 0:
        return 0.0, {}
    return total, {t: round(v / total, 4) for t, v in values.items()}


def individual_stocks(state: FolioState) -> list[str]:
    return [t for t in state.all_tickers if t not in FUNDS]
