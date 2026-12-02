"""Scan the US market for today's candidates (network; Yahoo screener + price history). Owner: Taylor Do.

Stocks: every stock listed on a major US exchange (NYSE, Nasdaq, NYSE American) with market cap >= $2B, average
volume >= 300k shares and price >= $5, paged through sector by sector (server-side filters, so the whole market is
searched). Each is scored WITHIN its sector, from fields every quote carries: 52-week momentum (35%), trend vs its
200-day average (15%), earnings yield = 1 / forward P/E (30%; a P/E outside 3-100 counts as unavailable) and the
analyst consensus (20%), as percentile ranks (robust to data errors and one-off spikes). The top
`STOCKS_PER_SECTOR` per sector are kept; the top `DEEP_DIVES` overall (at most two per sector) go to the Equity
Analyst for a deep dive.

Funds: every US ETF and mutual fund in each modelled Morningstar category is counted; the largest are compared.
Per asset class the `FUNDS_PER_CLASS` cheapest ETFs with at least `MIN_FUND_ASSETS` are kept (ties by size). ETFs
have no minimum and trade at any broker; mutual funds are used only where a class has no qualifying ETF, and
zero-fee or institutional share classes (Yahoo lists many with no minimum) are skipped. Price history for every
candidate is then fetched through the data layer, which both measures realized risk and warms the cache the
optimizer and Risk agent read.

Nothing here is advice: scores rank candidates for the optimizer, which still decides within the user's rules.

Usage:  python -m app.discovery.scan            # scan today, save data/cache/discovery/<date>.json
        python -m app.discovery.scan --record   # also save the offline snapshot (data/recorded/)
"""

from __future__ import annotations

import argparse
import math
import re
import time
from collections import defaultdict
from datetime import UTC, date, datetime

from app.discovery.categories import CATEGORY_CLASS, CATEGORY_SECTOR, STOCK_SECTORS, stock_class

EXCHANGES = ["NMS", "NGM", "NCM", "NYQ", "ASE"]  # Nasdaq (3 tiers), NYSE, NYSE American
MIN_PRICE = 5.0
PE_RANGE = (3.0, 100.0)
MIN_HISTORY_YEARS = 3  # the optimizer needs ~2 years of overlapping prices for a real covariance
MIN_MARKET_CAP = 2e9
MIN_AVG_VOLUME = 300_000
MIN_FUND_ASSETS = 5e8
MAX_RETAIL_MINIMUM = 3000
PAGE = 250
STOCKS_PER_SECTOR = 5
DEEP_DIVES = 10
FUNDS_PER_CLASS = 3
FUNDS_PER_CATEGORY = 25
PAUSE = 0.35  # seconds between screener requests (be polite to the free API)
WEIGHTS = {"momentum": 0.35, "trend": 0.15, "value": 0.30, "analysts": 0.20}


# ---------------------------------------------------------------------------
# Screener access (retry + pause)
# ---------------------------------------------------------------------------


def _screen(query, **kw) -> dict:
    import yfinance as yf

    for attempt in range(4):
        try:
            out = yf.screen(query, **kw)
            time.sleep(PAUSE)
            return out or {}
        except Exception as exc:  # noqa: BLE001 - rate limits and transient errors: back off, then give up
            if attempt == 3:
                raise
            time.sleep(2.0 * (attempt + 1) + (5 if "Rate" in type(exc).__name__ else 0))
    return {}


def _all_pages(query, sort_field: str) -> tuple[list[dict], int]:
    quotes, offset, total = [], 0, None
    while total is None or offset < total:
        page = _screen(query, offset=offset, size=PAGE, sortField=sort_field, sortAsc=False)
        total = int(page.get("total") or 0)
        rows = page.get("quotes") or []
        quotes += rows
        if not rows:
            break
        offset += len(rows)
    return quotes, total or 0


# ---------------------------------------------------------------------------
# Stocks
# ---------------------------------------------------------------------------


def _old_enough(row: dict, as_of: date) -> bool:
    """Trading for at least MIN_HISTORY_YEARS (a newer listing would force estimated risk inputs for everyone)."""
    ms = row.get("firstTradeDateMilliseconds")
    if not ms:
        return True
    first = datetime.fromtimestamp(ms / 1000, tz=UTC).date()
    return (as_of - first).days >= 365.25 * MIN_HISTORY_YEARS


def has_us_gaap_filings(ticker: str) -> bool:
    """Can the Equity Analyst research it? Uses the analyst's own data gathering (SEC US-GAAP statements and a
    price), so foreign (IFRS) filers and companies without usable filings are not sent for a deep dive."""
    from app.agents.research_equity import gather

    try:
        return bool(gather(ticker).found)
    except Exception:  # noqa: BLE001 - unavailable: not a good deep-dive candidate
        return False


def _rating(text) -> float | None:
    m = re.match(r"\s*([\d.]+)", str(text or ""))
    return float(m.group(1)) if m else None


def _pct_rank(values: list[float | None], missing: float = 0.5) -> list[float]:
    """Percentile rank in [0, 1] among the values present; `missing` for unavailable ones."""
    present = sorted(v for v in values if v is not None and math.isfinite(v))
    if len(present) < 3:
        return [missing] * len(values)
    n = len(present)
    out = []
    for v in values:
        if v is None or not math.isfinite(v):
            out.append(missing)
        else:
            lo = sum(1 for x in present if x < v)
            eq = sum(1 for x in present if x == v)
            out.append((lo + (eq - 1) / 2) / (n - 1))
    return out


def score_stocks(rows: list[dict]) -> list[dict]:
    """Score one sector's stocks; returns rows with `score` and component z-scores, best first."""
    mom = [r.get("fiftyTwoWeekChangePercent") for r in rows]
    trend = [r.get("twoHundredDayAverageChangePercent") for r in rows]
    value = [100.0 / r["forwardPE"] if PE_RANGE[0] <= (r.get("forwardPE") or 0) <= PE_RANGE[1] else None for r in rows]
    analysts = [
        -_rating(r.get("averageAnalystRating")) if _rating(r.get("averageAnalystRating")) else None for r in rows
    ]
    z = {
        "momentum": _pct_rank(mom),
        "trend": _pct_rank(trend),
        "value": _pct_rank(value, missing=0.3),  # no usable earnings: below neutral
        "analysts": _pct_rank(analysts, missing=0.4),
    }
    out = []
    for i, r in enumerate(rows):
        parts = {k: z[k][i] for k in z}
        out.append({**r, "score": round(sum(WEIGHTS[k] * parts[k] for k in parts), 4), "z": parts})
    return sorted(out, key=lambda r: -r["score"])


def scan_stocks(as_of: date | None = None) -> tuple[list[dict], dict]:
    from yfinance import EquityQuery as Q

    picks, stats = [], {"by_sector": {}}
    total_listed = int(_screen(Q("eq", ["region", "us"]), size=1).get("total") or 0)
    scanned = 0
    for sector in STOCK_SECTORS:
        query = Q(
            "and",
            [
                Q("eq", ["region", "us"]),
                Q("is-in", ["exchange", *EXCHANGES]),
                Q("eq", ["sector", sector]),
                Q("gt", ["intradaymarketcap", MIN_MARKET_CAP]),
                Q("gt", ["avgdailyvol3m", MIN_AVG_VOLUME]),
                Q("gt", ["intradayprice", MIN_PRICE]),
            ],
        )
        rows, total = _all_pages(query, "intradaymarketcap")
        rows = [
            r
            for r in rows
            if r.get("quoteType") == "EQUITY"
            and "^" not in str(r.get("symbol", ""))
            and _old_enough(r, as_of or date.today())
        ]
        scanned += len(rows)
        ranked = score_stocks(rows)
        stats["by_sector"][sector] = len(rows)
        for rank, r in enumerate(ranked[:STOCKS_PER_SECTOR], 1):
            picks.append(_stock(r, sector, rank, len(rows)))
    stats.update(stocks_listed=total_listed, stocks_scanned=scanned)
    return picks, stats


def _stock(r: dict, sector: str, rank: int, n: int) -> dict:
    pe = r.get("forwardPE")
    rating = r.get("averageAnalystRating")
    why = [f"#{rank} of {n} {sector} stocks scanned"]
    if r.get("fiftyTwoWeekChangePercent") is not None:
        why.append(f"52-week return {r['fiftyTwoWeekChangePercent']:+.0f}%")
    if pe and PE_RANGE[0] <= pe <= PE_RANGE[1]:
        why.append(f"forward P/E {pe:.1f}")
    if rating:
        why.append(f"analysts: {rating}")
    return {
        "ticker": str(r["symbol"]).upper(),
        "name": r.get("longName") or r.get("shortName") or r["symbol"],
        "type": "stock",
        "asset_class": stock_class(sector),
        "sector": sector,
        "market_cap": r.get("marketCap"),
        "forward_pe": pe if pe and PE_RANGE[0] <= pe <= PE_RANGE[1] else None,
        "momentum_52w": r.get("fiftyTwoWeekChangePercent"),
        "analyst_rating": rating,
        "dividend_yield": r.get("dividendYield"),
        "score": r["score"],
        "rank_in_sector": rank,
        "why": "; ".join(why),
    }


# ---------------------------------------------------------------------------
# Funds
# ---------------------------------------------------------------------------


def scan_funds(as_of: date | None = None) -> tuple[list[dict], dict]:
    from yfinance import ETFQuery as E
    from yfinance import FundQuery as F

    pool: dict[str, list[dict]] = defaultdict(list)
    etfs = mutual = 0
    for category, asset_class in CATEGORY_CLASS.items():
        q = E("and", [E("eq", ["region", "us"]), E("eq", ["categoryname", category])])
        res = _screen(q, size=FUNDS_PER_CATEGORY, sortField="fundnetassets", sortAsc=False)
        etfs += int(res.get("total") or 0)
        for r in res.get("quotes") or []:
            if _old_enough(r, as_of or date.today()):
                pool[asset_class].append(_fund(r, category, asset_class, "etf"))
        q = F("and", [F("eq", ["categoryname", category]), F("lt", ["initialinvestment", MAX_RETAIL_MINIMUM + 1])])
        res = _screen(q, size=FUNDS_PER_CATEGORY, sortField="fundnetassets", sortAsc=False)
        mutual += int(res.get("total") or 0)
        for r in res.get("quotes") or []:
            if _old_enough(r, as_of or date.today()):
                pool[asset_class].append(_fund(r, category, asset_class, "mutual_fund"))
    picks = []
    for funds in pool.values():
        funds = [
            f
            for f in funds
            if f["expense_ratio"] is not None
            and "^" not in f["ticker"]
            and not (f["type"] == "mutual_fund" and f["expense_ratio"] < 0.0001)  # zero-fee internal share classes
        ]
        etfs_only = [f for f in funds if f["type"] == "etf"]
        funds = etfs_only or funds  # mutual funds only where no ETF qualifies
        big = [f for f in funds if (f["aum"] or 0) >= MIN_FUND_ASSETS] or sorted(funds, key=lambda f: -(f["aum"] or 0))[
            :5
        ]
        seen: set[str] = set()
        ranked = sorted(big, key=lambda f: (f["expense_ratio"], f["type"] != "etf", -(f["aum"] or 0)))
        kept = []
        for f in ranked:
            if f["ticker"] in seen:
                continue
            seen.add(f["ticker"])
            kept.append(f)
            if len(kept) == FUNDS_PER_CLASS:
                break
        for rank, f in enumerate(kept, 1):
            f["rank_in_class"] = rank
            f["why"] = (
                f"#{rank} cheapest of {len(big)} large {f['category']} funds scanned "
                f"({f['expense_ratio']:.2%}/yr, ${(f['aum'] or 0) / 1e9:,.1f}B in assets)"
            )
            picks.append(f)
    return picks, {"etfs_scanned": etfs, "mutual_funds_scanned": mutual, "categories": len(CATEGORY_CLASS)}


def _fund(r: dict, category: str, asset_class: str, kind: str) -> dict:
    er = r.get("netExpenseRatio")
    return {
        "ticker": str(r.get("symbol", "")).upper(),
        "name": r.get("longName") or r.get("shortName") or r.get("symbol"),
        "type": kind,
        "asset_class": asset_class,
        "category": category,
        "sector": CATEGORY_SECTOR.get(category),
        "expense_ratio": None if er is None else round(float(er) / 100, 6),  # Yahoo reports percent units
        "aum": r.get("netAssets"),
        "momentum_52w": r.get("fiftyTwoWeekChangePercent"),
        "dividend_yield": r.get("dividendYield"),
    }


# ---------------------------------------------------------------------------
# Price history for the candidates (measures risk; warms the data cache)
# ---------------------------------------------------------------------------


def measure(candidates: list[dict], as_of: date) -> int:
    """Realized annual volatility and 1-year return per candidate, via the same data layer the optimizer uses."""
    from app.data.yfinance_client import history
    from app.tools.risk_metrics import lookback_window

    start, end = lookback_window(as_of)
    measured = 0
    for c in candidates:
        try:
            rows = (history(c["ticker"], start, end) or {}).get("data") or []
        except Exception:  # noqa: BLE001 - a missing history only means no realized measures
            continue
        closes = [float(r["Close"]) for r in rows if r.get("Close")]
        if len(closes) < 260:
            continue
        rets = [b / a - 1 for a, b in zip(closes[-253:-1], closes[-252:], strict=True)]
        mean = sum(rets) / len(rets)
        c["realized_vol"] = round(math.sqrt(sum((x - mean) ** 2 for x in rets) / (len(rets) - 1) * 252), 4)
        c["return_1y"] = round(closes[-1] / closes[-253] - 1, 4)
        measured += 1
    return measured


# ---------------------------------------------------------------------------
# Whole scan
# ---------------------------------------------------------------------------


def run_scan(as_of: date | None = None, *, with_history: bool = True) -> dict:
    """Scan the market and return a snapshot dict. Raises if offline (the scan needs the network)."""
    from app.config import offline_mode

    if offline_mode():
        raise RuntimeError("The market scan needs the network; FOLIOMIND_OFFLINE=1 uses the recorded snapshot.")
    as_of = as_of or date.today()
    started = time.time()
    stocks, stock_stats = scan_stocks(as_of)
    funds, fund_stats = scan_funds(as_of)
    per_sector: dict[str, int] = defaultdict(int)
    deep, skipped = [], []
    for s in sorted(stocks, key=lambda s: -s["score"]):
        if per_sector[s["sector"]] >= 2:
            continue
        if not has_us_gaap_filings(s["ticker"]):
            skipped.append(s["ticker"])
            s["why"] += "; no US-GAAP SEC filings, so no deep dive"
            continue
        deep.append(s["ticker"])
        per_sector[s["sector"]] += 1
        if len(deep) == DEEP_DIVES:
            break
    stock_stats["deep_dive_skipped"] = skipped
    measured = measure(stocks + funds, as_of) if with_history else 0
    return {
        "date": as_of.isoformat(),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "seconds": round(time.time() - started, 1),
        "source": "Yahoo Finance screener (server-side filters) + price history via the FolioMind data layer",
        "method": {
            "stocks": f"US stocks, market cap >= ${MIN_MARKET_CAP / 1e9:.0f}B, avg volume >= {MIN_AVG_VOLUME:,}; "
            f"scored within sector: momentum {WEIGHTS['momentum']:.0%}, trend {WEIGHTS['trend']:.0%}, "
            f"earnings yield {WEIGHTS['value']:.0%}, analysts {WEIGHTS['analysts']:.0%}",
            "funds": f"US ETFs and retail mutual funds (minimum <= ${MAX_RETAIL_MINIMUM:,}) in {len(CATEGORY_CLASS)} "
            f"modelled categories; per asset class the {FUNDS_PER_CLASS} cheapest with >= "
            f"${MIN_FUND_ASSETS / 1e9:.1f}B in assets",
        },
        "stats": {**stock_stats, **fund_stats, "candidates": len(stocks) + len(funds), "measured": measured},
        "stocks": stocks,
        "funds": funds,
        "deep_dive": deep,
    }


def main(argv: list[str] | None = None) -> None:
    from app.discovery import store

    parser = argparse.ArgumentParser(description="Scan the US market for today's FolioMind candidates")
    parser.add_argument("--record", action="store_true", help="also save the offline snapshot in data/recorded/")
    parser.add_argument("--no-history", action="store_true", help="skip price history (faster)")
    args = parser.parse_args(argv)
    snap = run_scan(with_history=not args.no_history)
    path = store.save(snap)
    print(f"Saved {path}: {snap['stats']}")
    if args.record:
        print(f"Recorded {store.save(snap, recorded=True)}")


if __name__ == "__main__":
    main()
