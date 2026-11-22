"""The universe every agent reads: config/universe.yaml + the latest market scan. Owner: Taylor Do.

`app.config.load_config("universe")` returns `merged_universe()`. Curated instruments stay first in each asset class
(so curated peers and defaults are unchanged); today's discoveries follow, with their scan metadata (score, why,
sector, assets, fee, realized risk). The result is cached and re-checked for a newer snapshot every
`RECHECK_SECONDS`, so the many per-ticker lookups in a run stay cheap.
"""

from __future__ import annotations

import copy
import time
from typing import Any

import yaml

from app.config import CONFIG_DIR
from app.discovery import store
from app.discovery.categories import DESCRIPTIONS

RECHECK_SECONDS = 30.0
META = (
    "sector",
    "category",
    "score",
    "why",
    "market_cap",
    "aum",
    "forward_pe",
    "momentum_52w",
    "analyst_rating",
    "dividend_yield",
    "realized_vol",
    "return_1y",
    "rank_in_sector",
    "rank_in_class",
)

_cache: dict[str, Any] = {"checked": 0.0, "id": None, "universe": None}
_curated: dict | None = None


def curated() -> dict:
    global _curated
    if _curated is None:
        with (CONFIG_DIR / "universe.yaml").open() as f:
            _curated = yaml.safe_load(f) or {}
    return _curated


def merge(base: dict, snapshot: dict | None, where: str = "none") -> dict:
    """Curated universe + snapshot instruments (skipping tickers the curated list already has)."""
    out = copy.deepcopy(base)
    classes = out.setdefault("asset_classes", {})
    if not snapshot:
        out["discovery"] = {"where": "none"}
        return out
    known = {i["ticker"].upper(): i for block in classes.values() for i in block.get("instruments", [])}
    deep = set(snapshot.get("deep_dive", []))
    for item in [*snapshot.get("funds", []), *snapshot.get("stocks", [])]:
        t = str(item.get("ticker", "")).upper()
        ac = item.get("asset_class")
        if not t or not ac:
            continue
        if t in known:  # already curated: keep the curated entry, attach today's scan results
            known[t].update({k: item[k] for k in META if item.get(k) is not None}, scanned=True)
            if t in deep:
                known[t]["deep_dive"] = True
            continue
        block = classes.setdefault(ac, {"description": DESCRIPTIONS.get(ac, ac.replace("_", " ")), "instruments": []})
        entry = {"ticker": t, "name": item.get("name") or t, "type": item.get("type", "etf"), "source": "discovery"}
        if item.get("expense_ratio") is not None:
            entry["expense_ratio"] = float(item["expense_ratio"])
        entry.update({k: item[k] for k in META if item.get(k) is not None})
        if t in deep:
            entry["deep_dive"] = True
        block["instruments"].append(entry)
        known[t] = entry
    out["discovery"] = {
        "where": where,
        "date": snapshot.get("date"),
        "generated_at": snapshot.get("generated_at"),
        "stats": snapshot.get("stats", {}),
        "method": snapshot.get("method", {}),
        "deep_dive": [t for t in snapshot.get("deep_dive", [])],
    }
    return out


def merged_universe() -> dict:
    now = time.monotonic()
    if _cache["universe"] is not None and now - _cache["checked"] < RECHECK_SECONDS:
        return _cache["universe"]
    sid = store.snapshot_id()
    if _cache["universe"] is None or sid != _cache["id"]:
        snap, where = store.latest()
        _cache["universe"] = merge(curated(), snap, where)
        _cache["id"] = sid
    _cache["checked"] = now
    return _cache["universe"]


def reset() -> None:
    """Forget the cached universe (tests, or after a scan finishes)."""
    _cache.update(checked=0.0, id=None, universe=None)


def discovered(kind: str | None = None) -> list[dict]:
    """Instruments the scan found today, new or curated (optionally only 'stock' or funds)."""
    out = []
    for ac, block in merged_universe().get("asset_classes", {}).items():
        for i in block.get("instruments", []):
            if i.get("source") != "discovery" and not i.get("scanned"):
                continue
            if kind == "stock" and i.get("type") != "stock":
                continue
            if kind == "fund" and i.get("type") == "stock":
                continue
            out.append({**i, "asset_class": ac})
    return out


def deep_dive_stocks() -> list[str]:
    return list(merged_universe().get("discovery", {}).get("deep_dive", []))


def optimizer_candidates(allow_stocks: bool, excluded: set[str]) -> list[str]:
    """What the optimizer considers from today's scan: the best fund of every asset class, plus the deep-dive stocks."""
    funds = [i["ticker"] for i in discovered("fund") if i.get("rank_in_class") == 1 and i["ticker"] not in excluded]
    stocks = [t for t in deep_dive_stocks() if t not in excluded] if allow_stocks else []
    return list(dict.fromkeys(funds + stocks))
