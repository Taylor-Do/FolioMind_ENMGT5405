"""Daily market discovery: scoring, fund selection, snapshots, the merged universe, and the agents using it.

No network: the screener is replaced by fakes, and offline mode reads data/recorded/discovery_snapshot.json.
"""

import pytest

from app.config import load_config
from app.discovery import scan, store
from app.discovery import universe as disc
from app.fixtures import load_persona
from app.schemas import FolioState, InvestorPreferences


def test_offline_uses_the_recorded_snapshot():
    snap, where = store.latest()
    assert where == "recorded" and snap["stats"]["stocks_listed"] > 10_000
    assert store.ensure_today() == "offline"
    info = load_config("universe")["discovery"]
    assert info["where"] == "recorded" and len(info["deep_dive"]) == scan.DEEP_DIVES


def test_discovery_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("FOLIOMIND_DISCOVERY", "0")
    disc.reset()
    try:
        u = load_config("universe")
        assert u["discovery"]["where"] == "none"
        assert not [i for b in u["asset_classes"].values() for i in b["instruments"] if i.get("source") == "discovery"]
    finally:
        monkeypatch.delenv("FOLIOMIND_DISCOVERY")
        disc.reset()


# ---------------------------------------------------------------------------
# Scoring and selection (fake screener data)
# ---------------------------------------------------------------------------


def _stock(sym, mom, pe, rating="2.0 - Buy", trend=0.05):
    return {
        "symbol": sym,
        "fiftyTwoWeekChangePercent": mom,
        "forwardPE": pe,
        "averageAnalystRating": rating,
        "twoHundredDayAverageChangePercent": trend,
    }


def test_scores_are_robust_to_bad_pe_and_spikes():
    rows = [
        _stock("GOOD", 40, 15, "1.5 - Strong Buy"),
        _stock("SPIKE", 900, None, "3.5 - Hold"),  # a one-off spike with no earnings
        _stock("BADPE", 20, 0.9),  # forward P/E 0.9: a data error, treated as unavailable
        _stock("MEH", 5, 30, "3.0 - Hold"),
        _stock("OK", 25, 18),
    ]
    ranked = scan.score_stocks(rows)
    assert ranked[0]["symbol"] == "GOOD"
    assert all(0 <= r["z"][k] <= 1 for r in ranked for k in r["z"])  # percentile ranks
    assert next(r for r in ranked if r["symbol"] == "BADPE")["z"]["value"] == 0.3  # unavailable value score


def _fund(sym, er, aum, kind="etf"):
    return {
        "symbol": sym,
        "longName": sym,
        "netExpenseRatio": er,
        "netAssets": aum,
        "quoteType": "ETF" if kind == "etf" else "MUTUALFUND",
    }


def test_fund_selection_prefers_cheap_large_etfs(monkeypatch):
    etfs = [_fund("CHEAP", 0.03, 5e9), _fund("PRICEY", 0.40, 9e9), _fund("TINY", 0.01, 1e7), _fund("MID", 0.05, 2e9)]
    mutual = [_fund("ZCLASS", 0.0, 9e10, "mf"), _fund("MFUND", 0.02, 9e10, "mf")]

    def fake_screen(query, **kw):
        is_etf = type(query).__name__ == "ETFQuery"
        return {"total": 4 if is_etf else 2, "quotes": etfs if is_etf else mutual}

    monkeypatch.setattr(scan, "_screen", fake_screen)
    monkeypatch.setattr(scan, "CATEGORY_CLASS", {"Corporate Bond": "corporate_bonds"})
    picks, stats = scan.scan_funds()
    assert [p["ticker"] for p in picks] == ["CHEAP", "MID", "PRICEY"]  # ETFs only; TINY is too small
    assert picks[0]["expense_ratio"] == pytest.approx(0.0003)  # Yahoo's percent units converted
    assert "ZCLASS" not in {p["ticker"] for p in picks} and stats["etfs_scanned"] == 4


# ---------------------------------------------------------------------------
# Merged universe
# ---------------------------------------------------------------------------


def test_merge_keeps_curated_first_and_annotates_scanned_curated_funds():
    base = {
        "asset_classes": {
            "us_equity": {
                "description": "US",
                "instruments": [{"ticker": "VTI", "name": "Vanguard", "type": "etf", "expense_ratio": 0.0003}],
            }
        }
    }
    snap = {
        "date": "2026-11-22",
        "funds": [
            {
                "ticker": "VTI",
                "asset_class": "us_equity",
                "rank_in_class": 1,
                "why": "cheapest",
                "expense_ratio": 0.0003,
            },
            {"ticker": "SPYM", "asset_class": "us_equity", "rank_in_class": 2, "type": "etf", "expense_ratio": 0.0002},
        ],
        "stocks": [
            {"ticker": "ABC", "asset_class": "us_stocks", "type": "stock", "sector": "Industrials", "score": 0.9}
        ],
        "deep_dive": ["ABC"],
    }
    u = disc.merge(base, snap, "today")
    us = u["asset_classes"]["us_equity"]["instruments"]
    assert [i["ticker"] for i in us] == ["VTI", "SPYM"] and us[0]["scanned"] and us[0]["rank_in_class"] == 1
    stock = u["asset_classes"]["us_stocks"]["instruments"][0]
    assert stock["deep_dive"] and "expense_ratio" not in stock  # stocks carry no fee field
    assert u["discovery"]["deep_dive"] == ["ABC"]


def test_optimizer_candidates_respect_exclusions_and_the_stock_switch():
    best_funds = {i["ticker"] for i in disc.discovered("fund") if i.get("rank_in_class") == 1}
    deep = disc.deep_dive_stocks()
    with_stocks = disc.optimizer_candidates(True, set())
    assert best_funds | set(deep) == set(with_stocks)
    assert set(disc.optimizer_candidates(False, set())) == best_funds
    assert deep[0] not in disc.optimizer_candidates(True, {deep[0]})


# ---------------------------------------------------------------------------
# The agents use it
# ---------------------------------------------------------------------------


def test_advisor_researches_todays_deep_dives_unless_stocks_are_off():
    from app.agents.advisor import research_targets

    state = FolioState.from_persona(load_persona("near_retirement"))
    assert set(disc.deep_dive_stocks()) <= set(research_targets(state))
    no_stocks = state.profile.model_copy(update={"preferences": InvestorPreferences(allow_single_stocks=False)})
    assert not set(disc.deep_dive_stocks()) & set(research_targets(state.model_copy(update={"profile": no_stocks})))


def test_sector_areas_find_stocks_and_sector_funds():
    from app.engines.preferences import sector_tickers

    health = sector_tickers("Healthcare")
    universe = {i["ticker"]: i for b in load_config("universe")["asset_classes"].values() for i in b["instruments"]}
    assert any(universe[t]["type"] == "stock" for t in health)
    assert any(universe[t]["type"] != "stock" for t in health)  # e.g. a healthcare sector fund
    assert all(universe[t].get("sector") == "Healthcare" for t in health)


def test_optimizer_universe_includes_the_scan():
    from app.agents.optimizer import collect_views, universe

    state = FolioState.from_persona(load_persona("near_retirement"))
    tickers = set(universe(state, state.constraints, collect_views(state)))
    assert set(disc.optimizer_candidates(True, set())) <= tickers
