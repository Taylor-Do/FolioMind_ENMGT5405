import pytest

from app.agents.research_vehicle import vehicle_scout_node
from app.report import peers
from app.schemas import ExposureReport, FolioState, Source, VehicleShortlist


@pytest.fixture(autouse=True)
def curated_only(request, monkeypatch):
    """These tests pin the Scout's gap logic to the curated list; the scan is tested in test_scan_adds_cheaper_funds."""
    from app.discovery import universe as disc

    if request.node.get_closest_marker("with_scan") is None:
        monkeypatch.setenv("FOLIOMIND_DISCOVERY", "0")
    disc.reset()
    yield
    disc.reset()


def exposure(weights, gaps=()):
    return ExposureReport(
        total_value=100,
        holdings_weights={},
        asset_class_weights=weights,
        exposure_gaps=list(gaps),
        sources=[Source(name="test_exposure")],
    )


@pytest.mark.parametrize(
    "weights,expected",
    [
        ({"us_equity": 1}, ["VXUS", "IXUS"]),
        ({"technology_equity": 0.5, "technology_stocks": 0.5}, ["VXUS", "IXUS"]),
        ({"us_equity": 1, "international_equity": 0}, ["VXUS", "IXUS"]),
        ({"us_equity": 0.8, "international_equity": 0.2}, []),
        ({"us_equity": 0.8, "unclassified": 0.2}, []),
        ({"us_equity": 0.8, "cash": 0.2}, []),
        ({}, []),
    ],
)
def test_fallback(persona, weights, expected):
    state = FolioState.from_persona(persona)
    state.exposure = exposure(weights)
    before = state.exposure.model_dump()
    result = vehicle_scout_node(state)
    shortlist = result["vehicle_shortlist"]
    assert [c.ticker for c in shortlist.candidates] == expected
    assert state.exposure.model_dump() == before
    assert VehicleShortlist.model_validate(shortlist.model_dump()) == shortlist
    for candidate in shortlist.candidates:
        assert {s.name for s in candidate.sources} == {"universe", "vehicle_scout", "test_exposure"}
        assert not any(s.is_placeholder for s in candidate.sources)


def test_explicit_gaps_preserved(persona):
    state = FolioState.from_persona(persona)
    state.exposure = exposure({"us_equity": 1}, ["us_bonds", "missing", "us_bonds"])
    shortlist = vehicle_scout_node(state)["vehicle_shortlist"]
    assert shortlist.gaps == ["us_bonds", "missing"]
    assert [c.ticker for c in shortlist.candidates] == ["AGG", "BND"]
    assert all(c.lens == "cost and duration" for c in shortlist.candidates)
    assert len(shortlist.findings) == 1
    state.exposure = exposure({"international_equity": 1}, ["international_equity"])
    assert [c.ticker for c in vehicle_scout_node(state)["vehicle_shortlist"].candidates] == ["VXUS", "IXUS"]
    state.exposure = None
    assert not vehicle_scout_node(state)["vehicle_shortlist"].candidates


@pytest.mark.parametrize("weights,expected", [({"us_equity": 1}, ["VXUS", "IXUS"]), ({"international_equity": 1}, [])])
def test_graph_passes_exposure(persona, monkeypatch, weights, expected):
    from app.graph import build as build_mod
    from app.graph.build import build_graph

    report = exposure(weights)
    monkeypatch.setitem(build_mod.NODES, "exposure", lambda state: {"exposure": report})
    state = FolioState.model_validate(build_graph().invoke(FolioState.from_persona(persona)))
    assert state.exposure == report
    assert [c.ticker for c in state.vehicle_shortlist.candidates] == expected
    assert state.proposal is not None


def test_peers_comparability_before_fee(monkeypatch):
    instruments = [
        dict(ticker="T", type="etf", comparison_exposure="broad", expense_ratio=0.01),
        dict(ticker="CHEAP", type="etf", comparison_exposure="large", expense_ratio=0),
        dict(ticker="MATCH", type="etf", comparison_exposure="broad", expense_ratio=0.02),
        dict(ticker="UNKNOWN", type="etf", expense_ratio=0.001),
        dict(ticker="STOCK", type="stock", comparison_exposure="broad"),
    ]
    monkeypatch.setattr(peers, "load_config", lambda _: {"asset_classes": {"us": {"instruments": instruments}}})
    assert peers.select_peers(" t ") == ["MATCH", "UNKNOWN", "CHEAP"]
    for item, year in zip(instruments[:4], [2065, 2020, 2060, 2050], strict=True):
        item.update(comparison_exposure="target_date", target_year=year)
    assert peers.select_peers("T") == ["MATCH", "UNKNOWN", "CHEAP"]


def test_curated_peers():
    assert peers.select_peers("SCHB") == ["ITOT", "VTI", "VOO"]


@pytest.mark.parametrize(
    "gap,lens",
    [
        ("us_bonds", "cost and duration"),
        ("international_bonds", "cost and duration"),
        ("inflation_protected_bonds", "cost and duration"),
        ("cash_equivalents", "cost and liquidity"),
        ("target_date", "cost and glide path"),
        ("technology_stocks", "exposure"),
        ("real_estate", "cost and exposure"),
    ],
)
def test_class_lenses(persona, gap, lens):
    state = FolioState.from_persona(persona)
    state.exposure = exposure({}, [gap])
    shortlist = vehicle_scout_node(state)["vehicle_shortlist"]
    assert shortlist.candidates
    assert all(c.lens == lens and c.sources for c in shortlist.candidates)


@pytest.mark.with_scan
def test_scan_adds_cheaper_funds(persona):
    """With today's scan, the shortlist for a gap includes discovered funds, cheapest first."""
    state = FolioState.from_persona(persona)
    state.exposure = exposure({}, ["international_equity"])
    candidates = vehicle_scout_node(state)["vehicle_shortlist"].candidates
    tickers = [c.ticker for c in candidates]
    assert {"VXUS", "IXUS"} <= set(tickers) and len(tickers) > 2
    fees = [c.expense_ratio for c in candidates]
    assert fees == sorted(fees)
