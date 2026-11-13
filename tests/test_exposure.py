"""Exposure detector checked against hand-computed look-through, overlap and sector weights."""

import pytest

from app.fixtures import load_persona
from app.schemas import ExposureReport, Severity
from app.tools.exposure import (
    NOT_VISIBLE,
    asset_class_weights,
    build_exposure_report,
    concentration_findings,
    fund_overlap,
    fund_overlaps,
    job_risk_flag,
    lookthrough_exposure,
    normalize_ticker,
    overlap_findings,
    sector_key,
    sector_weights,
)

WEIGHTS = {"VTI": 0.5, "QQQ": 0.2, "AAPL": 0.2, "CASH": 0.1}
HOLDINGS = {
    "VTI": [
        {"ticker": "AAPL", "name": "Apple", "weight": 0.06},
        {"ticker": "MSFT", "name": "Microsoft", "weight": 0.055},
        {"ticker": "GOOG", "name": "Alphabet C", "weight": 0.02},
        {"ticker": "GOOGL", "name": "Alphabet A", "weight": 0.02},
    ],
    "QQQ": [
        {"ticker": "AAPL", "name": "Apple", "weight": 0.09},
        {"ticker": "MSFT", "name": "Microsoft", "weight": 0.08},
    ],
}
SECTORS = {"AAPL": "Technology", "MSFT": "Technology", "GOOGL": "Communication Services"}


def look():
    return lookthrough_exposure(WEIGHTS, HOLDINGS, funds={"VTI", "QQQ"})


def test_normalize_ticker_merges_share_classes():
    assert normalize_ticker(" aapl ") == "AAPL"
    assert normalize_ticker("brk-b") == "BRK.B"
    assert normalize_ticker("BRK-A") == "BRK.B"
    assert normalize_ticker("GOOG") == "GOOGL"


def test_sector_key_matches_provider_spellings():
    assert sector_key("Health Care") == sector_key("Healthcare")
    assert sector_key("Information Technology") == sector_key("Technology")
    assert sector_key("Technology") != sector_key("Healthcare")


def test_lookthrough_adds_direct_and_fund_weights():
    result = look()
    by_ticker = {e.ticker: e for e in result.exposures}
    assert [e.ticker for e in result.exposures] == ["AAPL", "MSFT", "GOOGL"]
    # AAPL: 20% direct + 50% x 6% via VTI + 20% x 9% via QQQ
    assert by_ticker["AAPL"].total_weight == pytest.approx(0.2 + 0.03 + 0.018)
    assert by_ticker["AAPL"].via == {
        "AAPL": pytest.approx(0.2),
        "VTI": pytest.approx(0.03),
        "QQQ": pytest.approx(0.018),
    }
    assert by_ticker["MSFT"].total_weight == pytest.approx(0.0275 + 0.016)
    assert by_ticker["GOOGL"].total_weight == pytest.approx(0.02)  # GOOG + GOOGL merged: 50% x 4%
    assert result.coverage == {"VTI": pytest.approx(0.155), "QQQ": pytest.approx(0.17)}
    assert result.unavailable == []


def test_fund_without_holdings_is_unavailable_not_zero():
    result = lookthrough_exposure({"VFIFX": 0.6, "AAPL": 0.4}, {}, funds={"VFIFX"})
    assert result.unavailable == ["VFIFX"]
    assert result.coverage == {"VFIFX": 0.0}
    assert [e.ticker for e in result.exposures] == ["AAPL"]  # nothing invented for VFIFX
    assert result.hidden_weight({"VFIFX": 0.6, "AAPL": 0.4}) == pytest.approx(0.6)


def test_default_fund_list_comes_from_universe():
    result = lookthrough_exposure({"VFIFX": 0.5, "NVDA": 0.5}, {})
    assert result.unavailable == ["VFIFX"]
    assert result.weight_of("NVDA") == pytest.approx(0.5)


def test_percent_units_are_rejected():
    with pytest.raises(ValueError, match="decimal"):
        lookthrough_exposure({"VTI": 1.0}, {"VTI": [{"ticker": "AAPL", "name": "Apple", "weight": 6.0}]})


def test_concentration_findings_warn_and_flag_above_cap():
    result = lookthrough_exposure({"AAPL": 0.08, "NVDA": 0.12, "MSFT": 0.05}, {}, funds=set())
    findings = {f.tickers[0]: f for f in concentration_findings(result, warn_at=0.07, cap=0.10)}
    assert set(findings) == {"AAPL", "NVDA"}
    assert findings["NVDA"].severity == Severity.CRITICAL
    assert findings["AAPL"].severity == Severity.WARNING


def test_concentration_detail_says_lower_bound_for_partial_funds():
    (finding,) = concentration_findings(look(), warn_at=0.07, cap=0.10)
    assert finding.tickers == ["AAPL"]
    assert "Lower bound" in finding.detail and "VTI" in finding.detail


def test_fund_overlap_is_sum_of_minimum_weights():
    a = [{"ticker": "X", "weight": 0.3}, {"ticker": "Y", "weight": 0.2}, {"ticker": "Z", "weight": 0.1}]
    b = [{"ticker": "X", "weight": 0.1}, {"ticker": "Y", "weight": 0.3}, {"ticker": "W", "weight": 0.2}]
    assert fund_overlap(a, b) == pytest.approx(0.1 + 0.2)
    assert fund_overlap(a, a) == pytest.approx(0.6)
    goog = [{"ticker": "GOOG", "weight": 0.05}, {"ticker": "GOOGL", "weight": 0.05}]
    assert fund_overlap(goog, [{"ticker": "GOOGL", "weight": 0.1}]) == pytest.approx(0.1)


def test_fund_overlaps_only_for_held_funds_with_data():
    holdings = {
        "QQQ": [{"ticker": "AAPL", "weight": 0.6}],
        "VGT": [{"ticker": "AAPL", "weight": 0.55}],
        "VTI": [{"ticker": "AAPL", "weight": 0.06}],
        "BND": [],
    }
    pairs = fund_overlaps(holdings, ["QQQ", "VGT", "VTI", "BND", "CASH"])
    assert [(p.fund_a, p.fund_b) for p in pairs] == [("QQQ", "VGT"), ("QQQ", "VTI"), ("VGT", "VTI")]
    assert pairs[0].overlap == pytest.approx(0.55)
    flagged = overlap_findings(pairs, threshold=0.5)
    assert [f.tickers for f in flagged] == [["QQQ", "VGT"]]


def test_asset_class_weights_use_universe():
    weights = {"VTI": 0.5, "AAPL": 0.2, "VFIFX": 0.2, "CASH": 0.05, "ZZZZ": 0.05}
    assert asset_class_weights(weights) == {
        "us_equity": pytest.approx(0.5),
        "technology_stocks": pytest.approx(0.2),
        "target_date": pytest.approx(0.2),
        "cash": pytest.approx(0.05),
        "unclassified": pytest.approx(0.05),
    }


def test_sector_weights_add_up_and_show_what_is_hidden():
    sectors = sector_weights(WEIGHTS, look(), SECTORS)
    assert sectors["Technology"] == pytest.approx(0.248 + 0.0435)
    assert sectors["Communication Services"] == pytest.approx(0.02)
    assert sectors["Cash"] == pytest.approx(0.1)
    assert sectors[NOT_VISIBLE] == pytest.approx(0.5 * (1 - 0.155) + 0.2 * (1 - 0.17))
    assert sum(sectors.values()) == pytest.approx(1.0)


def test_job_risk_flags_employer_stock():
    profile = load_persona("new_grad").profile  # works at Apple (AAPL), Technology
    result = look()
    flag = job_risk_flag(profile, result, sector_weights(WEIGHTS, result, SECTORS))
    assert flag is not None
    assert flag.tickers == ["AAPL"]
    assert flag.severity == Severity.CRITICAL  # 24.8% is also above the 10% single-stock cap
    assert "24.8%" in flag.detail
    assert "industry" not in flag.detail  # Technology is 29%, under the 35% sector cap


def test_job_risk_flags_industry_with_different_spelling():
    profile = load_persona("mid_career").profile  # Kaiser Permanente: no ticker, "Health Care"
    flag = job_risk_flag(profile, lookthrough_exposure({}, {}), {"Healthcare": 0.40, "Technology": 0.60})
    assert flag is not None
    assert flag.tickers == []
    assert "Health Care" in flag.detail and "40.0%" in flag.detail


def test_job_risk_none_when_not_concentrated():
    profile = load_persona("mid_career").profile
    assert job_risk_flag(profile, lookthrough_exposure({}, {}), {"Healthcare": 0.10}) is None


def test_build_exposure_report_matches_shared_schema():
    persona = load_persona("new_grad")
    weights = {"VTI": 0.3, "QQQ": 0.1, "AAPL": 0.3, "VFIFX": 0.2, "CASH": 0.1}
    report, result = build_exposure_report(50_000, weights, HOLDINGS, SECTORS, persona.profile)
    assert isinstance(report, ExposureReport)
    ExposureReport.model_validate(report.model_dump())  # round-trips through the contract
    assert report.top_underlying[0].ticker == "AAPL"
    assert report.job_risk_flag is not None
    assert result.unavailable == ["VFIFX"]
    titles = " | ".join(f.title for f in report.findings)
    assert "AAPL" in titles and "VFIFX" in titles
    assert report.exposure_gaps == []
    assert report.sources[-1].name == "exposure"
