"""DCF, reverse DCF, assumption bounds and the rule-based view."""

from dataclasses import replace
from datetime import date

import pytest

from app.data.edgar_client import company_facts
from app.data.yfinance_client import profile
from app.tools.filings import FinancialHistory, PiotroskiResult, piotroski_f_score
from app.tools.valuation import (
    AssumptionOutOfRange,
    DCFInputs,
    base_rate,
    capm_discount_rate,
    dcf_value_per_share,
    historical_ranges,
    project_fcf,
    reverse_dcf_growth,
    rule_based_view,
    sensitivity_grid,
    validate_assumptions,
    value_company,
)

SIMPLE = DCFInputs(
    revenue=100.0,
    growth=0.0,
    fcf_margin=0.1,
    discount_rate=0.10,
    terminal_growth=0.0,
    net_debt=0.0,
    shares=1.0,
)


def test_zero_growth_dcf_is_a_perpetuity():
    # Constant FCF of 10 forever at 10% is worth exactly 100.
    assert dcf_value_per_share(SIMPLE) == pytest.approx(100.0)
    assert dcf_value_per_share(replace(SIMPLE, net_debt=20.0, shares=2.0)) == pytest.approx(40.0)


def test_projection_fades_to_terminal_growth():
    flows = project_fcf(replace(SIMPLE, growth=0.10, terminal_growth=0.0))
    assert len(flows) == 10
    assert flows[0] == pytest.approx(11.0)
    assert flows[4] == pytest.approx(10 * 1.1**5)
    assert flows[-1] == pytest.approx(flows[-2])  # last fade year grows at the terminal rate (0%)


def test_discount_rate_must_exceed_terminal_growth():
    with pytest.raises(AssumptionOutOfRange):
        dcf_value_per_share(replace(SIMPLE, terminal_growth=0.10))


def test_reverse_dcf_recovers_the_growth_that_produced_the_price():
    truth = replace(SIMPLE, growth=0.08, terminal_growth=0.02)
    price = dcf_value_per_share(truth)
    assert reverse_dcf_growth(price, replace(truth, growth=0.0)) == pytest.approx(0.08, abs=1e-5)
    assert reverse_dcf_growth(price * 1000, truth) is None  # no growth in range justifies it


def test_base_rate_counts_windows():
    assert base_rate(0.10, [0.05, 0.10, 0.20, 0.30]) == 0.75
    assert base_rate(None, [0.1]) is None


def test_capm_defaults_are_labeled():
    rate, notes = capm_discount_rate(None, None)
    assert rate == pytest.approx(0.04 + 0.05)
    assert len(notes) == 2
    assert capm_discount_rate(1.2, 0.045)[0] == pytest.approx(0.045 + 1.2 * 0.05)


def test_sensitivity_grid_shape_and_monotonic():
    grid = sensitivity_grid(replace(SIMPLE, growth=0.05, terminal_growth=0.02))
    values = grid["values_per_share"]
    assert len(values) == 5 and all(len(row) == 5 for row in values)
    assert values[0][2] > values[4][2]  # higher discount rate -> lower value
    assert values[2][4] > values[2][0]  # higher growth -> higher value


# ---------------------------------------------------------------------------
# Apple (genuine SEC + Yahoo recordings)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def apple():
    return FinancialHistory.from_company_facts(company_facts("320193")["data"], sic=3571)


APPLE_PRICE = profile("AAPL")["data"]["currentPrice"]  # read from the cassette, never hard-coded


@pytest.fixture(scope="module")
def apple_valuation(apple):
    p = profile("AAPL")["data"]
    return value_company(apple, "AAPL", price=p["currentPrice"], beta=p["beta"], risk_free=0.042)


def test_apple_ranges_come_from_history(apple):
    r = historical_ranges(apple)
    assert r.years[-1] == date(2026, 9, 26)
    assert len(r.annual_growth) == 10
    assert r.growth_min <= r.growth_p20 <= r.growth_median <= r.growth_p80 <= r.growth_max
    assert len(r.fcf_margins) == 5


def test_apple_scenarios_are_ordered(apple_valuation):
    v = apple_valuation.values
    assert v["bear"] < v["base"] < v["bull"]
    schema = apple_valuation.to_schema()
    assert schema.current_price == APPLE_PRICE
    assert schema.reverse_dcf_implied_growth == apple_valuation.implied_growth
    assert "discount_rate" in schema.assumptions


def test_apple_reverse_dcf_reprices(apple_valuation):
    g = apple_valuation.implied_growth
    assert g is not None
    base = apple_valuation.scenarios["base"]
    assert dcf_value_per_share(replace(base, growth=g)) == pytest.approx(APPLE_PRICE, rel=1e-4)
    assert "implies" in apple_valuation.headline()


def test_out_of_range_assumptions_are_rejected(apple, apple_valuation):
    ranges = historical_ranges(apple)
    base = apple_valuation.scenarios["base"]
    validate_assumptions(base, ranges)  # the default base case is always valid
    with pytest.raises(AssumptionOutOfRange, match="growth"):
        validate_assumptions(replace(base, growth=0.60), ranges)
    with pytest.raises(AssumptionOutOfRange, match="FCF margin"):
        validate_assumptions(replace(base, fcf_margin=0.60), ranges)
    with pytest.raises(AssumptionOutOfRange):
        value_company(apple, "AAPL", price=APPLE_PRICE, overrides={"base": replace(base, growth=0.60)})


def test_rule_based_view_is_capped_and_sourced(apple, apple_valuation):
    view = rule_based_view(apple_valuation, piotroski_f_score(apple))
    assert view is not None and view.long == ["AAPL"] and view.kind == "absolute"
    assert abs(view.expected_return) <= 0.15
    assert 0.05 <= view.confidence <= 0.8
    assert view.sources and view.sources[-1].name == "valuation"


def test_no_view_when_price_is_near_fair_value(apple_valuation):
    near = replace(apple_valuation, current_price=apple_valuation.values["base"] * 1.01)
    assert rule_based_view(near, PiotroskiResult(5, 9, [], date(2026, 9, 26))) is None


def test_collect_evidence_offline_lists_what_is_missing():
    from app.agents.research_equity import collect_evidence

    e = collect_evidence("AAPL", today=date(2026, 11, 15))
    assert e["piotroski"]["score"] == 9
    assert e["valuation"]["current_price"] == APPLE_PRICE
    assert e["price"]["field"] == "currentPrice"
    assert e["quality"]["roic"] is not None
    assert any(u.startswith("risk_factors") for u in e["unavailable"])  # not recorded yet: shown, not guessed
    assert e["market_signals"]["is_placeholder"] is True  # illustrative Finnhub cassette stays labeled
    assert any("0000320193-26-000026" in (s.get("detail") or "") for s in e["sources"])
    import json

    json.dumps(e, allow_nan=False)  # strict JSON: what the LLM and the dashboard receive
    assert collect_evidence("ZZZZ")["found"] is False


def test_overrides_may_only_change_assumptions(apple, apple_valuation):
    base = apple_valuation.scenarios["base"]
    with pytest.raises(AssumptionOutOfRange, match="only growth"):
        value_company(apple, "AAPL", price=APPLE_PRICE, overrides={"base": replace(base, net_debt=-1e12)})
    with pytest.raises(AssumptionOutOfRange, match="unknown scenario"):
        value_company(apple, "AAPL", price=APPLE_PRICE, overrides={"moon": base})
    with pytest.raises(AssumptionOutOfRange, match="ordered"):  # base pushed above bull
        bull = apple_valuation.scenarios["bull"]
        value_company(apple, "AAPL", price=APPLE_PRICE, overrides={"base": replace(bull, discount_rate=0.07)})
    ok = value_company(apple, "AAPL", price=APPLE_PRICE, overrides={"base": replace(base, growth=0.06)})
    assert ok.scenarios["base"].growth == 0.06


def _annual(values: dict[int, float], *, instant: bool = False) -> dict:
    rows = []
    for year, v in values.items():
        row = {"end": f"{year}-12-31", "val": v, "form": "10-K", "accn": f"X-{year}", "filed": f"{year + 1}-02-01"}
        if not instant:
            row["start"] = f"{year}-01-01"
        rows.append(row)
    return {"units": {"USD": rows}}


def test_no_dcf_for_cash_burning_company():
    years = range(2016, 2022)
    burner = FinancialHistory.from_company_facts(
        {
            "cik": 2,
            "entityName": "Burner",
            "facts": {
                "us-gaap": {
                    "Revenues": _annual({y: 100.0 * 1.1 ** (y - 2016) for y in years}),
                    "NetCashProvidedByUsedInOperatingActivities": _annual({y: -20.0 for y in years}),
                    "PaymentsToAcquirePropertyPlantAndEquipment": _annual({y: 5.0 for y in years}),
                    "CashAndCashEquivalentsAtCarryingValue": _annual({y: 50.0 for y in years}, instant=True),
                }
            },
        }
    )
    assert burner.debt_or_zero(burner.latest) == 0.0  # never tags debt -> debt-free, not "missing"
    with pytest.raises(ValueError, match="not meaningful"):
        value_company(burner, "BURN", price=10.0, shares=1.0)


def test_recorder_never_replaces_existing_recordings():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "scripts" / "record_equity_cassette.py"
    spec = importlib.util.spec_from_file_location("record_equity_cassette", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cassette = {"old": {"response": {"data": 1}}}
    written = module.merge_new(cassette, {"old": {"data": 2}, "new": {"data": 3}})
    assert written == ["new"] and cassette["old"]["response"]["data"] == 1
    assert module.merge_new(cassette, {"old": {"data": 2}}, refresh=True) == ["old"]
