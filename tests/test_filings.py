"""Equity filing tools: hand-built XBRL fixtures with known answers, plus checks against Apple's real 10-K."""

from datetime import date

import pytest

from app.data.edgar_client import company_facts, submissions
from app.schemas import Source
from app.tools import filings
from app.tools.filings import (
    FinancialHistory,
    RiskFactorItem,
    TextBlock,
    altman_z_score,
    annual_reports,
    beneish_m_score,
    cagr,
    diff_risk_factors,
    extract_risk_factors,
    growth_rates,
    heading_similarity,
    html_blocks,
    market_signals,
    piotroski_f_score,
    quality_metrics,
    roic,
    rolling_cagr,
    split_risk_factors,
)

# ---------------------------------------------------------------------------
# Synthetic company facts: two fiscal years, numbers chosen to make every ratio easy to verify by hand.
# ---------------------------------------------------------------------------

Y0, Y1, Y2 = "2022-12-31", "2023-12-31", "2024-12-31"
STARTS = {Y1: "2023-01-01", Y2: "2024-01-01"}


def _duration(values, accn="0000000001-25-000001"):
    return {
        "units": {
            "USD": [
                {
                    "start": STARTS[end],
                    "end": end,
                    "val": v,
                    "form": "10-K",
                    "fy": 2024,
                    "fp": "FY",
                    "accn": accn,
                    "filed": "2025-02-01",
                }
                for end, v in values.items()
            ]
        }
    }


def _instant(values, accn="0000000001-25-000001"):
    return {
        "units": {
            "USD": [
                {"end": end, "val": v, "form": "10-K", "fy": 2024, "fp": "FY", "accn": accn, "filed": "2025-02-01"}
                for end, v in values.items()
            ]
        }
    }


def _shares(values):
    return {
        "units": {
            "shares": [
                {
                    "start": STARTS[end],
                    "end": end,
                    "val": v,
                    "form": "10-K",
                    "accn": "0000000001-25-000001",
                    "filed": "2025-02-01",
                }
                for end, v in values.items()
            ]
        }
    }


SYNTHETIC = {
    "cik": 1,
    "entityName": "Example Corp",
    "facts": {
        "us-gaap": {
            "Revenues": _duration({Y1: 1000.0, Y2: 1200.0}),
            "CostOfRevenue": _duration({Y1: 600.0, Y2: 660.0}),
            "OperatingIncomeLoss": _duration({Y1: 150.0, Y2: 240.0}),
            "NetIncomeLoss": _duration({Y1: 100.0, Y2: 180.0}),
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest": _duration(
                {Y1: 125.0, Y2: 225.0}
            ),
            "IncomeTaxExpenseBenefit": _duration({Y1: 25.0, Y2: 45.0}),
            "NetCashProvidedByUsedInOperatingActivities": _duration({Y1: 120.0, Y2: 220.0}),
            "PaymentsToAcquirePropertyPlantAndEquipment": _duration({Y1: 20.0, Y2: 40.0}),
            "DepreciationDepletionAndAmortization": _duration({Y1: 30.0, Y2: 36.0}),
            "SellingGeneralAndAdministrativeExpense": _duration({Y1: 200.0, Y2: 216.0}),
            "InterestExpense": _duration({Y1: 10.0, Y2: 12.0}),
            "WeightedAverageNumberOfDilutedSharesOutstanding": _shares({Y1: 100.0, Y2: 98.0}),
            "Assets": _instant({Y0: 900.0, Y1: 1000.0, Y2: 1100.0}),
            "AssetsCurrent": _instant({Y1: 400.0, Y2: 500.0}),
            "LiabilitiesCurrent": _instant({Y1: 250.0, Y2: 250.0}),
            "Liabilities": _instant({Y1: 600.0, Y2: 600.0}),
            "StockholdersEquity": _instant({Y1: 400.0, Y2: 500.0}),
            "RetainedEarningsAccumulatedDeficit": _instant({Y1: 300.0, Y2: 440.0}),
            "CashAndCashEquivalentsAtCarryingValue": _instant({Y1: 100.0, Y2: 150.0}),
            "LongTermDebtNoncurrent": _instant({Y1: 300.0, Y2: 280.0}),
            "LongTermDebtCurrent": _instant({Y1: 20.0, Y2: 20.0}),
            "AccountsReceivableNetCurrent": _instant({Y1: 100.0, Y2: 120.0}),
            "PropertyPlantAndEquipmentNet": _instant({Y1: 300.0, Y2: 310.0}),
        }
    },
}


@pytest.fixture
def example():
    return FinancialHistory.from_company_facts(SYNTHETIC, sic=3571)


def test_annual_series_skip_quarters_and_keep_accession():
    facts = {
        "cik": 1,
        "entityName": "X",
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2024-01-01",
                                "end": "2024-12-31",
                                "val": 400,
                                "form": "10-K",
                                "accn": "A-1",
                                "filed": "2025-02-01",
                            },
                            {
                                "start": "2024-10-01",
                                "end": "2024-12-31",
                                "val": 110,
                                "form": "10-K",
                                "accn": "A-1",
                                "filed": "2025-02-01",
                            },  # a quarter inside the 10-K
                            {
                                "start": "2024-01-01",
                                "end": "2024-12-31",
                                "val": 390,
                                "form": "10-Q",
                                "accn": "Q",
                                "filed": "2025-01-01",
                            },
                            {
                                "start": "2024-01-01",
                                "end": "2024-12-31",
                                "val": 405,
                                "form": "10-K",
                                "accn": "A-2",
                                "filed": "2026-02-01",
                            },  # restated in the next 10-K: newest filing wins
                        ]
                    }
                }
            }
        },
    }
    h = FinancialHistory.from_company_facts(facts)
    fact = h.fact("revenue", date(2024, 12, 31))
    assert fact.value == 405 and fact.accession == "A-2"
    assert h.fiscal_year_ends == [date(2024, 12, 31)]


def test_concept_priority_falls_back_per_year():
    facts = {
        "cik": 1,
        "entityName": "X",
        "facts": {
            "us-gaap": {
                "Revenues": _duration({Y1: 10.0}),
                "RevenueFromContractWithCustomerExcludingAssessedTax": _duration({Y2: 20.0}),
            }
        },
    }
    h = FinancialHistory.from_company_facts(facts)
    assert h.series("revenue") == {date(2023, 12, 31): 10.0, date(2024, 12, 31): 20.0}
    assert h.fact("revenue", date(2024, 12, 31)).concept == "RevenueFromContractWithCustomerExcludingAssessedTax"


def test_derived_line_items(example):
    y = date(2024, 12, 31)
    assert example.gross_profit(y) == 540  # revenue - cost when GrossProfit is not tagged
    assert example.free_cash_flow(y) == 180
    assert example.total_debt(y) == 300  # noncurrent + current when LongTermDebt is not tagged
    assert example.ebitda(y) == 276


def test_piotroski_all_nine_signals(example):
    result = piotroski_f_score(example)
    by_name = {s.name: s for s in result.signals}
    assert result.available_signals == 9
    # ROA: 180/1000 = 0.18 vs 100/900 = 0.111 -> improving
    assert by_name["Improving return on assets"].current == pytest.approx(0.18)
    assert by_name["Improving return on assets"].prior == pytest.approx(100 / 900)
    assert by_name["Cash earnings exceed accounting earnings"].passed  # 220 > 180
    # leverage: 280/1050 vs 300/950 -> falling
    assert by_name["Falling leverage"].current == pytest.approx(280 / 1050)
    assert by_name["Improving liquidity"].current == pytest.approx(2.0)
    assert by_name["No new shares issued"].passed
    assert by_name["Improving gross margin"].current == pytest.approx(0.45)  # 540/1200 vs 400/1000
    assert result.score == 9 and result.label == "strong"


def test_piotroski_needs_two_years():
    one_year = {"cik": 1, "entityName": "X", "facts": {"us-gaap": {"Revenues": _duration({Y2: 5.0})}}}
    with pytest.raises(ValueError):
        piotroski_f_score(FinancialHistory.from_company_facts(one_year))


def test_altman_z_by_hand(example):
    result = altman_z_score(example, market_value_equity=1800.0)
    expected = 1.2 * 250 / 1100 + 1.4 * 440 / 1100 + 3.3 * 240 / 1100 + 0.6 * 1800 / 600 + 1.0 * 1200 / 1100
    assert result.z == pytest.approx(expected)
    assert result.zone == "safe"


def test_altman_not_for_banks_and_unavailable_without_price():
    bank = FinancialHistory.from_company_facts(SYNTHETIC, sic=6021)
    assert altman_z_score(bank, 100.0).zone == "not applicable"
    assert altman_z_score(FinancialHistory.from_company_facts(SYNTHETIC), None).zone == "unavailable"


def test_beneish_by_hand(example):
    result = beneish_m_score(example)
    c = result.components
    assert c["DSRI"] == pytest.approx((120 / 1200) / (100 / 1000))
    assert c["SGI"] == pytest.approx(1.2)
    assert c["TATA"] == pytest.approx((180 - 220) / 1100)
    assert c["GMI"] == pytest.approx(0.40 / 0.45)
    assert result.m is not None and result.likely_manipulator is False


def test_roic_by_hand(example):
    # tax rate 45/225 = 20%; NOPAT = 240 * 0.8 = 192
    # invested capital: Y2 500 + 300 - 150 = 650, Y1 400 + 320 - 100 = 620 -> average 635
    assert roic(example) == pytest.approx(192 / 635)


def test_quality_metrics(example):
    q = quality_metrics(example)
    assert q.revenue_growth == pytest.approx(0.2)
    assert q.fcf_margin == pytest.approx(0.15)
    assert q.fcf_conversion == pytest.approx(1.0)
    assert q.accruals_ratio == pytest.approx((180 - 220) / 1050)
    assert q.net_debt == pytest.approx(150)
    assert q.interest_coverage == pytest.approx(20)
    assert q.share_change_1y == pytest.approx(-0.02)
    assert q.revenue_cagr_5y is None  # not enough history: unavailable, never estimated
    assert set(q.as_dict()["margin_history"]) == {Y1, Y2}


def test_growth_helpers():
    assert cagr(100, 121, 2) == pytest.approx(0.1)
    assert cagr(0, 10, 1) is None and cagr(10, None, 1) is None
    rates = growth_rates({date(2020, 1, 1): 100.0, date(2021, 1, 1): 110.0, date(2022, 1, 1): 99.0})
    assert list(rates.values()) == pytest.approx([0.1, -0.1])


# ---------------------------------------------------------------------------
# Apple, from the genuine SEC recording in data/recorded/responses.json (offline)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def apple():
    result = company_facts("320193")
    return FinancialHistory.from_company_facts(result["data"], sic=3571, source=Source.model_validate(result["source"]))


def test_apple_fy2026_matches_the_10k(apple):
    y = date(2026, 9, 26)
    assert apple.latest == y
    assert apple.value("revenue", y) == 478_834_000_000
    assert apple.value("net_income", y) == 132_175_000_000
    assert apple.fact("revenue", y).accession == "0000320193-26-000026"
    # LongTermDebt (incl. current portion) agrees with noncurrent + current, plus commercial paper
    assert apple.total_debt(y) == pytest.approx(
        apple.value("long_term_debt_noncurrent", y)
        + apple.value("long_term_debt_current", y)
        + apple.value("short_term_borrowings", y),
        rel=1e-3,
    )


def test_apple_scores_and_sources(apple):
    assert piotroski_f_score(apple).available_signals == 9
    assert beneish_m_score(apple).m is not None
    sources = apple.sources_for(["revenue", "net_income"], [apple.latest])
    assert len(sources) == 1 and "0000320193-26-000026" in sources[0].detail
    assert sources[0].is_placeholder is False


def test_annual_reports_from_submissions():
    refs = annual_reports(submissions("320193")["data"], limit=2)
    assert [r.accession for r in refs] == ["0000320193-26-000026", "0000320193-25-000079"]
    assert refs[0].url.endswith("/320193/000032019326000026/aapl-20260926.htm")


# ---------------------------------------------------------------------------
# Market signals
# ---------------------------------------------------------------------------


def test_market_signals_consensus_and_missing_data():
    recs = [
        {"period": "2024-01-01", "strongBuy": 10, "buy": 15, "hold": 8, "sell": 1, "strongSell": 0},
        {"period": "2023-10-01", "strongBuy": 5, "buy": 10, "hold": 15, "sell": 3, "strongSell": 1},
    ]
    s = market_signals(recs, {"targetMean": 195}, {"data": [{"change": -100}, {"change": 40}]})
    assert s.consensus == "buy" and s.num_analysts == 34 and s.trend == "improving"
    assert s.insider_net_shares == -60 and s.target_price_mean == 195
    empty = market_signals([], None, {"data": []})
    assert empty.consensus is None and empty.insider_net_shares is None  # missing is not zero


# ---------------------------------------------------------------------------
# 10-K risk factors (HTML shaped like EDGAR inline-XBRL filings, including a table of contents)
# ---------------------------------------------------------------------------

BOLD = "font-weight:700"
BOLD_ITALIC = "font-style:italic;font-weight:700"


def _filing(risks):
    toc = (
        "<table><tr><td>Item 1A.</td><td>Risk Factors</td><td>17</td></tr>"
        "<tr><td>Item 1B.</td><td>Unresolved Staff Comments</td><td>30</td></tr></table>"
    )
    body = ['<div style="display:none"><ix:header>hidden 1A Risk Factors</ix:header></div>', toc]
    body.append(f'<div><span style="{BOLD}">Item 1A.    Risk Factors</span></div>')
    body.append("<div><span>The Company's business can be affected by many factors.</span></div>")
    category = None
    for cat, heading, text in risks:
        if cat != category:
            body.append(f'<div><span style="{BOLD}">{cat}</span></div>')
            category = cat
        body.append(f'<div><span style="{BOLD_ITALIC}">{heading}</span></div>')
        body.append(f"<div><span>{text}</span></div><div><span>More detail.</span></div>")
        body.append("<div><span>Apple Inc. | 2026 Form 10-K | 18</span></div>")
    body.append(f'<div><span style="{BOLD}">Item 1B.    Unresolved Staff Comments</span></div><div>None.</div>')
    return "<html><body>" + "".join(body) + "</body></html>"


CURRENT = [
    (
        "Macroeconomic and Industry Risks",
        "Global economic conditions could materially adversely affect the Company.",
        "Demand may fall.",
    ),
    (
        "Macroeconomic and Industry Risks",
        "The Company depends on component supply from outsourcing partners in Asia.",
        "Supply may be disrupted.",
    ),
    (
        "Legal and Regulatory Compliance Risks",
        "New export controls on advanced AI chips could restrict sales.",
        "New rules apply.",
    ),
]
PRIOR = [
    (
        "Macroeconomic and Industry Risks",
        "Global and regional economic conditions could materially adversely affect the Company.",
        "Demand may fall.",
    ),
    (
        "Macroeconomic and Industry Risks",
        "The Company depends on component supply from outsourcing partners in Asia.",
        "Supply may be disrupted.",
    ),
    ("Financial Risks", "The Company is exposed to credit risk on its investment portfolio.", "Losses possible."),
]


def test_extract_risk_factors_skips_toc_intro_and_page_footers():
    items = extract_risk_factors(_filing(CURRENT))
    assert [i.heading for i in items] == [h for _, h, _ in CURRENT]
    assert items[0].category == "Macroeconomic and Industry Risks"
    assert items[2].category == "Legal and Regulatory Compliance Risks"
    assert items[0].body == "Demand may fall. More detail."  # footer "Apple Inc. | 2026 Form 10-K | 18" dropped


def test_risk_factor_diff_finds_new_removed_and_reworded():
    diff = diff_risk_factors(extract_risk_factors(_filing(CURRENT)), extract_risk_factors(_filing(PRIOR)))
    assert [i.heading for i in diff.new] == ["New export controls on advanced AI chips could restrict sales."]
    assert [i.heading for i in diff.removed] == ["The Company is exposed to credit risk on its investment portfolio."]
    assert len(diff.reworded) == 1 and diff.unchanged == 1
    assert diff.as_dict()["new"][0]["category"] == "Legal and Regulatory Compliance Risks"


def test_heading_similarity_bounds():
    assert heading_similarity("Supply chain risk", "Supply chain risk") == 1.0
    assert heading_similarity("Cybersecurity breaches", "Currency fluctuations") < 0.6
    assert heading_similarity("", "anything") == 0.0
    assert RiskFactorItem("a", "b").category is None


# ---------------------------------------------------------------------------
# Review fixes: gaps, missing data, layouts, caching
# ---------------------------------------------------------------------------


def _gap_history():
    """Fiscal years 2018, 2019 and 2021: 2020 is missing."""
    rows = [
        {"start": f"{y}-01-01", "end": f"{y}-12-31", "val": v, "form": "10-K", "accn": "G", "filed": f"{y + 1}-02-01"}
        for y, v in [(2018, 100.0), (2019, 110.0), (2021, 150.0)]
    ]
    return FinancialHistory.from_company_facts(
        {"cik": 3, "entityName": "Gap", "facts": {"us-gaap": {"Revenues": {"units": {"USD": rows}}}}}
    )


def test_prior_is_by_date_so_gap_years_are_never_skipped():
    h = _gap_history()
    assert h.prior(date(2021, 12, 31)) is None  # 2020 is missing; 2019 is two years back
    assert h.prior(date(2021, 12, 31), 2) == date(2019, 12, 31)
    assert list(growth_rates(h.series("revenue")).values()) == pytest.approx([0.1])  # no fake 2019->2021 step
    assert rolling_cagr(h.series("revenue"), 2) == pytest.approx([(150 / 110) ** 0.5 - 1])
    with pytest.raises(ValueError):
        piotroski_f_score(h)


def test_missing_revenue_is_unavailable_not_a_crash(example):
    facts = {"cik": 1, "entityName": "X", "facts": {"us-gaap": {"NetIncomeLoss": _duration({Y1: 1.0, Y2: 2.0})}}}
    q = quality_metrics(FinancialHistory.from_company_facts(facts))
    assert q.revenue is None and q.revenue_growth is None and q.net_margin is None


def test_debt_missing_this_year_is_none_but_never_tagged_is_zero(example):
    y = date(2024, 12, 31)
    assert example.debt_or_zero(y) == 300
    no_debt = FinancialHistory.from_company_facts(
        {"cik": 1, "entityName": "X", "facts": {"us-gaap": {"Revenues": _duration({Y1: 1.0, Y2: 2.0})}}}
    )
    assert no_debt.debt_or_zero(y) == 0.0
    partial = {
        "cik": 1,
        "entityName": "X",
        "facts": {"us-gaap": {"Revenues": _duration({Y1: 1.0, Y2: 2.0}), "LongTermDebt": _instant({Y1: 5.0})}},
    }
    assert FinancialHistory.from_company_facts(partial).debt_or_zero(y) is None


def test_inline_bold_lead_sentence_is_a_heading():
    html = (
        "<div><b>Item 1A. Risk Factors</b></div>"
        "<p>Intro text.</p>"
        "<p><b>Competition could reduce our margins.</b> Rivals cut prices. More text.</p>"
        "<p>Second paragraph.</p>"
        "<p><b>We rely on a single supplier for chips.</b> Shortages happen.</p>"
        "<div><b>Item 1B. Unresolved Staff Comments</b></div>"
    )
    items = extract_risk_factors(html)
    assert [i.heading for i in items] == [
        "Competition could reduce our margins.",
        "We rely on a single supplier for chips.",
    ]
    assert items[0].body == "Rivals cut prices. More text. Second paragraph."


def test_headings_without_periods_are_not_lost():
    blocks = [
        TextBlock("Supply chain disruptions", 1.0),
        TextBlock("Body one.", 0.0),
        TextBlock("Currency fluctuations", 1.0),
        TextBlock("Body two.", 0.0),
    ]
    items = split_risk_factors(blocks)
    assert [i.heading for i in items] == ["Supply chain disruptions", "Currency fluctuations"]
    assert items[1].body == "Body two."


def test_table_cells_and_entities_are_spaced_and_decoded_once():
    blocks = html_blocks("<table><tr><td>Item&nbsp;1A.</td><td>Risk&amp;Factors</td></tr></table><p>&amp;lt;</p>")
    assert blocks[0].text == "Item 1A. Risk&Factors"
    assert blocks[1].text == "&lt;"  # decoded exactly once


def test_unrecognized_layout_is_reported_not_cached(monkeypatch, tmp_path):
    from app.data.cache import DataError

    monkeypatch.setenv("FOLIOMIND_OFFLINE", "0")
    monkeypatch.setenv("FOLIOMIND_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(filings, "_download_filing", lambda url: "<html><p>No item 1A here</p></html>")
    ref = filings.FilingRef("0000000001", "0000000001-26-000001", "2026-01-01", "2025-12-31", "x.htm")
    with pytest.raises(DataError, match="No risk factors"):
        filings.risk_factors(ref)
    assert list(tmp_path.iterdir()) == []  # nothing cached, so a later fix is not masked for 30 days


def test_live_risk_factor_fetch_parses_and_caches(monkeypatch, tmp_path):
    monkeypatch.setenv("FOLIOMIND_OFFLINE", "0")
    monkeypatch.setenv("FOLIOMIND_CACHE_DIR", str(tmp_path))
    calls = []
    monkeypatch.setattr(filings, "_download_filing", lambda url: calls.append(url) or _filing(CURRENT))
    ref = filings.FilingRef("0000320193", "0000320193-26-000026", "2026-11-03", "2026-09-26", "aapl-20260926.htm")
    first = filings.risk_factors(ref)
    second = filings.risk_factors(ref)
    assert len(calls) == 1  # second call served from the cache
    assert first == second and len(first["data"]["items"]) == 3
    assert first["source"]["url"].endswith("aapl-20260926.htm")


def test_sec_contact_is_required(monkeypatch):
    from app.data.cache import DataError

    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "FolioMind someone@example.com")
    with pytest.raises(DataError, match="real contact"):
        filings._sec_user_agent()


# ---------------------------------------------------------------------------
# Layouts seen in real 10-Ks (validated on 51 filings; see scripts/validate_risk_parser.py)
# ---------------------------------------------------------------------------


def _doc(*blocks, title="<div><b>Item 1A. Risk Factors</b></div>", end="<div><b>Item 1B. Unresolved</b></div>"):
    return "<html>" + title + "".join(blocks) + end + "</html>"


def B(text):  # bold standalone line
    return f"<div><b>{text}</b></div>"


def P(text):  # plain paragraph
    return f"<p>{text}</p>"


BODY = "This is the body text of the risk and it explains what could happen in some detail."


def test_title_case_headings_without_periods_amazon():
    html = _doc(
        P("Please carefully consider the following discussion of significant factors."),
        B("Business and Industry Risks"),
        B("We Face Intense Competition"),
        P(BODY),
        P(BODY),
        B("We Have Foreign Exchange Risk"),
        P(BODY),
        B("Operating Risks"),
        B("We Could Be Harmed by Data Loss"),
        P(BODY),
    )
    items = extract_risk_factors(html)
    assert [(i.category, i.heading) for i in items] == [
        ("Business and Industry Risks", "We Face Intense Competition"),
        ("Business and Industry Risks", "We Have Foreign Exchange Risk"),
        ("Operating Risks", "We Could Be Harmed by Data Loss"),
    ]


def test_inline_headings_with_colon_or_dash_ibm_unp():
    html = _doc(
        B("Risks Related to Our Business"),
        P(f"<b>Downturn in Client Spending Could Impact the Company:</b> {BODY}"),
        P(f"<b>We Transport Hazardous Materials</b> – {BODY}"),
    )
    items = extract_risk_factors(html)
    assert [i.heading for i in items] == [
        "Downturn in Client Spending Could Impact the Company",
        "We Transport Hazardous Materials",
    ]
    assert items[1].body.startswith("This is the body")
    assert {i.category for i in items} == {"Risks Related to Our Business"}


def test_category_with_intro_then_short_inline_labels_exxon():
    html = _doc(
        B("Supply and Demand"),
        P("The oil and gas businesses are commodity businesses, which means results vary."),
        P(f"<b>Economic conditions.</b> {BODY}"),
        P(f"<b>Other demand factors.</b> {BODY}"),
        B("Government and Political Factors"),
        P("Results can be adversely affected by political or regulatory developments."),
        P(f"<b>Access limitations.</b> {BODY}"),
    )
    items = extract_risk_factors(html)
    assert [(i.category, i.heading) for i in items] == [
        ("Supply and Demand", "Economic conditions."),
        ("Supply and Demand", "Other demand factors."),
        ("Government and Political Factors", "Access limitations."),
    ]
    # the category's own intro paragraph must not leak into the previous risk's body
    assert "political or regulatory" not in items[1].body


def test_caps_categories_subheadings_and_running_headers_microsoft():
    sentence = "We face intense competition across all markets, which could adversely affect results."
    html = _doc(
        P("STRATEGIC AND COMPETITIVE RISKS"),
        B(sentence),
        B("Competition in the technology sector"),
        P(BODY),
        P("PART I"),
        P("Item 1A"),
        B("Business model competition"),
        P(BODY),
        P(f"<b>Our focus on cloud services presents execution and competitive risks.</b> {BODY}"),
        P(f"<b>We make significant investments that may not achieve expected returns.</b> {BODY}"),
        P("OPERATIONAL RISKS"),
        P(f"<b>We may have excessive outages and disruptions of our online services.</b> {BODY}"),
        P(f"<b>We may experience supply or quality problems in our hardware businesses.</b> {BODY}"),
        B("Other digital safety abuses"),
        P(BODY),
    )
    items = extract_risk_factors(html)
    assert [i.heading for i in items][:1] == [sentence]
    assert items[0].category == "STRATEGIC AND COMPETITIVE RISKS"
    assert "Competition in the technology sector" in items[0].body  # sub-heading stays in the body
    assert "PART I" not in items[0].body and "Item 1A" not in items[0].body
    assert items[-1].category == "OPERATIONAL RISKS"  # sub-heading did not become a category
    assert "Other digital safety abuses" in items[-1].body


def test_bold_intro_paragraphs_are_not_risks_tesla_abbvie():
    intro = "You should carefully consider the risks described below together with the other information " * 3
    html = _doc(
        B(intro), B("Risks Related to Growth"), B("We may experience delays in launching our products."), P(BODY)
    )
    items = extract_risk_factors(html)
    assert [i.heading for i in items] == ["We may experience delays in launching our products."]


def test_risk_factor_summary_is_skipped_nvidia():
    html = _doc(
        B("Risk Factors Summary"),
        B("Risks Related to Our Industry"),
        P("•Failure to meet the needs of our industry may adversely impact results."),
        P("•Competition could adversely impact our market share."),
        B("Risks Related to Our Industry"),
        B("Failure to meet the evolving needs of our industry may adversely impact results."),
        P(BODY),
        B("Competition could adversely impact our market share and financial results."),
        P(BODY),
    )
    items = extract_risk_factors(html)
    assert len(items) == 2 and all(i.category == "Risks Related to Our Industry" for i in items)
    assert not any(i.heading.startswith("•") or "•" in i.body for i in items)


def test_titled_section_without_item_number_citi_morgan_stanley():
    toc = (
        "<table><tr><td>RISK FACTORS</td><td>50</td></tr>"
        "<tr><td>NET ZERO AND SUSTAINABILITY</td><td>65</td></tr></table>"
    )
    body = "".join(
        [
            B("RISK FACTORS"),
            P("The following discussion presents what management believes could be the material risks."),
            B("MARKET-RELATED RISKS"),
            B("Macroeconomic Challenges Could Continue to Have a Negative Impact on Citi."),
            P(BODY),
            B("NET ZERO AND SUSTAINABILITY"),
            P("Unrelated later section text that must not be included in any risk."),
        ]
    )
    items = extract_risk_factors("<html>" + toc + body + "</html>")
    assert [i.heading for i in items] == ["Macroeconomic Challenges Could Continue to Have a Negative Impact on Citi."]
    assert items[0].category == "MARKET-RELATED RISKS"
    assert "Unrelated" not in items[0].body


def test_cross_referenced_risk_factors_are_unavailable_wells_fargo():
    html = _doc(P("Information in response to this Item 1A can be found in the 2024 Annual Report to Shareholders."))
    assert extract_risk_factors(html) == []


def test_rewritten_heading_matches_on_body_text_citi():
    body = (
        "The credit rating agencies continuously evaluate Citi and certain of its subsidiaries and their ratings "
        "of long-term debt and short-term obligations are based on firm-specific factors including liquidity."
    )
    current = [RiskFactorItem("A Ratings Downgrade Could Adversely Impact Citi's Funding and Liquidity.", body)]
    prior = [
        RiskFactorItem("Credit Rating Agencies Continuously Review the Credit Ratings of Citi.", body + " More."),
        RiskFactorItem("The Transition Away from LIBOR Could Have Adverse Consequences.", "Benchmark rates change."),
    ]
    diff = diff_risk_factors(current, prior)
    assert diff.new == [] and len(diff.reworded) == 1
    assert [r.heading for r in diff.removed] == ["The Transition Away from LIBOR Could Have Adverse Consequences."]
    unrelated = diff_risk_factors([RiskFactorItem("Cyber attacks could hurt us.", "Hackers breach systems.")], prior)
    assert len(unrelated.new) == 1  # unrelated bodies never match
