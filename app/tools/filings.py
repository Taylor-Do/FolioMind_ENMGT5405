"""SEC filing parsing, quality scores and 10-K risk factors. Owner: Nishitha Bodipati (Merge #4).

Everything here is deterministic. No LLM, and the only network access goes through the shared cache
(`app.data.cache.fetch`), which honors offline mode. The Equity Analyst agent (Merge #8) calls these
functions as tools and only *interprets* their output.

What it does
------------
1. `FinancialHistory.from_company_facts` turns raw XBRL company facts (Lakshmi's `edgar_client`) into
   clean fiscal-year series. Every value keeps the accession number of the 10-K it came from, so any
   number on the dashboard can be traced back to the exact filing (the verifier relies on this).
2. Quality scores computed from those series: Piotroski F (with all nine signals itemized), Altman Z,
   Beneish M (earnings-manipulation screen), Sloan accruals, ROIC, FCF margin and conversion,
   dilution, margins and revenue CAGR.
3. 10-K Item 1A (Risk Factors) extraction and a year-over-year diff, so the agent can say which risks
   are NEW this year instead of summarizing boilerplate.

Conventions (same as app/schemas/agents.py): money in USD, ratios and growth rates as decimals.
A metric that cannot be computed from the filings is `None` (shown as "unavailable"), never estimated.
"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date
from difflib import SequenceMatcher
from html.parser import HTMLParser

from app.schemas import Source

SEC_ARCHIVES = "https://www.sec.gov/Archives/edgar/data"

# Fiscal-year duration facts span 52 or 53 weeks (364 or 371 days); allow a little slack.
_MIN_YEAR_DAYS, _MAX_YEAR_DAYS = 350, 380
_ANNUAL_FORMS = {"10-K", "10-K/A"}
# Fiscal year-ends drift by up to a week (52/53-week years); "n years earlier" allows this much slack.
_YEAR_END_SLACK_DAYS = 20

# Banks, insurers and REITs (SIC 6000-6999) have balance sheets that Altman Z and Beneish M were not built for.
FINANCIAL_SIC = range(6000, 7000)

# Stock tickers in config/universe.yaml (plus a few common mega-caps) -> SEC CIK, so the demo needs no
# lookup. Anything else is resolved through SEC's company_tickers.json.
KNOWN_CIKS: dict[str, str] = {
    "AAPL": "0000320193",
    "MSFT": "0000789019",
    "NVDA": "0001045810",
    "GOOGL": "0001652044",
    "AMZN": "0001018724",
    "META": "0001326801",
}

# metric -> (period kind, unit, XBRL concepts in priority order). Companies switch tags over the years,
# so for each fiscal year the first concept that has a value wins.
CONCEPTS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "revenue": (
        "duration",
        "USD",
        (
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "Revenues",
            "SalesRevenueNet",
            "RevenueFromContractWithCustomerIncludingAssessedTax",
            "SalesRevenueGoodsNet",
        ),
    ),
    "cost_of_revenue": (
        "duration",
        "USD",
        ("CostOfGoodsAndServicesSold", "CostOfRevenue", "CostOfGoodsSold", "CostOfServices"),
    ),
    "gross_profit": ("duration", "USD", ("GrossProfit",)),
    "operating_income": ("duration", "USD", ("OperatingIncomeLoss",)),
    "net_income": ("duration", "USD", ("NetIncomeLoss", "ProfitLoss")),
    "pretax_income": (
        "duration",
        "USD",
        (
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
        ),
    ),
    "income_tax": ("duration", "USD", ("IncomeTaxExpenseBenefit",)),
    "interest_expense": ("duration", "USD", ("InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt")),
    "d_and_a": (
        "duration",
        "USD",
        (
            "DepreciationDepletionAndAmortization",
            "DepreciationAmortizationAndAccretionNet",
            "DepreciationAndAmortization",
        ),
    ),
    "sga": ("duration", "USD", ("SellingGeneralAndAdministrativeExpense",)),
    "operating_cash_flow": (
        "duration",
        "USD",
        (
            "NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
        ),
    ),
    "capex": ("duration", "USD", ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets")),
    "stock_comp": ("duration", "USD", ("ShareBasedCompensation", "AllocatedShareBasedCompensationExpense")),
    "diluted_shares": ("duration", "shares", ("WeightedAverageNumberOfDilutedSharesOutstanding",)),
    "total_assets": ("instant", "USD", ("Assets",)),
    "current_assets": ("instant", "USD", ("AssetsCurrent",)),
    "current_liabilities": ("instant", "USD", ("LiabilitiesCurrent",)),
    "total_liabilities": ("instant", "USD", ("Liabilities",)),
    "equity": (
        "instant",
        "USD",
        ("StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
    ),
    "retained_earnings": ("instant", "USD", ("RetainedEarningsAccumulatedDeficit",)),
    "cash": (
        "instant",
        "USD",
        ("CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"),
    ),
    "short_term_investments": (
        "instant",
        "USD",
        ("MarketableSecuritiesCurrent", "ShortTermInvestments", "AvailableForSaleSecuritiesDebtSecuritiesCurrent"),
    ),
    "long_term_investments": ("instant", "USD", ("MarketableSecuritiesNoncurrent", "LongTermInvestments")),
    "long_term_debt_total": ("instant", "USD", ("LongTermDebt",)),
    "long_term_debt_noncurrent": ("instant", "USD", ("LongTermDebtNoncurrent",)),
    "long_term_debt_current": ("instant", "USD", ("LongTermDebtCurrent",)),
    "short_term_borrowings": ("instant", "USD", ("CommercialPaper", "ShortTermBorrowings")),
    "receivables": ("instant", "USD", ("AccountsReceivableNetCurrent",)),
    "ppe_net": ("instant", "USD", ("PropertyPlantAndEquipmentNet",)),
}


# ---------------------------------------------------------------------------
# Fiscal-year series with provenance
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Fact:
    """One reported value and exactly where it came from."""

    metric: str
    concept: str
    value: float
    period_end: date
    accession: str
    filed: date
    form: str


def _parse_date(text: str | None) -> date | None:
    return date.fromisoformat(text) if text else None


def _annual_facts(us_gaap: Mapping, metric: str) -> dict[date, Fact]:
    """period_end -> Fact for one metric, taking fiscal-year values from 10-K filings only.

    Concepts are tried in priority order and the first one reported for a year is used, so one series never
    mixes definitions (e.g. cash with vs. without restricted cash). Within that concept, when later 10-Ks
    repeat or restate a year, the most recently filed figure wins (as-restated, comparable across years).
    """
    kind, unit, concepts = CONCEPTS[metric]
    chosen: dict[date, Fact] = {}
    for concept in concepts:
        rows = us_gaap.get(concept, {}).get("units", {}).get(unit, [])
        best: dict[date, Fact] = {}
        for row in rows:
            if row.get("form") not in _ANNUAL_FORMS or row.get("val") is None:
                continue
            end, start = _parse_date(row.get("end")), _parse_date(row.get("start"))
            if end is None:
                continue
            if kind == "duration":
                if start is None or not _MIN_YEAR_DAYS <= (end - start).days <= _MAX_YEAR_DAYS:
                    continue
            elif start is not None:
                continue
            fact = Fact(
                metric=metric,
                concept=concept,
                value=float(row["val"]),
                period_end=end,
                accession=str(row.get("accn", "")),
                filed=_parse_date(row.get("filed")) or end,
                form=str(row.get("form")),
            )
            if end not in best or fact.filed > best[end].filed:
                best[end] = fact
        for end, fact in best.items():
            chosen.setdefault(end, fact)  # earlier concept in the priority list wins
    return chosen


@dataclass
class FinancialHistory:
    """Fiscal-year financial series for one company, built from SEC XBRL company facts."""

    cik: str
    company_name: str
    fiscal_year_ends: list[date]
    facts: dict[str, dict[date, Fact]]
    sic: int | None = None
    source: Source | None = None

    @classmethod
    def from_company_facts(
        cls, company_facts: Mapping, *, sic: int | None = None, source: Source | None = None
    ) -> FinancialHistory:
        """`company_facts` is the `data` of `edgar_client.company_facts(cik)`."""
        us_gaap = company_facts.get("facts", {}).get("us-gaap", {})
        facts = {metric: _annual_facts(us_gaap, metric) for metric in CONCEPTS}
        # Fiscal years are the period ends of annual revenue (falling back to net income).
        anchors = facts["revenue"] or facts["net_income"]
        cik = str(company_facts.get("cik", "")).zfill(10)
        return cls(
            cik=cik,
            company_name=str(company_facts.get("entityName", "")),
            fiscal_year_ends=sorted(anchors),
            facts=facts,
            sic=sic,
            source=source,
        )

    # -- access ---------------------------------------------------------------

    def fact(self, metric: str, year_end: date) -> Fact | None:
        return self.facts.get(metric, {}).get(year_end)

    def value(self, metric: str, year_end: date) -> float | None:
        fact = self.fact(metric, year_end)
        return fact.value if fact else None

    def series(self, metric: str) -> dict[date, float]:
        """Fiscal-year values of one metric, oldest first."""
        years = set(self.fiscal_year_ends)
        return {end: f.value for end, f in sorted(self.facts.get(metric, {}).items()) if end in years}

    @property
    def latest(self) -> date:
        if not self.fiscal_year_ends:
            raise ValueError("No fiscal years found in company facts")
        return self.fiscal_year_ends[-1]

    def opening(self, metric: str, year_end: date) -> float | None:
        """Balance at the start of the fiscal year (the previous year-end), even if that year has no revenue."""
        candidates = [d for d in self.facts.get(metric, {}) if _MIN_YEAR_DAYS <= (year_end - d).days <= _MAX_YEAR_DAYS]
        return self.facts[metric][max(candidates)].value if candidates else None

    def prior(self, year_end: date, years_back: int = 1) -> date | None:
        """The fiscal year-end `years_back` years earlier, by date, so a missing year is never skipped over."""
        target = years_back * 365.25
        for candidate in reversed(self.fiscal_year_ends):
            if abs((year_end - candidate).days - target) <= _YEAR_END_SLACK_DAYS:
                return candidate
        return None

    # -- derived line items ---------------------------------------------------

    def gross_profit(self, y: date) -> float | None:
        reported = self.value("gross_profit", y)
        if reported is not None:
            return reported
        revenue, cost = self.value("revenue", y), self.value("cost_of_revenue", y)
        return revenue - cost if revenue is not None and cost is not None else None

    def free_cash_flow(self, y: date) -> float | None:
        cfo, capex = self.value("operating_cash_flow", y), self.value("capex", y)
        return cfo - capex if cfo is not None and capex is not None else None

    def total_debt(self, y: date) -> float | None:
        """Long-term debt including its current portion, plus commercial paper / short-term borrowings."""
        long_term = self.value("long_term_debt_total", y)
        if long_term is None:
            parts = [self.value("long_term_debt_noncurrent", y), self.value("long_term_debt_current", y)]
            long_term = sum(p for p in parts if p is not None) if any(p is not None for p in parts) else None
        short_term = self.value("short_term_borrowings", y)
        if long_term is None and short_term is None:
            return None
        return (long_term or 0.0) + (short_term or 0.0)

    def debt_or_zero(self, y: date) -> float | None:
        """`total_debt`, or 0.0 for a company that never tags debt (debt-free); None if only this year is missing."""
        debt = self.total_debt(y)
        if debt is not None:
            return debt
        return None if any(self.facts.get(m) for m in _DEBT_METRICS) else 0.0

    def long_term_debt(self, y: date) -> float | None:
        """Non-current long-term debt (Piotroski and Beneish leverage); same zero/None rule as `debt_or_zero`."""
        for metric in ("long_term_debt_noncurrent", "long_term_debt_total"):
            value = self.value(metric, y)
            if value is not None:
                return value
        return None if any(self.facts.get(m) for m in _DEBT_METRICS) else 0.0

    def liquid_assets(self, y: date) -> float | None:
        cash = self.value("cash", y)
        if cash is None:
            return None
        return cash + (self.value("short_term_investments", y) or 0.0)

    def ebitda(self, y: date) -> float | None:
        ebit, da = self.value("operating_income", y), self.value("d_and_a", y)
        return ebit + da if ebit is not None and da is not None else None

    def sources_for(self, metrics: Iterable[str], years: Iterable[date]) -> list[Source]:
        """One Source per distinct 10-K behind the given metrics and years (accession number in `detail`)."""
        seen: dict[str, Fact] = {}
        for metric in metrics:
            for year in years:
                fact = self.fact(metric, year)
                if fact and fact.accession not in seen:
                    seen[fact.accession] = fact
        return [
            Source(
                name="SEC EDGAR 10-K (XBRL)",
                url=filing_index_url(self.cik, accession),
                retrieved_at=self.source.retrieved_at if self.source else None,
                detail=f"accession {accession}, filed {fact.filed.isoformat()}",
                is_placeholder=bool(self.source and self.source.is_placeholder),
            )
            for accession, fact in sorted(seen.items())
        ]


_DEBT_METRICS = ("long_term_debt_total", "long_term_debt_noncurrent", "long_term_debt_current", "short_term_borrowings")


def filing_index_url(cik: str, accession: str) -> str:
    return f"{SEC_ARCHIVES}/{int(cik)}/{accession.replace('-', '')}/{accession}-index.htm"


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def _average(a: float | None, b: float | None) -> float | None:
    if a is None and b is None:
        return None
    if a is None or b is None:
        return a if b is None else b
    return (a + b) / 2


def cagr(start_value: float | None, end_value: float | None, years: float) -> float | None:
    """Compound annual growth rate; None when either end is missing or non-positive."""
    if start_value is None or end_value is None or start_value <= 0 or end_value <= 0 or years <= 0:
        return None
    return (end_value / start_value) ** (1 / years) - 1


def _years_apart(later: date, earlier: date, years: int) -> bool:
    return abs((later - earlier).days - years * 365.25) <= _YEAR_END_SLACK_DAYS


def growth_rates(series: Mapping[date, float]) -> dict[date, float]:
    """Year-over-year growth between fiscal years exactly one year apart (a gap year is never one step)."""
    items = sorted(series.items())
    return {
        end: value / prev - 1
        for (start, prev), (end, value) in zip(items, items[1:], strict=False)
        if prev > 0 and _years_apart(end, start, 1)
    }


def rolling_cagr(series: Mapping[date, float], years: int) -> list[float]:
    """CAGR over every window of exactly `years` fiscal years in the series."""
    ends = sorted(series)
    out = []
    for end in ends:
        start = next((d for d in ends if _years_apart(end, d, years)), None)
        if start is not None and (value := cagr(series[start], series[end], years)) is not None:
            out.append(value)
    return out


# ---------------------------------------------------------------------------
# Quality scores
# ---------------------------------------------------------------------------


@dataclass
class Signal:
    """One itemized test inside a composite score, so the dashboard can show *why* a score is what it is."""

    name: str
    passed: bool | None  # None = inputs unavailable
    current: float | None = None
    prior: float | None = None
    explanation: str = ""


@dataclass
class PiotroskiResult:
    score: int
    available_signals: int
    signals: list[Signal]
    year_end: date

    @property
    def label(self) -> str:
        if self.available_signals < 9:
            return f"{self.score}/{self.available_signals} signals available"
        return "strong" if self.score >= 7 else "weak" if self.score <= 3 else "average"


def _roa_beginning_assets(h: FinancialHistory, y: date) -> float | None:
    return _ratio(h.value("net_income", y), h.opening("total_assets", y))


def _average_assets(h: FinancialHistory, y: date) -> float | None:
    return _average(h.value("total_assets", y), h.opening("total_assets", y))


def _leverage(h: FinancialHistory, y: date) -> float | None:
    return _ratio(h.long_term_debt(y), _average_assets(h, y))


def _current_ratio(h: FinancialHistory, y: date) -> float | None:
    return _ratio(h.value("current_assets", y), h.value("current_liabilities", y))


def _gross_margin(h: FinancialHistory, y: date) -> float | None:
    return _ratio(h.gross_profit(y), h.value("revenue", y))


def _asset_turnover(h: FinancialHistory, y: date) -> float | None:
    return _ratio(h.value("revenue", y), h.opening("total_assets", y))


def _compare(name: str, current: float | None, prior: float | None, better: str, explanation: str) -> Signal:
    if current is None or prior is None:
        return Signal(name, None, current, prior, explanation + " (unavailable)")
    passed = current > prior if better == "higher" else current < prior
    return Signal(name, passed, current, prior, explanation)


def piotroski_f_score(h: FinancialHistory, year_end: date | None = None) -> PiotroskiResult:
    """Piotroski (2000) F-score: nine pass/fail tests of profitability, leverage/liquidity and efficiency.

    ROA and asset turnover use beginning-of-year assets, as in the original paper. Leverage is long-term
    debt over average total assets. "No dilution" compares diluted weighted-average share counts.
    """
    y = year_end or h.latest
    p = h.prior(y)
    if p is None:
        raise ValueError("Piotroski F needs the prior fiscal year")
    roa, roa_prev = _roa_beginning_assets(h, y), _roa_beginning_assets(h, p)
    cfo, net_income = h.value("operating_cash_flow", y), h.value("net_income", y)
    shares, shares_prev = h.value("diluted_shares", y), h.value("diluted_shares", p)

    def positive(name: str, value: float | None, explanation: str) -> Signal:
        return Signal(name, None if value is None else value > 0, value, None, explanation)

    accrual = None if cfo is None or net_income is None else cfo > net_income
    signals = [
        positive("Positive return on assets", roa, "Net income / beginning total assets > 0"),
        positive("Positive operating cash flow", cfo, "Cash from operations > 0"),
        _compare("Improving return on assets", roa, roa_prev, "higher", "ROA higher than last year"),
        Signal(
            "Cash earnings exceed accounting earnings",
            accrual,
            cfo,
            net_income,
            "Operating cash flow > net income (low accruals)",
        ),
        _compare("Falling leverage", _leverage(h, y), _leverage(h, p), "lower", "Long-term debt / avg assets fell"),
        _compare("Improving liquidity", _current_ratio(h, y), _current_ratio(h, p), "higher", "Current ratio rose"),
        Signal(
            "No new shares issued",
            None if shares is None or shares_prev is None else shares <= shares_prev,
            shares,
            shares_prev,
            "Diluted share count did not grow",
        ),
        _compare("Improving gross margin", _gross_margin(h, y), _gross_margin(h, p), "higher", "Gross margin rose"),
        _compare(
            "Improving asset turnover", _asset_turnover(h, y), _asset_turnover(h, p), "higher", "Sales / assets rose"
        ),
    ]
    available = [s for s in signals if s.passed is not None]
    return PiotroskiResult(
        score=sum(1 for s in available if s.passed),
        available_signals=len(available),
        signals=signals,
        year_end=y,
    )


@dataclass
class AltmanResult:
    z: float | None
    zone: str  # "safe" | "grey" | "distress" | "not applicable" | "unavailable"
    components: dict[str, float | None]
    note: str = ""


def altman_z_score(
    h: FinancialHistory, market_value_equity: float | None, year_end: date | None = None
) -> AltmanResult:
    """Original Altman (1968) Z for public companies. Zones: > 2.99 safe, 1.81-2.99 grey, < 1.81 distress.

    `market_value_equity` = share price x shares outstanding (from yfinance), supplied by the caller.
    Not meaningful for financial firms (SIC 6000-6999), which are reported as "not applicable".
    """
    if h.sic is not None and h.sic in FINANCIAL_SIC:
        return AltmanResult(None, "not applicable", {}, "Altman Z is not designed for financial companies")
    y = year_end or h.latest
    assets = h.value("total_assets", y)
    current_assets, current_liabilities = h.value("current_assets", y), h.value("current_liabilities", y)
    working_capital = (
        current_assets - current_liabilities if current_assets is not None and current_liabilities is not None else None
    )
    components = {
        "working_capital_to_assets": _ratio(working_capital, assets),
        "retained_earnings_to_assets": _ratio(h.value("retained_earnings", y), assets),
        "ebit_to_assets": _ratio(h.value("operating_income", y), assets),
        "market_equity_to_liabilities": _ratio(market_value_equity, h.value("total_liabilities", y)),
        "sales_to_assets": _ratio(h.value("revenue", y), assets),
    }
    if any(v is None for v in components.values()):
        missing = ", ".join(k for k, v in components.items() if v is None)
        return AltmanResult(None, "unavailable", components, f"Missing inputs: {missing}")
    weights = (1.2, 1.4, 3.3, 0.6, 1.0)
    z = sum(w * v for w, v in zip(weights, components.values(), strict=True))
    zone = "safe" if z > 2.99 else "grey" if z >= 1.81 else "distress"
    note = ""
    if (components["retained_earnings_to_assets"] or 0) < 0:
        note = "Retained earnings are negative; for heavy buyback companies this reflects capital returns, not losses."
    return AltmanResult(z, zone, components, note)


@dataclass
class BeneishResult:
    m: float | None
    likely_manipulator: bool | None  # M > -1.78 (8-variable model)
    components: dict[str, float | None]
    note: str = ""


def beneish_m_score(h: FinancialHistory, year_end: date | None = None) -> BeneishResult:
    """Beneish (1999) 8-variable M-score, an earnings-manipulation *screen* (not proof of anything).

    M > -1.78 flags the company for a closer look. D&A stands in for depreciation; "securities" are long-term
    marketable securities (short-term ones are already in current assets). Not meaningful for financial firms.
    """
    if h.sic is not None and h.sic in FINANCIAL_SIC:
        return BeneishResult(None, None, {}, "Beneish M is not designed for financial companies")
    y = year_end or h.latest
    p = h.prior(y)
    if p is None:
        return BeneishResult(None, None, {}, "Needs the prior fiscal year")

    def v(metric: str, year: date) -> float | None:
        return h.value(metric, year)

    def asset_quality(year: date) -> float | None:
        assets, current = v("total_assets", year), v("current_assets", year)
        ppe = v("ppe_net", year)
        if assets is None or current is None or ppe is None:
            return None
        # Short-term securities are already inside current assets, so only long-term ones are added.
        securities = v("long_term_investments", year) or 0.0
        return 1 - (current + ppe + securities) / assets

    def dep_rate(year: date) -> float | None:
        dep, ppe = v("d_and_a", year), v("ppe_net", year)
        return _ratio(dep, dep + ppe) if dep is not None and ppe is not None else None

    def leverage(year: date) -> float | None:
        cl, debt = v("current_liabilities", year), h.long_term_debt(year)
        return _ratio(cl + debt, v("total_assets", year)) if cl is not None and debt is not None else None

    def div(a: float | None, b: float | None) -> float | None:
        return _ratio(a, b)

    sales, sales_p = v("revenue", y), v("revenue", p)
    gm, gm_p = _gross_margin(h, y), _gross_margin(h, p)
    ni, cfo, assets = v("net_income", y), v("operating_cash_flow", y), v("total_assets", y)
    components = {
        "DSRI": div(div(v("receivables", y), sales), div(v("receivables", p), sales_p)),
        "GMI": div(gm_p, gm),
        "AQI": div(asset_quality(y), asset_quality(p)),
        "SGI": div(sales, sales_p),
        "DEPI": div(dep_rate(p), dep_rate(y)),
        "SGAI": div(div(v("sga", y), sales), div(v("sga", p), sales_p)),
        "TATA": div(ni - cfo, assets) if ni is not None and cfo is not None else None,
        "LVGI": div(leverage(y), leverage(p)),
    }
    if any(value is None for value in components.values()):
        missing = ", ".join(k for k, value in components.items() if value is None)
        return BeneishResult(None, None, components, f"Missing inputs: {missing}")
    c = components
    m = (
        -4.84
        + 0.920 * c["DSRI"]
        + 0.528 * c["GMI"]
        + 0.404 * c["AQI"]
        + 0.892 * c["SGI"]
        + 0.115 * c["DEPI"]
        - 0.172 * c["SGAI"]
        + 4.679 * c["TATA"]
        - 0.327 * c["LVGI"]
    )
    return BeneishResult(m, m > -1.78, components)


def roic(h: FinancialHistory, year_end: date | None = None) -> float | None:
    """Return on invested capital = NOPAT / average invested capital.

    NOPAT = operating income x (1 - effective tax rate, clamped to 0-35%, 21% if unavailable).
    Invested capital = equity + total debt - cash - short-term investments. None if missing or not positive.
    """
    y = year_end or h.latest
    ebit = h.value("operating_income", y)
    if ebit is None:
        return None
    rate = _ratio(h.value("income_tax", y), h.value("pretax_income", y))
    rate = 0.21 if rate is None else min(max(rate, 0.0), 0.35)

    def invested(year: date | None) -> float | None:
        if year is None:
            return None
        equity, debt, liquid = h.value("equity", year), h.debt_or_zero(year), h.liquid_assets(year)
        if equity is None or debt is None or liquid is None:
            return None
        return equity + debt - liquid

    capital = _average(invested(y), invested(h.prior(y)))
    if capital is None or capital <= 0:
        return None
    return ebit * (1 - rate) / capital


@dataclass
class QualityMetrics:
    """Everything the deep-dive card shows about business quality, for one fiscal year."""

    year_end: date
    revenue: float | None
    revenue_growth: float | None
    revenue_cagr_3y: float | None
    revenue_cagr_5y: float | None
    gross_margin: float | None
    operating_margin: float | None
    net_margin: float | None
    free_cash_flow: float | None
    fcf_margin: float | None
    fcf_conversion: float | None  # FCF / net income; > 1 means earnings are backed by cash
    accruals_ratio: float | None  # Sloan: (net income - CFO) / average assets; lower is better
    roic: float | None
    net_debt: float | None  # total debt - cash - short-term investments (negative = net cash)
    net_debt_to_ebitda: float | None
    interest_coverage: float | None
    share_change_1y: float | None  # negative = buybacks
    share_change_5y_cagr: float | None
    stock_comp_to_revenue: float | None
    margin_history: dict[str, dict[str, float | None]] = field(default_factory=dict)

    def as_dict(self) -> dict:
        data = asdict(self)
        data["year_end"] = self.year_end.isoformat()
        return data


def quality_metrics(h: FinancialHistory, year_end: date | None = None, history_years: int = 10) -> QualityMetrics:
    y = year_end or h.latest
    p = h.prior(y)
    revenue = h.value("revenue", y)

    def years_back(n: int) -> date | None:
        return h.prior(y, n)

    def change(series_metric: str, n: int) -> float | None:
        start = years_back(n)
        return cagr(h.value(series_metric, start), h.value(series_metric, y), n) if start else None

    ni, cfo = h.value("net_income", y), h.value("operating_cash_flow", y)
    fcf = h.free_cash_flow(y)
    debt, liquid, ebitda = h.debt_or_zero(y), h.liquid_assets(y), h.ebitda(y)
    net_debt = debt - liquid if debt is not None and liquid is not None else None
    revenue_prev = h.value("revenue", p) if p else None
    interest = h.value("interest_expense", y)
    shares, shares_prev = h.value("diluted_shares", y), h.value("diluted_shares", p) if p else None
    start_5 = years_back(5)

    history = {}
    for year in h.fiscal_year_ends[-history_years:]:
        rev = h.value("revenue", year)
        history[year.isoformat()] = {
            "revenue": rev,
            "gross_margin": _gross_margin(h, year),
            "operating_margin": _ratio(h.value("operating_income", year), rev),
            "fcf_margin": _ratio(h.free_cash_flow(year), rev),
        }

    return QualityMetrics(
        year_end=y,
        revenue=revenue,
        revenue_growth=revenue / revenue_prev - 1 if revenue is not None and revenue_prev else None,
        revenue_cagr_3y=change("revenue", 3),
        revenue_cagr_5y=change("revenue", 5),
        gross_margin=_gross_margin(h, y),
        operating_margin=_ratio(h.value("operating_income", y), revenue),
        net_margin=_ratio(ni, revenue),
        free_cash_flow=fcf,
        fcf_margin=_ratio(fcf, revenue),
        fcf_conversion=_ratio(fcf, ni) if ni is not None and ni > 0 else None,
        accruals_ratio=_ratio(ni - cfo, _average_assets(h, y)) if ni is not None and cfo is not None else None,
        roic=roic(h, y),
        net_debt=net_debt,
        net_debt_to_ebitda=_ratio(net_debt, ebitda) if ebitda is not None and ebitda > 0 else None,
        interest_coverage=(
            _ratio(h.value("operating_income", y), interest) if interest is not None and interest > 0 else None
        ),
        share_change_1y=_ratio(shares, shares_prev) - 1 if shares and shares_prev else None,
        share_change_5y_cagr=cagr(h.value("diluted_shares", start_5), shares, 5) if start_5 else None,
        stock_comp_to_revenue=_ratio(h.value("stock_comp", y), revenue),
        margin_history=history,
    )


# ---------------------------------------------------------------------------
# Market signals (Finnhub, via Lakshmi's finnhub_client)
# ---------------------------------------------------------------------------


@dataclass
class MarketSignals:
    consensus: str | None  # strong_buy | buy | hold | sell | strong_sell
    consensus_score: float | None  # 1 = strong sell ... 5 = strong buy
    num_analysts: int | None
    trend: str | None  # "improving" | "deteriorating" | "stable" vs the oldest period returned
    target_price_mean: float | None
    insider_net_shares: float | None
    insider_transactions: int
    is_placeholder: bool


_REC_WEIGHTS = {"strongBuy": 5, "buy": 4, "hold": 3, "sell": 2, "strongSell": 1}


def _rec_score(period: Mapping) -> tuple[float | None, int]:
    counts = {k: int(period.get(k) or 0) for k in _REC_WEIGHTS}
    total = sum(counts.values())
    if total == 0:
        return None, 0
    return sum(_REC_WEIGHTS[k] * n for k, n in counts.items()) / total, total


def _consensus_label(score: float) -> str:
    if score >= 4.5:
        return "strong_buy"
    if score >= 3.5:
        return "buy"
    if score >= 2.5:
        return "hold"
    if score >= 1.5:
        return "sell"
    return "strong_sell"


def market_signals(
    recommendations: Sequence[Mapping] | None,
    price_target: Mapping | None = None,
    insider: Mapping | None = None,
    *,
    is_placeholder: bool = False,
) -> MarketSignals:
    """Summarize raw Finnhub payloads. Missing data stays None; nothing is turned into zero."""
    periods = sorted(recommendations or [], key=lambda r: str(r.get("period", "")), reverse=True)
    score, count = _rec_score(periods[0]) if periods else (None, 0)
    trend = None
    if len(periods) > 1 and score is not None:
        oldest, _ = _rec_score(periods[-1])
        if oldest is not None:
            trend = "improving" if score - oldest > 0.15 else "deteriorating" if oldest - score > 0.15 else "stable"
    target = price_target.get("targetMean") if price_target else None
    records = list((insider or {}).get("data") or [])
    net = sum(float(r.get("change") or 0) for r in records) if records else None
    return MarketSignals(
        consensus=_consensus_label(score) if score is not None else None,
        consensus_score=round(score, 2) if score is not None else None,
        num_analysts=count or None,
        trend=trend,
        target_price_mean=float(target) if target is not None else None,
        insider_net_shares=net,
        insider_transactions=len(records),
        is_placeholder=is_placeholder,
    )


# ---------------------------------------------------------------------------
# 10-K Item 1A: Risk Factors
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FilingRef:
    cik: str
    accession: str
    filed: str
    report_date: str
    primary_document: str
    form: str = "10-K"

    @property
    def url(self) -> str:
        return f"{SEC_ARCHIVES}/{int(self.cik)}/{self.accession.replace('-', '')}/{self.primary_document}"


def annual_reports(submissions: Mapping, limit: int = 2) -> list[FilingRef]:
    """Most recent original 10-K filings (amendments skipped), newest first.

    `submissions` is the `data` of `edgar_client.submissions(cik)`.
    """
    recent = submissions.get("filings", {}).get("recent", {})
    cik = str(submissions.get("cik", "")).zfill(10)
    refs = []
    for i, form in enumerate(recent.get("form", [])):
        if form != "10-K":
            continue
        refs.append(
            FilingRef(
                cik=cik,
                accession=recent["accessionNumber"][i],
                filed=recent["filingDate"][i],
                report_date=recent["reportDate"][i],
                primary_document=recent["primaryDocument"][i],
            )
        )
    refs.sort(key=lambda r: r.filed, reverse=True)
    return refs[:limit]


_BLOCK_TAGS = {"p", "div", "li", "tr", "table", "h1", "h2", "h3", "h4", "h5", "h6", "br", "hr", "section"}
_HIDDEN_TAGS = {"script", "style", "ix:header", "ix:hidden", "head", "title"}
_CELL_TAGS = {"td", "th"}


@dataclass
class TextBlock:
    text: str
    emphasized: float  # share of characters in bold or italic
    lead: str = ""  # bold/italic text at the very start of the block (an inline risk heading)


class _BlockParser(HTMLParser):
    """Split filing HTML into text blocks, remembering which text was bold/italic (risk headings are)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[TextBlock] = []
        self._chunks: list[tuple[str, bool]] = []
        self._stack: list[tuple[str, bool, bool]] = []  # (tag, emphasized, hidden)

    def _emphasis(self) -> bool:
        return any(e for _, e, _ in self._stack)

    def _hidden(self) -> bool:
        return any(h for _, _, h in self._stack)

    def _flush(self) -> None:
        text = _clean("".join(t for t, _ in self._chunks))
        if text:
            total = sum(len(t.strip()) for t, _ in self._chunks) or 1
            emphasized = sum(len(t.strip()) for t, e in self._chunks if e) / total
            lead = []
            for chunk, emph in self._chunks:
                if not chunk.strip():
                    lead.append(chunk)
                    continue
                if not emph:
                    break
                lead.append(chunk)
            self.blocks.append(TextBlock(text, emphasized, _clean("".join(lead))))
        self._chunks = []

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in _BLOCK_TAGS:
            self._flush()
        elif tag in _CELL_TAGS:
            self._chunks.append((" ", False))  # keep table cells from running together
        if tag in {"br", "hr", "img", "meta", "link", "input"}:
            return
        style = (dict(attrs).get("style") or "").replace(" ", "").lower()
        bold = tag in {"b", "strong"} or bool(re.search(r"font-weight:(bold|[6-9]00)", style))
        italic = tag in {"i", "em"} or "font-style:italic" in style
        hidden = tag in _HIDDEN_TAGS or "display:none" in style
        self._stack.append((tag, bold or italic, hidden))

    def handle_endtag(self, tag):
        tag = tag.lower()
        for i in range(len(self._stack) - 1, -1, -1):
            if self._stack[i][0] == tag:
                del self._stack[i:]
                break
        if tag in _BLOCK_TAGS:
            self._flush()

    def handle_data(self, data):
        if not self._hidden() and data:
            self._chunks.append((data, self._emphasis()))

    def close(self):
        super().close()
        self._flush()


def _clean(text: str) -> str:
    # HTMLParser already decoded entities (convert_charrefs=True); only normalize whitespace here.
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def html_blocks(html: str) -> list[TextBlock]:
    parser = _BlockParser()
    parser.feed(html)
    parser.close()
    return parser.blocks


_ITEM_1A = re.compile(r"^item\s*1a\b[\s.:\-\u2013\u2014]*(risk\s+factors)?", re.I)
_RISK_FACTORS = re.compile(r"^risk\s+factors\b", re.I)
_RISK_FACTORS_TITLE = re.compile(r"^risk\s+factors[\s.:]*$", re.I)
_TRAILING_PAGE = re.compile(r"\s+\d{1,3}(\s*[-\u2013]\s*\d{1,3})?$")


def _title_key(text: str) -> str:
    """A title as it appears in the table of contents or the body: no trailing page number, lower case."""
    return _TRAILING_PAGE.sub("", text).strip().lower()


_SECTION_END = re.compile(r"^item\s*(1b|1c|2)\b", re.I)
_TOC_FILLER = re.compile(r"^(page\s*)?[\divxlc]{1,4}(\s*[-\u2013]\s*\d{1,3})?$|^(item\s*)?1a\.?$|^part\s+i$", re.I)
_MIN_SECTION_BLOCKS = 5


def _item_1a_section(blocks: Sequence[TextBlock]) -> list[TextBlock]:
    """Standard layout: "Item 1A. Risk Factors" ... "Item 1B/1C/2". The table of contents also matches,
    so the longest candidate wins."""
    best: list[TextBlock] = []
    for i, block in enumerate(blocks):
        match = _ITEM_1A.match(block.text)
        if not match:
            continue
        start = i + 1
        if not match.group(1):  # "Item 1A." and "Risk Factors" split across two blocks
            if start < len(blocks) and _RISK_FACTORS.match(blocks[start].text):
                start += 1
            elif "risk factors" not in block.text.lower():
                continue
        end = start
        while end < len(blocks) and not _SECTION_END.match(blocks[end].text):
            end += 1
        if end - start > len(best):
            best = list(blocks[start:end])
    return best


def _titled_section(blocks: Sequence[TextBlock]) -> list[TextBlock]:
    """Annual-report layout (banks, conglomerates): a standalone "Risk Factors" title with no Item number.

    The section ends at the title that follows "Risk Factors" in the table of contents, so a section is
    only returned when that end marker is found again after it (never "until the end of the document").
    """
    titles = [i for i, b in enumerate(blocks) if _RISK_FACTORS_TITLE.match(_title_key(b.text))]
    next_titles: set[str] = set()
    for i in titles:
        for j in range(i + 1, min(i + 5, len(blocks))):
            text = blocks[j].text
            if _TOC_FILLER.match(text):
                continue
            if len(text) <= 80 and not text.endswith(_SENTENCE_END):
                next_titles.add(_title_key(text))
            break
    best: list[TextBlock] = []
    for i in titles:
        for end in range(i + 1, len(blocks)):
            text = blocks[end].text
            if _title_key(text) in next_titles or _SECTION_END.match(text):
                if end - (i + 1) > len(best):
                    best = list(blocks[i + 1 : end])
                break
    return best


def risk_factor_blocks(blocks: Sequence[TextBlock]) -> list[TextBlock]:
    """The blocks of the Risk Factors section, or [] when the 10-K only cross-references another document."""
    section = _item_1a_section(blocks)
    if len(section) >= _MIN_SECTION_BLOCKS:
        return section
    titled = _titled_section(blocks)
    return titled if len(titled) > len(section) else section


_PAGE_FURNITURE = re.compile(
    r"(page\s*)?[a-z]{0,3}-?\d{1,3}|table of contents|.{0,80}\|\s*\d{4} form 10-k\s*\|\s*\d{1,3}|\d{4}\s+form\s+10-k"
    r"|[\w.,&'\u2019 -]{1,60}\b(inc|corp|corporation|company|co|ltd|plc|llc|n\.v|s\.a)\.?"
    r"|part\s+i{1,3}v?|item\s*1a\.?",  # running page headers
    re.I,
)
# Running headers/footers: short, unpunctuated lines such as "Goldman Sachs 2024 Form 10-K" or
# "Table of Contents Index to Financial Statements".
_FOOTER_WORDS = re.compile(r"form 10-k|table of contents|annual report|index to financial statements", re.I)


def _is_furniture(text: str) -> bool:
    if _PAGE_FURNITURE.fullmatch(text):
        return True
    return len(text) <= 90 and not text.endswith((".", "?", "!")) and bool(_FOOTER_WORDS.search(text))


# Introductions that some filers set in bold or italics; they are not risk headings.
_INTRO = re.compile(
    r"carefully consider|should be considered|the following (discussion|risk|risks|factors)|not presently known"
    r"|currently (deem|believe)s? (to be )?immaterial|this section describes|could be the material risks"
    r"|involves a high degree of risk|in evaluating (us|our|the company)|forward-looking statements",
    re.I,
)
_SUMMARY_TITLE = re.compile(r"^(summary of risk factors|risk factors? summary|summary risk factors)[\s.:]*$", re.I)
_SENTENCE_END = (".", "?", "!")
_MAX_HEADING_CHARS = 600
_LEAD_STRIP = " :\u2013\u2014-"


@dataclass
class RiskFactorItem:
    heading: str
    body: str
    category: str | None = None


def _caps_category(text: str) -> bool:
    """Plain (not bold) ALL-CAPS group titles such as "STRATEGIC AND COMPETITIVE RISKS" (Microsoft)."""
    return len(text) < 100 and text.isupper() and "RISK" in text


def _sentence_like(text: str) -> bool:
    return len(text) >= 40 and text.endswith(_SENTENCE_END)


def _inline_heading(block: TextBlock) -> tuple[str, str] | None:
    """A paragraph that opens with a bold/italic heading followed by plain text (IBM, Chevron, ExxonMobil)."""
    lead = block.lead
    if block.emphasized >= 0.8 or not lead or not block.text.startswith(lead) or len(lead) > 400:
        return None
    rest = block.text[len(lead) :].lstrip(_LEAD_STRIP)
    punctuated = lead.rstrip().endswith((".", ":", "?", "!", "\u2013", "\u2014", "-"))
    if len(rest) < 10 or len(lead.split()) < 2 or len(lead) < (8 if punctuated else 25):
        return None
    return lead.rstrip(_LEAD_STRIP), rest


def _tokens(section: Sequence[TextBlock]) -> list[tuple[str, str, str]]:
    """(kind, text, rest): H = emphasized line, L = inline heading, C = caps category, B = body text."""
    tokens: list[tuple[str, str, str]] = []
    for block in section:
        text = block.text
        if not text or _is_furniture(text):
            continue
        emphasized = block.emphasized >= 0.8 and 4 <= len(text) <= _MAX_HEADING_CHARS
        if emphasized and not (len(text) > 120 and _INTRO.search(text)):
            tokens.append(("H", text, ""))
        elif _caps_category(text):
            tokens.append(("C", text, ""))
        elif (inline := _inline_heading(block)) is not None:
            tokens.append(("L", inline[0], inline[1]))
        else:
            tokens.append(("B", text, ""))
    # Drop a "Risk Factors Summary" (bullets repeating the full section) up to where the section restarts,
    # i.e. the next repeat of the summary's first heading.
    for i, (kind, text, _) in enumerate(tokens):
        if kind != "H" or not _SUMMARY_TITLE.match(text):
            continue
        first = next((j for j in range(i + 1, len(tokens)) if tokens[j][0] == "H"), None)
        restart = None
        if first is not None:
            restart = next((j for j in range(first + 1, len(tokens)) if tokens[j] == tokens[first]), None)
        return tokens[:i] + (tokens[restart:] if restart is not None else tokens[i + 1 :])
    return tokens


def split_risk_factors(section: Sequence[TextBlock], *, max_body_chars: int = 4000) -> list[RiskFactorItem]:
    """Turn Item 1A blocks into risk factors, deciding headings from the document's structure:

    - an emphasized line directly followed by another heading is a category title ("Risks Related to ...");
    - plain ALL-CAPS lines naming a risk group are categories (Microsoft);
    - in inline-heading documents, a short title followed by one intro paragraph and then inline headings is
      also a category (ExxonMobil);
    - in documents whose risk headings are sentences, short emphasized lines inside a risk are sub-headings
      and stay in its body (Microsoft); otherwise they are the risk headings themselves (Amazon, Pfizer);
    - inline bold leads are headings (IBM, Chevron, Union Pacific).
    Text before the first heading (the introduction), a risk-factor summary, page furniture and risks with
    no body are dropped.
    """
    tokens = _tokens(section)
    # Headings written as sentences (Apple, Microsoft) vs short labels led inline (ExxonMobil, IBM, Chevron).
    sentence_headings = sum(1 for k, t, _ in tokens if k in "HL" and _sentence_like(t)) >= 5
    inline_style = not sentence_headings and sum(1 for k, _, _ in tokens if k == "L") >= 3
    sentence_style = sentence_headings or inline_style

    items: list[RiskFactorItem] = []
    body: list[str] | None = None  # None = not inside a risk (intro text or a category's own intro)
    category: str | None = None

    def close() -> None:
        if items and body is not None and not items[-1].body:
            items[-1].body = " ".join(body)[:max_body_chars]

    for i, (kind, text, rest) in enumerate(tokens):
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        after = tokens[i + 2] if i + 2 < len(tokens) else None
        if kind == "L":
            close()
            items.append(RiskFactorItem(heading=text, body="", category=category))
            body = [rest]
        elif kind == "C":
            close()
            category, body = text, None
        elif kind == "B":
            if body is not None:
                body.append(text)
        elif (
            nxt is not None
            and nxt[0] in "HL"
            and len(text) < 150
            and not (_sentence_like(text) and nxt[0] == "H" and not _sentence_like(nxt[1]))
        ) or (
            inline_style
            and nxt is not None
            and nxt[0] == "B"
            and after is not None
            and after[0] == "L"
            and len(text) < 100
        ):
            close()
            category, body = text.rstrip(_LEAD_STRIP), None
        elif sentence_style and not _sentence_like(text) and body is not None:
            body.append(text)  # sub-heading inside a risk
        elif sentence_style and not _sentence_like(text):
            continue  # stray title outside any risk
        else:
            close()
            items.append(RiskFactorItem(heading=text, body="", category=category))
            body = []
    close()
    return [item for item in items if item.body]


def extract_risk_factors(html: str) -> list[RiskFactorItem]:
    return split_risk_factors(risk_factor_blocks(html_blocks(html)))


_STOPWORDS = frozenset(
    "a an and are as at be been by can could for from has have in into is it its may might of on or our "
    "such that the their these this to we which will with would".split()
)


def _normalize(heading: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", heading.lower()) if w not in _STOPWORDS]


def heading_similarity(a: str, b: str) -> float:
    """Blend of word-set overlap and character-sequence similarity, both on normalized headings."""
    ta, tb = _normalize(a), _normalize(b)
    if not ta or not tb:
        return 0.0
    jaccard = len(set(ta) & set(tb)) / len(set(ta) | set(tb))
    sequence = SequenceMatcher(None, " ".join(ta), " ".join(tb)).ratio()
    return max(jaccard, sequence)


@dataclass
class RiskFactorDiff:
    new: list[RiskFactorItem]
    removed: list[RiskFactorItem]
    reworded: list[tuple[RiskFactorItem, RiskFactorItem, float]]  # (current, prior, similarity)
    unchanged: int

    def as_dict(self) -> dict:
        return {
            "new": [asdict(i) for i in self.new],
            "removed": [asdict(i) for i in self.removed],
            "reworded": [
                {"current": c.heading, "prior": p.heading, "similarity": round(s, 3)} for c, p, s in self.reworded
            ],
            "unchanged": self.unchanged,
        }


def body_similarity(a: str, b: str, chars: int = 1500) -> float:
    """Word-set overlap of the opening text of two risk bodies (catches a risk whose heading was rewritten)."""
    ta, tb = set(_normalize(a[:chars])), set(_normalize(b[:chars]))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


# Measured on Citi's 2023 vs 2025 10-Ks: bodies of the same risk overlap ~0.53 (median, min 0.29); unrelated
# risks never above 0.21. A body overlap of at least this much means "same risk, heading rewritten".
BODY_MATCH = 0.35


def risk_similarity(current: RiskFactorItem, prior: RiskFactorItem) -> float:
    """Heading similarity; a rewritten heading over a similar body still matches (reported as reworded)."""
    heading = heading_similarity(current.heading, prior.heading)
    body = body_similarity(current.body, prior.body)
    return max(heading, min(0.94, 0.6 + body)) if body >= BODY_MATCH else heading


def diff_risk_factors(
    current: Sequence[RiskFactorItem],
    prior: Sequence[RiskFactorItem],
    *,
    match_threshold: float = 0.6,
    unchanged_threshold: float = 0.95,
) -> RiskFactorDiff:
    """Match this year's risks to last year's (greedy, best score first) by heading, then by body text."""
    pairs = sorted(
        ((risk_similarity(c, p), i, j) for i, c in enumerate(current) for j, p in enumerate(prior)),
        reverse=True,
    )
    matched_c: dict[int, tuple[int, float]] = {}
    matched_p: set[int] = set()
    for score, i, j in pairs:
        if score < match_threshold:
            break
        if i in matched_c or j in matched_p:
            continue
        matched_c[i] = (j, score)
        matched_p.add(j)
    reworded = [(current[i], prior[j], s) for i, (j, s) in sorted(matched_c.items()) if s < unchanged_threshold]
    return RiskFactorDiff(
        new=[c for i, c in enumerate(current) if i not in matched_c],
        removed=[p for j, p in enumerate(prior) if j not in matched_p],
        reworded=reworded,
        unchanged=len(matched_c) - len(reworded),
    )


# -- fetching (cached; offline mode replays recordings) ----------------------

_SEC_LOCK = threading.Lock()
_SEC_LAST = 0.0


def _sec_user_agent() -> str:
    """Same contact rule as app.data.edgar_client (SEC rejects anonymous or example contacts)."""
    from app.data.cache import DataError, api_key

    agent = api_key("SEC_EDGAR_USER_AGENT")
    if "@" not in agent or "example.com" in agent:
        raise DataError("SEC_EDGAR_USER_AGENT must identify you with a real contact email")
    return agent


def _download_filing(url: str) -> str:
    """One throttled SEC Archives GET (<= 10 requests/second). Retries are done by `cache.fetch`."""
    import requests

    global _SEC_LAST
    agent = _sec_user_agent()
    with _SEC_LOCK:
        time.sleep(max(0.0, 0.2 - (time.monotonic() - _SEC_LAST)))
        _SEC_LAST = time.monotonic()
        response = requests.get(url, headers={"User-Agent": agent, "Accept-Encoding": "gzip, deflate"}, timeout=30)
    response.raise_for_status()
    return response.text


def risk_factors(filing: FilingRef) -> dict:
    """`{"data": {"items": [...], ...}, "source": ...}` for one 10-K's Item 1A.

    The cache (and the offline cassette) stores the parsed section, not the multi-megabyte filing.
    """
    from app.data.cache import DataError, fetch

    def load() -> dict:
        items = extract_risk_factors(_download_filing(filing.url))
        if not items:  # layout not recognized: report unavailable instead of caching "no risks"
            raise DataError("No risk factors recognized in Item 1A")
        return {
            "accession": filing.accession,
            "report_date": filing.report_date,
            "items": [asdict(i) for i in items],
        }

    return fetch(
        "SEC EDGAR",
        "risk_factors",
        {"cik": filing.cik, "accession": filing.accession},
        load,
        filing.url,
        ttl=30 * 86400,  # filed documents never change
    )


def items_from_payload(payload: Mapping) -> list[RiskFactorItem]:
    return [RiskFactorItem(**item) for item in payload.get("items", [])]


# -- CIK lookup ----------------------------------------------------------------


def resolve_cik(ticker: str) -> str:
    """Ticker -> 10-digit CIK. Universe tickers are built in; others use SEC's company_tickers.json."""
    symbol = ticker.strip().upper()
    if symbol in KNOWN_CIKS:
        return KNOWN_CIKS[symbol]
    from app.data.cache import DataError, fetch, http_json

    url = "https://www.sec.gov/files/company_tickers.json"
    table = fetch(
        "SEC EDGAR",
        "company_tickers",
        {},
        lambda: http_json(url, headers={"User-Agent": _sec_user_agent()}),
        url,
        ttl=7 * 86400,
    )["data"]
    for row in table.values():
        if str(row.get("ticker", "")).upper() == symbol:
            return str(row["cik_str"]).zfill(10)
    raise DataError(f"No SEC CIK found for {symbol}")
