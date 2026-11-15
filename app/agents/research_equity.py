"""Equity Analyst agent. Owner: Nishitha Bodipati (tools merge Nov 13, agent merges Nov 17).

Planned: for each ticker in `state.plan.tickers_to_research`, build an EquityReport from
tools/filings.py and tools/valuation.py, and emit Views capped by config/thresholds.yaml `views`.
"""

from __future__ import annotations

from datetime import date, timedelta

from app.placeholders import fake_float, price
from app.schemas import (
    PLACEHOLDER_SOURCE,
    AgentFinding,
    AgentName,
    AnalystSignals,
    DCFValuation,
    EquityReport,
    FolioState,
    QualityScores,
    RiskFactor,
    View,
)


def _jsonable(value):
    """Dates -> ISO strings, tuples -> lists, recursively, so the bundle passes json.dumps(allow_nan=False)."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, float) and value != value:  # NaN
        return None
    return value


def collect_evidence(ticker: str, *, today: date | None = None) -> dict:
    """Run every deterministic equity tool for one ticker and return a JSON-ready evidence bundle.

    This is what the Equity Analyst LLM will read in Merge #8: it interprets these numbers, it never
    computes them. Each data source degrades independently; anything missing is listed under
    `unavailable` (shown as "unavailable" on the card, never estimated).
    """
    from dataclasses import asdict

    from app.data import edgar_client, finnhub_client, fred_client, yfinance_client
    from app.data.cache import DataError
    from app.schemas import Source
    from app.tools import filings, valuation

    today = today or date.today()
    unavailable: list[str] = []
    sources: list[Source] = []

    def attempt(label: str, call):
        try:
            result = call()
        except (DataError, ValueError) as exc:
            unavailable.append(f"{label}: {type(exc).__name__}")
            return None
        if isinstance(result, dict) and "source" in result:
            sources.append(Source.model_validate(result["source"]))
        return result

    symbol = ticker.strip().upper()
    cik = attempt("cik", lambda: filings.resolve_cik(symbol))
    if cik is None:
        return {"ticker": symbol, "found": False, "unavailable": unavailable}
    facts = attempt("sec_company_facts", lambda: edgar_client.company_facts(cik))
    subs = attempt("sec_submissions", lambda: edgar_client.submissions(cik))
    quote = attempt("yfinance_profile", lambda: yfinance_client.profile(symbol))
    if facts is None:
        return {"ticker": symbol, "cik": cik, "found": False, "unavailable": unavailable}

    sic = int(subs["data"]["sic"]) if subs and str(subs["data"].get("sic", "")).isdigit() else None
    history = filings.FinancialHistory.from_company_facts(
        facts["data"], sic=sic, source=Source.model_validate(facts["source"])
    )
    y = history.latest
    info = quote["data"] if quote else {}
    price_field = next((f for f in ("currentPrice", "regularMarketPrice", "previousClose") if info.get(f)), None)
    price_now = info.get(price_field) if price_field else None
    shares_out = info.get("sharesOutstanding")
    market_cap = price_now * shares_out if price_now and shares_out else None

    window = (today - timedelta(days=14)).isoformat(), today.isoformat()
    rates = attempt("fred_dgs10", lambda: fred_client.observations("DGS10", *window))
    observed = [r["value"] for r in (rates or {}).get("data", []) if r.get("value") is not None]
    risk_free = observed[-1] / 100 if observed else None

    piotroski = attempt("piotroski", lambda: filings.piotroski_f_score(history))
    quality = attempt("quality_metrics", lambda: filings.quality_metrics(history))
    evidence: dict = {
        "ticker": symbol,
        "found": True,
        "cik": cik,
        "company_name": history.company_name,
        "fiscal_year_end": y.isoformat(),
        "price": {"value": price_now, "field": price_field},
        "quality": quality.as_dict() if quality else None,
        "piotroski": asdict(piotroski) if piotroski else None,
        "altman": asdict(filings.altman_z_score(history, market_cap)),
        "beneish": asdict(filings.beneish_m_score(history)),
    }
    if price_now:
        result = attempt(
            "valuation",
            lambda: valuation.value_company(
                history, symbol, price=float(price_now), beta=info.get("beta"), risk_free=risk_free
            ),
        )
        if result:
            evidence["valuation"] = result.as_dict()
            view = valuation.rule_based_view(result, piotroski)
            evidence["rule_based_view"] = view.model_dump(mode="json") if view else None
    else:
        unavailable.append("valuation: no current price")

    recs = attempt("finnhub_recommendations", lambda: finnhub_client.recommendations(symbol))
    insiders = attempt(
        "finnhub_insiders",
        lambda: finnhub_client.insider_transactions(
            symbol, (today - timedelta(days=90)).isoformat(), today.isoformat()
        ),
    )
    if recs:
        placeholder = bool(recs["source"].get("is_placeholder"))
        evidence["market_signals"] = asdict(
            filings.market_signals(
                recs["data"], None, insiders["data"] if insiders else None, is_placeholder=placeholder
            )
        )

    if subs:
        refs = filings.annual_reports(subs["data"], limit=2)
        parsed = [attempt(f"risk_factors {r.accession}", lambda r=r: filings.risk_factors(r)) for r in refs]
        if parsed and parsed[0]:
            current = filings.items_from_payload(parsed[0]["data"])
            evidence["risk_factors"] = {
                "accession": refs[0].accession,
                "count": len(current),
                "headings": [{"heading": i.heading, "category": i.category} for i in current],
            }
            if len(parsed) > 1 and parsed[1]:
                prior = filings.items_from_payload(parsed[1]["data"])
                evidence["risk_factors"]["diff_vs_prior_10k"] = filings.diff_risk_factors(current, prior).as_dict()

    evidence["sources"] = [s.model_dump(mode="json") for s in sources] + [
        s.model_dump(mode="json") for s in history.sources_for(filings.CONCEPTS, [y, history.prior(y) or y])
    ]
    evidence["unavailable"] = unavailable
    return _jsonable(evidence)


def _placeholder_report(ticker: str) -> EquityReport:
    p = price(ticker)
    return EquityReport(
        ticker=ticker,
        company_name=f"{ticker} Inc. (placeholder)",
        summary="Placeholder deep dive.",
        quality=QualityScores(piotroski_f=6, altman_z=4.2, roic=fake_float("roic" + ticker, 0.08, 0.3)),
        valuation=DCFValuation(
            current_price=p,
            bear_value=round(p * 0.7, 2),
            base_value=round(p * 1.05, 2),
            bull_value=round(p * 1.4, 2),
            reverse_dcf_implied_growth=0.09,
        ),
        risk_factors=[RiskFactor(title="Competition", summary="Placeholder risk factor", category="market")],
        analyst_signals=AnalystSignals(consensus="buy", target_price_mean=round(p * 1.1, 2), num_analysts=30),
        views=[
            View(
                id=f"eq-{ticker}-1",
                kind="absolute",
                long=[ticker],
                expected_return=0.06,
                confidence=0.4,
                rationale="Placeholder view",
                source_agent=AgentName.EQUITY_ANALYST,
                sources=[PLACEHOLDER_SOURCE],
            )
        ],
        sources=[PLACEHOLDER_SOURCE],
    )


def equity_analyst_node(state: FolioState) -> dict:
    """Graph node `equity_analyst`. Writes: equity_reports, activity."""
    tickers = state.plan.tickers_to_research if state.plan else []
    reports = [_placeholder_report(t) for t in tickers]
    return {
        "equity_reports": reports,
        "activity": [
            AgentFinding(
                agent=AgentName.EQUITY_ANALYST,
                title=f"Deep-dived {len(reports)} stock(s) (placeholder)",
                tickers=tickers,
            )
        ],
    }
