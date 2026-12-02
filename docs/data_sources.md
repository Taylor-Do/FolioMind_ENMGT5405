# Data sources

All market and company data comes from free sources. Every client lives in [`app/data/`](../app/data/) and goes
through the shared cache in [`app/data/cache.py`](../app/data/cache.py): responses are cached on disk in
`data/cache/` (24 hours by default), failed requests are retried a bounded number of times, and
`FOLIOMIND_OFFLINE=1` serves recorded responses only, with no network access.

| Source | Client | Key needed | Used for | Used by |
|---|---|---|---|---|
| Yahoo Finance (yfinance) | `yfinance_client.py` | No | Adjusted daily prices, company profiles, fund holdings, the market screener | Risk & Exposure (volatility, 2022 replay, look-through), market inputs, the daily market scan, Equity Analyst |
| SEC EDGAR | `edgar_client.py` | No; needs `SEC_EDGAR_USER_AGENT` with a contact address | Company submissions, XBRL financial facts, 10-K text | Equity Analyst (filing scores, DCF inputs, risk-factor changes) |
| Finnhub | `finnhub_client.py` | `FINNHUB_API_KEY` | Analyst recommendations, price targets, insider transactions | Equity Analyst |
| FRED | `fred_client.py` | `FRED_API_KEY` | 10-year Treasury yield | Equity Analyst (risk-free rate in the DCF) |
| Tavily | `tavily_client.py` | `TAVILY_API_KEY` | News search | MCP `news_search` tool (Advisor, Vehicle Scout, Equity Analyst, chat) |

A missing key matters only on a cache miss in live mode; the affected evidence is then marked unavailable.

## Recorded data (offline mode)

- [`data/recorded/responses.json`](../data/recorded/responses.json): a small cassette of recorded responses
  (AAPL prices and profile, VTI holdings, Apple SEC filings, and API-shaped examples for Finnhub, FRED and Tavily).
  Each entry keeps its provenance; illustrative examples are marked `is_placeholder: true`.
- [`data/recorded/discovery_snapshot.json`](../data/recorded/discovery_snapshot.json): one recorded daily market
  scan, used offline, in tests and in CI.

The cassette has no price history for most holdings, so offline runs use asset-class estimates for volatility and
2022 losses, and label those figures as estimates. Use `FOLIOMIND_OFFLINE=0` for a review on real prices. See
[data interfaces](data_interfaces.md) for the client contracts and how to record new responses.

## Other inputs

- Tax brackets and rates: [`config/tax_rates.yaml`](../config/tax_rates.yaml), simplified from IRS Rev. Proc.
  2025-32 (https://www.irs.gov/pub/irs-drop/rp-25-32.pdf). Federal only; no state taxes.
- Curated investment list: [`config/universe.yaml`](../config/universe.yaml), merged with the daily scan.
- Risk, market and valuation assumptions: [`config/risk_assumptions.yaml`](../config/risk_assumptions.yaml),
  [`config/market_assumptions.yaml`](../config/market_assumptions.yaml),
  [`config/valuation.yaml`](../config/valuation.yaml) and [`config/thresholds.yaml`](../config/thresholds.yaml).
- Example investors: [`tests/fixtures/personas/`](../tests/fixtures/personas/), six fictional profiles.
