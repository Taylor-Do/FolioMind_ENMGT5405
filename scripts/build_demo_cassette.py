"""Build the small, explicitly illustrative offline response cassette."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
entries = {}


def add(provider, operation, params, data, url):
    key = hashlib.sha256(
        json.dumps([provider, operation, params], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    entries[key] = {
        "provider": provider,
        "operation": operation,
        "params": params,
        "response": {
            "data": data,
            "source": {
                "name": provider,
                "url": url,
                "retrieved_at": None,
                "detail": "Illustrative offline cassette; manually curated API-shaped example, not a live capture",
                "is_placeholder": True,
            },
        },
    }


add(
    "yfinance",
    "history",
    {"ticker": "AAPL", "start": "2024-01-02", "end": "2024-01-06"},
    [
        {"Date": day, "Open": price, "High": price + 1, "Low": price - 1, "Close": price, "Volume": 1000000}
        for day, price in [("2024-01-02", 184.0), ("2024-01-03", 183.0), ("2024-01-04", 181.0), ("2024-01-05", 180.0)]
    ],
    "https://finance.yahoo.com/quote/AAPL/history",
)
add(
    "yfinance",
    "profile",
    {"ticker": "AAPL"},
    {"symbol": "AAPL", "longName": "Apple Inc.", "sector": "Technology", "industry": "Consumer Electronics"},
    "https://finance.yahoo.com/quote/AAPL/",
)
add(
    "yfinance",
    "holdings",
    {"ticker": "VTI"},
    {
        "holdings": [
            {"ticker": "MSFT", "name": "Microsoft", "weight": 0.06},
            {"ticker": "AAPL", "name": "Apple", "weight": 0.05},
        ],
        "coverage": "top_holdings_only",
    },
    "https://finance.yahoo.com/quote/VTI/holdings/",
)
add(
    "SEC EDGAR",
    "submissions",
    {"cik": "0000320193"},
    {
        "cik": "0000320193",
        "name": "Apple Inc.",
        "tickers": ["AAPL"],
        "filings": {
            "recent": {
                "accessionNumber": ["0000320193-23-000106"],
                "filingDate": ["2023-11-03"],
                "form": ["10-K"],
                "primaryDocument": ["aapl-20230930.htm"],
            }
        },
    },
    "https://data.sec.gov/submissions/CIK0000320193.json",
)
add(
    "SEC EDGAR",
    "company_facts",
    {"cik": "0000320193"},
    {
        "cik": 320193,
        "entityName": "Apple Inc.",
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "label": "Revenues",
                    "units": {
                        "USD": [
                            {
                                "start": "2022-09-25",
                                "end": "2023-09-30",
                                "val": 383285000000,
                                "form": "10-K",
                                "filed": "2023-11-03",
                                "accn": "0000320193-23-000106",
                                "fy": 2023,
                                "fp": "FY",
                            }
                        ]
                    },
                }
            }
        },
    },
    "https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json",
)
add(
    "Finnhub",
    "recommendations",
    {"symbol": "AAPL"},
    [{"symbol": "AAPL", "period": "2024-01-01", "strongBuy": 10, "buy": 15, "hold": 8, "sell": 1, "strongSell": 0}],
    "https://finnhub.io/api/v1/stock/recommendation",
)
add(
    "Finnhub",
    "price_target",
    {"symbol": "AAPL"},
    {
        "symbol": "AAPL",
        "targetHigh": 220,
        "targetLow": 150,
        "targetMean": 195,
        "targetMedian": 195,
        "lastUpdated": "2024-01-05 00:00:00",
    },
    "https://finnhub.io/api/v1/stock/price-target",
)
add(
    "Finnhub",
    "insider_transactions",
    {"symbol": "AAPL", "from": "2024-01-01", "to": "2024-01-31"},
    {"symbol": "AAPL", "data": []},
    "https://finnhub.io/api/v1/stock/insider-transactions",
)
for series, start, end, values in [
    (
        "DGS10",
        "2024-01-02",
        "2024-01-05",
        [("2024-01-02", 3.95), ("2024-01-03", 3.91), ("2024-01-04", 3.99), ("2024-01-05", 4.05)],
    ),
    ("CPIAUCSL", "2023-12-01", "2024-01-01", [("2023-12-01", 308.742), ("2024-01-01", 309.685)]),
]:
    add(
        "FRED",
        "observations",
        {"series_id": series, "observation_start": start, "observation_end": end},
        [{"date": day, "value": value} for day, value in values],
        f"https://fred.stlouisfed.org/series/{series}",
    )
add(
    "Tavily",
    "search",
    {"query": "Apple annual report", "max_results": 3},
    [
        {
            "title": "Apple annual reports",
            "url": "https://investor.apple.com/sec-filings/default.aspx",
            "content": "Annual reports and SEC filings. Illustrative search result.",
            "score": 0.95,
        }
    ],
    "https://api.tavily.com/search",
)

path = ROOT / "data" / "recorded" / "responses.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
