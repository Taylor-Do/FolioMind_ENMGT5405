"""Exact recorded replay; never falls back to a live provider."""

import json

from app.config import ROOT
from app.data.cache import OfflineDataMissing, request_key


def recorded_response(provider: str, operation: str, params: dict) -> dict:
    path = ROOT / "data" / "recorded" / "responses.json"
    recordings = json.loads(path.read_text(encoding="utf-8"))
    key = request_key(provider, operation, params)
    if key not in recordings:
        raise OfflineDataMissing(f"No recording for {provider}.{operation} {params}")
    return recordings[key]["response"]


def demo_requests() -> dict:
    from app.data import edgar_client, finnhub_client, fred_client, tavily_client, yfinance_client
    from app.report.peers import select_peers

    return {
        "prices": lambda: yfinance_client.history("AAPL", "2024-01-02", "2024-01-06"),
        "returns": lambda: yfinance_client.returns("AAPL", "2024-01-02", "2024-01-06"),
        "profile": lambda: yfinance_client.profile("AAPL"),
        "holdings": lambda: yfinance_client.holdings("VTI"),
        "submissions": lambda: edgar_client.submissions("320193"),
        "company_facts": lambda: edgar_client.company_facts("320193"),
        "recommendations": lambda: finnhub_client.recommendations("AAPL"),
        "price_target": lambda: finnhub_client.price_target("AAPL"),
        "insiders": lambda: finnhub_client.insider_transactions("AAPL", "2024-01-01", "2024-01-31"),
        "risk_free": lambda: fred_client.observations("DGS10", "2024-01-02", "2024-01-05"),
        "inflation": lambda: fred_client.observations("CPIAUCSL", "2023-12-01", "2024-01-01"),
        "search": lambda: tavily_client.search("Apple annual report", max_results=3),
        "peers": lambda: select_peers("VTI"),
    }


def run_demo() -> dict:
    return {name: call() for name, call in demo_requests().items()}


if __name__ == "__main__":
    import os
    import socket
    from unittest.mock import patch

    os.environ["FOLIOMIND_OFFLINE"] = "1"
    for name in ("FINNHUB_API_KEY", "FRED_API_KEY", "TAVILY_API_KEY", "SEC_EDGAR_USER_AGENT"):
        os.environ.pop(name, None)
    with (
        patch.object(socket.socket, "connect", side_effect=AssertionError("Network forbidden")),
        patch.object(socket.socket, "connect_ex", side_effect=AssertionError("Network forbidden")),
        patch.object(socket, "create_connection", side_effect=AssertionError("Network forbidden")),
        patch.object(socket, "getaddrinfo", side_effect=AssertionError("Network forbidden")),
    ):
        print(json.dumps(run_demo(), indent=2))
