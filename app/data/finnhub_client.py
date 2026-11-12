"""Finnhub raw analyst and insider signals; endpoint entitlements depend on plan."""

from app.data.cache import api_key, fetch, http_json


def _get(operation, endpoint, ticker, **params):
    params = {"symbol": ticker.strip().upper(), **params}
    url = f"https://finnhub.io/api/v1/stock/{endpoint}"
    return fetch(
        "Finnhub",
        operation,
        params,
        lambda: http_json(url, params=params, headers={"X-Finnhub-Token": api_key("FINNHUB_API_KEY")}),
        url,
        ttl=3600,
    )


def recommendations(ticker: str) -> dict:
    return _get("recommendations", "recommendation", ticker)


def price_target(ticker: str) -> dict:
    return _get("price_target", "price-target", ticker)


def insider_transactions(ticker: str, start: str, end: str) -> dict:
    return _get("insider_transactions", "insider-transactions", ticker, **{"from": start, "to": end})
