"""Yahoo adjusted daily prices, company profiles and partial fund holdings."""

import json

from app.data.cache import DataError, fetch


def _fetch(*args, **kwargs):
    # Yahoo uses curl_cffi and its own rate-limit exception rather than requests.
    import requests
    from curl_cffi.requests.exceptions import ConnectionError as CurlConnectionError
    from curl_cffi.requests.exceptions import Timeout as CurlTimeout
    from yfinance.exceptions import YFRateLimitError

    args = list(args)
    loader = args[3]

    def load():
        try:
            return loader()
        except (YFRateLimitError, CurlConnectionError, CurlTimeout):
            raise requests.ConnectionError("Yahoo temporary failure") from None

    args[3] = load
    return fetch(*args, **kwargs)


def _ticker(symbol):
    import yfinance as yf

    return yf.Ticker(symbol)


def profile(ticker: str) -> dict:
    ticker = ticker.strip().upper()
    return _fetch(
        "yfinance",
        "profile",
        {"ticker": ticker},
        lambda: _ticker(ticker).get_info(),
        f"https://finance.yahoo.com/quote/{ticker}/",
    )


def history(ticker: str, start: str, end: str) -> dict:
    """Date bounds YYYY-MM-DD, end exclusive. Adjusted OHLC; daily volume in shares."""
    ticker = ticker.strip().upper()

    def load():
        frame = _ticker(ticker).history(start=start, end=end, auto_adjust=True, raise_errors=True, timeout=20)
        if frame.empty:
            raise DataError(f"No prices for {ticker}")
        frame = frame.reset_index()
        frame["Date"] = frame["Date"].dt.strftime("%Y-%m-%d")
        return json.loads(frame.to_json(orient="records"))

    return _fetch(
        "yfinance",
        "history",
        {"ticker": ticker, "start": start, "end": end},
        load,
        f"https://finance.yahoo.com/quote/{ticker}/history",
        ttl=3600,
    )


def returns(ticker: str, start: str, end: str) -> dict:
    result = history(ticker, start, end)
    prices = result["data"]
    return {
        "data": [
            {"date": b["Date"], "return": b["Close"] / a["Close"] - 1} for a, b in zip(prices, prices[1:], strict=False)
        ],
        "source": result["source"],
    }


def holdings(ticker: str) -> dict:
    """Top holdings only; decimal weights, no renormalization or implied full coverage."""
    ticker = ticker.strip().upper()

    def load():
        frame = _ticker(ticker).funds_data.top_holdings
        if frame is None or frame.empty:
            raise DataError(f"No fund holdings for {ticker}")
        return {
            "holdings": [
                {"ticker": str(symbol), "name": row["Name"], "weight": float(row["Holding Percent"])}
                for symbol, row in frame.iterrows()
            ],
            "coverage": "top_holdings_only",
        }

    return _fetch(
        "yfinance", "holdings", {"ticker": ticker}, load, f"https://finance.yahoo.com/quote/{ticker}/holdings/"
    )
