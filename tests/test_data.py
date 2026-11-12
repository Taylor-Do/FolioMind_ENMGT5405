"""Data boundary behavior, including an offline run with all network calls forbidden."""

import json
import socket
from unittest.mock import Mock

import pytest
import requests

from app.data import cache, edgar_client, finnhub_client, fred_client, tavily_client, yfinance_client
from app.data.demo_mode import run_demo
from app.report.peers import select_peers
from app.schemas import Source


@pytest.fixture
def live(monkeypatch, tmp_path):
    monkeypatch.setenv("FOLIOMIND_OFFLINE", "0")
    monkeypatch.setenv("FOLIOMIND_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache.time, "sleep", lambda _: None)
    return tmp_path


def test_demo_without_keys_or_network(monkeypatch, tmp_path):
    monkeypatch.setenv("FOLIOMIND_OFFLINE", "1")
    monkeypatch.setenv("FOLIOMIND_CACHE_DIR", str(tmp_path / "unused"))
    for name in ("FINNHUB_API_KEY", "FRED_API_KEY", "TAVILY_API_KEY", "SEC_EDGAR_USER_AGENT"):
        monkeypatch.delenv(name, raising=False)

    def forbidden(*args, **kwargs):
        pytest.fail("Offline request touched network or live loader")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(requests, "request", forbidden)
    monkeypatch.setattr(yfinance_client, "_ticker", forbidden)
    result = run_demo()
    assert len(result) == 13
    prices = result["prices"]["data"]
    assert result["returns"]["data"][0]["return"] == pytest.approx(prices[1]["Close"] / prices[0]["Close"] - 1)
    for name, value in result.items():
        if name != "peers":
            source = Source.model_validate(value["source"])
            if source.is_placeholder:
                assert "Illustrative" in source.detail
            else:
                assert source.retrieved_at is not None
    assert not (tmp_path / "unused").exists()
    with pytest.raises(cache.OfflineDataMissing):
        yfinance_client.profile("UNRECORDED")


def test_cache_hit_expiry_and_corruption(live, monkeypatch):
    loader = Mock(return_value={"price": 10})
    args = ("test", "quote", {"ticker": "X"}, loader, "https://example.org")
    first = cache.fetch(*args, ttl=60)
    assert cache.fetch(*args, ttl=60) == first
    assert loader.call_count == 1
    file = next(live.glob("*.json"))
    envelope = json.loads(file.read_text())
    envelope["cached_at"] = 0
    file.write_text(json.dumps(envelope))
    cache.fetch(*args, ttl=60)
    assert loader.call_count == 2
    file.write_text("broken")
    cache.fetch(*args, ttl=60)
    assert loader.call_count == 3
    assert not Source.model_validate(first["source"]).is_placeholder


@pytest.mark.parametrize("status, calls", [(429, 3), (503, 3), (403, 1), (404, 1)])
def test_http_retry_policy(live, status, calls):
    response = requests.Response()
    response.status_code = status
    loader = Mock(side_effect=requests.HTTPError(response=response))
    with pytest.raises(cache.DataError):
        cache.fetch("test", "bad", {}, loader, "https://example.org")
    assert loader.call_count == calls
    assert not list(live.glob("*.json"))


def test_timeout_then_success(live):
    call = Mock(side_effect=[requests.Timeout(), {"ok": True}])
    assert cache.retry(call) == {"ok": True}
    assert call.call_count == 2


def test_live_credentials_only_on_cache_miss(live, monkeypatch):
    monkeypatch.delenv("FINNHUB_API_KEY", raising=False)
    with pytest.raises(cache.DataError, match="FINNHUB_API_KEY"):
        finnhub_client.recommendations("AAPL")


def test_provider_request_contracts(live, monkeypatch):
    for name in ("FINNHUB_API_KEY", "FRED_API_KEY", "TAVILY_API_KEY"):
        monkeypatch.setenv(name, "secret-test-value")
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "FolioMind test-contact@example.org")
    request = Mock()
    monkeypatch.setattr(cache.requests, "request", request)
    response = Mock()
    response.json.return_value = {"observations": [{"date": "2024-01-01", "value": "."}]}
    request.return_value = response
    assert fred_client.observations("DGS10", "2024-01-01", "2024-01-02")["data"][0]["value"] is None
    assert request.call_args.kwargs["params"]["api_key"] == "secret-test-value"
    response.json.return_value = []
    finnhub_client.recommendations(" aapl ")
    assert request.call_args.kwargs["headers"]["X-Finnhub-Token"] == "secret-test-value"
    assert request.call_args.kwargs["params"] == {"symbol": "AAPL"}
    edgar_client.company_facts("320193")
    assert request.call_args.args[1].endswith("CIK0000320193.json")
    assert "User-Agent" in request.call_args.kwargs["headers"]
    response.json.return_value = {
        "results": [
            {"title": "<b>Report</b>", "url": "https://example.org", "content": "<script>untrusted</script>\u0000"},
            {"title": "bad", "url": "javascript:bad", "content": "bad"},
        ]
    }
    result = tavily_client.search("test")
    assert len(result["data"]) == 1
    assert result["data"][0]["title"] == "Report"
    assert "<" not in result["data"][0]["content"]
    for file in live.glob("*.json"):
        assert "secret-test-value" not in file.read_text()


def test_yahoo_normalization(live, monkeypatch):
    import pandas as pd

    frame = pd.DataFrame(
        {"Close": [100.0, 110.0], "Volume": [10, 20]}, index=pd.DatetimeIndex(["2024-01-02", "2024-01-03"], name="Date")
    )
    ticker = Mock()
    ticker.history.return_value = frame
    ticker.funds_data.top_holdings = pd.DataFrame({"Name": ["Apple"], "Holding Percent": [0.05]}, index=["AAPL"])
    monkeypatch.setattr(yfinance_client, "_ticker", lambda _: ticker)
    result = yfinance_client.returns("AAPL", "2024-01-02", "2024-01-04")
    assert result["data"][0]["return"] == pytest.approx(0.1)
    assert ticker.history.call_args.kwargs["auto_adjust"] is True
    assert yfinance_client.holdings("VTI")["data"]["holdings"][0]["weight"] == 0.05


def test_peers_and_universe():
    from app.config import load_config

    universe = load_config("universe")
    tickers = [item["ticker"] for group in universe["asset_classes"].values() for item in group["instruments"]]
    assert len(tickers) == len(set(tickers))
    assert universe["benchmark"]["ticker"] in tickers
    assert select_peers(" vti ", 2) == ["ITOT", "SCHB"]
    assert select_peers("VTI", 0) == []
    assert select_peers("UNKNOWN") == []
    with pytest.raises(ValueError):
        select_peers("VTI", -1)
    with pytest.raises(ValueError):
        edgar_client.company_facts("invalid")


def test_yahoo_rate_limit_retries(live, monkeypatch):
    from yfinance.exceptions import YFRateLimitError

    ticker = Mock()
    ticker.get_info.side_effect = [YFRateLimitError(), {"symbol": "AAPL"}]
    monkeypatch.setattr(yfinance_client, "_ticker", lambda _: ticker)
    assert yfinance_client.profile("AAPL")["data"]["symbol"] == "AAPL"
    assert ticker.get_info.call_count == 2


def test_capture_preserves_unavailable_entries(monkeypatch, tmp_path, capsys):
    from app.data import record_demo

    monkeypatch.setattr(record_demo, "ROOT", tmp_path)
    monkeypatch.setenv("FOLIOMIND_OFFLINE", "0")
    directory = tmp_path / "data" / "recorded"
    directory.mkdir(parents=True)
    (tmp_path / "data" / "cache").mkdir()
    cassette = directory / "responses.json"
    cassette.write_text(json.dumps({"existing": {"response": {"data": "retained"}}}))

    def good():
        return cache.fetch("test", "good", {}, lambda: {"ok": True}, "https://example.org")

    def unavailable():
        print("sensitive-provider-output")
        raise RuntimeError("sensitive-provider-error")

    monkeypatch.setattr(record_demo, "demo_requests", lambda: {"good": good, "bad": unavailable})
    record_demo.main()
    output = capsys.readouterr()
    assert "sensitive" not in output.out + output.err
    assert "good: captured genuine response" in output.out
    assert "bad: unavailable" in output.out
    entries = json.loads(cassette.read_text())
    assert entries["existing"]["response"]["data"] == "retained"
    assert len(entries) == 2


def test_recorder_diagnostics_do_not_expose_arbitrary_secrets():
    from app.data.record_demo import sanitized_error

    assert sanitized_error(cache.DataError("Provider HTTP 403")) == "Provider HTTP 403"
    message = sanitized_error(cache.DataError("SEC_EDGAR_USER_AGENT must identify you with a real contact email"))
    assert "SEC contact validation failed" in message
    for error in (RuntimeError("private@example.net api-key-secret"), cache.DataError("private@example.net")):
        assert "private" not in sanitized_error(error)
        assert "api-key-secret" not in sanitized_error(error)
