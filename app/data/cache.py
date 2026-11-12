"""Disk response cache and bounded retries shared by all providers."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import requests

from app.config import ROOT, offline_mode
from app.schemas import Source


class DataError(RuntimeError):
    """Provider failed; no usable response is available."""


class OfflineDataMissing(DataError):
    """The exact request has no checked-in recording."""


def request_key(provider: str, operation: str, params: dict) -> str:
    encoded = json.dumps([provider, operation, params], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def retry(call: Callable, attempts: int = 3):
    for attempt in range(attempts):
        try:
            return call()
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as exc:
            response = getattr(exc, "response", None)
            if response is not None and response.status_code not in {429, 500, 502, 503, 504}:
                raise DataError(f"Provider HTTP {response.status_code}") from None
            if attempt == attempts - 1:
                raise DataError("Provider unavailable after retries") from None
            delay = 0.5 * 2**attempt
            if response is not None:
                try:
                    delay = min(30, max(delay, float(response.headers.get("Retry-After", 0))))
                except ValueError:
                    pass
            time.sleep(delay)


def http_json(url: str, *, params=None, headers=None, body=None):
    response = requests.request(
        "POST" if body is not None else "GET",
        url,
        params=params,
        headers=headers,
        json=body,
        timeout=20,
    )
    response.raise_for_status()
    value = response.json()
    if isinstance(value, dict) and (value.get("error") or value.get("error_code")):
        raise DataError("Provider returned an error payload")
    return value


def api_key(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise DataError(f"Set {name} for live requests")
    return value


def fetch(provider: str, operation: str, params: dict, loader: Callable, url: str, ttl: int = 86400) -> dict:
    """Return JSON-compatible {data, source}; keys/credentials never enter disk keys."""
    key = request_key(provider, operation, params)
    if offline_mode():
        from app.data.demo_mode import recorded_response

        return recorded_response(provider, operation, params)
    directory = Path(os.getenv("FOLIOMIND_CACHE_DIR", str(ROOT / "data" / "cache")))
    path = directory / f"{key}.json"
    try:
        envelope = json.loads(path.read_text(encoding="utf-8"))
        if time.time() - envelope["cached_at"] < ttl:
            return envelope["response"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        data = retry(loader)
    except (ValueError, requests.RequestException) as exc:
        raise DataError(f"Invalid {provider} response ({type(exc).__name__})") from None
    result = {
        "data": data,
        "source": Source(
            name=provider,
            url=url,
            retrieved_at=datetime.now(UTC),
            detail=f"{operation}: {json.dumps(params, sort_keys=True)}",
        ).model_dump(mode="json"),
    }
    directory.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as handle:
            temp_name = handle.name
            json.dump({"cached_at": time.time(), "response": result}, handle, allow_nan=False)
        os.replace(temp_name, path)
    finally:
        if temp_name and Path(temp_name).exists():
            Path(temp_name).unlink()
    return result
