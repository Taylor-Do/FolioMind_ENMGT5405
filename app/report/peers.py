"""Deterministic within-class peers from the curated universe, without network calls."""

from app.config import load_config


def select_peers(ticker: str, limit: int = 3) -> list[str]:
    if limit < 0:
        raise ValueError("limit must be nonnegative")
    ticker = ticker.strip().upper()
    for group in load_config("universe")["asset_classes"].values():
        instruments = group["instruments"]
        target = next((item for item in instruments if item["ticker"] == ticker), None)
        if target is not None:
            peers = [item for item in instruments if item["ticker"] != ticker and item["type"] == target["type"]]
            peers.sort(key=lambda item: (item.get("expense_ratio", float("inf")), item["ticker"]))
            return [item["ticker"] for item in peers[:limit]]
    return []
