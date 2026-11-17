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

            def comparison_key(item, target=target):
                # Missing metadata is unknown, not evidence of a match. Class/type
                # membership remains the eligibility boundary for comparisons.
                target_exposure = target.get("comparison_exposure")
                exposure_rank = (
                    0
                    if target_exposure and item.get("comparison_exposure") == target_exposure
                    else 1
                    if not target_exposure or not item.get("comparison_exposure")
                    else 2
                )
                vintage = target.get("target_year")
                distance = (
                    abs(item["target_year"] - vintage)
                    if vintage is not None and item.get("target_year") is not None
                    else float("inf")
                )
                return exposure_rank, distance, item.get("expense_ratio", float("inf")), item["ticker"]

            peers.sort(key=comparison_key)
            return [item["ticker"] for item in peers[:limit]]
    return []
