"""FRED observations; preserve native units and represent missing '.' as None."""

from app.data.cache import api_key, fetch, http_json


def observations(series_id: str, start: str, end: str) -> dict:
    params = {"series_id": series_id.strip().upper(), "observation_start": start, "observation_end": end}
    url = "https://api.stlouisfed.org/fred/series/observations"

    def load():
        raw = http_json(url, params={**params, "api_key": api_key("FRED_API_KEY"), "file_type": "json"})
        return [
            {"date": row["date"], "value": None if row["value"] == "." else float(row["value"])}
            for row in raw["observations"]
        ]

    return fetch("FRED", "observations", params, load, f"https://fred.stlouisfed.org/series/{params['series_id']}")
