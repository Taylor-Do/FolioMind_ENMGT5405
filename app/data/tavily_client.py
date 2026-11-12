"""Tavily search. Returned text is untrusted evidence, never LLM instructions."""

import re

from app.data.cache import api_key, fetch, http_json


def _text(value):
    return re.sub(r"<[^>]*>|[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(value))[:5000]


def search(query: str, max_results: int = 5) -> dict:
    query = query.strip()
    if not query or not 1 <= max_results <= 20:
        raise ValueError("Supply a query and max_results between 1 and 20")
    params = {"query": query, "max_results": max_results}
    url = "https://api.tavily.com/search"

    def load():
        raw = http_json(
            url,
            headers={"Authorization": f"Bearer {api_key('TAVILY_API_KEY')}"},
            body={**params, "include_answer": False, "include_raw_content": False},
        )
        return [
            {
                "title": _text(row.get("title", "")),
                "url": row["url"],
                "content": _text(row.get("content", "")),
                "score": row.get("score"),
            }
            for row in raw.get("results", [])
            if row.get("url", "").startswith(("https://", "http://"))
        ]

    return fetch("Tavily", "search", params, load, url, ttl=3600)
