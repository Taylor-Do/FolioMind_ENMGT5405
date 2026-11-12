"""SEC submissions and raw XBRL facts; CIKs are zero-padded to ten digits."""

import threading
import time

from app.data.cache import DataError, api_key, fetch, http_json

_LOCK = threading.Lock()
_LAST = 0.0


def _get(cik: str, operation: str) -> dict:
    cik = str(cik).removeprefix("CIK")
    if not cik.isdigit() or len(cik) > 10:
        raise ValueError("CIK must contain at most ten digits")
    cik = cik.zfill(10)
    path = f"submissions/CIK{cik}.json" if operation == "submissions" else f"api/xbrl/companyfacts/CIK{cik}.json"
    url = f"https://data.sec.gov/{path}"

    def load():
        global _LAST
        agent = api_key("SEC_EDGAR_USER_AGENT")
        if "@" not in agent or "example.com" in agent:
            raise DataError("SEC_EDGAR_USER_AGENT must identify you with a real contact email")
        with _LOCK:
            time.sleep(max(0, 0.2 - (time.monotonic() - _LAST)))
            _LAST = time.monotonic()
            return http_json(url, headers={"User-Agent": agent, "Accept-Encoding": "gzip, deflate"})

    return fetch("SEC EDGAR", operation, {"cik": cik}, load, url)


def submissions(cik: str) -> dict:
    return _get(cik, "submissions")


def company_facts(cik: str) -> dict:
    return _get(cik, "company_facts")
