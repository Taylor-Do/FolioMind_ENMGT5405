"""Record genuine SEC 10-K risk factors (and other equity inputs) into data/recorded/responses.json.

Run on a machine that can reach sec.gov, with SEC_EDGAR_USER_AGENT set in .env:
    python scripts/record_equity_cassette.py                 # AAPL (default demo stock)
    python scripts/record_equity_cassette.py MSFT NVDA       # more tickers (each adds ~4 MB of company facts)

Only the parsed Item 1A section is stored, not the full filing. Existing recordings are never replaced
(tests and teammates rely on them; pass --refresh to override). Like app.data.record_demo, it prints only
request names and status, never provider output or exception text. Review before committing.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import ROOT  # noqa: E402
from app.data.record_demo import sanitized_error  # noqa: E402


def requests_for(ticker: str):
    from app.data import edgar_client, finnhub_client, fred_client, yfinance_client
    from app.tools import filings

    today = date.today()
    cik = filings.resolve_cik(ticker)
    yield "profile", lambda: yfinance_client.profile(ticker)
    yield "company_facts", lambda: edgar_client.company_facts(cik)
    subs = edgar_client.submissions(cik)
    yield "submissions", lambda: subs
    for ref in filings.annual_reports(subs["data"], limit=2):
        yield f"risk_factors {ref.accession}", lambda ref=ref: filings.risk_factors(ref)
    yield "recommendations", lambda: finnhub_client.recommendations(ticker)
    start = (today - timedelta(days=90)).isoformat()
    yield "insiders", lambda: finnhub_client.insider_transactions(ticker, start, today.isoformat())
    yield (
        "dgs10",
        lambda: fred_client.observations("DGS10", (today - timedelta(days=14)).isoformat(), today.isoformat()),
    )


def merge_new(recordings: dict, captured: dict, *, refresh: bool = False) -> list[str]:
    """Add captured responses to the cassette; keep existing keys unless `refresh`. Returns the keys written."""
    written = []
    for key, response in captured.items():
        if key in recordings and not refresh:
            continue
        recordings[key] = {"response": response}
        written.append(key)
    return written


def main(tickers: list[str], refresh: bool = False) -> None:
    destination = ROOT / "data" / "recorded" / "responses.json"
    recordings = json.loads(destination.read_text(encoding="utf-8"))
    (ROOT / "data" / "cache").mkdir(parents=True, exist_ok=True)
    saved_env = {name: os.environ.get(name) for name in ("FOLIOMIND_OFFLINE", "FOLIOMIND_CACHE_DIR")}
    try:
        with TemporaryDirectory(dir=ROOT / "data" / "cache") as directory:
            os.environ["FOLIOMIND_OFFLINE"] = "0"
            os.environ["FOLIOMIND_CACHE_DIR"] = directory
            for ticker in tickers:
                try:
                    plan = list(requests_for(ticker))
                except Exception as exc:  # noqa: BLE001 - print only sanitized text
                    print(f"{ticker}: setup failed ({sanitized_error(exc)})")
                    continue
                for name, call in plan:
                    try:
                        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                            call()
                    except Exception as exc:  # noqa: BLE001
                        print(f"{ticker} {name}: unavailable ({sanitized_error(exc)})")
                    else:
                        print(f"{ticker} {name}: fetched")
            captured = {
                path.stem: json.loads(path.read_text(encoding="utf-8"))["response"]
                for path in Path(directory).glob("*.json")
            }
    finally:  # never leave this process in live mode
        for name, value in saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    written = merge_new(recordings, captured, refresh=refresh)
    if written:
        temporary = destination.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(recordings, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, destination)
    kept = len(captured) - len(written)
    print(f"Added {len(written)} new recordings; kept {kept} already-recorded ones unchanged.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tickers", nargs="*", default=["AAPL"])
    parser.add_argument("--refresh", action="store_true", help="replace existing recordings (breaks pinned tests)")
    args = parser.parse_args()
    main([t.upper() for t in args.tickers], refresh=args.refresh)
