"""Capture accessible demo requests, preserving recordings for unavailable providers.

Run `python -m app.data.record_demo`. Prints only operation names and status;
provider output and exception text are deliberately suppressed to protect credentials.
"""

import contextlib
import io
import json
import logging
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from app.config import ROOT
from app.data.cache import DataError
from app.data.demo_mode import demo_requests


def sanitized_error(exc: Exception) -> str:
    """Allow only known application errors; never print arbitrary exception text."""
    if isinstance(exc, DataError):
        message = str(exc)
        if message == "SEC_EDGAR_USER_AGENT must identify you with a real contact email":
            return "SEC contact validation failed: set a real contact email, replacing example.com"
        if re.fullmatch(r"Provider HTTP [1-5][0-9]{2}", message):
            return message
        if message in {"Provider unavailable after retries", "Provider returned an error payload"}:
            return message
        if message in {
            f"Set {name} for live requests"
            for name in ("SEC_EDGAR_USER_AGENT", "FINNHUB_API_KEY", "FRED_API_KEY", "TAVILY_API_KEY")
        }:
            return message
    return "request failed; provider exception details suppressed"


def main(provider: str | None = None):
    destination = ROOT / "data" / "recorded" / "responses.json"
    recordings = json.loads(destination.read_text(encoding="utf-8"))
    with TemporaryDirectory(dir=ROOT / "data" / "cache") as directory:
        os.environ["FOLIOMIND_OFFLINE"] = "0"
        os.environ["FOLIOMIND_CACHE_DIR"] = directory
        for name, call in demo_requests().items():
            groups = {
                "yahoo": {"prices", "profile", "holdings"},
                "sec": {"submissions", "company_facts"},
                "finnhub": {"recommendations", "price_target", "insiders"},
                "fred": {"risk_free", "inflation"},
                "tavily": {"search"},
            }
            if name in {"returns", "peers"} or (provider and name not in groups[provider]):
                continue
            previous = logging.root.manager.disable
            try:
                logging.disable(logging.CRITICAL)
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    call()
            except Exception as exc:
                status = f"unavailable ({sanitized_error(exc)}); existing cassette retained"
            else:
                status = "captured genuine response"
            finally:
                logging.disable(previous)
            print(f"{name}: {status}")
        captured = 0
        for path in Path(directory).glob("*.json"):
            recordings[path.stem] = {"response": json.loads(path.read_text(encoding="utf-8"))["response"]}
            captured += 1
        if captured:
            temporary = destination.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(recordings, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            os.replace(temporary, destination)
    print(f"Saved {captured} genuine responses; unavailable requests retain their prior provenance.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["yahoo", "sec", "finnhub", "fred", "tavily"])
    main(parser.parse_args().provider)
