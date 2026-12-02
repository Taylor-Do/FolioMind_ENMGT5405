"""Discovery snapshots on disk, today's background scan, and its status. Owner: Taylor Do.

    data/cache/discovery/<YYYY-MM-DD>.json   one snapshot per day (git-ignored cache)
    data/recorded/discovery_snapshot.json    a real scan kept in the repo: offline mode, tests and fallback

`latest()` returns today's snapshot if it exists, else the most recent one from the last `MAX_AGE_DAYS`, else the
recorded snapshot. Offline (FOLIOMIND_OFFLINE=1) always uses the recorded snapshot, so results are reproducible.
`ensure_today()` starts today's scan in a background thread the first time the app opens each day.
"""

from __future__ import annotations

import json
import os
import threading
import traceback
from datetime import date, datetime, timedelta
from pathlib import Path

from app.config import ROOT, offline_mode

CACHE_DIR = ROOT / "data" / "cache" / "discovery"
RECORDED = ROOT / "data" / "recorded" / "discovery_snapshot.json"
MAX_AGE_DAYS = 7

_lock = threading.Lock()
_state: dict = {"running": False, "started": None, "error": None, "finished": None}


def enabled() -> bool:
    return os.getenv("FOLIOMIND_DISCOVERY", "1").strip().lower() in {"1", "true", "yes", "on"}


def path_for(day: date) -> Path:
    return CACHE_DIR / f"{day.isoformat()}.json"


def save(snapshot: dict, *, recorded: bool = False) -> Path:
    path = RECORDED if recorded else path_for(date.fromisoformat(snapshot["date"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(snapshot, indent=1, default=str))
    tmp.replace(path)  # atomic: readers never see half a file
    return path


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def latest(today: date | None = None) -> tuple[dict | None, str]:
    """(snapshot, where) with where in {"today", "recent", "recorded", "none"}."""
    if not enabled():
        return None, "none"
    if not offline_mode():
        today = today or date.today()
        for back in range(MAX_AGE_DAYS + 1):
            snap = _read(path_for(today - timedelta(days=back)))
            if snap:
                return snap, "today" if back == 0 else "recent"
    snap = _read(RECORDED)
    return (snap, "recorded") if snap else (None, "none")


def snapshot_id(today: date | None = None) -> str:
    """Changes whenever a different snapshot would be returned (cache key for the merged universe)."""
    snap, where = latest(today)
    return f"{where}:{snap['date']}:{snap.get('generated_at')}" if snap else "none"


def _run(day: date) -> None:
    from app.discovery.scan import run_scan

    try:
        save(run_scan(day))
        _state.update(error=None)
    except Exception as exc:  # noqa: BLE001 - a failed scan leaves the previous snapshot in use
        _state.update(error=f"{type(exc).__name__}: {exc}"[:300])
        traceback.print_exc()
    finally:
        _state.update(running=False, finished=datetime.now().isoformat(timespec="seconds"))


def ensure_today() -> str:
    """Start today's scan in the background if needed. Returns 'offline', 'disabled', 'done', 'running' or 'started'."""
    if not enabled():
        return "disabled"
    if offline_mode():
        return "offline"
    today = date.today()
    if path_for(today).exists():
        return "done"
    with _lock:
        if _state["running"]:
            return "running"
        if _state.get("error") and _state.get("day") == today:
            return "failed"  # one attempt per day per process; the last good snapshot stays in use
        _state.update(running=True, started=datetime.now().isoformat(timespec="seconds"), error=None, day=today)
    threading.Thread(target=_run, args=(today,), name="foliomind-market-scan", daemon=True).start()
    return "started"


def status() -> dict:
    snap, where = latest()
    return {
        **_state,
        "where": where,
        "snapshot_date": snap["date"] if snap else None,
        "stats": snap.get("stats", {}) if snap else {},
    }
