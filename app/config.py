"""Load YAML config and environment flags. Owner: Taylor Do."""

from __future__ import annotations

import os
from functools import cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"

load_dotenv(ROOT / ".env")


@cache
def load_config(name: str) -> dict[str, Any]:
    """Load config/<name>.yaml, e.g. load_config("thresholds")."""
    path = CONFIG_DIR / f"{name}.yaml"
    with path.open() as f:
        return yaml.safe_load(f) or {}


def _flag(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def offline_mode() -> bool:
    """True: data clients must serve recorded responses and never touch the network."""
    return _flag("FOLIOMIND_OFFLINE", "1")


def placeholder_mode() -> bool:
    """True: nodes return scaffold data. Real implementations should ignore this once merged."""
    return _flag("FOLIOMIND_PLACEHOLDER", "1")
