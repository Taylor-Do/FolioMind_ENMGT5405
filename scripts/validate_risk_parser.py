"""Run the 10-K risk-factor parser over a folder of real 10-K HTML files and print what it finds.

Usage:  python scripts/validate_risk_parser.py path/to/10k_folder
For the report: on 51 real 10-Ks (edgartools test fixtures, 2022-2026) it found risk factors in 49;
the other two (GE, Wells Fargo) only cross-reference a separate annual report, so "unavailable" is correct.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.tools.filings import extract_risk_factors  # noqa: E402


def main(folder: str) -> None:
    files = sorted(Path(folder).glob("*.htm*"))
    found = 0
    for path in files:
        items = extract_risk_factors(path.read_text(encoding="utf-8", errors="replace"))
        found += bool(items)
        categories = len({i.category for i in items if i.category})
        first = items[0].heading[:70] if items else "(none: unavailable)"
        print(f"{path.name[:40]:40s} {len(items):3d} risks {categories:2d} categories | {first}")
    print(f"Risk factors found in {found} of {len(files)} filings.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
