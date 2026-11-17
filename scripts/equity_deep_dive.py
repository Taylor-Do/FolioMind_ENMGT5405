"""Print the deterministic equity deep dive for one ticker (offline by default, no LLM).

Usage:  python scripts/equity_deep_dive.py AAPL            # summary
        python scripts/equity_deep_dive.py AAPL --json     # full evidence bundle
        python scripts/equity_deep_dive.py AAPL --agent    # the Equity Analyst's EquityReport
                                                           # (uses Claude when FOLIOMIND_PLACEHOLDER=0 and
                                                           # ANTHROPIC_API_KEY is set; templates otherwise)
Live data: set FOLIOMIND_OFFLINE=0 and the keys in .env.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agents.research_equity import analyze, collect_evidence  # noqa: E402


def pct(value):
    return "unavailable" if value is None else f"{value:.1%}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ticker")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--agent", action="store_true", help="run the Equity Analyst and print its report")
    args = parser.parse_args()
    if args.agent:
        report, finding = analyze(args.ticker)
        print(finding.title, "|", finding.detail)
        print(json.dumps(report.model_dump(mode="json"), indent=2))
        return
    e = collect_evidence(args.ticker)
    if args.json:
        print(json.dumps(e, indent=2, allow_nan=False))
        return
    if not e.get("found"):
        print(f"No SEC data for {e['ticker']} ({', '.join(e['unavailable'])}).")
        print("Offline mode only has recorded tickers; set FOLIOMIND_OFFLINE=0 for live data.")
        return
    q, p, a, b = e.get("quality") or {}, e.get("piotroski") or {}, e.get("altman") or {}, e.get("beneish") or {}
    print(f"{e['ticker']} - {e.get('company_name', '')} (fiscal year ending {e.get('fiscal_year_end')})")
    print(f"  Revenue growth {pct(q.get('revenue_growth'))} | 5y CAGR {pct(q.get('revenue_cagr_5y'))}")
    print(
        f"  Gross / operating / FCF margin {pct(q.get('gross_margin'))} / {pct(q.get('operating_margin'))} / "
        f"{pct(q.get('fcf_margin'))}"
    )
    print(
        f"  ROIC {pct(q.get('roic'))} | FCF conversion {q.get('fcf_conversion') and round(q['fcf_conversion'], 2)} | "
        f"share count 1y {pct(q.get('share_change_1y'))}"
    )
    if p:
        print(f"  Piotroski F {p['score']}/{p['available_signals']}")
        for s in p["signals"]:
            mark = {True: "+", False: "-", None: "?"}[s["passed"]]
            print(f"     [{mark}] {s['name']}")
    print(
        f"  Altman Z {a.get('z') and round(a['z'], 2)} ({a.get('zone')}) | Beneish M "
        f"{b.get('m') and round(b['m'], 2)} (flag: {b.get('likely_manipulator')})"
    )
    if "valuation" in e:
        print("  " + e["valuation"]["headline"])
    if e.get("rule_based_view"):
        v = e["rule_based_view"]
        print(f"  Rule-based view: {v['expected_return']:+.1%}/yr, confidence {v['confidence']}")
    if "market_signals" in e:
        m = e["market_signals"]
        tag = " (ILLUSTRATIVE placeholder data)" if m["is_placeholder"] else ""
        print(f"  Analysts: {m['consensus']} from {m['num_analysts']}, trend {m['trend']}{tag}")
    if "risk_factors" in e:
        rf = e["risk_factors"]
        print(f"  10-K risk factors: {rf['count']}")
        for item in rf.get("diff_vs_prior_10k", {}).get("new", []):
            print(f"     NEW: {item['heading']}")
    print(f"  Unavailable: {', '.join(e['unavailable']) or 'none'}")


if __name__ == "__main__":
    main()
