"""Run all personas, score guardrails and compare investment baselines.

Usage: python -m eval.harness --output eval/results/latest.json
Offline/placeholder flags are explicit in the report; failed cases remain in the denominator.
Claude calls and tokens per agent come from app.llm's usage tracker; dollar cost is not invented.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from app.config import offline_mode, placeholder_mode
from app.fixtures import list_personas, load_persona
from app.llm import reset_usage, usage_snapshot
from app.schemas import FolioState


def score(state: FolioState) -> dict:
    hard_ids = {c.id for c in state.constraints if c.hard}
    statuses = {s.constraint_id: s for s in state.constraint_check.statuses} if state.constraint_check else {}
    unchecked = sorted(hard_ids - statuses.keys())
    violations = sorted(cid for cid in hard_ids & statuses.keys() if not statuses[cid].met)
    checks = state.verification.checks if state.verification else []
    supported = sum(c.status == "supported" for c in checks)
    risk = state.risk_post
    limits = [state.profile.max_drawdown_tolerance]
    limits += [
        c.value for c in state.constraints if c.kind == "max_drawdown" and c.value is not None and c.source != "risk"
    ]  # the user's limit: tighter limits added after a Risk veto are Risk's asks, not the user's tolerance
    tolerance = min(limits)
    final = next((a for a in reversed(state.approvals) if a.step == "recommendation"), None)
    sources = [s for finding in state.activity for s in finding.sources]
    if state.recommendation:
        sources += state.recommendation.sources
        for sec in state.recommendation.securities:
            sources += sec.sources + sec.sizing.sources
    for report in (state.cashflow, state.exposure, state.risk_pre, state.risk_post, state.proposal):
        if report:
            sources += report.sources
    for report in state.equity_reports:
        sources += report.sources
    return {
        "recommendation_present": state.recommendation is not None,
        "hard_constraint_violations": violations,
        "unchecked_hard_constraints": unchecked,
        "constraints_passed": bool(
            state.constraint_check and state.constraint_check.passed and not violations and not unchecked
        ),
        "verifier_passed": state.verification.passed if state.verification else None,
        "supported_claim_fraction": supported / len(checks) if checks else None,
        "claim_count": len(checks),
        "stress_loss_pct": risk.stress_test.portfolio_loss if risk else None,
        "drawdown_tolerance": tolerance,
        "stress_within_tolerance": risk.stress_test.portfolio_loss <= tolerance + 1e-6 if risk else None,
        "turnover": state.proposal.turnover if state.proposal else None,
        "estimated_tax": state.proposal.total_tax_cost if state.proposal else None,
        "negotiation_rounds": state.negotiation_round,
        "risk_veto_standing": risk.veto is not None if risk else None,
        "final_approval": final.status if final else None,
        "approval_note": final.note if final else None,
        "placeholder_sources": sum(s.is_placeholder for s in sources),
        "token_usage": None,  # filled by evaluate() from app.llm's usage tracker
        "llm_cost_usd": None,
        "llm_modes": llm_modes(state),
    }


# Activity titles that say whether an agent's output came from Claude or from its rule-based fallback.
_MODE_MARKERS = {
    "advisor_plan": ("Plan drafted (Claude)", "Plan drafted (rules)"),
    "advisor_explain": ("Recommendation explained (Claude)", "Recommendation explained (template"),
    "optimizer_setup": ("Claude, validated", "rules on the profile"),
}


def llm_modes(state: FolioState) -> dict:
    """For each step with a Claude path: "claude", "rules", or None if the step left no marker.

    advisor_explain reports the final attempt (the last explanation the verifier saw). Equity Analyst text that
    contained figures not in the evidence and was replaced is counted separately.
    """
    modes: dict = {}
    for step, (claude, rules) in _MODE_MARKERS.items():
        found = None
        for finding in state.activity:
            text = f"{finding.title} {finding.detail}"
            if claude in text:
                found = "claude"
            elif rules in text:
                found = "rules"
        modes[step] = found
    modes["explain_attempts"] = sum(f.title.startswith("Recommendation explained") for f in state.activity)
    modes["equity_text_replaced"] = sum(
        "model text with numbers not in the evidence was replaced" in f.title for f in state.activity
    )
    return modes


def evaluate(
    persona_ids: Iterable[str] | None = None,
    *,
    runner: Callable | None = None,
    comparator: Callable | None = None,
    include_baselines: bool = True,
) -> dict:
    if runner is None:
        from app.graph.build import run

        runner = run
    if include_baselines and comparator is None:
        from eval.baselines import compare

        comparator = compare
    cases = []
    for persona_id in list_personas() if persona_ids is None else persona_ids:
        started = perf_counter()
        case = {"persona": persona_id, "status": "error", "metrics": None, "baselines": []}
        try:
            reset_usage()
            state = runner(load_persona(persona_id))
            case.update(status="ok", metrics=score(state))
            usage = usage_snapshot()
            case["metrics"]["token_usage"] = usage or None
            case["graph_latency_seconds"] = perf_counter() - started
            if include_baselines:
                try:
                    case["baselines"] = [r.row(persona_id) for r in comparator(state)]
                    case["baseline_status"] = "ok"
                except Exception as exc:
                    case["baseline_status"] = "error"
                    case["baseline_error"] = type(exc).__name__
            else:
                case["baseline_status"] = "skipped"
        except Exception as exc:
            case["error"] = type(exc).__name__
        case["elapsed_seconds"] = perf_counter() - started
        cases.append(case)
    count = len(cases)
    successes = [c for c in cases if c["status"] == "ok"]
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "offline_mode": offline_mode(),
        "placeholder_mode": placeholder_mode(),
        "as_of_override": os.getenv("FOLIOMIND_AS_OF") or None,
        "summary": {
            "cases": count,
            "completed": len(successes),
            "errors": count - len(successes),
            "constraint_pass_rate": sum(c["metrics"]["constraints_passed"] for c in successes) / count
            if count
            else None,
            "verifier_pass_rate": sum(c["metrics"]["verifier_passed"] is True for c in successes) / count
            if count
            else None,
            "baseline_errors": sum(c.get("baseline_status") == "error" for c in cases),
            "blocked_recommendations": sum(c["metrics"]["final_approval"] == "rejected" for c in successes),
            "stress_within_tolerance_count": sum(c["metrics"]["stress_within_tolerance"] is True for c in successes),
        },
        "limitations": [
            "Expected returns and scenario losses are model estimates, not realized investment performance.",
            "Baseline quarterly CVaR and historical stress loss measure different risks; do not equate them.",
            "Token usage counts the graph run only (Claude calls made through app.llm), not the baselines; "
            "dollar cost is not computed. With placeholder mode on, no Claude calls are made.",
            "Single-agent ablation is unavailable; rule-based and view ablations use the team's baseline module.",
            "No walk-forward backtest is claimed by this harness.",
        ],
        "cases": cases,
    }


def csv_report(report: dict) -> str:
    rows = []
    for case in report["cases"]:
        row = {"persona": case["persona"], "status": case["status"], "elapsed_seconds": case["elapsed_seconds"]}
        row.update(case.get("metrics") or {})
        rows.append({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})
    stream = io.StringIO(newline="")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    if fields:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return stream.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("eval/results/latest.json"))
    parser.add_argument("--persona", action="append", choices=list_personas())
    parser.add_argument("--skip-baselines", action="store_true")
    args = parser.parse_args()
    report = evaluate(args.persona, include_baselines=not args.skip_baselines)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.output.with_suffix(".csv").write_text(csv_report(report), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    return int(bool(report["summary"]["errors"] or report["summary"]["baseline_errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
