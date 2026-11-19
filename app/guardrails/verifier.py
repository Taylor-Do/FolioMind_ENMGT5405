"""Fact-checking verifier: every number in the Advisor's explanation must trace to a computed value.

Owner: Taylor Do. Design spec §3.3 (reflection and verification), §4 ("the verifier checks that every number in
a narrative field matches a computed value or a cited source") and §5.4 (hallucinated numbers, overconfident
views).

Deterministic, no LLM. Three groups of checks, each a `VerificationCheck`:

1. Grounding. Every narrative field (headline, summary, trade-offs, and per security the rationale, risk summary,
   exposure notes and sizing explanation) is split into sentences. Each figure in a sentence (dollars,
   percentages, "N months/years/shares") must match a number that deterministic code put in the state, within
   the precision it is written at ("about $1,600" matches 1,612; "7.5%" matches 0.0749). A sentence with any
   unmatched figure is `unsupported`.
2. Consistency. Numeric fields of the recommendation must equal what the tools computed: target weights,
   expected return and volatility (optimizer), scenario loss (risk review), constraint statuses (checker), each
   security's action and account (trades), and the fixed disclaimer. A mismatch is `contradicted`. A failed
   hard constraint is also `contradicted`: the recommendation cannot claim to respect the user's limits.
3. Evidence. Each security cites at least one source, and every Black-Litterman View respects the caps in
   config/thresholds.yaml and cites its evidence.

`passed` is True only when every check is `supported`. A failed verification blocks the recommendation at the
approval step (app/graph/human.py).
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass

from pydantic import BaseModel

from app.config import load_config
from app.schemas import (
    AgentFinding,
    AgentName,
    FolioState,
    PortfolioRecommendation,
    RecommendationAction,
    SecurityRecommendation,
    Severity,
    Source,
    TradeAction,
    VerificationCheck,
    VerificationReport,
)

VERIFIER_SOURCE = Source(name="verifier", detail="Deterministic grounding and consistency checks")
FIELD_TOL = 1e-6
RUN_TITLE = "Verified "  # prefix of the one summary finding each verifier run adds (see verifier_runs)
DEFAULT_DISCLAIMER = PortfolioRecommendation.model_fields["disclaimer"].default

# State fields that are NOT evidence: free text from the user or agents, and the outputs being checked.
NOT_EVIDENCE = {"request", "sanitized_request", "activity", "recommendation", "verification", "approvals"}


# ---------------------------------------------------------------------------
# Evidence pool: every number deterministic code wrote into the state
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Known:
    value: float
    path: str  # where it came from, e.g. "proposal.trades[0].dollars"


def _walk(obj, path: str) -> Iterator[Known]:
    if isinstance(obj, BaseModel):
        obj = obj.model_dump()
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, int | float):
        if math.isfinite(obj):
            yield Known(float(obj), path)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, list | tuple):
        for i, v in enumerate(obj):
            yield from _walk(v, f"{path}[{i}]")


# Where to look first, so a figure is credited to the most relevant computed value.
PRIORITY = ["proposal", "constraint_check", "risk_post", "cashflow", "exposure", "equity_reports", "constraints"]


def evidence_pool(state: FolioState) -> list[Known]:
    """Numbers computed by tools and engines, most relevant first. Narrative text is excluded; so is the
    recommendation itself, except each security's sizing panel, which report/sizing.py computes."""
    pool: list[Known] = []
    if state.recommendation:
        for i, sec in enumerate(state.recommendation.securities):
            pool.extend(_walk(sec.sizing, f"recommendation.securities[{i}].sizing"))
            pool.append(Known(sec.tax_impact, f"recommendation.securities[{i}].tax_impact"))
    names = [n for n in FolioState.model_fields if n not in NOT_EVIDENCE]
    for name in sorted(names, key=lambda n: PRIORITY.index(n) if n in PRIORITY else len(PRIORITY)):
        pool.extend(_walk(getattr(state, name), name))
    return pool


# ---------------------------------------------------------------------------
# Figures in text
# ---------------------------------------------------------------------------

_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "bn": 1e9, "billion": 1e9}
_DOLLAR = re.compile(r"[-−]?\$\s?(\d[\d,]*(?:\.\d+)?)(?:\s?(k|thousand|million|bn|billion|m)\b)?", re.IGNORECASE)
_PERCENT = re.compile(r"(?<![\w.])[-−]?(\d+(?:\.\d+)?)\s?(%|percent\b)", re.IGNORECASE)
_UNIT = re.compile(r"(?<![\w.$])(\d+(?:\.\d+)?)\s+(months?|years?|shares?)\b", re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.!?;])\s+(?=[A-Z$0-9])|;\s+")


@dataclass(frozen=True)
class Figure:
    text: str  # as written
    value: float  # dollars, percent points, or units
    kind: str  # "dollar" | "percent" | "unit"
    half_unit: float  # rounding precision implied by how it is written


def _precision(digits: str, kind: str, value: float) -> float:
    """Half of the last written digit. For whole dollars, trailing zeros count as rounding ('$1,600' = nearest
    $100), capped at 2.5% so '$20,000' does not match 15,000."""
    digits = digits.replace(",", "")
    if "." in digits:
        return 0.5 * 10 ** -len(digits.split(".")[1])
    if kind != "dollar":
        return 0.5
    zeros = len(digits) - len(digits.rstrip("0")) if digits.strip("0") else 0
    return max(0.5, min(0.5 * 10**zeros, 0.025 * abs(value)))


def figures(text: str) -> list[Figure]:
    out: list[Figure] = []
    taken: list[tuple[int, int]] = []

    def free(m: re.Match) -> bool:
        return not any(a < m.end() and m.start() < b for a, b in taken)

    for m in _DOLLAR.finditer(text):
        scale = _SCALE.get((m.group(2) or "").lower(), 1.0)
        value = float(m.group(1).replace(",", "")) * scale
        half = _precision(m.group(1), "dollar" if scale == 1 else "scaled", value) * scale
        out.append(Figure(m.group(0).strip(), value, "dollar", half))
        taken.append(m.span())
    for m in _PERCENT.finditer(text):
        if free(m):
            out.append(Figure(m.group(0).strip(), float(m.group(1)), "percent", _precision(m.group(1), "percent", 0)))
            taken.append(m.span())
    for m in _UNIT.finditer(text):
        if free(m):
            out.append(Figure(m.group(0).strip(), float(m.group(1)), "unit", _precision(m.group(1), "unit", 0)))
    return out


def match(fig: Figure, pool: list[Known]) -> Known | None:
    """A computed number that rounds to the figure as written. Signs are ignored ('lose 22%' vs a 0.22 loss)."""
    tol = fig.half_unit + 1e-9
    for k in pool:
        v = abs(k.value) * (100 if fig.kind == "percent" else 1)
        if abs(v - fig.value) <= tol:
            return k
    return None


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text or "") if s and s.strip()]


# ---------------------------------------------------------------------------
# 1. Grounding
# ---------------------------------------------------------------------------


def narrative_fields(rec: PortfolioRecommendation) -> Iterator[tuple[str, str, int | None]]:
    """(label, text, index of the security it belongs to or None)."""
    yield "headline", rec.headline, None
    yield "summary", rec.summary, None
    for i, t in enumerate(rec.tradeoffs):
        yield f"tradeoffs[{i}]", t, None
    for i, sec in enumerate(rec.securities):
        yield f"{sec.ticker} rationale", sec.rationale, i
        yield f"{sec.ticker} risk summary", sec.risk_summary, i
        yield f"{sec.ticker} exposure notes", sec.exposure_notes, i
        yield f"{sec.ticker} sizing", sec.sizing.explanation, i


def grounding_checks(rec: PortfolioRecommendation, pool: list[Known]) -> list[VerificationCheck]:
    checks = []
    for where, text, idx in narrative_fields(rec):
        own = f"recommendation.securities[{idx}]."
        ordered = pool if idx is None else sorted(pool, key=lambda k: not k.path.startswith(own))
        for sentence in sentences(text):
            figs = figures(sentence)
            if not figs:
                continue
            found = [(f, match(f, ordered)) for f in figs]
            missing = [f.text for f, k in found if k is None]
            evidence = "; ".join(f"{f.text} = {k.path} ({k.value:,.6g})" for f, k in found if k is not None)
            if missing:
                evidence = f"No computed value for {', '.join(missing)}" + (
                    f". Matched: {evidence}" if evidence else ""
                )
            checks.append(
                VerificationCheck(
                    claim=f"[{where}] {sentence}",
                    status="unsupported" if missing else "supported",
                    evidence=evidence,
                    source=VERIFIER_SOURCE,
                )
            )
    return checks


# ---------------------------------------------------------------------------
# 2. Consistency with the tools
# ---------------------------------------------------------------------------


def _check(claim: str, ok: bool, evidence: str, bad: str = "contradicted") -> VerificationCheck:
    return VerificationCheck(claim=claim, status="supported" if ok else bad, evidence=evidence, source=VERIFIER_SOURCE)


def _close(a: float | None, b: float | None) -> bool:
    return a is not None and b is not None and abs(a - b) <= FIELD_TOL * max(1.0, abs(b))


def _weights_match(a: dict[str, float], b: dict[str, float]) -> bool:
    return all(_close(a.get(t, 0.0), b.get(t, 0.0)) for t in set(a) | set(b))


BUY_ACTIONS = {RecommendationAction.BUY, RecommendationAction.ADD}
SELL_ACTIONS = {RecommendationAction.SELL, RecommendationAction.TRIM}


def _security_checks(sec: SecurityRecommendation, state: FolioState) -> list[VerificationCheck]:
    trades = [t for t in (state.proposal.trades if state.proposal else []) if t.ticker.upper() == sec.ticker.upper()]
    out = [
        _check(
            f"{sec.ticker}: sizing panel is for {sec.sizing.ticker}",
            sec.sizing.ticker.upper() == sec.ticker.upper(),
            f"sizing.ticker = {sec.sizing.ticker}",
        )
    ]
    if sec.action in BUY_ACTIONS | SELL_ACTIONS:
        want = TradeAction.BUY if sec.action in BUY_ACTIONS else TradeAction.SELL
        matching = [t for t in trades if t.action == want]
        out.append(
            _check(
                f"{sec.ticker}: action '{sec.action.value}' matches a proposed {want.value}",
                bool(matching),
                ", ".join(f"{t.action.value} ${t.dollars:,.0f} in {t.account_id}" for t in trades) or "no trade",
            )
        )
        if matching and sec.account_id is not None:
            accounts = sorted({t.account_id for t in matching})
            out.append(
                _check(
                    f"{sec.ticker}: account {sec.account_id} matches the trade",
                    sec.account_id in accounts,
                    f"trade account(s): {', '.join(accounts)}",
                )
            )
    out.append(
        _check(
            f"{sec.ticker}: recommendation cites a source",
            bool(sec.sources or sec.sizing.sources),
            ", ".join(s.name for s in sec.sources + sec.sizing.sources) or "no sources",
            bad="unsupported",
        )
    )
    return out


def consistency_checks(rec: PortfolioRecommendation, state: FolioState) -> list[VerificationCheck]:
    checks: list[VerificationCheck] = []
    p = state.proposal
    if p is not None:
        checks.append(
            _check(
                "Target weights equal the optimizer's proposal",
                _weights_match(rec.target_weights, p.target_weights),
                f"proposal round {p.round}",
            )
        )
        checks.append(
            _check(
                f"Expected return {rec.expected_return:.2%} and volatility {rec.expected_volatility:.2%}",
                _close(rec.expected_return, p.expected_return)
                and _close(rec.expected_volatility, p.expected_volatility),
                f"optimizer: {p.expected_return:.2%} / {p.expected_volatility:.2%}",
            )
        )
    if state.risk_post is not None:
        loss = state.risk_post.stress_test.portfolio_loss_dollars
        checks.append(
            _check(
                f"Scenario loss ${rec.stress_loss_dollars:,.0f}",
                _close(rec.stress_loss_dollars, loss),
                f"risk review ({state.risk_post.stress_test.scenario}): ${loss:,.0f}",
            )
        )
    cc = state.constraint_check
    if cc is not None:
        mine = {s.constraint_id: s.met for s in rec.constraint_statuses}
        theirs = {s.constraint_id: s.met for s in cc.statuses}
        checks.append(
            _check(
                "Constraint statuses shown to the user equal the checker's",
                mine == theirs,
                f"{sum(theirs.values())}/{len(theirs)} met per the constraint checker",
            )
        )
        failed = [s.constraint_id for s in cc.statuses if not s.met]
        checks.append(
            _check(
                "The proposal respects every hard constraint",
                cc.passed,
                "deterministic checker passed" if cc.passed else f"not met: {', '.join(failed)}",
            )
        )
    checks.append(
        _check(
            "The fixed educational disclaimer is attached",
            rec.disclaimer == DEFAULT_DISCLAIMER,
            "disclaimer text is set by code, not by the Advisor",
        )
    )
    for sec in rec.securities:
        checks += _security_checks(sec, state)
    return checks


# ---------------------------------------------------------------------------
# 3. Views: capped and evidenced (spec §3.4.2 "view discipline")
# ---------------------------------------------------------------------------


def view_checks(state: FolioState) -> list[VerificationCheck]:
    caps = load_config("thresholds")["views"]
    views = [v for r in state.equity_reports for v in r.views]
    if state.vehicle_shortlist:
        views += state.vehicle_shortlist.views
    checks = []
    for v in views:
        within = abs(v.expected_return) <= caps["max_abs_expected_return"] + FIELD_TOL
        within &= v.confidence <= caps["max_confidence"] + FIELD_TOL
        checks.append(
            _check(
                f"View {v.id} ({'/'.join(v.long)}) is within the caps",
                within,
                f"return {v.expected_return:+.1%} (cap ±{caps['max_abs_expected_return']:.0%}), "
                f"confidence {v.confidence:.2f} (cap {caps['max_confidence']:.2f})",
            )
        )
        checks.append(
            _check(
                f"View {v.id} cites evidence",
                bool(v.sources),
                ", ".join(s.detail or s.name for s in v.sources) or "no sources",
                bad="unsupported",
            )
        )
    return checks


# ---------------------------------------------------------------------------
# Report and node
# ---------------------------------------------------------------------------


def verify(state: FolioState) -> VerificationReport:
    rec = state.recommendation
    if rec is None:
        return VerificationReport(
            passed=False,
            checks=[VerificationCheck(claim="A recommendation exists", status="unsupported", evidence="none produced")],
        )
    pool = evidence_pool(state)
    checks = grounding_checks(rec, pool) + consistency_checks(rec, state) + view_checks(state)
    return VerificationReport(passed=all(c.status == "supported" for c in checks), checks=checks)


def verifier_runs(state: FolioState) -> int:
    """How many times the verifier has run in this graph run (one summary finding per run in the activity feed).

    Used to cap the Advisor's regeneration loop without adding a counter to the shared state.
    """
    return sum(1 for f in state.activity if f.agent == AgentName.VERIFIER and f.title.startswith(RUN_TITLE))


def grounding_failed(report: VerificationReport | None) -> bool:
    """True if a narrative figure was unsupported: the only kind of failure that rewriting the text can fix."""
    return report is not None and any(c.status != "supported" and c.claim.startswith("[") for c in report.checks)


def verifier_node(state: FolioState) -> dict:
    """Graph node `verifier`. Writes: verification, activity."""
    report = verify(state)
    bad = [c for c in report.checks if c.status != "supported"]
    activity = [
        AgentFinding(
            agent=AgentName.VERIFIER,
            severity=Severity.INFO if report.passed else Severity.CRITICAL,
            title=f"{RUN_TITLE}{len(report.checks) - len(bad)}/{len(report.checks)} claims and checks"
            + ("" if report.passed else "; the recommendation is blocked"),
            sources=[VERIFIER_SOURCE],
        )
    ]
    activity += [
        AgentFinding(
            agent=AgentName.VERIFIER,
            severity=Severity.CRITICAL,
            title=f"{c.status.capitalize()}: {c.claim[:120]}",
            detail=c.evidence,
            sources=[VERIFIER_SOURCE],
        )
        for c in bad
    ]
    return {"verification": report, "activity": activity}
