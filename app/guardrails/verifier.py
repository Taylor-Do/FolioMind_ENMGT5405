"""Fact-checking verifier: every number in the Advisor's explanation must trace to state or a Source.

Owner: Taylor Do (real version merges Nov 20).
"""

from __future__ import annotations

from app.schemas import AgentFinding, AgentName, FolioState, VerificationCheck, VerificationReport


def verify(state: FolioState) -> VerificationReport:
    """PLACEHOLDER: one 'supported' check per security recommendation."""
    rec = state.recommendation
    if rec is None:
        return VerificationReport(passed=False, checks=[])
    checks = [
        VerificationCheck(
            claim=s.sizing.explanation,
            status="supported",
            evidence="Placeholder: not actually checked",
        )
        for s in rec.securities
    ]
    return VerificationReport(passed=all(c.status == "supported" for c in checks), checks=checks)


def verifier_node(state: FolioState) -> dict:
    """Graph node `verifier`. Writes: verification, activity."""
    report = verify(state)
    return {
        "verification": report,
        "activity": [
            AgentFinding(
                agent=AgentName.VERIFIER,
                title=f"Verified {len(report.checks)} claim(s) (placeholder)",
            )
        ],
    }
