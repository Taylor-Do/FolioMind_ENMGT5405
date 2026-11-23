"""Suitability check against the user's profile. Owner: Max (Nov 12).

Compares how far a portfolio has historically fallen with how far the user said they could stand to see
it fall (`UserProfile.max_drawdown_tolerance`, tightened by any HARD `max_drawdown` constraint). Run on
the current holdings (to surface a mismatch) and on each proposal (a failure becomes a Risk-agent veto).

No LLM: the drawdown and stress-test numbers come from app/tools/risk_metrics.py.

Decisions worth knowing:
- Soft `max_drawdown` constraints are not used here; the optimizer may relax those with an explanation.
- A history too short to include the 2020 or 2022 declines is reported as an issue but does not fail the
  check on its own, because the check only judges what the data shows. The issue text says the real worst
  case may be larger.
- No data at all fails the check: suitability cannot be confirmed.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date

from app.schemas import Constraint, ConstraintKind, SuitabilityResult, UserProfile, Veto
from app.tools.risk_metrics import STRESS_WINDOWS, history_start_covers


def _user_drawdown_limits(constraints: Iterable[Constraint]) -> list[Constraint]:
    """Hard max-drawdown limits the user set. Limits the optimizer added after a Risk veto (source "risk") are
    excluded: they are Risk's own asks, not the user's tolerance. Counting them made the tolerance shrink every
    negotiation round (each veto asked for a tighter limit than the last one it had itself created)."""
    return [
        c
        for c in constraints
        if c.kind == ConstraintKind.MAX_DRAWDOWN and c.hard and c.value is not None and c.source != "risk"
    ]


def drawdown_tolerance(profile: UserProfile, constraints: Iterable[Constraint] = ()) -> float:
    """The tightest of the profile's stated tolerance and any hard max-drawdown limit the user set."""
    return min([profile.max_drawdown_tolerance, *(c.value for c in _user_drawdown_limits(constraints))])


def drawdown_constraint_ids(constraints: Iterable[Constraint]) -> list[str]:
    return [c.id for c in _user_drawdown_limits(constraints)]


def check_suitability(
    *,
    tolerance: float,
    max_drawdown: float | None,
    stress_loss: float | None = None,
    history_start: date | str | None = None,
    scenario: str = "2022",
    label: str = "This portfolio",
    windows: Iterable[str] = ("2020", "2022"),
) -> SuitabilityResult:
    """Pass if neither the historical max drawdown nor the stress-test loss exceeds `tolerance`.

    `history_start` is the first date of the price history the drawdown was measured on (the longest
    history all holdings share); it is used only to warn when a decline in `windows` is not in the data.
    The Risk agent passes only the stress scenario, because its 5-year lookback excludes 2020 by design.
    """
    issues: list[str] = []
    if max_drawdown is None and stress_loss is None:
        return SuitabilityResult(
            passed=False,
            issues=[f"{label} could not be checked: no price history was available."],
        )
    passed = True
    if max_drawdown is not None and max_drawdown > tolerance:
        passed = False
        issues.append(
            f"{label} historically fell {max_drawdown:.0%} at its worst; "
            f"you said you could tolerate about {tolerance:.0%}."
        )
    if stress_loss is not None and stress_loss > tolerance:
        passed = False
        start, end = STRESS_WINDOWS[scenario]
        issues.append(
            f"{label} would have lost {stress_loss:.0%} in the {scenario} decline ({start} to {end}); "
            f"you said you could tolerate about {tolerance:.0%}."
        )
    if history_start is not None:
        uncovered = [s for s in windows if not history_start_covers(history_start, s)]
        if uncovered:
            issues.append(
                f"Price history starts {date.fromisoformat(str(history_start)[:10]):%b %d, %Y}, so it does not "
                f"include the {' or '.join(uncovered)} decline; the real worst case may be larger."
            )
    return SuitabilityResult(passed=passed, issues=issues)


def _pct(value: float) -> str:
    """0.2 -> '20%', 0.129 -> '12.9%' (the optimizer parses the number before the % sign)."""
    return f"{value * 100:.1f}".rstrip("0").rstrip(".") + "%"


def suitability_veto(
    result: SuitabilityResult,
    tolerance: float,
    constraint_ids: Iterable[str] = (),
    target: float | None = None,
) -> Veto | None:
    """The structured veto the Risk agent sends back to the optimizer when a proposal fails.

    `target` is the drawdown limit to ask for. The optimizer measures drawdown with its own model, so asking
    again for the user's tolerance could leave the proposal unchanged; the Risk agent asks for a tighter limit,
    scaled by how far the proposal missed (see risk.py). Defaults to the tolerance itself.
    """
    if result.passed:
        return None
    limit = tolerance if target is None else target
    return Veto(
        kind="suitability",
        reason=" ".join(result.issues),
        constraint_ids=list(constraint_ids),
        required_changes=[f"Keep historical max drawdown and the 2022 stress loss at or below {_pct(limit)}"],
    )
