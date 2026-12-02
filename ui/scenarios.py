"""Validated what-if inputs. Original personas and completed results stay unchanged."""

from __future__ import annotations

import hashlib

from app.schemas import ConstraintKind, FolioState, Persona


def fingerprint(persona: Persona) -> str:
    return hashlib.sha256(persona.model_dump_json().encode()).hexdigest()


def effective_limits(persona: Persona) -> tuple[float, float]:
    """Respect stricter approved constraints when initializing the scenario controls."""
    months = [persona.profile.emergency_fund_months]
    drawdowns = [persona.profile.max_drawdown_tolerance]
    for constraint in persona.constraints:
        if constraint.value is None:
            continue
        if constraint.kind == ConstraintKind.EMERGENCY_FUND:
            months.append(constraint.value)
        elif constraint.kind == ConstraintKind.MAX_DRAWDOWN:
            drawdowns.append(constraint.value)
    return max(months), min(drawdowns)


def scenario(
    persona: Persona,
    *,
    monthly_savings: float,
    monthly_expenses: float,
    emergency_months: float,
    drawdown_tolerance: float,
) -> Persona:
    """Change profile and matching constraints together; validate rather than model_copy overrides."""
    data = persona.model_dump(mode="json")
    data["profile"].update(
        monthly_savings=monthly_savings,
        monthly_expenses=monthly_expenses,
        emergency_fund_months=emergency_months,
        max_drawdown_tolerance=drawdown_tolerance,
    )
    for constraint in data["constraints"]:
        if constraint["kind"] == ConstraintKind.EMERGENCY_FUND:
            constraint["value"] = emergency_months
            constraint["description"] = f"What-if: keep {emergency_months:g} months of expenses in cash"
        elif constraint["kind"] == ConstraintKind.MAX_DRAWDOWN:
            constraint["value"] = drawdown_tolerance
            constraint["description"] = f"What-if: maximum drawdown {drawdown_tolerance:.1%}"
    return Persona.model_validate(data)


def comparison_rows(before: FolioState, after: FolioState) -> list[dict]:
    """Keep unavailable measurements null instead of displaying a misleading zero."""

    def values(state):
        cf, rec, proposal = state.cashflow, state.recommendation, state.proposal
        return {
            "Investable now ($)": cf.investable_now if cf else None,
            "Monthly surplus ($)": cf.monthly_surplus if cf else None,
            "Emergency fund gap ($)": cf.emergency_fund_gap if cf else None,
            "Expected annual return": rec.expected_return if rec else None,
            "Expected annual volatility": rec.expected_volatility if rec else None,
            "Scenario loss ($)": rec.stress_loss_dollars if rec else None,
            "Turnover": proposal.turnover if proposal else None,
            "Estimated tax ($)": proposal.total_tax_cost if proposal else None,
        }

    original, changed = values(before), values(after)
    return [
        {
            "Metric": name,
            "Original": value,
            "What-if": changed[name],
            "Change": changed[name] - value if value is not None and changed[name] is not None else None,
        }
        for name, value in original.items()
    ]
