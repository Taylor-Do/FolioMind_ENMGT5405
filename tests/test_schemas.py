import pytest
from pydantic import ValidationError

from app.fixtures import list_personas
from app.schemas import (
    AgentName,
    Constraint,
    FolioState,
    LimitingFactor,
    PositionSizing,
    SizingLimit,
    StagingStep,
    View,
)


def test_at_least_two_personas():
    assert len(list_personas()) >= 2


def test_persona_builds_state(persona):
    state = FolioState.from_persona(persona)
    assert state.all_tickers
    assert state.activity == []


def test_constraint_requires_value():
    with pytest.raises(ValidationError):
        Constraint(id="x", kind="max_drawdown", hard=True, description="missing value")


def test_exclude_ticker_requires_ticker():
    with pytest.raises(ValidationError):
        Constraint(id="x", kind="exclude_ticker", hard=True, description="missing ticker")


def test_relative_view_needs_short_leg():
    with pytest.raises(ValidationError):
        View(
            id="v",
            kind="relative",
            long=["AAPL"],
            expected_return=0.02,
            confidence=0.5,
            rationale="r",
            source_agent=AgentName.EQUITY_ANALYST,
        )


def test_unknown_fields_rejected():
    with pytest.raises(ValidationError):
        Constraint(id="x", kind="custom", hard=False, description="d", typo_field=1)


SIZING_BASE = dict(
    ticker="NVDA",
    dollars=4500,
    weight=0.06,
    months_of_expenses=1.4,
    stress_loss_dollars=1600,
    limiting_factor="exposure_cap",
    explanation="1.4 months of expenses",
)


def test_position_sizing_old_payload_still_valid():
    s = PositionSizing(**SIZING_BASE)
    assert s.waterfall == [] and s.near_optimal_range is None and s.size_by_confidence == {}


def test_position_sizing_full_panel():
    s = PositionSizing(
        **SIZING_BASE,
        near_optimal_range=(3000, 5200),
        max_allowed_dollars=5200,
        waterfall=[
            SizingLimit(name="Investable cash", cap_dollars=14000, factor=LimitingFactor.INVESTABLE_CASH),
            SizingLimit(name="Look-through cap", cap_dollars=5200, factor="exposure_cap", binding=True),
        ],
        risk_contribution=0.11,
        size_by_confidence={"none": 2800, "current": 4500, "high": 5200},
        staging_plan=[StagingStep(month=1, dollars=1500)],
    )
    assert s.waterfall[-1].binding and s.near_optimal_range == (3000, 5200)
    with pytest.raises(ValidationError):
        PositionSizing(**SIZING_BASE, risk_contribution=1.5)
