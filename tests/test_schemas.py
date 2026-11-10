import pytest
from pydantic import ValidationError

from app.fixtures import list_personas
from app.schemas import AgentName, Constraint, FolioState, View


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
