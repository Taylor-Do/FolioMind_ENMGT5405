"""Cash-flow engine checked against hand-computed values."""

from datetime import date

import pytest

from app.engines.cashflow import analyze_cashflow, cashflow_node, compute_cashflow, months_until
from app.fixtures import load_persona
from app.schemas import Account, AccountType, Constraint, ConstraintKind, FolioState, PlannedPurchase, Severity

AS_OF = date(2026, 11, 11)


def state_for(persona_id: str) -> FolioState:
    return FolioState.from_persona(load_persona(persona_id))


def simple_state(**profile_overrides) -> FolioState:
    """One savings account ($30k) and one taxable account ($5k cash); $4k/month expenses."""
    base = state_for("new_grad")
    profile = base.profile.model_copy(
        update={"monthly_expenses": 4000, "monthly_savings": 2000, "emergency_fund_months": 6, "planned_purchases": []}
        | profile_overrides
    )
    accounts = [
        Account(id="cash-1", name="Savings", type=AccountType.CASH, cash_balance=30000),
        Account(id="taxable-1", name="Brokerage", type=AccountType.TAXABLE, cash_balance=5000),
    ]
    return base.model_copy(update={"profile": profile, "accounts": accounts, "constraints": []})


@pytest.mark.parametrize(
    "target, expected",
    [
        (date(2027, 6, 1), 6),  # day 1 < day 11, so not a full 7th month
        (date(2027, 6, 11), 7),
        (date(2028, 9, 1), 21),
        (date(2026, 11, 20), 1),  # less than a month away still counts as 1
        (date(2025, 1, 1), 1),  # past due
    ],
)
def test_months_until(target, expected):
    assert months_until(target, AS_OF) == expected


def test_new_grad_has_emergency_gap():
    s = compute_cashflow(state_for("new_grad"), AS_OF)
    assert s.emergency_fund_target == 19200  # 6 x 3,200
    assert s.emergency_fund_current == 16500  # 14,000 savings + 2,500 brokerage cash
    assert s.emergency_fund_gap == 2700
    assert s.reserved_for_purchases == 4000
    assert s.investable_now == 0  # every liquid dollar goes to the reserve
    # 1,200 - 2,700/12 - 4,000/6
    assert s.monthly_surplus == pytest.approx(1200 - 225 - 666.67, abs=0.01)


def test_mid_career_partially_funds_house():
    d = analyze_cashflow(state_for("mid_career"), AS_OF)
    s = d.summary
    assert s.emergency_fund_target == 36000
    assert s.emergency_fund_gap == 0
    assert s.reserved_for_purchases == 80000
    (house,) = d.near_term
    assert house.months_away == 21
    assert house.funded == 44000  # 80,000 liquid - 36,000 reserve
    assert house.shortfall == 36000
    assert s.investable_now == 2000  # only the IRA cash
    assert s.monthly_surplus == pytest.approx(3000 - 36000 / 21, abs=0.01)


def test_excess_cash_is_investable():
    s = compute_cashflow(simple_state(), AS_OF)
    assert s.emergency_fund_target == 24000
    assert s.investable_now == 11000  # 35,000 liquid - 24,000
    assert s.monthly_surplus == 2000


def test_purchase_beyond_horizon_is_not_reserved():
    pp = PlannedPurchase(name="Car", amount=20000, target_date=date(2029, 6, 1))
    d = analyze_cashflow(simple_state(planned_purchases=[pp]), AS_OF)
    assert d.summary.reserved_for_purchases == 0
    assert d.long_term == [pp]
    assert d.summary.investable_now == 11000


def test_purchases_funded_soonest_first():
    soon = PlannedPurchase(name="Trip", amount=8000, target_date=date(2027, 3, 1))
    later = PlannedPurchase(name="Car", amount=8000, target_date=date(2028, 3, 1))
    d = analyze_cashflow(simple_state(planned_purchases=[later, soon]), AS_OF)
    trip, car = d.near_term
    assert (trip.purchase.name, trip.funded) == ("Trip", 8000)
    assert (car.purchase.name, car.funded) == ("Car", 3000)  # 11,000 - 8,000
    assert d.summary.investable_now == 0


def test_stricter_constraint_overrides_profile_months():
    st = simple_state()
    ef = Constraint(id="ef", kind=ConstraintKind.EMERGENCY_FUND, hard=True, value=8, description="8 months")
    st = st.model_copy(update={"constraints": [ef]})
    assert compute_cashflow(st, AS_OF).emergency_fund_target == 32000


def test_retirement_cash_not_counted_toward_emergency_fund():
    st = simple_state()
    ira = Account(id="ira-1", name="IRA", type=AccountType.ROTH_IRA, cash_balance=7000)
    st = st.model_copy(update={"accounts": [*st.accounts, ira]})
    s = compute_cashflow(st, AS_OF)
    assert s.emergency_fund_current == 35000
    assert s.investable_now == 18000  # 11,000 excess + 7,000 IRA cash


def test_negative_surplus_when_goals_exceed_savings():
    pp = PlannedPurchase(name="Wedding", amount=40000, target_date=date(2027, 5, 11))  # 6 months away
    s = compute_cashflow(simple_state(planned_purchases=[pp]), AS_OF)
    # 29,000 unfunded / 6 months = 4,833/month vs 2,000 saved
    assert s.monthly_surplus == pytest.approx(2000 - 29000 / 6, abs=0.01)
    assert any("more than current savings" in n for n in s.notes)


def test_node_output_and_warnings(persona):
    update = cashflow_node(FolioState.from_persona(persona))
    assert set(update) == {"cashflow", "activity"}
    assert all(not src.is_placeholder for src in update["cashflow"].sources)
    if update["cashflow"].emergency_fund_gap > 0:
        assert any(f.severity == Severity.WARNING for f in update["activity"])
