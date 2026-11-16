"""Tax engine checked against hand-computed values.

Reference rates (single, $120k income, NY): taxable income 120,000 - 16,100 = 103,900
-> ordinary 22%, LTCG 15%, no NIIT, NY 6.85%. Short-term 28.85%, long-term 21.85%.
"""

from datetime import date

import pytest

from app.engines.tax import (
    gains_tax,
    harvest_candidates,
    is_long_term,
    long_term_date,
    long_term_waits,
    net_gains,
    plan_sale,
    recent_purchases,
    sell_cost_per_dollar,
    similar_tickers,
    tax_rates,
    unrealized_gains,
)
from app.fixtures import load_persona
from app.schemas import Account, AccountType, FilingStatus, TaxLot

AS_OF = date(2026, 11, 15)
PRICE = 200.0


def profile(**overrides):
    base = load_persona("mid_career").profile
    return base.model_copy(
        update={"annual_income": 120000, "filing_status": FilingStatus.SINGLE, "state": "NY"} | overrides
    )


RATES = tax_rates(profile())

# A: long-term gain, B: short-term small gain, C: short-term loss.
LOT_A = TaxLot(ticker="AAPL", shares=10, cost_basis_per_share=100, acquired=date(2024, 1, 1))
LOT_B = TaxLot(ticker="AAPL", shares=10, cost_basis_per_share=180, acquired=date(2026, 6, 1))
LOT_C = TaxLot(ticker="AAPL", shares=10, cost_basis_per_share=250, acquired=date(2026, 9, 1))


def account(type_=AccountType.TAXABLE, lots=(LOT_A, LOT_B, LOT_C), id_="taxable-1"):
    return Account(id=id_, name=id_, type=type_, lots=list(lots))


# --- rates -----------------------------------------------------------------


def test_reference_rates():
    assert RATES.taxable_income == pytest.approx(103900)
    assert RATES.ordinary == 0.22
    assert RATES.long_term_federal == 0.15
    assert RATES.niit == 0.0
    assert RATES.short_term == pytest.approx(0.2885)
    assert RATES.long_term == pytest.approx(0.2185)


def test_high_income_married_pays_niit():
    # 300,000 - 32,200 = 267,800 -> 24% ordinary, 15% LTCG; 300k > 250k NIIT threshold; CA 9.3%.
    r = tax_rates(profile(annual_income=300000, filing_status=FilingStatus.MARRIED_JOINT, state="CA"))
    assert (r.ordinary, r.long_term_federal, r.niit, r.state) == (0.24, 0.15, 0.038, 0.093)
    assert r.long_term == pytest.approx(0.281)


def test_low_income_zero_ltcg_and_unknown_state_uses_default():
    r = tax_rates(profile(annual_income=40000, state="TX"))  # 23,900 taxable
    assert (r.ordinary, r.long_term_federal, r.state) == (0.12, 0.0, 0.0)
    assert tax_rates(profile(state="ZZ")).state == 0.05


# --- holding period -------------------------------------------------------


def test_long_term_needs_more_than_one_year():
    lot = TaxLot(ticker="X", shares=1, cost_basis_per_share=1, acquired=date(2025, 11, 15))
    assert not is_long_term(lot, date(2026, 11, 15))
    assert is_long_term(lot, date(2026, 11, 16))


def test_leap_day_purchase():
    lot = TaxLot(ticker="X", shares=1, cost_basis_per_share=1, acquired=date(2024, 2, 29))
    assert long_term_date(lot) == date(2025, 3, 1)


# --- netting and selling ---------------------------------------------------


@pytest.mark.parametrize(
    "st, lt, expected",
    [(-100, 300, (0, 200)), (500, -200, (300, 0)), (-100, -50, (0, 0)), (100, 50, (100, 50))],
)
def test_net_gains(st, lt, expected):
    assert net_gains(st, lt) == expected


def test_gains_tax_uses_matching_rates():
    assert gains_tax(1000, 1000, RATES) == pytest.approx(288.5 + 218.5)


def test_sale_sells_loss_lot_first_and_owes_nothing():
    # C (2000 proceeds, -500 ST) then 5 shares of B (+100 ST): net -400 -> no tax.
    plan = plan_sale(account(), "AAPL", 3000, PRICE, RATES, AS_OF)
    assert [s.lot for s in plan.lots] == [LOT_C, LOT_B]
    assert plan.lots[1].shares == pytest.approx(5)
    assert plan.short_term_gain == pytest.approx(-400)
    assert plan.est_tax == 0


def test_sale_nets_short_term_loss_against_long_term_gain():
    # C -500, B +200 (ST net -300); 5 sh of A +500 LT -> 200 LT taxable * 21.85% = 43.70.
    plan = plan_sale(account(), "AAPL", 5000, PRICE, RATES, AS_OF)
    assert (plan.short_term_gain, plan.long_term_gain) == (pytest.approx(-300), pytest.approx(500))
    assert plan.est_tax == pytest.approx(43.70)


def test_sale_in_ira_is_tax_free():
    plan = plan_sale(account(AccountType.TRADITIONAL_IRA), "AAPL", 6000, PRICE, RATES, AS_OF)
    assert plan.est_tax == 0 and not plan.taxable
    assert plan.long_term_gain == pytest.approx(1000)  # gains still reported


def test_cannot_sell_more_than_held():
    with pytest.raises(ValueError):
        plan_sale(account(), "AAPL", 6001, PRICE, RATES, AS_OF)


def test_sell_cost_theta():
    # Whole position: ST -300, LT +1000 -> 700 * 21.85% = 152.95 over $6,000.
    assert sell_cost_per_dollar(account(), "AAPL", PRICE, RATES, AS_OF) == pytest.approx(152.95 / 6000)
    assert sell_cost_per_dollar(account(AccountType.ROTH_IRA), "AAPL", PRICE, RATES, AS_OF) == 0


def test_sale_order_is_highest_cost_first_even_when_another_lot_is_cheaper_in_tax():
    # Low income: ST 12%, LT 0%. Selling the LT lot would cost $0, but the spec says highest cost first,
    # so the $190 short-term lot goes: 10 sh x $10 gain x 12% = $12.00.
    low = tax_rates(profile(annual_income=40000, state="TX"))
    lt_lot = TaxLot(ticker="AAPL", shares=10, cost_basis_per_share=150, acquired=date(2024, 1, 1))
    st_lot = TaxLot(ticker="AAPL", shares=10, cost_basis_per_share=190, acquired=date(2026, 6, 1))
    plan = plan_sale(account(lots=[lt_lot, st_lot]), "AAPL", 2000, PRICE, low, AS_OF)
    assert [s.lot for s in plan.lots] == [st_lot]
    assert plan.est_tax == pytest.approx(12.00)


def test_unrealized_gains_by_account():
    [s] = unrealized_gains([account()], {"AAPL": PRICE}, AS_OF)
    assert (s.short_term, s.long_term, s.taxable) == (pytest.approx(-300), pytest.approx(1000), True)


# --- warnings -------------------------------------------------------------


def test_long_term_wait_warning():
    lot_d = TaxLot(ticker="AAPL", shares=10, cost_basis_per_share=150, acquired=date(2025, 12, 20))
    accts = [account(lots=[LOT_A, LOT_B, LOT_C, lot_d]), account(AccountType.ROTH_IRA, [lot_d], "roth-1")]
    [w] = long_term_waits(accts, {"AAPL": PRICE}, RATES, AS_OF)
    assert (w.account_id, w.long_term_on, w.days_to_wait) == ("taxable-1", date(2026, 12, 21), 36)
    assert w.tax_saved == pytest.approx(500 * 0.07)  # 28.85% - 21.85%
    assert "36 days" in w.message


def test_harvest_candidate_with_replacement_and_wash_sale():
    vti_taxable = TaxLot(ticker="VTI", shares=10, cost_basis_per_share=300, acquired=date(2026, 1, 10))
    vti_ira = TaxLot(ticker="VTI", shares=1, cost_basis_per_share=235, acquired=date(2026, 11, 1))
    accts = [account(lots=[vti_taxable]), account(AccountType.TRADITIONAL_IRA, [vti_ira], "ira-1")]
    [c] = harvest_candidates(accts, {"VTI": 240}, RATES, AS_OF)
    assert (c.ticker, c.loss, c.short_term_loss) == ("VTI", 600, 600)
    assert c.est_tax_benefit == pytest.approx(173.10)
    assert "ITOT" in c.replacements and "VTI" not in c.replacements
    assert c.recent_buys == [vti_ira]  # IRA purchases count for wash sales
    assert "2026-11-01" in c.wash_sale_warning
    assert harvest_candidates(accts, {"VTI": 240}, RATES, AS_OF, min_loss=1000) == []


def test_recent_purchases_window_and_unknown_ticker():
    old = TaxLot(ticker="VTI", shares=1, cost_basis_per_share=1, acquired=date(2026, 10, 15))  # 31 days
    assert recent_purchases([account(lots=[old])], "VTI", AS_OF) == []
    assert similar_tickers("NOT-A-TICKER") == []
