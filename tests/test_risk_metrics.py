"""Risk metrics checked against hand-computed values (statistics module, not numpy, for the expectations)."""

import math
import statistics

import numpy as np
import pandas as pd
import pytest

from app.tools.risk_metrics import (
    annual_volatility,
    beta,
    correlation_shifts,
    covariance_matrix,
    historical_cvar,
    historical_var,
    history_start_covers,
    lookback_window,
    max_drawdown,
    max_drawdown_from_prices,
    portfolio_returns,
    prices_frame,
    returns_frame,
    risk_summary,
    sharpe_ratio,
    sortino_ratio,
    stress_test,
)

TEN_DAYS = [-0.05, -0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04]


def test_returns_frame_keeps_only_shared_dates_in_order():
    frame = returns_frame(
        {
            "A": [{"date": "2024-01-03", "return": 0.01}, {"date": "2024-01-02", "return": 0.02}],
            "B": [{"date": "2024-01-03", "return": -0.01}, {"date": "2024-01-04", "return": 0.03}],
        }
    )
    assert list(frame.columns) == ["A", "B"]
    assert [d.date().isoformat() for d in frame.index] == ["2024-01-03"]
    assert frame.loc["2024-01-03", "A"] == pytest.approx(0.01)


def test_prices_frame_keeps_each_history():
    frame = prices_frame({"A": [{"Date": "2024-01-02", "Close": 10.0}], "B": [{"Date": "2024-01-03", "Close": 20.0}]})
    assert len(frame) == 2
    assert math.isnan(frame.loc["2024-01-02", "B"])


def test_annual_volatility_matches_sample_stdev():
    r = [0.01, -0.01, 0.02, -0.02]
    assert annual_volatility(r) == pytest.approx(statistics.stdev(r) * math.sqrt(252))


def test_var_and_cvar_use_linear_quantile():
    # 5th percentile of 10 values: position 0.45 between -0.05 and -0.04 -> -0.0455
    assert historical_var(TEN_DAYS, 0.95) == pytest.approx(0.0455)
    assert historical_cvar(TEN_DAYS, 0.95) == pytest.approx(0.05)  # only -0.05 is at or below the cutoff
    assert historical_cvar(TEN_DAYS, 0.95) >= historical_var(TEN_DAYS, 0.95)


def test_var_is_zero_when_there_are_no_losses():
    assert historical_var([0.01, 0.02, 0.03]) == 0.0
    assert historical_cvar([0.01, 0.02, 0.03]) == 0.0


def test_max_drawdown_from_returns():
    # wealth 1.10 -> 0.88 -> 0.924: worst fall is 0.88 / 1.10 - 1 = -20%
    assert max_drawdown([0.10, -0.20, 0.05]) == pytest.approx(0.20)
    assert max_drawdown([-0.10, 0.05]) == pytest.approx(0.10)  # a first-day loss counts
    assert max_drawdown([0.01, 0.02]) == 0.0


def test_max_drawdown_from_prices():
    assert max_drawdown_from_prices([100, 120, 90, 130, 117]) == pytest.approx(0.25)


def test_beta_of_a_levered_copy_is_two():
    bench = [0.01, -0.02, 0.03, 0.0, 0.015]
    assert beta([2 * b for b in bench], bench) == pytest.approx(2.0)


def test_beta_aligns_series_on_dates():
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    bench = pd.Series([0.01, -0.02, 0.03, 0.01], index=dates)
    stock = pd.Series([-0.04, 0.06, 0.02], index=dates[1:])  # = 2 x bench on the shared dates
    assert beta(stock, bench) == pytest.approx(2.0)


def test_beta_none_when_benchmark_is_flat():
    assert beta([0.01, 0.02, 0.03], [0.0, 0.0, 0.0]) is None


def test_sharpe_matches_hand_calculation():
    r = [0.01, -0.005, 0.02, 0.0]
    expected = statistics.mean(r) / statistics.stdev(r) * math.sqrt(252)
    assert sharpe_ratio(r) == pytest.approx(expected)


def test_sharpe_subtracts_daily_risk_free_rate():
    r = [0.01, -0.005, 0.02, 0.0]
    rf_daily = 1.05 ** (1 / 252) - 1
    excess = [x - rf_daily for x in r]
    expected = statistics.mean(excess) / statistics.stdev(excess) * math.sqrt(252)
    assert sharpe_ratio(r, 0.05) == pytest.approx(expected)


def test_sharpe_none_for_constant_returns():
    assert sharpe_ratio([0.01, 0.01, 0.01]) is None


def test_sortino_counts_only_downside():
    r = [0.02, -0.01, 0.03, -0.02]
    downside = math.sqrt(sum(min(x, 0) ** 2 for x in r) / len(r))
    assert sortino_ratio(r) == pytest.approx(statistics.mean(r) / downside * math.sqrt(252))
    assert sortino_ratio([0.01, 0.02]) is None  # no downside days


def test_too_few_returns_raise():
    with pytest.raises(ValueError):
        annual_volatility([0.01])


def test_covariance_is_annualized_sample_covariance():
    a, b = [0.01, -0.02, 0.03, 0.0], [0.02, -0.01, 0.01, 0.01]
    cov = covariance_matrix(pd.DataFrame({"A": a, "B": b}))
    assert cov.loc["A", "B"] == pytest.approx(statistics.covariance(a, b) * 252)
    assert cov.loc["A", "A"] == pytest.approx(statistics.variance(a) * 252)


def test_portfolio_returns_cash_earns_zero():
    frame = pd.DataFrame({"A": [0.02, -0.04], "B": [0.01, 0.01]})
    port = portfolio_returns(frame, {"A": 0.5, "CASH": 0.5})
    assert list(port) == pytest.approx([0.01, -0.02])


def test_portfolio_returns_refuses_missing_ticker():
    with pytest.raises(KeyError, match="NVDA"):
        portfolio_returns(pd.DataFrame({"A": [0.01, 0.02]}), {"A": 0.5, "NVDA": 0.5})


def _stress_prices() -> pd.DataFrame:
    dates = pd.to_datetime(["2021-12-31", "2022-01-03", "2022-06-01", "2022-10-12", "2022-10-14"])
    return pd.DataFrame(
        {
            "A": [101, 100, 90, 75, 76],  # -25% over the window
            "B": [99, 100, 105, 110, 111],  # +10%: a negative loss
            "C": [np.nan, np.nan, 50, 40, 41],  # starts in June: not covered
        },
        index=dates,
    )


def test_stress_test_replays_2022_on_current_weights():
    result, missing = stress_test(_stress_prices(), {"A": 0.5, "B": 0.3, "C": 0.1, "CASH": 0.1}, 10_000)
    assert result.scenario == "2022"
    assert result.per_ticker_loss == {"A": pytest.approx(0.25), "B": pytest.approx(-0.10)}
    assert result.portfolio_loss == pytest.approx(0.5 * 0.25 + 0.3 * -0.10)  # 9.5%
    assert result.portfolio_loss_dollars == pytest.approx(950.0)
    assert missing == ["C"]


def test_stress_test_floors_portfolio_gain_at_zero():
    result, _ = stress_test(_stress_prices(), {"B": 1.0}, 5_000)
    assert result.portfolio_loss == 0.0
    assert result.per_ticker_loss["B"] == pytest.approx(-0.10)


def test_stress_test_reports_tickers_without_prices():
    _, missing = stress_test(_stress_prices(), {"A": 0.5, "ZZZZ": 0.5}, 1_000)
    assert missing == ["ZZZZ"]


def test_history_start_covers():
    assert history_start_covers("2019-06-03", "2020")
    assert not history_start_covers("2021-03-01", "2020")
    assert history_start_covers("2021-03-01", "2022")


def test_correlation_shift_flags_pairs_that_moved_together_in_2022():
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2019-01-01", "2023-12-29")
    a = rng.normal(0, 0.01, len(dates))
    b = rng.normal(0, 0.01, len(dates))
    c = rng.normal(0, 0.01, len(dates))
    in_2022 = (dates >= "2022-01-03") & (dates <= "2022-10-12")
    b[in_2022] = a[in_2022]  # A and B are unrelated except during the stress window
    frame = pd.DataFrame({"A": a, "B": b, "C": c}, index=dates)
    shifts = correlation_shifts(frame, min_increase=0.3)
    assert [(s.ticker_a, s.ticker_b) for s in shifts] == [("A", "B")]
    assert shifts[0].stress_period == pytest.approx(1.0)
    assert shifts[0].full_period < 0.5


def test_risk_summary_bundles_metrics_with_labels():
    dates = pd.bdate_range("2024-01-01", periods=10)
    frame = pd.DataFrame({"A": TEN_DAYS, "B": [0.0] * 10}, index=dates)
    bench = pd.Series(TEN_DAYS, index=dates)
    summary = risk_summary(frame, {"A": 1.0}, benchmark_returns=bench)
    assert summary["var_95"] == pytest.approx(0.0455)
    assert summary["beta"] == pytest.approx(1.0)
    assert summary["risk_free_is_assumed"] is True
    assert summary["risk_free_rate"] == 0.0
    assert summary["observations"] == 10
    assert summary["start"] == "2024-01-01"
    assert risk_summary(frame, {"A": 1.0}, risk_free_annual=0.04)["risk_free_is_assumed"] is False


def test_lookback_window_is_five_years_with_exclusive_end():
    from datetime import date

    assert lookback_window(date(2026, 11, 12)) == ("2021-11-12", "2026-11-13")
    assert lookback_window(date(2024, 2, 29), years=1) == ("2023-02-28", "2024-03-01")
