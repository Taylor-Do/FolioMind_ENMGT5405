"""Three-scenario DCF, reverse DCF, sensitivity grid and a rule-based view. Owner: Nishitha Bodipati (Merge #4).

Deterministic and offline. The Equity Analyst agent (Merge #8) may *propose* DCF assumptions, but
`validate_assumptions` rejects anything outside the company's own history (plus a small tolerance), so
the LLM cannot talk the model into an arbitrary fair value.

Model: free cash flow to the firm = revenue x FCF margin. Revenue grows at `growth` for five years,
then fades linearly to `terminal_growth` over five more years; a Gordon terminal value follows.
Equity value = enterprise value - net debt; per-share value = equity / diluted shares.
Discount rate = risk-free (10y Treasury, FRED DGS10) + beta x equity risk premium (CAPM).
Settings live in config/valuation.yaml (its own file, so it never conflicts with shared thresholds).

The reverse DCF answers the question the design doc cares most about: "what growth does today's price
already assume?" and compares it with how often the company actually grew that fast in the past.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass, field, replace
from datetime import date

from scipy.optimize import brentq

from app.config import load_config
from app.schemas import AgentName, DCFValuation, Source, View
from app.tools.filings import FinancialHistory, PiotroskiResult, cagr, growth_rates, rolling_cagr


class AssumptionOutOfRange(ValueError):
    """A proposed DCF input lies outside what the company's history supports."""


def _settings() -> dict:
    defaults = {
        "equity_risk_premium": 0.05,
        "default_risk_free": 0.04,
        "terminal_growth": {"bear": 0.02, "base": 0.025, "bull": 0.03},
        "assumption_tolerance": 0.03,
        "max_growth": 0.40,
        "max_terminal_growth": 0.04,
        "discount_rate_bounds": [0.05, 0.16],
        "history_years": 10,
        "view_horizon_years": 3,
    }
    return {**defaults, **load_config("valuation")}


def tool_source(detail: str) -> Source:
    return Source(name="valuation", detail=detail)


# ---------------------------------------------------------------------------
# DCF core
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DCFInputs:
    revenue: float  # last fiscal year
    growth: float  # annual revenue growth, years 1-5
    fcf_margin: float
    discount_rate: float
    terminal_growth: float
    net_debt: float  # debt - cash - short-term investments (negative = net cash)
    shares: float
    high_growth_years: int = 5
    fade_years: int = 5


def project_fcf(inputs: DCFInputs) -> list[float]:
    """Free cash flow for each projected year."""
    revenue, flows = inputs.revenue, []
    for year in range(1, inputs.high_growth_years + inputs.fade_years + 1):
        if year <= inputs.high_growth_years:
            g = inputs.growth
        else:
            step = (year - inputs.high_growth_years) / inputs.fade_years
            g = inputs.growth + (inputs.terminal_growth - inputs.growth) * step
        revenue *= 1 + g
        flows.append(revenue * inputs.fcf_margin)
    return flows


def dcf_value_per_share(inputs: DCFInputs) -> float:
    r, tg = inputs.discount_rate, inputs.terminal_growth
    if r <= tg:
        raise AssumptionOutOfRange("Discount rate must exceed terminal growth")
    flows = project_fcf(inputs)
    present = sum(f / (1 + r) ** t for t, f in enumerate(flows, start=1))
    terminal = flows[-1] * (1 + tg) / (r - tg) / (1 + r) ** len(flows)
    return (present + terminal - inputs.net_debt) / inputs.shares


# ---------------------------------------------------------------------------
# Historical ranges (what the assumptions are allowed to be)
# ---------------------------------------------------------------------------


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


@dataclass
class HistoricalRanges:
    years: list[date]
    annual_growth: list[float]
    rolling_5y_cagr: list[float]
    fcf_margins: list[float]
    growth_min: float
    growth_p20: float
    growth_median: float
    growth_p80: float
    growth_max: float
    cagr_5y: float | None
    margin_min: float
    margin_median: float
    margin_max: float


def historical_ranges(h: FinancialHistory, years: int | None = None) -> HistoricalRanges:
    """Revenue growth and FCF margin over the last `years` fiscal years (default from config)."""
    window = years or _settings()["history_years"]
    ends = h.fiscal_year_ends[-(window + 1) :]
    revenue = {e: v for e, v in h.series("revenue").items() if e in ends}
    growth = list(growth_rates(revenue).values())
    margins = []
    for e in ends[-5:]:
        fcf, rev = h.free_cash_flow(e), h.value("revenue", e)
        if fcf is not None and rev:
            margins.append(fcf / rev)
    if len(growth) < 3 or len(margins) < 3:
        raise ValueError("Need at least four fiscal years of revenue and three of free cash flow")
    rolling = rolling_cagr(h.series("revenue"), 5)
    start = h.prior(h.latest, 5)
    return HistoricalRanges(
        years=ends,
        annual_growth=growth,
        rolling_5y_cagr=rolling,
        fcf_margins=margins,
        growth_min=min(growth),
        growth_p20=_percentile(growth, 0.2),
        growth_median=statistics.median(growth),
        growth_p80=_percentile(growth, 0.8),
        growth_max=max(growth),
        cagr_5y=cagr(h.value("revenue", start), h.value("revenue", h.latest), 5) if start else None,
        margin_min=min(margins),
        margin_median=statistics.median(margins),
        margin_max=max(margins),
    )


def validate_assumptions(inputs: DCFInputs, ranges: HistoricalRanges) -> None:
    """Raise AssumptionOutOfRange with a reason the agent can read and correct."""
    s = _settings()
    tol = s["assumption_tolerance"]
    low_r, high_r = s["discount_rate_bounds"]
    problems = []
    if not ranges.growth_min - tol <= inputs.growth <= min(ranges.growth_max + tol, s["max_growth"]):
        problems.append(
            f"growth {inputs.growth:.1%} is outside the historical range "
            f"{ranges.growth_min:.1%} to {ranges.growth_max:.1%} (+/- {tol:.0%})"
        )
    if not ranges.margin_min - tol <= inputs.fcf_margin <= ranges.margin_max + tol:
        problems.append(
            f"FCF margin {inputs.fcf_margin:.1%} is outside the 5-year range "
            f"{ranges.margin_min:.1%} to {ranges.margin_max:.1%} (+/- {tol:.0%})"
        )
    if not low_r <= inputs.discount_rate <= high_r:
        problems.append(f"discount rate {inputs.discount_rate:.1%} is outside {low_r:.0%}-{high_r:.0%}")
    if inputs.terminal_growth > s["max_terminal_growth"] or inputs.terminal_growth >= inputs.discount_rate - 0.01:
        problems.append(
            f"terminal growth {inputs.terminal_growth:.1%} must be <= {s['max_terminal_growth']:.0%} "
            "and at least 1 point below the discount rate"
        )
    if inputs.shares <= 0 or inputs.revenue <= 0:
        problems.append("revenue and share count must be positive")
    if problems:
        raise AssumptionOutOfRange("; ".join(problems))


# ---------------------------------------------------------------------------
# Scenarios, reverse DCF, sensitivity
# ---------------------------------------------------------------------------


# Inputs outside these ranges are treated as bad data (assumed defaults, with a note), not used.
PLAUSIBLE_BETA = (-0.5, 3.5)
PLAUSIBLE_RISK_FREE = (-0.01, 0.20)


def _plausible(value, bounds: tuple[float, float]) -> bool:
    return isinstance(value, int | float) and math.isfinite(value) and bounds[0] <= value <= bounds[1]


def capm_discount_rate(beta: float | None, risk_free: float | None) -> tuple[float, list[str]]:
    s = _settings()
    notes = []
    if not _plausible(risk_free, PLAUSIBLE_RISK_FREE):
        reason = "FRED DGS10 unavailable" if risk_free is None else f"reported value {risk_free!r} implausible"
        risk_free = s["default_risk_free"]
        notes.append(f"risk-free rate assumed at {risk_free:.1%} ({reason})")
    if not _plausible(beta, PLAUSIBLE_BETA):
        notes.append("beta unavailable; assumed 1.0" if beta is None else f"beta {beta!r} implausible; assumed 1.0")
        beta = 1.0
    low, high = s["discount_rate_bounds"]
    rate = min(max(risk_free + beta * s["equity_risk_premium"], low), high)
    return rate, notes


def _clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


def default_scenarios(
    h: FinancialHistory, ranges: HistoricalRanges, *, discount_rate: float, shares: float
) -> dict[str, DCFInputs]:
    """Bear / base / bull inputs derived only from the company's own history.

    Raises ValueError (reported as "valuation unavailable") when an input is missing or when the company's
    typical free cash flow is not positive: a cash-flow DCF says nothing useful about a cash-burning business.
    """
    s = _settings()
    y = h.latest
    debt, liquid, revenue = h.debt_or_zero(y), h.liquid_assets(y), h.value("revenue", y)
    if revenue is None or revenue <= 0:
        raise ValueError("Latest fiscal year has no revenue")
    if debt is None or liquid is None:
        raise ValueError("Latest balance sheet is missing debt or cash")
    if ranges.margin_median <= 0:
        raise ValueError("Median free-cash-flow margin is not positive; a DCF is not meaningful")
    base_growth = ranges.cagr_5y if ranges.cagr_5y is not None else ranges.growth_median
    base_growth = _clamp(base_growth, ranges.growth_min, ranges.growth_max)
    tg = s["terminal_growth"]
    common = {"revenue": revenue, "net_debt": debt - liquid, "shares": shares}
    return {
        "bear": DCFInputs(
            growth=min(ranges.growth_p20, base_growth),
            fcf_margin=ranges.margin_min,
            discount_rate=discount_rate + 0.01,
            terminal_growth=tg["bear"],
            **common,
        ),
        "base": DCFInputs(
            growth=base_growth,
            fcf_margin=ranges.margin_median,
            discount_rate=discount_rate,
            terminal_growth=tg["base"],
            **common,
        ),
        "bull": DCFInputs(
            growth=max(ranges.growth_p80, base_growth),
            fcf_margin=ranges.margin_max,
            discount_rate=max(discount_rate - 0.005, tg["bull"] + 0.015),
            terminal_growth=tg["bull"],
            **common,
        ),
    }


def reverse_dcf_growth(price: float, inputs: DCFInputs, low: float = -0.30, high: float = 0.60) -> float | None:
    """Stage-1 revenue growth at which the DCF value equals `price` (other inputs held). None if out of range."""

    def gap(g: float) -> float:
        return dcf_value_per_share(replace(inputs, growth=g)) - price

    try:
        if gap(low) * gap(high) > 0:
            return None
        return brentq(gap, low, high, xtol=1e-6)
    except AssumptionOutOfRange:
        return None


def base_rate(implied_growth: float | None, rolling_5y_cagr: list[float]) -> float | None:
    """Share of the company's own past 5-year windows in which revenue grew at least `implied_growth`."""
    if implied_growth is None or not rolling_5y_cagr:
        return None
    return sum(1 for c in rolling_5y_cagr if c >= implied_growth) / len(rolling_5y_cagr)


def sensitivity_grid(
    inputs: DCFInputs, rate_steps=(-0.01, -0.005, 0.0, 0.005, 0.01), growth_steps=(-0.04, -0.02, 0.0, 0.02, 0.04)
) -> dict:
    """Per-share value across discount-rate x growth shifts (for a heatmap on the deep-dive card)."""
    rates = [inputs.discount_rate + d for d in rate_steps]
    growths = [inputs.growth + d for d in growth_steps]
    values = []
    for r in rates:
        row = []
        for g in growths:
            try:
                row.append(dcf_value_per_share(replace(inputs, discount_rate=r, growth=g)))
            except AssumptionOutOfRange:
                row.append(None)
        values.append(row)
    return {"discount_rates": rates, "growth_rates": growths, "values_per_share": values}


@dataclass
class ValuationResult:
    ticker: str
    current_price: float
    scenarios: dict[str, DCFInputs]
    values: dict[str, float]  # scenario -> value per share
    implied_growth: float | None
    implied_growth_base_rate: float | None  # how often the company actually achieved it (5y windows)
    historical: HistoricalRanges
    sensitivity: dict
    notes: list[str] = field(default_factory=list)

    @property
    def upside(self) -> dict[str, float]:
        return {k: v / self.current_price - 1 for k, v in self.values.items()}

    def headline(self) -> str:
        """Deterministic one-liner the agent can quote (every number here is computed, not generated)."""
        parts = [
            f"Fair value range ${self.values['bear']:,.0f}-${self.values['bull']:,.0f} "
            f"(base ${self.values['base']:,.0f}) vs price ${self.current_price:,.2f}."
        ]
        if self.implied_growth is not None:
            hist = self.historical.cagr_5y
            parts.append(
                f"The price implies {self.implied_growth:.1%} annual revenue growth for five years"
                + (f", versus {hist:.1%} over the last five." if hist is not None else ".")
            )
            if self.implied_growth_base_rate is not None:
                windows = len(self.historical.rolling_5y_cagr)
                hits = round(self.implied_growth_base_rate * windows)
                parts.append(f"The company grew that fast in {hits} of {windows} past five-year periods.")
        return " ".join(parts)

    def to_schema(self) -> DCFValuation:
        base = self.scenarios["base"]
        return DCFValuation(
            current_price=self.current_price,
            bear_value=round(self.values["bear"], 2),
            base_value=round(self.values["base"], 2),
            bull_value=round(self.values["bull"], 2),
            reverse_dcf_implied_growth=self.implied_growth,
            assumptions={
                "growth_bear": self.scenarios["bear"].growth,
                "growth_base": base.growth,
                "growth_bull": self.scenarios["bull"].growth,
                "fcf_margin_base": base.fcf_margin,
                "discount_rate": base.discount_rate,
                "terminal_growth": base.terminal_growth,
                "net_debt": base.net_debt,
                "shares": base.shares,
            }
            | ({"historical_cagr_5y": self.historical.cagr_5y} if self.historical.cagr_5y is not None else {})
            | (
                {"implied_growth_base_rate": self.implied_growth_base_rate}
                if self.implied_growth_base_rate is not None
                else {}
            ),
        )

    def as_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "current_price": self.current_price,
            "values": self.values,
            "upside": self.upside,
            "scenarios": {k: asdict(v) for k, v in self.scenarios.items()},
            "implied_growth": self.implied_growth,
            "implied_growth_base_rate": self.implied_growth_base_rate,
            "historical": {k: v for k, v in asdict(self.historical).items() if k != "years"},
            "sensitivity": self.sensitivity,
            "headline": self.headline(),
            "notes": self.notes,
        }


def value_company(
    h: FinancialHistory,
    ticker: str,
    *,
    price: float,
    beta: float | None = None,
    risk_free: float | None = None,
    shares: float | None = None,
    overrides: dict[str, DCFInputs] | None = None,
) -> ValuationResult:
    """Full valuation. `overrides` (e.g. LLM-proposed base inputs) are validated against history first.

    `price` and `beta` come from yfinance `profile`; `risk_free` is FRED DGS10 / 100.
    `shares` defaults to the latest diluted weighted-average share count from the 10-K.
    """
    if not isinstance(price, int | float) or not math.isfinite(price) or price <= 0:
        raise ValueError("price must be a positive finite number")
    ranges = historical_ranges(h)
    rate, notes = capm_discount_rate(beta, risk_free)
    share_count = shares or h.value("diluted_shares", h.latest)
    if not share_count:
        raise ValueError("No share count available")
    scenarios = default_scenarios(h, ranges, discount_rate=rate, shares=share_count)
    for name, proposed in (overrides or {}).items():
        if name not in scenarios:
            raise AssumptionOutOfRange(f"unknown scenario {name!r}; use bear, base or bull")
        fixed = scenarios[name]
        if (proposed.revenue, proposed.net_debt, proposed.shares) != (fixed.revenue, fixed.net_debt, fixed.shares) or (
            proposed.high_growth_years,
            proposed.fade_years,
        ) != (fixed.high_growth_years, fixed.fade_years):
            raise AssumptionOutOfRange(
                "only growth, fcf_margin, discount_rate and terminal_growth may be changed; "
                "revenue, net debt, shares and horizon come from the filings"
            )
        validate_assumptions(proposed, ranges)
        scenarios[name] = proposed
    values = {name: dcf_value_per_share(inputs) for name, inputs in scenarios.items()}
    if not values["bear"] <= values["base"] <= values["bull"]:
        raise AssumptionOutOfRange("scenario values must be ordered bear <= base <= bull")
    implied = reverse_dcf_growth(price, scenarios["base"])
    if implied is None:
        notes.append("Price is outside what -30% to +60% growth can justify under base margins")
    return ValuationResult(
        ticker=ticker.upper(),
        current_price=price,
        scenarios=scenarios,
        values=values,
        implied_growth=implied,
        implied_growth_base_rate=base_rate(implied, ranges.rolling_5y_cagr),
        historical=ranges,
        sensitivity=sensitivity_grid(scenarios["base"]),
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Rule-based view: the deterministic view the Equity Analyst starts from (and falls back to without an LLM)
# ---------------------------------------------------------------------------


def rule_based_view(
    valuation: ValuationResult,
    piotroski: PiotroskiResult | None = None,
    *,
    sources: list[Source] | None = None,
) -> View | None:
    """A deterministic Black-Litterman view from valuation + quality, capped by config `views`.

    Expected return (excess over the market, per the View schema): the base-case gap between fair value and
    price closes over `view_horizon_years`, annualized.
    Confidence starts at 0.2 and rises when the evidence agrees: all three scenarios on the same side of
    the price (+0.15), a strong (>= 7) or weak (<= 3) Piotroski score pointing the same way (+0.1),
    and the reverse DCF asking for growth the company has often achieved (+0.05) or rarely (-0.05).
    Returns None when the base case is within 5% of the price ("no view" is a valid answer).

    The Equity Analyst derives its View from this (the model may only adjust confidence), and it is the
    View used when no LLM is available. Note the design's ablation arm A ("rule-based pipeline") uses
    Black-Litterman with *no* views; this function is not that baseline.
    """
    caps = load_config("thresholds").get("views", {})
    horizon = _settings()["view_horizon_years"]
    base = valuation.values["base"]
    if not math.isfinite(base) or base <= 0:
        return None  # equity value wiped out by debt in the model: no meaningful return to state
    gap = base / valuation.current_price
    if abs(gap - 1) < 0.05:
        return None
    expected = gap ** (1 / horizon) - 1
    direction = 1 if expected > 0 else -1
    confidence = 0.2
    upsides = valuation.upside.values()
    if all(u > 0 for u in upsides) or all(u < 0 for u in upsides):
        confidence += 0.15
    if piotroski and piotroski.available_signals >= 7:
        if (piotroski.score >= 7 and direction > 0) or (piotroski.score <= 3 and direction < 0):
            confidence += 0.1
    rate = valuation.implied_growth_base_rate
    if rate is not None:
        confidence += 0.05 if (rate >= 0.5) == (direction > 0) else -0.05
    max_ret = caps.get("max_abs_expected_return", 0.15)
    max_conf = caps.get("max_confidence", 0.8)
    rationale = valuation.headline()
    if piotroski:
        rationale += f" Piotroski F {piotroski.score}/{piotroski.available_signals}."
    return View(
        id=f"rule-{valuation.ticker}-1",
        kind="absolute",
        long=[valuation.ticker],
        expected_return=_clamp(expected, -max_ret, max_ret),
        confidence=_clamp(round(confidence, 2), 0.05, max_conf),
        rationale=rationale,
        source_agent=AgentName.EQUITY_ANALYST,
        sources=(sources or []) + [tool_source(f"rule_based_view: base gap {gap - 1:+.1%} over {horizon}y")],
    )
