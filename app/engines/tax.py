"""Tax engine. Owner: Anastasia Patrikiadou.

Simplified U.S. federal rules plus a flat state rate, for estimates only (design spec §3.5.4). Not tax advice.

What it does, all in plain code:

1. Rates. Taxable income ~= annual income - standard deduction. Short-term gains pay the marginal ordinary
   rate, long-term gains the LTCG rate; both add the 3.8% NIIT above its threshold and a flat state rate.
   Tables live in config/tax_rates.yaml.
2. Holding period. A lot is long-term once it has been held more than one year.
3. Selling. Only taxable accounts owe tax. Within a position, lots are sold cheapest-tax-per-dollar first
   (losses, then low-gain long-term lots, ...). With equal rates this is the same as highest-cost-first.
   Short- and long-term results are netted against each other the way Schedule D does it.
4. Sell cost theta. Tax per dollar sold, for the optimizer. `sell_cost_curve` returns the per-lot steps in
   increasing order, so the cost of selling is convex and piecewise linear; `sell_cost_per_dollar` is the
   average over the whole position.
5. Warnings. Short-term lots with a gain that turn long-term soon ("wait N days to save $X"), and
   tax-loss harvesting candidates with a similar-but-not-identical replacement and a wash-sale check.

Not modeled: AMT, the $3,000 loss deduction and carryforwards, state-specific rules beyond one rate,
qualified-dividend timing, specific-lot elections other than the ordering above.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

from app.config import load_config
from app.schemas import Account, AccountType, FilingStatus, Source, TaxLot, UserProfile

ENGINE_SOURCE = Source(name="tax_engine", detail="Simplified 2026 U.S. federal + flat state rates; estimates only")

TAXABLE_ACCOUNT_TYPES = {AccountType.TAXABLE}


# ---------------------------------------------------------------------------
# Rates
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaxRates:
    """Combined marginal rates (federal + NIIT + state) applied to realized gains."""

    ordinary: float
    long_term_federal: float
    niit: float
    state: float
    taxable_income: float

    @property
    def short_term(self) -> float:
        return self.ordinary + self.niit + self.state

    @property
    def long_term(self) -> float:
        return self.long_term_federal + self.niit + self.state

    def rate(self, long_term: bool) -> float:
        return self.long_term if long_term else self.short_term


def _bracket_rate(brackets: list[dict], income: float) -> float:
    rate = 0.0
    for b in sorted(brackets, key=lambda b: b["over"]):
        if income > b["over"] or b["over"] == 0:
            rate = float(b["rate"])
    return rate


def tax_rates(profile: UserProfile) -> TaxRates:
    cfg = load_config("tax_rates")
    status = profile.filing_status.value
    taxable_income = max(0.0, profile.annual_income - float(cfg["standard_deduction"][status]))

    niit_cfg = cfg["net_investment_income_tax"]
    key = "threshold_married_joint" if profile.filing_status == FilingStatus.MARRIED_JOINT else "threshold_single"
    niit = float(niit_cfg["rate"]) if profile.annual_income > float(niit_cfg[key]) else 0.0

    states = cfg["state_flat_rate_estimates"]
    state = float(states.get(profile.state.upper(), states["default"]))

    return TaxRates(
        ordinary=_bracket_rate(cfg["ordinary_income"][status], taxable_income),
        long_term_federal=_bracket_rate(cfg["long_term_capital_gains"][status], taxable_income),
        niit=niit,
        state=state,
        taxable_income=taxable_income,
    )


def _settings() -> dict:
    cfg = load_config("thresholds").get("tax", {})
    return {
        "harvest_min_loss": float(cfg.get("harvest_min_loss", 500)),
        "long_term_wait_days": int(cfg.get("long_term_wait_days", 60)),
        "wash_sale_days": int(cfg.get("wash_sale_days", 30)),
    }


# ---------------------------------------------------------------------------
# Holding period and unrealized gains
# ---------------------------------------------------------------------------


def long_term_date(lot: TaxLot) -> date:
    """First sale date that counts as long-term: the day after the one-year anniversary."""
    acq = lot.acquired
    try:
        anniversary = acq.replace(year=acq.year + 1)
    except ValueError:  # bought on Feb 29
        anniversary = date(acq.year + 1, 3, 1) - timedelta(days=1)
    return anniversary + timedelta(days=1)


def is_long_term(lot: TaxLot, as_of: date) -> bool:
    return as_of >= long_term_date(lot)


def is_taxable(account: Account) -> bool:
    return account.type in TAXABLE_ACCOUNT_TYPES


@dataclass
class LotGain:
    account_id: str
    lot: TaxLot
    price: float
    long_term: bool

    @property
    def value(self) -> float:
        return self.lot.shares * self.price

    @property
    def gain(self) -> float:
        return self.value - self.lot.cost_basis


def lot_gains(accounts: list[Account], prices: dict[str, float], as_of: date) -> list[LotGain]:
    """Unrealized gain on every lot that has a price. Lots without a price are skipped."""
    return [
        LotGain(account_id=a.id, lot=lot, price=prices[lot.ticker], long_term=is_long_term(lot, as_of))
        for a in accounts
        for lot in a.lots
        if lot.ticker in prices
    ]


@dataclass
class GainsSummary:
    account_id: str
    taxable: bool
    short_term: float = 0.0
    long_term: float = 0.0


def unrealized_gains(accounts: list[Account], prices: dict[str, float], as_of: date) -> list[GainsSummary]:
    """Short- and long-term unrealized gains per account, for the Accounts & Taxes panel."""
    out = {a.id: GainsSummary(account_id=a.id, taxable=is_taxable(a)) for a in accounts}
    for g in lot_gains(accounts, prices, as_of):
        s = out[g.account_id]
        if g.long_term:
            s.long_term += g.gain
        else:
            s.short_term += g.gain
    return list(out.values())


# ---------------------------------------------------------------------------
# Selling
# ---------------------------------------------------------------------------


def net_gains(short_term: float, long_term: float) -> tuple[float, float]:
    """Net short- against long-term results (Schedule D order). Net losses become zero (no deduction modeled)."""
    if short_term < 0 < long_term:
        long_term, short_term = max(0.0, long_term + short_term), 0.0
    elif long_term < 0 < short_term:
        short_term, long_term = max(0.0, short_term + long_term), 0.0
    return max(0.0, short_term), max(0.0, long_term)


def gains_tax(short_term: float, long_term: float, rates: TaxRates) -> float:
    st, lt = net_gains(short_term, long_term)
    return st * rates.short_term + lt * rates.long_term


def _tax_per_dollar(g: LotGain, rates: TaxRates) -> float:
    return (g.price - g.lot.cost_basis_per_share) / g.price * rates.rate(g.long_term) if g.price > 0 else 0.0


def _ordered_lots(account: Account, ticker: str, price: float, rates: TaxRates, as_of: date) -> list[LotGain]:
    gains = [
        LotGain(account_id=account.id, lot=lot, price=price, long_term=is_long_term(lot, as_of))
        for lot in account.lots
        if lot.ticker == ticker
    ]
    # Cheapest tax per dollar first; ties broken by highest cost, then oldest.
    return sorted(gains, key=lambda g: (_tax_per_dollar(g, rates), -g.lot.cost_basis_per_share, g.lot.acquired))


@dataclass
class LotSale:
    lot: TaxLot
    shares: float
    proceeds: float
    gain: float
    long_term: bool


@dataclass
class SalePlan:
    account_id: str
    ticker: str
    dollars: float
    taxable: bool
    lots: list[LotSale] = field(default_factory=list)
    short_term_gain: float = 0.0
    long_term_gain: float = 0.0
    est_tax: float = 0.0
    sources: list[Source] = field(default_factory=lambda: [ENGINE_SOURCE])


def plan_sale(account: Account, ticker: str, dollars: float, price: float, rates: TaxRates, as_of: date) -> SalePlan:
    """Which lots to sell to raise `dollars` of `ticker`, and the estimated tax. Raises if not enough is held."""
    if dollars < 0 or price <= 0:
        raise ValueError("dollars must be >= 0 and price > 0")
    ordered = _ordered_lots(account, ticker, price, rates, as_of)
    held = sum(g.value for g in ordered)
    if dollars > held * (1 + 1e-9) + 1e-6:
        raise ValueError(f"Cannot sell ${dollars:,.2f} of {ticker} in {account.id}: only ${held:,.2f} held")

    plan = SalePlan(account_id=account.id, ticker=ticker, dollars=dollars, taxable=is_taxable(account))
    remaining = min(dollars, held)
    for g in ordered:
        if remaining <= 1e-9:
            break
        proceeds = min(remaining, g.value)
        shares = proceeds / price
        gain = proceeds - shares * g.lot.cost_basis_per_share
        plan.lots.append(LotSale(lot=g.lot, shares=shares, proceeds=proceeds, gain=gain, long_term=g.long_term))
        if g.long_term:
            plan.long_term_gain += gain
        else:
            plan.short_term_gain += gain
        remaining -= proceeds

    if plan.taxable:
        plan.est_tax = round(gains_tax(plan.short_term_gain, plan.long_term_gain, rates), 2)
    return plan


@dataclass(frozen=True)
class CostSegment:
    dollars: float  # proceeds available at this rate
    tax_per_dollar: float  # negative for a loss (selling it saves tax, if gains exist to offset)


def sell_cost_curve(account: Account, ticker: str, price: float, rates: TaxRates, as_of: date) -> list[CostSegment]:
    """Tax-per-dollar steps for selling `ticker`, in increasing order (convex). Zero rate in tax-advantaged accounts."""
    ordered = _ordered_lots(account, ticker, price, rates, as_of)
    if not is_taxable(account):
        total = sum(g.value for g in ordered)
        return [CostSegment(dollars=total, tax_per_dollar=0.0)] if total > 0 else []
    return [CostSegment(dollars=g.value, tax_per_dollar=_tax_per_dollar(g, rates)) for g in ordered]


def sell_cost_per_dollar(account: Account, ticker: str, price: float, rates: TaxRates, as_of: date) -> float:
    """theta_i: estimated tax per dollar if the whole position were sold (0 outside taxable accounts)."""
    held = sum(lot.shares for lot in account.lots if lot.ticker == ticker) * price
    if held <= 0 or not is_taxable(account):
        return 0.0
    return plan_sale(account, ticker, held, price, rates, as_of).est_tax / held


# ---------------------------------------------------------------------------
# Warnings: waiting for long-term treatment, tax-loss harvesting, wash sales
# ---------------------------------------------------------------------------


@dataclass
class LongTermWait:
    account_id: str
    ticker: str
    lot: TaxLot
    long_term_on: date
    days_to_wait: int
    gain: float
    tax_saved: float

    @property
    def message(self) -> str:
        return (
            f"{self.ticker} lot bought {self.lot.acquired} turns long-term on {self.long_term_on}: "
            f"waiting {self.days_to_wait} days would save about ${self.tax_saved:,.0f} in tax."
        )


def long_term_waits(
    accounts: list[Account], prices: dict[str, float], rates: TaxRates, as_of: date, window_days: int | None = None
) -> list[LongTermWait]:
    """Short-term lots with a gain, in taxable accounts, that become long-term within `window_days`."""
    window = _settings()["long_term_wait_days"] if window_days is None else window_days
    out = []
    for a in accounts:
        if not is_taxable(a):
            continue
        for g in lot_gains([a], prices, as_of):
            if g.long_term or g.gain <= 0:
                continue
            lt_on = long_term_date(g.lot)
            days = (lt_on - as_of).days
            if days <= window:
                saved = g.gain * (rates.short_term - rates.long_term)
                out.append(LongTermWait(a.id, g.lot.ticker, g.lot, lt_on, days, g.gain, round(saved, 2)))
    return sorted(out, key=lambda w: w.days_to_wait)


def similar_tickers(ticker: str) -> list[str]:
    """Other instruments in the same curated asset class: candidates that are similar but not identical."""
    for ac in load_config("universe").get("asset_classes", {}).values():
        tickers = [i["ticker"] for i in ac.get("instruments", [])]
        if ticker in tickers:
            return [t for t in tickers if t != ticker]
    return []


def recent_purchases(accounts: list[Account], ticker: str, as_of: date, days: int | None = None) -> list[TaxLot]:
    """Lots of `ticker` bought within the wash-sale window before `as_of`, in ANY account (IRAs count too)."""
    window = _settings()["wash_sale_days"] if days is None else days
    return [
        lot
        for a in accounts
        for lot in a.lots
        if lot.ticker == ticker and timedelta(0) <= as_of - lot.acquired <= timedelta(days=window)
    ]


@dataclass
class HarvestCandidate:
    account_id: str
    ticker: str
    loss: float  # positive number: size of the unrealized loss
    short_term_loss: float
    long_term_loss: float
    est_tax_benefit: float  # if the loss offsets gains taxed at the matching rate
    replacements: list[str]
    recent_buys: list[TaxLot]
    sources: list[Source] = field(default_factory=lambda: [ENGINE_SOURCE])

    @property
    def wash_sale_warning(self) -> str:
        base = (
            f"Do not buy {self.ticker} (or anything substantially identical) in any account "
            f"within {_settings()['wash_sale_days']} days before or after selling it, or the loss is disallowed."
        )
        if self.recent_buys:
            dates = ", ".join(str(lot.acquired) for lot in self.recent_buys)
            base += f" {self.ticker} was bought on {dates}, which is inside that window."
        return base


def harvest_candidates(
    accounts: list[Account], prices: dict[str, float], rates: TaxRates, as_of: date, min_loss: float | None = None
) -> list[HarvestCandidate]:
    """Taxable positions with an unrealized loss of at least `min_loss`, largest loss first."""
    threshold = _settings()["harvest_min_loss"] if min_loss is None else min_loss
    out = []
    for a in accounts:
        if not is_taxable(a):
            continue
        gains = lot_gains([a], prices, as_of)
        for ticker in a.tickers:
            losing = [g for g in gains if g.lot.ticker == ticker and g.gain < 0]
            st = -sum(g.gain for g in losing if not g.long_term)
            lt = -sum(g.gain for g in losing if g.long_term)
            if st + lt < threshold:
                continue
            out.append(
                HarvestCandidate(
                    account_id=a.id,
                    ticker=ticker,
                    loss=round(st + lt, 2),
                    short_term_loss=round(st, 2),
                    long_term_loss=round(lt, 2),
                    est_tax_benefit=round(st * rates.short_term + lt * rates.long_term, 2),
                    replacements=similar_tickers(ticker),
                    recent_buys=recent_purchases(accounts, ticker, as_of),
                )
            )
    return sorted(out, key=lambda c: -c.loss)
