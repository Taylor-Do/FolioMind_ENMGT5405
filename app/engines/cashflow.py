"""Cash-flow engine. Owner: Anastasia Patrikiadou.

Answers "how much can I safely invest, and where?" (design spec §3.5.5) with plain arithmetic:

1. Emergency reserve target  R = m * monthly_expenses, where m is the larger of the profile's
   `emergency_fund_months` and any user `emergency_fund` constraint.
2. Planned purchases due within the liquidity horizon (default 24 months) are reserved in cash.
   Later purchases are left to the optimizer (they are long enough away to invest for).
3. Liquid cash (cash accounts + taxable brokerage cash) fills the reserve first, then the
   purchase bucket. Whatever is left, plus cash already inside retirement accounts (which can't
   serve as an emergency fund without penalties), is investable now.
4. Monthly surplus = monthly savings - money needed each month to close any reserve gap
   (spread over `emergency_fund_refill_months`) and any unfunded purchase (spread until its date).
   It can be negative: that means the goals don't fit the current savings rate.

No LLM is involved. Every number is traceable to the profile and account balances.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from app.config import load_config
from app.schemas import (
    AccountType,
    AgentFinding,
    AgentName,
    CashFlowSummary,
    ConstraintKind,
    FolioState,
    PlannedPurchase,
    Severity,
    Source,
)

ENGINE_SOURCE = Source(name="cashflow_engine", detail="User profile, planned purchases and account cash balances")

# Accounts whose cash can be withdrawn without tax or penalty (count toward the emergency fund).
LIQUID_ACCOUNT_TYPES = {AccountType.CASH, AccountType.TAXABLE}


def _settings() -> tuple[int, int]:
    cfg = load_config("thresholds").get("cashflow", {})
    return int(cfg.get("liquidity_horizon_months", 24)), int(cfg.get("emergency_fund_refill_months", 12))


def months_until(target: date, as_of: date) -> int:
    """Whole months from `as_of` until `target`, at least 1 (a past-due purchase is due now)."""
    months = (target.year - as_of.year) * 12 + (target.month - as_of.month)
    if target.day < as_of.day:
        months -= 1
    return max(1, months)


@dataclass
class PurchaseBucket:
    purchase: PlannedPurchase
    months_away: int
    funded: float = 0.0

    @property
    def shortfall(self) -> float:
        return self.purchase.amount - self.funded

    @property
    def monthly_needed(self) -> float:
        return self.shortfall / self.months_away


@dataclass
class CashFlowDetail:
    """Full breakdown; `summary` is the part that goes into FolioState."""

    summary: CashFlowSummary
    emergency_months: float
    liquid_cash: float
    retirement_cash: float
    near_term: list[PurchaseBucket] = field(default_factory=list)
    long_term: list[PlannedPurchase] = field(default_factory=list)


def emergency_fund_months(state: FolioState) -> float:
    """The stricter of the profile setting and any user `emergency_fund` constraint."""
    months = [state.profile.emergency_fund_months]
    months += [c.value for c in state.constraints if c.kind == ConstraintKind.EMERGENCY_FUND and c.value is not None]
    return max(months)


def analyze_cashflow(state: FolioState, as_of: date | None = None) -> CashFlowDetail:
    if as_of is None:
        # The shared analysis date: FOLIOMIND_AS_OF if set, else today. Months to each planned purchase depend on it,
        # so it must match the date the rest of the review (market data, goal checks) uses.
        from app.tools.market_inputs import as_of_date  # imported here: market_inputs loads pandas and data clients

        as_of = as_of_date()
    horizon, refill_months = _settings()
    p = state.profile

    ef_months = emergency_fund_months(state)
    target = ef_months * p.monthly_expenses
    liquid = sum(a.cash_balance for a in state.accounts if a.type in LIQUID_ACCOUNT_TYPES)
    retirement_cash = sum(a.cash_balance for a in state.accounts if a.type not in LIQUID_ACCOUNT_TYPES)

    # 1. Emergency fund gets first claim on liquid cash.
    ef_gap = max(0.0, target - liquid)
    remaining = max(0.0, liquid - target)

    # 2. Near-term purchases, soonest first, get the next claim.
    near, far = [], []
    for pp in sorted(p.planned_purchases, key=lambda x: x.target_date):
        m = months_until(pp.target_date, as_of)
        (near if m <= horizon else far).append((pp, m))
    buckets = []
    for pp, m in near:
        b = PurchaseBucket(purchase=pp, months_away=m, funded=min(pp.amount, remaining))
        remaining -= b.funded
        buckets.append(b)
    reserved = sum(b.purchase.amount for b in buckets)

    # 3. What's left is investable, plus cash already sitting in retirement accounts.
    investable = remaining + retirement_cash

    # 4. Monthly surplus after funding goals.
    ef_monthly = ef_gap / refill_months if ef_gap > 0 else 0.0
    goal_monthly = sum(b.monthly_needed for b in buckets)
    surplus = p.monthly_savings - ef_monthly - goal_monthly

    notes = [f"Emergency fund target: {ef_months:g} months x ${p.monthly_expenses:,.0f} = ${target:,.0f}."]
    if ef_gap > 0:
        notes.append(
            f"Emergency fund is ${ef_gap:,.0f} short; fill it before investing more "
            f"(${ef_monthly:,.0f}/month over {refill_months} months)."
        )
    for b in buckets:
        msg = f"${b.purchase.amount:,.0f} for {b.purchase.name} in {b.months_away} months stays in cash equivalents"
        if b.shortfall > 0:
            msg += f"; ${b.shortfall:,.0f} still to save (${b.monthly_needed:,.0f}/month)"
        notes.append(msg + ".")
    for pp, _ in far:
        notes.append(f"{pp.name} (${pp.amount:,.0f}, {pp.target_date}) is over {horizon} months out; not held in cash.")
    if retirement_cash > 0:
        notes.append(f"${retirement_cash:,.0f} of cash in retirement accounts is investable there, tax-free to trade.")
    if surplus < 0:
        notes.append(f"Goals need ${-surplus:,.0f}/month more than current savings allow.")

    summary = CashFlowSummary(
        monthly_surplus=round(surplus, 2),
        emergency_fund_target=round(target, 2),
        emergency_fund_current=round(liquid, 2),
        emergency_fund_gap=round(ef_gap, 2),
        reserved_for_purchases=round(reserved, 2),
        investable_now=round(investable, 2),
        notes=notes,
        sources=[ENGINE_SOURCE],
    )
    return CashFlowDetail(
        summary=summary,
        emergency_months=ef_months,
        liquid_cash=liquid,
        retirement_cash=retirement_cash,
        near_term=buckets,
        long_term=[pp for pp, _ in far],
    )


def compute_cashflow(state: FolioState, as_of: date | None = None) -> CashFlowSummary:
    return analyze_cashflow(state, as_of).summary


def cashflow_node(state: FolioState) -> dict:
    """Graph node `cashflow`. Writes: cashflow, activity."""
    detail = analyze_cashflow(state)
    s = detail.summary
    findings = [
        AgentFinding(
            agent=AgentName.CASHFLOW,
            title=f"Investable now: ${s.investable_now:,.0f}",
            detail=" ".join(s.notes),
            sources=s.sources,
        )
    ]
    if s.emergency_fund_gap > 0:
        findings.append(
            AgentFinding(
                agent=AgentName.CASHFLOW,
                severity=Severity.WARNING,
                title=f"Emergency fund ${s.emergency_fund_gap:,.0f} below target",
                detail="Build the reserve before adding risk.",
                constraint_ids=[c.id for c in state.constraints if c.kind == ConstraintKind.EMERGENCY_FUND],
                sources=s.sources,
            )
        )
    unfunded = [b for b in detail.near_term if b.shortfall > 0]
    if unfunded or s.monthly_surplus < 0:
        findings.append(
            AgentFinding(
                agent=AgentName.CASHFLOW,
                severity=Severity.WARNING,
                title="Planned purchases not fully funded" if unfunded else "Goals exceed monthly savings",
                detail=f"Monthly surplus after goals: ${s.monthly_surplus:,.0f}",
                constraint_ids=[c.id for c in state.constraints if c.kind == ConstraintKind.PLANNED_PURCHASE],
                sources=s.sources,
            )
        )
    return {"cashflow": s, "activity": findings}
