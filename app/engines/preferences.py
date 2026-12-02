"""User preferences -> explicit constraints and optimizer candidates. Owner: Taylor Do (Nov 22).

Deterministic, no LLM. The Advisor calls `preference_constraints` while planning, so the user sees (and can edit)
the resulting rules at the plan-approval step, and every later agent works from the same rules:

    avoid an area            -> "never buy" (exclude_ticker) for every curated instrument in it           hard
    no single stocks         -> "never buy" for every curated individual stock                             hard
    prefer an area           -> at least `preferred_min_weight` of the portfolio in it (min_sector_weight) soft
    desired annual growth    -> expected total return of at least that (min_expected_return)              soft
    invest at most $X now    -> keep the rest of today's investable cash as cash (min_cash)                 hard

`preferred_instruments` adds the cheapest fund(s) of each preferred area to the optimizer's universe, so the
optimizer can actually buy what the user asked to lean towards.
"""

from __future__ import annotations

from app.config import load_config
from app.schemas import CashFlowSummary, Constraint, ConstraintKind, FolioState, GoalType, UserProfile
from app.schemas.user import SECTOR_TAGS, SECTORS

PREFIX = "pref-"
STOCKS_PER_AREA = 3  # best-scored stocks added to the optimizer for each preferred area
SOURCE = "user"  # the user's own rules, stated through the profile form

GOAL_LABELS = {
    GoalType.RETIREMENT: "save for retirement",
    GoalType.WEALTH_GROWTH: "grow wealth",
    GoalType.MAJOR_PURCHASE: "save for a major purchase",
    GoalType.INCOME: "earn steady income",
    GoalType.PRESERVE: "protect what you have",
    GoalType.EDUCATION: "save for education",
}


def _instruments() -> tuple[tuple[str, str, str, float, str | None, float], ...]:
    """(ticker, asset_class, type, expense_ratio, sector, score) for every instrument (curated + today's scan)."""
    universe = load_config("universe")
    if _memo.get("universe") is not universe:  # rebuild only when the universe (today's scan) changes
        _memo.update(universe=universe, rows=_index(universe))
    return _memo["rows"]


_memo: dict = {}


def _index(universe: dict) -> tuple:
    out = []
    for ac, body in universe.get("asset_classes", {}).items():
        for i in body.get("instruments", []):
            out.append(
                (
                    i["ticker"],
                    ac,
                    i.get("type", "etf"),
                    float(i.get("expense_ratio") or 0.0),
                    i.get("sector"),
                    float(i.get("score") or 0.0),
                )
            )
    return tuple(out)


def sector_tickers(sector: str, stocks: bool = True) -> list[str]:
    """Every instrument in an area: by asset class, or by sector tag (stocks and sector funds from the scan).
    Stocks come best-scored first."""
    classes = SECTORS.get(sector, ())
    tags = SECTOR_TAGS.get(sector, ())
    rows = [
        (t, kind, score)
        for t, ac, kind, _, tag, score in _instruments()
        if (ac in classes or (tag and tag in tags)) and (stocks or kind != "stock")
    ]
    funds = [t for t, kind, _ in rows if kind != "stock"]
    picks = [t for t, _, _ in sorted((r for r in rows if r[1] == "stock"), key=lambda r: -r[2])]
    return list(dict.fromkeys(funds + picks))


def sector_of(ticker: str) -> str | None:
    for t, ac, _, _, tag, _ in _instruments():
        if t == ticker:
            by_class = next((name for name, classes in SECTORS.items() if ac in classes), None)
            return by_class or next((name for name, tags in SECTOR_TAGS.items() if tag in tags), None)
    return None


def single_stocks() -> list[str]:
    return [t for t, _, kind, *_ in _instruments() if kind == "stock"]


def preferred_instruments(profile: UserProfile, excluded: set[str]) -> list[str]:
    """Cheapest fund per asset class of each preferred area (plus its stocks when single stocks are allowed)."""
    prefs = profile.preferences
    out: list[str] = []
    rows = _instruments()
    for sector in prefs.preferred_sectors:
        members = set(sector_tickers(sector)) - excluded
        # the cheapest fund of each asset class in the area
        by_class: dict[str, list[tuple[float, str]]] = {}
        for t, ac, kind, er, _, _ in rows:
            if t in members and kind != "stock":
                by_class.setdefault(ac, []).append((er, t))
        out += [min(funds)[1] for funds in by_class.values()]
        if prefs.allow_single_stocks:  # its best-scored stocks
            out += [t for t in sector_tickers(sector) if t in members and t in set(single_stocks())][:STOCKS_PER_AREA]
    return list(dict.fromkeys(out))


def preference_constraints(state: FolioState, cashflow: CashFlowSummary | None = None) -> list[Constraint]:
    """The rules implied by `state.profile.preferences` (empty when the user stated none)."""
    prefs = state.profile.preferences
    cashflow = cashflow or state.cashflow
    out: list[Constraint] = []
    held = {t.upper() for t in state.all_tickers}

    def add(**kw) -> None:
        out.append(Constraint(source=SOURCE, **kw))

    for sector in prefs.avoid_sectors:
        for t in sector_tickers(sector):
            note = " (you hold it: no more will be bought)" if t in held else ""
            add(
                id=f"{PREFIX}avoid-{t}",
                kind=ConstraintKind.EXCLUDE_TICKER,
                hard=True,
                ticker=t,
                description=f"Avoid {sector}: never buy {t}{note}",
            )
    if not prefs.allow_single_stocks:
        avoided = {c.ticker for c in out}
        for t in single_stocks():
            if t not in avoided:
                add(
                    id=f"{PREFIX}no-stock-{t}",
                    kind=ConstraintKind.EXCLUDE_TICKER,
                    hard=True,
                    ticker=t,
                    description=f"No individual stocks: never buy {t}",
                )
    for sector in prefs.preferred_sectors:
        add(
            id=f"{PREFIX}lean-{_slug(sector)}",
            kind=ConstraintKind.MIN_SECTOR_WEIGHT,
            hard=False,
            value=prefs.preferred_min_weight,
            sector=sector,
            description=f"Lean towards {sector}: at least {prefs.preferred_min_weight:.0%} of the portfolio",
        )
    if prefs.target_annual_return is not None:
        add(
            id=f"{PREFIX}growth",
            kind=ConstraintKind.MIN_EXPECTED_RETURN,
            hard=False,
            value=prefs.target_annual_return,
            description=f"Aim for at least {prefs.target_annual_return:.1%} expected total return a year",
        )
    if prefs.invest_amount is not None and cashflow is not None and prefs.invest_amount < cashflow.investable_now:
        keep = round(cashflow.investable_now - prefs.invest_amount, 2)
        add(
            id=f"{PREFIX}invest-cap",
            kind=ConstraintKind.MIN_CASH,
            hard=True,
            value=keep,
            description=f"Invest at most ${prefs.invest_amount:,.0f} of today's ${cashflow.investable_now:,.0f} "
            f"investable cash (keep ${keep:,.0f} as cash)",
        )
    return out


def merge(existing: list[Constraint], new: list[Constraint]) -> list[Constraint]:
    """Existing constraints first; preference rules replace earlier preference rules with the same id."""
    ids = {c.id for c in new}
    return [c for c in existing if c.id not in ids] + new


def summary(profile: UserProfile) -> list[str]:
    """Plain-language list of what the user asked for (for the plan, the dashboard and the reports)."""
    p = profile.preferences
    out = []
    if p.goal_type:
        out.append(f"Goal: {GOAL_LABELS[p.goal_type]}")
    if p.target_amount and p.target_date:
        out.append(f"Reach ${p.target_amount:,.0f} by {p.target_date:%B %Y}")
    if p.target_annual_return is not None:
        out.append(f"Desired growth: {p.target_annual_return:.1%} a year")
    if p.invest_amount is not None:
        out.append(f"Invest at most ${p.invest_amount:,.0f} of today's cash")
    if p.preferred_sectors:
        out.append(f"Lean towards: {', '.join(p.preferred_sectors)} (at least {p.preferred_min_weight:.0%} each)")
    if p.avoid_sectors:
        out.append(f"Avoid: {', '.join(p.avoid_sectors)}")
    if not p.allow_single_stocks:
        out.append("No individual stocks")
    return out


def _slug(text: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "-" for ch in text).strip("-")


def cash_rate() -> float:
    """Assumed annual cash return: converts a desired TOTAL return into the optimizer's excess-over-cash return."""
    return float(load_config("valuation").get("default_risk_free", 0.04))
