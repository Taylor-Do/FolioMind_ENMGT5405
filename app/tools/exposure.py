"""Look-through exposure, fund overlap, sector/asset-class weights, job-risk flag. Owner: Max (Nov 12).

Pure functions: callers pass portfolio weights and fund holdings in (the yfinance_client.holdings format,
`[{"ticker", "name", "weight"}, ...]` with decimal weights), so everything runs offline in tests.

Free sources list only a fund's TOP holdings, so every look-through number here is a LOWER BOUND.
`LookThrough.coverage` says how much of each fund we could see (0.0 when nothing was available), and a fund
with no holdings data is reported as unavailable, never as zero exposure. Partial weights are never
renormalized (see docs/data_interfaces.md).

Exposure gaps (`ExposureReport.exposure_gaps`) are left empty here: the team plan gives gap-finding to the
Vehicle Scout (Merge #7). The asset-class weights below are what it needs.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from app.config import load_config
from app.schemas import (
    AgentFinding,
    AgentName,
    ExposureReport,
    FundOverlap,
    Severity,
    Source,
    UnderlyingExposure,
    UserProfile,
)

CASH = "CASH"
UNCLASSIFIED = "unclassified"
NOT_VISIBLE = "Not visible (inside funds)"
TOP_UNDERLYING_LIMIT = 25

# Share classes of the same company, merged so concentration is not split in two.
# Yahoo writes class shares with a dash (BRK-B); normalize_ticker turns that into a dot first.
SHARE_CLASS_ALIASES = {
    "GOOG": "GOOGL",
    "BRK.A": "BRK.B",
}

# Provider sector names vary ("Healthcare" vs "Health Care"); compare on a canonical key only.
SECTOR_SYNONYMS = {
    "healthcare": "healthcare",
    "healthcareservices": "healthcare",
    "technology": "technology",
    "informationtechnology": "technology",
    "financials": "financials",
    "financialservices": "financials",
    "financial": "financials",
    "communicationservices": "communication",
    "communication": "communication",
    "consumercyclical": "consumerdiscretionary",
    "consumerdiscretionary": "consumerdiscretionary",
    "consumerdefensive": "consumerstaples",
    "consumerstaples": "consumerstaples",
    "basicmaterials": "materials",
    "materials": "materials",
}


def tool_source(detail: str) -> Source:
    return Source(name="exposure", detail=detail)


def _thresholds() -> dict:
    return load_config("thresholds")


def normalize_ticker(ticker: str) -> str:
    """Upper-case, Yahoo dashes to dots, share classes merged (GOOG -> GOOGL)."""
    symbol = ticker.strip().upper().replace("-", ".")
    return SHARE_CLASS_ALIASES.get(symbol, symbol)


def sector_key(name: str) -> str:
    """Canonical comparison key for a sector or industry name."""
    compact = "".join(ch for ch in name.lower() if ch.isalnum())
    return SECTOR_SYNONYMS.get(compact, compact)


def universe_index(universe: Mapping | None = None) -> dict[str, tuple[str, str]]:
    """ticker -> (asset_class, type) from config/universe.yaml."""
    universe = load_config("universe") if universe is None else universe
    index = {}
    for asset_class, block in universe.get("asset_classes", {}).items():
        for item in block.get("instruments", []):
            index[normalize_ticker(item["ticker"])] = (asset_class, item.get("type", ""))
    return index


def fund_tickers(universe: Mapping | None = None) -> set[str]:
    """Tickers the universe lists as ETFs or mutual funds."""
    return {t for t, (_, kind) in universe_index(universe).items() if kind in {"etf", "mutual_fund"}}


def _holdings_dict(rows: Sequence[Mapping]) -> dict[str, float]:
    """Fund holdings rows -> {normalized ticker: weight}, share classes summed. Rows without a ticker are skipped."""
    out: dict[str, float] = defaultdict(float)
    for row in rows:
        symbol = str(row.get("ticker") or "").strip()
        weight = float(row["weight"])
        if weight > 1 or weight < 0:
            raise ValueError(f"Holding weight {weight} for {symbol or row.get('name')} is not a decimal in [0, 1]")
        if symbol:
            out[normalize_ticker(symbol)] += weight
    return dict(out)


# ---------------------------------------------------------------------------
# Look-through exposure
# ---------------------------------------------------------------------------


@dataclass
class LookThrough:
    exposures: list[UnderlyingExposure]
    coverage: dict[str, float] = field(default_factory=dict)  # fund -> share of the fund we could see
    unavailable: list[str] = field(default_factory=list)  # funds held with no holdings data

    def weight_of(self, ticker: str) -> float:
        key = normalize_ticker(ticker)
        return next((e.total_weight for e in self.exposures if e.ticker == key), 0.0)

    def hidden_weight(self, weights: Mapping[str, float]) -> float:
        """Portfolio weight sitting inside funds whose holdings we could not see."""
        return sum(w * (1 - self.coverage[f]) for f, w in weights.items() if f in self.coverage)


def lookthrough_exposure(
    weights: Mapping[str, float],
    fund_holdings: Mapping[str, Sequence[Mapping]],
    funds: Collection[str] | None = None,
) -> LookThrough:
    """Effective weight of each company: direct weight plus sum over funds of (fund weight x holding weight).

    `funds` names the held tickers that are funds; by default, every ticker with holdings data plus the
    universe's ETFs and mutual funds. A fund without holdings data gets coverage 0 and is listed as
    unavailable; it contributes nothing (unknown), rather than being treated as holding nothing.
    """
    holdings = {normalize_ticker(f): _holdings_dict(rows) for f, rows in fund_holdings.items()}
    fund_set = {normalize_ticker(f) for f in (funds if funds is not None else fund_tickers())} | set(holdings)
    total: dict[str, float] = defaultdict(float)
    via: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    coverage: dict[str, float] = {}
    unavailable: list[str] = []
    for raw, weight in weights.items():
        if raw == CASH or not weight:
            continue
        ticker = normalize_ticker(raw)
        if ticker not in fund_set:
            total[ticker] += weight
            via[ticker][ticker] += weight
            continue
        rows = holdings.get(ticker)
        if not rows:
            coverage[ticker] = 0.0
            unavailable.append(ticker)
            continue
        coverage[ticker] = round(min(1.0, sum(rows.values())), 6)
        for company, share in rows.items():
            total[company] += weight * share
            via[company][ticker] += weight * share
    exposures = [
        UnderlyingExposure(
            ticker=t,
            total_weight=round(total[t], 6),
            via={k: round(v, 6) for k, v in sorted(via[t].items(), key=lambda kv: -kv[1])},
        )
        for t in sorted(total, key=lambda t: (-total[t], t))
    ]
    return LookThrough(exposures=exposures, coverage=coverage, unavailable=sorted(unavailable))


def concentration_findings(
    lookthrough: LookThrough, warn_at: float | None = None, cap: float | None = None
) -> list[AgentFinding]:
    """One finding per company above the warning level; CRITICAL above the single-stock cap."""
    cfg = _thresholds()
    warn_at = float(cfg.get("exposure", {}).get("single_name_warning", 0.07)) if warn_at is None else warn_at
    cap = float(cfg["position_limits"]["max_single_stock_weight"]) if cap is None else cap
    findings = []
    for exp in lookthrough.exposures:
        if exp.total_weight <= warn_at:
            continue
        partial = [f for f in exp.via if lookthrough.coverage.get(f, 1.0) < 1.0]
        parts = ", ".join(f"{src} {w:.1%}" for src, w in exp.via.items())
        detail = f"Effective weight {exp.total_weight:.1%} ({parts})."
        if partial:
            detail += f" Lower bound: only top holdings were visible for {', '.join(partial)}."
        over = exp.total_weight > cap
        findings.append(
            AgentFinding(
                agent=AgentName.RISK,
                severity=Severity.CRITICAL if over else Severity.WARNING,
                title=f"{exp.ticker} is {exp.total_weight:.1%} of the portfolio after looking inside funds "
                f"({'above' if over else 'near'} the {cap:.0%} cap)",
                detail=detail,
                tickers=[exp.ticker],
                sources=[tool_source("look-through: direct weight + fund weight x holding weight")],
            )
        )
    return findings


# ---------------------------------------------------------------------------
# Fund overlap
# ---------------------------------------------------------------------------


def fund_overlap(holdings_a: Sequence[Mapping], holdings_b: Sequence[Mapping]) -> float:
    """Sum over shared companies of the smaller weight. A lower bound when only top holdings are known."""
    a, b = _holdings_dict(holdings_a), _holdings_dict(holdings_b)
    return min(1.0, sum(min(a[k], b[k]) for k in a.keys() & b.keys()))


def fund_overlaps(fund_holdings: Mapping[str, Sequence[Mapping]], held: Iterable[str]) -> list[FundOverlap]:
    """Overlap for every pair of held funds that have holdings data, largest first."""
    available = {normalize_ticker(f): rows for f, rows in fund_holdings.items() if rows}
    funds = sorted({normalize_ticker(t) for t in held} & available.keys())
    pairs = [
        FundOverlap(fund_a=a, fund_b=b, overlap=round(fund_overlap(available[a], available[b]), 4))
        for i, a in enumerate(funds)
        for b in funds[i + 1 :]
    ]
    return sorted(pairs, key=lambda p: -p.overlap)


def overlap_findings(overlaps: Iterable[FundOverlap], threshold: float | None = None) -> list[AgentFinding]:
    if threshold is None:
        threshold = float(_thresholds().get("exposure", {}).get("fund_overlap_warning", 0.50))
    return [
        AgentFinding(
            agent=AgentName.RISK,
            severity=Severity.WARNING,
            title=f"{o.fund_a} and {o.fund_b} overlap by at least {o.overlap:.0%}",
            detail="Overlap is the sum of the smaller weight of each shared holding, using top holdings only.",
            tickers=[o.fund_a, o.fund_b],
            sources=[tool_source("fund overlap: sum of min(weight_a, weight_b)")],
        )
        for o in overlaps
        if o.overlap >= threshold
    ]


# ---------------------------------------------------------------------------
# Asset-class and sector weights
# ---------------------------------------------------------------------------


def asset_class_weights(weights: Mapping[str, float], universe: Mapping | None = None) -> dict[str, float]:
    """Portfolio weight per universe asset class; CASH -> 'cash', anything unlisted -> 'unclassified'."""
    index = universe_index(universe)
    out: dict[str, float] = defaultdict(float)
    for raw, weight in weights.items():
        if not weight:
            continue
        key = "cash" if raw == CASH else index.get(normalize_ticker(raw), (UNCLASSIFIED, ""))[0]
        out[key] += weight
    return {k: round(v, 6) for k, v in sorted(out.items(), key=lambda kv: -kv[1])}


def sector_weights(
    weights: Mapping[str, float], lookthrough: LookThrough, sectors: Mapping[str, str]
) -> dict[str, float]:
    """Look-through sector weights. `sectors` maps ticker -> sector (e.g. from yfinance profiles).

    Companies with no known sector go to 'Unknown'; fund weight we could not see goes to NOT_VISIBLE;
    CASH goes to 'Cash'. The values add up to the portfolio's total weight.
    """
    known = {normalize_ticker(t): s for t, s in sectors.items() if s}
    out: dict[str, float] = defaultdict(float)
    for exp in lookthrough.exposures:
        out[known.get(exp.ticker, "Unknown")] += exp.total_weight
    hidden = lookthrough.hidden_weight({normalize_ticker(t): w for t, w in weights.items()})
    if hidden:
        out[NOT_VISIBLE] += hidden
    if weights.get(CASH):
        out["Cash"] += weights[CASH]
    return {k: round(v, 6) for k, v in sorted(out.items(), key=lambda kv: -kv[1])}


# ---------------------------------------------------------------------------
# Job risk (human-capital correlation)
# ---------------------------------------------------------------------------


def job_risk_flag(
    profile: UserProfile,
    lookthrough: LookThrough,
    sectors: Mapping[str, float],
    employer_cap: float | None = None,
    sector_cap: float | None = None,
) -> AgentFinding | None:
    """Flag when the portfolio is concentrated in the user's employer or the employer's industry.

    Losses there could arrive at the same time as a layoff. Employer stock is checked against
    `employer_stock_max_weight` (look-through); the industry against `max_sector_weight`.
    """
    limits = _thresholds()["position_limits"]
    employer_cap = float(limits["employer_stock_max_weight"]) if employer_cap is None else employer_cap
    sector_cap = float(limits["max_sector_weight"]) if sector_cap is None else sector_cap
    reasons, tickers = [], []
    severity = Severity.WARNING
    if profile.employer_ticker:
        emp = normalize_ticker(profile.employer_ticker)
        weight = lookthrough.weight_of(emp)
        if weight > employer_cap:
            tickers.append(emp)
            reasons.append(
                f"{weight:.1%} of the portfolio is in your employer's stock ({emp}), above {employer_cap:.0%}"
            )
            if weight > float(limits["max_single_stock_weight"]):
                severity = Severity.CRITICAL
    if profile.employer_industry:
        target = sector_key(profile.employer_industry)
        weight = sum(w for name, w in sectors.items() if sector_key(name) == target)
        if weight > sector_cap:
            reasons.append(
                f"{weight:.1%} is in your employer's industry ({profile.employer_industry}), above {sector_cap:.0%}"
            )
    if not reasons:
        return None
    who = profile.employer or "your employer"
    return AgentFinding(
        agent=AgentName.RISK,
        severity=severity,
        title=f"Job risk: portfolio losses could coincide with a downturn at {who}",
        detail="; ".join(reasons) + ".",
        tickers=tickers,
        sources=[tool_source("job risk: look-through employer weight and industry sector weight")],
    )


# ---------------------------------------------------------------------------
# Report builder for the exposure node (node merges Nov 19)
# ---------------------------------------------------------------------------


def build_exposure_report(
    total_value: float,
    weights: Mapping[str, float],
    fund_holdings: Mapping[str, Sequence[Mapping]],
    sectors: Mapping[str, str],
    profile: UserProfile,
    funds: Collection[str] | None = None,
    sources: Sequence[Source] = (),
) -> tuple[ExposureReport, LookThrough]:
    """Run every exposure check and assemble the shared ExposureReport (plus the raw look-through,
    whose `coverage` the schema has no field for yet)."""
    look = lookthrough_exposure(weights, fund_holdings, funds)
    sector_w = sector_weights(weights, look, sectors)
    overlaps = fund_overlaps(fund_holdings, weights)
    job = job_risk_flag(profile, look, sector_w)
    findings = concentration_findings(look) + overlap_findings(overlaps)
    if look.unavailable:
        findings.append(
            AgentFinding(
                agent=AgentName.RISK,
                severity=Severity.INFO,
                title=f"Holdings unavailable for {', '.join(look.unavailable)}",
                detail="These funds could not be looked through, so concentration inside them is unknown, not zero.",
                tickers=list(look.unavailable),
                sources=[tool_source("look-through coverage")],
            )
        )
    report = ExposureReport(
        total_value=round(total_value, 2),
        holdings_weights={t: round(w, 6) for t, w in weights.items()},
        top_underlying=look.exposures[:TOP_UNDERLYING_LIMIT],
        sector_weights=sector_w,
        asset_class_weights=asset_class_weights(weights),
        fund_overlaps=overlaps,
        job_risk_flag=job,
        exposure_gaps=[],
        findings=findings,
        sources=[*sources, tool_source("look-through exposure, overlap, sector and asset-class weights")],
    )
    return report, look
