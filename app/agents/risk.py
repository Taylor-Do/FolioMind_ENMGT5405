"""Risk agent: look-through exposure, pre-optimization review, post-proposal review with structured vetoes.

Owner: Max Charles (Merge #10). Design spec §3.4.3, §3.5.2 and §3.5.6.

Three graph nodes, all deterministic (no LLM: every number comes from tools/risk_metrics.py, tools/exposure.py
and engines/suitability.py):

- `exposure`: values the current holdings, looks inside funds, and builds the ExposureReport (concentration,
  fund overlap, sector and asset-class weights, job-risk flag).
- `risk_pre`: risk metrics, 2022 stress test and suitability for the CURRENT portfolio, plus hard position caps
  for each individual stock (the single-stock cap minus what the user already owns of it through funds).
- `risk_post`: the same review on the optimizer's proposal. It vetoes when a stock the optimizer can trade would
  exceed the look-through cap, or when the proposal fails suitability. `required_changes` are written in the
  form the optimizer parses: "cap NVDA at 6.5%" and "... drawdown ... at or below 13%".

Data: real prices first, from the same 5-year window the optimizer uses (so one offline recording serves both).
A holding without usable history falls back to labeled estimates (config/risk_assumptions.yaml for the 2022
loss, the optimizer's market inputs for covariance). Anything estimated is marked in findings and carries an
is_placeholder Source, so the dashboard and the verifier can tell real numbers from illustrative ones.
"""

from __future__ import annotations

import math
import os
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from statistics import NormalDist

import numpy as np
import pandas as pd

from app.config import load_config, offline_mode
from app.engines.suitability import check_suitability, drawdown_constraint_ids, drawdown_tolerance, suitability_veto
from app.schemas import (
    AgentFinding,
    AgentName,
    FolioState,
    RiskReport,
    Severity,
    Source,
    StressTestResult,
    Veto,
)
from app.tools import exposure as ex
from app.tools import risk_metrics as rm

CASH = "CASH"
SECTOR_LOOKUPS = 25  # profiles fetched for the largest underlying companies (sector weights)
CAP_TOLERANCE = 1e-4  # ignore rounding-level breaches of a cap
MIN_DRAWDOWN_TARGET = 0.02


# ---------------------------------------------------------------------------
# Config and data access (wrapped so a provider failure means "unavailable", never a crash)
# ---------------------------------------------------------------------------


def _cfg() -> dict:
    return load_config("risk_assumptions")


def _limits() -> dict:
    return load_config("thresholds")["position_limits"]


def as_of_date() -> date:
    """Same rule as the optimizer's market inputs: FOLIOMIND_AS_OF (YYYY-MM-DD) if set, else today."""
    raw = os.getenv("FOLIOMIND_AS_OF", "").strip()
    return date.fromisoformat(raw) if raw else date.today()


def assumed_source(detail: str) -> Source:
    return Source(name="risk_assumptions", detail=f"config/risk_assumptions.yaml: {detail}", is_placeholder=True)


@dataclass(frozen=True)
class History:
    prices: pd.DataFrame
    sources: tuple[Source, ...]


@lru_cache(maxsize=32)
def _history(names: tuple[str, ...], as_of: date, offline: bool) -> History:  # noqa: ARG001 - cache key
    from app.data.yfinance_client import history

    start, end = rm.lookback_window(as_of)
    rows, sources = {}, []
    for ticker in names:
        try:
            result = history(ticker, start, end)
        except Exception:  # noqa: BLE001
            continue
        if result.get("data"):
            rows[ticker] = result["data"]
            sources.append(Source.model_validate(result["source"]))
    return History(rm.prices_frame(rows) if rows else pd.DataFrame(), tuple(sources))


def load_history(tickers: list[str]) -> History:
    names = tuple(sorted({t.upper() for t in tickers if t and t.upper() != CASH}))
    return _history(names, as_of_date(), offline_mode()) if names else History(pd.DataFrame(), ())


@lru_cache(maxsize=256)
def _profile(ticker: str, offline: bool) -> dict:  # noqa: ARG001 - cache key
    from app.data.yfinance_client import profile

    try:
        return dict(profile(ticker).get("data") or {})
    except Exception:  # noqa: BLE001
        return {}


def load_profile(ticker: str) -> dict:
    return _profile(ticker.upper(), offline_mode())


def load_market(tickers: list[str]):
    """The optimizer's market inputs (prices, fund holdings, covariance), or None if they cannot be built."""
    from app.tools.market_inputs import load_market_inputs

    try:
        return load_market_inputs(tickers)
    except Exception:  # noqa: BLE001
        return None


def fund_set(tickers: list[str]) -> set[str]:
    """Funds: the universe's ETFs and mutual funds, plus any ticker whose profile says ETF or mutual fund."""
    funds = ex.fund_tickers()
    for t in tickers:
        if t != CASH and t not in funds and str(load_profile(t).get("quoteType", "")).upper() in {"ETF", "MUTUALFUND"}:
            funds.add(ex.normalize_ticker(t))
    return funds


def holdings_rows(market) -> dict[str, list[dict]]:
    """Market inputs' {fund: {company: share}} -> the [{"ticker", "weight"}] rows tools/exposure.py takes."""
    if market is None:
        return {}
    return {f: [{"ticker": k, "weight": w} for k, w in comp.items()] for f, comp in market.fund_holdings.items()}


def _data_sources(market) -> list[Source]:
    return [s for s in (market.sources if market else []) if s.name != "market_inputs"]


# ---------------------------------------------------------------------------
# Exposure node
# ---------------------------------------------------------------------------


def current_values(state: FolioState, prices: dict[str, float]) -> dict[str, float]:
    values: dict[str, float] = defaultdict(float)
    for account in state.accounts:
        for lot in account.lots:
            values[lot.ticker.upper()] += lot.shares * prices.get(lot.ticker.upper(), 0.0)
    return {t: v for t, v in values.items() if v > 0}


def _sectors(tickers: list[str]) -> dict[str, str]:
    out = {}
    for t in dict.fromkeys(tickers):
        sector = load_profile(t).get("sector")
        if sector:
            out[t] = str(sector)
    return out


def exposure_node(state: FolioState) -> dict:
    """Graph node `exposure`. Writes: exposure, activity."""
    held = [t.upper() for t in state.all_tickers]
    market = load_market(held) if held else None
    values = current_values(state, market.prices if market else {})
    total = sum(values.values())
    weights = {t: v / total for t, v in values.items()} if total else {}
    funds = fund_set(list(weights))
    rows = holdings_rows(market)
    look = ex.lookthrough_exposure(weights, rows, funds)
    sectors = _sectors([t for t in weights if t not in funds] + [e.ticker for e in look.exposures[:SECTOR_LOOKUPS]])
    report, look = ex.build_exposure_report(
        total, weights, rows, sectors, state.profile, funds, sources=_data_sources(market)
    )
    findings = list(report.findings)
    assumed = [a for a in (market.assumed if market else []) if a.startswith("prices")]
    if assumed:
        findings.append(
            AgentFinding(
                agent=AgentName.RISK,
                title=f"Estimated {assumed[0]}: no recent close was available",
                detail="Portfolio values for these holdings use indicative prices from config/market_assumptions.yaml.",
                sources=[s for s in _data_sources(market) if s.is_placeholder],
            )
        )
    if not weights:
        findings.append(AgentFinding(agent=AgentName.RISK, title="No invested holdings to analyze"))
    report = report.model_copy(update={"findings": findings})
    summary = AgentFinding(
        agent=AgentName.RISK,
        title=f"Look-through exposure: ${total:,.0f} across {len(weights)} holding(s), "
        f"{len(look.exposures)} underlying companies visible",
        detail=f"Funds without holdings data: {', '.join(look.unavailable)}." if look.unavailable else "",
        sources=[ex.tool_source("look-through exposure")],
    )
    flagged = [f for f in findings if f.severity != Severity.INFO]
    job = [report.job_risk_flag] if report.job_risk_flag else []
    return {"exposure": report, "activity": [summary, *job, *flagged]}


# ---------------------------------------------------------------------------
# Risk analysis shared by both review nodes
# ---------------------------------------------------------------------------


@dataclass
class Analysis:
    annual_volatility: float
    var_95: float
    cvar_95: float
    max_drawdown: float
    beta: float | None
    sharpe: float | None
    stress: StressTestResult
    history_start: date | None
    estimated: list[str] = field(default_factory=list)  # what was assumed, in plain words
    shifts: list[rm.CorrelationShift] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)


def class_loss(ticker: str) -> float:
    table = _cfg()["stress_2022_loss_by_class"]
    asset_class = ex.universe_index().get(ex.normalize_ticker(ticker), (None, ""))[0]
    return float(table.get(asset_class, table["default"]))


def analyze(weights: dict[str, float], total_value: float) -> Analysis:
    """Risk metrics and the 2022 stress test for one set of weights (CASH earns 0)."""
    cfg = _cfg()
    confidence = float(load_config("thresholds")["risk"].get("var_confidence", 0.95))
    weights = {t.upper(): float(w) for t, w in weights.items() if w and w > 0}
    risky = [t for t in weights if t != CASH]
    zero_stress = StressTestResult(portfolio_loss=0.0, portfolio_loss_dollars=0.0, per_ticker_loss={})
    if not risky:
        return Analysis(0.0, 0.0, 0.0, 0.0, None, None, zero_stress, None)

    benchmark = str(cfg.get("benchmark", "SPY")).upper()
    hist = load_history([*risky, benchmark])
    prices = hist.prices
    sources = [rm.tool_source("historical risk metrics and 2022 stress test"), *hist.sources]
    estimated: list[str] = []
    shifts: list[rm.CorrelationShift] = []

    have_all = len(prices) and all(t in prices.columns for t in risky)
    daily = prices[risky].pct_change().dropna(how="any") if have_all else pd.DataFrame()
    if len(daily) >= int(cfg.get("min_observations", 250)):
        bench = prices[benchmark].pct_change().dropna() if benchmark in prices.columns else None
        summary = rm.risk_summary(daily, weights, benchmark_returns=bench, confidence=confidence)
        vol, var, cvar = summary["annual_volatility"], summary["var_95"], summary["cvar_95"]
        mdd, beta, sharpe = summary["max_drawdown"], summary["beta"], summary["sharpe"]
        history_start = daily.index[0].date()
        if summary["risk_free_is_assumed"]:
            sources.append(
                rm.tool_source(f"Sharpe ratio uses an assumed risk-free rate of {summary['risk_free_rate']:.1%}")
            )
        if len(risky) > 1 and rm.history_start_covers(history_start, "2022"):
            try:
                shifts = rm.correlation_shifts(daily)
            except ValueError:
                shifts = []
    else:
        vol, var, cvar, mdd, beta, sharpe, history_start = _estimated_metrics(weights, risky, confidence, sources)
        estimated.append(
            "volatility, VaR and CVaR from the optimizer's covariance (normal approximation), and max drawdown "
            "from asset-class 2022 losses: not enough price history"
        )

    stress, missing = rm.stress_test(prices, weights, total_value) if len(prices) else (zero_stress, risky)
    if missing:
        per_ticker = dict(stress.per_ticker_loss)
        for t in missing:
            per_ticker[t] = class_loss(t)
        loss = max(0.0, sum(weights[t] * per_ticker[t] for t in per_ticker))
        stress = StressTestResult(
            portfolio_loss=round(loss, 6),
            portfolio_loss_dollars=round(loss * total_value, 2),
            per_ticker_loss=per_ticker,
        )
        estimated.append(f"2022 losses for {', '.join(missing)} are asset-class estimates")
        sources.append(assumed_source("approximate 2022 peak-to-trough loss by asset class"))
    return Analysis(vol, var, cvar, mdd, beta, sharpe, stress, history_start, estimated, shifts, sources)


def _estimated_metrics(weights, risky, confidence, sources):
    """Parametric fallback: portfolio volatility from the optimizer's covariance, normal VaR/CVaR."""
    market = load_market(risky)
    w = np.array([weights[t] for t in risky])
    if market is not None and set(risky) <= set(market.cov.index):
        cov = market.cov.loc[risky, risky].to_numpy()
        vol = float(math.sqrt(max(0.0, w @ cov @ w)))
        sources.extend(s for s in market.sources if s.name in {"market_inputs", "market_assumptions"})
    else:
        vol = 0.0
    daily = vol / math.sqrt(rm.TRADING_DAYS)
    z = NormalDist().inv_cdf(confidence)
    var = z * daily
    cvar = NormalDist().pdf(z) / (1 - confidence) * daily
    mdd = sum(weights[t] * class_loss(t) for t in risky)
    sources.append(assumed_source("drawdown approximated by asset-class 2022 losses"))
    return round(vol, 6), round(var, 6), round(cvar, 6), round(mdd, 6), None, None, None


# ---------------------------------------------------------------------------
# Building the RiskReport
# ---------------------------------------------------------------------------


def position_caps(state: FolioState) -> dict[str, float]:
    """Hard caps on each individual stock held: single-stock cap minus what is already owned through funds."""
    cap = float(_limits()["max_single_stock_weight"])
    exposure = state.exposure
    if exposure is None:
        return {}
    funds = fund_set(list(exposure.holdings_weights))
    total_by_ticker = {u.ticker: u for u in exposure.top_underlying}
    caps = {}
    for ticker, direct in exposure.holdings_weights.items():
        key = ex.normalize_ticker(ticker)
        if ticker == CASH or key in funds:
            continue
        underlying = total_by_ticker.get(key)
        indirect = (underlying.total_weight - underlying.via.get(key, direct)) if underlying else 0.0
        caps[ticker] = round(max(0.0, cap - max(0.0, indirect)), 4)
    return caps


def _review_findings(stage: str, a: Analysis, suitability_issues: list[str], passed: bool) -> list[AgentFinding]:
    label = "Current portfolio" if stage == "pre" else "Proposal"
    estimated = " (estimated)" if a.estimated else ""
    findings = [
        AgentFinding(
            agent=AgentName.RISK,
            title=f"{label}: volatility {a.annual_volatility:.1%}/yr, 1-day VaR {a.var_95:.1%}, "
            f"2022 loss {a.stress.portfolio_loss:.0%} (${a.stress.portfolio_loss_dollars:,.0f}){estimated}",
            detail=f"Historical max drawdown {a.max_drawdown:.0%}."
            + (f" Price history from {a.history_start:%b %d, %Y}." if a.history_start else ""),
            tickers=sorted(a.stress.per_ticker_loss),
            sources=a.sources,
        )
    ]
    if suitability_issues:
        findings.append(
            AgentFinding(
                agent=AgentName.RISK,
                severity=Severity.INFO if passed else Severity.WARNING,
                title=f"{label} suitability: {'passes' if passed else 'exceeds your drawdown tolerance'}",
                detail=" ".join(suitability_issues),
                sources=[rm.tool_source("suitability: historical drawdown and 2022 loss vs stated tolerance")],
            )
        )
    for s in a.shifts[:3]:
        findings.append(
            AgentFinding(
                agent=AgentName.RISK,
                title=f"{s.ticker_a} and {s.ticker_b} moved together in 2022 (correlation {s.full_period:.2f} -> "
                f"{s.stress_period:.2f})",
                detail="They looked diversifying over the full history but fell together in the stress window.",
                tickers=[s.ticker_a, s.ticker_b],
                sources=[rm.tool_source("correlation full period vs 2022 stress window")],
            )
        )
    if a.estimated:
        findings.append(
            AgentFinding(
                agent=AgentName.RISK,
                title="Some risk figures are estimates",
                detail="; ".join(a.estimated) + ".",
                sources=[s for s in a.sources if s.is_placeholder],
            )
        )
    return findings


def build_report(
    state: FolioState, stage: str, weights: dict[str, float], total_value: float
) -> tuple[RiskReport, Analysis]:
    a = analyze(weights, total_value)
    tolerance = drawdown_tolerance(state.profile, state.constraints)
    scenario = str(load_config("thresholds")["risk"].get("stress_scenario", "2022"))
    suit = check_suitability(
        tolerance=tolerance,
        max_drawdown=a.max_drawdown,
        stress_loss=a.stress.portfolio_loss,
        history_start=a.history_start,
        scenario=scenario,
        label="Your current portfolio" if stage == "pre" else "The proposal",
        windows=(scenario,),
    )
    if a.estimated and suit.issues:
        suit = suit.model_copy(update={"issues": [*suit.issues, "These figures are partly estimated."]})
    report = RiskReport(
        stage=stage,
        annual_volatility=a.annual_volatility,
        var_95=a.var_95,
        cvar_95=a.cvar_95,
        max_drawdown=a.max_drawdown,
        beta=a.beta,
        sharpe=a.sharpe,
        stress_test=a.stress,
        suitability=suit,
        position_caps=position_caps(state),
        findings=_review_findings(stage, a, suit.issues, suit.passed),
        sources=a.sources,
    )
    return report, a


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


def risk_pre_node(state: FolioState) -> dict:
    """Graph node `risk_pre`: review current holdings, set caps. Writes: risk_pre, activity."""
    exposure = state.exposure
    weights = exposure.holdings_weights if exposure else {}
    total = exposure.total_value if exposure else 0.0
    report, _ = build_report(state, "pre", weights, total)
    caps = report.position_caps
    activity = list(report.findings)
    if caps:
        activity.append(
            AgentFinding(
                agent=AgentName.RISK,
                title="Position caps for the optimizer: " + ", ".join(f"{t} {c:.1%}" for t, c in caps.items()),
                detail="Single-stock cap minus what is already owned through funds (look-through).",
                tickers=list(caps),
                sources=[ex.tool_source("look-through position caps")],
            )
        )
    return {"risk_pre": report, "activity": activity}


def proposal_total(state: FolioState) -> float:
    """Portfolio value after the trades, including the CASH share of the target weights."""
    current = state.exposure.total_value if state.exposure else 0.0
    proposal = state.proposal
    if proposal is None:
        return current
    net = sum(t.dollars if t.action == "buy" else -t.dollars for t in proposal.trades)
    securities = max(0.0, current + net)
    cash_share = float(proposal.target_weights.get(CASH, 0.0))
    return securities / (1 - cash_share) if cash_share < 1 else securities


def concentration_veto_changes(
    weights: dict[str, float], rows: dict[str, list[dict]], funds: set[str]
) -> tuple[list[str], list[str], list[AgentFinding]]:
    """(required changes, reasons, findings) for stocks above the look-through cap in the proposal."""
    cap = float(_limits()["max_single_stock_weight"])
    look = ex.lookthrough_exposure(weights, rows, funds)
    changes, reasons, findings = [], [], []
    for e in look.exposures:
        if e.total_weight <= cap + CAP_TOLERANCE:
            continue
        direct = e.via.get(e.ticker, 0.0)
        if direct <= CAP_TOLERANCE:
            findings.append(
                AgentFinding(
                    agent=AgentName.RISK,
                    severity=Severity.WARNING,
                    title=f"{e.ticker} would be {e.total_weight:.1%} only through funds (cap {cap:.0%})",
                    detail="Not vetoed: no direct position to cap. Overlapping funds are the cause.",
                    tickers=[e.ticker],
                    sources=[ex.tool_source("look-through exposure of the proposal")],
                )
            )
            continue
        target = max(0.0, cap - (e.total_weight - direct))
        changes.append(f"cap {e.ticker} at {target * 100:.1f}%")
        reasons.append(f"post-trade effective {e.ticker} exposure {e.total_weight:.1%} exceeds the {cap:.0%} cap")
    return changes, reasons, findings


def drawdown_target(tolerance: float, worst: float) -> float:
    """Ask for a limit scaled by how far the proposal missed, so a repeated veto actually tightens."""
    if worst <= 0:
        return tolerance
    return round(max(MIN_DRAWDOWN_TARGET, tolerance * tolerance / worst), 4)


def risk_post_node(state: FolioState) -> dict:
    """Graph node `risk_post`: review the proposal, may veto. Writes: risk_post, activity."""
    assert state.proposal is not None, "risk_post needs a proposal"
    weights = {t.upper(): w for t, w in state.proposal.target_weights.items() if w > 0}
    total = proposal_total(state)
    report, a = build_report(state, "post", weights, total)

    risky = [t for t in weights if t != CASH]
    market = load_market(risky) if risky else None
    changes, reasons, extra = concentration_veto_changes(weights, holdings_rows(market), fund_set(risky))
    kind = "risk" if changes else "suitability"
    constraint_ids: list[str] = []
    if not report.suitability.passed:
        tolerance = drawdown_tolerance(state.profile, state.constraints)
        worst = max(a.max_drawdown, a.stress.portfolio_loss)
        ids = drawdown_constraint_ids(state.constraints)
        suit_veto = suitability_veto(report.suitability, tolerance, ids, target=drawdown_target(tolerance, worst))
        changes += suit_veto.required_changes
        reasons.append(
            f"historical worst loss {worst:.0%} exceeds the stated tolerance of {tolerance:.0%}"
            + (" (estimated)" if a.estimated else "")
        )
        constraint_ids = ids

    veto = (
        Veto(kind=kind, reason="; ".join(reasons), constraint_ids=constraint_ids, required_changes=changes)
        if changes
        else None
    )
    verdict = AgentFinding(
        agent=AgentName.RISK,
        severity=Severity.WARNING if veto else Severity.INFO,
        title=(f"Proposal vetoed (round {state.negotiation_round}): " + "; ".join(reasons))
        if veto
        else f"Proposal approved by Risk (round {state.negotiation_round})",
        detail=("Required changes: " + "; ".join(changes) + ".") if veto else "",
        sources=[rm.tool_source("post-proposal review: look-through cap and suitability")],
    )
    findings = [*report.findings, *extra]
    report = report.model_copy(update={"veto": veto, "findings": findings})
    return {"risk_post": report, "activity": [verdict, *findings]}
