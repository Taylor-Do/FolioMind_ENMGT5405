"""PDF reports (app/report/latex.py): escaping, content, and compiling when an engine is installed."""

from functools import cache

import pytest

from app.fixtures import list_personas, load_persona
from app.graph.build import run
from app.report import insights as ins
from app.report import latex

HAS_ENGINE = latex.find_engine() is not None


@cache
def final(pid: str):
    return run(load_persona(pid))


@cache
def review(pid: str) -> str:
    return latex.portfolio_review_tex(final(pid), ins.comparison(final(pid)))


@cache
def agents(pid: str) -> str:
    return latex.agent_analysis_tex(final(pid))


def test_escape_special_characters_and_symbols():
    assert latex.esc("50% of $1,000 & A_B #1 {x}") == r"50\% of \$1,000 \& A\_B \#1 \{x\}"
    assert latex.esc("✓ met → next") == r"\checkmark{} met $\rightarrow$ next"
    assert latex.esc("rocket 🚀") == "rocket "  # symbols the fonts cannot show are dropped
    assert latex.esc("a/b") == r"a/\allowbreak{}b"
    assert latex.esc(None) == ""
    assert latex.usd(-1234.5) == r"-\$1,234" and latex.pct(0.1234) == r"12.3\%"


@pytest.mark.parametrize("pid", list_personas())
def test_review_contains_the_recommendation_and_every_trade(pid):
    state, tex = final(pid), review(pid)
    assert tex.startswith(r"\documentclass") and tex.rstrip().endswith(r"\end{document}")
    assert latex.esc(state.recommendation.headline) in tex
    for t in state.proposal.trades:
        assert rf"\textbf{{{t.ticker}}}" in tex and latex.usd(t.dollars) in tex
    for section in (
        "Recommendation",
        "How we got here",
        "Each position",
        "Alternatives that were not recommended",
        "Where this could lead",
        "Taxes",
    ):
        assert rf"\section{{{section}}}" in tex


@pytest.mark.parametrize("pid", list_personas())
def test_agent_analysis_has_a_section_per_agent(pid):
    tex = agents(pid)
    for title in (
        "Input sanitizer",
        "Cash-flow engine",
        "Advisor: plan",
        "Exposure analysis",
        "Risk agent",
        "Vehicle Scout",
        "Equity Analyst",
        "Portfolio Optimizer",
        "Constraint checker",
        "Advisor: explanation",
        "Fact-checking verifier",
        "Human approvals",
    ):
        assert rf"\section{{{title}}}" in tex
    state = final(pid)
    assert all(latex.esc(f.title) in tex for f in state.activity)


def test_blocked_recommendation_is_flagged_in_the_review():
    from app.schemas import ApprovalRecord, Veto

    state = final("mid_career")
    veto = Veto(kind="suitability", reason="test: worst loss above tolerance")
    blocked = ApprovalRecord(step="recommendation", status="rejected", note="Blocked by guardrails: test veto")
    state = state.model_copy(
        update={
            "risk_post": state.risk_post.model_copy(update={"veto": veto}),
            "approvals": [*state.approvals, blocked],
        }
    )
    tex = latex.portfolio_review_tex(state, ins.comparison(final("mid_career")))
    assert "Recommendation not approved" in tex and "Veto still standing" in tex


def test_missing_engine_raises_a_clear_error(monkeypatch):
    monkeypatch.setenv("FOLIOMIND_LATEX", "/nonexistent/latex-engine")
    with pytest.raises(latex.LatexUnavailable):
        latex.compile_pdf(r"\documentclass{article}\begin{document}x\end{document}")


@pytest.mark.skipif(not HAS_ENGINE, reason="no LaTeX engine installed (CI); the .tex is still tested above")
@pytest.mark.parametrize("pid", ["new_grad", "cash_constrained"])
def test_both_reports_compile_to_pdf(pid):
    for tex in (review(pid), agents(pid)):
        pdf = latex.compile_pdf(tex)
        assert pdf.startswith(b"%PDF") and len(pdf) > 20_000


def _with_shortlist(state):
    from app.schemas import AgentName, CandidateInstrument, VehicleShortlist, View

    why = (
        "Broad developed and emerging market equity. Indicative expense ratio: {fee}. Tax efficiency, liquidity and "
        "account-specific efficiency are not measured here."
    )
    shortlist = VehicleShortlist(
        gaps=["international_equity"],
        candidates=[
            CandidateInstrument(
                ticker="VXUS",
                name="Vanguard Total International Stock ETF",
                asset_class="international_equity",
                expense_ratio=0.0005,
                fills_gap="international_equity",
                rationale=why.format(fee="0.05%"),
            ),
            CandidateInstrument(
                ticker="IXUS",
                name="iShares Core MSCI Total International Stock ETF",
                asset_class="international_equity",
                expense_ratio=0.0007,
                fills_gap="international_equity",
                rationale=why.format(fee="0.07%"),
            ),
        ],
        views=[
            View(
                id="scout-vxus",
                kind="absolute",
                long=["VXUS"],
                expected_return=0.01,
                confidence=0.4,
                rationale="Fills the international equity gap at the lowest fee.",
                source_agent=AgentName.VEHICLE_SCOUT,
            )
        ],
    )
    return state.model_copy(update={"vehicle_shortlist": shortlist})


@pytest.mark.skipif(not HAS_ENGINE, reason="no LaTeX engine installed")
def test_nothing_runs_past_the_page_margins():
    for state in (final("employer_concentrated"), _with_shortlist(final("new_grad"))):
        for tex in (latex.portfolio_review_tex(state), latex.agent_analysis_tex(state)):
            _, log = latex.compile_with_log(tex)
            assert latex.overfull_boxes(log) == [], "content runs into the margin"
