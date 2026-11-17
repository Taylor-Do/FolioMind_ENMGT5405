# Equity research (Merge #4 tools, Merge #7 agent)

Owner: Nishitha Bodipati. The tools are deterministic (no LLM). The Equity Analyst node interprets them.

## The Equity Analyst node (`app/agents/research_equity.py`)

For each ticker in `plan.tickers_to_research`:

1. `gather(ticker)` runs every tool (evidence bundle, also printed by `scripts/equity_deep_dive.py`).
2. Claude (`config/models.yaml` `equity_analyst`) reads that evidence and returns a structured
   `AnalystNarrative`: summary, bull and bear cases, up to 4 key risks, an optional revised base-case
   growth / FCF margin with a reason, a confidence adjustment and a one-line view rationale.
3. A proposed base case goes back through `valuation.value_company`. If it is outside the company's history
   the tool rejects it, Claude gets the error and one retry, and after that the history-based defaults stand.
4. The View comes from the final valuation through `rule_based_view`. Claude may only move its confidence
   (-0.15 to +0.10); a Beneish flag or Altman distress lowers it by 0.10 each; config `views` caps it.

Guarantees: every number shown (prices, fair values, scores, the view's expected return) comes from a tool.
Cited risk headings must match the filing (others are dropped and logged). Filing text goes through
`app/guardrails/sanitize.py` and is fenced as `<untrusted_filing_text>` in the prompt. Without an LLM
(`FOLIOMIND_PLACEHOLDER=1`, no `ANTHROPIC_API_KEY`, or a model error) the same report is built from
templates, so CI and the offline demo always run. Tickers without data get an honest "unavailable" report.

Robustness (each item has a regression test in `tests/test_equity_agent.py`):

- Model output is validated and bounded before use: non-finite numbers become 0/None, text fields are cut
  to fixed lengths and stripped of markdown links and HTML (the dashboard renders markdown), at most 4
  unique key risks. `None` or malformed output, errors and calls over 60 s fall back to the template.
- A View's expected return and confidence are always finite and capped; a non-positive fair value gives
  no view instead of a crash.
- Provider data is checked section by section: a bad price, share count, beta, rate, malformed source
  metadata or a failing tool marks only that part unavailable. Implausible beta (outside -0.5 to 3.5) or
  risk-free rate (outside -1% to 20%) is replaced by a labeled default. Banks and insurers get no DCF.
- Tickers are normalized (trimmed, upper case, blanks and duplicates removed); one failing ticker never
  stops the graph.
- Number grounding: every number in the model's summary, bull/bear cases, risk notes and view rationale
  must match a value in the evidence (normal rounding allowed). A field with an unsupported number is
  replaced by its template version and logged. This catches made-up figures; it cannot prove a real
  number is used in the right context, which is what the verifier and the user's own reading are for.
- Fuzzed with 2,000 random or hostile model outputs and 14 kinds of malformed provider data: no crash, no
  non-finite or uncapped View, no invented risk heading.

Where things go in `EquityReport` (no schema change): `summary`; `quality`; `valuation`; `risk_factors`
(category marked "new this year" when new in the latest 10-K); `views`; `findings` holds Bull case, Bear
case, What the price implies, Piotroski (failed signals listed), Altman/Beneish warnings, new risk factors,
proposal accepted/rejected, unavailable data, and whether Claude or templates wrote the narrative.

## Try it

```bash
python scripts/equity_deep_dive.py AAPL          # offline summary from the genuine SEC/Yahoo recordings
python scripts/equity_deep_dive.py AAPL --json   # full evidence bundle the agent reads
python scripts/equity_deep_dive.py AAPL --agent  # the agent's EquityReport (Claude if enabled)
python scripts/record_equity_cassette.py         # live: adds Apple's last two 10-K risk-factor sections
                                                 # (append-only: existing recordings are never replaced)
```

## For teammates

| You | Use | Notes |
|---|---|---|
| Anastasia (optimizer) | `valuation.rule_based_view(result, piotroski)` returns a capped `View` | The Equity Analyst's View starts from it. For the design's ablations, arm A (rule-based pipeline) uses no views at all, and the view ablation compares prior-only with the agent's Views |
| Anjana (cards) | `collect_evidence(ticker)` in `app/agents/research_equity.py` | Piotroski signals (itemized), Altman/Beneish components, margin history, sensitivity grid, risk-factor diff; `unavailable` lists fields to show as "unavailable" |
| Taylor (verifier) | `FinancialHistory.sources_for(metrics, years)` | Each `Source.detail` carries the 10-K accession number |
| Max (sanitizer) | Risk-factor bodies are untrusted filing text | Sanitize before they reach an LLM |

## Definitions

- Fiscal-year values come from 10-K facts only; a restated value from a later 10-K replaces the original.
- ROIC = operating income x (1 - effective tax rate) / average (equity + debt - cash - short-term investments).
- Piotroski uses opening total assets for ROA and asset turnover. Altman Z and Beneish M are "not applicable" for SIC 6000-6999.
- DCF: revenue x FCF margin; 5 years at `growth`, 5-year linear fade to terminal growth, Gordon terminal value; CAPM discount rate (settings in `config/valuation.yaml`; view caps stay in `thresholds.yaml` `views`).
- Scenarios come only from the company's history: bear = 20th-percentile growth and lowest 5-year FCF margin; base = 5-year CAGR and median margin; bull = 80th-percentile growth and highest margin.
- `validate_assumptions` rejects LLM-proposed growth or margin outside the historical range by more than 3 points. Overrides may change only growth, FCF margin, discount rate and terminal growth; revenue, net debt and shares always come from the filings, and bear <= base <= bull must hold.
- No DCF for companies whose median FCF margin is not positive (reported as unavailable).
- Missing debt or cash makes a metric unavailable; a company that never tags any debt is treated as debt-free.
- Year-over-year comparisons are matched by date, so a missing fiscal year is never treated as one step.
- Reverse DCF solves for the growth the price implies; the base rate is the share of the company's own 5-year windows that achieved it.
- Risk factors: headings are found from document structure, not punctuation: bold/italic lines, inline bold leads ("Heading: text", "Heading - text"), plain ALL-CAPS group titles, sub-headings kept inside a risk, a "Risk Factors Summary" skipped, bold intro paragraphs dropped, page headers/footers removed. Filings without an Item 1A heading (Citi, Morgan Stanley) are handled through the table of contents. If nothing is recognized the section is reported unavailable and not cached.
- Year-over-year diff: risks are matched by heading, or by body text when the heading was rewritten (body overlap >= 0.35; measured: same risk ~0.53, unrelated <= 0.21).

## Validation on real filings

`python scripts/validate_risk_parser.py <folder>` runs the parser over any folder of 10-K HTML files. On 51
real 10-Ks (2022-2026: Apple, Microsoft, NVIDIA, Alphabet, Amazon, banks, energy, pharma, utilities) it
found 1,597 risk factors in 49 filings with no page headers or footers left in any body. The other two (GE,
Wells Fargo) put their risk factors in a separate annual-report document, so "unavailable" is correct.
Citi's 2023 vs 2025 diff finds the dropped LIBOR risk and treats a rewritten credit-rating heading as reworded.

## Known limits

- Offline recordings cover Apple only. MSFT and NVDA (mid_career persona) show "research unavailable" until
  `python scripts/record_equity_cassette.py AAPL MSFT NVDA` is run on a machine that can reach SEC.
- 10-K risk factors are not yet in the cassette (SEC was unreachable from the build sandbox); same command.
- Risk factors that live in a separate exhibit (annual report) are reported unavailable, not fetched.
- A page footer printed inside a paragraph (rare; seen once in Bank of America) can remain in that body.
- Finnhub signals in the cassette are illustrative and flagged `is_placeholder`.
- Note: `config/thresholds.yaml` caps views at 15% / 0.8 confidence; the design doc said 5% / 0.6. Team to decide.
