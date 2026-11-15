# Equity research tools (Merge #4)

Owner: Nishitha Bodipati. Deterministic; no LLM. The Equity Analyst agent (Merge #8) interprets these outputs.

## Try it

```bash
python scripts/equity_deep_dive.py AAPL          # offline summary from the genuine SEC/Yahoo recordings
python scripts/equity_deep_dive.py AAPL --json   # full evidence bundle the agent will read
python scripts/record_equity_cassette.py         # live: adds Apple's last two 10-K risk-factor sections
                                                 # (append-only: existing recordings are never replaced)
```

## For teammates

| You | Use | Notes |
|---|---|---|
| Anastasia (optimizer) | `valuation.rule_based_view(result, piotroski)` returns a capped `View` | Use it to test Black-Litterman now; it is also ablation arm A (no-LLM views) |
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

- 10-K risk factors are not yet in the cassette (SEC was unreachable from the build sandbox); run the recorder.
- Risk factors that live in a separate exhibit (annual report) are reported unavailable, not fetched.
- A page footer printed inside a paragraph (rare; seen once in Bank of America) can remain in that body.
- Finnhub signals in the cassette are illustrative and flagged `is_placeholder`.
- Note: `config/thresholds.yaml` caps views at 15% / 0.8 confidence; the design doc said 5% / 0.6. Team to decide.
