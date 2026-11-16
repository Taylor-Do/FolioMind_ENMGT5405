# AI Disclosure and Running Log

Required for the report and individual reflections. Add an entry whenever you use an AI tool for
code, text or design, and whenever you fix a failure it caused.

## Summary (fill in before submission)

<!-- Which AI tools the team used, for what, and how outputs were checked. -->

## Log

| Date | Person | Tool | What it was used for | Problem / failure | How it was fixed |
|---|---|---|---|---|---|
| 2026-11-09 | Taylor | Claude Code | Generated the initial scaffold (folder structure, schemas, placeholder graph, CI, docs) | | Reviewed and tested by Taylor |
| 2026-11-11 | Lakshmi Anupama Tamarapalli | OpenAI Codex | Implemented Merge #2 data clients, cache/retries, offline examples, universe, peers, tests and documentation | Initial pytest temporary directory was inaccessible in the Windows sandbox; no provider credentials for genuine captures | Used a workspace-local pytest base temp; labeled all illustrative examples as placeholders and documented the live capture command; tested mocked providers and network-blocked replay |

| 2026-11-11 | Lakshmi Anupama Tamarapalli | OpenAI Codex | Python 3.11 CI verification and genuine Yahoo capture | Other providers lack local credentials/contact User-Agent | Kept unavailable examples labeled; capture output suppresses provider errors and secrets; replay checked with sockets blocked |

| 2026-11-11 | Lakshmi Anupama Tamarapalli | OpenAI Codex | Diagnosed SEC recorder configuration and added sanitized error reporting plus SEC-only capture | User-Agent loaded correctly but retained an example-domain contact, so both calls were rejected before HTTP | Preserved contact validation and exposed only allowlisted diagnostics; after local contact correction both SEC endpoints returned HTTP 200 and were captured; verified offline replay and regression tests |

| 2026-11-11 | Lakshmi Anupama Tamarapalli | OpenAI Codex | Final local review against CONTRIBUTING and Merge #2 scope; clarified README provenance and wrote Taylor handoff | Genuine recordings remain unavailable for three providers without keys | Explicitly documented the six illustrative responses and outstanding live verification; reran Python 3.11 checks and blocked-network demo |

| 2026-11-12 | Max Charles | Claude (Cowork) | Merge #3: drafted risk_metrics.py, exposure.py, suitability.py and their unit tests (hand-computed expectations) from the design spec; reviewed teammates' interfaces | Package index blocked in the AI sandbox, so the pinned environment could not be installed there; spec (7%) and config (10%) disagreed on the concentration threshold | Ran the new tests with a minimal pytest stand-in on Python 3.13, then reran the full suite and ruff locally on Python 3.11 before the PR; added a 7% warning key to config and kept 10% as the cap |

| 2026-11-15 | Nishitha Bodipati | Claude (Claude Code session) | Merge #4: drafted filings.py (XBRL fiscal-year series with accession provenance; Piotroski, Altman, Beneish, ROIC, accruals; 10-K Item 1A extraction and year-over-year diff), valuation.py (3-scenario DCF, reverse DCF with base rate, sensitivity grid, rule-based view), the offline evidence bundle, recording script and tests | A hand-computed test showed ROA for the earliest year used year-end instead of opening assets; SEC Archives were unreachable from the AI sandbox, so 10-K risk-factor parsing could only be tested on SEC-shaped HTML | Added an opening-balance lookup and reran tests; checked Apple FY2026 figures against the 10-K (revenue, net income, debt components); risk factors to be recorded live with scripts/record_equity_cassette.py and reviewed before commit. A second review pass found and fixed: a crash when revenue is missing, nested retries on 10-K downloads, empty parses being cached, missing debt/cash silently treated as zero, gap years treated as one step, LLM overrides able to change filing facts, a recorder that could overwrite cassette entries other tests depend on, config appended to the shared thresholds file (moved to config/valuation.yaml) and a non-JSON date in the evidence bundle; each has a regression test. A third pass ran the risk-factor parser on 51 real 10-Ks (edgartools test fixtures): it initially missed or mis-split several layouts (Amazon title-case headings, IBM/Chevron/Union Pacific inline headings, ExxonMobil labels, Microsoft caps categories and sub-headings, NVIDIA summary, bold intros, Citi/Morgan Stanley sections without Item 1A, page footers) and overwrote a risk's body with a category intro; rewrote the classifier around document structure (49/51 filings, the two misses correctly unavailable), added body-text matching for rewritten headings, verified Apple FY2015-2025 revenue against published figures, fuzzed the DCF (5,000 cases) and parser (3,000 documents), and made the recorder restore offline mode |

| 2026-11-11 | Anastasia Patrikiadou | Claude (Claude Code) | Drafted app/engines/cashflow.py (emergency reserve, near-term purchase buckets, investable capital, monthly surplus) and tests with hand-computed values | | Reviewed the arithmetic against spec §3.5.5; ran ruff and the full pytest suite before committing |

| 2026-11-15 | Anastasia Patrikiadou | Claude (Claude Code) | Drafted app/engines/tax.py (rates from config, short/long-term holding period, highest-cost-first lot selection with Schedule D netting, per-dollar sell cost theta, "wait N days" warnings, tax-loss harvesting with wash-sale check) and tests with hand-computed values; added 2026 ordinary brackets and standard deductions to config/tax_rates.yaml | First draft sold lots lowest-tax-per-dollar first instead of the spec's highest-cost-first; the AI-supplied 2026 bracket figures came from model knowledge, not a cited source | Switched back to highest-cost-first as the spec (and teammates) expect, with a test where the two orders differ; checked all 30 bracket, deduction and LTCG figures against IRS Rev. Proc. 2025-32 (all matched) and cited it in the config |

| 2026-11-15 | Anastasia Patrikiadou | Claude (Claude Code) | Drafted app/tools/black_litterman.py (Ledoit-Wolf covariance, market-implied prior, Views to P/Q, Idzorek confidences via PyPortfolioOpt, posterior) and tests against the closed-form formula; pinned pyportfolioopt and scikit-learn | A hand-computed test expectation was wrong (w.Pi summed incorrectly); spec caps views at 5%/0.6 but shared config says 15%/0.8 | Recomputed by hand and confirmed the code was right; kept config caps by my decision (to raise with the team); checked that the closed form and the Idzorek "confidence = fraction of the way" property hold exactly in tests |

| 2026-11-15 | Anastasia Patrikiadou | Claude (Claude Code) | Drafted app/tools/optimize.py (cvxpy mean-variance from current holdings with per-account positions, turnover and tax costs, position/exclusion/liquidity/asset-class/income/CVaR/look-through/turnover/tax-budget constraints, soft-constraint slack, satisfied/binding/relaxed labels, minimal conflicting set when infeasible, minimum-trade rounding) and tests against hand-derived optima | A test caught a floating-point bug in historical CVaR: (1 - 0.95) * 100 rounds up to 6 tail scenarios instead of 5 | Rounded before taking the ceiling; the CVaR test (5 of 100 scenarios) now matches the hand value exactly |

## Runtime AI (inside FolioMind)

<!-- Which agents call an LLM, which model (config/models.yaml), and what guardrails check them
     (sanitizer, verifier, constraint checker, Risk veto). -->
