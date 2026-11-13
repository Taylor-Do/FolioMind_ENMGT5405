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

## Runtime AI (inside FolioMind)

<!-- Which agents call an LLM, which model (config/models.yaml), and what guardrails check them
     (sanitizer, verifier, constraint checker, Risk veto). -->
