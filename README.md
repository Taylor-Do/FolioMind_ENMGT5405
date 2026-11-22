# FolioMind

FolioMind is an AI-powered personal portfolio advisor that tells self-directed investors not just
what to invest in, but how much and why, based on their own finances. A team of LangGraph agents
(Research, Risk & Exposure, Optimizer, Financial Advisor) analyzes holdings, cash flow, accounts and
goals, and the Streamlit dashboard shows every recommendation with its reasoning, its position size,
and the limit that sets it.

> Educational decision support only. FolioMind never places trades; the user makes the final call.

ENMGT 5405 final project. Team: Taylor Do, Lakshmi Anupama Tamarapalli, Max Charles,
Nishitha Bodipati, Anastasia Patrikiadou, Anjana Solipuram.

## Status

The integrated graph supports streaming activity, interactive plan/result approvals and
guardrail blocking. Dashboard v2 adds a what-if lab, baseline evaluation and JSON/CSV exports.
Offline demo runs still include explicitly marked illustrative market assumptions; live model
and provider access depends on configuration. See [dashboard v2 instructions](docs/anjana_dashboard_v2.md).

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add API keys when your part needs them
pytest                        # all green on a fresh clone
streamlit run ui/app.py       # pick a persona, press "Run FolioMind"
```

**Daily market scan.** FolioMind does not rely on a fixed list. The first time the app opens each day it scans the
whole US market in the background (about 1-2 minutes; Yahoo Finance screener): every listed stock above $2B market cap
and 300k average volume, scored within its sector, and every ETF and mutual fund in 46 Morningstar categories (stocks,
bonds, Treasuries, munis, high yield, commodities, real estate, sectors). The best candidates feed the optimizer, and
the top 10 stocks get an Equity Analyst deep dive (cached for the day). Run it by hand with
`python -m app.discovery.scan`. Offline (`FOLIOMIND_OFFLINE=1`, tests, CI) uses the recorded scan in
`data/recorded/discovery_snapshot.json`; `FOLIOMIND_DISCOVERY=0` turns the scan off (curated list only).

**Ask FolioMind and the MCP server.** The **Ask FolioMind** tab answers questions about a review (why, what-if,
goals, taxes, today's scan) by calling FolioMind's MCP tools, and every figure is checked against the tool results.
The Advisor, Vehicle Scout and Equity Analyst also call these tools while they work (logged in the activity feed).
The same server (`python -m app.mcp.server`) works in Claude Desktop and Claude Code; see [docs/mcp.md](docs/mcp.md).

After a review, **Portfolio review (PDF)** and **Agent analysis (PDF)** download LaTeX reports. They need a
LaTeX engine: install [Tectonic](https://tectonic-typesetting.github.io) (one binary; set `FOLIOMIND_LATEX` to use
another engine). Without one, the dashboard offers the `.tex` files to compile in Overleaf.

After a review, open **What-if lab** to compare budget/risk changes or **Evaluation**
to run all six personas and investment baselines. Run the evaluation without the UI:

```bash
python -m eval.harness --output eval/results/latest.json
```

The harness writes JSON and CSV, keeps failed cases in pass-rate denominators and
reports blocked recommendations separately. Recorded results and their limitations
are in [the v2 evaluation report](eval/results/dashboard_v2.json).

## How it fits together

```
sanitize -> cashflow -> advisor_plan -> approve_plan -> exposure -> risk_pre
  -> vehicle_scout -> equity_analyst -> optimizer -> risk_post --veto--> optimizer (max 3 rounds)
  -> constraint_checker -> advisor_explain -> verifier -> approve_recommendation -> END
```

- **`app/schemas/`**: shared data formats (Pydantic). `FolioState` is the one object that flows
  through the graph. These are the contracts between parts.
- **`app/graph/build.py`**: wires the nodes. Each node is `fn(state: FolioState) -> dict` and returns
  only the fields it owns. `activity` (the agent feed) is append-only.
- **`tests/fixtures/personas/`**: sample users. **`tests/fixtures/node_outputs/`**: what each node
  returns for each persona, so you can test your part without running the whole graph.

## Repo layout

| Path | Owner | What |
|---|---|---|
| `app/graph/`, `app/schemas/`, `app/agents/advisor.py`, `app/guardrails/verifier.py`, `app/guardrails/constraint_checker.py`, `app/llm.py` | Taylor | Orchestration & integration |
| `app/data/`, `config/universe.yaml`, `app/agents/research_vehicle.py`, `app/report/peers.py`, `docs/` | Lakshmi | Data & research |
| `app/tools/risk_metrics.py`, `app/tools/exposure.py`, `app/engines/suitability.py`, `app/agents/risk.py`, `app/guardrails/sanitize.py` | Max | Risk & exposure |
| `app/tools/filings.py`, `app/tools/valuation.py`, `app/agents/research_equity.py` | Nishitha | Equity research |
| `app/engines/cashflow.py`, `app/engines/tax.py`, `app/tools/black_litterman.py`, `app/tools/optimize.py`, `app/report/sizing.py`, `app/agents/optimizer.py` | Anastasia | Optimization & finance |
| `ui/`, `app/report/card_builder.py`, `eval/` | Anjana | Dashboard & evaluation |

## Configuration

| File | Purpose |
|---|---|
| `config/models.yaml` | Claude model per agent (override with `FOLIOMIND_MODEL_<AGENT>`) |
| `config/thresholds.yaml` | Position caps, negotiation rounds, view caps, stress scenario |
| `config/tax_rates.yaml` | Simplified tax tables used by the tax engine |
| `config/universe.yaml` | Curated investment list (Lakshmi) |
| `.env` | API keys; `FOLIOMIND_OFFLINE=1` uses recorded data, `FOLIOMIND_PLACEHOLDER=1` uses scaffold data |

## Data sources

yfinance, SEC EDGAR, Finnhub, FRED, Tavily. Clients share caching, retries and offline replay.
Live access depends on provider credentials and endpoint entitlements.

## Docs

- [CONTRIBUTING.md](CONTRIBUTING.md): branches, PRs, merge schedule
- [docs/ai_disclosure.md](docs/ai_disclosure.md): AI tools used and failures fixed
- [eval/iteration_log.md](eval/iteration_log.md): evaluation iterations

## Merge #2 data demo

After installing `requirements.txt`, run from the repository root with your Python 3.11
virtual environment active:

```bash
python -m app.data.demo_mode
```

No `.env`, API keys, SEC contact User-Agent, or network access is needed for replay. The command
forces offline mode, removes provider credentials from its process, and blocks connections and
DNS lookups. It prints JSON for all five clients, derived returns and curated peers without an LLM.
On this Windows workspace, the verified Python 3.11 command is:

```powershell
.cache/venv311/Scripts/python -m app.data.demo_mode
```

Responses in `data/recorded/responses.json` have explicit provenance:

| Provider | Demo responses | Provenance |
|---|---|---|
| Yahoo/yfinance | AAPL adjusted prices, AAPL profile, VTI partial holdings | 3 genuine captures |
| SEC EDGAR | Apple submissions and company facts | 2 genuine captures; HTTP 200 verified |
| Finnhub | AAPL recommendations, price target, insider transactions | 3 illustrative examples |
| FRED | DGS10 and CPIAUCSL observations | 2 illustrative examples |
| Tavily | Apple annual report search | 1 illustrative example |

Genuine captures retain their retrieval timestamps and `is_placeholder: false`. Illustrative
examples have `is_placeholder: true`, no retrieval timestamp, and an explicit explanatory note.
Derived returns inherit the price source; peers come from `config/universe.yaml`. The mixed
cassette demonstrates interfaces; illustrative values are not verified investment research.
Offline coverage is limited to the exact recorded arguments, not the full investment universe.

**Remaining Merge #2 requirement:** capture and validate genuine Finnhub, FRED and Tavily responses
when `FINNHUB_API_KEY`, `FRED_API_KEY` and `TAVILY_API_KEY` become available. Put credentials only
in the ignored local `.env` or process environment. Then run `python -m app.data.record_demo`
to capture accessible responses; unavailable entries retain their existing provenance.
Replay remains usable without these keys.

See [data interfaces](docs/data_interfaces.md) for Max/Nishitha integration examples, caching,
retries, limitations and capture instructions, and [Taylor's handoff](docs/merge2_handoff.md)
for the local review status.
