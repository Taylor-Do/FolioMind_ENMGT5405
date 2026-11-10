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

**Scaffold (Merge #1).** The full graph runs end to end with **placeholder data**. Each part replaces
its placeholder on its scheduled merge date (see [CONTRIBUTING.md](CONTRIBUTING.md)).

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add API keys when your part needs them
pytest                        # all green on a fresh clone
streamlit run ui/app.py       # pick a persona, press "Run FolioMind"
```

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

yfinance, SEC EDGAR, Finnhub, FRED, Tavily. All free; all cached, with an offline demo mode.

## Docs

- [CONTRIBUTING.md](CONTRIBUTING.md): branches, PRs, merge schedule
- [docs/ai_disclosure.md](docs/ai_disclosure.md): AI tools used and failures fixed
- [eval/iteration_log.md](eval/iteration_log.md): evaluation iterations
