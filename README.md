# FolioMind

FolioMind is an AI-powered personal portfolio advisor that tells self-directed investors not just
what to invest in, but how much and why, based on their own finances. A team of LangGraph agents
(Financial Advisor, Vehicle Scout, Equity Analyst, Risk & Exposure, Optimizer) analyzes holdings, cash
flow, accounts and goals, and the Streamlit dashboard shows every recommendation with its reasoning,
its position size, and the limit that sets it. Claude interprets and explains; deterministic code
computes every number; the user approves the plan and the result.

> Educational decision support only. FolioMind never places trades; the user makes the final call.

ENMGT 5405 final project. Team: Taylor Do, Lakshmi Anupama Tamarapalli, Max Charles,
Nishitha Bodipati, Anastasia Patrikiadou, Anjana Solipuram.

## Status

Feature-complete for the final presentation (Dec 4, 2026). The 14-step graph runs end to end with
streaming activity, two human approvals, a Risk veto loop and a verifier rewrite loop. The dashboard
(v3) has the profile form, an interactive report, a what-if lab, the evaluation tab, PDF reports and
the Ask FolioMind chat. The daily market scan and the MCP server are live. Tests: 793 passed,
6 skipped; ruff clean. Latest evaluation: [Iteration 4](eval/iteration_log.md), the first run with Claude on.

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add API keys when your part needs them
pytest                        # all green on a fresh clone (tests force offline, no Claude)
streamlit run ui/app.py       # pick a persona, press "Run FolioMind"
```

## Run with Docker (for grading)

Requires only Docker. No API keys or network are needed: the image runs in offline replay mode by default.

```bash
docker compose up --build            # then open http://localhost:8501
# or, without compose:
docker build -t foliomind .
docker run --rm -p 8501:8501 foliomind
```

Other commands in the same image:

```bash
docker run --rm foliomind pytest                    # test suite
docker run --rm foliomind python -m eval.baselines  # evaluation baselines
docker run --rm foliomind python -m app.data.demo_mode  # data-layer replay demo
```

To use live data or Claude, copy `.env.example` to `.env`, add your keys and set the `FOLIOMIND_*`
flags. `docker compose` reads `.env` automatically; with plain `docker run`, add `--env-file .env`.
The `.env` file is never copied into the image.
### Run modes

Two flags in `.env` decide what a run uses:

| Mode | `.env` | Needs | What you get |
|---|---|---|---|
| Full (recommended for a demo) | `FOLIOMIND_OFFLINE=0`, `ANTHROPIC_API_KEY=...` | Network, Anthropic key; Finnhub, FRED and Tavily keys for full equity evidence; `SEC_EDGAR_USER_AGENT` | Claude agents, live prices, today's market scan |
| Offline with Claude | `FOLIOMIND_OFFLINE=1`, `ANTHROPIC_API_KEY=...` | Anthropic key | Claude agents on recorded data; risk figures are marked estimates |
| Offline, no Claude (the `.env.example` default without a key) | `FOLIOMIND_OFFLINE=1`, no key or `FOLIOMIND_PLACEHOLDER=1` | Nothing | Rule-based plans and template narratives on recorded data; used by tests and CI |

Claude is used whenever `ANTHROPIC_API_KEY` is set, unless `FOLIOMIND_PLACEHOLDER=1`. If a model call fails,
times out (60 s) or returns invalid output, that agent falls back to its rule-based path and the review
still completes. The activity feed shows whether the Advisor's plan and explanation and the Optimizer's
setup came from Claude or from rules. Where Claude is used and its prompts:
[docs/prompts.md](docs/prompts.md).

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
reports blocked recommendations separately. The latest recorded results are
[`eval/results/latest_claude.json`](eval/results/latest_claude.json) (Iteration 4, Dec 1, with Claude, offline
data) and [`eval/results/latest.json`](eval/results/latest.json) (Iteration 3, the same run without Claude);
[`dashboard_v2.json`](eval/results/dashboard_v2.json) is Iteration 1b, kept for comparison. Every
iteration, what changed and what it fixed is in [eval/iteration_log.md](eval/iteration_log.md).

## How it fits together

### Architecture overview

```mermaid
flowchart TB
    subgraph UI["You: Streamlit dashboard (ui/)"]
        form["Profile form"] ~~~ approve["Plan and result approval"] ~~~ report["Report, what-if, PDFs"] ~~~ chat["Ask FolioMind chat"]
    end
    subgraph ORCH["Orchestration: LangGraph pipeline (app/graph/)"]
        agents["Agents: Financial Advisor, Vehicle Scout, Equity Analyst, Risk & Exposure, Optimizer"]
        guards["Guardrails: sanitizer, constraint checker, verifier, 2 human approvals"]
    end
    subgraph TOOLS["Tools: deterministic code (app/tools/, app/engines/)"]
        t["Cash flow, tax, risk and 2022 replay, Black-Litterman, cvxpy optimizer, DCF and filings, sizing"]
    end
    subgraph DATA["Data: free sources, cached (app/data/, app/discovery/)"]
        d["Yahoo Finance, SEC EDGAR, FRED, Finnhub, Tavily, daily market scan, offline recordings"]
    end
    claude["Claude (Anthropic API): reads, interprets, explains; picks from fixed options"]
    mcp["FolioMind MCP server: 16 read-only tools (app/mcp/)"]
    UI <--> ORCH
    ORCH <--> TOOLS
    TOOLS <--> DATA
    agents <--> claude
    agents <--> mcp
    chat <--> mcp
    mcp <--> TOOLS
```

### Detailed block diagram

Every step of the pipeline, the code module behind it, the two loops, the two human pauses, and what goes in
and out. Dark blocks call Claude; thick-bordered blocks are guardrails; dashed hexagons are human approvals;
blue blocks are external services; plain blocks are deterministic code.

![FolioMind detailed block diagram](docs/architecture.png)

<details>
<summary>Mermaid source (also in <code>docs/architecture.mmd</code>; edit there and re-render)</summary>

```mermaid
flowchart TB
    classDef claude fill:#331B0D,stroke:#331B0D,color:#FAF7F0
    classDef code fill:#FFFDF8,stroke:#A89C86,color:#331B0D
    classDef guard fill:#FFFDF8,stroke:#8C7753,stroke-width:3px,color:#331B0D
    classDef human fill:#F1EBDF,stroke:#8C7753,stroke-width:2px,stroke-dasharray:5 3,color:#331B0D
    classDef ext fill:#E8EEF4,stroke:#5B7083,color:#1B2A38
    classDef term fill:#F1EBDF,stroke:#331B0D,color:#331B0D

    subgraph IN["Dashboard input"]
        direction LR
        form["Profile form<br/>ui/profile_form.py<br/>goals, loss limit,<br/>preferences, amount"]
        persona["Example investor<br/>accounts and holdings<br/>tests/fixtures/personas/"]
        rules["Constraints<br/>hard and soft rules"]
        form ~~~ persona ~~~ rules
    end

    subgraph PIPE["LangGraph pipeline"]
        direction TB
        subgraph S1["① Intake"]
            direction LR
            n1["1 · sanitize<br/>guardrails/sanitize.py<br/>prompt-injection check"]
            n2["2 · cashflow<br/>engines/cashflow.py<br/>safe amount to invest"]
            n3["3 · advisor_plan<br/>Financial Advisor<br/>goal, questions,<br/>stocks to research"]
            n4{{"4 · approve_plan<br/>human pause"}}
            stop(["Stopped<br/>by the user"])
            n1 --> n2 --> n3 --> n4
            n4 -->|stop| stop
        end
        subgraph S2["② Research and risk"]
            direction LR
            n5["5 · exposure<br/>tools/exposure.py<br/>look-through by fund,<br/>sector, employer"]
            n6["6 · risk_pre<br/>risk_metrics.py<br/>suitability.py<br/>volatility, 2022 replay"]
            n7["7 · vehicle_scout<br/>tools/vehicle_scout.py<br/>fund shortlist,<br/>Claude review"]
            n8["8 · equity_analyst<br/>filings.py · valuation.py<br/>filing scores, DCF,<br/>10-K changes"]
            n5 --> n6 --> n7 --> n8
        end
        subgraph S3["③ Optimize and negotiate"]
            direction LR
            n9["9 · optimizer<br/>Claude picks objective, relax order<br/>black_litterman.py · optimize.py · tax.py<br/>cvxpy: tax, turnover, CVaR, 2022 limit"]
            n10["10 · risk_post<br/>re-tests the proposal<br/>accept or veto"]
            n9 --> n10
            n10 -->|"veto, up to 3 rounds"| n9
        end
        subgraph S4["④ Check, explain, approve"]
            direction LR
            n11["11 · constraint_checker<br/>every hard and soft rule"]
            n12["12 · advisor_explain<br/>sizing.py · peers.py<br/>Claude rewrites the draft"]
            n13["13 · verifier<br/>every figure traced<br/>to a source"]
            n14{{"14 · approve_recommendation<br/>human pause"}}
            done(["Decision logged<br/>no trades placed"])
            n11 --> n12 --> n13 --> n14 --> done
            n13 -->|"unsupported figure,<br/>up to 2 rewrites"| n12
        end
        S1 ==>|"plan approved"| S2
        S2 ==>|"exposure, risk, shortlist, equity views"| S3
        S3 ==>|"accepted, or rounds used up"| S4
    end

    subgraph OUT["Dashboard results"]
        direction LR
        feed["Live activity feed<br/>every agent step"]
        cards["Approval cards<br/>both human pauses"]
        report["Report · what-if lab<br/>evaluation tab"]
        pdf["PDF reports<br/>app/report/latex.py"]
        chat["Ask FolioMind chat<br/>app/agents/chat.py"]
        feed ~~~ cards ~~~ report ~~~ pdf ~~~ chat
    end

    subgraph SVC["AI services"]
        direction LR
        claude["Claude · Anthropic API<br/>config/models.yaml<br/>reads, interprets, explains;<br/>picks from fixed options,<br/>never sets a number"]
        mcp["FolioMind MCP server<br/>app/mcp/ · 16 read-only tools<br/>market_scan · price_stats<br/>company_financials<br/>news_search · what_if<br/>goal_check · projection ..."]
        claude ~~~ mcp
    end

    subgraph DATA["Data sources"]
        direction LR
        yf["Yahoo Finance<br/>prices, profiles,<br/>fund holdings"]
        sec["SEC EDGAR<br/>XBRL facts,<br/>10-K text"]
        fred["FRED<br/>10-year Treasury"]
        fh["Finnhub<br/>analyst, insider"]
        tv["Tavily<br/>news"]
        scan["Daily market scan<br/>app/discovery/"]
        rec["Recorded responses<br/>data/recorded/"]
        yf ~~~ sec ~~~ fred ~~~ fh ~~~ tv ~~~ scan ~~~ rec
    end

    IN ==>|"profile, accounts, constraints, request"| PIPE
    PIPE ==>|"live events, approval pauses, final recommendation"| OUT
    PIPE -.->|"Advisor, Vehicle Scout, Equity Analyst, Optimizer:<br/>Claude calls and MCP tool calls"| SVC
    OUT -.->|"chat questions"| SVC
    PIPE -->|"prices, filings, scan"| DATA
    SVC -->|"tool results"| DATA

    class n3,n7,n8,n9,n12,chat,claude claude
    class n2,n5,n6,form,persona,rules,feed,report,pdf code
    class n1,n10,n11,n13 guard
    class n4,n14,cards human
    class mcp,yf,sec,fred,fh,tv,scan,rec ext
    class stop,done term
```

</details>

### The pipeline

```
sanitize -> cashflow -> advisor_plan -> approve_plan -> exposure -> risk_pre
  -> vehicle_scout -> equity_analyst -> optimizer -> risk_post --veto--> optimizer (max 3 rounds)
  -> constraint_checker -> advisor_explain -> verifier --unsupported figure--> advisor_explain (max 2 rewrites)
  -> approve_recommendation -> END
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
| `config/models.yaml` | Claude model for each agent that uses one (override with `FOLIOMIND_MODEL_<AGENT>`) |
| `config/thresholds.yaml` | Position caps, negotiation rounds, view caps, stress scenario |
| `config/tax_rates.yaml` | Simplified tax tables used by the tax engine |
| `config/universe.yaml` | Curated investment list (Lakshmi) |
| `config/risk_assumptions.yaml`, `config/market_assumptions.yaml`, `config/valuation.yaml` | Stress, market and valuation assumptions |
| `.env` | API keys; `FOLIOMIND_OFFLINE=1` uses recorded data only; `FOLIOMIND_PLACEHOLDER=1` turns Claude off (see Run modes) |

## Data sources

yfinance, SEC EDGAR, Finnhub, FRED, Tavily. Clients share caching, retries and offline replay.
What each source is used for, which keys it needs, and what the offline recordings cover:
[docs/data_sources.md](docs/data_sources.md).

## Docs

- [docs/prompts.md](docs/prompts.md): where Claude is used, its prompts, and what code checks
- [docs/data_sources.md](docs/data_sources.md): data sources, keys and offline recordings
- [docs/mcp.md](docs/mcp.md): the MCP server and its tools
- [docs/optimizer.md](docs/optimizer.md), [docs/equity_research.md](docs/equity_research.md): optimizer and Equity Analyst design
- [docs/data_interfaces.md](docs/data_interfaces.md): data client contracts, the offline data demo, recording new responses
- [docs/ai_disclosure.md](docs/ai_disclosure.md): AI tools the team used and failures fixed
- [eval/iteration_log.md](eval/iteration_log.md): evaluation iterations
- [CONTRIBUTING.md](CONTRIBUTING.md): branches, PRs, merge schedule

## Offline data demo

`python -m app.data.demo_mode` replays all five data clients from the recorded cassette with the network
blocked, no keys and no LLM. Details and how to record new responses: [docs/data_interfaces.md](docs/data_interfaces.md).
