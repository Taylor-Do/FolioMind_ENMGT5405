# Contributing to FolioMind

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
pytest
```

## Branches

- Branch from `main` and name it `feat/<name>-<part>`, e.g. `feat/max-risk-tools`.
- Commit to your branch every day. Merge only on your scheduled date (below), unless a small fix is needed sooner.
- Before opening a PR: `git fetch origin && git rebase origin/main`, then rerun `pytest`.

## Pull requests

- Work on your branch and open a PR into `main`. **No approval is needed**: you can merge your own PR
  whenever you are ready.
- CI (pytest + ruff) runs on every PR. Make sure it is green before you merge.
- Optional: ask the person whose part depends on yours to look it over. They are the most likely to
  catch format mismatches.
- Fill in the PR template checklist.
- Before pushing: `ruff check . && ruff format . && pytest`.

## Shared data formats (`app/schemas/`)

These are the contracts between parts. **Do not edit them in a feature PR.** Open a separate small PR
that changes only `app/schemas/` (plus fixtures if needed), and tag the teammates whose parts use the
models you changed so they know about it. Merge it yourself once CI passes.

If a field you need is missing, open that small PR early. Don't work around it with extra keys
(models reject unknown fields).

## Replacing your placeholder

1. Find your node in `app/graph/build.py` (`NODES`) and its function in your module.
2. Keep the **function name and signature**: `def my_node(state: FolioState) -> dict`.
3. Return only the state fields your node owns (see the comments in `app/schemas/state.py`), plus at
   least one `AgentFinding` in `activity`.
4. Put the real logic in your `tools/` / `engines/` modules; keep the node thin.
5. Attach `Source`s to every number you produce. The verifier relies on them.
6. Use `app.llm.get_llm("<agent>")` for model calls; never hard-code model names.
7. Data clients must honor `app.config.offline_mode()` so CI and the demo never need the network.
8. If your output changes, run `python scripts/regen_node_fixtures.py` and commit the updated fixtures.

## Merge schedule (Nov 9 – Nov 22)

| # | Date | Owner | Branch | What merges |
|---|---|---|---|---|
| 1 | Mon Nov 9 | Taylor | `feat/taylor-scaffold` | Initial `main`: structure, schemas, placeholder graph, CI |
| 2 | Wed Nov 11 | Lakshmi | `feat/lakshmi-data` | API clients, caching, offline mode, `universe.yaml` v1, peers |
| 3 | Thu Nov 12 | Max | `feat/max-risk-tools` | Risk metrics, look-through exposure, overlap, job risk, 2022 stress, suitability |
| 4 | Fri Nov 13 | Nishitha | `feat/nishitha-equity-tools` | EDGAR parsing, quality scores, DCF + reverse DCF, risk factors |
| 5 | Sat Nov 14 | Anastasia | `feat/anastasia-optimizer` | Cash-flow + tax engines, Black–Litterman, cvxpy optimizer, sizing |
| 6 | Sun Nov 15 | Anjana | `feat/anjana-dashboard-v1` | Dashboard layout, card builder, 6 test personas |
| 7 | Mon Nov 16 | Lakshmi | `feat/lakshmi-vehicle-scout` | Vehicle Scout agent node |
| 8 | Tue Nov 17 | Nishitha | `feat/nishitha-equity-agent` | Equity Analyst agent node |
| 9 | Wed Nov 18 | Anastasia | `feat/anastasia-optimizer-agent` | Optimizer agent node |
| 10 | Thu Nov 19 | Max | `feat/max-risk-agent` | Risk agent nodes (pre/post, vetoes), input sanitizer |
| 11 | Fri Nov 20 | Taylor | `feat/taylor-integration` | Advisor, negotiation loop, verifier, constraint checker, approvals; first full run |
| 12 | Sun Nov 22 | Anjana | `feat/anjana-dashboard-v2` | Full dashboard, what-if lab, eval harness; tag `v0.1` |

Feature freeze Dec 1. Submission Dec 4.

## Running log

Keep notes on the AI tools you used and any failures you fixed in `docs/ai_disclosure.md`.
The report and your individual reflection both require them.
