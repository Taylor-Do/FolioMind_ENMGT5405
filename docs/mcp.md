# FolioMind MCP server

FolioMind exposes its deterministic tools through an MCP server (`app/mcp/server.py`). Every number a tool returns is
computed by code (the same functions the agents use), never by a model. No tool trades or changes anything.

| Group | Tools |
|---|---|
| Market | `market_scan`, `instrument_info`, `price_stats`, `risk_report` |
| Research | `company_financials`, `company_risk_factors`, `analyst_signals`, `news_search` |
| Review | `review_summary`, `explain_choice`, `what_if`, `goal_check`, `estimate_sale_tax`, `projection` |
| Agents | `list_personas`, `run_review` (runs the full multi-agent pipeline) |

## Inside FolioMind

- **Ask FolioMind** (dashboard tab, `app/agents/chat.py`): Claude answers questions by calling these tools through an
  in-process MCP client (`app/mcp/client.py`). Every figure in an answer is checked against the tool results; an
  answer with untraceable figures gets one rewrite, then any remaining ones are flagged. Without Claude, a rule-based
  router calls the same tools.
- **Equity Analyst** (`app/agents/research_equity.py`): with Claude enabled, it may call up to 3 tools
  (`news_search`, `analyst_signals`, `company_risk_factors`, `price_stats`, `market_scan`) before interpreting a
  company. Results join its evidence (fenced as untrusted), so the number check still applies, and every call is
  logged in the activity feed and the agent-analysis PDF.
- **Advisor** (`app/agents/advisor.py`, plan step): before Claude drafts the plan it may call up to 3 tools
  (`market_scan`, `instrument_info`, `company_financials`, `news_search`, `price_stats`), for example today's scan
  for the areas the user leans towards. The results reach the plan prompt sanitized and fenced as untrusted; they
  shape the questions and which candidates get a deep dive, but cannot add stocks to research.
- **Vehicle Scout** (`app/agents/research_vehicle.py`): the shortlist stays deterministic. With Claude enabled, the
  scout then checks it with up to 4 tools (`instrument_info`, `price_stats`, `market_scan`, `news_search`) and adds
  at most one note per candidate. A note with a figure found in neither the shortlist nor the tool results is
  dropped. Notes go to the activity feed; they never change the candidates or the optimizer's views.
- **Not using tools, by design:** Optimizer, Risk, Constraint Checker and Verifier are deterministic math and checks,
  so their results stay repeatable and the fact-check stays independent of any model.

All agents share one tool loop (`research()` in `app/mcp/client.py`): a per-agent allowlist, a call limit, and
errors returned as data. If a tool call or the model fails, the agent carries on without the extra research.

## Claude Desktop / Claude Code

Run from the repository root with the project's virtual environment:

```bash
.venv/bin/python -m app.mcp.server        # stdio transport
```

Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "foliomind": {
      "command": "/absolute/path/to/FolioMind_ENMGT5405/.venv/bin/python",
      "args": ["-m", "app.mcp.server"],
      "cwd": "/absolute/path/to/FolioMind_ENMGT5405"
    }
  }
}
```

Claude Code: `claude mcp add foliomind -- /absolute/path/to/.venv/bin/python -m app.mcp.server` (run from the repo
root). Review tools take a `persona_id` (see `list_personas`) when used outside the dashboard.
