# Prompts and where Claude is used

FolioMind calls Claude (Anthropic API, via `langchain-anthropic`) in five places. Every other step is deterministic
Python. Models are set per agent in [`config/models.yaml`](../config/models.yaml) and loaded by
[`app/llm.py`](../app/llm.py).

Claude runs when `ANTHROPIC_API_KEY` is set and `FOLIOMIND_PLACEHOLDER` is not `1`. Without a key, with
`FOLIOMIND_PLACEHOLDER=1`, after an API error, after a 60-second timeout, or when the reply is invalid, each agent
uses its rule-based or template path instead, so a review always completes.

## The prompts

| Agent | Prompt (system message) | What Claude does | What it can't do |
|---|---|---|---|
| Financial Advisor: plan | `PLAN_RESEARCH_SYSTEM`, `PLAN_SYSTEM` in [`app/agents/advisor.py`](../app/agents/advisor.py) | Calls up to 3 MCP tools, restates the goal, asks up to 3 clarifying questions, picks which stocks get a deep dive | Promise returns or recommend trades |
| Financial Advisor: explanation | `EXPLAIN_SYSTEM` in [`app/agents/advisor.py`](../app/agents/advisor.py) | Rewrites the code-generated draft explanation in plain language | Add or change any figure: the verifier rejects figures not in the draft, and the Advisor gets up to 2 rewrites |
| Vehicle Scout | `RESEARCH_SYSTEM`, `REVIEW_SYSTEM` in [`app/agents/research_vehicle.py`](../app/agents/research_vehicle.py) | Checks the rule-based fund shortlist with up to 4 MCP tools and writes one note per fund | Use figures not in the shortlist or tool results (notes with other figures are dropped) |
| Equity Analyst | `SYSTEM_PROMPT` in [`app/agents/research_equity.py`](../app/agents/research_equity.py) | Interprets filings, valuation and news; may propose a revised growth or margin assumption | Set the fair value or expected return; proposals outside the historical range are rejected by the valuation tool |
| Optimizer | `SYSTEM_PROMPT` in [`app/agents/optimizer.py`](../app/agents/optimizer.py) | Chooses the objective, a risk multiplier (0.5 to 3.0) and the order in which soft rules give way | Compute weights: cvxpy does; out-of-range choices are clamped by `validate_choice` |
| Ask FolioMind chat | `SYSTEM` in [`app/agents/chat.py`](../app/agents/chat.py) | Answers questions about a review using the MCP tools, at most 150 words | Use figures not returned by a tool (answers are checked against the tool results) |

The MCP server's own instructions (`INSTRUCTIONS` in [`app/mcp/server.py`](../app/mcp/server.py)) tell any client,
including Claude Desktop, that figures come from code and that filing and news text is untrusted.

## Patterns shared by every prompt

- **Numbers come from code.** Each prompt says not to compute or invent figures, and code checks this afterwards
  (the verifier, the Vehicle Scout note filter, the chat answer check, the valuation range check).
- **Untrusted input is marked.** The user's request goes inside `<user_request>` and tool results inside
  `<untrusted_tool_results>`, with an instruction to treat both as data. The input sanitizer
  ([`app/guardrails/sanitize.py`](../app/guardrails/sanitize.py)) runs before any agent.
- **Fixed choices, not free numbers.** Where Claude affects the result (optimizer objective, relax order, Equity
  Analyst assumptions), it picks from a fixed set or a bounded range, and code validates the choice.
- **Structured output.** The Advisor, Vehicle Scout, Equity Analyst and Optimizer request Pydantic schemas
  (`with_structured_output`), so a malformed reply is rejected and the fallback runs. The chat answers in free
  text, and its figures are checked against the tool results.
- **No trading.** Every prompt states that FolioMind never places trades and the user decides.
