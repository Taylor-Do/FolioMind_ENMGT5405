# Evaluation Iteration Log

One entry per evaluation iteration. Owner: Anjana Solipuram (everyone contributes).

Iterations 1a and 1b are the two halves of Iteration 1: the first end-to-end run, then the first harness run.

## Template

### Iteration N (YYYY-MM-DD)
- **Change tested:** <!-- what changed since the last iteration (commit / PR) -->
- **Personas / cases run:** <!-- e.g. all 6 personas + adversarial set -->
- **Baselines compared:** <!-- rule-based, single agent, target-date fund -->
- **Metrics:** <!-- constraint violations, verifier pass rate, stress loss vs tolerance, turnover, tax cost, latency, cost -->
- **Results:**
- **Failures found:**
- **Fix / next step:**

---

### Iteration 0 (2026-11-09)
- **Change tested:** Scaffold with placeholder nodes (Merge #1)
- **Personas / cases run:** `new_grad`, `mid_career`
- **Results:** Graph runs end to end; all outputs are placeholder data. No real evaluation yet.

### Iteration 1a (2026-11-18): first full end-to-end run
- **Change tested:** Merge #12 (`feat/taylor-integration`): real Advisor planner and explainer, verifier -> Advisor
  regeneration loop, streaming, on top of every real node (#2 to #11 merged, Risk agent and sanitizer included).
- **Personas / cases run:** all 6 personas, offline mode (`FOLIOMIND_OFFLINE=1`), no API key (rule-based plan,
  template narrative; the Claude rewrite path is covered by scripted-model tests only).
- **Baselines compared:** none in this iteration (Anastasia's `eval/baselines.py` is ready for the harness).
- **Metrics:**

| Persona | Negotiation rounds | Trades | Constraints met | Verifier checks supported | Final approval | Time | Headline |
|---|---|---|---|---|---|---|---|
| `cash_constrained` | 3 | 1 | 4/4 | 24/24 | blocked (veto) | 0.8s | Recommendation on hold: Risk still objects (suitability veto) after 3 rounds |
| `employer_concentrated` | 1 | 2 | 3/3 | 39/39 | auto-approved | 0.6s | Rebalance: buy VXUS and reduce AAPL |
| `mid_career` | 1 | 3 | 5/5 | 53/53 | auto-approved | 1.1s | Rebalance: reduce MSFT, NVDA, VTI |
| `near_retirement` | 1 | 1 | 2/2 | 21/21 | auto-approved | 0.1s | Rebalance: reduce BND |
| `near_term_purchase` | 3 | 1 | 5/5 | 23/23 | blocked (veto) | 0.2s | Recommendation on hold: Risk still objects (suitability veto) after 3 rounds |
| `new_grad` | 1 | 6 | 4/4 | 60/60 | auto-approved | 1.2s | Rebalance: buy VTI, VFIFX and reduce AAPL, QQQ |

- **Results:** every persona completes; constraint satisfaction 100% on hard constraints; verifier pass rate 100%
  (template narrative, first attempt); no regenerations needed. Two personas are blocked because the Risk agent's
  suitability veto still stands after the 3-round limit.
- **Failures found:** (1) Risk's suitability veto cites tolerances (4%, 6%) far below these personas' drawdown
  limits (10%, 15%), so the loop cannot satisfy it: Max to check which tolerance the suitability check uses.
  (2) Market inputs and stress losses are estimates offline (no recorded price history), so figures are
  illustrative. (3) `employer_concentrated` and `new_grad` turnover is above 80% (large one-time
  de-concentration); no turnover limit is set for those personas.
- **Fix / next step:** Max: suitability tolerance. Lakshmi: record offline price history so real covariance and
  stress tests replace estimates. Run once with an API key to exercise the Claude plan and narrative live.


### Iteration 1b (2026-11-19): dashboard v2 and the evaluation harness
- **Change tested:** Anjana dashboard v2 on top of integrated main 2da63aa: what-if lab, guardrail/risk panels, constraint editing, evaluation harness and exports.
- **Personas / cases run:** All six fictional profiles: cash_constrained, employer_concentrated, mid_career, near_retirement, near_term_purchase, new_grad.
- **Configuration:** FOLIOMIND_OFFLINE=1, FOLIOMIND_PLACEHOLDER=1, FOLIOMIND_AS_OF=2026-11-19. The flags and illustrative source counts are retained in the JSON report.
- **Baselines compared:** Do nothing, target-date fund, three-fund, 60/40, rule-based without views, Black-Litterman with views, tax-unaware optimizer, and the final FolioMind proposal; 48 rows on shared inputs. Single-agent ablation is unavailable, not silently substituted.
- **Metrics:** Graph completion/errors, unchecked/violated hard constraints, verifier pass rate and supported-claim fraction, stress loss versus tolerance, turnover, estimated tax, negotiation rounds, final approval, placeholder-source occurrences, graph-only and total latency. Tokens and dollar model cost are unavailable (null).
- **Results:** 6/6 graph runs completed; no graph or baseline computation errors. Constraint and verifier pass rates were 6/6. Only 4/6 stress tests were within tolerance: cash_constrained and near_term_purchase remained blocked by guardrails. A passing constraint/verifier summary therefore does not mean all recommendations are approved. See eval/results/dashboard_v2.json and its companion CSV.
- **Failures found:** A pass-rate-only summary concealed blocked outcomes; the first full-suite attempt hit Windows temporary-folder permissions.
- **Fix / next step:** Added separate blocked and stress counts; tested scenario isolation, missing measurements, retained error denominators and invalid constraint edits. The full suite passed outside that restriction: 633 passed, 4 skipped; one existing numerical solver accuracy warning. Ruff lint and formatting passed. Review and merge before creating v0.1. Offline illustrative estimates do not establish investment performance; no walk-forward backtest is claimed.


### Iteration 2 (2026-11-22): optimizer enforces the Risk agent's 2022 measure; new asset classes; user preferences
- **Change tested:** (1) Every loss limit (the user's, and each Risk veto) now also constrains the 2022 replay
  directly: the weighted sum of per-holding 2022 losses, taken from the Risk agent's own `analyze()` (real prices
  where available, asset-class estimates otherwise). Before, the optimizer limited only a quarterly CVaR proxy, so
  it could pass its own check while Risk's 2022 test failed. (2) Seven new asset classes (14 funds): short- and
  long-term Treasuries, corporate, high-yield and municipal bonds, gold, broad commodities. (3) The profile form:
  goals, desired growth, target amount and date, amount to invest, preferred and avoided areas, single stocks.
- **Personas / cases run:** the six fictional profiles with no preferences (below), plus preference cases in
  `tests/test_preferences.py` (aggressive tech growth with a $1M target, avoid technology, gold, municipal bonds,
  corporate and high-yield bonds, preserve, invest cap).
- **Configuration:** FOLIOMIND_OFFLINE=1, FOLIOMIND_PLACEHOLDER=1 (template narratives), as of 2026-11-22.

| Persona | Final approval | Negotiation rounds | 2022 loss (after) | Loss limit | Headline |
|---|---|---|---|---|---|
| cash_constrained | auto approved | 1 | 10.0% | 10% | Rebalance: reduce VTI |
| employer_concentrated | auto approved | 1 | 20.9% | 25% | Rebalance: buy VXUS and reduce AAPL |
| mid_career | auto approved | 1 | 19.9% | 20% | Rebalance: reduce MSFT, NVDA, VTI |
| near_retirement | auto approved | 1 | 9.6% | 12% | Rebalance: reduce BND |
| near_term_purchase | auto approved | 1 | 15.0% | 15% | Rebalance: buy VXUS |
| new_grad | auto approved | 1 | 24.6% | 30% | Rebalance: buy VTI, VFIFX and reduce AAPL, QQQ |

- **Results:** all six personas are approved in the first round; each 2022 loss is at or under its limit. The two
  personas blocked in Iteration 1 (`cash_constrained`, `near_term_purchase`) now get a recommendation. With
  preferences, the optimizer buys the requested areas (e.g. IAU for gold, VCIT and USHY for corporate and
  high-yield) and Risk accepts in one round. Unreachable goals are reported, not hidden: a 12% growth target is
  relaxed (soft) and the $1M-by-2033 goal shows about a 0% chance.
- **Failures found:** a preferred area can give way to an existing soft rule (mid_career's 25% turnover cap left
  gold at 3.4% instead of 10%); this is intended and explained in the trade-offs. Assumptions for the new classes
  (volatility, correlations, 2022 losses, fees) are round illustrative figures until price history is recorded.
- **Fix / next step:** Anjana: rerun `python -m eval.harness` so `eval/results/` reflects Iteration 2 (the saved
  v2 results still show two blocked personas). Max and Anastasia: review the 2022-replay constraint in
  `app/agents/optimizer.py` (`stress_losses`, `STRESS_SUFFIX`). Tests: 748 passed, 6 skipped.


### Iteration 3 (2026-12-01): the Risk agent's own limits no longer shrink the user's tolerance
- **Change tested:** PR #18 (Max, found in rehearsal on 2026-11-23). The suitability check and the harness read
  every hard max-drawdown constraint as the user's tolerance, including the tighter limits the optimizer adds after
  a Risk veto (`source="risk"`). Each veto then asked for a limit below the one it had just created, so the
  tolerance shrank every negotiation round. This is where Iteration 1's 4% and 6% tolerances came from. The fix
  counts only the user's own limits (`app/engines/suitability.py`, `eval/harness.py`); two regression tests fail
  without it and pass with it.
- **Personas / cases run:** all six fictional profiles, with baselines.
- **Configuration:** `FOLIOMIND_OFFLINE=1`, `FOLIOMIND_PLACEHOLDER=1` (no Claude: rule-based plans, template
  narratives), `FOLIOMIND_AS_OF=2026-12-01`. Command:
  `python -m eval.harness --output eval/results/latest.json`.

| Persona | Final approval | Negotiation rounds | 2022 loss (after) | User's loss limit | Verifier checks supported | Turnover | Est. tax |
|---|---|---|---|---|---|---|---|
| cash_constrained | auto approved | 1 | 10.0% | 10% | 24/24 | 60% | $12 |
| employer_concentrated | auto approved | 1 | 17.3% | 25% | 117/117 | 147% | $12,740 |
| mid_career | auto approved | 1 | 19.9% | 20% | 53/53 | 25% | $1,948 |
| near_retirement | auto approved | 1 | 11.9% | 12% | 81/81 | 86% | $0 |
| near_term_purchase | auto approved | 1 | 15.0% | 15% | 23/23 | 2% | $0 |
| new_grad | auto approved | 1 | 17.9% | 30% | 106/106 | 124% | $173 |

- **Results:** 6/6 graph runs completed with no errors; 0 blocked; 6/6 within the user's loss limit; constraint and
  verifier pass rates 6/6. The harness's tolerance column now shows each profile's own limit (10% to 30%), not the
  shrunken 4% and 6% seen in `eval/results/dashboard_v2.json` (Iteration 1b, kept for comparison). Figures differ
  from Iteration 2 because the code since then also includes dashboard v3 and the recorded daily scan.
- **Failures found / limits:** (1) This run, like every run above, is without Claude, so the verifier result
  checks template narratives, not model output. (2) Offline market inputs are still illustrative estimates (no
  recorded price history). (3) Turnover is above 100% for `employer_concentrated` and `new_grad` (large one-time
  moves out of concentrated or unsuitable holdings); neither profile sets a turnover limit.
- **Fix / next step:** run the harness once with Claude (`FOLIOMIND_PLACEHOLDER=0`, API key set) and record which
  agents used the model and which fell back to rules. Tests: 793 passed, 6 skipped; ruff clean.


### Iteration 4 (2026-12-01): first evaluation with Claude on
- **Change tested:** the same code as Iteration 3, with Claude switched on (`FOLIOMIND_PLACEHOLDER=0`, API key set).
  New in the harness: `app/llm.py` counts each agent's Claude calls, errors and tokens, and each case records
  whether the Advisor's plan and explanation and the Optimizer's setup came from Claude or from rules
  (`llm_modes`), how many explanation attempts the verifier needed, and how often Equity Analyst text was replaced
  for citing figures not in its evidence.
- **Personas / cases run:** all six fictional profiles, with baselines. One run per profile.
- **Configuration:** `FOLIOMIND_OFFLINE=1` (the same recorded data as Iteration 3), `FOLIOMIND_PLACEHOLDER=0`,
  `FOLIOMIND_AS_OF=2026-12-01`, models from `config/models.yaml` (claude-sonnet-5-5). Command:
  `python -m eval.harness --output eval/results/latest_claude.json`.

| Persona | Final approval | Rounds | 2022 loss / limit | Verifier checks supported | Explanation attempts | Claude calls (errors) | Tokens in / out | Time (no Claude) |
|---|---|---|---|---|---|---|---|---|
| cash_constrained | auto approved | 1 | 10.0% / 10% | 24/24 | 1 | 6 (0) | 9,577 / 3,419 | 32s (3s) |
| employer_concentrated | auto approved | 1 | 17.1% / 25% | 125/125 | 1 | 8 (0) | 17,485 / 4,372 | 37s (4s) |
| mid_career | auto approved | 1 | 19.9% / 20% | 53/53 | 1 | 4 (0) | 6,419 / 1,690 | 19s (4s) |
| near_retirement | auto approved | 1 | 10.0% / 12% | 77/77 | 1 | 4 (0) | 6,214 / 2,379 | 22s (4s) |
| near_term_purchase | auto approved | 1 | 15.0% / 15% | 23/23 | 1 | 6 (0) | 10,120 / 2,711 | 24s (1s) |
| new_grad | auto approved | 1 | 17.7% / 30% | 88/88 | 1 | 6 (0) | 14,780 / 3,607 | 36s (11s) |

- **Results:** 6/6 completed, 0 blocked, 6/6 within the user's loss limit, constraint and verifier pass rates 6/6.
  Every step with a Claude path used Claude (plan, explanation and optimizer setup on all six; Vehicle Scout on the
  three profiles with fund gaps; Equity Analyst on the two with individual stocks), with 0 API errors and no
  fallbacks. The verifier accepted every Claude explanation on the first attempt: 390 figure checks, all traced to a
  source, no rewrites needed. No Equity Analyst text was replaced. Totals: 34 Claude calls, 64,595 input and 18,178
  output tokens for six reviews (about 14,000 tokens per review); about 28 seconds per review versus 4 seconds without
  Claude.
- **Claude changes some decisions, within the guardrails.** Where Claude chose the optimizer's objective and risk
  setting, three profiles got a different portfolio than the rule-based setup in Iteration 3: `near_retirement`
  became more cautious (2022 loss 10.0% instead of 11.9%, turnover 90.5% instead of 85.6%), `new_grad` traded less
  (turnover 110% instead of 124%, estimated tax $153 instead of $173), and `employer_concentrated` traded slightly less
  (141% instead of 147%). Same constraints, same verifier result. The other three were identical.
- **Limits:** one run per profile, so run-to-run variation in Claude's choices is not measured; offline market inputs
  are still estimates; dollar cost is not computed (token counts are recorded); the narrative's readability was not
  rated by people, only checked for supported figures.
- **Fix / next step:** repeat runs to measure variation; a small user test of the explanations.
