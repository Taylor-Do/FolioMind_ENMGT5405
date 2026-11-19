# Evaluation Iteration Log

One entry per evaluation iteration. Owner: Anjana Solipuram (everyone contributes).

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

### Iteration 1 (2026-11-18): first full end-to-end run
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


### Iteration 1 (2026-11-19)
- **Change tested:** Anjana dashboard v2 on top of integrated main 2da63aa: what-if lab, guardrail/risk panels, constraint editing, evaluation harness and exports.
- **Personas / cases run:** All six fictional profiles: cash_constrained, employer_concentrated, mid_career, near_retirement, near_term_purchase, new_grad.
- **Configuration:** FOLIOMIND_OFFLINE=1, FOLIOMIND_PLACEHOLDER=1, FOLIOMIND_AS_OF=2026-11-19. The flags and illustrative source counts are retained in the JSON report.
- **Baselines compared:** Do nothing, target-date fund, three-fund, 60/40, rule-based without views, Black-Litterman with views, tax-unaware optimizer, and the final FolioMind proposal; 48 rows on shared inputs. Single-agent ablation is unavailable, not silently substituted.
- **Metrics:** Graph completion/errors, unchecked/violated hard constraints, verifier pass rate and supported-claim fraction, stress loss versus tolerance, turnover, estimated tax, negotiation rounds, final approval, placeholder-source occurrences, graph-only and total latency. Tokens and dollar model cost are unavailable (null).
- **Results:** 6/6 graph runs completed; no graph or baseline computation errors. Constraint and verifier pass rates were 6/6. Only 4/6 stress tests were within tolerance: cash_constrained and near_term_purchase remained blocked by guardrails. A passing constraint/verifier summary therefore does not mean all recommendations are approved. See eval/results/dashboard_v2.json and its companion CSV.
- **Failures found:** A pass-rate-only summary concealed blocked outcomes; the first full-suite attempt hit Windows temporary-folder permissions.
- **Fix / next step:** Added separate blocked and stress counts; tested scenario isolation, missing measurements, retained error denominators and invalid constraint edits. The full suite passed outside that restriction: 633 passed, 4 skipped; one existing numerical solver accuracy warning. Ruff lint and formatting passed. Review and merge before creating v0.1. Offline illustrative estimates do not establish investment performance; no walk-forward backtest is claimed.
