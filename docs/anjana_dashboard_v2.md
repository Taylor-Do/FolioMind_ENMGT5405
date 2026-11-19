# Anjana: dashboard v2 and evaluation

Scope due Sunday, November 22: full dashboard, what-if lab, evaluation harness and
release preparation. This branch starts at main commit 2da63aa and preserves Taylor's
streaming activity, interactive approvals and guardrail blocking.

## Use the dashboard

From the repository root, in a Python 3.11 environment with requirements installed:

```powershell
python -m streamlit run ui/app.py
```

Select a persona, optionally enable plan/result approval, and run the review.
The seven tabs are Overview, Recommendations, Allocation & exposure,
Constraints & checks, Agent activity, What-if lab, and Evaluation.

- At the plan approval pause, expand Edit constraints to edit a validated JSON list.
  Invalid entries and duplicate identifiers keep the plan pending.
- Allocation & exposure includes current/proposed risk and the optimizer's trades,
  turnover and tax cost. Review downloads retain sources and guardrail decisions.
- The what-if lab changes monthly savings, essential expenses, emergency months and
  drawdown tolerance. Matching profile/constraint values change together. The graph
  reruns automatically for comparison, without changing the original review or fixture.
  Editing inputs hides stale comparisons until rerun. Scenario downloads include both
  states, their sources, guardrail decisions and the modified inputs.
- Evaluation runs all six profiles and the eight baseline variants implemented by
  Anastasia. Results, failures, limitations and JSON/CSV downloads are shown in the tab.

No trades are placed. Scenario/evaluation runs approve automatically, but the graph
still blocks recommendations when guardrails fail. Baseline proposal rows are analytical
comparisons and are not approval decisions.

## Reproduce the evaluation

```powershell
$env:FOLIOMIND_OFFLINE='1'
$env:FOLIOMIND_PLACEHOLDER='1'
$env:FOLIOMIND_AS_OF='2026-11-19'
python -m eval.harness --output eval/results/dashboard_v2.json
```

Use --persona new_grad to run one profile or --skip-baselines for graph metrics only.
The command writes JSON and CSV and returns nonzero on graph/baseline computation errors.
Blocked recommendations are evaluated outcomes, rather than execution errors.
Rates include failed graph cases in the denominator; missing hard-constraint checks
are never counted as passes. Missing measurements, token usage and model dollar cost
are null. Baseline output includes common-market expected return, volatility, quarterly
CVaR, turnover, tax cost and violated constraints. Quarterly CVaR is distinct from the
graph's historical stress test. Elapsed and graph-only latency are reported separately.

The checked-in result is an offline illustrative run, not evidence of realized returns.
No single-agent ablation or walk-forward backtest is claimed. Price-history chart input
is still absent from FolioState and remains explicitly unavailable in security cards.

## Release steps

Review and commit the changes on feat/anjana-dashboard-v2, publish it, and open a PR
into main. Require pytest, Ruff lint and Ruff formatting checks to pass. After merging
and verifying main, create the scheduled release tag (check existing tags first):

```powershell
git switch main
git pull --ff-only origin main
git tag -a v0.1 -m "FolioMind dashboard and evaluation v0.1"
git push origin v0.1
```

The tag has not been created by this implementation. No deployment or hosting change
is part of this branch.

## Validation

Full suite: 633 passed, 4 skipped. One numerical solver accuracy warning occurred in
an existing negotiation-loop test. All Ruff lint/format checks and git diff --check
passed. The 15 focused dashboard/scenario/evaluation tests passed, including Streamlit
AppTest coverage. Testing required execution outside the Windows sandbox because its
temporary-directory restrictions caused permission errors in the initial run.
The v0.1 tag still waits for review, merge and verification of main.

Review follow-up: 636 tests passed, 4 skipped after requiring constraint edits to be JSON lists, preserving stricter approved what-if limits and fractional percentages, and clarifying evaluation summary cards. Streamlit interaction tests passed; desktop/mobile screenshot review remains unverified.
