# Optimizer agent (Merge #8)

Owner: Anastasia Patrikiadou. Code: `app/agents/optimizer.py`, `app/tools/market_inputs.py`,
`config/market_assumptions.yaml`, `app/report/sizing.py` (`size_positions`). Design spec §3.4.4, §3.5.1, §4.3.

## What one round does

1. **Veto -> constraint.** If `risk_post.veto` is set, each item in `required_changes` becomes a new hard
   `Constraint` with `source="risk"` and id `veto-r<round>-<n>`. The node returns the extended
   `constraints` list, so later rounds and the constraint checker see it.
2. **Universe:** held tickers, the Vehicle Scout's first (cheapest) candidate per gap, and every ticker named
   in a View. Excluded tickers that are not held are left out.
3. **Formulation:** objective (`mean_variance`, `min_variance` or `income`), risk-aversion multiplier and soft
   constraint relax order. Claude chooses when `FOLIOMIND_PLACEHOLDER=0` and a key is set; its answer is
   validated (listed objective, multiplier clamped to 0.5-3, ids must exist). Otherwise rules on the profile
   choose. Claude never produces a number.
4. **Black-Litterman** posterior from all Views (`equity_reports[*].views` + `vehicle_shortlist.views`).
5. **cvxpy** solve from current holdings: per-account positions, tax per dollar sold in taxable accounts,
   turnover penalty. Emergency fund and purchases within 24 months are set aside by the cash-flow engine
   first; the rest of the liquid cash goes into the first taxable account.
6. **`ProposedTrades`:** trades per account (dollars, shares, estimated tax), target weights incl. `CASH`,
   Black-Litterman expected excess return, volatility, turnover, tax, and binding/relaxed constraint ids.
   If the hard constraints conflict: no trades, current weights, and a critical activity finding whose
   `constraint_ids` is the minimal conflicting set.

## Constraint mapping

| `ConstraintKind` | Optimizer constraint |
|---|---|
| `max_drawdown` | CVaR 95% of one-quarter scenario losses <= value (convex proxy; Risk checks real drawdown) |
| `max_position_weight` | look-through cap for a company (direct + via fund holdings); weight cap for a fund; no ticker = every single stock |
| `exclude_ticker` | weight 0 if not held; if held, no buying (cap at the current weight) |
| `max_turnover`, `max_tax_cost` | same, in fraction of portfolio / USD |
| `min_cash` | cash share >= value / portfolio value |
| `max_sector_weight` | approximate: only "tech" sectors, via universe asset classes; otherwise noted as not enforced |
| `emergency_fund`, `planned_purchase` | met by the cash-flow engine before optimizing |
| `custom` | left to the Advisor |

The node also adds `risk_pre.position_caps` as hard caps (`risk-cap-<TICKER>`) and two soft config defaults:
`default-stock-cap` (10% look-through) and `default-fund-cap` (60%). Soft constraints have penalized slack;
penalties double along the relax order, so the first one in the order gives way first.

## Market data

Real data first: 5 years of daily closes per ticker (Ledoit-Wolf covariance, rolling one-quarter CVaR
scenarios, last close as price). If any ticker lacks about 2 years of history, covariance and scenarios come
from `config/market_assumptions.yaml` (asset-class volatilities and correlations, 500 synthetic scenarios with
a fixed seed). Missing prices fall back per ticker. Whatever is assumed is listed in the proposal notes, in an
"Optimizer used assumed market inputs" activity finding, and as an `is_placeholder` Source.

To replay recorded data on a fixed date, set `FOLIOMIND_AS_OF=YYYY-MM-DD` (the lookback window is
derived from it, so it must match the date the recordings were made for).

## For teammates

- **Max (risk_post):** phrase `required_changes` as `cap NVDA at 5%` or `drawdown under 15%` so they parse
  exactly. You can also name existing constraint ids in `Veto.constraint_ids` (tightened by 20%).
- **Taylor:** the optimizer writes `constraints` after a veto (agent-added constraints, `source="risk"`).
  `proposal.notes[0]` is the formulation sentence, which is handy for the advisor's explanation.
- **Anjana:** `size_positions(state)` now fills the full sizing panel (range, waterfall, risk contribution,
  size by confidence when a View exists, funding, staging). A proposal can be sell-only (no buys, so no
  sized positions), e.g. mid_career trims MSFT/NVDA to the risk caps.
