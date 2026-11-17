# Anjana: dashboard v1 handoff

November 15 scope: Streamlit dashboard layout, evidence-backed security card joins,
and six fictional test personas. Run from the repository root:

```powershell
python -m streamlit run ui/app.py
```

The five dashboard tabs cover cash flow and goals, security recommendations,
allocation and current exposure, constraints and verification, and agent activity.
Cards show target size, the limiting factor, available sizing ranges and waterfall,
funding and staging, risk, tax impact, company research, peers and source provenance.
Missing evidence is labeled unavailable. Current exposure is distinct from proposed
allocation. Switching personas hides the previous result. Failed runs clear old results.

The six profiles are new_grad, mid_career, near_retirement, employer_concentrated,
near_term_purchase and cash_constrained. The original two fixtures are unchanged.
New fixtures model a short retirement horizon, employer concentration, a reserved
home down payment, and an emergency-fund gap respectively.

Integration limit: upstream advisor and other agent nodes still return placeholder
outputs. The dashboard labels the demo accordingly. Price-history series are not
present in FolioState and are explicitly unavailable; the UI makes no live data calls.
What-if controls and the evaluation harness remain November 22 work.

Validation in this workspace: 16 card-builder and schema tests passed; Ruff lint,
Ruff format checks, Python compilation and git diff --check passed for the changes.
Full-suite and Streamlit execution remain unverified: Windows Application Control
blocks installed pandas/solver/native dependency DLLs even outside the sandbox.
The generated .venv interpreter is also blocked. A working Python 3.11 environment
must run the UI tests and full suite before this branch is merged.
