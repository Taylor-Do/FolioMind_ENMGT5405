## What this PR does
<!-- One or two sentences. Link the merge # from the team plan, e.g. "Merge #3: risk tools". -->

## Part / owner
- [ ] Data & research (Lakshmi)
- [ ] Risk & exposure (Max)
- [ ] Equity research (Nishitha)
- [ ] Optimization & finance (Anastasia)
- [ ] Dashboard & evaluation (Anjana)
- [ ] Orchestration & integration (Taylor)

## Checklist
- [ ] Rebased on the latest `main`
- [ ] `pytest` and `ruff check . && ruff format --check .` pass locally
- [ ] No changes to `app/schemas/` (schema changes go in their own PR, tagged to Taylor)
- [ ] Node functions keep their names and signatures (`fn(state: FolioState) -> dict`)
- [ ] New packages are pinned in `requirements.txt`
- [ ] No API keys, `.env`, or cache files committed
- [ ] If I regenerated fixtures: ran `python scripts/regen_node_fixtures.py`
- [ ] AI tools used and failures fixed are noted in `docs/ai_disclosure.md`

## Reviewer
<!-- Ask the person whose part depends on yours. They will catch format mismatches. -->

## How to test
