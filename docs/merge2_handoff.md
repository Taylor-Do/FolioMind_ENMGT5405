# Merge #2 handoff for Taylor

Lakshmi Anupama Tamarapalli; local branch `feat/lakshmi-data`. Prepared for local review and commit. No push, PR, publication or merge is authorized.

- Implemented all five data clients, disk TTL cache, retries, Source provenance, exact offline
  replay, partial live capture with sanitized diagnostics, curated universe and deterministic peers.
- Max and Nishitha can consume `{data, source}` responses; examples and units are in
  [data_interfaces.md](data_interfaces.md). Convert provenance using the existing `Source` model.
- Genuine recordings: 3 Yahoo responses (AAPL prices/profile, VTI holdings), 2 SEC responses
  (Apple submissions/company facts; both HTTP 200). The other 6 responses remain explicitly
  illustrative: 3 Finnhub, 2 FRED, 1 Tavily. Derived returns use the genuine price recording.
- Shared schemas, graph nodes, Vehicle Scout and node fixtures are unchanged. No node output
  changed, so node fixture regeneration is unnecessary. Vehicle Scout belongs to Merge #7.
- Python 3.11.16: 72 tests passed; Ruff lint and formatting passed; `git diff --check` passed.
  The offline demo passed with credentials removed and connections/DNS blocked.
- `.env` stays ignored. API keys and the configured SEC contact are excluded from tracked files.

Pending live verification: obtain `FINNHUB_API_KEY`, `FRED_API_KEY`, `TAVILY_API_KEY`, capture
and validate their genuine responses (and confirm Finnhub endpoint entitlements). Until then,
these clients are transport-mock tested, not live verified. The offline demo works without keys.
Universe fees are indicative and require prospectus verification before live use; fund holdings
are partial. The data layer is ready for integration, with the recording gap explicitly disclosed.

Run from the repo root after activating a Python 3.11 environment:

```bash
python -m app.data.demo_mode
python -m ruff check .
python -m ruff format --check .
python -m pytest
```

On this Windows sandbox, use `.cache/venv311/Scripts/python` and pass
`--basetemp=.cache/pytest311-handoff` to pytest to keep temporary files in the workspace.
