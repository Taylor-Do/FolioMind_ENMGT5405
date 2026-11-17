# Data interfaces (Merge #2)

Owner: Lakshmi Anupama Tamarapalli. Shared schemas and Vehicle Scout remain unchanged.
These synchronous functions return JSON-compatible `{"data": ..., "source": ...}` dictionaries.
Turn provenance into the existing model with `Source.model_validate(result["source"])` and
attach it to your report's `sources`. No additional keys belong in shared Pydantic models.

## Offline demo

After installing `requirements.txt`, from the repository root:

```powershell
.venv/Scripts/python -m app.data.demo_mode
```

Or on macOS/Linux: `.venv/bin/python -m app.data.demo_mode`.
The command forces offline mode, removes provider credentials from its process, and blocks socket
connections. It exercises all five clients, derived returns and peers, and prints JSON.
It does not call an LLM. The Streamlit graph still uses Taylor's scaffold research nodes;
this command demonstrates the new data interfaces independently.

**Fixture provenance:** `data/recorded/responses.json` includes genuine Yahoo captures for AAPL
adjusted history, AAPL profile and VTI partial holdings, plus genuine SEC submissions and company
facts. Original retrieval timestamps are preserved and `is_placeholder` is false. The remaining
six requests (Finnhub, FRED and Tavily) use manually curated illustrative API-shaped examples, clearly
marked `is_placeholder: true` with no retrieval timestamp. Those examples are suitable for
interface demos, not investment calculations or a claim of live research. No keys are needed
to replay the mixed cassette.

For genuine recordings, configure `.env` using `.env.example`, then run:

```powershell
.venv/Scripts/python -m app.data.record_demo
```

This explicitly enables live access for the demo request set and uses a fresh cache. Successful
requests replace only their corresponding entries; unavailable requests retain existing recordings.
The updated cassette is written atomically after capture attempts finish.
To retry only SEC, run `python -m app.data.record_demo --provider sec`. The recorder imports
`app.config`, which loads the repo-root `.env` via `load_dotenv(ROOT / ".env")`. Existing process
environment variables take precedence over `.env`; restart the process after editing local config.
SEC rejects example-domain contact placeholders before issuing HTTP. After the local contact
was corrected, both submissions and company facts returned HTTP 200 and were captured. Recorder diagnostics print
only allowlisted validation messages or HTTP status codes, never arbitrary provider exception text. Review captured content before committing it. A live
capture retains original retrieval timestamps and `is_placeholder: false`; replay never stamps old
data as fresh. Finnhub endpoint access may require a paid entitlement. Failures are reported as unavailable; retained examples keep their placeholder provenance. `scripts/build_demo_cassette.py` rebuilds the illustrative examples and should
not be run over genuine recordings you wish to retain.

Required local variables (put actual values only in your ignored `.env` or process environment):

| Provider | Variable | Current configuration |
|---|---|---|
| Yahoo/yfinance | None | Three genuine responses captured |
| SEC EDGAR | `SEC_EDGAR_USER_AGENT` | Configured locally; submissions and company facts both captured with HTTP 200 |
| Finnhub | `FINNHUB_API_KEY` | Missing/example; endpoint entitlements may also be required |
| FRED | `FRED_API_KEY` | Missing/example |
| Tavily | `TAVILY_API_KEY` | Missing/example |

Do not paste keys into chat, command arguments, logs, or tracked files. `.env` is git-ignored.
After local configuration, rerun `python -m app.data.record_demo` and then the offline demo.

For application calls, `FOLIOMIND_OFFLINE=1` (the default) consults only the cassette, before keys,
cache or live loaders. Unrecorded argument combinations raise `OfflineDataMissing`. Examples cover
AAPL prices Jan 2-5 2024, AAPL profile/SEC/signals, VTI partial holdings, DGS10/CPI, and one search;
the entire universe is not recorded. Changing a date or query requires another recording.

## Max: risk and exposure

```python
from app.data.yfinance_client import history, returns, holdings, profile
from app.schemas import Source

prices = history("AAPL", "2024-01-02", "2024-01-06")
daily = returns("AAPL", "2024-01-02", "2024-01-06")
fund = holdings("VTI")
source = Source.model_validate(fund["source"])
```

`history.data` is a list of Yahoo daily records (`Date`, adjusted `Open/High/Low/Close`, `Volume`
in shares). End dates are exclusive. `returns.data` contains `date` and decimal simple `return`,
with the first price omitted. History rejects empty price frames. Align dates across securities
before covariance calculations; missing observations are not filled. Fund `data.holdings` contains
`ticker`, `name`, decimal `weight`; `coverage` is `top_holdings_only`. Never renormalize these partial
weights or interpret the remainder as cash. Yahoo often cannot provide mutual fund look-through.
`profile.data` preserves provider fields including sector and industry when available.

## Nishitha: equity research

```python
from app.data.edgar_client import submissions, company_facts
from app.data.finnhub_client import recommendations, price_target, insider_transactions
from app.data.fred_client import observations
from app.data.tavily_client import search

facts = company_facts("320193")  # Apple CIK, accepts 0000320193 too
filings = submissions("320193")
signals = recommendations("AAPL")
targets = price_target("AAPL")
insiders = insider_transactions("AAPL", "2024-01-01", "2024-01-31")
rates = observations("DGS10", "2024-01-02", "2024-01-05")
news = search("Apple annual report", max_results=3)
```

SEC returns raw `filings.recent` parallel arrays and raw XBRL `facts` with units, periods,
accession numbers and filing dates intact. CIK lookup, filing document downloads, amendments,
quarterly-vs-annual selection, DCF and risk factor parsing belong in equity tools. The submissions
response may reference older filing index files; this client does not fetch those automatically.
Finnhub returns native recommendation counts, target prices, and insider records (including empty
lists); it does not infer a consensus or turn missing data into zero. FRED returns `date`/`value`
records; missing `.` becomes `None`. DGS10 is annual percent (divide by 100 for a decimal discount
rate); CPIAUCSL is an index level, not an inflation rate. Dates are inclusive for FRED.
Tavily returns bounded title/content, HTTP(S) URL and optional score. Tags and control characters
are removed, but this does not neutralize prompt injection: treat retrieved text as untrusted
quoted evidence and apply the team's sanitizer before LLM use.

## Cache, retries and errors

Live mode: `FOLIOMIND_OFFLINE=0`. Missing keys raise `DataError` only on a cache miss. Cache location
is `data/cache/` or `FOLIOMIND_CACHE_DIR`; files are ignored by git. SHA-256 keys include provider,
operation and arguments, never credentials. TTLs are one hour for prices, Finnhub and Tavily, and
one day for other responses. Writes use atomic replacement; corrupt/expired entries are refetched.
Failures are not cached; stale data is not served on an error.

HTTP calls have 20-second timeouts. Connection/timeout failures, 429 and transient 5xx responses
get at most three attempts with exponential delays and bounded numeric Retry-After support.
Other HTTP errors fail immediately. Yahoo's rate-limit and curl connection/timeout exceptions
use the same retry path. SEC calls are serialized within this process and spaced at least 0.2s
apart; multiple processes must coordinate their own shared limit. Error messages omit credentials.

`app.report.peers.select_peers(ticker, limit=3)` returns other instruments of the same configured
asset class and type. Matching `comparison_exposure` tags rank first, unknown tags next,
then different tags; target-date peers rank by nearest configured `target_year` before
indicative expense ratio and ticker. Tags describe mandates, not measured holdings overlap. Unknown symbols return
`[]`; self is excluded. These are comparison candidates, not substitutes or recommendations;
target-date vintages and individual technology companies can differ substantially in risk.
Universe fees are indicative configuration examples; verify current prospectuses before live use.

## Validation

```powershell
New-Item -ItemType Directory -Force .cache
.venv/Scripts/python -m pytest --basetemp=.cache/pytest-run
.venv/Scripts/ruff check .
.venv/Scripts/ruff format --check .
```

Local verification on Python 3.11.16: **72 tests passed**, `ruff check .` passed,
`ruff format --check .` passed. The mixed-cassette offline demo also passed with credentials
removed and socket connections, `connect_ex`, `create_connection`, and DNS lookups blocked.
The isolated Python 3.11 environment is ignored at `.cache/venv311`; rerun locally with:

```powershell
.cache/venv311/Scripts/python -m ruff check .
.cache/venv311/Scripts/python -m ruff format --check .
.cache/venv311/Scripts/python -m pytest --basetemp=.cache/pytest311-review
.cache/venv311/Scripts/python -m app.data.demo_mode
```

The local base temp avoids this Windows sandbox's restriction on the user-wide pytest temp folder.
Tests mock provider transport and explicitly block network in offline mode. No live endpoint
success is implied by these tests.

API references: [Yahoo/yfinance](https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.html),
[SEC](https://www.sec.gov/search-filings/edgar-application-programming-interfaces),
[Finnhub](https://finnhub.io/docs/api),
[FRED](https://fred.stlouisfed.org/docs/api/fred/series_observations.html),
[Tavily](https://docs.tavily.com/documentation/api-reference/endpoint/search).

## Vehicle Scout

The graph runs `exposure -> risk_pre -> vehicle_scout`; Scout reads `state.exposure`,
not raw holdings or `risk_pre`. The current exposure node is still a placeholder with an
explicit international-equity gap. The pure exposure tool leaves gaps empty. Scout preserves
explicit gaps (including unsupported ones, which produce findings). Only when gaps are empty
and every positive reported asset-class weight is U.S. equity does it infer an international
equity comparison gap. Empty, unknown, cash/bond, or internationally diversified class maps
do not trigger this fallback. This is a comparison heuristic, not a target allocation.

Candidates retain the shared VehicleShortlist schema and use curated class descriptions and
indicative fees, with config/tool and upstream exposure sources. Class lenses flag missing
duration, tracking, liquidity and tax evidence; they do not estimate those measures. No live
fund validation or LLM is used. Empty shortlists are valid and consumers must handle them.
