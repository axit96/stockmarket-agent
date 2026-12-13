# Application Workflows

This document describes how the current application executes, from its entry
point through data resolution, analysis, chart generation, and response. It is
intended as a code-oriented companion to the architecture and setup overview in
[`README.md`](./README.md).

## 1. Main execution paths

The CLI and browser API share one analysis workflow:

```text
CLI:     agent.py -> controller.main() -> _run_query() -> run_query()
Web:     FastAPI POST /api/analyze -> run_query() in a worker thread
                                      |
                                      +-> _prepare_analysis()
                                      +-> run_agent_loop()
                                      +-> chart renderer
                                      +-> AnalysisResult
```

`run_query()` in `src/stock_agent/agent/controller.py` is the application
orchestrator. It does not print, read HTTP request objects, or call the Gemini
SDK directly. The CLI and web layers translate inputs and outputs around this
shared function.

## 2. CLI startup and request flow

### 2.1 Startup

Running `python agent.py` follows this call chain:

1. `agent.py` adds the repository's `src/` directory to `sys.path`.
2. `agent.py` imports `stock_agent.agent.controller.main`.
3. `main(argv)` calls `parse_args(argv)` to read options:
   - `--instruction`: one-shot query; omitted means interactive mode.
   - `--model`: Gemini model, defaulting to `GEMINI_MODEL` or the configured default.
   - `--out`: chart output path.
   - `--csv`: optional CSV override for the first/primary stock.
   - `--max-turns`: limit for optional local model-tool turns.
   - `--log-level` / `--verbose`: logging configuration.
4. `main()` calls `setup_logging(...)`.
5. If `--instruction` contains text, `main()` calls `_run_query()` once and exits
   with its return code. Otherwise it starts the interactive loop.

### 2.2 One-shot query

```text
main()
  -> parse_args()
  -> setup_logging()
  -> _run_query(instruction, args)
       -> run_query(...)
       -> print prepared data summary
       -> print model answer
       -> print chart path or chart warning
```

`_run_query()` catches failures, logs the exception, prints an `ERROR:` message
to standard error, and returns exit code `1`. A successful analysis returns
`0`, including when the answer succeeds but chart generation reports a
`chart_error`.

### 2.3 Interactive CLI

When `--instruction` is omitted, `main()` repeatedly reads `Query >`:

- Empty input prints a prompt and starts the next iteration.
- `is_exit(text)` recognizes `exit`, `quit`, `q`, `:q`, and `bye`.
- Other text is sent to `_run_query()`.
- `EOFError` or `KeyboardInterrupt` at the prompt prints `Bye.` and exits.
- `KeyboardInterrupt` during a query is handled by the interactive loop, which
  reports cancellation and returns to the prompt.

Each query is independent; the CLI does not maintain conversation memory.

## 3. Shared analysis workflow

### 3.1 `run_query()`: orchestration

`run_query(instruction, model, out_path, csv_override, max_turns)` performs the
same steps regardless of whether it was called by the CLI or web API:

1. Starts an elapsed-time timer and logs the request.
2. Calls `_prepare_analysis(instruction, csv_override)`.
3. Extracts resolved symbols and deterministic metrics from the prepared stocks.
4. Resolves the chart output path. Relative paths are rooted at `BASE_DIR`.
5. Calls `run_agent_loop()` with:
   - the original instruction,
   - the model name,
   - the prepared human-readable summary,
   - a server-local map of prepared `DataFrame`s for optional local tools,
   - the optional tool-turn limit.
6. Chooses and runs a chart renderer using the already-prepared `DataFrame`s.
7. Returns an `AnalysisResult` containing text, symbols, metrics, chart status,
   summary, turn count, and elapsed time.

The frames are loaded once per symbol and shared with metrics, the model context,
and chart rendering. The model has no `find_symbols` or `fetch_dataset` tool, so
it cannot silently introduce a different symbol or a second version of the data.
The model prompt receives the prepared summary, not raw frames or local file paths.
Raw frames remain server-local and are available only to the optional
`execute_python` dispatcher.

### 3.2 `_prepare_analysis()`: resolve request and prepare all stocks

`_prepare_analysis()` does the following:

1. Calls `resolve_symbols(instruction)`.
2. If no symbol was found:
   - With no `--csv`, raises `AnalysisInputError` and asks for a company or ticker.
   - With `--csv`, uses `DEFAULT_SYMBOL` as the identity of the CSV data.
3. If a CSV override was supplied, verifies that its path exists. A missing file
   raises `FileNotFoundError`.
4. Calls `_requested_date_range(instruction)`.
5. Calls `_prepare_stock()` once for each resolved symbol:
   - The CSV override applies only to the first symbol.
   - Remaining symbols in a comparison use the Yahoo data service.
6. If any requested symbol cannot be prepared, raises `AnalysisDataError`.
   Comparisons are all-or-nothing; it does not return a partial comparison.
7. Builds a shared text summary from `describe_data()` and `_metrics_summary()`
   for each prepared stock, then returns `PreparedAnalysis`.

`PreparedStock` holds one stock's metrics, loaded frame, source label, and dataset
path. `PreparedAnalysis` holds the tuple of prepared stocks and the shared summary.

### 3.3 `_requested_date_range()`: default and explicit periods

The controller extracts common date expressions before fetching data:

| Request wording | Range passed to the data service |
|---|---|
| No recognized date period | `start=None`, `end=None`; data service uses its 10-year default |
| `from 2020` / `since 2020` | Start at `2020-01-01`; end defaults to today |
| `from 2020 to 2022` / `between 2020 and 2022` | Start `2020-01-01`, end-exclusive `2023-01-01` |
| `in 2020` / `during 2020` | The full year 2020; end-exclusive `2021-01-01` |
| `from 2020-03-01 to 2020-03-31` | Start on March 1; end-exclusive April 1 |
| `last 3 years`, `past 6 months`, `last 2 weeks`, etc. | Relative start date; end defaults to today |

`_explicit_date_range()` validates explicit dates and rejects invalid or
backwards ranges with `AnalysisInputError`. Expressions outside the patterns
above do not override the 10-year default.

For a CSV override, `_prepare_stock()` applies the requested date filter locally.
The CSV must contain a `Date` or `Datetime` column and must have rows in the
selected period. Otherwise preparation fails. Without a CSV override, the range
is passed to `fetch_dataset()`.

## 4. Symbol resolution and dataset branches

### 4.1 `resolve_symbols()`

`src/stock_agent/data/symbols.py` resolves symbols in the user's instruction:

1. `_explicit_matches()` finds explicit Yahoo-style tickers such as `RELIANCE.NS`
   or `^NSEI`.
2. `_dynamic_candidates()` extracts likely company/index name phrases from the
   remaining text, ignoring common request words.
3. `_dynamic_matches()` calls `search_yahoo()` for up to five candidate phrases.
4. `search_yahoo()` tries normalized query variants; for a single concatenated
   token it can try plausible word splits and direct `.NS`/`.BO` ticker probes.
5. `resolve_symbols()` merges matches, prefers longer name spans over embedded
   shorter matches, removes duplicate tickers, and preserves their request order.

If no candidate can be resolved, `_prepare_analysis()` follows the unresolved
symbol behavior in §3.2. It does not silently analyze Tata Steel unless a CSV
override was supplied without a resolvable symbol.

### 4.2 `_prepare_stock()` with a CSV override

When `csv_override` is present for the primary symbol:

1. `_prepare_stock()` verifies the path and calls `load_data(csv_path)`.
2. If a date range was requested, it filters rows by that range.
3. It labels the source as `--csv` and retains the CSV path.
4. It calculates metrics and resolves the full display name.

For a CSV-based comparison, only the first symbol uses this CSV. The other
symbols follow the Yahoo-fetch path. A CSV read, date-filter, or metric failure
for the primary symbol is re-raised rather than converted into a partial result.

### 4.3 `_prepare_stock()` with Yahoo data

For a symbol without a CSV override:

1. `_prepare_stock()` calls `fetch_dataset(symbol, interval="1d", start, end)`.
2. `fetch_dataset()` normalizes the symbol and calls `_load_dataset()`.
3. The dataset helper returns JSON metadata. If `ok` is false,
   `_prepare_stock()` raises a data error for that stock.
4. On success, `_prepare_stock()` calls `load_data(meta["file"])`.
5. `calculate_stock_metrics()` calculates deterministic metrics.
6. `company_name_for_symbol()` probes Yahoo for the full company name. If no name
   is available, the symbol is retained as the display-name fallback.
7. `_prepare_stock()` returns a `PreparedStock`.

### 4.4 `_load_dataset()`: file found, stale, or missing

For the default date range (no explicit `start`/`end`):

1. `_load_dataset()` calls `_find_local()` to search `STORE_ARTIFACTS` and then
   `STORE_CACHE`.
2. `_find_local()` accepts a file only when its filename matches the exact
   symbol and interval, its date range covers the requested start, and
   `_fresh_local_date()` considers its latest row recent enough.
3. If multiple files match within a directory, the one with the latest data is
   selected. `STORE_ARTIFACTS` has precedence over `STORE_CACHE`; its source is
   reported as local or cache.
4. If no local file matches, `_load_dataset()` checks the calculated range-based
   cache filename. A fresh file with matching range coverage is reused.
5. If neither source yields a valid file, `_download()` requests daily OHLCV data
   from Yahoo Finance, writes the CSV, and `_write_range_metadata()` records the
   requested date range.

For explicit dates, the dataset layer bypasses its normal reusable-cache search
and creates a cache path keyed by the exact requested dates before downloading.

`_fresh_local_date()` reads the file's date column and applies the configured
freshness window. Unreadable files are logged and treated as unusable. A missing,
stale, malformed, wrong-symbol, wrong-interval, or insufficient-range file
therefore leads to another candidate being checked or to a Yahoo download.

### 4.5 Renamed or unavailable ticker

`fetch_dataset()` catches a failure from the initial `_load_dataset()` and calls
`_resolve_fallback(raw, failed)`:

1. It removes `.NS` or `.BO` from the requested symbol.
2. It calls `resolve_symbol()` on the remaining text.
3. If a different symbol is found, it retries `_load_dataset()` once with that
   symbol and includes a note in the successful metadata.
4. If no different symbol is found, or the retry fails, `fetch_dataset()` returns
   JSON with `ok: false`, error details, and a hint.

`_prepare_stock()` treats that result as a preparation failure. The controller
then reports that requested symbol as unavailable; it does not ask the model to
choose a replacement.

## 5. Metric calculation and model narration

### 5.1 `load_data()`

`src/stock_agent/data/loaders.py::load_data()`:

- Verifies the path exists; otherwise raises `FileNotFoundError`.
- Reads the CSV using pandas and trims whitespace from column names.
- Parses `Date` or `Datetime` columns where present.
- Returns the loaded frame. Required `Close` and OHLC columns are checked by the
  metric and chart operations that need them.

### 5.2 `calculate_stock_metrics()`

`src/stock_agent/data/metrics.py::calculate_stock_metrics()` sorts valid rows by
date when a date column exists and calculates:

- Latest `Close` and the percentage change from the previous valid close.
- SMA 50 and SMA 200 from daily closes. An SMA is `null` until its complete
  50- or 200-session window is available.
- 52-week and 1-, 3-, and 5-year returns. Each baseline is the last available
  trading row on or before the target date. Adjusted close is preferred per row;
  close is used if adjusted close is missing. Insufficient history or a zero
  baseline produces `null`.
- The first and last available dates.

When a date column exists, invalid dates are dropped before calculations. With no
date column, price/change/SMA calculations can still use row order, but dates and
historical returns are unavailable; the candlestick renderer separately requires
a `Date` or `Datetime` column. A date column whose values are all invalid leaves
no valid metric rows and causes preparation to fail.

`_metrics_summary()` formats these results for the model. The same metrics are
also returned structurally to the API and browser, so the UI does not need the
model to calculate current price, SMAs, or historical returns.

### 5.3 `run_agent_loop()`

`src/stock_agent/agent/client.py::run_agent_loop()` is the Gemini adapter:

1. `_new_client()` requires `GEMINI_API_KEY` and creates the Google GenAI client.
2. `build_task_message()` combines the user request with the prepared data
   summary; `SYSTEM_PROMPT` requires the model to use supplied facts.
3. `_build_config()` supplies the system prompt. By default no function tools
   are enabled, so the model returns a text answer without fetching data.
4. `generate_content()` is called. `_response_content()` validates that a
   candidate and content parts exist; `_parts_text()` extracts the answer text.
5. If an optional local tool is enabled, function calls are dispatched and the
   bounded loop continues up to `max_turns`. The original model content is
   retained between turns to preserve Gemini thought signatures.
6. If the loop ends without answer text, the client makes a final tool-free
   request to summarize the available observations.
7. Provider failures are mapped by `_classify_provider_error()` to stable
   `AgentRequestError` codes and user-safe messages.

Optional `execute_python` is only included when `ALLOW_CODE_EXECUTION=1`.
`_prepared_dataset()` selects one of the prepared frames, and
`tools/sandbox.py::execute_python()` operates on a copy of that frame. It does
not resolve or fetch another dataset. This is an opt-in local feature, not a
secure process sandbox; production startup rejects in-process model code
execution.

## 6. Single-stock and multi-stock chart flows

Chart generation occurs after model narration. Both chart types receive the
same in-memory frames used for metrics and the prompt.

### 6.1 Single stock

When `len(symbols) == 1`, `run_query()` calls
`generate_candlestick_chart(data, symbol, company_name, out_path)`:

1. Validates the date and OHLC columns.
2. Sorts rows, converts OHLC values to numeric, and drops invalid rows.
3. `_monthly_candles()` aggregates one candle per month:
   - Open: first session's open.
   - High: monthly maximum.
   - Low: monthly minimum.
   - Close: last session's close.
   - Volume: monthly sum, when available.
4. It computes daily SMA 50/200 and samples each moving average at month-end for
   chart overlays.
5. `mplfinance` renders and saves the monthly candlestick PNG using its `yahoo`
   chart style (green up candles and red down candles).

### 6.2 Multiple stocks

When more than one symbol was resolved, `run_query()` calls
`generate_comparison_chart(stocks, out_path)`:

1. For each stock, it selects `AdjClose` when available, otherwise `Close`.
2. It converts dates and prices, drops invalid rows, and plots a line labeled
   with the full company name.
3. Invalid series are skipped with a warning. If no valid series remain, the
   renderer raises an error.
4. The chart title lists the company names and the renderer saves one comparison
   PNG.

There is no multi-stock candlestick mode in the standard workflow.

### 6.3 Chart failure

`run_query()` catches chart-rendering exceptions, logs the full exception, and
sets `chart_error`. The analysis text and deterministic metrics are still
returned. The web API includes `chart_error`; the browser displays it alongside
the completed analysis. If rendering succeeds but the output file is absent,
the controller also reports a chart failure.

## 7. Web startup and request flow

### 7.1 Application startup

Importing `stock_agent.web.app` creates the FastAPI application. The lifespan
handler runs when the server starts:

1. In non-development environments, it requires `GEMINI_API_KEY`, both
   `APP_USERNAME` and `APP_PASSWORD`, disabled in-process code execution, and
   `MAX_CONCURRENT_REQUESTS=1`.
2. It creates `STORE_CHARTS` and calls `_cleanup_charts()` to remove old PNGs
   past the configured TTL.
3. If auth credentials are absent in development mode, it logs that the API is
   open. `/health` is intentionally unauthenticated.

### 7.2 `POST /api/analyze`

The browser sends `{"instruction": "..."}` to `/api/analyze`. The endpoint:

1. FastAPI validates the `AnalyzeRequest` model: instruction length and optional
   `max_turns` bounds.
2. `require_auth()` checks Basic auth when both credentials are configured.
3. `analyze()` trims the instruction and rejects too-short input.
4. It checks for `GEMINI_API_KEY`; if absent, it returns a structured 503 error.
5. It acquires `_SEMAPHORE` with `QUEUE_TIMEOUT_S`. If the queue wait expires,
   it returns a retryable 429 `service_busy` error.
6. It creates a unique chart filename and calls `run_query()` in
   `run_in_threadpool()` so synchronous data/model/chart work does not run on the
   event loop.
7. A `finally` block releases the semaphore.
8. On success, it maps the result to `AnalyzeResponse`. A chart URL is included
   only if the generated PNG is available under `STORE_CHARTS`.

### 7.3 Browser rendering

The page in `web/static/index.html` submits the prompt with `fetch()`:

1. It disables the submit button while the request is pending.
2. Non-2xx responses are decoded from the structured `error.message` field (or
   FastAPI's `detail`) and displayed to the user.
3. On success, `render(data)` uses `stock_metrics` for names, prices, moving
   averages, date ranges, and historical returns; it uses the model text for
   narrative sections.
4. If `chart_url` exists, the chart image and caption are shown. If only
   `chart_error` exists, the analysis remains visible and the chart warning is
   displayed.
5. The button is restored in `finally`, including after errors.

The UI's Source card currently displays the fixed label `Yahoo Finance (daily
OHLCV)`; it does not select that label from per-stock source metadata. The
analysis summary passed to the model does distinguish Yahoo cache/fetch sources
from a `--csv` override.

`GET /charts/{filename}` validates the filename against a restricted PNG name
pattern, checks that the file exists, then returns it with private cache headers.
The chart route uses the same optional auth check as the application UI.

Other routes:

- `GET /` calls `index()`, which checks that the static HTML file exists and
  returns it. The route is protected by `require_auth()`.
- `GET /health` calls `health()` and returns a small liveness payload without
  requiring auth.

## 8. Failure and fallback reference

| Condition | Where it is detected | CLI behavior | Web behavior |
|---|---|---|---|
| No symbol and no CSV override | `_prepare_analysis()` | Prints an error; exits query with code 1 | 422 `symbol_not_resolved` |
| CSV path missing | `_prepare_analysis()` / `_prepare_stock()` | Prints the missing path | Generic 502 `analysis_failed` response |
| Invalid explicit date range | `_explicit_date_range()` | Prints input error | 422 through the shared `AnalysisInputError` handler (`symbol_not_resolved`) |
| CSV range requested but no Date/Datetime column or no rows match | `_prepare_stock()` | Prints the CSV validation error | Generic 502 `analysis_failed` response |
| Symbol/data fetch fails | `fetch_dataset()` then `_prepare_analysis()` | Prints a data error | Structured 502 market-data error |
| Any symbol in a comparison fails | `_prepare_analysis()` | Fails the whole comparison | Fails the whole request; no partial stocks |
| Missing `Close` or no valid closes | `calculate_stock_metrics()` | Prints the analysis error | Market-data/analysis error response |
| Missing Gemini key | `_new_client()`; web checks before calling | Prints configuration error | Structured 503 configuration error |
| Provider quota/rate limit | `_classify_provider_error()` | Actionable exception is logged and printed | Retryable 429 provider error |
| Provider unavailable | `_classify_provider_error()` | Actionable exception is logged and printed | Retryable 503 model error |
| Provider rejects request | `_classify_provider_error()` / `_response_content()` | Actionable exception is logged and printed | 422 rejected-request error |
| Provider credentials rejected | `_classify_provider_error()` | Actionable exception is logged and printed | 502 `provider_authentication_failed` |
| Configured model not found | `_classify_provider_error()` | Actionable exception is logged and printed | 502 `model_not_found` |
| Other provider failure | `_classify_provider_error()` | Actionable exception is logged and printed | Retryable 502 provider error |
| Chart generation fails | `run_query()` chart block | Text is returned; chart warning is printed | Text is returned with `chart_error` |
| Invalid or absent chart file | `/charts/{filename}` | Not applicable | HTTP 404 |
| Concurrent request waits too long | `analyze()` semaphore | Not applicable | Retryable 429 `service_busy` |
| Request body fails Pydantic validation | FastAPI validation handler | Not applicable | Structured 422 `invalid_request` |

## 9. Method quick reference

| Area | Methods and responsibility |
|---|---|
| CLI | `agent.py` shim → `main()` → `parse_args()` → `_run_query()` |
| Shared orchestration | `run_query()` → `_prepare_analysis()` → `_prepare_stock()` |
| Date range | `_requested_date_range()` → `_explicit_date_range()` |
| Symbols | `resolve_symbols()` → `_explicit_matches()` / `_dynamic_matches()` → `search_yahoo()` |
| Data/cache | `fetch_dataset()` → `_load_dataset()` → `_find_local()` or `_download()` |
| CSV parsing | `load_data()` → `describe_data()` |
| Metrics | `calculate_stock_metrics()` → `_historical_return()` |
| Model | `run_agent_loop()` → `_new_client()` / `_build_config()` → `generate_content()` |
| Charts | `generate_candlestick_chart()` → `_monthly_candles()`; or `generate_comparison_chart()` |
| Web | `lifespan()` → `analyze()` → `run_query()`; `require_auth()` guards protected routes |
| Browser | form submit handler → `fetch("/api/analyze")` → `render(data)` |

