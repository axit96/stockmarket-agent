# StockMarket Agent — Stock Analysis

An analysis-only stock CLI and web app. Ask in plain English about a company or
index and get deterministic price metrics, an LLM-written analysis, and a chart.
Daily data defaults to the latest 10 years; an explicit date range overrides it.
Both CLI and web requests use the same end-to-end controller workflow.

> Provider availability and quota vary by Gemini project and model. The API and
> CLI return actionable, classified errors for rate limits and unavailable models.

For the detailed method-by-method execution trace—including CLI/web entry
points, single/multi-stock paths, cache decisions, and failure cases—see
[`workflows.md`](./workflows.md).

---

## 1. Architecture

### 1.1 Package map (`src` layout)

```
stockmarket-agent/
├── agent.py                      # thin shim: sys.path += src/, calls controller.main()
├── requirements.txt              # local dev (broad)
├── requirements-deploy.txt       # slim runtime for the web app
├── Dockerfile                    # production image (uvicorn + FastAPI)
├── .env.example                  # deployment environment template
├── src/stock_agent/
│   ├── env/
│   │   ├── settings.py           # BASE_DIR, STORE_DIR/CACHE/CHARTS, defaults, .env loading
│   │   └── dev.env               # GEMINI_API_KEY, GEMINI_MODEL (git-ignored, keep secret!)
│   ├── data/
│   │   ├── symbols.py            # names -> Yahoo tickers (explicit + live search, no table)
│   │   ├── metrics.py            # deterministic price, SMA, and historical-return metrics
│   │   └── loaders.py            # load_data(), describe_data() — OHLCV schema helpers
│   ├── charts.py                 # single/comparison renderers; consumes prepared frames
│   ├── tools/                    # data access and optional local-only analysis execution
│   │   ├── dataset.py            # fetch_dataset(symbol, ...) — Yahoo v8 + local cache
│   │   ├── sandbox.py            # optional local-only execute_python tool
│   │   ├── safety.py             # BLOCKED_PATTERNS, is_safe_code(), SecurityError
│   ├── agent/
│   │   ├── instructions.py       # SYSTEM_PROMPT + build_task_message() — ALL prompt text lives here
│   │   ├── client.py             # Gemini adapter; optional prepared-data tool loop
│   │   └── controller.py         # typed prepared context + run_query() shared by CLI/web
│   ├── web/                      # deployment layer (analysis only, no orders)
│   │   ├── app.py                # FastAPI: /, /api/analyze, /health, /charts/{name}
│   │   └── static/index.html     # self-contained browser UI
└── store/                        # git-ignored runtime data (see §3)
    ├── artifacts/                # optional canonical inputs
    ├── cache/                    # downloaded Yahoo data
    └── charts/                   # generated chart files
```

Import rule (one way only): `web/CLI → controller → data/tools/charts + agent client`.
The controller prepares each dataset once; the model client does not resolve symbols
or fetch market data.

### 1.2 Runtime flow

```mermaid
flowchart TD
    U[CLI or web user] --> Q[controller.run_query]
    Q --> R[resolve symbols + fetch/load each dataset once]
    R --> C[PreparedAnalysis: frames + deterministic metrics]
    C --> LOOP[Gemini narrates prepared facts]
    LOOP --> CHART[render chart from the same prepared frames]
    CHART --> OUT[CLI output or web response]
    LOOP -. local opt-in only .-> S[optional calculation on prepared frame]
```

### 1.3 Analysis sequence

```mermaid
sequenceDiagram
    participant Main as controller.run_query
    participant LLM as Gemini + system_instruction
    participant Data as resolver, cache, metrics
    participant Charts as charts
    Main->>Data: resolve, fetch/load, compute metrics once
    Data-->>Main: PreparedAnalysis (dataframes + metrics + source)
    Main->>LLM: task + authoritative prepared facts
    LLM-->>Main: analysis text (optional local tool turns)
    Main->>Charts: prepared frames + single/comparison mode
    Charts-->>Main: generated chart
    Main-->>Main: typed AnalysisResult → CLI or API
```

### 1.4 Optional tool-loop conditions (`agent/client.py`)

| # | Condition | Why |
|---|-----------|-----|
| 1 | Model returns text with no `function_call` | Normal production response |
| 2 | `turns >= max_turns` (`--max-turns`, default 8) | Caps explicitly enabled local calculations |
| 3 | Identical `(tool, args)` repeated | Model stuck → told to conclude |
| 4 | 2 tool errors in a row | Bad args/code → stop, request a final answer |

### 1.5 Why single agent + tools (not multi-agent)

The pipeline is **sequential and narrow** (resolve → prepare → narrate → chart):
deterministic work stays outside the LLM, with one prompt and one transcript to eval.
A supervisor/workers
setup (boss LLM + history/analysis/chart agents) costs 4× calls and adds routing
failures — justified only when peer agents must *debate* (technician vs risk
manager). Prepared data and metrics are shared by the LLM prompt, API response,
and chart renderer to avoid inconsistent repeated reads.

---

## 2. Analysis services and optional tool

### Symbol resolution — `data/symbols.py`

No alias table and no cache. Names resolve in two steps per request:

1. **Explicit tickers** — `RELIANCE.NS`, `^NSEI` (already a symbol, no lookup).
2. **Live Yahoo Finance search** — every other name-like phrase in the request
   (max 5 queries) is sent to Yahoo and limited to the best matches. Generic
   re-phrasings (singular, reversed, compact) are tried for better hit rate.
   A concatenated token is split into two words (`tatamotors` → `tata motors`),
   and a ticker-like token with no search hit is validated directly as
   `<TOKEN>.NS` / `<TOKEN>.BO`.

`resolve_symbols("Compare Apple vs Tata Steel")` → `[AAPL, TATASTEEL.NS]`. The
controller performs this resolution before calling the model.

`search_yahoo()` and `resolve_symbols()` are controller-side services. There is
no separate model-callable symbol tool, so the requested symbol set cannot
diverge after datasets have been prepared.

### `fetch_dataset(symbol, interval="1d", start, end, use_cache=True)` — `tools/dataset.py`
Controller-side fetch/cache service. Each resolved symbol is fetched or loaded
once per query; the resulting DataFrame is shared with metrics, narration, and
chart generation. Daily data defaults
to the latest 10 years. Local files must be fresh and cover the requested start
date; explicit periods use distinct cache filenames. Returns JSON:
`file`, `rows`, `columns`, `start`, `end`, `source` (`local`/`cache`/`fetched`) and a
small `preview`. If the ticker 404s (delisted/renamed), it strips the exchange
suffix, resolves the underlying name live, and retries once — e.g.
`TATAMOTORS.NS` → `TMPV.NS` (Tata Motors demerger). Cache name is
`<CODE>_<RANGE>_<INTERVAL>.csv`; the interval is matched
exactly from the filename, so `1m` (minute) and `1M` (monthly) never collide.
Free Yahoo v8 (no key): `1d` spans years, `1m` covers ~last 60 days only.

### Deterministic metrics and charts

`data/metrics.py` calculates latest Close, daily change, 50/200-session SMAs,
and 52-week/1/3/5-year returns. Return baselines use the last available trading
row on or before each target date, preferring adjusted close per row and falling
back to close where it is unavailable. Insufficient history is represented as
`null` in the API and “unavailable” in the prompt. `charts.py` consumes the same
prepared frames: one stock produces monthly candlesticks; multiple stocks
produce a comparison line chart.

### `execute_python(code, data)` — `tools/sandbox.py`
Optional local-development tool, disabled by default and omitted from the model
tool list unless `ALLOW_CODE_EXECUTION=1` is set. It receives the already-prepared
DataFrame and cannot fetch a second version. It is for calculations only; charts
are owned by `charts.py`. Its blocklist is not a sandbox; production startup
rejects in-process model code execution.

---

## 3. Data & `store/` lifecycle

| Dir | Lifecycle | Contents |
|-----|-----------|--------------|
| `store/artifacts/` | Optional canonical inputs, backed up by the operator | No sample data is committed |
| `store/cache/` | Re-downloadable Yahoo datasets, range-aware | Created on demand |
| `store/charts/` | Generated PNG charts with a configurable cleanup TTL | Created on demand |

Runtime data is ignored by Git. Back up `artifacts/` if you maintain canonical
datasets; `cache/` can be regenerated.

**Data-source map (researched this project):**

| Need | Free source | Paid/licensed |
|------|-------------|---------------|
| Daily OHLCV years | Yahoo `TATASTEEL.NS`, NSE archives, `Tilak999/NSE-Data-bank` (daily bhavcopy, auto-updated) | — |
| Intraday `1m` | Yahoo (60d), Upstox history API ₹0 (from 2022), `openchart` (currently flaky) | Kite Connect ₹500/mo |
| Tick / 5-sec bars | Broker WebSocket aggregated yourself (Upstox free, Kite ₹500) | NSE TBT / TickData |
| Per-order time+price | — | NDAL order/trade subscription only |
| Live snapshot | Yahoo `v8/chart` meta (~15 min delayed) | Broker WebSocket |

---

## 4. Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements-deploy.txt   # slim runtime for web app
cp .env.example .env                     # set GEMINI_API_KEY + APP_USERNAME/PASSWORD
```

The checked-in template has blank secret values. Set a valid `GEMINI_API_KEY`;
for local development, set `APP_ENV=development`. Never put real credentials
in committed files.

**Security:** A Gemini API key was previously committed in repository history.
If that key has not already been revoked, revoke it before deploying. Put a new
key only in a local `.env` or the deployment platform's secret manager.

Minimal runtime deps: `pandas matplotlib python-dotenv google-genai requests fastapi uvicorn`.
`requirements.txt` carries extra lab packages for local work; the deployed web app uses
the slim `requirements-deploy.txt` instead.

## 5. Usage

```bash
python agent.py                                                        # interactive: keeps asking, 'exit' to stop
python agent.py --instruction "Analyze TATASTEEL trend, MA50 vs MA200" # one-shot
python agent.py --instruction "Compare RELIANCE vs TATASTEEL"          # resolves + fetches both
python agent.py --instruction "Plot TATASTEEL.NS close over time" --out chart_v1.png --max-turns 8 -v
python agent.py --csv store/artifacts/TATASTEEL_10Y_daily.csv --model gemini-2.0-flash
```

Interactive mode prints `Query >`, runs that query end-to-end, prints the answer, and
returns to `Query >` for the next one. Each query is independent (no chat memory);
`exit`, `quit`, `q`, or Ctrl+C stops it. Ctrl+C during a run cancels that query only.

The CLI and web UI both call the same controller, so symbol resolution, data
validation, chart selection, and provider error handling are consistent.

## 6. Deploy (analysis-only web app)

The deployment layer is a single FastAPI service with a self-contained browser UI.
It has **no broker connection and no buy/sell/exit endpoint** — analysis only.

### Run locally

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements-deploy.txt
cp .env.example .env          # set GEMINI_API_KEY; set APP_USERNAME + APP_PASSWORD
# For local development, set APP_ENV=development in .env.
PYTHONPATH=src uvicorn stock_agent.web.app:app --reload --port 8000
# open http://localhost:8000
```

### Docker

```bash
docker build -t stock-analyst .
docker run --rm -p 8000:8000 --env-file .env \
  -v "$PWD/store:/app/store" stock-analyst
```

### Render / Railway / Fly / VPS

- Deploy as a **Docker** service; the image starts uvicorn on `$PORT`.
- Health check path: **`/health`**.
- Set `GEMINI_API_KEY` and both `APP_USERNAME` and `APP_PASSWORD`.
  Production startup fails closed if either credential is missing.
- Mount a persistent volume at `/app/store` (or set `STORE_DIR=/data`) so cached
  CSVs and charts survive restarts.
- Keep **one worker / one instance** (`MAX_CONCURRENT_REQUESTS=1`); production
  startup enforces single-request chart rendering. Scale with separate replicas.
- Free Yahoo data is delayed/EOD-ish, not live tick data.

### Endpoints

| Route | Purpose |
|---|---|
| `GET /` | Browser UI |
| `POST /api/analyze` | JSON body `{"instruction": "...", "max_turns": 8}` → answer JSON |
| `GET /health` | Liveness probe (no auth) |
| `GET /charts/{name}` | Generated chart PNG (auth-protected) |

Provider/API errors use a consistent response shape:
`{"ok": false, "error": {"code": "...", "message": "...", "retryable": true}}`.
Quota/rate-limit responses use HTTP 429; temporarily unavailable models use
HTTP 503; rejected or unsupported requests use HTTP 422.

### Security notes

- Production is the default (`APP_ENV=production`, also set by the Docker image); it requires both
  Basic-auth credentials, and refuses to start if in-process model code execution
  is enabled. `/health` is intentionally unauthenticated.
- `execute_python` is disabled by default. Its blocklist is not a sandbox; only
  opt in for trusted local development. Public code execution requires a separate,
  isolated execution service.
- Never commit `.env` or `src/stock_agent/env/dev.env`.
- For a public deployment, put TLS and request rate limiting in front (reverse
  proxy or platform edge).

## 7. Known issues & history

1. **Historical key exposure**: verify the previously committed Gemini key has
   been revoked. Do not reuse it; store replacement credentials outside Git.
2. **Lost `PR240926/`** (14 NSE EOD files for 24-Sep-2026) during restructuring;
   NSE re-download attempts 404/timeout. Restore to `store/raw/PR240926/` from backup.
   Per-file analysis with samples survives in chat history.
3. **SENSEX 5-sec feather** (12.3M rows, 251 symbols, Jun 29→Sep 24 2026) removed for size;
   Yahoo/NSE give `1m` minimum — 5s only via live-tick aggregation or licensed TBT.
4. **`openchart` charting API currently dead** (`symbolsDynamic` ignores query,
   `symbolHistoricalData` returns `data:[]`); `jugaad-data`/Yahoo used instead.
5. **Backtesting is not implemented.** Analysis output is descriptive and is not
   a tested trading strategy. Add a separately validated backtesting workflow
   before evaluating or deploying strategies.

## 8. Roadmap

- [ ] Add a validated backtester with costs/slippage, Sharpe/drawdown metrics,
      train/validation/test splits, and run evidence before strategy search.
- [ ] Reflection loop (lab M2 pattern): V1 strategy → backtest metrics as external feedback → V2
- [ ] `store/runs/<ts>/` evidence per turn; `prompts/` versioned strategy library
- [ ] Upstox WebSocket live 1m/5s builder; `chart_v1.png` → `store/runs/`
- [ ] Slim `requirements.txt`; `pip install -e .` console entry replacing `agent.py` shim
