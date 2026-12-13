# StockMarket Agent — Tata Steel (Single Agent + Tools)

An agentic stock-analysis CLI: ask in plain English about (currently) Tata Steel
5-year daily data — or any NSE symbol via free Yahoo history — and get back
computed stats, buy/sell analysis, and matplotlib charts. One LLM (Gemini) drives
a **ReAct tool loop**: it resolves the symbol, fetches history only when missing,
and runs Python only when computation/charting is needed.

> Status: architecture **A (single agent + tools)** implemented and verified
> offline. Live LLM loop tested end-to-end; `gemini-3.5-flash-lite` returned
> `503 high-demand` at test time — retry or `--model gemini-2.0-flash`.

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
│   │   └── loaders.py            # load_data(), describe_data() — OHLCV schema helpers
│   ├── tools/                    # pure functions, NO LLM imports (LLM-callable)
│   │   ├── symbols.py            # find_symbols(query, limit) — live Yahoo name search
│   │   ├── dataset.py            # fetch_dataset(symbol, ...) — Yahoo v8 + local cache
│   │   ├── sandbox.py            # execute_python(code, symbol, out_path) — safety + stdout + chart detect
│   │   ├── safety.py             # BLOCKED_PATTERNS, is_safe_code(), SecurityError
│   │   └── backtest.py           # EMPTY — next: strategy backtester (Sharpe/DD/costs)
│   ├── agent/
│   │   ├── instructions.py       # SYSTEM_PROMPT + build_task_message() — ALL prompt text lives here
│   │   ├── client.py             # run_agent_loop() — ReAct turns, FunctionDeclarations, break rules
│   │   └── controller.py         # run_query() shared by CLI + web, interactive CLI, main()
│   ├── web/                      # deployment layer (analysis only, no orders)
│   │   ├── app.py                # FastAPI: /, /api/analyze, /healthz, /charts/{name}
│   │   └── static/index.html     # self-contained browser UI
│   └── eval/
│       └── metrics.py            # EMPTY — next: CAGR/Sharpe/drawdown/turnover, walk-forward
└── store/                        # git-ignored runtime data (see §3)
    ├── artifacts/                # canonical inputs the agent reads
    ├── cache/                    # disposable re-downloads (safe to delete)
    ├── raw/                      # untouched vendor dumps (currently empty — PR240926 lost, see §6)
    ├── archive/                  # retired files (currently empty)
    └── runs/                     # per-execution evidence (empty — to be wired)
```

Import rule (one way only): `agent → tools → data/env`. Tools never import the agent.

### 1.2 Runtime flow

```mermaid
flowchart TD
    U[User: CLI --instruction or prompt] --> C[controller.main]
    C --> R[resolve symbols + fetch datasets]
    R --> LOOP[run_agent_loop max 5 turns]
    LOOP --> M{model reply?}
    M -- final text --> OUT[print answer + chart path]
    M -- find_symbols --> FS[data/symbols.py: Yahoo search] --> LOOP
    M -- fetch_dataset --> H[tools/dataset.py: Yahoo v8 → store/cache] --> LOOP
    M -- execute_python --> S[tools/sandbox.py: safety → exec → stdout/chart] --> LOOP
```

### 1.3 ReAct turn sequence

```mermaid
sequenceDiagram
    participant Main as controller.main
    participant LLM as Gemini + system_instruction
    participant T as tools (local)
    Main->>LLM: task message + data summary
    loop up to max_turns
        LLM-->>Main: text and/or function_call
        alt function_call find_symbols
            Main->>T: Yahoo name search → tickers
            T-->>Main: JSON matches
            Main->>LLM: function_response
        else function_call fetch_dataset
            Main->>T: Yahoo fetch → cache CSV
            T-->>Main: JSON (file, rows, range, preview)
            Main->>LLM: function_response
        else function_call execute_python
            Main->>T: safety gate → exec(data) → stdout/chart
            T-->>Main: JSON result
            Main->>LLM: function_response
        else final text
            Main-->>Main: break → print
        end
    end
```

### 1.4 Loop break conditions (`agent/client.py`)

| # | Condition | Why |
|---|-----------|-----|
| 1 | Model returns text with no `function_call` | Answer complete |
| 2 | `turns >= max_turns` (`--max-turns`, default 5) | Cost/latency cap |
| 3 | Identical `(tool, args)` repeated | Model stuck → told to conclude |
| 4 | 2 tool errors in a row | Bad args/code → stop, surface error |

### 1.5 Why single agent + tools (not multi-agent)

The pipeline is **sequential and narrow** (resolve → fetch → analyze → maybe chart):
one ReAct loop = 1 context, 1 prompt, 1 transcript to eval. A supervisor/workers
setup (boss LLM + history/analysis/chart agents) costs 4× calls and adds routing
failures — justified only when peer agents must *debate* (technician vs risk
manager). Each step here is already an agent-shaped function
`(instruction, tools, schema) → output`, so a step can be promoted to a real
sub-agent later without rewiring.

---

## 2. Tools (what the model can call)

### Symbol resolution — `data/symbols.py`

No alias table and no cache. Names resolve in two steps per request:

1. **Explicit tickers** — `RELIANCE.NS`, `^NSEI` (already a symbol, no lookup).
2. **Live Yahoo Finance search** — every other name-like phrase in the request
   (max 5 queries) is sent to Yahoo and limited to the best matches. Generic
   re-phrasings (singular, reversed, compact) are tried for better hit rate.
   A concatenated token is split into two words (`tatamotors` → `tata motors`),
   and a ticker-like token with no search hit is validated directly as
   `<TOKEN>.NS` / `<TOKEN>.BO`.

`resolve_symbols("Compare Apple vs Tata Steel")` → `[AAPL, TATASTEEL.NS]`, and the
controller then fetches each dataset before the LLM loop.

### `find_symbols(query, limit=5)` — `tools/symbols.py`
LLM-callable wrapper over the live Yahoo search. Every call hits the network
(no cache). Returns JSON matches with `symbol`, `name`, `exchange` and
`quote_type`, ranked NSE → BSE → US → others.

### `fetch_dataset(symbol, interval="1d", start, end, use_cache=True)` — `tools/dataset.py`
Fetches or reuses one OHLCV dataset for a finalized ticker. Returns JSON:
`file`, `rows`, `columns`, `start`, `end`, `source` (`local`/`cache`/`fetched`) and a
small `preview`. If the ticker 404s (delisted/renamed), it strips the exchange
suffix, resolves the underlying name live, and retries once — e.g.
`TATAMOTORS.NS` → `TMPV.NS` (Tata Motors demerger). Cache name is
`<CODE>_<RANGE>_<INTERVAL>.csv`; the interval is matched
exactly from the filename, so `1m` (minute) and `1M` (monthly) never collide.
Free Yahoo v8 (no key): `1d` spans years, `1m` covers ~last 60 days only.

### `execute_python(code, symbol="TATASTEEL", out_path="chart_v1.png")` — `tools/sandbox.py`
Blocklist gate (`safety.py`) → resolves dataset (local artifact for Tata Steel,
else fetch-then-cache) → `exec` with `{data, pd, Path}` → captures stdout
(4k cap) → reports `chart` **only if the PNG is newly created** (mtime check
avoids stale-file false positives). Code runs only when the model asks —
pure explanations use zero tools.

---

## 3. Data & `store/` lifecycle

| Dir | Lifecycle | Contents now |
|-----|-----------|--------------|
| `store/artifacts/` | Canonical inputs, named/versioned, backed up | `TATASTEEL_5Y_daily.csv` — 1241 rows, 2021-09-27→2026-09-25, `Date,Open,High,Low,Close,AdjClose,Volume` |
| `store/cache/` | Disposable re-downloads | `TATASTEEL_8d_1m_daily.csv` (1803×1m bars Sep 21–25 2026), `TATASTEEL_NS_1d.csv` |
| `store/raw/` | Untouched vendor dumps, never edited | empty |
| `store/archive/` | Retired, off every import path | empty |
| `store/runs/` | Per-run evidence `run_<ts>/{instruction,code,metrics,chart}` | empty — to wire |

One-liner: `raw` in → `artifacts` curated → `cache` transient → `runs` proof → `archive` retired.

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

**⚠️ Security:** `GEMINI_API_KEY` was accidentally committed in git history (`"updating api keys"` commit). **Rotate that key before deploying** — it is compromised. The `dev.env` file has been removed from tracking; use `.env.example` as the template and set real secrets in your platform's environment variables, never in committed files.

Minimal runtime deps: `pandas matplotlib python-dotenv google-genai requests fastapi uvicorn`.
`requirements.txt` carries extra lab packages for local work; the deployed web app uses
the slim `requirements-deploy.txt` instead.

## 5. Usage

```bash
python agent.py                                                        # interactive: keeps asking, 'exit' to stop
python agent.py --instruction "Analyze TATASTEEL trend, MA50 vs MA200" # one-shot
python agent.py --instruction "Compare RELIANCE vs TATASTEEL"          # resolves + fetches both
python agent.py --instruction "Plot Close over time" --out chart_v1.png --max-turns 8 -v
python agent.py --csv store/artifacts/TATASTEEL_5Y_daily.csv --model gemini-2.0-flash
```

Interactive mode prints `Query >`, runs that query end-to-end, prints the answer, and
returns to `Query >` for the next one. Each query is independent (no chat memory);
`exit`, `quit`, `q`, or Ctrl+C stops it. Ctrl+C during a run cancels that query only.

Verified: `execute_python(print(mean))` → `143.20, 1241 rows, chart None`;
chart code → real PNG path; `--help` and missing-CSV (`exit 1`) paths clean.

## 6. Deploy (analysis-only web app)

The deployment layer is a single FastAPI service with a self-contained browser UI.
It has **no broker connection and no buy/sell/exit endpoint** — analysis only.

### Run locally

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements-deploy.txt
cp .env.example .env          # set GEMINI_API_KEY; set APP_USERNAME + APP_PASSWORD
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
- Health check path: **`/healthz`**.
- Set `GEMINI_API_KEY`, and **always** set both `APP_USERNAME` and `APP_PASSWORD`
  for a public URL (HTTP Basic auth).
- Mount a persistent volume at `/app/store` (or set `STORE_DIR=/data`) so cached
  CSVs and charts survive restarts.
- Keep **one worker / one instance** (`MAX_CONCURRENT_REQUESTS=1`); the Python
  execution and matplotlib are in-process. Scale by adding replicas.
- Free Yahoo data is delayed/EOD-ish, not live tick data.

### Endpoints

| Route | Purpose |
|---|---|
| `GET /` | Browser UI |
| `POST /api/analyze` | JSON body `{"instruction": "...", "max_turns": 8}` → answer JSON |
| `GET /healthz` | Liveness/readiness probe (no auth) |
| `GET /charts/{name}` | Generated chart PNG (auth-protected) |

### Security notes

- `execute_python` runs LLM-generated code **in-process** with a blocklist, not a
  hardened sandbox. Keep the app private or behind auth; never expose it as a
  public multi-tenant code runner. Set `ALLOW_CODE_EXECUTION=0` to disable code
  execution, or move it to an isolated worker/container for public use.
- Never commit `.env` or `src/stock_agent/env/dev.env`.
- For a public deployment, put TLS and request rate limiting in front (reverse
  proxy or platform edge).

## 7. Known issues & history

1. **Exposed key**: `GEMINI_API_KEY` committed in `dev.env` — rotate immediately.
2. **Lost `PR240926/`** (14 NSE EOD files for 24-Sep-2026) during restructuring;
   NSE re-download attempts 404/timeout. Restore to `store/raw/PR240926/` from backup.
   Per-file analysis with samples survives in chat history.
3. **SENSEX 5-sec feather** (12.3M rows, 251 symbols, Jun 29→Sep 24 2026) removed for size;
   Yahoo/NSE give `1m` minimum — 5s only via live-tick aggregation or licensed TBT.
4. **`openchart` charting API currently dead** (`symbolsDynamic` ignores query,
   `symbolHistoricalData` returns `data:[]`); `jugaad-data`/Yahoo used instead.
5. **Exec guard is blocklist-only** (`os.system`, `eval`, risky imports) with full
   `__builtins__` — bypassable. Roadmap: sandbox (Docker/E2B or Gemini code-execution tool).
6. `eval/metrics.py` + `tools/backtest.py` empty → loop optimizes nothing yet;
   add Sharpe/drawdown/turnover/costs + walk-forward before strategy search.

## 8. Roadmap

- [ ] `tools/backtest.py`: vectorized backtester + costs/slippage; `eval/metrics.py`: Sharpe/DD/turnover, train/valid/test split, leaderboard in `store/runs/`
- [ ] Reflection loop (lab M2 pattern): V1 strategy → backtest metrics as external feedback → V2
- [ ] `store/runs/<ts>/` evidence per turn; `prompts/` versioned strategy library
- [ ] Upstox WebSocket live 1m/5s builder; `chart_v1.png` → `store/runs/`
- [ ] Slim `requirements.txt`; `pip install -e .` console entry replacing `agent.py` shim
