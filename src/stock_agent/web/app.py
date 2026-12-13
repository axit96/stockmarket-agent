"""FastAPI web app: analysis-only stock agent (no orders, no broker, no trading)."""
from __future__ import annotations

import asyncio
import os
import re
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from stock_agent.agent.controller import run_query
from stock_agent.env.settings import (
    DEFAULT_MODEL,
    STORE_CHARTS,
    logger,
    setup_logging,
)

setup_logging(os.getenv("LOG_LEVEL", "INFO"))

APP_USERNAME = os.getenv("APP_USERNAME", "").strip()
APP_PASSWORD = os.getenv("APP_PASSWORD", "").strip()
AUTH_ENABLED = bool(APP_USERNAME and APP_PASSWORD)

MAX_INSTRUCTION_CHARS = int(os.getenv("MAX_INSTRUCTION_CHARS", "1200"))
WEB_MAX_TURNS = int(os.getenv("WEB_MAX_TURNS", "8"))
MAX_CONCURRENT_REQUESTS = max(1, int(os.getenv("MAX_CONCURRENT_REQUESTS", "1")))
QUEUE_TIMEOUT_S = float(os.getenv("QUEUE_TIMEOUT_S", "10"))
CHART_TTL_DAYS = int(os.getenv("CHART_TTL_DAYS", "7"))
CODE_EXECUTION = os.getenv("ALLOW_CODE_EXECUTION", "1").lower() not in (
    "0", "false", "no", "off",
)
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "").split(",")
    if origin.strip()
]

DISCLAIMER = (
    "Educational analysis only. Not investment advice. "
    "This app does not place buy or sell orders."
)

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_INDEX = _STATIC_DIR / "index.html"
_CHART_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+\.png$")
_SEMAPHORE = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)

security = HTTPBasic(auto_error=False)


def _cleanup_charts() -> None:
    """Delete generated charts older than CHART_TTL_DAYS."""
    cutoff = time.time() - CHART_TTL_DAYS * 86400
    try:
        files = list(STORE_CHARTS.glob("*.png"))
    except OSError:
        return
    for path in files:
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError:
            continue


@asynccontextmanager
async def lifespan(_: FastAPI):
    STORE_CHARTS.mkdir(parents=True, exist_ok=True)
    _cleanup_charts()
    logger.info(
        "Web app ready: model=%s auth=%s code_execution=%s charts=%s",
        DEFAULT_MODEL, AUTH_ENABLED, CODE_EXECUTION, STORE_CHARTS,
    )
    if not AUTH_ENABLED:
        logger.warning(
            "APP_USERNAME/APP_PASSWORD are not set — the analysis API is open. "
            "Set both before exposing this app publicly."
        )
    yield


app = FastAPI(
    title="Stock Market Analyst",
    description="Analysis-only stock agent. No broker connection and no order execution.",
    version="1.0.0",
    lifespan=lifespan,
)

if ALLOWED_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )


def require_auth(
    credentials: HTTPBasicCredentials | None = Depends(security),
) -> None:
    """Optional HTTP Basic auth; enabled only when both env vars are set."""
    if not AUTH_ENABLED:
        return
    valid = credentials is not None and (
        secrets.compare_digest(credentials.username, APP_USERNAME)
        and secrets.compare_digest(credentials.password, APP_PASSWORD)
    )
    if not valid:
        raise HTTPException(
            status_code=401,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "Basic"},
        )


class AnalyzeRequest(BaseModel):
    instruction: str = Field(min_length=2, max_length=MAX_INSTRUCTION_CHARS)
    max_turns: int | None = Field(default=None, ge=2, le=12)


class StockMetricsResponse(BaseModel):
    symbol: str
    company_name: str
    start_date: str | None
    as_of: str | None
    close: float
    daily_change_pct: float | None
    sma_50: float | None
    sma_200: float | None


class AnalyzeResponse(BaseModel):
    ok: bool = True
    text: str
    symbols: list[str]
    stock_metrics: list[StockMetricsResponse]
    chart_url: str | None = None
    chart_type: str | None = None
    turns: int
    elapsed_s: float
    model: str
    disclaimer: str = DISCLAIMER


@app.get("/", response_class=HTMLResponse)
def index(_: None = Depends(require_auth)) -> HTMLResponse:
    if not _INDEX.is_file():
        raise HTTPException(status_code=500, detail="UI file missing.")
    return HTMLResponse(_INDEX.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict:
    """Liveness/readiness probe (no auth, no secrets)."""
    return {
        "ok": True,
        "model": DEFAULT_MODEL,
        "auth_enabled": AUTH_ENABLED,
        "code_execution": CODE_EXECUTION,
    }


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze(
    request: AnalyzeRequest,
    _: None = Depends(require_auth),
) -> AnalyzeResponse:
    instruction = request.instruction.strip()
    if len(instruction) < 2:
        raise HTTPException(status_code=422, detail="Please enter a longer question.")
    if not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not configured on the server.",
        )

    try:
        await asyncio.wait_for(_SEMAPHORE.acquire(), timeout=QUEUE_TIMEOUT_S)
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=429,
            detail="The analyst is busy. Please retry in a moment.",
        ) from exc

    out_path = STORE_CHARTS / f"{secrets.token_hex(16)}.png"
    try:
        result = await run_in_threadpool(
            run_query,
            instruction,
            model=DEFAULT_MODEL,
            out_path=str(out_path),
            max_turns=request.max_turns or WEB_MAX_TURNS,
        )
    except Exception as exc:
        logger.exception("Analysis failed")
        raise HTTPException(
            status_code=502,
            detail="Analysis failed. Check the server logs or try a different question.",
        ) from exc
    finally:
        _SEMAPHORE.release()

    chart_url = None
    chart = result.get("chart")
    if chart:
        chart_path = Path(chart).resolve()
        # Serve any PNG that was generated inside the charts directory,
        # regardless of minor path-resolution differences between host/container.
        if chart_path.suffix.lower() == ".png" and chart_path.is_file():
            try:
                chart_path.relative_to(STORE_CHARTS.resolve())
                chart_url = f"/charts/{chart_path.name}"
            except ValueError:
                # File is outside STORE_CHARTS — copy reference by name only
                # (still served from /charts if it exists there)
                alt = STORE_CHARTS / chart_path.name
                if alt.is_file():
                    chart_url = f"/charts/{alt.name}"

    return AnalyzeResponse(
        text=result.get("text") or "No answer was produced.",
        symbols=result.get("symbols") or [],
        stock_metrics=result.get("stock_metrics") or [],
        chart_url=chart_url,
        chart_type=result.get("chart_type"),
        turns=int(result.get("turns") or 0),
        elapsed_s=float(result.get("elapsed_s") or 0.0),
        model=DEFAULT_MODEL,
    )


@app.get("/charts/{filename}")
def chart(
    filename: str,
    _: None = Depends(require_auth),
) -> FileResponse:
    if not _CHART_NAME_RE.match(filename):
        raise HTTPException(status_code=404, detail="Chart not found.")
    path = STORE_CHARTS / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Chart not found.")
    return FileResponse(
        path,
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=3600"},
    )
