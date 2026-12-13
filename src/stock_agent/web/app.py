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
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from stock_agent.agent.client import AgentRequestError
from stock_agent.agent.controller import (
    AnalysisDataError,
    AnalysisInputError,
    run_query,
)
from stock_agent.env.settings import (
    ALLOW_CODE_EXECUTION,
    DEFAULT_MODEL,
    STORE_CHARTS,
    logger,
    setup_logging,
)

setup_logging(os.getenv("LOG_LEVEL", "INFO"))

APP_USERNAME = os.getenv("APP_USERNAME", "").strip()
APP_PASSWORD = os.getenv("APP_PASSWORD", "").strip()
AUTH_ENABLED = bool(APP_USERNAME and APP_PASSWORD)
APP_ENV = os.getenv("APP_ENV", "production").strip().lower()

MAX_INSTRUCTION_CHARS = int(os.getenv("MAX_INSTRUCTION_CHARS", "1200"))
WEB_MAX_TURNS = int(os.getenv("WEB_MAX_TURNS", "8"))
MAX_CONCURRENT_REQUESTS = max(1, int(os.getenv("MAX_CONCURRENT_REQUESTS", "1")))
QUEUE_TIMEOUT_S = float(os.getenv("QUEUE_TIMEOUT_S", "10"))
CHART_TTL_DAYS = int(os.getenv("CHART_TTL_DAYS", "7"))
CODE_EXECUTION = ALLOW_CODE_EXECUTION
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
    if APP_ENV != "development":
        if not os.getenv("GEMINI_API_KEY"):
            raise RuntimeError("Production requires GEMINI_API_KEY.")
        if not AUTH_ENABLED:
            raise RuntimeError(
                "Production requires both APP_USERNAME and APP_PASSWORD."
            )
        if CODE_EXECUTION:
            raise RuntimeError(
                "In-process model code execution is not allowed in production. "
                "Use an isolated execution service instead."
            )
        if MAX_CONCURRENT_REQUESTS != 1:
            raise RuntimeError(
                "Production requires MAX_CONCURRENT_REQUESTS=1 because chart "
                "rendering uses process-global matplotlib state."
            )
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
    return_52w: float | None
    return_1y: float | None
    return_3y: float | None
    return_5y: float | None


class AnalyzeResponse(BaseModel):
    ok: bool = True
    text: str
    symbols: list[str]
    stock_metrics: list[StockMetricsResponse]
    chart_url: str | None = None
    chart_type: str | None = None
    chart_error: str | None = None
    turns: int
    elapsed_s: float
    model: str
    disclaimer: str = DISCLAIMER


class ApiError(BaseModel):
    code: str
    message: str
    retryable: bool = False


class ApiErrorResponse(BaseModel):
    ok: bool = False
    error: ApiError


def _error_response(
    code: str, message: str, status_code: int, *, retryable: bool = False
) -> JSONResponse:
    body = ApiErrorResponse(
        error=ApiError(code=code, message=message, retryable=retryable)
    )
    return JSONResponse(status_code=status_code, content=body.model_dump())


@app.exception_handler(RequestValidationError)
async def request_validation_error_handler(
    _request, _exc: RequestValidationError
) -> JSONResponse:
    return _error_response(
        "invalid_request",
        "Request validation failed. Check the instruction and max_turns values.",
        422,
    )


@app.get("/", response_class=HTMLResponse)
def index(_: None = Depends(require_auth)) -> HTMLResponse:
    if not _INDEX.is_file():
        raise HTTPException(status_code=500, detail="UI file missing.")
    return HTMLResponse(_INDEX.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict:
    """Liveness probe (no auth, no secrets)."""
    return {
        "ok": True,
        "model": DEFAULT_MODEL,
        "auth_enabled": AUTH_ENABLED,
        "code_execution": CODE_EXECUTION,
    }


@app.post(
    "/api/analyze",
    response_model=AnalyzeResponse,
    responses={
        422: {"model": ApiErrorResponse, "description": "Request cannot be analyzed"},
        429: {"model": ApiErrorResponse, "description": "Provider quota or service queue limit"},
        502: {"model": ApiErrorResponse, "description": "Provider or market-data failure"},
        503: {"model": ApiErrorResponse, "description": "Server configuration or model unavailable"},
    },
)
async def analyze(
    request: AnalyzeRequest,
    _: None = Depends(require_auth),
) -> AnalyzeResponse | JSONResponse:
    instruction = request.instruction.strip()
    if len(instruction) < 2:
        return _error_response(
            "invalid_request",
            "Please enter a longer question.",
            422,
        )
    if not os.getenv("GEMINI_API_KEY"):
        return _error_response(
            "configuration_error",
            "GEMINI_API_KEY is not configured on the server.",
            503,
        )

    try:
        await asyncio.wait_for(_SEMAPHORE.acquire(), timeout=QUEUE_TIMEOUT_S)
    except asyncio.TimeoutError:
        return _error_response(
            "service_busy",
            "The analyst is busy. Please retry in a moment.",
            429,
            retryable=True,
        )

    out_path = STORE_CHARTS / f"{secrets.token_hex(16)}.png"
    try:
        result = await run_in_threadpool(
            run_query,
            instruction,
            model=DEFAULT_MODEL,
            out_path=str(out_path),
            max_turns=request.max_turns or WEB_MAX_TURNS,
        )
    except AgentRequestError as exc:
        logger.warning("Analysis rejected by provider (%s)", exc.code)
        return _error_response(
            exc.code,
            str(exc),
            exc.http_status,
            retryable=exc.retryable,
        )
    except AnalysisInputError as exc:
        return _error_response(
            "symbol_not_resolved",
            str(exc),
            422,
        )
    except AnalysisDataError as exc:
        return _error_response(
            "market_data_unavailable",
            str(exc),
            502,
            retryable=True,
        )
    except Exception:
        logger.exception("Analysis failed")
        return _error_response(
            "analysis_failed",
            "Analysis failed. Check the server logs or try a different question.",
            502,
        )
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
        chart_error=result.get("chart_error"),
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
