"""Env package: settings, .env loading, logging (no LLM/data imports)."""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

# Force matplotlib to use a non-interactive Agg backend so chart generation
# works in worker threads (e.g., FastAPI/uvicorn) without a GUI display.
os.environ.setdefault("MPLBACKEND", "Agg")

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
for _cand in (Path(__file__).resolve().parent / ".env", Path(__file__).resolve().parent / "dev.env"):
    load_dotenv(dotenv_path=_cand, override=False)
load_dotenv(override=False)

# One writable data root. In containers, mount a volume here (STORE_DIR=/data).
STORE_DIR = Path(os.getenv("STORE_DIR", str(BASE_DIR / "store"))).expanduser()
if not STORE_DIR.is_absolute():
    STORE_DIR = (BASE_DIR / STORE_DIR).resolve()

CSV_PATH = STORE_DIR / "artifacts" / "TATASTEEL_5Y_daily.csv"
STORE_ARTIFACTS = STORE_DIR / "artifacts"
STORE_CACHE = STORE_DIR / "cache"
STORE_CHARTS = STORE_DIR / "charts"
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
DEFAULT_OUT_PATH = "chart_v1.png"
DEFAULT_INSTRUCTION = "Analyze TATASTEEL trend"
DEFAULT_SYMBOL = "TATASTEEL.NS"

# Kill switch for the LLM-generated Python tool. Keep 1 for normal analysis;
# set 0 to disable code execution entirely in a public deployment.
ALLOW_CODE_EXECUTION = os.getenv("ALLOW_CODE_EXECUTION", "1").lower() not in (
    "0", "false", "no", "off",
)

logger = logging.getLogger("agent")


def setup_logging(level_str: str = "INFO") -> int:
    level = getattr(logging, str(level_str).upper(), logging.INFO)
    if not isinstance(level, int):
        level = logging.INFO
    logger.setLevel(level)
    logger.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    return level
