"""Tools: execute_python sandbox (safety gate + stdout capture + chart detect)."""
from __future__ import annotations

import io
import json
import time
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd

from stock_agent.data.loaders import load_data
from stock_agent.env.settings import ALLOW_CODE_EXECUTION, BASE_DIR, logger
from stock_agent.tools.safety import SecurityError, is_safe_code

MAX_STDOUT = 4000


def resolve_dataset(symbol: str = "TATASTEEL") -> Path:
    """Resolve a name/ticker, then fetch/reuse its CSV via the dataset tool."""
    from stock_agent.data.symbols import resolve_symbol
    from stock_agent.tools.dataset import fetch_dataset

    # LLM sometimes passes a phrase ("RELIANCE vs TATASTEEL") — take first ticker.
    sym = resolve_symbol(symbol or "TATASTEEL")
    meta = json.loads(fetch_dataset(symbol=sym, interval="1d"))
    if not meta.get("ok"):
        raise RuntimeError(meta.get("error") or f"Could not fetch data for {sym}")
    return Path(meta["file"])


def execute_python(code: str, symbol: str = "TATASTEEL", out_path: str = "chart_v1.png") -> str:
    """Run analysis code with `data` preloaded; return stdout + chart flag as JSON text.

    The model must print() results and use existing `data` (pd + Path available).
    """
    if not ALLOW_CODE_EXECUTION:
        return json.dumps({
            "ok": False,
            "error": "Code execution is disabled on this server (ALLOW_CODE_EXECUTION=0).",
            "hint": "Answer from the dataset summary or enable code execution.",
        })

    t0 = time.perf_counter()
    ok, pat = is_safe_code(code)
    if not ok:
        raise SecurityError(f"Blocked unsafe code pattern: {pat!r}. Refusing to exec().")

    out = Path(out_path)
    if not out.is_absolute():
        out = BASE_DIR / out
    before = out.stat().st_mtime_ns if out.is_file() else None
    csv = resolve_dataset(symbol)
    data = load_data(csv)
    buf = io.StringIO()
    exec_globals: dict = {"__builtins__": __builtins__, "data": data, "pd": pd, "Path": Path}
    try:
        with redirect_stdout(buf):
            exec(code, exec_globals)  # noqa: S102 - guarded by blocklist + intentional use
    except Exception as exc:
        logger.error("Tool execute_python failed: %s", exc)
        return json.dumps({"ok": False, "error": f"{exc}", "stdout": buf.getvalue()[-MAX_STDOUT:]})

    out = Path(out_path)
    if not out.is_absolute():
        out = BASE_DIR / out
    after = out.stat().st_mtime_ns if out.is_file() else None
    made_chart = after is not None and after != before
    result = {
        "ok": True,
        "stdout": buf.getvalue()[-MAX_STDOUT:],
        "chart": str(out.resolve()) if made_chart else None,
        "rows": len(data),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    logger.info("execute_python ok rows=%d chart=%s", len(data), result["chart"])
    return json.dumps(result)
