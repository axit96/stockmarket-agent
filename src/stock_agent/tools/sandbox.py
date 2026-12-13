"""Tools: execute_python sandbox (safety gate + stdout capture + chart detect)."""
from __future__ import annotations

import io
import json
import time
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd

from stock_agent.env.settings import ALLOW_CODE_EXECUTION, logger
from stock_agent.tools.safety import SecurityError, is_safe_code

MAX_STDOUT = 4000


def execute_python(
    code: str, *, data: pd.DataFrame
) -> str:
    """Run optional analysis code against one prepared frame and return stdout.

    This is an opt-in local tool, not a process sandbox. The caller supplies the
    same prepared dataset already used for deterministic metrics and charts.
    """
    if not ALLOW_CODE_EXECUTION:
        return json.dumps({
            "ok": False,
            "error": "Code execution is disabled on this server (ALLOW_CODE_EXECUTION=0).",
            "hint": "Answer from the dataset summary or enable code execution.",
        })
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Prepared analysis data must be a pandas DataFrame.")

    t0 = time.perf_counter()
    ok, pat = is_safe_code(code)
    if not ok:
        raise SecurityError(f"Blocked unsafe code pattern: {pat!r}. Refusing to exec().")

    buf = io.StringIO()
    exec_globals: dict = {
        "__builtins__": __builtins__,
        "data": data.copy(),
        "pd": pd,
        "Path": Path,
    }
    try:
        with redirect_stdout(buf):
            exec(code, exec_globals)  # noqa: S102 - guarded by blocklist + intentional use
    except Exception as exc:
        logger.error("Tool execute_python failed: %s", exc)
        return json.dumps({"ok": False, "error": f"{exc}", "stdout": buf.getvalue()[-MAX_STDOUT:]})

    result = {
        "ok": True,
        "stdout": buf.getvalue()[-MAX_STDOUT:],
        "rows": len(data),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    logger.info("execute_python ok rows=%d", len(data))
    return json.dumps(result)
