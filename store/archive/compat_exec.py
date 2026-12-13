"""ARCHIVED compat exec (dead — zero callers since ReAct loop).

Moved out of src/stock_agent/agent/controller.py on 2026-09-28.
Live path is now tools/sandbox.py:execute_python (safety + stdout + new-file chart detect).
Kept here for reference only — do not import.
"""
from __future__ import annotations

import io
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd

from stock_agent.tools.safety import SecurityError, is_safe_code


def run_agent_code(code: str, data: pd.DataFrame, out_path: str) -> Path | None:
    """Direct exec bypassing the loop (no stdout capture return, stale-chart blind)."""
    ok, pat = is_safe_code(code)
    if not ok:
        raise SecurityError(f"Blocked unsafe code pattern: {pat!r}. Refusing to exec().")
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            exec(code, {"__builtins__": __builtins__, "data": data, "pd": pd, "Path": Path})  # noqa: S102
    except Exception as exc:
        raise RuntimeError(f"Generated code failed to execute: {exc}") from exc
    out = Path(out_path)
    return out if out.is_file() else None


def run_chart_code(code: str, data: pd.DataFrame, out_path: str) -> Path:
    saved = run_agent_code(code, data, out_path)
    if saved is None:
        raise FileNotFoundError(f"Code ran but did not create expected image: {Path(out_path).resolve()}.")
    return saved
