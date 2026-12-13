"""Data package: generic OHLCV loaders + schema helpers (no LLM imports)."""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from stock_agent.env.settings import CSV_PATH, logger


def describe_data(data: pd.DataFrame, symbol: str = "TATASTEEL", max_rows: int = 3) -> str:
    try:
        n = len(data)
        cols = ", ".join(data.columns.tolist())
        label = (symbol or "TATASTEEL").upper().replace(".NS", "").replace("^", "")
        date_col = "Date" if "Date" in data.columns else ("Datetime" if "Datetime" in data.columns else None)
        if date_col and n:
            start = pd.to_datetime(data[date_col]).min()
            end = pd.to_datetime(data[date_col]).max()
            return f"{label}, {n} rows (daily) from {start.date()} to {end.date()}. Columns: {cols}."
        return f"{label}, {n} rows. Columns: {cols}."
    except Exception:
        return f"{symbol} data with columns: {', '.join(data.columns.tolist())}."


def load_data(csv_path: str | Path = CSV_PATH) -> pd.DataFrame:
    """Load a daily OHLCV CSV: Date,Open,High,Low,Close,AdjClose,Volume."""
    t0 = time.perf_counter()
    logger.info("Loading data from '%s'...", csv_path)
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        logger.error("Data file not found: %s", csv_path.resolve())
        raise FileNotFoundError(f"CSV not found: {csv_path.resolve()}")

    data = pd.read_csv(csv_path)
    data.columns = [c.strip() for c in data.columns.astype(str)]

    if "Date" in data.columns:
        data["Date"] = pd.to_datetime(data["Date"], format="mixed", dayfirst=False, errors="coerce")
        if data["Date"].isna().all():
            logger.warning("Date column could not be parsed, retrying...")
            data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    elif "Datetime" in data.columns:
        data["Datetime"] = pd.to_datetime(data["Datetime"], format="mixed", errors="coerce")

    logger.info(
        "Data loaded: %d rows, %d columns (%s) in %.2f seconds.",
        data.shape[0], data.shape[1], ", ".join(data.columns.tolist()),
        time.perf_counter() - t0,
    )
    return data
