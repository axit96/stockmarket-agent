"""Deterministic price and moving-average calculations for daily OHLCV data."""
from __future__ import annotations

from typing_extensions import TypedDict

import pandas as pd


class StockMetrics(TypedDict):
    symbol: str
    company_name: str
    start_date: str | None
    as_of: str | None
    close: float
    daily_change_pct: float | None
    sma_50: float | None
    sma_200: float | None


def calculate_stock_metrics(data: pd.DataFrame, symbol: str) -> StockMetrics:
    """Calculate latest close, daily change, and full-window close SMAs."""
    if "Close" not in data.columns:
        raise ValueError("Dataset is missing the required Close column.")

    date_col = "Date" if "Date" in data.columns else (
        "Datetime" if "Datetime" in data.columns else None
    )
    frame = pd.DataFrame({
        "close": pd.to_numeric(data["Close"], errors="coerce"),
    })
    if date_col:
        frame["date"] = pd.to_datetime(data[date_col], errors="coerce")
        frame = frame.dropna(subset=["date"]).sort_values("date")
    frame = frame.dropna(subset=["close"])
    if frame.empty:
        raise ValueError("Dataset has no valid closing prices.")

    close = frame["close"]
    previous_close = close.iloc[-2] if len(close) > 1 else None
    daily_change_pct = (
        round(float((close.iloc[-1] / previous_close - 1) * 100), 2)
        if previous_close is not None and previous_close != 0
        else None
    )

    first_date = frame["date"].iloc[0] if date_col else None
    latest_date = frame["date"].iloc[-1] if date_col else None
    return {
        "symbol": symbol,
        "company_name": symbol,
        "start_date": first_date.date().isoformat()
        if first_date is not None and pd.notna(first_date) else None,
        "as_of": latest_date.date().isoformat()
        if latest_date is not None and pd.notna(latest_date) else None,
        "close": round(float(close.iloc[-1]), 2),
        "daily_change_pct": daily_change_pct,
        "sma_50": round(float(close.rolling(50, min_periods=50).mean().iloc[-1]), 2)
        if len(close) >= 50 else None,
        "sma_200": round(float(close.rolling(200, min_periods=200).mean().iloc[-1]), 2)
        if len(close) >= 200 else None,
    }
