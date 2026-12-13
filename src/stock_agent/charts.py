"""Render analysis charts from already-prepared daily datasets."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import pandas as pd

logger = logging.getLogger("agent")


def _monthly_candles(frame: pd.DataFrame) -> pd.DataFrame:
    month_end = pd.offsets.MonthEnd()
    aggregations = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
    }
    if "Volume" in frame.columns:
        aggregations["Volume"] = "sum"

    monthly = frame.resample(month_end).agg(aggregations)
    for window in (50, 200):
        daily_sma = frame["Close"].rolling(window, min_periods=window).mean()
        monthly[f"SMA{window}"] = daily_sma.resample(month_end).last()
    return monthly.dropna(subset=["Open", "High", "Low", "Close"])


def generate_candlestick_chart(
    data: pd.DataFrame, symbol: str, company_name: str, out_path: Path
) -> None:
    date_column = "Date" if "Date" in data.columns else "Datetime"
    required = {date_column, "Open", "High", "Low", "Close"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(
            f"{symbol} chart data is missing columns: {', '.join(sorted(missing))}"
        )

    frame = data.copy()
    frame[date_column] = pd.to_datetime(frame[date_column], errors="coerce")
    frame = (
        frame.dropna(subset=[date_column])
        .sort_values(date_column)
        .set_index(date_column)
    )
    columns = ["Open", "High", "Low", "Close"]
    if "Volume" in frame.columns:
        columns.append("Volume")
    frame = frame[columns].apply(pd.to_numeric, errors="coerce").dropna(
        subset=["Open", "High", "Low", "Close"]
    )
    if frame.empty:
        raise ValueError(f"{symbol} chart data has no valid OHLC rows")
    if "Volume" in frame.columns:
        frame["Volume"] = frame["Volume"].fillna(0)
    frame = _monthly_candles(frame)
    if frame.empty:
        raise ValueError(f"{symbol} chart data has no valid monthly OHLC rows")

    import mplfinance as mpf

    addplots = [
        mpf.make_addplot(
            frame[f"SMA{window}"],
            color=color,
            width=1.5,
            label=f"SMA {window} (daily)",
        )
        for window, color in ((50, "#2563eb"), (200, "#f97316"))
        if frame[f"SMA{window}"].notna().any()
    ]
    plot_columns = ["Open", "High", "Low", "Close"]
    if "Volume" in frame.columns:
        plot_columns.append("Volume")
    mpf.plot(
        frame[plot_columns],
        type="candle",
        addplot=addplots or None,
        style="yahoo",
        volume="Volume" in frame.columns,
        title=f"{company_name} Candlestick Chart",
        savefig=dict(fname=str(out_path), dpi=300, bbox_inches="tight"),
        warn_too_much_data=len(frame) + 1,
        figratio=(22, 10),
        figscale=1.2,
        update_width_config=dict(candle_width=1.0, volume_width=0.75),
    )


def generate_comparison_chart(
    stocks: Sequence[tuple[str, str, pd.DataFrame]], out_path: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        plt.figure(figsize=(12, 6))
        plotted = 0
        for symbol, company_name, source in stocks:
            data = source.copy()
            date_column = "Date" if "Date" in data.columns else "Datetime"
            close_column = "AdjClose" if "AdjClose" in data.columns else "Close"
            if date_column not in data.columns or close_column not in data.columns:
                logger.warning(
                    "Skipping comparison line for %s: missing date or close data",
                    symbol,
                )
                continue
            data[date_column] = pd.to_datetime(data[date_column], errors="coerce")
            data[close_column] = pd.to_numeric(data[close_column], errors="coerce")
            data = data.dropna(subset=[date_column, close_column]).sort_values(date_column)
            if data.empty:
                logger.warning(
                    "Skipping comparison line for %s: no valid prices", symbol
                )
                continue
            plt.plot(
                data[date_column],
                data[close_column],
                label=company_name,
                linewidth=2,
            )
            plotted += 1

        if not plotted:
            raise ValueError(
                "No valid price data available for comparison: "
                + ", ".join(symbol for symbol, _, _ in stocks)
            )

        plt.title(
            "Close Price Comparison: "
            + " vs ".join(company_name for _, company_name, _ in stocks),
            fontsize=14,
        )
        plt.xlabel("Date")
        plt.ylabel("Price (₹)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(str(out_path), dpi=300, bbox_inches="tight")
    finally:
        plt.close()
