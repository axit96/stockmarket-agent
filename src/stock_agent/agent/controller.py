"""Shared stock-analysis workflow for the CLI and web API."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import TypedDict

import pandas as pd

from stock_agent.agent.client import run_agent_loop
from stock_agent.charts import generate_candlestick_chart, generate_comparison_chart
from stock_agent.data.loaders import describe_data, load_data
from stock_agent.data.metrics import StockMetrics, calculate_stock_metrics
from stock_agent.data.symbols import (
    DEFAULT_SYMBOL,
    company_name_for_symbol,
    resolve_symbols,
)
from stock_agent.env.settings import (
    BASE_DIR,
    DEFAULT_MODEL,
    DEFAULT_OUT_PATH,
    logger,
    setup_logging,
)
from stock_agent.tools.dataset import fetch_dataset


_EXIT_WORDS = {"exit", "quit", "q", ":q", "bye"}


class AnalysisInputError(ValueError):
    """A user request cannot be run as written."""


class AnalysisDataError(RuntimeError):
    """One or more datasets needed for the requested analysis are unavailable."""


@dataclass(frozen=True)
class PreparedStock:
    """One resolved stock and its single authoritative loaded dataset."""

    metrics: StockMetrics
    data: pd.DataFrame
    source: str
    dataset_file: Path


@dataclass(frozen=True)
class PreparedAnalysis:
    """Resolved stocks and the shared summary consumed by the agent and charts."""

    stocks: tuple[PreparedStock, ...]
    summary: str


class AnalysisResult(TypedDict):
    text: str
    chart: str | None
    chart_type: str | None
    chart_error: str | None
    turns: int
    symbols: list[str]
    stock_metrics: list[StockMetrics]
    summary: str
    elapsed_s: float


_DATE_TOKEN = r"(?:19|20)\d{2}(?:-\d{2}-\d{2})?"


def _range_start(token: str) -> date:
    return date(int(token[:4]), 1, 1) if len(token) == 4 else date.fromisoformat(token)


def _range_end_exclusive(token: str) -> date:
    return (
        date(int(token) + 1, 1, 1)
        if len(token) == 4
        else date.fromisoformat(token) + timedelta(days=1)
    )


def _explicit_date_range(
    start_token: str, end_token: str | None = None
) -> tuple[str, str | None]:
    try:
        start = _range_start(start_token)
        end = _range_end_exclusive(end_token) if end_token else None
    except ValueError as exc:
        raise AnalysisInputError(
            "The requested date range contains an invalid date or year."
        ) from exc
    if end is not None and end <= start:
        raise AnalysisInputError("The requested date range ends before it starts.")
    return start.isoformat(), end.isoformat() if end else None


def _requested_date_range(
    instruction: str, *, today: date | None = None
) -> tuple[str | None, str | None]:
    """Extract explicit years/dates or a relative period; otherwise use defaults."""
    text = instruction.lower()
    range_match = re.search(
        rf"\b(?:between|from|since|starting(?:\s+from)?)\s+({_DATE_TOKEN})"
        rf"\s+(?:to|and|through|until)\s+({_DATE_TOKEN})\b",
        text,
    )
    if range_match:
        return _explicit_date_range(*range_match.groups())

    single_match = re.search(rf"\b(?:since|from|starting(?:\s+from)?)\s+({_DATE_TOKEN})\b", text)
    if single_match:
        return _explicit_date_range(single_match.group(1))

    single_year = re.search(r"\b(?:in|during)\s+((?:19|20)\d{2})\b", text)
    if single_year:
        return _explicit_date_range(single_year.group(1), single_year.group(1))

    relative = re.search(
        r"\b(?:last|past)\s+(\d{1,2})\s+(years?|months?|weeks?|days?)\b",
        text,
    )
    if not relative:
        return None, None

    amount = int(relative.group(1))
    unit = relative.group(2).rstrip("s")
    current = pd.Timestamp(today or date.today())
    if unit == "year":
        start = current - pd.DateOffset(years=amount)
    elif unit == "month":
        start = current - pd.DateOffset(months=amount)
    elif unit == "week":
        start = current - pd.Timedelta(weeks=amount)
    else:
        start = current - pd.Timedelta(days=amount)
    return start.date().isoformat(), None


def _metrics_summary(metrics: StockMetrics) -> str:
    change = (
        f"{metrics['daily_change_pct']:+.2f}%"
        if metrics["daily_change_pct"] is not None else "unavailable"
    )
    sma_50 = f"₹{metrics['sma_50']:,.2f}" if metrics["sma_50"] is not None else "unavailable"
    sma_200 = f"₹{metrics['sma_200']:,.2f}" if metrics["sma_200"] is not None else "unavailable"
    historical_returns = ", ".join(
        f"{label}: {metrics[key]:+.2f}%"
        if metrics[key] is not None else f"{label}: unavailable"
        for label, key in (
            ("52-week return", "return_52w"),
            ("1-year return", "return_1y"),
            ("3-year return", "return_3y"),
            ("5-year return", "return_5y"),
        )
    )
    return (
        f"Latest daily Close as of {metrics['as_of'] or 'unknown date'}: "
        f"₹{metrics['close']:,.2f}; previous-session change: {change}; "
        f"50-session SMA: {sma_50}; 200-session SMA: {sma_200}; "
        f"historical returns (AdjClose when available): {historical_returns}."
    )


def is_exit(text: str) -> bool:
    return text.strip().lower() in _EXIT_WORDS


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stock market agent + analyst (generic symbols, lazy fetch)")
    p.add_argument("--instruction", default=None,
        help="Run one task and exit, e.g. 'Analyze TATASTEEL trend'. If omitted, start interactive mode.")
    p.add_argument("--model", default=os.getenv("GEMINI_MODEL", DEFAULT_MODEL))
    p.add_argument("--out", default=DEFAULT_OUT_PATH)
    p.add_argument("--csv", default=None,
        help="Optional override CSV for the primary symbol (applies to every query).")
    p.add_argument(
        "--max-turns",
        type=int,
        default=8,
        help="Max turns when optional local analysis tools are enabled",
    )
    p.add_argument("--log-level", default=os.getenv("LOG_LEVEL", "INFO"),
        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    p.add_argument("-v", "--verbose", action="store_true", help="Show debug logs")
    return p.parse_args(argv)


def _prepare_stock(
    symbol: str,
    csv_override: Path | None = None,
    *,
    start: str | None = None,
    end: str | None = None,
) -> PreparedStock:
    """Resolve, load, and calculate one stock exactly once."""
    if csv_override is not None:
        if not csv_override.is_file():
            raise FileNotFoundError(f"CSV not found: {csv_override.resolve()}")
        data = load_data(csv_override)
        if start or end:
            date_column = "Date" if "Date" in data.columns else "Datetime"
            if date_column not in data.columns:
                raise ValueError(
                    "The CSV must include a Date or Datetime column to apply "
                    "the requested date range."
                )
            dates = pd.to_datetime(data[date_column], errors="coerce")
            mask = pd.Series(True, index=data.index)
            if start:
                mask &= dates >= pd.Timestamp(start)
            if end:
                mask &= dates < pd.Timestamp(end)
            data = data.loc[mask].copy()
            if data.empty:
                raise ValueError("The CSV has no rows in the requested date range.")
        actual_symbol = symbol
        source = "--csv"
        dataset_file = csv_override
    else:
        meta = json.loads(fetch_dataset(
            symbol=symbol, interval="1d", start=start, end=end
        ))
        if not meta.get("ok"):
            raise RuntimeError(meta.get("error") or "dataset fetch failed")
        dataset_file = Path(meta["file"])
        data = load_data(dataset_file)
        actual_symbol = meta.get("symbol") or symbol
        source = {
            "cache": "Yahoo Finance cache",
            "fetched": "Yahoo Finance",
            "local": "local dataset",
        }.get(str(meta.get("source")), "market data")

    metrics = calculate_stock_metrics(data, actual_symbol)
    metrics["company_name"] = company_name_for_symbol(actual_symbol) or actual_symbol
    return PreparedStock(metrics, data, source, dataset_file)


def _prepare_analysis(
    instruction: str, csv_override: str | None
) -> PreparedAnalysis:
    """Resolve and prepare all datasets once for metrics, model context, and charts."""
    symbols = resolve_symbols(instruction)
    if not symbols:
        if not csv_override:
            raise AnalysisInputError(
                "I could not identify a stock or index in your request. "
                "Please include a company name or ticker, such as RELIANCE.NS."
            )
        symbols = [DEFAULT_SYMBOL]

    csv_path = Path(csv_override) if csv_override else None
    if csv_path is not None and not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path.resolve()}")

    prepared: list[PreparedStock] = []
    failed_symbols: list[str] = []
    start, end = _requested_date_range(instruction)
    for index, symbol in enumerate(symbols):
        try:
            prepared.append(
                _prepare_stock(
                    symbol,
                    csv_path if index == 0 else None,
                    start=start,
                    end=end,
                )
            )
        except Exception as exc:
            if index == 0 and csv_path is not None:
                raise
            logger.warning("Could not prepare data for %s: %s", symbol, exc)
            failed_symbols.append(symbol)
    if failed_symbols:
        raise AnalysisDataError(
            "Could not load data for requested symbol(s): "
            f"{', '.join(failed_symbols)}. Check the ticker or data-provider status."
        )
    stocks = tuple(prepared)
    summary = " | ".join(
        f"{describe_data(stock.data, symbol=stock.metrics['symbol'])} "
        f"[source: {stock.source} {stock.dataset_file.name}] "
        f"{_metrics_summary(stock.metrics)}"
        for stock in stocks
    )
    return PreparedAnalysis(stocks=stocks, summary=summary)


def run_query(
    instruction: str,
    *,
    model: str = DEFAULT_MODEL,
    out_path: str = DEFAULT_OUT_PATH,
    csv_override: str | None = None,
    max_turns: int | None = None,
) -> AnalysisResult:
    """Run one analysis query end-to-end without printing.

    Used by the web API (and available to scripts). Returns text, chart path and
    type, resolved symbols, data summary, turns and elapsed time.
    """
    t_start = time.perf_counter()
    logger.info("Request: %s", instruction)
    analysis = _prepare_analysis(instruction, csv_override)
    symbols = [stock.metrics["symbol"] for stock in analysis.stocks]
    stock_metrics = [stock.metrics for stock in analysis.stocks]
    out = Path(out_path)
    if not out.is_absolute():
        out = BASE_DIR / out
    result = run_agent_loop(
        instruction=instruction,
        model=model,
        data_summary=analysis.summary,
        max_turns=max_turns,
        datasets={stock.metrics["symbol"]: stock.data for stock in analysis.stocks},
    )
    elapsed = round(time.perf_counter() - t_start, 1)
    logger.info("Done in %.1f seconds (%d turns).", elapsed, result["turns"])

    chart_path = None
    chart_type = None
    chart_error = None
    if symbols:
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            if len(symbols) == 1:
                stock = analysis.stocks[0]
                generate_candlestick_chart(
                    stock.data,
                    symbols[0],
                    stock.metrics["company_name"],
                    out,
                )
                chart_type = "candlestick"
                logger.info("Generated candlestick chart for %s: %s", symbols[0], out)
            else:
                generate_comparison_chart(
                    [
                        (stock.metrics["symbol"], stock.metrics["company_name"], stock.data)
                        for stock in analysis.stocks
                    ],
                    out,
                )
                chart_type = "line"
                logger.info(
                    "Generated comparison line chart for %s: %s",
                    ", ".join(symbols),
                    out,
                )
            if not out.is_file():
                raise RuntimeError("The chart renderer did not create an output file")
            chart_path = str(out.resolve())
        except Exception:
            logger.exception("Automatic chart generation failed")
            chart_error = "Chart generation failed. Check the server logs and retry."

    return {
        "text": result.get("text") or "",
        "chart": chart_path,
        "chart_type": chart_type,
        "chart_error": chart_error,
        "turns": result.get("turns", 0),
        "symbols": symbols,
        "stock_metrics": stock_metrics,
        "summary": analysis.summary,
        "elapsed_s": elapsed,
    }


def _run_query(instruction: str, args: argparse.Namespace) -> int:
    """Handle exactly one CLI query: resolve data, run the agent, print the answer."""
    try:
        result = run_query(
            instruction,
            model=args.model,
            out_path=args.out,
            csv_override=args.csv,
            max_turns=args.max_turns,
        )
    except Exception as exc:
        logger.exception("Analysis failed")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"\nData ready for {', '.join(result['symbols'])}: {result['summary']}")
    print("\n--- Final answer ---\n")
    print(result["text"] or "(no text was produced)")
    if result["chart"]:
        print(f"\nChart saved to: {result['chart']}")
    elif result.get("chart_error"):
        print(f"\nChart generation failed: {result['chart_error']}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging("DEBUG" if args.verbose else args.log_level)
    logger.info("Starting stock market agent + analyst with model '%s'.", args.model)

    # One-shot mode for scripts: --instruction "..." runs once and exits.
    if args.instruction and args.instruction.strip():
        logger.info("Using instruction from --instruction flag.")
        return _run_query(args.instruction.strip(), args)

    print("\n" + "=" * 64)
    print("Stock Market Agent — interactive mode")
    print("Examples: 'Analyze TATASTEEL trend' | 'Compare RELIANCE vs TATASTEEL'")
    print("Type 'exit' (or press Ctrl+C) to stop.")
    print("=" * 64)

    while True:
        try:
            typed = input("\nQuery > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not typed:
            print("Enter a query, or 'exit' to stop.")
            continue
        if is_exit(typed):
            print("Bye.")
            break

        try:
            _run_query(typed, args)
        except KeyboardInterrupt:
            print("\n[cancelled — ready for the next query]")
        print("\n" + "-" * 64)

    return 0
