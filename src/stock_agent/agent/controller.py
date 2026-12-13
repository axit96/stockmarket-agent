"""Agent controller: generic stock-market CLI (prompt first, ensure data second)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

from stock_agent.agent.client import run_agent_loop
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


def _metrics_summary(metrics: StockMetrics) -> str:
    change = (
        f"{metrics['daily_change_pct']:+.2f}%"
        if metrics["daily_change_pct"] is not None else "unavailable"
    )
    sma_50 = f"₹{metrics['sma_50']:,.2f}" if metrics["sma_50"] is not None else "unavailable"
    sma_200 = f"₹{metrics['sma_200']:,.2f}" if metrics["sma_200"] is not None else "unavailable"
    return (
        f"Latest daily Close as of {metrics['as_of'] or 'unknown date'}: "
        f"₹{metrics['close']:,.2f}; previous-session change: {change}; "
        f"50-session SMA: {sma_50}; 200-session SMA: {sma_200}."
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
    p.add_argument("--max-turns", type=int, default=8, help="Max ReAct turns")
    p.add_argument("--log-level", default=os.getenv("LOG_LEVEL", "INFO"),
        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    p.add_argument("-v", "--verbose", action="store_true", help="Show debug logs")
    return p.parse_args(argv)


def _dataset_details(symbol: str) -> tuple[str, StockMetrics]:
    """Fetch/reuse one dataset and return its prompt summary and calculated metrics."""
    meta = json.loads(fetch_dataset(symbol=symbol, interval="1d"))
    if not meta.get("ok"):
        raise RuntimeError(meta.get("error") or "dataset fetch failed")
    data = load_data(meta["file"])
    actual_symbol = meta.get("symbol") or symbol
    metrics = calculate_stock_metrics(data, actual_symbol)
    metrics["company_name"] = company_name_for_symbol(actual_symbol) or actual_symbol
    return (
        f"{describe_data(data, symbol=symbol)} "
        f"[source: {meta.get('source')} {Path(meta['file']).name}] "
        f"{_metrics_summary(metrics)}",
        metrics,
    )


def _ensure_datasets(
    instruction: str, csv_override: str | None
) -> tuple[str, list[str], list[StockMetrics]]:
    """Resolve symbols, then fetch each dataset; return summary, symbols, and metrics.

    Flow: dynamic symbol resolution -> curated/default fallback -> fetch_dataset
    tool per symbol (local artifacts/cache reused, Yahoo fetch when missing).
    """
    symbols = resolve_symbols(instruction) or [DEFAULT_SYMBOL]
    # --csv override covers the first symbol explicitly
    if csv_override:
        cp = Path(csv_override)
        if not cp.is_file():
            raise FileNotFoundError(f"CSV not found: {cp.resolve()}")
        data = load_data(cp)
        first_metrics = calculate_stock_metrics(data, symbols[0])
        first_metrics["company_name"] = (
            company_name_for_symbol(symbols[0]) or symbols[0]
        )
        first_summary = (
            f"{describe_data(data, symbol=symbols[0])} [source: --csv {cp.name}] "
            f"{_metrics_summary(first_metrics)}"
        )
        summaries = [first_summary]
        metrics = [first_metrics]
        ok_symbols = [symbols[0]]
        if len(symbols) > 1:
            for sym in symbols[1:]:
                try:
                    summary, stock_metrics = _dataset_details(sym)
                    summaries.append(summary)
                    metrics.append(stock_metrics)
                    ok_symbols.append(stock_metrics["symbol"])
                except Exception as exc:
                    logger.warning("Could not ready data for %s: %s", sym, exc)
                    summaries.append(f"{sym}: unavailable ({exc})")
        return " | ".join(summaries), ok_symbols, metrics

    parts: list[str] = []
    ok_symbols: list[str] = []
    stock_metrics: list[StockMetrics] = []
    for sym in symbols:
        try:
            summary, metrics = _dataset_details(sym)
            parts.append(summary)
            stock_metrics.append(metrics)
            ok_symbols.append(metrics["symbol"])
        except Exception as exc:
            logger.warning("Could not ready data for %s: %s", sym, exc)
            parts.append(f"{sym}: unavailable ({exc})")
    if not ok_symbols:
        raise RuntimeError(f"No data available for {', '.join(symbols)}. Check symbol / network.")
    return " | ".join(parts), ok_symbols, stock_metrics


def run_agent(
    instruction: str,
    *,
    summary: str,
    model: str = DEFAULT_MODEL,
    out_path: str = DEFAULT_OUT_PATH,
    max_turns: int | None = None,
) -> dict:
    """Run the LLM/tool loop for one already-resolved dataset summary."""
    out = Path(out_path)
    if not out.is_absolute():
        out = BASE_DIR / out
    out.parent.mkdir(parents=True, exist_ok=True)
    return run_agent_loop(instruction, model, str(out), summary, max_turns=max_turns)


def _chart_dataset(symbol: str) -> pd.DataFrame:
    meta = json.loads(fetch_dataset(symbol=symbol, interval="1d", use_cache=True))
    if not meta.get("ok"):
        raise RuntimeError(meta.get("error") or f"Could not load chart data for {symbol}")
    return load_data(meta["file"])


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


def _generate_candlestick_chart(
    symbol: str, company_name: str, out_path: Path
) -> None:
    data = _chart_dataset(symbol)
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


def _generate_comparison_chart(
    symbols: list[str], stock_metrics: list[StockMetrics], out_path: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        plt.figure(figsize=(12, 6))
        plotted = 0
        for stock in stock_metrics:
            data = _chart_dataset(stock["symbol"])
            date_column = "Date" if "Date" in data.columns else "Datetime"
            close_column = "AdjClose" if "AdjClose" in data.columns else "Close"
            if date_column not in data.columns or close_column not in data.columns:
                logger.warning(
                    "Skipping comparison line for %s: missing date or close data",
                    stock["symbol"],
                )
                continue
            data[date_column] = pd.to_datetime(data[date_column], errors="coerce")
            data[close_column] = pd.to_numeric(data[close_column], errors="coerce")
            data = data.dropna(subset=[date_column, close_column]).sort_values(date_column)
            if data.empty:
                logger.warning("Skipping comparison line for %s: no valid prices", stock["symbol"])
                continue
            plt.plot(
                data[date_column],
                data[close_column],
                label=stock["company_name"],
                linewidth=2,
            )
            plotted += 1

        if not plotted:
            raise ValueError(
                f"No valid price data available for comparison: {', '.join(symbols)}"
            )

        plt.title(
            "Close Price Comparison: "
            + " vs ".join(stock["company_name"] for stock in stock_metrics),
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


def run_query(
    instruction: str,
    *,
    model: str = DEFAULT_MODEL,
    out_path: str = DEFAULT_OUT_PATH,
    csv_override: str | None = None,
    max_turns: int | None = None,
) -> dict:
    """Run one analysis query end-to-end without printing.

    Used by the web API (and available to scripts). Returns text, chart path and
    type, resolved symbols, data summary, turns and elapsed time.
    """
    t_start = time.perf_counter()
    logger.info("Request: %s", instruction)
    summary, symbols, stock_metrics = _ensure_datasets(instruction, csv_override)
    result = run_agent(
        instruction,
        summary=summary,
        model=model,
        out_path=out_path,
        max_turns=max_turns,
    )
    elapsed = round(time.perf_counter() - t_start, 1)
    logger.info("Done in %.1f seconds (%d turns).", elapsed, result["turns"])

    chart_path = None
    chart_type = None
    if symbols:
        try:
            out = Path(out_path)
            if not out.is_absolute():
                out = BASE_DIR / out
            out.parent.mkdir(parents=True, exist_ok=True)

            if len(symbols) == 1:
                _generate_candlestick_chart(
                    symbols[0], stock_metrics[0]["company_name"], out
                )
                chart_type = "candlestick"
                logger.info("Generated candlestick chart for %s: %s", symbols[0], out)
            else:
                _generate_comparison_chart(symbols, stock_metrics, out)
                chart_type = "line"
                logger.info(
                    "Generated comparison line chart for %s: %s",
                    ", ".join(symbols),
                    out,
                )
            if not out.is_file():
                raise RuntimeError("The chart renderer did not create an output file")
            chart_path = str(out.resolve())
        except Exception as exc:
            logger.exception("Automatic chart generation failed: %s", exc)

    return {
        "text": result.get("text") or "",
        "chart": chart_path,
        "chart_type": chart_type,
        "turns": result.get("turns", 0),
        "symbols": symbols,
        "stock_metrics": stock_metrics,
        "summary": summary,
        "elapsed_s": elapsed,
    }


def _run_query(instruction: str, args: argparse.Namespace) -> int:
    """Handle exactly one CLI query: resolve data, run the agent, print the answer."""
    logger.info("Request: %s", instruction)

    try:
        summary, symbols, _ = _ensure_datasets(instruction, args.csv)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"\nData ready for {', '.join(symbols)}: {summary}")

    try:
        result = run_agent(
            instruction,
            summary=summary,
            model=args.model,
            out_path=args.out,
            max_turns=args.max_turns,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("\n--- Final answer ---\n")
    print(result["text"] or "(no text — see tools/chart)")
    if result["chart"]:
        print(f"\nChart saved to: {result['chart']}")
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
