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
from stock_agent.data.symbols import DEFAULT_SYMBOL, resolve_symbols
from stock_agent.env.settings import (
    BASE_DIR,
    DEFAULT_MODEL,
    DEFAULT_OUT_PATH,
    logger,
    setup_logging,
)
from stock_agent.tools.dataset import fetch_dataset
from stock_agent.tools.sandbox import execute_python


_EXIT_WORDS = {"exit", "quit", "q", ":q", "bye"}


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


def _dataset_summary(symbol: str) -> str:
    """Fetch/reuse one dataset via the dataset tool; return a prompt summary."""
    meta = json.loads(fetch_dataset(symbol=symbol, interval="1d"))
    if not meta.get("ok"):
        raise RuntimeError(meta.get("error") or "dataset fetch failed")
    data = load_data(meta["file"])
    return (
        f"{describe_data(data, symbol=symbol)} "
        f"[source: {meta.get('source')} {Path(meta['file']).name}]"
    )


def _try_summary(symbol: str) -> str:
    try:
        return _dataset_summary(symbol)
    except Exception as exc:
        logger.warning("Could not ready data for %s: %s", symbol, exc)
        return f"{symbol}: unavailable ({exc})"


def _ensure_datasets(instruction: str, csv_override: str | None) -> tuple[str, list[str]]:
    """Resolve symbols, then fetch each dataset; return (summary, symbols).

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
        summary = f"{describe_data(data, symbol=symbols[0])} [source: --csv {cp.name}]"
        if len(symbols) > 1:
            summary += " | " + " | ".join(_try_summary(sym) for sym in symbols[1:])
        return summary, symbols

    parts: list[str] = []
    ok_symbols: list[str] = []
    for sym in symbols:
        try:
            parts.append(_dataset_summary(sym))
            ok_symbols.append(sym)
        except Exception as exc:
            logger.warning("Could not ready data for %s: %s", sym, exc)
            parts.append(f"{sym}: unavailable ({exc})")
    if not ok_symbols:
        raise RuntimeError(f"No data available for {', '.join(symbols)}. Check symbol / network.")
    return " | ".join(parts), ok_symbols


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


def run_query(
    instruction: str,
    *,
    model: str = DEFAULT_MODEL,
    out_path: str = DEFAULT_OUT_PATH,
    csv_override: str | None = None,
    max_turns: int | None = None,
) -> dict:
    """Run one analysis query end-to-end without printing.

    Used by the web API (and available to scripts). Returns text, chart path,
    resolved symbols, data summary, turns and elapsed time.
    """
    t_start = time.perf_counter()
    logger.info("Request: %s", instruction)
    summary, symbols = _ensure_datasets(instruction, csv_override)
    result = run_agent(
        instruction,
        summary=summary,
        model=model,
        out_path=out_path,
        max_turns=max_turns,
    )
    elapsed = round(time.perf_counter() - t_start, 1)
    logger.info("Done in %.1f seconds (%d turns).", elapsed, result["turns"])

    chart_path = result.get("chart")

    # Auto-generate chart when user requests one but agent didn't produce it.
    # Detect chart intent from instruction keywords.
    wants_chart = any(
        word in instruction.lower()
        for word in ["chart", "plot", "graph", "candlestick"]
    )
    if wants_chart and symbols:
        primary_symbol = symbols[0]
        try:
            out = Path(out_path)
            if not out.is_absolute():
                out = BASE_DIR / out
            out.parent.mkdir(parents=True, exist_ok=True)

            if len(symbols) == 1:
                # Single company → candlestick chart with SMA 50 & 200
                chart_result = execute_python(
                    code=(
                        "import mplfinance as mpf\n"
                        "df = data.copy()\n"
                        "df['Date'] = pd.to_datetime(df['Date'])\n"
                        "df.set_index('Date', inplace=True)\n"
                        "df = df[['Open', 'High', 'Low', 'Close', 'Volume']]\n"
                        "df.columns = [c.title() for c in df.columns]\n"
                        "mpf.plot(df, type='candle', mav=(50, 200), "
                        "title='{} Candlestick Chart', "
                        "savefig=dict(fname='{}', dpi=300, bbox_inches='tight'), "
                        "warn_too_much_data=0, figratio=(16, 9))\n"
                    ).format(primary_symbol, str(out)),
                    symbol=primary_symbol,
                    out_path=str(out),
                )
                chart_meta = json.loads(chart_result)
                if chart_meta.get("ok") and chart_meta.get("chart"):
                    chart_path = chart_meta["chart"]
                    logger.info(
                        "Auto-generated candlestick chart for %s: %s",
                        primary_symbol, chart_path,
                    )
            else:
                # Multiple companies → simple line chart comparing Close prices
                # Load all datasets and plot Close prices together
                import matplotlib

                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                plt.figure(figsize=(12, 6))
                for sym in symbols:
                    meta = json.loads(
                        fetch_dataset(symbol=sym, interval="1d", use_cache=True)
                    )
                    if not meta.get("ok"):
                        continue
                    df = load_data(meta["file"])
                    df["Date"] = pd.to_datetime(df["Date"])
                    df = df.sort_values("Date")
                    close_col = (
                        "AdjClose" if "AdjClose" in df.columns else "Close"
                    )
                    plt.plot(df["Date"], df[close_col], label=sym, linewidth=2)
                plt.title(
                    "Close Price Comparison: " + " vs ".join(symbols),
                    fontsize=14,
                )
                plt.xlabel("Date")
                plt.ylabel("Price (₹)")
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                plt.savefig(str(out), dpi=300, bbox_inches="tight")
                plt.close()
                chart_path = str(out.resolve())
                logger.info(
                    "Auto-generated comparison chart for %s: %s",
                    ", ".join(symbols), chart_path,
                )
        except Exception as exc:
            logger.warning("Auto-chart generation failed: %s", exc)

    return {
        "text": result.get("text") or "",
        "chart": chart_path,
        "turns": result.get("turns", 0),
        "symbols": symbols,
        "summary": summary,
        "elapsed_s": elapsed,
    }


def _run_query(instruction: str, args: argparse.Namespace) -> int:
    """Handle exactly one CLI query: resolve data, run the agent, print the answer."""
    logger.info("Request: %s", instruction)

    try:
        summary, symbols = _ensure_datasets(instruction, args.csv)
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
