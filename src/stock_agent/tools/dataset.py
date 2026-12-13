"""Tool: fetch a Yahoo OHLCV dataset for one finalized symbol.

Returns JSON metadata (file path, rows, columns, date range, source, preview)
so the agent/controller can load the CSV directly. Reuses fresh artifacts/cache
only when the stored period matches; otherwise downloads from Yahoo.
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from stock_agent.data.symbols import normalize_symbol, resolve_symbol
from stock_agent.env.settings import STORE_ARTIFACTS, STORE_CACHE, logger

_UA = {"User-Agent": "Mozilla/5.0"}
_DEFAULT_LOOKBACK_DAYS = round(365.25 * 10)
_LEGACY_FREQ = {"daily": "1d", "weekly": "1wk", "monthly": "1mo", "yearly": "1y"}
_INTERVAL_CODES = {
    "1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h", "1d", "5d",
    "1wk", "1mo", "3mo", "1y", "1M",
}
_MAX_LOCAL_AGE_DAYS = {"1d": 7, "1wk": 14, "1mo": 45}


def _default_date_range() -> tuple[str, str]:
    today = date.today()
    start = today - timedelta(days=_DEFAULT_LOOKBACK_DAYS)
    end = today + timedelta(days=1)
    return start.isoformat(), end.isoformat()


def _fresh_local_date(
    path: Path, interval: str, today: date | None = None
) -> date | None:
    """Return a cache's latest date only when it is recent enough to reuse."""
    try:
        columns = pd.read_csv(path, nrows=0).columns
        date_col = "Date" if "Date" in columns else (
            "Datetime" if "Datetime" in columns else None
        )
        if date_col is None:
            return None
        dates = pd.to_datetime(
            pd.read_csv(path, usecols=[date_col])[date_col], errors="coerce"
        ).dropna()
        if dates.empty:
            return None
        latest = dates.max().date()
        age_days = ((today or date.today()) - latest).days
        max_age = _MAX_LOCAL_AGE_DAYS.get(interval, 7)
        return latest if -1 <= age_days <= max_age else None
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        logger.info("Ignoring unreadable local dataset %s: %s", path, exc)
        return None


def _is_fresh_local(path: Path, interval: str, today: date | None = None) -> bool:
    return _fresh_local_date(path, interval, today) is not None


def _range_label(start: str, end: str) -> str:
    """Map a YYYY-MM-DD span to a short tag such as 10Y, 3M, or 8D."""
    try:
        d1 = datetime.strptime(start, "%Y-%m-%d")
        d2 = datetime.strptime(end, "%Y-%m-%d")
        days = max((d2 - d1).days, 1)
    except Exception:
        return "10Y"
    if days >= 730:
        return f"{round(days / 365.25)}Y"
    if days >= 90:
        return f"{round(days / 30.44)}M"
    return f"{days}D"


def cache_path_for(
    symbol: str,
    interval: str,
    start: str,
    end: str,
    *,
    explicit_dates: bool = False,
) -> Path:
    """Return a cache name that separates explicit periods from default ranges."""
    safe = symbol.replace("^", "").replace(".", "_").upper()
    range_key = (
        f"{start.replace('-', '')}_{end.replace('-', '')}"
        if explicit_dates else _range_label(start, end)
    )
    return STORE_CACHE / f"{safe}_{range_key}_{interval}.csv"


def _range_metadata_path(path: Path) -> Path:
    return path.with_suffix(".meta.json")


def _write_range_metadata(path: Path, start: str, end: str) -> None:
    metadata_path = _range_metadata_path(path)
    try:
        metadata_path.write_text(
            json.dumps({"requested_start": start, "requested_end": end}),
            encoding="utf-8",
        )
    except OSError as exc:
        logger.warning("Could not save cache range metadata for %s: %s", path, exc)


def _covers_requested_start(path: Path, start: str) -> bool:
    """Reject datasets fetched for a different period, even if they contain more rows."""
    requested_start = date.fromisoformat(start)
    try:
        metadata = json.loads(_range_metadata_path(path).read_text(encoding="utf-8"))
        cached_start = date.fromisoformat(metadata["requested_start"])
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        try:
            columns = pd.read_csv(path, nrows=0).columns
            date_col = "Date" if "Date" in columns else (
                "Datetime" if "Datetime" in columns else None
            )
            if date_col is None:
                return False
            dates = pd.to_datetime(
                pd.read_csv(path, usecols=[date_col])[date_col], errors="coerce"
            ).dropna()
            if dates.empty:
                return False
            cached_start = dates.min().date()
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            logger.info("Ignoring dataset without range coverage %s: %s", path, exc)
            return False
    return abs((cached_start - requested_start).days) <= 7


def _base(symbol: str) -> str:
    return (symbol or "").upper().replace("^", "").replace(".NS", "").replace(".BO", "").strip()


def _file_intervals(path: Path) -> set[str]:
    """Interval codes encoded in a cache filename (legacy words included)."""
    found: set[str] = set()
    for token in path.stem.split("_"):
        if token in _INTERVAL_CODES:
            found.add(token)
        elif token.lower() in _LEGACY_FREQ:
            found.add(_LEGACY_FREQ[token.lower()])
    return found


def _matches_symbol(path: Path, base: str) -> bool:
    """True only when `base` is its own token in the filename (TATA != TATASTEEL)."""
    return re.search(rf"(^|_){re.escape(base)}(_|$)", path.stem.upper()) is not None


def _find_local(
    symbol: str, interval: str, start: str | None = None
) -> Path | None:
    """Find a fresh local dataset for the exact symbol, interval, and start range."""
    base = _base(symbol)
    if not base:
        return None
    default_start, _ = _default_date_range()
    required_start = start or default_start
    for directory in (STORE_ARTIFACTS, STORE_CACHE):
        if not directory.is_dir():
            continue
        hits: list[tuple[date, Path]] = []
        for path in directory.glob("*.csv"):
            if (
                path.is_file()
                and _matches_symbol(path, base)
                and _file_intervals(path) == {interval}
                and _covers_requested_start(path, required_start)
            ):
                latest = _fresh_local_date(path, interval)
                if latest is not None:
                    hits.append((latest, path))
        if hits:
            hits.sort(key=lambda entry: entry[0], reverse=True)
            logger.info("Local dataset hit for %s (%s): %s", symbol, interval, hits[0][1])
            return hits[0][1]
    return None


def _download(symbol: str, interval: str, start: str, end: str, out: Path) -> None:
    """Fetch Yahoo v8 chart and write the CSV to `out`."""
    p1 = int(datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
    p2 = int(datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?interval={interval}&period1={p1}&period2={p2}&events=div%7Csplit"
    )
    resp = requests.get(url, headers=_UA, timeout=30)
    resp.raise_for_status()
    res = resp.json()["chart"]["result"][0]
    ts = res["timestamp"]
    quote = res["indicators"]["quote"][0]
    if interval == "1d":
        adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose", [])
        df = pd.DataFrame({
            "Date": pd.to_datetime(ts, unit="s", utc=True).tz_convert("Asia/Kolkata").date,
            "Open": quote.get("open"), "High": quote.get("high"),
            "Low": quote.get("low"), "Close": quote.get("close"),
            "AdjClose": adj, "Volume": quote.get("volume"),
        }).dropna(subset=["Close"]).sort_values("Date")
    else:  # intraday/other: no reliable adjclose, keep full timestamp
        df = pd.DataFrame({
            "Datetime": pd.to_datetime(ts, unit="s", utc=True).tz_convert("Asia/Kolkata"),
            "Open": quote.get("open"), "High": quote.get("high"),
            "Low": quote.get("low"), "Close": quote.get("close"),
            "Volume": quote.get("volume"),
        }).dropna(subset=["Close"]).sort_values("Datetime")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    logger.info("Saved dataset %s shape=%s", out, df.shape)


def _preview(df: pd.DataFrame, n: int = 3) -> list[dict]:
    records: list[dict] = []
    for _, row in df.tail(n).iterrows():
        record: dict = {}
        for column, value in row.items():
            if hasattr(value, "isoformat"):
                value = value.isoformat()
            elif hasattr(value, "item"):
                value = value.item()
            if pd.isna(value):
                value = None
            record[str(column)] = value
        records.append(record)
    return records


def _load_dataset(
    symbol: str,
    interval: str,
    start: str | None,
    end: str | None,
    use_cache: bool,
) -> tuple[Path, str]:
    """Reuse a local CSV when present, else download one from Yahoo.

    Date range defaults to the latest 10 years.
    If start/end are provided (user specified a date), use those instead.
    When explicit dates are given, cache is bypassed to ensure accuracy.
    """
    explicit_dates = (start is not None) or (end is not None)
    effective_use_cache = use_cache and not explicit_dates
    default_start, default_end = _default_date_range()
    effective_start = start or default_start
    effective_end = end or default_end
    path = (
        _find_local(symbol, interval, effective_start)
        if effective_use_cache else None
    )
    if path is not None:
        source = "local" if STORE_ARTIFACTS in path.parents else "cache"
        return path, source
    path = cache_path_for(
        symbol,
        interval,
        effective_start,
        effective_end,
        explicit_dates=explicit_dates,
    )
    if (
        effective_use_cache
        and path.is_file()
        and _is_fresh_local(path, interval)
        and _covers_requested_start(path, effective_start)
    ):
        return path, "cache"
    _download(symbol, interval, effective_start, effective_end, path)
    _write_range_metadata(path, effective_start, effective_end)
    return path, "fetched"


def _resolve_fallback(raw: str, failed: str) -> str | None:
    """On a dead/renamed ticker, resolve the underlying name (TATAMOTORS.NS -> TMPV.NS)."""
    candidate = (raw or "").strip()
    if candidate.upper().endswith((".NS", ".BO")):
        candidate = candidate[:-3]
    resolved = resolve_symbol(candidate) if candidate else ""
    return resolved if resolved and resolved != failed else None


def fetch_dataset(
    symbol: str = "TATASTEEL.NS",
    interval: str = "1d",
    start: str | None = None,
    end: str | None = None,
    use_cache: bool = True,
) -> str:
    """Fetch/reuse one OHLCV dataset; return JSON with path + shape + preview.

    Date range defaults to the latest 10 years.
    If the user specified a date/year, pass start/end and those dates are used.
    """
    raw = (symbol or "").strip()
    sym = normalize_symbol(raw)
    resolved_from = None
    try:
        try:
            path, source = _load_dataset(sym, interval, start, end, use_cache)
        except Exception as first_exc:
            fallback = _resolve_fallback(raw, sym)
            if not fallback:
                raise first_exc
            logger.info("Dataset %s unavailable; retrying as %s", sym, fallback)
            resolved_from = sym
            sym = fallback
            path, source = _load_dataset(sym, interval, start, end, use_cache)

        df = pd.read_csv(path)
        date_col = "Date" if "Date" in df.columns else (
            "Datetime" if "Datetime" in df.columns else None
        )
        start_date = end_date = None
        if date_col is not None and len(df):
            dates = pd.to_datetime(df[date_col], errors="coerce")
            if dates.notna().any():
                start_date = str(dates.min().date())
                end_date = str(dates.max().date())

        logger.info("Dataset ready: %s rows=%d source=%s", path.name, len(df), source)
        payload = {
            "ok": True,
            "symbol": sym,
            "interval": interval,
            "file": str(path.resolve()),
            "rows": int(len(df)),
            "columns": [str(c) for c in df.columns],
            "start": start_date,
            "end": end_date,
            "source": source,
            "preview": _preview(df),
        }
        if resolved_from:
            payload["note"] = f"{resolved_from} is unavailable/renamed; used {sym} instead."
        return json.dumps(payload, default=str)
    except Exception as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        logger.warning("Dataset fetch failed for %s (%s): %s", sym, interval, exc)
        hint = (
            "Yahoo returned 404 for this ticker; it is likely delisted or renamed. "
            "Call find_symbols with the company name and fetch a returned symbol."
            if status == 404 else
            "Check the symbol or network, then retry with a symbol from find_symbols."
        )
        return json.dumps({
            "ok": False,
            "symbol": sym,
            "interval": interval,
            "error": str(exc),
            "status": status,
            "hint": hint,
        })
