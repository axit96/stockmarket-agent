"""Tool: resolve a company/index name to Yahoo tickers via live search.

Every call queries Yahoo; results are limited and nothing is cached or shared.
"""
from __future__ import annotations

import json

from stock_agent.data.symbols import search_yahoo


def find_symbols(query: str, limit: int = 5) -> str:
    """Search Yahoo Finance and return up to `limit` matching tickers as JSON."""
    matches = search_yahoo(query or "", limit=limit)
    payload: dict = {
        "ok": bool(matches),
        "query": query,
        "matches": matches,
        "recommended": matches[0]["symbol"] if matches else None,
    }
    if matches:
        payload["hint"] = (
            "Pass one of these exact symbols to fetch_dataset; do not substitute "
            "an old ticker from memory (delisted/renamed names return 404)."
        )
    else:
        payload["error"] = "No confident Yahoo Finance match for that name."
        payload["hint"] = "Try a fuller company name (e.g. 'Tata Motors Limited')."
    return json.dumps(payload)
