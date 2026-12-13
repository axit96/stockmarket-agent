"""Symbol resolution: explicit tickers, then a live Yahoo search per request.

There is no shipped alias table and no cache. Every name lookup queries Yahoo
Finance for the name-like phrases actually present in the request (max 5
queries), and returns limited matches. Explicit tickers need no lookup.

No LLM imports. Used by the controller (pre-fetch) and tools/sandbox.
"""
from __future__ import annotations

import re
from functools import lru_cache

from stock_agent.env.settings import logger

DEFAULT_SYMBOL = "TATASTEEL.NS"

_EXPLICIT_RE = re.compile(r"(\^[A-Z]{2,10}|[A-Z]{2,15}\.(?:NS|BO))")

SEARCH_URL = "https://query2.finance.yahoo.com/v1/finance/search"
_SEARCH_HEADERS = {"User-Agent": "Mozilla/5.0"}

# Lower is better: NSE -> BSE -> US majors -> anything else.
_EXCHANGE_PREF = {
    "NSI": 0, "NSE": 0, "BSE": 1, "BOM": 1,
    "NMS": 2, "NYQ": 2, "NGM": 2, "NCM": 2, "ASE": 2, "PCX": 2,
    "PNK": 3, "LSE": 3,
}
_MAX_PHRASE_TOKENS = 4
_MAX_DYNAMIC_QUERIES = 5
_MAX_PHRASE_CHARS = 60

# Words that carry no ticker on their own; they split candidate name runs.
_STOPWORDS = {
    "a", "an", "the", "and", "or", "vs", "versus", "with", "for", "of", "on",
    "in", "to", "from", "by", "at", "as", "is", "are", "was", "were", "be",
    "what", "which", "how", "why", "when", "who", "me", "my", "we", "you",
    "about", "regarding", "related", "detail", "details", "info", "information",
    "doing", "going", "performing", "view",
    "i", "it", "this", "that", "these", "those", "please", "kindly", "can",
    "could", "would", "will", "should", "do", "does", "did", "need", "want",
    "let", "know", "tell", "give", "show", "analyze", "analyse", "analysis",
    "compare", "comparison", "plot", "chart", "graph", "draw", "display",
    "print", "summarize", "summarise", "summary", "explain", "describe",
    "last", "latest", "recent", "today", "yesterday", "tomorrow", "week",
    "weekly", "month", "monthly", "year", "yearly", "daily", "intraday",
    "closing", "close", "open", "opening", "high", "low", "volume", "price",
    "prices", "trend", "trends", "performance", "return", "returns", "data",
    "historical", "history", "stock", "stocks", "share", "shares", "market",
    "cap", "moving", "average", "indicator", "rsi", "macd", "candle",
    "candles", "timeframe", "time", "over", "under", "above", "below",
    "between", "after", "before", "since", "buy", "sell", "hold", "good",
    "bad", "best", "worst", "portfolio", "invest", "investment", "trade",
    "trading", "signal", "signals", "support", "resistance", "prediction",
    "forecast", "outlook", "news", "dividend", "split", "earnings", "results",
    "fundamental", "technical", "valuation", "sector", "industry", "nse",
    "bse", "using", "use", "based", "look", "looking", "check", "get",
    "render", "save", "png", "csv", "column", "columns", "row", "rows",
}

# Generic industry/corporate words: fine inside a multi-word name ("sun pharma")
# but meaningless as a single-token lookup ("pharma sector" is not a company).
_GENERIC_SINGLE = {
    "laboratories", "labs", "holdings", "ventures", "technologies",
    "technology", "finance", "capital", "securities", "investments",
    "solutions", "systems", "services", "enterprises", "industries", "group",
    "company", "limited", "ltd", "incorporated", "corp", "corporation", "plc",
    "pharma", "mobility", "infra", "energy", "cement", "chemicals",
    "textiles", "hotels", "media", "networks", "software", "electronics",
    "engineering", "packaging", "logistics", "airlines", "tourism", "retail",
    "consumer", "agro", "paints", "glass", "tiles", "batteries", "wires",
    "cables", "pumps", "bearings", "forgings", "castings", "alloys",
    "petroleum", "refineries", "mines", "mining", "metals", "sugar", "paper",
    "realty", "estate", "housing", "insurance", "broking", "credit", "bank",
    "steel", "power", "auto", "motors", "foods", "food", "oil", "gas",
}

# Indices beat equities, which beat ETFs, when names overlap ("sensex").
_TYPE_PREF = {"INDEX": 0, "EQUITY": 1, "ETF": 2}

_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart"
_TICKERISH_RE = re.compile(r"^[A-Za-z0-9&]{2,15}$")

_TOKEN_RE = re.compile(r"[\^A-Za-z0-9][A-Za-z0-9&.\-^]*")
_WS_RE = re.compile(r"\s+")


def normalize_phrase(text: str) -> str:
    """Lowercase, expand '&', drop apostrophes/punctuation, collapse whitespace."""
    s = (text or "").lower().replace("&", " and ").replace("'", "").replace("’", "")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return _WS_RE.sub(" ", s).strip()


def normalize_symbol(raw: str) -> str:
    """Normalize to an upper-case Yahoo symbol; aliases are not applied."""
    s = (raw or "").strip().upper().replace(" ", "")
    return s or DEFAULT_SYMBOL


def _token_matches(query_token: str, name_tokens: set[str]) -> bool:
    if query_token in name_tokens:
        return True
    return any(
        len(query_token) >= 3 and (token.startswith(query_token) or query_token.startswith(token))
        for token in name_tokens
    )


def _query_variants(phrase: str) -> list[str]:
    """Generic re-phrasings Yahoo may index better (no company-specific map).

    Order matters: original, singularised, reversed (e.g. "bank nifty" ->
    "nifty bank"), compact ("L&T" -> "lt"). Stop as soon as an NSE match is found.
    """
    words = re.findall(r"[a-z0-9]+", phrase.lower())
    if not words:
        return [phrase]
    variants = [phrase]
    singular = [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]
    variants.append(" ".join(singular))
    if len(words) == 2:
        variants.append(" ".join(reversed(words)))
    variants.append("".join(words))

    out: list[str] = []
    seen: set[str] = set()
    for variant in variants:
        variant = _WS_RE.sub(" ", variant).strip()
        key = variant.lower()
        if variant and key not in seen:
            seen.add(key)
            out.append(variant)
    return out[:4]


def _fetch_quotes(query: str, timeout: float) -> list[dict]:
    try:
        import requests  # lazy: keep import light

        resp = requests.get(
            SEARCH_URL,
            params={
                "q": query,
                "quotesCount": 10,
                "newsCount": 0,
                "listsCount": 0,
                "enableFuzzyQuery": "false",
                "quotesQueryId": "tss_match_phrase_query",
            },
            headers=_SEARCH_HEADERS,
            timeout=timeout,
        )
        resp.raise_for_status()
        return (resp.json() or {}).get("quotes") or []
    except Exception as exc:
        logger.debug("Yahoo symbol search failed for %r: %s", query, exc)
        return []


def _probe_candidates(phrase: str) -> list[str]:
    """Direct .NS/.BO ticker guesses for a single-token phrase ("L&T" -> LT.NS)."""
    token = re.sub(r"[^A-Za-z0-9&]", "", phrase)
    if not _TICKERISH_RE.match(token):
        return []
    bases = [token]
    bare = token.replace("&", "")
    if bare and bare != token:
        bases.append(bare)
    candidates: list[str] = []
    for base in bases:
        for suffix in (".NS", ".BO"):
            symbol = f"{base.upper()}{suffix}"
            if symbol not in candidates:
                candidates.append(symbol)
    return candidates


def _probe_symbol(symbol: str, timeout: float) -> dict | None:
    """Validate a guessed ticker against Yahoo's chart endpoint (no search index)."""
    try:
        import requests  # lazy: keep import light

        resp = requests.get(
            f"{_CHART_URL}/{symbol}",
            params={"range": "5d", "interval": "1d"},
            headers=_SEARCH_HEADERS,
            timeout=timeout,
        )
        if resp.status_code != 200:
            return None
        results = (resp.json().get("chart") or {}).get("result") or []
        meta = (results[0] or {}).get("meta") or {}
        found = meta.get("symbol")
        if not found:
            return None
        return {
            "symbol": str(found),
            "name": meta.get("longName") or meta.get("shortName") or "",
            "exchange": meta.get("exchangeName") or "",
            "quote_type": meta.get("instrumentType") or "EQUITY",
        }
    except Exception as exc:
        logger.debug("Yahoo ticker probe failed for %r: %s", symbol, exc)
        return None


@lru_cache(maxsize=256)
def company_name_for_symbol(symbol: str) -> str | None:
    """Get Yahoo's full company name for display, cached for this process."""
    quote = _probe_symbol(normalize_symbol(symbol), timeout=3.0)
    if not quote:
        return None
    return quote.get("name") or None


def _rank_variants(phrase: str, timeout: float, *, max_variants: int = 4) -> list[dict]:
    """Search the generic re-phrasings of one phrase and rank the matches."""
    best: dict[str, tuple[tuple[int, int, int, float], dict]] = {}
    for variant_index, variant in enumerate(_query_variants(phrase)[:max_variants]):
        raw_tokens = re.findall(r"[a-z0-9]+", variant.lower())
        query_tokens = [t for t in raw_tokens if len(t) >= 2] or raw_tokens
        compact = "".join(raw_tokens)

        for quote in _fetch_quotes(variant, timeout):
            if (quote.get("quoteType") or "").upper() not in ("EQUITY", "ETF", "INDEX"):
                continue
            symbol = quote.get("symbol")
            if not symbol:
                continue
            name = quote.get("longname") or quote.get("shortname") or ""
            name_tokens = set(normalize_phrase(name).split())
            symbol_base = normalize_phrase(str(symbol).split(".")[0])
            matched_name = bool(query_tokens) and all(
                _token_matches(t, name_tokens) for t in query_tokens
            )
            matched_symbol = symbol_base == compact or (
                len(compact) >= 3 and symbol_base.startswith(compact)
            )
            if not (matched_name or matched_symbol):
                continue
            pref = _EXCHANGE_PREF.get(quote.get("exchange") or "", 4)
            try:
                score = float(quote.get("score") or 0.0)
            except (TypeError, ValueError):
                score = 0.0
            type_pref = _TYPE_PREF.get((quote.get("quoteType") or "").upper(), 3)
            key = (type_pref, pref, variant_index, -score)
            previous = best.get(str(symbol))
            if previous is None or key < previous[0]:
                best[str(symbol)] = (key, {
                    "symbol": str(symbol),
                    "name": name,
                    "exchange": quote.get("exchange") or "",
                    "quote_type": quote.get("quoteType") or "",
                })
        if any(key[0] == 0 or key[1] == 0 for key, _ in best.values()):
            break

    return [item for _, item in sorted(best.values(), key=lambda kv: kv[0])]


def _split_phrases(token: str) -> list[str]:
    """Plausible two-word splits of a concatenated name ("tatamotors")."""
    cleaned = re.sub(r"[^A-Za-z0-9]", "", token)
    size = len(cleaned)
    if size < 6:
        return []
    points = list(range(3, size - 2))
    # Try balanced splits first, then move outward.
    points.sort(key=lambda i: (abs((size - i) - i), i))
    return [f"{cleaned[:i]} {cleaned[i:]}" for i in points]


def search_yahoo(query: str, limit: int = 5, *, timeout: float = 8.0) -> list[dict]:
    """Live Yahoo Finance search. Always hits the network; returns limited matches.

    Each call tries generic re-phrasings (singular, reversed, compact) and stops
    early once an index or NSE-listed match is found. If a single token finds
    nothing, it tries splitting it into two words ("tatamotors" -> "tata motors")
    and finally probes `<TOKEN>.NS` / `<TOKEN>.BO` directly.
    """
    phrase = _WS_RE.sub(" ", (query or "").strip())
    if not phrase or len(phrase) > _MAX_PHRASE_CHARS:
        return []
    limit = max(1, min(int(limit), 10))

    ranked = _rank_variants(phrase, timeout)
    if not ranked and " " not in phrase:
        for split in _split_phrases(phrase)[:4]:
            ranked = _rank_variants(split, timeout, max_variants=2)
            if ranked:
                logger.info("Yahoo split %r -> %r", phrase, split)
                break
    if not ranked and " " not in phrase:
        for candidate in _probe_candidates(phrase):
            hit = _probe_symbol(candidate, timeout)
            if hit:
                ranked.append(hit)
                logger.info("Yahoo ticker probe %r -> %s", phrase, hit["symbol"])
                break
    if ranked:
        logger.info("Yahoo search %r -> %s", phrase, [m["symbol"] for m in ranked[:limit]])
    return ranked[:limit]


def _dynamic_candidates(text: str) -> list[tuple[int, int, str]]:
    """Candidate name phrases (longest first) with their character spans."""
    tokens: list[tuple[str, int, int]] = []
    for m in _TOKEN_RE.finditer(text):
        tok = m.group(0).rstrip(".-")
        if not tok:
            continue
        low = tok.lower().lstrip("^")
        if len(low) < 2 or low.isdigit():
            continue
        tokens.append((tok, m.start(), m.start() + len(tok)))

    runs: list[list[tuple[str, int, int]]] = []
    current: list[tuple[str, int, int]] = []
    for tok, start, end in tokens:
        if tok.lower() in _STOPWORDS:
            if current:
                runs.append(current)
                current = []
        else:
            current.append((tok, start, end))
    if current:
        runs.append(current)

    candidates: list[tuple[int, int, str]] = []
    seen: set[str] = set()
    for run in runs:
        size = len(run)
        for n in range(min(_MAX_PHRASE_TOKENS, size), 0, -1):
            for i in range(size - n + 1):
                span = run[i:i + n]
                phrase = " ".join(t for t, _, _ in span)
                if len(phrase) > _MAX_PHRASE_CHARS:
                    continue
                key = phrase.lower()
                if key in seen:
                    continue
                seen.add(key)
                candidates.append((span[0][1], span[-1][2], phrase))
    candidates.sort(key=lambda c: (-(c[1] - c[0]), c[0]))
    return candidates


def _dynamic_matches(text: str) -> list[tuple[int, int, str]]:
    """Live Yahoo search over candidate phrases (longest span first)."""
    hits: list[tuple[int, int, str]] = []
    covered: list[tuple[int, int]] = []
    budget = _MAX_DYNAMIC_QUERIES

    for start, end, phrase in _dynamic_candidates(text):
        if any(start < c_end and end > c_start for c_start, c_end in covered):
            continue
        words = phrase.split()
        single_generic = len(words) == 1 and (
            len(phrase) < 3 or phrase.lower() in _GENERIC_SINGLE
        )
        if budget <= 0 or single_generic:
            continue
        budget -= 1
        found = search_yahoo(phrase, limit=1)
        if found:
            ticker = found[0]["symbol"]
            hits.append((start, end, ticker))
            covered.append((start, end))
    return hits


def _explicit_matches(text: str) -> list[tuple[int, int, str]]:
    return [
        (m.start(), m.end(), normalize_symbol(m.group(1)))
        for m in _EXPLICIT_RE.finditer(text.upper())
    ]


def resolve_symbols(instruction: str) -> list[str]:
    """Resolve tickers mentioned in free text (live Yahoo search per name)."""
    text = instruction or ""
    if not text.strip():
        return []

    matches = _explicit_matches(text)
    matches.extend(_dynamic_matches(text))

    # Prefer the longest span; drop e.g. "reliance" inside "reliance power".
    matches.sort(key=lambda m: (-(m[1] - m[0]), m[0]))
    kept: list[tuple[int, int, str]] = []
    for start, end, ticker in matches:
        if any(s <= start and end <= e and (e - s) > (end - start)
               for s, e, _ in kept):
            continue
        kept.append((start, end, ticker))

    positions: dict[str, int] = {}
    for start, _, ticker in sorted(kept, key=lambda m: m[0]):
        positions.setdefault(ticker, start)
    return sorted(positions, key=lambda t: positions[t])


def resolve_symbol(raw: str) -> str:
    """Resolve a single name/phrase/ticker to a Yahoo symbol (never empty)."""
    text = (raw or "").strip()
    if not text:
        return DEFAULT_SYMBOL
    hits = resolve_symbols(text)
    return hits[0] if hits else normalize_symbol(text)
