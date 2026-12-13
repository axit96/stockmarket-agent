"""Agent client: single-agent ReAct loop (model picks tools, controller executes).

Break conditions: final text answer, max_turns, repeated identical call, tool error twice.
"""
from __future__ import annotations

import json
import os
import time

from google import genai
from google.genai import types

from stock_agent.agent.instructions import SYSTEM_PROMPT
from stock_agent.env.settings import logger
from stock_agent.tools.dataset import fetch_dataset
from stock_agent.tools.sandbox import execute_python
from stock_agent.tools.symbols import find_symbols

MAX_TURNS = 8

_DECLS = [
    types.FunctionDeclaration(
        name="find_symbols",
        description=(
            "Resolve a company or index name to Yahoo tickers using live search. "
            "Use when the user names something not already listed in the ready datasets."
        ),
        parameters={
            "type": "OBJECT",
            "properties": {
                "query": {"type": "STRING", "description": "Company/index name, e.g. 'Dixon Technologies', 'Nifty 50'"},
                "limit": {"type": "INTEGER", "description": "Max matches to return (default 5)"},
            },
            "required": ["query"],
        },
    ),
    types.FunctionDeclaration(
        name="fetch_dataset",
        description=(
            "Fetch or reuse OHLCV data for one finalized Yahoo ticker. "
            "Returns a CSV file path, rows, date range, columns and a small preview. "
            "Defaults to last 5 years; if the user specifies a date/year, pass "
            "start (YYYY-MM-DD) and/or end (YYYY-MM-DD) to override."
        ),
        parameters={
            "type": "OBJECT",
            "properties": {
                "symbol": {"type": "STRING", "description": "Final Yahoo ticker, e.g. TATASTEEL.NS, AAPL, ^NSEI"},
                "interval": {"type": "STRING", "description": "'1d' for years, '1m' for last ~60d"},
                "start": {"type": "STRING", "description": "Optional start date YYYY-MM-DD (defaults to 5 years ago)"},
                "end": {"type": "STRING", "description": "Optional end date YYYY-MM-DD (defaults to today)"},
            },
            "required": ["symbol"],
        },
    ),
    types.FunctionDeclaration(
        name="execute_python",
        description=(
            "Run analysis code with `data` already loaded as a pandas DataFrame. "
            "Use `df = data.copy()` directly; do NOT call pd.read_csv(data). "
            "print() results; chart only if asked."
        ),
        parameters={
            "type": "OBJECT",
            "properties": {
                "code": {"type": "STRING", "description": "Python code using `data` (DataFrame), pd, Path"},
                "symbol": {"type": "STRING", "description": "Yahoo ticker, e.g. TATASTEEL.NS, RELIANCE.NS, ^NSEI"},
                "out_path": {"type": "STRING", "description": "Chart path, default chart_v1.png"},
            },
            "required": ["code"],
        },
    ),
]
_TOOL = types.Tool(function_declarations=_DECLS)
_DISPATCH = {
    "find_symbols": find_symbols,
    "fetch_dataset": fetch_dataset,
    "execute_python": execute_python,
}


def _build_config() -> types.GenerateContentConfig:
    """Build GenerateContentConfig that survives thought_signature validation.

    Gemini 3 / 3.5 thinking models return an opaque `thought_signature` on the
    Part holding a functionCall and reject the next turn with 400 if it is not
    echoed back. Old `google-genai` (<1.30, e.g. 1.2.0) drops that field on
    parse, so the manual ReAct loop below always failed on turn 2.

    Fix: (1) require a new SDK (see requirements.txt), (2) append the full
    model Content object verbatim so signatures round-trip, (3) run the loop
    with manual function calling (automatic_function_calling disabled).
    """
    kwargs: dict = {"system_instruction": SYSTEM_PROMPT, "tools": [_TOOL]}
    try:
        kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)
    except Exception:  # very old SDK without AFC config — manual loop already
        pass
    return types.GenerateContentConfig(**kwargs)


def _new_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY is not set. Put it in .env / dev.env.")
    return genai.Client(api_key=api_key)


def _parts_text(parts) -> str:
    return "".join(getattr(p, "text", "") or "" for p in parts)


def _function_calls(parts) -> list:
    return [p.function_call for p in parts if getattr(p, "function_call", None)]


def run_agent_loop(
    instruction: str,
    model: str,
    out_path: str,
    data_summary: str,
    max_turns: int | None = None,
) -> dict:
    """Run think→tool→observe turns; return {text, chart, turns}."""
    from stock_agent.agent.instructions import build_task_message

    limit = max(1, int(max_turns or MAX_TURNS))
    client = _new_client()
    config = _build_config()
    task = build_task_message(instruction, out_path, data_summary)
    contents: list = [types.Content(role="user", parts=[types.Part.from_text(text=task)])]

    t0 = time.perf_counter()
    seen_calls: set[str] = set()
    err_streak = 0
    turns = 0
    final_text, chart = "", None

    while turns < limit:
        turns += 1
        try:
            resp = client.models.generate_content(model=model, contents=contents, config=config)
        except Exception as exc:
            logger.error("Gemini request failed: %s", exc)
            raise RuntimeError(f"Gemini API call failed for model {model!r}: {exc}") from exc

        parts = resp.candidates[0].content.parts
        calls = _function_calls(parts)
        text = _parts_text(parts)
        if text:
            final_text = text

        if not calls:  # model answered directly → done
            logger.info("Loop done in %d turn(s): final answer.", turns)
            break

        # Preserve the full model Content verbatim (including Part.thought_signature).
        # Rebuilding Content(role="model", parts=list(parts)) also works on new SDKs,
        # but appending the original object is the documented safe pattern for
        # Gemini 3 / 3.5 function-calling turns.
        contents.append(resp.candidates[0].content)
        resp_parts = []
        for call in calls:
            name, args = call.name, dict(call.args or {})
            key = f"{name}:{json.dumps(args, sort_keys=True)}"
            if key in seen_calls:  # repeat guard → ask model to conclude instead
                resp_parts.append(types.Part.from_function_response(
                    name=name, response={"ok": False, "error": "already called; use results and answer"}))
                continue
            seen_calls.add(key)
            logger.info("Tool call: %s(%s)", name, {k: str(v)[:80] for k, v in args.items()})
            try:
                out = _DISPATCH[name](**args)
                err_streak = 0
            except Exception as exc:
                err_streak += 1
                out = json.dumps({"ok": False, "error": f"{exc}"})
                logger.warning("Tool %s failed: %s", name, exc)
            try:
                payload = json.loads(out) if isinstance(out, str) and out.startswith(("#", "{")) else {"result": out}
            except Exception:
                payload = {"result": out if isinstance(out, str) else str(out)}
            if isinstance(payload, dict) and payload.get("chart"):
                chart = payload["chart"]
            resp_parts.append(types.Part.from_function_response(name=name, response=payload))
        contents.append(types.Content(role="user", parts=resp_parts))

        if err_streak >= 2:
            logger.warning("Two tool errors in a row — stopping loop.")
            break
    else:
        logger.warning("max_turns=%d reached.", limit)

    if not final_text:
        # Never end with a blank answer: one last tool-free turn to summarize
        # whatever the tool observations already contain.
        try:
            contents.append(types.Content(role="user", parts=[types.Part.from_text(
                text=(
                    "Tool budget is exhausted. Do not call tools. Using the tool "
                    "results above, write the final answer now. If some data could "
                    "not be fetched, state exactly what is missing and still give "
                    "the best analysis possible from the available data."
                )
            )]))
            final_cfg = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT)
            resp = client.models.generate_content(
                model=model, contents=contents, config=final_cfg
            )
            final_text = _parts_text(resp.candidates[0].content.parts).strip()
        except Exception as exc:
            logger.warning("Final-answer call failed: %s", exc)

    if not final_text:
        final_text = (
            "Analysis incomplete: the tool budget was exhausted before a final "
            "answer was produced. Check the tool logs for the last observation."
        )

    logger.info("Agent loop finished: %d turns in %.1fs.", turns, time.perf_counter() - t0)
    return {"text": final_text, "chart": chart, "turns": turns}
