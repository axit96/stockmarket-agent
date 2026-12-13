"""Gemini adapter for analysis narration and optional prepared-data calculations."""
from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable, Mapping
from typing import TypedDict

import pandas as pd
from google import genai
from google.genai import types

from stock_agent.agent.instructions import SYSTEM_PROMPT
from stock_agent.env.settings import ALLOW_CODE_EXECUTION, logger


MAX_TURNS = 8


class AgentResult(TypedDict):
    text: str
    turns: int


class AgentRequestError(RuntimeError):
    """A user-safe, transportable failure from the model provider."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        http_status: int = 502,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.http_status = http_status
        self.retryable = retryable


def _classify_provider_error(exc: Exception) -> AgentRequestError:
    """Map provider failures to stable API/CLI errors without leaking raw details."""
    raw_code = getattr(exc, "code", None)
    if raw_code is None:
        raw_code = getattr(getattr(exc, "response", None), "status_code", None)
    try:
        status_code = int(raw_code)
    except (TypeError, ValueError):
        status_code = None
    status = str(getattr(exc, "status", "") or "").upper()
    message = str(getattr(exc, "message", "") or exc).lower()
    details = f"{status} {message}"

    if status_code == 429 or any(
        marker in details
        for marker in (
            "RESOURCE_EXHAUSTED",
            "RATE_LIMIT",
            "RATE LIMIT",
            "QUOTA EXCEEDED",
            "TOO MANY REQUESTS",
        )
    ):
        return AgentRequestError(
            "provider_rate_limited",
            "Gemini rate limit or quota reached, including free-tier quotas. Wait "
            "before retrying and check your API project's usage limits and billing.",
            http_status=429,
            retryable=True,
        )
    if status_code in (503, 504) or any(
        marker in details
        for marker in (
            "UNAVAILABLE",
            "HIGH-DEMAND",
            "HIGH DEMAND",
            "OVERLOADED",
            "NOT ACCEPTING REQUESTS",
            "TEMPORARILY UNAVAILABLE",
        )
    ):
        return AgentRequestError(
            "model_unavailable",
            "The selected Gemini model is temporarily unavailable or not accepting "
            "requests. Retry shortly or choose another available model.",
            http_status=503,
            retryable=True,
        )
    if status_code in (401, 403):
        return AgentRequestError(
            "provider_authentication_failed",
            "Gemini rejected the API credentials or access. Check the API key, "
            "project, and model permissions.",
            http_status=502,
        )
    if status_code == 404:
        return AgentRequestError(
            "model_not_found",
            "The configured Gemini model was not found or is unavailable to this "
            "project. Check GEMINI_MODEL and model access.",
            http_status=502,
        )
    if status_code in (400, 422):
        return AgentRequestError(
            "model_rejected_request",
            "Gemini rejected this request. Rephrase it or check that the configured "
            "model supports the requested features.",
            http_status=422,
        )
    return AgentRequestError(
        "provider_error",
        "Gemini could not complete the request. Check provider status and retry.",
        http_status=502,
        retryable=True,
    )


def _response_content(response):
    candidates = getattr(response, "candidates", None) or []
    if not candidates or getattr(candidates[0], "content", None) is None:
        feedback = getattr(response, "prompt_feedback", None)
        reason = str(getattr(feedback, "block_reason", "") or "").strip()
        suffix = f" ({reason})" if reason else ""
        raise AgentRequestError(
            "model_rejected_request",
            "Gemini did not return a response for this request. It may have been "
            f"blocked or unsupported{suffix}; rephrase the prompt and retry.",
            http_status=422,
        )
    content = candidates[0].content
    if getattr(content, "parts", None) is None:
        raise AgentRequestError(
            "empty_model_response",
            "Gemini returned an empty response. Please retry the request.",
            http_status=502,
            retryable=True,
        )
    return content


_DECLS = []
if ALLOW_CODE_EXECUTION:
    _DECLS.append(types.FunctionDeclaration(
        name="execute_python",
        description=(
            "Run optional local analysis code with `data` already loaded as a pandas "
            "DataFrame for one of the prepared symbols. Use df = data.copy(); do not "
            "fetch or read another dataset."
        ),
        parameters={
            "type": "OBJECT",
            "properties": {
                "code": {"type": "STRING", "description": "Python code using `data`, pd, and Path"},
                "symbol": {"type": "STRING", "description": "One exact prepared ticker, e.g. RELIANCE.NS"},
            },
            "required": ["code"],
        },
    ))


def _build_config() -> types.GenerateContentConfig:
    """Build a config that preserves thought signatures for optional tool calls.

    Gemini 3 / 3.5 thinking models return an opaque `thought_signature` on the
    Part holding a functionCall and reject the next turn with 400 if it is not
    echoed back. Old `google-genai` (<1.30, e.g. 1.2.0) drops that field on
    parse, so the manual ReAct loop below always failed on turn 2.

    Fix: (1) require a new SDK (see requirements.txt), (2) append the full
    model Content object verbatim so signatures round-trip, (3) run the loop
    with manual function calling (automatic_function_calling disabled).
    """
    kwargs: dict = {"system_instruction": SYSTEM_PROMPT}
    if _DECLS:
        kwargs["tools"] = [types.Tool(function_declarations=_DECLS)]
        try:
            kwargs["automatic_function_calling"] = (
                types.AutomaticFunctionCallingConfig(disable=True)
            )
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


def _prepared_dataset(
    requested_symbol: str, datasets: Mapping[str, pd.DataFrame]
) -> tuple[str, pd.DataFrame]:
    if not datasets:
        raise RuntimeError("No prepared dataset is available for local analysis.")

    def normalized(value: str) -> str:
        without_exchange = re.sub(r"\.(NS|BO)$", "", value.upper())
        return re.sub(r"[^A-Z0-9]", "", without_exchange)

    requested = normalized(requested_symbol)
    for symbol, data in datasets.items():
        if normalized(symbol) == requested:
            return symbol, data
    if len(datasets) == 1:
        return next(iter(datasets.items()))
    raise ValueError(
        f"{requested_symbol!r} does not match a prepared comparison symbol."
    )


def _build_dispatch(
    datasets: Mapping[str, pd.DataFrame]
) -> dict[str, Callable[..., str]]:
    if not ALLOW_CODE_EXECUTION:
        return {}
    from stock_agent.tools.sandbox import execute_python

    def execute_prepared(code: str, symbol: str = "") -> str:
        _, data = _prepared_dataset(symbol, datasets)
        return execute_python(code, data=data)

    return {"execute_python": execute_prepared}


def run_agent_loop(
    instruction: str,
    model: str,
    data_summary: str,
    max_turns: int | None = None,
    datasets: Mapping[str, pd.DataFrame] | None = None,
) -> AgentResult:
    """Narrate prepared facts, optionally running bounded local analysis tools."""
    from stock_agent.agent.instructions import build_task_message

    limit = max(1, int(max_turns or MAX_TURNS))
    client = _new_client()
    config = _build_config()
    task = build_task_message(instruction, data_summary)
    dispatch = _build_dispatch(datasets or {})
    contents: list = [types.Content(role="user", parts=[types.Part.from_text(text=task)])]

    t0 = time.perf_counter()
    seen_calls: set[str] = set()
    err_streak = 0
    turns = 0
    final_text = ""

    while turns < limit:
        turns += 1
        try:
            resp = client.models.generate_content(model=model, contents=contents, config=config)
        except Exception as exc:
            error = _classify_provider_error(exc)
            logger.error("Gemini request failed (%s): %s", error.code, exc)
            raise error from exc

        content = _response_content(resp)
        parts = content.parts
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
        contents.append(content)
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
                out = dispatch[name](**args)
                err_streak = 0
            except Exception as exc:
                err_streak += 1
                out = json.dumps({"ok": False, "error": f"{exc}"})
                logger.warning("Tool %s failed: %s", name, exc)
            try:
                payload = json.loads(out) if isinstance(out, str) and out.startswith(("#", "{")) else {"result": out}
            except Exception:
                payload = {"result": out if isinstance(out, str) else str(out)}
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
            final_text = _parts_text(_response_content(resp).parts).strip()
        except AgentRequestError:
            raise
        except Exception as exc:
            error = _classify_provider_error(exc)
            logger.error("Final-answer call failed (%s): %s", error.code, exc)
            raise error from exc

    if not final_text:
        final_text = (
            "Analysis incomplete: the tool budget was exhausted before a final "
            "answer was produced. Check the tool logs for the last observation."
        )

    logger.info("Agent loop finished: %d turns in %.1fs.", turns, time.perf_counter() - t0)
    return {"text": final_text, "turns": turns}
