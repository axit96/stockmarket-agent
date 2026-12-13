"""Tools: blocklist safety gate for LLM-generated code (pure, no LLM imports)."""
from __future__ import annotations

import re

from stock_agent.env.settings import logger

BLOCKED_PATTERNS = (
    r"\bos\.system\b",
    r"\bsubprocess\b",
    r"\bsocket\b",
    r"\bshutil\b",
    r"\bopen\s*\([^)]*['\"]w['\"]",
    r"\beval\s*\(",
    r"\b__import__\s*\(",
    r"\bimport\s+os\b",
    r"\bimport\s+sys\b",
    r"\bimport\s+subprocess\b",
    r"\bimport\s+socket\b",
)


class SecurityError(RuntimeError):
    """Raised when generated code looks unsafe to run."""


def is_safe_code(code: str) -> tuple[bool, str | None]:
    for pat in BLOCKED_PATTERNS:
        if re.search(pat, code):
            logger.warning("Blocked unsafe code (matches %s).", pat)
            return False, pat
    logger.info("Safety check passed.")
    return True, None
