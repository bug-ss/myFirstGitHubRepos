"""Provider-agnostic detection of HTTP 429 / rate-limit errors.

Every provider signals "you are rate limited" differently, and LangChain chat
models pass the underlying SDK exception straight through:

- OpenAI-compatible endpoints (including OpenRouter) raise
  ``openai.RateLimitError``, which carries ``status_code == 429``.
- Google AI Studio raises ``google.genai.errors.ClientError`` with
  ``code == 429`` and ``status == "RESOURCE_EXHAUSTED"``, or
  ``google.api_core.exceptions.ResourceExhausted`` on the legacy path.

Rather than importing (and depending on) every provider SDK, detection here is
duck-typed: look for a 429 on any of the attributes those exceptions expose,
walk the ``__cause__``/``__context__`` chain in case the error was wrapped, and
fall back to matching well-known phrases in the message.
"""

from __future__ import annotations

import re
from typing import Any

__all__ = ["is_rate_limit_error", "retry_after_seconds"]

# Attributes that hold an HTTP status code across the provider SDKs.
_STATUS_ATTRS = ("status_code", "code", "http_status", "status")

# Used only as a last resort, when no structured status code is available.
_MESSAGE_PATTERNS = re.compile(
    r"(?:\b429\b"
    r"|too\s+many\s+requests"
    r"|rate[\s_-]?limit"
    r"|resource[\s_-]?exhausted"
    r"|quota\s+exceeded"
    r"|exceeded\s+your\s+current\s+quota)",
    re.IGNORECASE,
)

# e.g. Google returns {"error": {"details": [{"retryDelay": "27s"}]}}
_RETRY_DELAY_PATTERN = re.compile(r"retry(?:_|-)?delay\D{0,10}?(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)

_MAX_CAUSE_DEPTH = 10


def _exception_chain(exc: BaseException) -> list[BaseException]:
    """Return ``exc`` plus its (bounded, de-duplicated) cause/context chain."""
    chain: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and len(chain) < _MAX_CAUSE_DEPTH:
        if id(current) in seen:
            break
        seen.add(id(current))
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def _is_429_value(value: Any) -> bool:
    """Is ``value`` a 429 status, in any of the shapes providers use for it?"""
    if isinstance(value, bool):  # bool is an int subclass; never a status code
        return False
    if isinstance(value, int):
        return value == 429
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "429":
            return True
        return stripped.upper() in {"RESOURCE_EXHAUSTED", "TOO_MANY_REQUESTS"}
    # google.api_core wraps the code in an enum-like object with a `.value`.
    inner = getattr(value, "value", None)
    if inner is not None and not isinstance(inner, type(value)):
        return _is_429_value(inner)
    return False


def _has_429_status(exc: BaseException) -> bool:
    for attr in _STATUS_ATTRS:
        if _is_429_value(getattr(exc, attr, None)):
            return True
    # httpx.HTTPStatusError and friends keep the status on the response object.
    response = getattr(exc, "response", None)
    return response is not None and _is_429_value(getattr(response, "status_code", None))


def is_rate_limit_error(exc: BaseException) -> bool:
    """Return ``True`` if ``exc`` represents an HTTP 429 / rate-limit response.

    Args:
        exc: The exception raised by a chat model invocation.

    Returns:
        Whether the error should be treated as "this model is rate limited",
        which is the signal to fail over to the next model.
    """
    chain = _exception_chain(exc)

    # Prefer a structured status code: it never produces false positives the
    # way message matching can (a model could legitimately *say* "rate limit").
    if any(_has_429_status(item) for item in chain):
        return True

    # Some exceptions expose an explicit 4xx/5xx that is definitively not a 429;
    # in that case don't let message matching override it.
    for item in chain:
        for attr in _STATUS_ATTRS:
            value = getattr(item, attr, None)
            if isinstance(value, int) and not isinstance(value, bool) and 400 <= value < 600:
                return False

    return any(_MESSAGE_PATTERNS.search(str(item)) for item in chain)


def _retry_after_from_headers(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    try:
        raw = headers.get("retry-after") or headers.get("Retry-After")
    except (AttributeError, TypeError):
        return None
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        # Retry-After may also be an HTTP-date, which we don't attempt to parse.
        return None


def retry_after_seconds(exc: BaseException) -> float | None:
    """Best-effort extraction of how long the provider asked us to wait.

    Reads the ``Retry-After`` response header when present, then falls back to
    the ``retryDelay`` field Google AI Studio embeds in its error payload.

    Args:
        exc: The rate-limit exception raised by a chat model invocation.

    Returns:
        The requested delay in seconds, or ``None`` if the provider didn't
        specify one (or specified it as an HTTP-date, which is not parsed).
    """
    for item in _exception_chain(exc):
        seconds = _retry_after_from_headers(item)
        if seconds is not None:
            return seconds
        match = _RETRY_DELAY_PATTERN.search(str(item))
        if match:
            return max(0.0, float(match.group(1)))
    return None
