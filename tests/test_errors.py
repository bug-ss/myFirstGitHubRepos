"""Tests for 429 detection and Retry-After extraction."""

from __future__ import annotations

import pytest

from conftest import FakeRateLimitError, FakeResponse
from ratelimit_fallback.errors import is_rate_limit_error, retry_after_seconds


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        # OpenAI / OpenRouter shape.
        (FakeRateLimitError("Rate limit reached", status_code=429), True),
        # Google AI Studio shape (google.genai.errors.ClientError).
        (FakeRateLimitError("resource exhausted", code=429, status="RESOURCE_EXHAUSTED"), True),
        # google.api_core.exceptions.ResourceExhausted shape.
        (FakeRateLimitError("Quota exceeded", code="RESOURCE_EXHAUSTED"), True),
        # httpx.HTTPStatusError shape: status lives on the response.
        (FakeRateLimitError("server error", response=FakeResponse(429)), True),
        # No structured status at all: fall back to the message.
        (RuntimeError("Error code: 429 - too many requests"), True),
        (RuntimeError("You exceeded your current quota"), True),
        # Not rate limits.
        (FakeRateLimitError("bad request", status_code=400), False),
        (FakeRateLimitError("server blew up", status_code=500), False),
        (RuntimeError("connection reset"), False),
        (ValueError("model not found"), False),
    ],
)
def test_is_rate_limit_error(exc: Exception, expected: bool) -> None:
    assert is_rate_limit_error(exc) is expected


def test_structured_non_429_status_beats_message_match() -> None:
    """A 400 that merely mentions rate limits must not be treated as a 429."""
    exc = FakeRateLimitError("invalid request for rate limit tier", status_code=400)
    assert is_rate_limit_error(exc) is False


def test_detects_429_through_exception_chain() -> None:
    inner = FakeRateLimitError("429", status_code=429)
    try:
        try:
            raise inner
        except FakeRateLimitError as exc:
            raise RuntimeError("model call failed") from exc
    except RuntimeError as outer:
        assert is_rate_limit_error(outer) is True


def test_boolean_attribute_is_not_a_status_code() -> None:
    assert is_rate_limit_error(FakeRateLimitError("nope", status=True)) is False


def test_retry_after_from_header() -> None:
    exc = FakeRateLimitError("429", response=FakeResponse(429, {"retry-after": "12"}))
    assert retry_after_seconds(exc) == 12.0


def test_retry_after_from_google_retry_delay_payload() -> None:
    exc = FakeRateLimitError(
        "429 RESOURCE_EXHAUSTED. {'error': {'details': [{'retryDelay': '27s'}]}}",
        code=429,
    )
    assert retry_after_seconds(exc) == 27.0


def test_retry_after_absent() -> None:
    assert retry_after_seconds(FakeRateLimitError("429", status_code=429)) is None


def test_retry_after_ignores_http_date() -> None:
    exc = FakeRateLimitError(
        "429", response=FakeResponse(429, {"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"})
    )
    assert retry_after_seconds(exc) is None
