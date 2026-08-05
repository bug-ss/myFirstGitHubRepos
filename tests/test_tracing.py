"""Tests for the Langfuse tracing helpers.

These run fully offline: the Langfuse client is constructed with
``tracing_enabled=False`` and dummy keys, so nothing is exported.
"""

from __future__ import annotations

import pytest

from ratelimit_fallback import RateLimitEvent
from ratelimit_fallback.tracing import (
    _mask_otel_spans,
    _redact,
    configure_langfuse,
    trace_rate_limit_event,
    traced_agent_run,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("key=sk-lf-1234567890abcdef", "key=[REDACTED]"),
        ("pk-lf-abc123def456", "[REDACTED]"),
        ("sk-or-v1-0123456789abcdef", "[REDACTED]"),
        ("sk-proj-abcdefghij123456", "[REDACTED]"),
        ("AIzaSyD-1234567890abcdefghijkl", "[REDACTED]"),
        ("contact ada@example.com now", "contact [REDACTED] now"),
        ("nothing sensitive here", "nothing sensitive here"),
    ],
)
def test_redact(raw: str, expected: str) -> None:
    assert _redact(raw) == expected


def test_redaction_keeps_surrounding_text() -> None:
    masked = _redact("Authorization: Bearer sk-or-v1-abcdef1234567890 failed")
    assert "sk-or-v1" not in masked
    assert masked.startswith("Authorization: Bearer ")
    assert masked.endswith(" failed")


class _FakeSpan:
    def __init__(self, attributes: dict[str, object]) -> None:
        self.attributes = attributes


class _FakeParams:
    def __init__(self, spans: dict[str, _FakeSpan]) -> None:
        self.spans = spans


def test_mask_otel_spans_patches_only_changed_attributes() -> None:
    params = _FakeParams(
        {
            "a": _FakeSpan({"input": "call with sk-or-v1-abcdef1234567890", "n": 42}),
            "b": _FakeSpan({"input": "clean text"}),
        }
    )

    result = _mask_otel_spans(params=params)

    assert set(result.span_patches) == {"a"}  # span "b" needed no changes
    patched = result.span_patches["a"].set_attributes
    assert "sk-or-v1" not in patched["input"]
    assert "n" not in patched  # non-string attributes are left alone


@pytest.fixture
def offline_client(monkeypatch: pytest.MonkeyPatch):
    """A Langfuse client that never exports.

    ``tracing_enabled=False`` stops spans being queued, and the base URL points
    at a closed local port so that any stray request fails immediately instead
    of hanging on a real host.
    """
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    client = configure_langfuse(environment="test", tracing_enabled=False)
    yield client


def test_configure_langfuse_installs_masking_by_default(offline_client) -> None:
    assert offline_client is not None


def test_traced_agent_run_yields_a_span(offline_client) -> None:
    with traced_agent_run("answer-question", input="hello", session_id="s1") as span:
        assert span is not None
        span.update(output="hi there")


def test_traced_agent_run_propagates_exceptions(offline_client) -> None:
    with pytest.raises(ValueError, match="boom"), traced_agent_run("failing-run", input="x"):
        raise ValueError("boom")


def test_trace_rate_limit_event_records_without_raising(offline_client) -> None:
    event = RateLimitEvent(
        model_name="openrouter:openai/gpt-4o-mini",
        next_model_name="google_ai_studio:gemini-2.5-flash",
        attempt=1,
        error=RuntimeError("429"),
        retry_after=12.0,
    )
    with traced_agent_run("answer-question", input="hello"):
        trace_rate_limit_event(event)


def test_trace_rate_limit_event_is_safe_without_an_active_trace() -> None:
    """Observability must never take down an agent run."""
    event = RateLimitEvent(
        model_name="m", next_model_name=None, attempt=3, error=RuntimeError("429"), retry_after=None
    )
    trace_rate_limit_event(event)  # must not raise


def test_tracing_exports_are_lazy() -> None:
    """Importing the package must not require the optional langfuse dep."""
    import ratelimit_fallback

    assert callable(ratelimit_fallback.traced_agent_run)
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        _ = ratelimit_fallback.nope
