"""Tests for the failover behaviour of RateLimitFallbackMiddleware."""

from __future__ import annotations

from typing import Any

import pytest
from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage

from conftest import FakeChatModel, FakeRateLimitError, FakeResponse, unwrap_model
from ratelimit_fallback import ModelSpec, RateLimitEvent, RateLimitFallbackMiddleware


def make_request(model: FakeChatModel) -> ModelRequest:
    return ModelRequest(
        model=model,
        messages=[HumanMessage(content="hello")],
        state={"messages": []},
    )


def make_handler(calls: list[str]) -> Any:
    """Handler that records which model it was given and defers to that model."""

    def handler(request: ModelRequest) -> ModelResponse:
        model = unwrap_model(request.model)
        calls.append(model.name)
        if model.error is not None:
            raise model.error
        return ModelResponse(result=[AIMessage(content=model.reply)])

    return handler


def rate_limit(retry_after: str | None = None) -> FakeRateLimitError:
    headers = {"retry-after": retry_after} if retry_after else {}
    return FakeRateLimitError("429 rate limit exceeded", response=FakeResponse(429, headers))


# -- core failover -----------------------------------------------------------


def test_switches_to_next_model_on_429() -> None:
    primary = FakeChatModel(name="primary", error=rate_limit())
    backup = FakeChatModel(name="backup", reply="from backup")
    middleware = RateLimitFallbackMiddleware([primary, backup], cooldown_seconds=0)

    calls: list[str] = []
    response = middleware.wrap_model_call(make_request(primary), make_handler(calls))

    assert calls == ["primary", "backup"]
    assert response.result[0].content == "from backup"


def test_walks_the_whole_chain_until_one_succeeds() -> None:
    models = [
        FakeChatModel(name="a", error=rate_limit()),
        FakeChatModel(name="b", error=rate_limit()),
        FakeChatModel(name="c", reply="third time lucky"),
    ]
    middleware = RateLimitFallbackMiddleware(models, cooldown_seconds=0)

    calls: list[str] = []
    response = middleware.wrap_model_call(make_request(models[0]), make_handler(calls))

    assert calls == ["a", "b", "c"]
    assert response.result[0].content == "third time lucky"


def test_no_switch_when_first_model_succeeds() -> None:
    primary = FakeChatModel(name="primary", reply="fine")
    backup = FakeChatModel(name="backup")
    middleware = RateLimitFallbackMiddleware([primary, backup])

    calls: list[str] = []
    middleware.wrap_model_call(make_request(primary), make_handler(calls))

    assert calls == ["primary"]


def test_raises_last_error_when_every_model_is_limited() -> None:
    models = [
        FakeChatModel(name="a", error=rate_limit()),
        FakeChatModel(name="b", error=rate_limit()),
    ]
    middleware = RateLimitFallbackMiddleware(models, cooldown_seconds=0)

    with pytest.raises(FakeRateLimitError) as excinfo:
        middleware.wrap_model_call(make_request(models[0]), make_handler([]))

    assert any("All models were rate limited" in note for note in excinfo.value.__notes__)


def test_non_429_errors_propagate_without_switching() -> None:
    primary = FakeChatModel(name="primary", error=ValueError("bad tool schema"))
    backup = FakeChatModel(name="backup")
    middleware = RateLimitFallbackMiddleware([primary, backup])

    calls: list[str] = []
    with pytest.raises(ValueError, match="bad tool schema"):
        middleware.wrap_model_call(make_request(primary), make_handler(calls))

    assert calls == ["primary"]  # backup was never tried


# -- ordering and de-duplication ---------------------------------------------


def test_agent_model_is_tried_first_then_the_chain() -> None:
    agent_model = FakeChatModel(name="agent", error=rate_limit())
    fallback = FakeChatModel(name="fallback", reply="ok")
    middleware = RateLimitFallbackMiddleware([fallback], cooldown_seconds=0)

    calls: list[str] = []
    middleware.wrap_model_call(make_request(agent_model), make_handler(calls))

    assert calls == ["agent", "fallback"]


def test_agent_model_is_not_tried_twice_when_it_is_also_in_the_chain() -> None:
    primary = FakeChatModel(name="primary", error=rate_limit())
    backup = FakeChatModel(name="backup", reply="ok")
    middleware = RateLimitFallbackMiddleware([primary, backup], cooldown_seconds=0)

    calls: list[str] = []
    middleware.wrap_model_call(make_request(primary), make_handler(calls))

    assert calls == ["primary", "backup"]


def test_try_request_model_first_false_starts_at_the_chain_head() -> None:
    agent_model = FakeChatModel(name="agent", reply="agent reply")
    head = FakeChatModel(name="head", reply="head reply")
    middleware = RateLimitFallbackMiddleware([head], try_request_model_first=False)

    calls: list[str] = []
    response = middleware.wrap_model_call(make_request(agent_model), make_handler(calls))

    assert calls == ["head"]
    assert response.result[0].content == "head reply"


def test_max_attempts_caps_the_number_of_calls() -> None:
    models = [FakeChatModel(name=f"m{i}", error=rate_limit()) for i in range(4)]
    middleware = RateLimitFallbackMiddleware(models, cooldown_seconds=0, max_attempts=2)

    calls: list[str] = []
    with pytest.raises(FakeRateLimitError):
        middleware.wrap_model_call(make_request(models[0]), make_handler(calls))

    assert calls == ["m0", "m1"]


# -- cooldown ----------------------------------------------------------------


def test_limited_model_is_skipped_on_the_next_call() -> None:
    primary = FakeChatModel(name="primary", error=rate_limit())
    backup = FakeChatModel(name="backup", reply="ok")
    middleware = RateLimitFallbackMiddleware([primary, backup], cooldown_seconds=300)

    calls: list[str] = []
    handler = make_handler(calls)
    middleware.wrap_model_call(make_request(primary), handler)
    middleware.wrap_model_call(make_request(primary), handler)

    # Second call goes straight to the backup instead of re-hitting the limit.
    assert calls == ["primary", "backup", "backup"]


def test_cooling_down_model_is_still_used_as_a_last_resort() -> None:
    primary = FakeChatModel(name="primary", error=rate_limit())
    middleware = RateLimitFallbackMiddleware([primary], cooldown_seconds=300)

    calls: list[str] = []
    handler = make_handler(calls)
    with pytest.raises(FakeRateLimitError):
        middleware.wrap_model_call(make_request(primary), handler)

    primary.error = None  # limit has lifted
    middleware.wrap_model_call(make_request(primary), handler)

    assert calls == ["primary", "primary"]


def test_success_clears_a_previous_cooldown() -> None:
    model = FakeChatModel(name="only", error=rate_limit())
    middleware = RateLimitFallbackMiddleware([model], cooldown_seconds=300)

    candidate = middleware.candidates[0]
    assert candidate.name == "FakeChatModel:only"

    with pytest.raises(FakeRateLimitError):
        middleware.wrap_model_call(make_request(model), make_handler([]))
    assert middleware._is_cooling_down(candidate) is True

    model.error = None
    middleware.wrap_model_call(make_request(model), make_handler([]))
    assert middleware._is_cooling_down(candidate) is False


# -- observability and retry-after -------------------------------------------


def test_on_rate_limit_callback_reports_the_switch() -> None:
    primary = FakeChatModel(name="primary", error=rate_limit(retry_after="7"))
    backup = FakeChatModel(name="backup", reply="ok")
    events: list[RateLimitEvent] = []
    middleware = RateLimitFallbackMiddleware(
        [primary, backup], cooldown_seconds=0, on_rate_limit=events.append
    )

    middleware.wrap_model_call(make_request(primary), make_handler([]))

    assert len(events) == 1
    assert events[0].model_name == "FakeChatModel:primary"
    assert events[0].next_model_name == "FakeChatModel:backup"
    assert events[0].attempt == 1
    assert events[0].retry_after == 7.0


def test_final_event_reports_no_next_model() -> None:
    model = FakeChatModel(name="only", error=rate_limit())
    events: list[RateLimitEvent] = []
    middleware = RateLimitFallbackMiddleware(
        [model], cooldown_seconds=0, on_rate_limit=events.append
    )

    with pytest.raises(FakeRateLimitError):
        middleware.wrap_model_call(make_request(model), make_handler([]))

    assert events[-1].next_model_name is None


def test_respect_retry_after_sleeps_between_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []
    monkeypatch.setattr("ratelimit_fallback.middleware.time.sleep", slept.append)

    primary = FakeChatModel(name="primary", error=rate_limit(retry_after="120"))
    backup = FakeChatModel(name="backup", reply="ok")
    middleware = RateLimitFallbackMiddleware(
        [primary, backup],
        cooldown_seconds=0,
        respect_retry_after=True,
        max_retry_after_sleep=5.0,
    )

    middleware.wrap_model_call(make_request(primary), make_handler([]))

    assert slept == [5.0]  # capped by max_retry_after_sleep


def test_no_sleep_when_respect_retry_after_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []
    monkeypatch.setattr("ratelimit_fallback.middleware.time.sleep", slept.append)

    primary = FakeChatModel(name="primary", error=rate_limit(retry_after="120"))
    backup = FakeChatModel(name="backup", reply="ok")
    middleware = RateLimitFallbackMiddleware([primary, backup], cooldown_seconds=0)

    middleware.wrap_model_call(make_request(primary), make_handler([]))

    assert slept == []


# -- construction ------------------------------------------------------------


def test_lazy_specs_are_not_built_until_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unused fallback must not require credentials at construction time."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    primary = FakeChatModel(name="primary", reply="ok")
    middleware = RateLimitFallbackMiddleware([primary, "google:gemini-2.5-flash"])

    calls: list[str] = []
    middleware.wrap_model_call(make_request(primary), make_handler(calls))

    assert calls == ["primary"]


def test_rejects_empty_model_list() -> None:
    with pytest.raises(ValueError, match="at least one model"):
        RateLimitFallbackMiddleware([])


def test_rejects_invalid_max_attempts() -> None:
    with pytest.raises(ValueError, match="max_attempts must be at least 1"):
        RateLimitFallbackMiddleware(["google:gemini-2.5-flash"], max_attempts=0)


def test_rejects_unusable_entries() -> None:
    with pytest.raises(TypeError, match="Cannot use"):
        RateLimitFallbackMiddleware([object()])


def test_accepts_strings_specs_and_instances() -> None:
    middleware = RateLimitFallbackMiddleware(
        [
            "openrouter:openai/gpt-4o-mini",
            ModelSpec(provider="google", model="gemini-2.5-flash", label="flash"),
            FakeChatModel(name="local"),
        ]
    )
    assert [c.name for c in middleware.candidates] == [
        "openrouter:openai/gpt-4o-mini",
        "flash",
        "FakeChatModel:local",
    ]


# -- async -------------------------------------------------------------------


async def test_async_failover() -> None:
    primary = FakeChatModel(name="primary", error=rate_limit())
    backup = FakeChatModel(name="backup", reply="from backup")
    middleware = RateLimitFallbackMiddleware([primary, backup], cooldown_seconds=0)

    calls: list[str] = []

    async def handler(request: ModelRequest) -> ModelResponse:
        model = unwrap_model(request.model)
        calls.append(model.name)
        if model.error is not None:
            raise model.error
        return ModelResponse(result=[AIMessage(content=model.reply)])

    response = await middleware.awrap_model_call(make_request(primary), handler)

    assert calls == ["primary", "backup"]
    assert response.result[0].content == "from backup"


async def test_async_non_429_propagates() -> None:
    primary = FakeChatModel(name="primary", error=ValueError("nope"))
    backup = FakeChatModel(name="backup")
    middleware = RateLimitFallbackMiddleware([primary, backup])

    async def handler(request: ModelRequest) -> ModelResponse:
        raise unwrap_model(request.model).error or ValueError("unreachable")

    with pytest.raises(ValueError, match="nope"):
        await middleware.awrap_model_call(make_request(primary), handler)
