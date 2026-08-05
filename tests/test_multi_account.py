"""Tests for routing one model across several accounts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage

from conftest import FakeChatModel, FakeRateLimitError, FakeResponse, unwrap_model
from ratelimit_fallback import (
    STRATEGY_ENV_VAR,
    Account,
    AccountStrategy,
    ModelPool,
    RateLimitFallbackMiddleware,
)


def rate_limit() -> FakeRateLimitError:
    return FakeRateLimitError("429 rate limit exceeded", response=FakeResponse(429))


@dataclass
class Built:
    """What the patched builder saw, per route display name."""

    models: dict[str, FakeChatModel]
    keys: dict[str, str]


@pytest.fixture
def fake_models(monkeypatch: pytest.MonkeyPatch) -> Built:
    """Build a FakeChatModel per route instead of a real provider client.

    Pools resolve their specs through ``build_chat_model``, which would demand
    real credentials and provider SDKs. Keyed by the route's display name, so a
    test can arm one specific model/account pair to fail.
    """
    built = Built(models={}, keys={})

    def fake_build(spec: Any) -> FakeChatModel:
        label = spec.display_name
        # A pool route carries its account's key explicitly; a plain chain entry
        # has none and is expected to fall back to the provider's env var.
        if "#" in label:
            assert spec.api_key, f"pool route {label} was built without a key"
            built.keys[label] = spec.api_key
        return built.models.setdefault(label, FakeChatModel(name=label))

    monkeypatch.setattr("ratelimit_fallback.middleware.build_chat_model", fake_build)
    return built


def make_request() -> ModelRequest:
    return ModelRequest(
        model=FakeChatModel(name="agent-model"),
        messages=[HumanMessage(content="hello")],
        state={"messages": []},
    )


def make_handler(calls: list[str]) -> Any:
    def handler(request: ModelRequest) -> ModelResponse:
        model = unwrap_model(request.model)
        calls.append(model.name)
        if model.error is not None:
            raise model.error
        return ModelResponse(result=[AIMessage(content=model.reply)])

    return handler


def pool(*labels: str, strategy: Any = AccountStrategy.PRIORITY, model: str = "m") -> ModelPool:
    return ModelPool(
        f"openrouter:{model}",
        accounts=[Account(api_key=f"key-{label}", label=label) for label in labels],
        strategy=strategy,
    )


# -- the core behaviour ------------------------------------------------------


def test_retries_the_same_model_on_the_next_account(fake_models: Built) -> None:
    middleware = RateLimitFallbackMiddleware(
        [pool("a", "b")], try_request_model_first=False, cooldown_seconds=0
    )
    calls: list[str] = []
    # Arm the first account only; the model itself is fine.
    middleware.candidates[0].resolve().error = rate_limit()

    response = middleware.wrap_model_call(make_request(), make_handler(calls))

    assert calls == ["openrouter:m#a", "openrouter:m#b"]
    assert response.result[0].content == "ok"


def test_each_account_client_is_built_with_its_own_key(fake_models: Built) -> None:
    middleware = RateLimitFallbackMiddleware([pool("a", "b")], try_request_model_first=False)

    for candidate in middleware.candidates:
        candidate.resolve()

    assert fake_models.keys["openrouter:m#a"] == "key-a"
    assert fake_models.keys["openrouter:m#b"] == "key-b"


def test_accounts_are_not_collapsed_into_one_candidate(fake_models: Built) -> None:
    """Pool members are deliberately the same model, so identity must include
    the account or de-duplication would silently discard every extra key."""
    middleware = RateLimitFallbackMiddleware(
        [pool("a", "b", "c")], try_request_model_first=False, cooldown_seconds=0
    )
    request = make_request()

    # Resolve everything first: de-duplication only compares built models, so
    # the collapse would appear on the second call, not the first.
    for candidate in middleware.candidates:
        candidate.resolve()

    names = [c.name for c in middleware._ordered_candidates(request)]

    assert names == ["openrouter:m#a", "openrouter:m#b", "openrouter:m#c"]


def test_falls_through_to_the_next_provider_when_every_account_is_limited(
    fake_models: Built,
) -> None:
    middleware = RateLimitFallbackMiddleware(
        [pool("a", "b"), "google:gemini-flash-latest"],
        try_request_model_first=False,
        cooldown_seconds=0,
    )
    calls: list[str] = []
    for candidate in middleware.candidates[:2]:
        candidate.resolve().error = rate_limit()

    middleware.wrap_model_call(make_request(), make_handler(calls))

    assert calls == [
        "openrouter:m#a",
        "openrouter:m#b",
        "google_ai_studio:gemini-flash-latest",
    ]


# -- strategies --------------------------------------------------------------


def first_calls(middleware: RateLimitFallbackMiddleware, runs: int = 3) -> list[str]:
    """Which account each of ``runs`` successive calls starts with."""
    starts = []
    for _ in range(runs):
        calls: list[str] = []
        middleware.wrap_model_call(make_request(), make_handler(calls))
        starts.append(calls[0])
    return starts


def test_round_robin_rotates_the_starting_account(fake_models: Built) -> None:
    middleware = RateLimitFallbackMiddleware(
        [pool("a", "b", "c", strategy=AccountStrategy.ROUND_ROBIN)],
        try_request_model_first=False,
    )

    assert first_calls(middleware) == [
        "openrouter:m#a",
        "openrouter:m#b",
        "openrouter:m#c",
    ]


def test_priority_always_starts_at_the_first_account(fake_models: Built) -> None:
    middleware = RateLimitFallbackMiddleware(
        [pool("a", "b", "c", strategy=AccountStrategy.PRIORITY)],
        try_request_model_first=False,
    )

    assert first_calls(middleware) == ["openrouter:m#a"] * 3


def test_least_recently_limited_avoids_the_account_that_just_failed(
    fake_models: Built,
) -> None:
    middleware = RateLimitFallbackMiddleware(
        [pool("a", "b", "c", strategy=AccountStrategy.LEAST_RECENTLY_LIMITED)],
        try_request_model_first=False,
        cooldown_seconds=0,  # isolate the strategy from cooldown ordering
    )
    calls: list[str] = []
    middleware.candidates[0].resolve().error = rate_limit()

    middleware.wrap_model_call(make_request(), make_handler(calls))
    assert calls == ["openrouter:m#a", "openrouter:m#b"]

    # 'a' is now the most recently limited, so it goes last.
    names = [c.name for c in middleware._ordered_candidates(make_request())]
    assert names == ["openrouter:m#b", "openrouter:m#c", "openrouter:m#a"]


def test_strategy_comes_from_the_environment(fake_models: Built) -> None:
    middleware = RateLimitFallbackMiddleware(
        [ModelPool("openrouter:m", accounts=[Account(api_key="k", label=name) for name in "abc"])],
        try_request_model_first=False,
        environ={STRATEGY_ENV_VAR: "priority"},
    )

    assert middleware.tiers[0].strategy is AccountStrategy.PRIORITY
    assert first_calls(middleware) == ["openrouter:m#a"] * 3


# -- cooldown scope ----------------------------------------------------------


def test_account_scope_cools_every_route_sharing_the_credential(
    fake_models: Built,
) -> None:
    """OpenRouter's free tier refuses *all* models once the budget is spent, so
    a 429 on one model says nothing good about the others on that key."""
    middleware = RateLimitFallbackMiddleware(
        [pool("a", "b", model="one"), pool("a", "b", model="two")],
        try_request_model_first=False,
        cooldown_seconds=300,
        cooldown_scope="account",
    )
    middleware.candidates[0].resolve().error = rate_limit()

    middleware.wrap_model_call(make_request(), make_handler([]))

    names = [c.name for c in middleware._ordered_candidates(make_request())]

    # Account 'a' is cooling for BOTH models, so every 'b' route comes first.
    assert names == [
        "openrouter:one#b",
        "openrouter:two#b",
        "openrouter:one#a",
        "openrouter:two#a",
    ]


def test_route_scope_only_cools_the_pair_that_failed(fake_models: Built) -> None:
    middleware = RateLimitFallbackMiddleware(
        [pool("a", "b", model="one"), pool("a", "b", model="two")],
        try_request_model_first=False,
        cooldown_seconds=300,
        cooldown_scope="route",
    )
    middleware.candidates[0].resolve().error = rate_limit()

    middleware.wrap_model_call(make_request(), make_handler([]))

    names = [c.name for c in middleware._ordered_candidates(make_request())]

    # Only model 'one' on account 'a' is deprioritised.
    assert names == [
        "openrouter:one#b",
        "openrouter:two#a",
        "openrouter:two#b",
        "openrouter:one#a",
    ]


def test_rejects_an_unknown_cooldown_scope() -> None:
    with pytest.raises(ValueError, match="cooldown_scope must be"):
        RateLimitFallbackMiddleware(["openrouter:m"], cooldown_scope="global")  # type: ignore[arg-type]


# -- observability -----------------------------------------------------------


def test_the_event_names_both_accounts(fake_models: Built) -> None:
    events = []
    middleware = RateLimitFallbackMiddleware(
        [pool("a", "b")],
        try_request_model_first=False,
        cooldown_seconds=0,
        on_rate_limit=events.append,
    )
    middleware.candidates[0].resolve().error = rate_limit()

    middleware.wrap_model_call(make_request(), make_handler([]))

    assert len(events) == 1
    assert events[0].account == "a"
    assert events[0].next_account == "b"
    assert "key-a" not in str(events[0].model_name)


def test_a_plain_chain_entry_reports_no_account() -> None:
    events = []
    primary = FakeChatModel(name="primary", error=rate_limit())
    backup = FakeChatModel(name="backup")
    middleware = RateLimitFallbackMiddleware(
        [primary, backup],
        try_request_model_first=False,
        cooldown_seconds=0,
        on_rate_limit=events.append,
    )

    middleware.wrap_model_call(make_request(), make_handler([]))

    assert events[0].account is None
    assert events[0].next_account is None
