"""End-to-end test: the middleware inside a real ``create_agent`` graph."""

from __future__ import annotations

from langchain.agents import create_agent

from conftest import FakeChatModel, FakeRateLimitError, FakeResponse
from ratelimit_fallback import RateLimitEvent, RateLimitFallbackMiddleware


def rate_limit() -> FakeRateLimitError:
    return FakeRateLimitError("429 rate limit exceeded", response=FakeResponse(429))


def test_agent_falls_over_to_the_next_model() -> None:
    primary = FakeChatModel(name="primary", error=rate_limit())
    backup = FakeChatModel(name="backup", reply="answered by backup")
    events: list[RateLimitEvent] = []

    agent = create_agent(
        model=primary,
        tools=[],
        middleware=[
            RateLimitFallbackMiddleware(
                [primary, backup], cooldown_seconds=0, on_rate_limit=events.append
            )
        ],
    )

    result = agent.invoke({"messages": [{"role": "user", "content": "hello"}]})

    assert result["messages"][-1].content == "answered by backup"
    assert primary.calls == 1
    assert backup.calls == 1
    assert [e.model_name for e in events] == ["FakeChatModel:primary"]


async def test_agent_falls_over_asynchronously() -> None:
    primary = FakeChatModel(name="primary", error=rate_limit())
    backup = FakeChatModel(name="backup", reply="async backup")

    agent = create_agent(
        model=primary,
        tools=[],
        middleware=[RateLimitFallbackMiddleware([primary, backup], cooldown_seconds=0)],
    )

    result = await agent.ainvoke({"messages": [{"role": "user", "content": "hello"}]})

    assert result["messages"][-1].content == "async backup"


def test_agent_surfaces_non_rate_limit_errors() -> None:
    primary = FakeChatModel(name="primary", error=ValueError("upstream exploded"))
    backup = FakeChatModel(name="backup", reply="never reached")

    agent = create_agent(
        model=primary,
        tools=[],
        middleware=[RateLimitFallbackMiddleware([primary, backup], cooldown_seconds=0)],
    )

    try:
        agent.invoke({"messages": [{"role": "user", "content": "hello"}]})
    except ValueError as exc:
        assert "upstream exploded" in str(exc)
    else:  # pragma: no cover - the call must raise
        raise AssertionError("expected the non-429 error to propagate")

    assert backup.calls == 0
