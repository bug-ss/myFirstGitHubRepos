"""Verify the exact spans Langfuse would export for a failover run.

Langfuse v4 is OpenTelemetry-based, so injecting a ``TracerProvider`` with an
in-memory exporter captures precisely what the SDK would ship — no network and
no credentials. These tests assert the trace *shape* against the guidance in
https://langfuse.com/docs/observability/best-practices.
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain.agents import create_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tools import tool

from conftest import FakeChatModel, FakeRateLimitError, FakeResponse
from ratelimit_fallback import RateLimitFallbackMiddleware
from ratelimit_fallback.middleware import _identity, _NamedChatModel
from ratelimit_fallback.tracing import trace_rate_limit_event, traced_agent_run

TYPE = "langfuse.observation.type"
INPUT = "langfuse.observation.input"
OUTPUT = "langfuse.observation.output"
MODEL = "langfuse.observation.model.name"
LEVEL = "langfuse.observation.level"


@pytest.fixture(scope="module")
def captured_spans():
    """Run an agent whose primary model is rate limited; return exported spans.

    Module-scoped deliberately: the Langfuse client is a process-wide
    singleton, so a per-test client would leave later tests' callback handlers
    writing into the first test's tracer provider. One run, many assertions.
    """
    from langfuse import Langfuse
    from langfuse._client.resource_manager import LangfuseResourceManager
    from langfuse.langchain import CallbackHandler
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-spans")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-spans")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")

    # Langfuse clients are process-wide singletons. Without this, a client
    # built by an earlier test module stays active and the callback handler
    # writes into that module's tracer provider instead of ours.
    LangfuseResourceManager.reset()

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    Langfuse(tracer_provider=provider, environment="test")

    primary = FakeChatModel(
        name="primary-model",
        error=FakeRateLimitError("429 limited", response=FakeResponse(429, {"retry-after": "9"})),
    )
    backup = FakeChatModel(name="backup-model", reply="17 * 23 = 391")

    agent = create_agent(
        model=primary,
        tools=[],
        middleware=[
            RateLimitFallbackMiddleware(
                [primary, backup], cooldown_seconds=0, on_rate_limit=trace_rate_limit_event
            )
        ],
    )

    with traced_agent_run(
        "answer-question",
        input="What is 17 * 23?",
        session_id="session-1",
        user_id="user-1",
        tags=["example"],
    ) as span:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": "What is 17 * 23?"}]},
            config={"callbacks": [CallbackHandler()]},
        )
        span.update(output=result["messages"][-1].content)

    spans = [(s.name, dict(s.attributes or {})) for s in exporter.get_finished_spans()]
    monkeypatch.undo()
    return spans


def _by_name(spans, name):
    return [attrs for span_name, attrs in spans if span_name == name]


def test_root_is_an_agent_with_readable_trace_io(captured_spans) -> None:
    """Trace input/output derive from the root, so they must be human-readable."""
    roots = _by_name(captured_spans, "answer-question")
    assert len(roots) == 1
    root = roots[0]

    assert root[TYPE] == "agent"
    assert root[INPUT] == "What is 17 * 23?"  # not a raw state dict
    assert root[OUTPUT] == "17 * 23 = 391"


def test_trace_attributes_are_propagated_to_every_observation(captured_spans) -> None:
    for name, attrs in captured_spans:
        assert attrs["session.id"] == "session-1", name
        assert attrs["user.id"] == "user-1", name
        assert attrs["langfuse.environment"] == "test", name
        assert attrs["langfuse.trace.name"] == "answer-question", name


def test_generation_names_are_stable_across_failover(captured_spans) -> None:
    """The whole point of this app is swapping models — names must not follow.

    Best practices: never name observations after the model, or every filter,
    evaluator and dashboard targeting that name breaks on a model switch.
    """
    generations = [
        (name, attrs) for name, attrs in captured_spans if attrs.get(TYPE) == "generation"
    ]
    assert len(generations) == 2  # the rate-limited attempt and the successful retry

    assert {name for name, _ in generations} == {"generate-response"}
    # ...while the actual model is still recorded, as its own attribute.
    assert {attrs[MODEL] for _, attrs in generations} == {"primary-model", "backup-model"}


def test_rate_limited_attempt_is_captured_as_a_failed_generation(captured_spans) -> None:
    generations = [attrs for _, attrs in captured_spans if attrs.get(TYPE) == "generation"]
    failed = [a for a in generations if a.get(LEVEL) == "ERROR"]

    assert len(failed) == 1
    assert failed[0][MODEL] == "primary-model"
    assert "429" in failed[0]["langfuse.observation.status_message"]


def test_failover_is_recorded_as_an_event_observation(captured_spans) -> None:
    events = _by_name(captured_spans, "model-rate-limited")
    assert len(events) == 1
    event = events[0]

    assert event[TYPE] == "event"
    assert event[LEVEL] == "WARNING"
    limited = event["langfuse.observation.metadata.rate_limited_model"]
    assert limited == "FakeChatModel:primary-model"
    assert event["langfuse.observation.metadata.next_model"] == "FakeChatModel:backup-model"
    # OpenTelemetry attribute values are serialized, so metadata arrives as strings.
    assert float(event["langfuse.observation.metadata.retry_after_seconds"]) == 9.0
    assert str(event["langfuse.observation.metadata.chain_exhausted"]).lower() == "false"


def test_successful_generation_reports_the_model_that_served(captured_spans) -> None:
    generations = [attrs for _, attrs in captured_spans if attrs.get(TYPE) == "generation"]
    succeeded = [a for a in generations if a.get(LEVEL) != "ERROR"]

    assert len(succeeded) == 1
    assert succeeded[0][MODEL] == "backup-model"
    assert "391" in succeeded[0][OUTPUT]


# --- the run name itself, independent of Langfuse -----------------------------
#
# Langfuse names a generation from the run name LangChain reports for the model
# call, so a bare callback handler pins the same thing the spans above assert —
# without the singleton client, and cheaply enough to cover both the tool-less
# and the tool-using agent.


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression."""
    return "391"


class NameRecorder(BaseCallbackHandler):
    """Records the run name of every model call, as Langfuse would read it."""

    def __init__(self) -> None:
        self.names: list[str | None] = []

    def on_chat_model_start(self, serialized: Any, messages: Any, **kwargs: Any) -> None:
        self.names.append(kwargs.get("name"))


def _failover_agent(tools: list[Any]) -> Any:
    """Agent whose first model always 429s, so every turn exercises failover."""
    primary = FakeChatModel(
        name="primary-model", error=FakeRateLimitError("429 limited", status_code=429)
    )
    backup = FakeChatModel(
        name="backup-model",
        reply="17 * 23 = 391",
        # With tools, answer the first turn with a tool call, so the run name is
        # asserted on the model call that follows a tool result too.
        tool_call={"name": "calculator", "args": {"expression": "17 * 23"}} if tools else None,
    )
    return create_agent(
        model=primary,
        tools=tools,
        middleware=[
            RateLimitFallbackMiddleware(
                [primary, backup], try_request_model_first=False, cooldown_seconds=0
            )
        ],
    )


def test_run_name_survives_tool_binding() -> None:
    """Unit pin on the wrapper, so the mechanism is covered without an agent."""
    model = FakeChatModel(name="primary-model")

    # The LangChain behaviour being worked around: RunnableBinding has no
    # bind_tools, so the call reaches the raw model and returns a fresh binding
    # with an empty config — the run name is gone.
    dropped = model.with_config(run_name="generate-response").bind_tools([])
    assert dropped.config.get("run_name") is None

    named = _NamedChatModel(bound=model, kwargs={}, config={"run_name": "generate-response"})
    assert named.bind_tools([]).config["run_name"] == "generate-response"
    assert named.bind().config["run_name"] == "generate-response"  # the tool-less path


def test_named_model_delegates_to_the_wrapped_chat_model() -> None:
    """``_identity`` reads through the wrapper; candidate names depend on it."""
    model = FakeChatModel(name="primary-model")
    named = _NamedChatModel(bound=model, kwargs={}, config={"run_name": "generate-response"})

    assert named.model_name == "primary-model"
    # A wrapper that swallowed those attributes would corrupt the candidate
    # names in RateLimitEvent and the keys cooldowns are recorded under.
    assert _identity(named)[1] == _identity(model)[1] == "primary-model"


@pytest.mark.parametrize("tools", [[], [calculator]], ids=["no-tools", "with-tools"])
def test_generation_name_is_stable_with_and_without_tools(tools: list[Any]) -> None:
    recorder = NameRecorder()

    result = _failover_agent(tools).invoke(
        {"messages": [{"role": "user", "content": "What is 17 * 23?"}]},
        config={"callbacks": [recorder]},
    )

    assert result["messages"][-1].content == "17 * 23 = 391"
    assert recorder.names  # the callback must actually have fired
    assert set(recorder.names) == {"generate-response"}


async def test_generation_name_is_stable_with_tools_asynchronously() -> None:
    """``awrap_model_call`` shares ``_request_for``; assert it, don't assume it."""
    recorder = NameRecorder()

    result = await _failover_agent([calculator]).ainvoke(
        {"messages": [{"role": "user", "content": "What is 17 * 23?"}]},
        config={"callbacks": [recorder]},
    )

    assert result["messages"][-1].content == "17 * 23 = 391"
    assert recorder.names
    assert set(recorder.names) == {"generate-response"}


def test_generation_name_none_leaves_run_names_alone() -> None:
    """Opting out must not leave the wrapper (and its name) behind."""
    recorder = NameRecorder()
    primary = FakeChatModel(name="primary-model")
    agent = create_agent(
        model=primary,
        tools=[calculator],
        middleware=[RateLimitFallbackMiddleware([primary], generation_name=None)],
    )

    agent.invoke(
        {"messages": [{"role": "user", "content": "hello"}]},
        config={"callbacks": [recorder]},
    )

    assert recorder.names == [None]
