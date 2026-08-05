"""Shared fakes for the middleware tests."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class FakeRateLimitError(Exception):
    """Stands in for ``openai.RateLimitError`` / ``genai.ClientError``."""

    def __init__(self, message: str = "429 Too Many Requests", **attrs: Any) -> None:
        super().__init__(message)
        for key, value in attrs.items():
            setattr(self, key, value)


class FakeResponse:
    """Minimal stand-in for an httpx response carrying headers."""

    def __init__(self, status_code: int = 429, headers: dict[str, str] | None = None) -> None:
        self.status_code = status_code
        self.headers = headers or {}


class FakeChatModel(BaseChatModel):
    """Chat model that either returns a canned reply or raises a canned error."""

    name: str = "fake"
    error: Exception | None = None
    reply: str = "ok"
    calls: int = 0
    #: ``{"name": ..., "args": {...}}``. When set, the first successful call
    #: answers with that tool call instead of text, so tests can exercise the
    #: model turn that follows a tool result.
    tool_call: dict[str, Any] | None = None

    @property
    def _llm_type(self) -> str:
        return "fake"

    @property
    def model_name(self) -> str:  # type: ignore[override]
        return self.name

    def _generate(self, messages: list[Any], stop: Any = None, **kwargs: Any) -> ChatResult:
        self.calls += 1
        if self.error is not None:
            raise self.error
        if self.tool_call is not None and self.calls == 1:
            message = AIMessage(
                content="",
                tool_calls=[{**self.tool_call, "id": "call-1", "type": "tool_call"}],
                response_metadata={"model_name": self.name},
            )
            return ChatResult(generations=[ChatGeneration(message=message)])
        message = AIMessage(content=self.reply, response_metadata={"model_name": self.name})
        return ChatResult(generations=[ChatGeneration(message=message)])

    async def _agenerate(self, messages: list[Any], stop: Any = None, **kwargs: Any) -> ChatResult:
        return self._generate(messages, stop, **kwargs)

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        # Mirrors a real provider: BaseChatModel.bind returns a binding around
        # the *raw* model with an empty config, which is what drops an outer
        # run name. A fake that returned ``self`` here would hide that, and the
        # run-name tests would pass against broken code.
        return self.bind(tools=tools, **kwargs)


def unwrap_model(model: Any) -> Any:
    """Return the underlying chat model behind the middleware's name wrapper.

    The middleware hands the handler a binding carrying ``run_name`` so tracing
    backends see a stable observation name, which means handlers receive a
    ``RunnableBinding`` rather than the chat model itself.
    """
    return getattr(model, "bound", model)


@pytest.fixture
def rate_limited() -> FakeRateLimitError:
    return FakeRateLimitError("429 rate limit exceeded", status_code=429)
