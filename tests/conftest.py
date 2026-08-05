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
        message = AIMessage(content=self.reply, response_metadata={"model_name": self.name})
        return ChatResult(generations=[ChatGeneration(message=message)])

    async def _agenerate(self, messages: list[Any], stop: Any = None, **kwargs: Any) -> ChatResult:
        return self._generate(messages, stop, **kwargs)


def unwrap_model(model: Any) -> Any:
    """Return the underlying chat model behind a ``with_config`` wrapper.

    The middleware applies ``.with_config(run_name=...)`` so tracing backends
    see a stable observation name, which means handlers receive a
    ``RunnableBinding`` rather than the chat model itself.
    """
    return getattr(model, "bound", model)


@pytest.fixture
def rate_limited() -> FakeRateLimitError:
    return FakeRateLimitError("429 rate limit exceeded", status_code=429)
