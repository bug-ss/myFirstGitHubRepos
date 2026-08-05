"""Middleware that fails over to the next model when a provider returns 429."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse

from ratelimit_fallback.errors import is_rate_limit_error, retry_after_seconds
from ratelimit_fallback.providers import ModelSpec, build_chat_model, parse_model_spec

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

__all__ = ["ModelCandidate", "RateLimitEvent", "RateLimitFallbackMiddleware"]

logger = logging.getLogger(__name__)

#: Anything accepted as an entry in the failover chain. Quoted so the forward
#: reference to the type-checking-only BaseChatModel import stays lazy.
ModelLike: TypeAlias = "str | ModelSpec | BaseChatModel"


@dataclass(frozen=True)
class RateLimitEvent:
    """Details of a single rate-limited attempt, passed to ``on_rate_limit``.

    Attributes:
        model_name: Display name of the model that returned 429.
        next_model_name: Display name of the model about to be tried, or
            ``None`` when the chain is exhausted and the error will be raised.
        attempt: 1-based index of the attempt that failed.
        error: The exception raised by the provider.
        retry_after: Seconds the provider asked us to wait, when it said.
    """

    model_name: str
    next_model_name: str | None
    attempt: int
    error: BaseException
    retry_after: float | None


@dataclass
class ModelCandidate:
    """One resolved position in the failover chain."""

    name: str
    spec: ModelSpec | None
    model: BaseChatModel | None

    def resolve(self) -> BaseChatModel:
        """Build the chat model on first use and cache it."""
        if self.model is None:
            if self.spec is None:  # pragma: no cover - guarded at construction
                msg = f"Candidate {self.name!r} has neither a spec nor a model"
                raise ValueError(msg)
            self.model = build_chat_model(self.spec)
        return self.model


def _identity(model: BaseChatModel) -> tuple[str, str]:
    """Stable key for de-duplicating the agent's model against chain entries."""
    name = getattr(model, "model_name", None) or getattr(model, "model", None)
    return type(model).__name__, str(name)


def _to_candidate(entry: ModelLike) -> ModelCandidate:
    if isinstance(entry, str):
        spec = parse_model_spec(entry)
        return ModelCandidate(name=spec.display_name, spec=spec, model=None)
    if isinstance(entry, ModelSpec):
        return ModelCandidate(name=entry.display_name, spec=entry, model=None)
    if hasattr(entry, "invoke"):
        return ModelCandidate(name=":".join(_identity(entry)), spec=None, model=entry)
    msg = (
        f"Cannot use {entry!r} as a model. Pass a 'provider:model' string, "
        f"a ModelSpec, or a BaseChatModel instance."
    )
    raise TypeError(msg)


class RateLimitFallbackMiddleware(AgentMiddleware):
    """Switch models and retry when the provider responds with HTTP 429.

    Wraps every model call the agent makes. If the call raises a rate-limit
    error, the next model in the chain is substituted and the call is retried;
    any other error propagates untouched. When the whole chain is rate limited,
    the last 429 is re-raised.

    A model that returns 429 is put in cooldown for ``cooldown_seconds``, so
    later steps in the same run skip straight past it instead of re-hitting a
    limit that is known to be active. Cooling-down models are still tried as a
    last resort rather than being dropped, so the chain never runs dry purely
    because of cooldown bookkeeping.

    Note:
        This is a ``wrap_model_call`` middleware, not an ``after_model`` one. A
        429 raises before the model produces a message, so the ``after_model``
        hook never runs for a rate-limited call and cannot retry it.
        ``wrap_model_call`` occupies the same position around the model call
        and can both observe the failure and call the model again.

    Args:
        models: Ordered failover chain. Entries may be ``"provider:model"``
            strings (``"openrouter:openai/gpt-4o-mini"``,
            ``"google:gemini-2.5-flash"``), :class:`ModelSpec` instances for
            per-model keys and parameters, or ready-made chat model instances.
        try_request_model_first: When ``True`` (default), the model configured
            on the agent is attempted before the chain, and the chain acts as
            pure fallback. Set to ``False`` to always start at ``models[0]``.
        max_attempts: Cap on model calls per agent step. Defaults to trying
            every candidate once.
        cooldown_seconds: How long a rate-limited model is deprioritised.
            Set to ``0`` to disable cooldown.
        respect_retry_after: When ``True``, sleep for the provider's
            ``Retry-After`` hint before the next attempt, capped by
            ``max_retry_after_sleep``. Off by default: switching models is
            usually faster than waiting.
        max_retry_after_sleep: Upper bound, in seconds, on any single sleep
            taken because of ``respect_retry_after``.
        on_rate_limit: Callback invoked with a :class:`RateLimitEvent` on each
            429, for metrics or custom logging.
        generation_name: LangChain run name applied to every model call, so
            tracing backends give the call a stable observation name instead of
            naming it after whichever model served it. Failover would otherwise
            change that name from trace to trace and break dashboards and
            evaluators that target it. Set to ``None`` to leave run names alone.

    Raises:
        ValueError: If ``models`` is empty or ``max_attempts`` is below 1.

    Example:
        ```python
        from langchain.agents import create_agent
        from ratelimit_fallback import RateLimitFallbackMiddleware

        agent = create_agent(
            model="openrouter:openai/gpt-4o-mini",
            tools=[search],
            middleware=[
                RateLimitFallbackMiddleware(
                    models=[
                        "openrouter:openai/gpt-4o-mini",
                        "openrouter:meta-llama/llama-3.3-70b-instruct",
                        "google:gemini-2.5-flash",
                    ],
                    try_request_model_first=False,
                )
            ],
        )
        agent.invoke({"messages": [{"role": "user", "content": "hi"}]})
        ```
    """

    def __init__(
        self,
        models: Sequence[ModelLike],
        *,
        try_request_model_first: bool = True,
        max_attempts: int | None = None,
        cooldown_seconds: float = 60.0,
        respect_retry_after: bool = False,
        max_retry_after_sleep: float = 30.0,
        on_rate_limit: Callable[[RateLimitEvent], None] | None = None,
        generation_name: str | None = "generate-response",
    ) -> None:
        super().__init__()
        if not models:
            msg = "models must contain at least one model to fail over to"
            raise ValueError(msg)
        if max_attempts is not None and max_attempts < 1:
            msg = "max_attempts must be at least 1"
            raise ValueError(msg)

        self.candidates = [_to_candidate(entry) for entry in models]
        self.try_request_model_first = try_request_model_first
        self.max_attempts = max_attempts
        self.cooldown_seconds = max(0.0, cooldown_seconds)
        self.respect_retry_after = respect_retry_after
        self.max_retry_after_sleep = max(0.0, max_retry_after_sleep)
        self.on_rate_limit = on_rate_limit
        self.generation_name = generation_name

        self._lock = threading.Lock()
        self._cooldowns: dict[str, float] = {}

    # -- cooldown bookkeeping ------------------------------------------------

    def _is_cooling_down(self, name: str) -> bool:
        with self._lock:
            expiry = self._cooldowns.get(name)
            if expiry is None:
                return False
            if expiry <= time.monotonic():
                del self._cooldowns[name]
                return False
            return True

    def _start_cooldown(self, name: str, retry_after: float | None) -> None:
        if self.cooldown_seconds <= 0 and not retry_after:
            return
        duration = max(self.cooldown_seconds, retry_after or 0.0)
        with self._lock:
            self._cooldowns[name] = time.monotonic() + duration

    def _clear_cooldown(self, name: str) -> None:
        with self._lock:
            self._cooldowns.pop(name, None)

    # -- candidate ordering --------------------------------------------------

    def _ordered_candidates(self, request: ModelRequest) -> list[ModelCandidate]:
        """Build this call's attempt order: agent model, chain, cooled-down last."""
        candidates: list[ModelCandidate] = []
        seen: set[tuple[str, str]] = set()

        if self.try_request_model_first and request.model is not None:
            agent_model = ModelCandidate(
                name=":".join(_identity(request.model)), spec=None, model=request.model
            )
            candidates.append(agent_model)
            seen.add(_identity(request.model))

        for candidate in self.candidates:
            # Only already-built models can be compared by identity; specs are
            # left lazy so an unused fallback never needs credentials.
            if candidate.model is not None:
                key = _identity(candidate.model)
                if key in seen:
                    continue
                seen.add(key)
            candidates.append(candidate)

        # Evaluate cooldown once per candidate so an expiry landing mid-sort
        # cannot drop a candidate out of both buckets.
        ready: list[ModelCandidate] = []
        cooling: list[ModelCandidate] = []
        for candidate in candidates:
            (cooling if self._is_cooling_down(candidate.name) else ready).append(candidate)
        ordered = ready + cooling

        limit = self.max_attempts or len(ordered)
        return ordered[:limit]

    def _handle_rate_limit(
        self,
        candidate: ModelCandidate,
        remaining: list[ModelCandidate],
        attempt: int,
        exc: BaseException,
    ) -> float:
        """Record the 429, notify observers, and return how long to sleep."""
        retry_after = retry_after_seconds(exc)
        self._start_cooldown(candidate.name, retry_after)

        next_name = remaining[0].name if remaining else None
        if next_name is None:
            logger.warning(
                "Model %r is rate limited (attempt %d) and no fallback models remain.",
                candidate.name,
                attempt,
            )
        else:
            logger.warning(
                "Model %r is rate limited (attempt %d); switching to %r.",
                candidate.name,
                attempt,
                next_name,
            )

        if self.on_rate_limit is not None:
            self.on_rate_limit(
                RateLimitEvent(
                    model_name=candidate.name,
                    next_model_name=next_name,
                    attempt=attempt,
                    error=exc,
                    retry_after=retry_after,
                )
            )

        if not self.respect_retry_after or retry_after is None or next_name is None:
            return 0.0
        return min(retry_after, self.max_retry_after_sleep)

    def _request_for(self, request: ModelRequest, candidate: ModelCandidate) -> ModelRequest:
        model = candidate.resolve()
        if self.generation_name is not None:
            # Without this, the tracing/callback layer names each model call
            # after the model that served it, so observation names change
            # whenever failover kicks in. Dashboards, evaluators and saved
            # filters key on those names, so they must stay stable; the model
            # is recorded as its own attribute either way.
            return request.override(model=model.with_config(run_name=self.generation_name))
        if model is request.model:
            return request
        return request.override(model=model)

    # -- hooks ---------------------------------------------------------------

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """Run the model call, switching models on each 429 until one succeeds."""
        queue = self._ordered_candidates(request)
        last_error: BaseException | None = None

        for attempt, candidate in enumerate(queue, start=1):
            remaining = queue[attempt:]
            try:
                response = handler(self._request_for(request, candidate))
            except Exception as exc:
                if not is_rate_limit_error(exc):
                    raise
                last_error = exc
                if sleep_for := self._handle_rate_limit(candidate, remaining, attempt, exc):
                    time.sleep(sleep_for)
                continue
            self._clear_cooldown(candidate.name)
            return response

        raise _exhausted(queue, last_error)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        """Async counterpart to :meth:`wrap_model_call`."""
        queue = self._ordered_candidates(request)
        last_error: BaseException | None = None

        for attempt, candidate in enumerate(queue, start=1):
            remaining = queue[attempt:]
            try:
                response = await handler(self._request_for(request, candidate))
            except Exception as exc:
                if not is_rate_limit_error(exc):
                    raise
                last_error = exc
                if sleep_for := self._handle_rate_limit(candidate, remaining, attempt, exc):
                    await asyncio.sleep(sleep_for)
                continue
            self._clear_cooldown(candidate.name)
            return response

        raise _exhausted(queue, last_error)


def _exhausted(queue: Iterable[ModelCandidate], last_error: BaseException | None) -> BaseException:
    """Return the error to raise once every candidate has been rate limited."""
    names = [candidate.name for candidate in queue]
    if last_error is None:  # pragma: no cover - queue is never empty
        return RuntimeError("RateLimitFallbackMiddleware had no models to call")
    note = f"All models were rate limited (429): {', '.join(names)}"
    add_note: Callable[[str], None] | None = getattr(last_error, "add_note", None)
    if add_note is not None:  # Python 3.11+
        add_note(note)
    else:  # pragma: no cover - Python 3.10 and below
        logger.error(note)
    return last_error
