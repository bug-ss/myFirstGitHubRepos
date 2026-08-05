"""Langfuse tracing for agents using :mod:`ratelimit_fallback`.

Wires the LangChain integration (``langfuse.langchain.CallbackHandler``) into an
agent run and adds the one thing the integration cannot know about on its own:
**which model actually served the request, and how many 429 failovers it took to
get there.** Without that, a trace shows a successful generation and gives no
hint that the primary model was rate limited.

Everything here is optional. The package's core has no Langfuse dependency;
install it with ``pip install 'ratelimit-fallback[tracing]'``.

Note:
    No Langfuse client is created at import time. The SDK reads credentials
    when the client is first constructed, so building one at import would
    capture the environment *before* a ``load_dotenv()`` call in the
    application's entrypoint and silently authenticate with nothing.
    :func:`configure_langfuse` defers that to call time.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from langfuse import Langfuse
    from langfuse.langchain import CallbackHandler

    from ratelimit_fallback.middleware import RateLimitEvent

__all__ = [
    "configure_langfuse",
    "get_langfuse_handler",
    "trace_rate_limit_event",
    "traced_agent_run",
]

_IMPORT_HINT = (
    "Langfuse tracing requires the langfuse SDK. "
    "Install it with: pip install 'ratelimit-fallback[tracing]'"
)

# Redacted before spans leave the process. Provider keys are the realistic leak
# here: they travel in model settings and show up in some SDK error payloads.
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(sk|pk)-lf-[A-Za-z0-9._-]+"),  # Langfuse
    re.compile(r"\bsk-or-v1-[A-Za-z0-9._-]+"),  # OpenRouter
    re.compile(r"\bsk-proj-[A-Za-z0-9._-]+"),  # OpenAI project keys
    re.compile(r"\bsk-[A-Za-z0-9]{20,}"),  # generic OpenAI-style
    re.compile(r"\bAIza[A-Za-z0-9_-]{20,}"),  # Google API keys
    re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"),  # email addresses
)

_REDACTED = "[REDACTED]"


def _redact(text: str) -> str:
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(_REDACTED, text)
    return text


def _mask_otel_spans(*, params: Any) -> Any:
    """Strip credentials from span attributes at export time.

    Runs on raw OpenTelemetry attributes, so it also covers spans emitted by
    the LangChain instrumentation rather than only ones this package creates.
    """
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch

    patches = {}
    for identifier, span in params.spans.items():
        replacements = {}
        for key, value in span.attributes.items():
            if isinstance(value, str):
                masked = _redact(value)
                if masked != value:
                    replacements[key] = masked
        if replacements:
            patches[identifier] = OtelSpanPatch(set_attributes=replacements)

    return MaskOtelSpansResult(span_patches=patches)


def configure_langfuse(
    *,
    environment: str | None = None,
    release: str | None = None,
    mask_secrets: bool = True,
    **client_kwargs: Any,
) -> Langfuse:
    """Create and return the process-wide Langfuse client.

    Credentials come from ``LANGFUSE_PUBLIC_KEY``, ``LANGFUSE_SECRET_KEY`` and
    ``LANGFUSE_BASE_URL`` (or ``LANGFUSE_HOST``) unless passed explicitly as
    keyword arguments. Call this once at startup, *after* loading your
    environment.

    Args:
        environment: Langfuse environment (``production``, ``staging``,
            ``development``). Keeps test traces out of production dashboards.
        release: Application version attached to every trace, so a regression
            can be tied to a deploy.
        mask_secrets: Redact API keys and email addresses from span attributes
            before export. Leave enabled unless you have your own masking.
        **client_kwargs: Passed through to ``Langfuse(...)``, e.g.
            ``public_key``, ``secret_key``, ``base_url``, ``sample_rate``,
            ``tracing_enabled``.

    Returns:
        The configured Langfuse client.

    Raises:
        ImportError: If the langfuse SDK is not installed.
    """
    try:
        from langfuse import Langfuse
    except ImportError as exc:  # pragma: no cover - depends on install extras
        raise ImportError(_IMPORT_HINT) from exc

    if mask_secrets:
        client_kwargs.setdefault("mask_otel_spans", _mask_otel_spans)
    if environment is not None:
        client_kwargs["environment"] = environment
    if release is not None:
        client_kwargs["release"] = release

    return Langfuse(**client_kwargs)


def get_langfuse_handler() -> CallbackHandler:
    """Return a LangChain callback handler that reports to Langfuse.

    Pass it to the agent as ``config={"callbacks": [handler]}``. The handler
    captures model names, token usage, tool calls and nesting automatically.

    Returns:
        A Langfuse ``CallbackHandler``.

    Raises:
        ImportError: If the langfuse SDK is not installed.
    """
    try:
        from langfuse.langchain import CallbackHandler
    except ImportError as exc:  # pragma: no cover - depends on install extras
        raise ImportError(_IMPORT_HINT) from exc

    return CallbackHandler()


def trace_rate_limit_event(event: RateLimitEvent) -> None:
    """Record a 429 failover on the active trace.

    Use as the middleware's ``on_rate_limit`` callback:

    ```python
    RateLimitFallbackMiddleware(models=[...], on_rate_limit=trace_rate_limit_event)
    ```

    Emits an ``event`` observation named ``model-rate-limited``. The name is
    deliberately static and the model names live in metadata — dynamic values
    in observation names would break filters and dashboards that target them.

    Silently does nothing if the SDK is missing or no trace is active, so
    tracing never takes down an agent run.

    Args:
        event: The failover event supplied by the middleware.
    """
    try:
        from langfuse import get_client
    except ImportError:  # pragma: no cover - depends on install extras
        return

    try:
        client = get_client()
        client.create_event(
            name="model-rate-limited",
            level="WARNING",
            status_message=f"{event.model_name} returned HTTP 429",
            metadata={
                "rate_limited_model": event.model_name,
                "next_model": event.next_model_name,
                "attempt": event.attempt,
                "retry_after_seconds": event.retry_after,
                "chain_exhausted": event.next_model_name is None,
                "error_type": type(event.error).__name__,
                # Account labels, never keys — so a trace can answer "which
                # credential is limited?" without carrying a secret.
                "rate_limited_account": event.account,
                "next_account": event.next_account,
            },
        )
    except Exception:  # pragma: no cover - observability must never break the app
        pass


@contextmanager
def traced_agent_run(
    name: str = "agent-run",
    *,
    input: Any = None,
    user_id: str | None = None,
    session_id: str | None = None,
    tags: Sequence[str] | None = None,
    metadata: Mapping[str, Any] | None = None,
    version: str | None = None,
) -> Iterator[Any]:
    """Wrap one agent run in a root observation with clean trace input/output.

    Without a wrapper the LangChain handler's own root observation supplies the
    trace input/output, which for a LangGraph agent is the raw state dict — a
    JSON blob in the tracing table. This sets the root observation's input to
    what a reviewer needs at a glance, and yields the span so you can set the
    output once the run finishes:

    ```python
    with traced_agent_run("answer-question", input=question, session_id=sid) as span:
        result = agent.invoke(payload, config={"callbacks": [handler]})
        span.update(output=result["messages"][-1].content)
    ```

    The root is typed ``agent`` so it renders as an agent node in the Agent
    Graph rather than an untyped span.

    Args:
        name: Root observation name. Keep it stable and verb-first
            (``answer-question``, not ``run-42``) — evaluators, dashboards and
            saved filters target it by name.
        input: Trace input. Pass the user-facing request, not the full
            argument payload.
        user_id: End user this run belongs to, for per-user cost and quality.
        session_id: Groups multi-turn conversations into one session.
        tags: Business dimensions to filter and break down metrics by.
        metadata: Extra context that doesn't belong in name or input/output.
        version: Application version for this run.

    Yields:
        The root observation, for setting ``output`` and extra metadata.

    Raises:
        ImportError: If the langfuse SDK is not installed.
    """
    try:
        from langfuse import get_client, propagate_attributes
    except ImportError as exc:  # pragma: no cover - depends on install extras
        raise ImportError(_IMPORT_HINT) from exc

    client = get_client()
    # propagate_attributes pushes these onto every nested observation,
    # including the ones LangChain's callback handler creates.
    with (
        client.start_as_current_observation(
            as_type="agent", name=name, input=input, metadata=metadata, version=version
        ) as span,
        propagate_attributes(
            user_id=user_id,
            session_id=session_id,
            tags=list(tags) if tags else None,
            trace_name=name,
        ),
    ):
        yield span
