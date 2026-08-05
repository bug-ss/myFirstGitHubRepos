"""LangChain middleware that fails over between models on HTTP 429.

Routes to OpenRouter and Google AI Studio out of the box.
"""

from ratelimit_fallback.accounts import Account, accounts_from_env
from ratelimit_fallback.errors import is_rate_limit_error, retry_after_seconds
from ratelimit_fallback.middleware import (
    ModelCandidate,
    RateLimitEvent,
    RateLimitFallbackMiddleware,
)
from ratelimit_fallback.pool import (
    STRATEGY_ENV_VAR,
    AccountStrategy,
    ModelPool,
    resolve_strategy,
)
from ratelimit_fallback.providers import (
    GOOGLE_AI_STUDIO,
    OPENROUTER,
    OPENROUTER_BASE_URL,
    ModelSpec,
    build_chat_model,
    parse_model_spec,
)

__all__ = [
    "GOOGLE_AI_STUDIO",
    "OPENROUTER",
    "OPENROUTER_BASE_URL",
    "STRATEGY_ENV_VAR",
    "Account",
    "AccountStrategy",
    "ModelCandidate",
    "ModelPool",
    "ModelSpec",
    "RateLimitEvent",
    "RateLimitFallbackMiddleware",
    "accounts_from_env",
    "build_chat_model",
    "configure_langfuse",
    "get_langfuse_handler",
    "is_rate_limit_error",
    "parse_model_spec",
    "resolve_strategy",
    "retry_after_seconds",
    "trace_rate_limit_event",
    "traced_agent_run",
]

__version__ = "0.1.0"

# Tracing helpers are re-exported lazily: langfuse is an optional dependency,
# and importing it here would make the whole package require it.
_TRACING_EXPORTS = frozenset(
    {
        "configure_langfuse",
        "get_langfuse_handler",
        "trace_rate_limit_event",
        "traced_agent_run",
    }
)


def __getattr__(name: str) -> object:
    """Resolve tracing exports on first access."""
    if name in _TRACING_EXPORTS:
        from ratelimit_fallback import tracing

        return getattr(tracing, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
