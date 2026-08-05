"""LangChain middleware that fails over between models on HTTP 429.

Routes to OpenRouter and Google AI Studio out of the box.
"""

from ratelimit_fallback.errors import is_rate_limit_error, retry_after_seconds
from ratelimit_fallback.middleware import (
    ModelCandidate,
    RateLimitEvent,
    RateLimitFallbackMiddleware,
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
    "ModelCandidate",
    "ModelSpec",
    "RateLimitEvent",
    "RateLimitFallbackMiddleware",
    "build_chat_model",
    "is_rate_limit_error",
    "parse_model_spec",
    "retry_after_seconds",
]

__version__ = "0.1.0"
