"""Routing of ``"provider:model"`` strings to OpenRouter / Google AI Studio.

OpenRouter speaks the OpenAI wire protocol, so it is reached with
``ChatOpenAI`` pointed at ``https://openrouter.ai/api/v1``. Google AI Studio
(the ``generativelanguage.googleapis.com`` API, keyed by a plain API key rather
than by Vertex AI credentials) is reached with ``ChatGoogleGenerativeAI``.

Both provider SDKs retry 429s internally by default. That is exactly the wrong
behaviour here — it burns seconds of backoff on a model we already intend to
abandon — so models built by this module default to ``max_retries=0`` and leave
the retrying to :class:`~ratelimit_fallback.middleware.RateLimitFallbackMiddleware`.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

__all__ = [
    "GOOGLE_AI_STUDIO",
    "OPENROUTER",
    "OPENROUTER_BASE_URL",
    "ModelSpec",
    "build_chat_model",
    "parse_model_spec",
]

OPENROUTER = "openrouter"
GOOGLE_AI_STUDIO = "google_ai_studio"

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

#: Accepted spellings of each provider, normalised to the canonical name.
PROVIDER_ALIASES: Mapping[str, str] = {
    "openrouter": OPENROUTER,
    "open_router": OPENROUTER,
    "open-router": OPENROUTER,
    "or": OPENROUTER,
    "google": GOOGLE_AI_STUDIO,
    "google_ai_studio": GOOGLE_AI_STUDIO,
    "google-ai-studio": GOOGLE_AI_STUDIO,
    "googleaistudio": GOOGLE_AI_STUDIO,
    "ai_studio": GOOGLE_AI_STUDIO,
    "aistudio": GOOGLE_AI_STUDIO,
    "google_genai": GOOGLE_AI_STUDIO,
    "gemini": GOOGLE_AI_STUDIO,
}


@dataclass(frozen=True)
class ModelSpec:
    """A single entry in a failover chain.

    Attributes:
        provider: Canonical provider name (``"openrouter"`` or
            ``"google_ai_studio"``).
        model: Provider-side model identifier, e.g.
            ``"anthropic/claude-sonnet-4.5"`` or ``"gemini-flash-latest"``.
        api_key: Explicit API key. Falls back to the provider's environment
            variable when omitted.
        base_url: Override for the provider endpoint. OpenRouter only.
        params: Extra keyword arguments forwarded to the chat model
            constructor, e.g. ``{"temperature": 0, "max_retries": 2}``.
        label: Human-readable name used in logs and callbacks. Defaults to
            ``"provider:model"``.
    """

    provider: str
    model: str
    api_key: str | None = None
    base_url: str | None = None
    params: Mapping[str, Any] = field(default_factory=dict)
    label: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "provider", normalize_provider(self.provider))
        if not self.model:
            msg = "ModelSpec.model must be a non-empty model identifier"
            raise ValueError(msg)

    @property
    def display_name(self) -> str:
        """Name used in log messages and switch callbacks."""
        return self.label or f"{self.provider}:{self.model}"


def normalize_provider(provider: str) -> str:
    """Resolve a provider alias to its canonical name.

    Args:
        provider: Provider name or alias, case-insensitive.

    Returns:
        Either ``"openrouter"`` or ``"google_ai_studio"``.

    Raises:
        ValueError: If the provider is not one of the supported routes.
    """
    key = provider.strip().lower().replace(" ", "")
    try:
        return PROVIDER_ALIASES[key]
    except KeyError:
        supported = ", ".join(sorted(set(PROVIDER_ALIASES.values())))
        msg = f"Unsupported provider {provider!r}. Supported providers: {supported}."
        raise ValueError(msg) from None


def parse_model_spec(spec: str) -> ModelSpec:
    """Parse a ``"provider:model"`` string into a :class:`ModelSpec`.

    Args:
        spec: For example ``"openrouter:openai/gpt-4o-mini"`` or
            ``"google:gemini-flash-latest"``. Only the first colon is a separator,
            so model identifiers containing ``/`` or ``:`` are preserved.

    Returns:
        The parsed spec.

    Raises:
        ValueError: If the string has no provider prefix, or names an
            unsupported provider.
    """
    provider, separator, model = spec.partition(":")
    if not separator:
        msg = (
            f"Model spec {spec!r} is missing a provider prefix. "
            f"Use 'openrouter:<model>' or 'google:<model>'."
        )
        raise ValueError(msg)
    return ModelSpec(provider=provider, model=model.strip())


def _require(value: str | None, *env_vars: str, provider: str) -> str:
    if value:
        return value
    for env_var in env_vars:
        from_env = os.environ.get(env_var)
        if from_env:
            return from_env
    joined = " or ".join(env_vars)
    msg = f"No API key found for {provider}. Set {joined}, or pass api_key on the ModelSpec."
    raise ValueError(msg)


def _build_openrouter(spec: ModelSpec) -> BaseChatModel:
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:  # pragma: no cover - depends on install extras
        msg = (
            "OpenRouter routing requires langchain-openai. "
            "Install it with: pip install langchain-openai"
        )
        raise ImportError(msg) from exc

    params: dict[str, Any] = dict(spec.params)
    # Attribution headers are optional; OpenRouter uses them for its rankings.
    headers = dict(params.pop("default_headers", None) or {})
    if site_url := os.environ.get("OPENROUTER_SITE_URL"):
        headers.setdefault("HTTP-Referer", site_url)
    if app_name := os.environ.get("OPENROUTER_APP_NAME"):
        headers.setdefault("X-Title", app_name)

    return ChatOpenAI(
        model=spec.model,
        api_key=_require(spec.api_key, "OPENROUTER_API_KEY", provider=OPENROUTER),
        base_url=spec.base_url or os.environ.get("OPENROUTER_BASE_URL") or OPENROUTER_BASE_URL,
        default_headers=headers or None,
        # Fail over instead of letting the OpenAI SDK sit in its own backoff.
        max_retries=params.pop("max_retries", 0),
        **params,
    )


def _build_google_ai_studio(spec: ModelSpec) -> BaseChatModel:
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as exc:  # pragma: no cover - depends on install extras
        msg = (
            "Google AI Studio routing requires langchain-google-genai. "
            "Install it with: pip install langchain-google-genai"
        )
        raise ImportError(msg) from exc

    params: dict[str, Any] = dict(spec.params)
    if spec.base_url:
        params.setdefault("client_options", {"api_endpoint": spec.base_url})

    return ChatGoogleGenerativeAI(
        model=spec.model,
        google_api_key=_require(
            spec.api_key, "GOOGLE_API_KEY", "GEMINI_API_KEY", provider=GOOGLE_AI_STUDIO
        ),
        max_retries=params.pop("max_retries", 0),
        **params,
    )


_BUILDERS = {
    OPENROUTER: _build_openrouter,
    GOOGLE_AI_STUDIO: _build_google_ai_studio,
}


def build_chat_model(spec: ModelSpec | str) -> BaseChatModel:
    """Instantiate the chat model described by ``spec``.

    Useful on its own for building the agent's own model, since LangChain's
    ``init_chat_model`` needs the extra ``langchain-openrouter`` package to
    resolve an ``"openrouter:..."`` string, while this routes OpenRouter
    through ``langchain-openai`` directly:

    ```python
    agent = create_agent(model=build_chat_model("openrouter:openai/gpt-4o-mini"), ...)
    ```

    Args:
        spec: A :class:`ModelSpec`, or a ``"provider:model"`` string to parse.

    Returns:
        A configured chat model routed to the spec's provider.

    Raises:
        ImportError: If the provider's LangChain integration package is not
            installed.
        ValueError: If the spec is malformed, or no API key is available for
            the provider.
    """
    if isinstance(spec, str):
        spec = parse_model_spec(spec)
    return _BUILDERS[spec.provider](spec)
