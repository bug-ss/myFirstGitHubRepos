"""Tests for provider parsing and chat model construction."""

from __future__ import annotations

import pytest

from ratelimit_fallback.providers import (
    GOOGLE_AI_STUDIO,
    OPENROUTER,
    OPENROUTER_BASE_URL,
    ModelSpec,
    build_chat_model,
    parse_model_spec,
)


@pytest.mark.parametrize(
    ("spec", "provider", "model"),
    [
        ("openrouter:openai/gpt-4o-mini", OPENROUTER, "openai/gpt-4o-mini"),
        ("OpenRouter:anthropic/claude-sonnet-4.5", OPENROUTER, "anthropic/claude-sonnet-4.5"),
        ("google:gemini-2.5-flash", GOOGLE_AI_STUDIO, "gemini-2.5-flash"),
        ("gemini:gemini-2.5-pro", GOOGLE_AI_STUDIO, "gemini-2.5-pro"),
        ("google-ai-studio:gemini-2.0-flash", GOOGLE_AI_STUDIO, "gemini-2.0-flash"),
    ],
)
def test_parse_model_spec(spec: str, provider: str, model: str) -> None:
    parsed = parse_model_spec(spec)
    assert parsed.provider == provider
    assert parsed.model == model


def test_parse_keeps_colons_in_model_name() -> None:
    assert parse_model_spec("openrouter:openai/gpt-4o:extended").model == "openai/gpt-4o:extended"


def test_parse_requires_provider_prefix() -> None:
    with pytest.raises(ValueError, match="missing a provider prefix"):
        parse_model_spec("gpt-4o-mini")


def test_parse_rejects_unknown_provider() -> None:
    with pytest.raises(ValueError, match="Unsupported provider"):
        parse_model_spec("bedrock:anthropic.claude-v2")


def test_display_name_defaults_to_provider_and_model() -> None:
    parsed = parse_model_spec("google:gemini-2.5-flash")
    assert parsed.display_name == "google_ai_studio:gemini-2.5-flash"
    assert ModelSpec(provider="openrouter", model="x", label="cheap").display_name == "cheap"


def test_build_openrouter_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    model = build_chat_model(parse_model_spec("openrouter:openai/gpt-4o-mini"))

    assert model.model_name == "openai/gpt-4o-mini"
    assert str(model.openai_api_base) == OPENROUTER_BASE_URL
    assert model.openai_api_key.get_secret_value() == "sk-or-test"
    # SDK-level retries are off so failover happens immediately.
    assert model.max_retries == 0


def test_openrouter_attribution_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("OPENROUTER_SITE_URL", "https://example.com")
    monkeypatch.setenv("OPENROUTER_APP_NAME", "demo")
    model = build_chat_model(parse_model_spec("openrouter:openai/gpt-4o-mini"))

    assert model.default_headers == {"HTTP-Referer": "https://example.com", "X-Title": "demo"}


def test_build_google_ai_studio_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "gk-test")
    model = build_chat_model(parse_model_spec("google:gemini-2.5-flash"))

    assert model.model == "gemini-2.5-flash"
    assert model.max_retries == 0


def test_google_falls_back_to_gemini_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "gk-test")
    assert build_chat_model(parse_model_spec("google:gemini-2.5-flash")) is not None


def test_spec_params_are_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    spec = ModelSpec(
        provider="openrouter",
        model="openai/gpt-4o-mini",
        params={"temperature": 0.0, "max_retries": 3},
    )
    model = build_chat_model(spec)

    assert model.temperature == 0.0
    assert model.max_retries == 3  # explicit override wins over the 0 default


def test_missing_api_key_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="No API key found for openrouter"):
        build_chat_model(parse_model_spec("openrouter:openai/gpt-4o-mini"))


def test_build_chat_model_accepts_a_plain_string(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    assert build_chat_model("openrouter:openai/gpt-4o-mini").model_name == "openai/gpt-4o-mini"
