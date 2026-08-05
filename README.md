# ratelimit-fallback

A LangChain agent middleware that **switches to the next model and retries when a provider returns HTTP 429**, with built-in routing to **OpenRouter** and **Google AI Studio**.

```python
from langchain.agents import create_agent
from ratelimit_fallback import RateLimitFallbackMiddleware, build_chat_model

agent = create_agent(
    model=build_chat_model("openrouter:openai/gpt-4o-mini"),
    tools=[...],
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

agent.invoke({"messages": [{"role": "user", "content": "What is 17 * 23?"}]})
```

> Use `build_chat_model(...)` for the agent's own model rather than passing a bare `"openrouter:..."` string. LangChain's built-in string resolution routes that prefix to a separate `langchain-openrouter` package; this one reaches OpenRouter through `langchain-openai`, which you already have.

When `openai/gpt-4o-mini` returns a 429, the middleware retries the same request against `llama-3.3-70b-instruct`, then `gemini-2.5-flash`. Any non-429 error propagates untouched.

## Why `wrap_model_call`, not `after_model`

The obvious place to put "handle the model's 429" is the `after_model` hook — but that hook cannot do the job. `after_model` runs on the agent state *after the model has produced a message*. A 429 raises an exception inside the model call, so no message is ever produced and `after_model` never runs.

`wrap_model_call` occupies the same position — it wraps the model call, so its post-call half is "after model" — but it also sees the exception and can invoke the handler again with a different model. That is what makes retry possible:

```python
def wrap_model_call(self, request, handler):
    for candidate in chain:
        try:
            return handler(request.override(model=candidate))  # call the model
        except Exception as exc:                               # ...and see it fail
            if not is_rate_limit_error(exc):
                raise
```

Both the sync (`wrap_model_call`) and async (`awrap_model_call`) hooks are implemented, so the middleware works with `invoke`/`stream` and `ainvoke`/`astream`.

## Install

```bash
pip install -e ".[all]"      # both providers
pip install -e ".[openrouter]"   # OpenRouter only
pip install -e ".[google]"       # Google AI Studio only
```

Requires Python 3.11+ and `langchain>=1.0` (the middleware API does not exist in LangChain 0.x).

## Configuration

| Environment variable | Used for |
| --- | --- |
| `OPENROUTER_API_KEY` | OpenRouter authentication (required for `openrouter:` models) |
| `OPENROUTER_BASE_URL` | Override the endpoint (defaults to `https://openrouter.ai/api/v1`) |
| `OPENROUTER_SITE_URL` | Optional `HTTP-Referer` attribution header |
| `OPENROUTER_APP_NAME` | Optional `X-Title` attribution header |
| `GOOGLE_API_KEY` / `GEMINI_API_KEY` | Google AI Studio authentication |

## Model specs

Entries in the chain can be written three ways:

```python
RateLimitFallbackMiddleware(models=[
    # 1. "provider:model" string — the common case
    "openrouter:anthropic/claude-sonnet-4.5",
    "google:gemini-2.5-flash",

    # 2. ModelSpec — per-model keys, endpoints and parameters
    ModelSpec(
        provider="openrouter",
        model="openai/gpt-4o-mini",
        api_key="sk-or-...",
        params={"temperature": 0.0},
        label="cheap-fallback",
    ),

    # 3. An already-constructed chat model
    ChatGoogleGenerativeAI(model="gemini-2.0-flash"),
])
```

Provider aliases: `openrouter` / `open-router` / `or`, and `google` / `gemini` / `google-ai-studio` / `google_genai` / `ai_studio`.

Only the first colon separates provider from model, so model ids containing `/` and `:` survive intact (`openrouter:openai/gpt-4o:extended`).

Specs are **built lazily** — a fallback that is never reached never needs its API key, so you can list a Google fallback in an OpenRouter-only deployment without it failing at startup.

### SDK-level retries are disabled by default

Both `ChatOpenAI` and `ChatGoogleGenerativeAI` retry 429s internally (2 and 6 attempts respectively, with backoff) before raising. That backoff is wasted on a model we already intend to abandon, so models built from a spec default to `max_retries=0`. Override per model if you want some in-place retrying before failover:

```python
ModelSpec(provider="openrouter", model="openai/gpt-4o-mini", params={"max_retries": 2})
```

## Options

| Option | Default | Behaviour |
| --- | --- | --- |
| `models` | — | Ordered failover chain (required) |
| `try_request_model_first` | `True` | Try the agent's configured model before the chain; the chain acts as pure fallback. Set `False` to always start at `models[0]` |
| `max_attempts` | every candidate | Cap on model calls per agent step |
| `cooldown_seconds` | `60.0` | How long a 429'd model is deprioritised. `0` disables |
| `respect_retry_after` | `False` | Sleep for the provider's `Retry-After` hint before the next attempt |
| `max_retry_after_sleep` | `30.0` | Upper bound on any single such sleep |
| `on_rate_limit` | `None` | Callback receiving a `RateLimitEvent` on every 429 |

### Cooldown

A model that returns 429 is put in cooldown, so later steps in the same run skip past it rather than re-hitting a limit that is known to be active. An agent that makes ten model calls therefore pays the 429 penalty once, not ten times. Cooling-down models are still tried as a last resort rather than dropped, so the chain never runs dry purely from cooldown bookkeeping — and a successful call clears the cooldown early.

If the provider sends a `Retry-After` longer than `cooldown_seconds`, that longer value is used.

### Observability

```python
def report(event: RateLimitEvent) -> None:
    print(f"{event.model_name} hit 429 -> switching to {event.next_model_name}")

RateLimitFallbackMiddleware(models=[...], on_rate_limit=report)
```

`next_model_name` is `None` on the last attempt, which means the chain is exhausted and the error is about to be raised. The middleware also logs each switch at `WARNING` on the `ratelimit_fallback.middleware` logger.

## How 429s are detected

Each provider signals rate limiting differently, and LangChain passes the underlying SDK exception straight through:

- **OpenRouter / OpenAI-compatible** — `openai.RateLimitError`, carrying `status_code == 429`
- **Google AI Studio** — `google.genai.errors.ClientError` with `code == 429` and `status == "RESOURCE_EXHAUSTED"`, or `google.api_core.exceptions.ResourceExhausted` on the legacy path

Rather than depending on every provider SDK, `is_rate_limit_error` is duck-typed: it looks for a 429 on `status_code` / `code` / `http_status` / `status` / `response.status_code`, walks the `__cause__` / `__context__` chain in case the error was wrapped, and only then falls back to matching phrases like "rate limit" and "resource exhausted" in the message. A structured non-429 status (say a 400 whose text happens to mention rate limits) wins over message matching, so unrelated errors are never swallowed as 429s.

## When the whole chain is exhausted

The last 429 is re-raised with a note listing every model that was tried:

```
openai.RateLimitError: Error code: 429 - rate limit exceeded
All models were rate limited (429): openrouter:openai/gpt-4o-mini, google_ai_studio:gemini-2.5-flash
```

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

The test suite uses a fake chat model and synthetic provider exceptions, so it runs offline and makes no network calls.
