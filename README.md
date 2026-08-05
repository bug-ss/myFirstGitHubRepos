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
                "google:gemini-flash-latest",
            ],
            try_request_model_first=False,
        )
    ],
)

agent.invoke({"messages": [{"role": "user", "content": "What is 17 * 23?"}]})
```

> Use `build_chat_model(...)` for the agent's own model rather than passing a bare `"openrouter:..."` string. LangChain's built-in string resolution routes that prefix to a separate `langchain-openrouter` package; this one reaches OpenRouter through `langchain-openai`, which you already have.

When `openai/gpt-4o-mini` returns a 429, the middleware retries the same request against `llama-3.3-70b-instruct`, then `gemini-flash-latest`. Any non-429 error propagates untouched.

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
    "google:gemini-flash-latest",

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

## Routing across several accounts

Providers meter by **account**, not by model. OpenRouter's free tier is the clearest case: once the per-minute or per-day budget is spent it refuses *every* free model on that key, so a chain of `:free` models fails over into the same wall three times. Against an account-wide limit, the only failover that helps is switching credentials.

A `ModelPool` is one model reachable through several accounts. It sits anywhere in the chain alongside ordinary entries:

```python
from ratelimit_fallback import (
    Account, ModelPool, RateLimitFallbackMiddleware, accounts_from_env,
)

RateLimitFallbackMiddleware(
    [
        ModelPool(
            "openrouter:nvidia/nemotron-nano-9b-v2:free",
            accounts=accounts_from_env("OPENROUTER_API_KEY"),
        ),
        "google:gemini-flash-latest",   # different provider, different limit
    ],
    cooldown_scope="account",
)
```

`accounts_from_env` reads a variable, its numbered variants, and comma-separated values, skipping gaps and dropping duplicates:

```bash
OPENROUTER_API_KEY=sk-or-v1-aaa
OPENROUTER_API_KEY_1=sk-or-v1-bbb
OPENROUTER_API_KEY_2=sk-or-v1-ccc
# or, equivalently
OPENROUTER_API_KEY="sk-or-v1-aaa,sk-or-v1-bbb,sk-or-v1-ccc"
```

Or build them explicitly, with per-account endpoints and parameters:

```python
Account(api_key=..., label="team-a", base_url=..., params={"timeout": 30})
```

Keys are treated as secrets: an account appears in logs, cooldowns and traces as its `label` (defaulting to the variable it came from, or `acct1`, `acct2`, ...) or as a one-way `fingerprint`, never as the key. Routes are named `provider:model#account`, so `RateLimitEvent.account` answers "which credential is limited?" without carrying one.

### Choosing between accounts

| Strategy | Behaviour |
| --- | --- |
| `round_robin` (default) | Rotate the starting account per call, so no one account is always first to hit the ceiling |
| `priority` | Always try accounts in the order given — rank by cost or tier, at the price of burning a wasted 429 on the first account every call |
| `least_recently_limited` | Prefer whichever account has gone longest without a 429; self-balancing across accounts with different quotas |

Set it per pool with `ModelPool(..., strategy="priority")`, or globally for every pool:

```bash
RATELIMIT_FALLBACK_STRATEGY=least_recently_limited
```

An explicit `strategy=` wins over the environment. The variable is read when the middleware is constructed, not at import, so a `load_dotenv()` in your entrypoint is honoured.

### `cooldown_scope`

With `cooldown_scope="account"`, a 429 cools down **every** route using that credential, not just the model that failed — which is what an account-wide limiter actually does. Leave it at the default `"route"` when limits are genuinely per-model.

## Options

| Option | Default | Behaviour |
| --- | --- | --- |
| `models` | — | Ordered failover chain (required). Strings, `ModelSpec`, `ModelPool`, or chat model instances |
| `try_request_model_first` | `True` | Try the agent's configured model before the chain; the chain acts as pure fallback. Set `False` to always start at `models[0]` |
| `max_attempts` | every candidate | Cap on model calls per agent step |
| `cooldown_seconds` | `60.0` | How long a 429'd model is deprioritised. `0` disables |
| `cooldown_scope` | `"route"` | `"account"` cools every route sharing the credential — see [above](#cooldown_scope) |
| `respect_retry_after` | `False` | Sleep for the provider's `Retry-After` hint before the next attempt |
| `max_retry_after_sleep` | `30.0` | Upper bound on any single such sleep |
| `on_rate_limit` | `None` | Callback receiving a `RateLimitEvent` on every 429 |
| `generation_name` | `"generate-response"` | Stable LangChain run name for every model call, so tracing observation names don't follow the model. `None` to opt out — see [tracing](#langfuse-tracing) |

> **Note on provisioning keys.** Pooling is for credentials you legitimately hold — separate team or project keys, purchased tiers, or genuinely different providers. Creating extra accounts with one provider specifically to evade that provider's per-account limits generally breaches their terms.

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
All models were rate limited (429): openrouter:openai/gpt-4o-mini, google_ai_studio:gemini-flash-latest
```

## Langfuse tracing

Optional observability, built on the [Langfuse LangChain integration](https://langfuse.com/integrations/frameworks/langchain):

```bash
pip install -e ".[tracing]"

export LANGFUSE_PUBLIC_KEY=pk-lf-...
export LANGFUSE_SECRET_KEY=sk-lf-...
export LANGFUSE_BASE_URL=https://cloud.langfuse.com   # or us./jp. cloud, or self-hosted
```

```python
from ratelimit_fallback import (
    RateLimitFallbackMiddleware, configure_langfuse,
    get_langfuse_handler, trace_rate_limit_event, traced_agent_run,
)

langfuse = configure_langfuse(environment="production", release="my-app@1.2.0")
handler = get_langfuse_handler()

middleware = RateLimitFallbackMiddleware(
    models=[...],
    on_rate_limit=trace_rate_limit_event,   # records each failover on the trace
)

with traced_agent_run("answer-question", input=question, session_id=sid, user_id=uid) as span:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"callbacks": [handler]},
    )
    span.update(output=result["messages"][-1].content)

langfuse.flush()   # short-lived scripts only; batched spans are lost without it
```

### What a trace looks like

A run whose primary model is rate limited produces:

```
answer-question                (agent)       input: the user question, output: the answer
├─ generate-response           (generation)  model=openai/gpt-4o-mini   level=ERROR  "429"
├─ model-rate-limited          (event)       level=WARNING  metadata: next_model, retry_after…
└─ generate-response           (generation)  model=gemini-flash-latest     → the answer
```

The failover is visible as a first-class step. Without the `on_rate_limit` hook, a trace shows one successful generation and no hint that the primary model was ever limited.

### Why the model calls aren't named after the model

By default the LangChain integration names each generation after the model that served it. Langfuse's [best practices](https://langfuse.com/docs/observability/best-practices) warn against this — evaluators, dashboards and saved filters target observations *by name*, so a name that follows the model breaks the moment you switch.

For a failover library that is the worst case: the name would change from trace to trace depending on which model happened to answer. So the middleware applies a stable LangChain run name (`generation_name`, default `"generate-response"`) to every model call. The actual model is still recorded, as the generation's `model` attribute, where cost and token accounting expect it.

The name is applied through a binding that survives `bind_tools`. A plain `model.with_config(run_name=...)` is not enough: an agent with tools calls `bind_tools` on whatever the middleware hands back, and a stock `RunnableBinding` has no `bind_tools` of its own — the call reaches the underlying chat model, which rebinds the *raw* model with an empty config and drops the name. The middleware's binding reapplies it instead, so the name holds whether or not the agent has tools.

Set `generation_name=None` to opt out.

> **Upgrade note (fixed after 0.1.0).** Before this fix, `generation_name` silently had no effect once the agent had tools, so those generations were named after the model that served them. They are now all named `generate-response`. If you built Langfuse filters, dashboards or evaluators against the model-named observations a tool-using agent produced, re-point them at `generation_name` — or set `generation_name=None` to keep the old behaviour.

### What else is handled

- **Clean trace input/output** — `traced_agent_run` sets the root observation's input to the user's question rather than the raw LangGraph state dict, which is what the tracing table and evaluators read.
- **Secret masking** — API keys (Langfuse, OpenRouter, OpenAI, Google) and email addresses are redacted from span attributes at export time via Langfuse's `mask_otel_spans` hook, so it also covers spans emitted by the LangChain instrumentation. Disable with `configure_langfuse(mask_secrets=False)`.
- **Sessions, users, tags, environment** — set once on `traced_agent_run` and propagated to every nested observation.
- **Never breaks the app** — `trace_rate_limit_event` swallows its own errors; a tracing failure must not take down an agent run.
- **No import-time client** — the Langfuse client is built when `configure_langfuse()` is called, so it cannot capture the environment before your `load_dotenv()`.

### Verifying traces are written

```bash
git clone https://github.com/bug-ss/ratelimit-fallback.git && cd ratelimit-fallback

python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[tracing]"

cp .env.example .env      # then fill in LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY
python scripts/verify_langfuse_tracing.py
```

Forces a 429 on a tool-using agent, flushes, **reads the trace back from the Langfuse API**, and audits it — including that every generation kept the stable name once tools were bound. Expected output:

```
ok    credentials present, host=https://cloud.langfuse.com
ok    authenticated against Langfuse
ok    agent run completed, primary failed over to backup (answer: '17 * 23 = 391')
ok    trace id 8a3ad9f148ee2cd70f654202fd59e81b
ok    trace read back from the API (name='answer-question')
      - AGENT        answer-question
      - GENERATION   generate-response
      - EVENT        model-rate-limited
      - GENERATION   generate-response
      - TOOL         calculator
      - GENERATION   generate-response
ok    audit passed: failover event, every generation named 'generate-response' (with tools bound), tool call recorded, session/user, trace I/O

Traces are being written. View this one:
https://cloud.langfuse.com/project/.../traces/...
```

It exits non-zero with a specific message on failure, distinguishing an unreachable host from rejected credentials. Uses fake models throughout, so **no OpenRouter or Google key is required** and no dev dependencies are needed — `.[tracing]` is enough. It tests the tracing path alone.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

The test suite uses a fake chat model and synthetic provider exceptions, so it runs offline and makes no network calls.
