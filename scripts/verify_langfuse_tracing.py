"""End-to-end check that traces actually reach Langfuse.

Runs an agent turn with a forced HTTP 429 failover, sends the trace, then
**reads it back from the Langfuse API** and audits what arrived.

Self-contained on purpose: the fake models below mean no OpenRouter/OpenAI/
Google key is needed and no test dependencies are required, so this verifies
the tracing path and nothing else.

    pip install -e ".[tracing]"

    export LANGFUSE_PUBLIC_KEY=pk-lf-...
    export LANGFUSE_SECRET_KEY=sk-lf-...
    export LANGFUSE_BASE_URL=https://cloud.langfuse.com   # or us./jp. cloud, or self-hosted

    python scripts/verify_langfuse_tracing.py

Exits 0 only if the trace was stored and passes every audit check.
"""

from __future__ import annotations

import os
import sys
import time
import uuid
from typing import Any

try:
    from dotenv import load_dotenv

    load_dotenv()  # so a .env file works too
except ImportError:
    pass

REQUIRED = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
DEFAULT_HOST = "https://cloud.langfuse.com"


def _fail(message: str) -> None:
    print(f"FAIL  {message}")
    sys.exit(1)


# --- fakes: stand in for a rate-limited provider and a healthy fallback -------


class FakeRateLimitError(Exception):
    """Shaped like ``openai.RateLimitError`` — a 429 with a Retry-After."""

    def __init__(self) -> None:
        super().__init__("429 rate limit exceeded")
        self.response = type("R", (), {"status_code": 429, "headers": {"retry-after": "5"}})()


def _build_fakes() -> tuple[Any, Any]:
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class FakeChatModel(BaseChatModel):
        name: str = "fake"
        error: Exception | None = None
        reply: str = "ok"

        @property
        def _llm_type(self) -> str:
            return "fake"

        @property
        def model_name(self) -> str:  # type: ignore[override]
            return self.name

        def _generate(self, messages: list[Any], stop: Any = None, **kwargs: Any) -> ChatResult:
            if self.error is not None:
                raise self.error
            message = AIMessage(content=self.reply, response_metadata={"model_name": self.name})
            return ChatResult(generations=[ChatGeneration(message=message)])

        async def _agenerate(
            self, messages: list[Any], stop: Any = None, **kwargs: Any
        ) -> ChatResult:
            return self._generate(messages, stop, **kwargs)

    primary = FakeChatModel(name="verify-primary", error=FakeRateLimitError())
    backup = FakeChatModel(name="verify-backup", reply="17 * 23 = 391")
    return primary, backup


# --- checks ------------------------------------------------------------------


def _check_environment() -> None:
    missing = [name for name in REQUIRED if not os.environ.get(name)]
    if missing:
        _fail(
            f"missing environment variable(s): {', '.join(missing)}.\n"
            "      Find them in your Langfuse project under Settings > API Keys."
        )
    if not (os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST")):
        os.environ["LANGFUSE_BASE_URL"] = DEFAULT_HOST
        print(f"note  LANGFUSE_BASE_URL not set; defaulting to {DEFAULT_HOST}")
    # The SDK reads LANGFUSE_HOST; mirror BASE_URL onto it when only that is set.
    if os.environ.get("LANGFUSE_BASE_URL") and not os.environ.get("LANGFUSE_HOST"):
        os.environ["LANGFUSE_HOST"] = os.environ["LANGFUSE_BASE_URL"]
    print(f"ok    credentials present, host={os.environ['LANGFUSE_HOST']}")


def _audit(trace: Any) -> list[str]:
    """Return a list of problems with the stored trace; empty means it's good."""
    problems = []

    if trace.input is None or trace.output is None:
        problems.append("trace input/output is empty — the tracing table will be unreadable")
    if not trace.session_id:
        problems.append("session_id missing")
    if not trace.user_id:
        problems.append("user_id missing")

    generations = [o for o in trace.observations if o.type == "GENERATION"]
    if len(generations) < 2:
        problems.append(
            f"expected 2 generations (the 429 and the retry), found {len(generations)}"
        )
    names = {g.name for g in generations}
    if len(names) > 1:
        problems.append(f"generation names are not stable across failover: {sorted(names)}")
    if not any(o.name == "model-rate-limited" for o in trace.observations):
        problems.append("the 429 failover event was not recorded")

    return problems


def main() -> None:
    _check_environment()

    from langchain.agents import create_agent
    from langfuse.langchain import CallbackHandler

    from ratelimit_fallback import (
        RateLimitFallbackMiddleware,
        configure_langfuse,
        trace_rate_limit_event,
        traced_agent_run,
    )

    langfuse = configure_langfuse(environment="verification")

    # auth_check() raises for both bad credentials and an unreachable host, which
    # are very different problems. A langfuse ApiError carries a status_code, and a
    # status code means the host *answered* — so use it to tell the two apart
    # rather than blaming the network for every failure.
    try:
        authenticated = langfuse.auth_check()
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        if status in (401, 403):
            _fail(
                f"Langfuse rejected these credentials (HTTP {status}).\n"
                "      The host is reachable, so this is a key problem. Check the pair for\n"
                "      transcription errors — the prefixes are 'pk-lf-' / 'sk-lf-', where 'lf'\n"
                "      is a lowercase L, not the digit 1 — and that the host matches the\n"
                "      project's region (eu / us / hipaa cloud, or your self-hosted URL)."
            )
        if status is not None:
            _fail(f"Langfuse returned HTTP {status} for the auth check: {exc}")
        _fail(
            f"could not reach {os.environ['LANGFUSE_HOST']}: {type(exc).__name__}: {exc}\n"
            "      This is a network problem, not a credentials problem. If you are behind\n"
            "      a proxy or in a sandbox with an egress allowlist, permit the Langfuse host."
        )
    if not authenticated:
        _fail(
            "Langfuse rejected these credentials.\n"
            "      Check the key pair, and that the host matches the project's region."
        )
    print("ok    authenticated against Langfuse")

    primary, backup = _build_fakes()
    agent = create_agent(
        model=primary,
        tools=[],
        middleware=[
            RateLimitFallbackMiddleware(
                [primary, backup], cooldown_seconds=0, on_rate_limit=trace_rate_limit_event
            )
        ],
    )

    run_id = uuid.uuid4().hex[:8]
    question = "What is 17 * 23?"

    with traced_agent_run(
        "answer-question",
        input=question,
        session_id=f"verify-{run_id}",
        user_id="verification-script",
        tags=["verification"],
        metadata={"run_id": run_id},
    ) as span:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": question}]},
            config={"callbacks": [CallbackHandler()]},
        )
        answer = result["messages"][-1].content
        span.update(output=answer)
        trace_id = langfuse.get_current_trace_id()

    langfuse.flush()
    print(f"ok    agent run completed, primary failed over to backup (answer: {answer!r})")

    if not trace_id:
        _fail("no trace id was produced — the SDK never started a trace")
    print(f"ok    trace id {trace_id}")

    # Ingestion is asynchronous; poll rather than assuming it has landed.
    trace = None
    last_error: Exception | None = None
    for attempt in range(10):
        try:
            trace = langfuse.api.trace.get(trace_id)
            break
        except Exception as exc:
            last_error = exc
            if attempt < 9:
                time.sleep(3)
    if trace is None:
        _fail(
            f"trace {trace_id} was sent but never became readable after ~30s: {last_error}\n"
            "      If auth succeeded, the write may have been dropped — check the project."
        )

    print(f"ok    trace read back from the API (name={trace.name!r})")
    for observation in sorted(trace.observations, key=lambda o: o.start_time):
        print(f"      - {observation.type:<12} {observation.name}")

    problems = _audit(trace)
    if problems:
        for problem in problems:
            print(f"WARN  {problem}")
        _fail(f"trace was stored, but {len(problems)} audit check(s) failed")

    print("ok    audit passed: failover event, stable names, session/user, trace I/O")
    url = langfuse.get_trace_url(trace_id=trace_id)
    print(f"\nTraces are being written. View this one:\n{url}")


if __name__ == "__main__":
    main()
