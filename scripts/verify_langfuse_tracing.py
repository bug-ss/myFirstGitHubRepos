"""End-to-end check that traces actually reach Langfuse.

Runs a real agent turn with a forced 429 failover, sends the trace, then
**reads it back from the Langfuse API** and audits the result. Fake chat models
are used, so no OpenRouter or Google key is needed — this verifies the tracing
path only.

    export LANGFUSE_PUBLIC_KEY=pk-lf-...
    export LANGFUSE_SECRET_KEY=sk-lf-...
    export LANGFUSE_BASE_URL=https://cloud.langfuse.com   # or us./jp. cloud, or self-hosted
    python scripts/verify_langfuse_tracing.py

Exits 0 if the trace was written and contains the expected observations.
"""

from __future__ import annotations

import os
import sys
import time
import uuid

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

REQUIRED = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")


def _fail(message: str) -> None:
    print(f"FAIL  {message}")
    sys.exit(1)


def _check_environment() -> None:
    missing = [name for name in REQUIRED if not os.environ.get(name)]
    if missing:
        _fail(
            f"missing environment variable(s): {', '.join(missing)}. "
            "Find them in your Langfuse project under Settings > API Keys."
        )
    if not (os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST")):
        os.environ["LANGFUSE_BASE_URL"] = "https://cloud.langfuse.com"
        print("note  LANGFUSE_BASE_URL not set; defaulting to https://cloud.langfuse.com")
    # The SDK reads LANGFUSE_HOST; mirror BASE_URL onto it when only that is set.
    if os.environ.get("LANGFUSE_BASE_URL") and not os.environ.get("LANGFUSE_HOST"):
        os.environ["LANGFUSE_HOST"] = os.environ["LANGFUSE_BASE_URL"]
    print(f"ok    credentials present, host={os.environ['LANGFUSE_HOST']}")


def main() -> None:
    _check_environment()

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))

    from langchain.agents import create_agent
    from langfuse.langchain import CallbackHandler

    from conftest import FakeChatModel, FakeRateLimitError, FakeResponse
    from ratelimit_fallback import (
        RateLimitFallbackMiddleware,
        configure_langfuse,
        trace_rate_limit_event,
        traced_agent_run,
    )

    langfuse = configure_langfuse(environment="verification")

    # auth_check() returns False for bad credentials but *raises* when the host
    # cannot be reached at all (DNS, firewall, or an egress proxy denying it) —
    # two very different problems, so report them differently.
    try:
        authenticated = langfuse.auth_check()
    except Exception as exc:
        _fail(
            f"could not reach {os.environ['LANGFUSE_HOST']}: {type(exc).__name__}: {exc}\n"
            "      This is a network problem, not a credentials problem. If you are behind "
            "a proxy or in a sandbox with an egress allowlist, permit the Langfuse host."
        )
    if not authenticated:
        _fail("Langfuse rejected these credentials. Check the key pair and the host region.")
    print("ok    authenticated against Langfuse")

    rate_limit = FakeRateLimitError(
        "429 rate limited", response=FakeResponse(429, {"retry-after": "5"})
    )
    primary = FakeChatModel(name="verify-primary", error=rate_limit)
    backup = FakeChatModel(name="verify-backup", reply="17 * 23 = 391")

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
    print(f"ok    agent run completed and flushed (answer: {answer!r})")

    if not trace_id:
        _fail("no trace id was produced — the SDK did not start a trace")
    print(f"ok    trace id {trace_id}")

    # Ingestion is asynchronous; poll briefly rather than assuming it landed.
    trace = None
    for attempt in range(10):
        try:
            trace = langfuse.api.trace.get(trace_id)
            break
        except Exception as exc:
            if attempt == 9:
                _fail(f"trace {trace_id} never became readable: {exc}")
            time.sleep(3)

    print(f"ok    trace read back from the API: name={trace.name!r}")

    observations = {(o.name, o.type) for o in trace.observations}
    print(f"      observations: {sorted(observations)}")

    problems = []
    if trace.input is None or trace.output is None:
        problems.append("trace input/output is empty")
    generations = [o for o in trace.observations if o.type == "GENERATION"]
    if len(generations) < 2:
        problems.append(f"expected 2 generations (429 + retry), found {len(generations)}")
    if len({g.name for g in generations}) > 1:
        problems.append(f"generation names are not stable: {[g.name for g in generations]}")
    if not any(o.name == "model-rate-limited" for o in trace.observations):
        problems.append("the 429 failover event was not recorded")
    if not trace.session_id:
        problems.append("session_id missing")
    if not trace.user_id:
        problems.append("user_id missing")

    if problems:
        for problem in problems:
            print(f"WARN  {problem}")
        _fail(f"trace was written but {len(problems)} audit check(s) failed")

    print("ok    audit passed: failover, stable names, session/user, trace I/O all present")
    print(f"\nView it: {langfuse.get_trace_url(trace_id=trace_id)}")


if __name__ == "__main__":
    main()
