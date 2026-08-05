"""Runnable example: a Langfuse-traced agent that fails over across providers.

Set at least one provider key plus your Langfuse credentials before running:

    export OPENROUTER_API_KEY=sk-or-...
    export GOOGLE_API_KEY=...
    export LANGFUSE_PUBLIC_KEY=pk-lf-...
    export LANGFUSE_SECRET_KEY=sk-lf-...
    export LANGFUSE_BASE_URL=https://cloud.langfuse.com   # or us./jp. cloud, or self-hosted

    python examples/basic_agent.py "What is 17 * 23?"

Credentials are read from the environment (or a .env file) — never hardcode
them here.
"""

from __future__ import annotations

import logging
import os
import sys
import uuid

# Load environment BEFORE importing anything that builds a Langfuse client, or
# the SDK initializes with missing credentials and silently drops traces.
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from langchain.agents import create_agent
from langchain_core.tools import tool

from ratelimit_fallback import (
    RateLimitEvent,
    RateLimitFallbackMiddleware,
    build_chat_model,
    configure_langfuse,
    get_langfuse_handler,
    trace_rate_limit_event,
    traced_agent_run,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


def report(event: RateLimitEvent) -> None:
    """Print each failover, and record it on the Langfuse trace."""
    if event.next_model_name is None:
        print(f"[429] {event.model_name} is limited and no fallbacks remain")
    else:
        print(f"[429] {event.model_name} -> switching to {event.next_model_name}")
    trace_rate_limit_event(event)


def main() -> None:
    question = " ".join(sys.argv[1:]) or "What is 17 * 23? Use the multiply tool."

    langfuse = configure_langfuse(
        environment=os.environ.get("APP_ENV", "development"),
        release=os.environ.get("APP_RELEASE", "ratelimit-fallback-example@0.1.0"),
    )
    langfuse_handler = get_langfuse_handler()

    middleware = RateLimitFallbackMiddleware(
        models=[
            "openrouter:openai/gpt-4o-mini",
            "openrouter:meta-llama/llama-3.3-70b-instruct",
            "google:gemini-flash-latest",
        ],
        # The chain is the full priority order, so ignore whatever model the
        # agent itself was configured with and always start at models[0].
        try_request_model_first=False,
        cooldown_seconds=60.0,
        on_rate_limit=report,
    )

    agent = create_agent(
        # Built through this package rather than passed as a bare
        # "openrouter:..." string: LangChain's own string resolution would
        # require the extra langchain-openrouter package.
        model=build_chat_model("openrouter:openai/gpt-4o-mini"),
        tools=[multiply],
        middleware=[middleware],
    )

    # One trace per agent run; a session groups the turns of a conversation.
    session_id = os.environ.get("SESSION_ID") or f"cli-{uuid.uuid4().hex[:8]}"

    with traced_agent_run(
        "answer-question",
        input=question,
        session_id=session_id,
        user_id=os.environ.get("USER_ID", "cli-user"),
        tags=["example", "cli"],
    ) as span:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": question}]},
            config={"callbacks": [langfuse_handler]},
        )
        final = result["messages"][-1]

        served_by = final.response_metadata.get("model_name", "unknown")
        span.update(
            output=final.content,
            metadata={"served_by_model": served_by},
        )

    print("\n--- answer ---")
    print(final.content)
    print(f"(served by: {served_by})")

    # Short-lived script: flush before exit or the batched spans are lost.
    langfuse.flush()


if __name__ == "__main__":
    main()
