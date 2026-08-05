"""Runnable example: an agent that fails over across OpenRouter and Google AI Studio.

Set at least one provider key before running:

    export OPENROUTER_API_KEY=sk-or-...
    export GOOGLE_API_KEY=...
    python examples/basic_agent.py "What is 17 * 23?"
"""

from __future__ import annotations

import logging
import sys

from langchain.agents import create_agent
from langchain_core.tools import tool

from ratelimit_fallback import RateLimitEvent, RateLimitFallbackMiddleware, build_chat_model

# The middleware logs every switch at WARNING on its own logger.
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


def report(event: RateLimitEvent) -> None:
    """Print each failover as it happens."""
    if event.next_model_name is None:
        print(f"[429] {event.model_name} is limited and no fallbacks remain")
    else:
        print(f"[429] {event.model_name} -> switching to {event.next_model_name}")


def main() -> None:
    question = " ".join(sys.argv[1:]) or "What is 17 * 23? Use the multiply tool."

    middleware = RateLimitFallbackMiddleware(
        models=[
            "openrouter:openai/gpt-4o-mini",
            "openrouter:meta-llama/llama-3.3-70b-instruct",
            "google:gemini-2.5-flash",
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

    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    final = result["messages"][-1]

    print("\n--- answer ---")
    print(final.content)
    print(f"(served by: {final.response_metadata.get('model_name', 'unknown')})")


if __name__ == "__main__":
    main()
