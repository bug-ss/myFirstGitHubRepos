"""Pools of accounts for one model, and the policy for choosing between them.

A :class:`ModelPool` is a single model reachable through several
:class:`~ratelimit_fallback.accounts.Account` credentials. It expands into one
:class:`~ratelimit_fallback.providers.ModelSpec` per account, which the
middleware treats as ordinary failover candidates — so a pool can sit anywhere
in a chain alongside plain ``"provider:model"`` entries.

Which account is tried first is a policy decision with real consequences:
:attr:`~AccountStrategy.PRIORITY` burns a wasted 429 on the first account every
call once it is limited, while :attr:`~AccountStrategy.ROUND_ROBIN` spreads
calls so no single account is always the one to hit the ceiling. The policy is
selectable per pool, or globally through the ``RATELIMIT_FALLBACK_STRATEGY``
environment variable.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from ratelimit_fallback.accounts import Account
from ratelimit_fallback.providers import ModelSpec, parse_model_spec

__all__ = [
    "STRATEGY_ENV_VAR",
    "AccountStrategy",
    "ModelPool",
    "resolve_strategy",
]

#: Environment variable that selects the default strategy for every pool.
STRATEGY_ENV_VAR = "RATELIMIT_FALLBACK_STRATEGY"


class AccountStrategy(StrEnum):
    """How a pool orders its accounts for a single model call."""

    #: Rotate the starting account per call, so load spreads evenly.
    ROUND_ROBIN = "round_robin"
    #: Always try accounts in the order given. Predictable; lets you rank by
    #: cost or tier, at the price of always hitting the first one first.
    PRIORITY = "priority"
    #: Prefer whichever account has gone longest without a 429. Self-balancing
    #: across accounts with different quotas.
    LEAST_RECENTLY_LIMITED = "least_recently_limited"


#: Spellings accepted from configuration, normalised to the canonical strategy.
_STRATEGY_ALIASES: Mapping[str, AccountStrategy] = {
    "round_robin": AccountStrategy.ROUND_ROBIN,
    "roundrobin": AccountStrategy.ROUND_ROBIN,
    "rr": AccountStrategy.ROUND_ROBIN,
    "rotate": AccountStrategy.ROUND_ROBIN,
    "priority": AccountStrategy.PRIORITY,
    "ordered": AccountStrategy.PRIORITY,
    "in_order": AccountStrategy.PRIORITY,
    "fixed": AccountStrategy.PRIORITY,
    "least_recently_limited": AccountStrategy.LEAST_RECENTLY_LIMITED,
    "leastrecentlylimited": AccountStrategy.LEAST_RECENTLY_LIMITED,
    "lrl": AccountStrategy.LEAST_RECENTLY_LIMITED,
    "least_recent": AccountStrategy.LEAST_RECENTLY_LIMITED,
}

DEFAULT_STRATEGY = AccountStrategy.ROUND_ROBIN


def resolve_strategy(
    explicit: AccountStrategy | str | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> AccountStrategy:
    """Resolve the account-selection strategy to use.

    Precedence is explicit argument, then ``RATELIMIT_FALLBACK_STRATEGY``, then
    round-robin. The environment is read when this is called — which the
    middleware does at construction time, not at import time — so a
    ``load_dotenv()`` in the application entrypoint is honoured.

    Args:
        explicit: Strategy set directly on the pool, if any.
        environ: Mapping to read instead of :data:`os.environ`, for tests.

    Returns:
        The resolved strategy.

    Raises:
        ValueError: If a strategy name is not recognised.
    """
    env = os.environ if environ is None else environ
    for value, source in ((explicit, "strategy"), (env.get(STRATEGY_ENV_VAR), STRATEGY_ENV_VAR)):
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        if isinstance(value, AccountStrategy):
            return value
        key = value.strip().lower().replace("-", "_").replace(" ", "_")
        try:
            return _STRATEGY_ALIASES[key]
        except KeyError:
            supported = ", ".join(sorted(s.value for s in AccountStrategy))
            msg = f"Unknown account strategy {value!r} from {source}. Supported: {supported}."
            raise ValueError(msg) from None
    return DEFAULT_STRATEGY


@dataclass(frozen=True)
class ModelPool:
    """One model, reachable through several accounts.

    Use a pool wherever a provider meters by account rather than by model, so
    that a 429 on one credential can be retried on another:

    ```python
    RateLimitFallbackMiddleware([
        ModelPool(
            "openrouter:nvidia/nemotron-nano-9b-v2:free",
            accounts=accounts_from_env("OPENROUTER_API_KEY"),
        ),
        "google:gemini-flash-latest",
    ])
    ```

    Attributes:
        model: The model every account in this pool calls, as a
            ``"provider:model"`` string or a :class:`ModelSpec`. A key set on
            the spec is ignored — accounts supply the credentials.
        accounts: Credentials to route between. Must not be empty.
        strategy: Account ordering policy. Defaults to the
            ``RATELIMIT_FALLBACK_STRATEGY`` environment variable, then to
            round-robin.
    """

    model: ModelSpec | str
    accounts: Sequence[Account] = field(default_factory=tuple)
    strategy: AccountStrategy | str | None = None

    def __post_init__(self) -> None:
        if not self.accounts:
            msg = (
                "ModelPool.accounts must contain at least one Account. "
                "accounts_from_env(...) returns an empty list when no key is set."
            )
            raise ValueError(msg)

    @property
    def spec(self) -> ModelSpec:
        """The pool's model, parsed if it was given as a string."""
        return parse_model_spec(self.model) if isinstance(self.model, str) else self.model

    def routes(self) -> list[ModelSpec]:
        """Expand the pool into one spec per account.

        Each spec carries that account's key, endpoint override and extra
        parameters, and is labelled ``provider:model#account`` so logs,
        cooldowns and traces can tell the accounts apart. The key itself never
        appears in the label.

        Returns:
            One :class:`ModelSpec` per account, in the order given.
        """
        base = self.spec
        routes = []
        for position, raw_account in enumerate(self.accounts, start=1):
            account = raw_account.with_position(position)
            routes.append(
                ModelSpec(
                    provider=base.provider,
                    model=base.model,
                    api_key=account.api_key,
                    base_url=account.base_url or base.base_url,
                    params={**dict(base.params), **dict(account.params)},
                    label=f"{base.display_name}#{account.label}",
                )
            )
        return routes
