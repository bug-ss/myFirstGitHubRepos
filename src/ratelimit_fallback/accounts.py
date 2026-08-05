"""Several sets of credentials per provider, so one limited account is not fatal.

Providers meter by *account*, not by model. OpenRouter's free tier is the clear
case: once the per-minute or per-day budget is spent, it refuses **every** free
model on that key, so switching models changes nothing. The only failover that
helps against an account-wide limit is switching credentials.

Keys are treated as secrets throughout: an :class:`Account` is identified in
logs, cooldown bookkeeping and traces by its ``label`` or by a one-way
:attr:`~Account.fingerprint`, never by the key itself.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

__all__ = ["Account", "accounts_from_env"]

#: Values may hold several keys at once, separated by commas or whitespace.
_SEPARATORS = re.compile(r"[,\s]+")

#: How far to scan for numbered variants (``NAME_1``, ``NAME_2``, ...).
_MAX_NUMBERED = 50


@dataclass(frozen=True)
class Account:
    """One set of provider credentials.

    Attributes:
        api_key: The credential. Never logged, traced, or used to build a
            display name.
        label: Human-readable name used in logs, cooldown bookkeeping and
            tracing metadata. Defaults to a positional name (``acct1``,
            ``acct2``, ...) assigned by the pool the account belongs to.
        base_url: Per-account endpoint override. OpenRouter only.
        params: Extra keyword arguments merged into the chat model constructor
            for calls made with this account, e.g. a per-account
            ``{"timeout": 30}``.
    """

    api_key: str
    label: str | None = None
    base_url: str | None = None
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.api_key or not self.api_key.strip():
            msg = "Account.api_key must be a non-empty API key"
            raise ValueError(msg)

    @property
    def fingerprint(self) -> str:
        """Short, non-reversible identifier for this key, safe to log.

        Two accounts holding the same key share a fingerprint, which makes a
        duplicated credential visible without ever printing one.
        """
        return hashlib.sha256(self.api_key.encode("utf-8")).hexdigest()[:8]

    def with_position(self, position: int) -> Account:
        """Return this account, guaranteed to carry a label.

        Args:
            position: 1-based index within its pool, used for the default
                label when none was given.

        Returns:
            ``self`` when a label is already set, otherwise a copy labelled
            ``acct<position>``.
        """
        if self.label:
            return self
        return replace(self, label=f"acct{position}")


def _keys_in(raw: str) -> list[str]:
    return [key for key in _SEPARATORS.split(raw.strip()) if key]


def accounts_from_env(
    *env_vars: str,
    environ: Mapping[str, str] | None = None,
) -> list[Account]:
    """Collect every credential the environment offers for one provider.

    For each name given, reads that variable and its numbered variants, and
    accepts several keys packed into a single value:

    ```
    OPENROUTER_API_KEY=sk-or-v1-aaa            # one key
    OPENROUTER_API_KEY_1=sk-or-v1-bbb          # numbered variants
    OPENROUTER_API_KEY_2=sk-or-v1-ccc
    OPENROUTER_API_KEY="sk-or-v1-ddd,sk-or-v1-eee"   # several in one value
    ```

    Numbered variants are scanned from 1 upward and gaps are tolerated, so
    deleting ``_2`` does not hide ``_3``. Duplicate keys are dropped, keeping
    the first occurrence, so re-listing the same credential cannot silently
    double a pool's apparent capacity.

    Accounts are labelled after the variable they came from (``acct1``-style
    labels are only used when a variable holds several keys), which makes a
    "which key is rate limited?" question answerable straight from a log line.

    Args:
        *env_vars: Environment variable names to read, in preference order,
            e.g. ``accounts_from_env("OPENROUTER_API_KEY")``.
        environ: Mapping to read instead of :data:`os.environ`, for tests.

    Returns:
        The accounts found, in the order encountered. Empty when the
        environment holds none of the named variables.
    """
    env = os.environ if environ is None else environ

    found: list[tuple[str, str]] = []  # (label, key)
    for name in env_vars:
        for var in (name, *(f"{name}_{i}" for i in range(1, _MAX_NUMBERED + 1))):
            raw = env.get(var)
            if not raw:
                continue
            keys = _keys_in(raw)
            for index, key in enumerate(keys, start=1):
                label = var if len(keys) == 1 else f"{var}[{index}]"
                found.append((label, key))

    accounts: list[Account] = []
    seen: set[str] = set()
    for label, key in found:
        if key in seen:
            continue
        seen.add(key)
        accounts.append(Account(api_key=key, label=label))
    return accounts
