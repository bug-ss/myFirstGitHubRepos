"""Tests for ModelPool expansion and account-strategy resolution."""

from __future__ import annotations

import pytest

from ratelimit_fallback import (
    STRATEGY_ENV_VAR,
    Account,
    AccountStrategy,
    ModelPool,
    ModelSpec,
    resolve_strategy,
)

# -- strategy resolution -----------------------------------------------------


def test_defaults_to_round_robin() -> None:
    assert resolve_strategy(None, environ={}) is AccountStrategy.ROUND_ROBIN


def test_environment_selects_the_strategy() -> None:
    env = {STRATEGY_ENV_VAR: "priority"}

    assert resolve_strategy(None, environ=env) is AccountStrategy.PRIORITY


def test_explicit_argument_beats_the_environment() -> None:
    env = {STRATEGY_ENV_VAR: "priority"}

    assert resolve_strategy("round_robin", environ=env) is AccountStrategy.ROUND_ROBIN


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("round-robin", AccountStrategy.ROUND_ROBIN),
        ("ROUND_ROBIN", AccountStrategy.ROUND_ROBIN),
        ("rr", AccountStrategy.ROUND_ROBIN),
        ("  priority  ", AccountStrategy.PRIORITY),
        ("in_order", AccountStrategy.PRIORITY),
        ("least-recently-limited", AccountStrategy.LEAST_RECENTLY_LIMITED),
        ("lrl", AccountStrategy.LEAST_RECENTLY_LIMITED),
    ],
)
def test_accepts_common_spellings(value: str, expected: AccountStrategy) -> None:
    assert resolve_strategy(value, environ={}) is expected


def test_an_enum_member_passes_through() -> None:
    assert resolve_strategy(AccountStrategy.PRIORITY, environ={}) is AccountStrategy.PRIORITY


def test_a_blank_environment_value_falls_back_to_the_default() -> None:
    assert resolve_strategy(None, environ={STRATEGY_ENV_VAR: "  "}) is AccountStrategy.ROUND_ROBIN


def test_an_unknown_strategy_names_the_source_and_the_options() -> None:
    expected = f"Unknown account strategy 'nope' from {STRATEGY_ENV_VAR}"
    with pytest.raises(ValueError, match=expected):
        resolve_strategy(None, environ={STRATEGY_ENV_VAR: "nope"})

    with pytest.raises(ValueError, match="round_robin"):
        resolve_strategy("nope", environ={})


# -- pool construction -------------------------------------------------------


def test_a_pool_needs_at_least_one_account() -> None:
    with pytest.raises(ValueError, match="at least one Account"):
        ModelPool("openrouter:some/model", accounts=[])


def test_expands_to_one_route_per_account() -> None:
    pool = ModelPool(
        "openrouter:some/model",
        accounts=[Account(api_key="key-a"), Account(api_key="key-b", label="team-b")],
    )

    routes = pool.routes()

    assert [r.api_key for r in routes] == ["key-a", "key-b"]
    assert [r.model for r in routes] == ["some/model", "some/model"]
    assert [r.provider for r in routes] == ["openrouter", "openrouter"]


def test_route_labels_distinguish_accounts_without_leaking_keys() -> None:
    pool = ModelPool(
        "openrouter:some/model",
        accounts=[Account(api_key="sk-or-v1-secret"), Account(api_key="k2", label="team-b")],
    )

    labels = [r.display_name for r in pool.routes()]

    assert labels == ["openrouter:some/model#acct1", "openrouter:some/model#team-b"]
    assert all("secret" not in label for label in labels)


def test_accounts_override_endpoint_and_merge_parameters() -> None:
    pool = ModelPool(
        ModelSpec(
            provider="openrouter",
            model="some/model",
            base_url="https://default.example",
            params={"temperature": 0, "timeout": 10},
        ),
        accounts=[
            Account(api_key="k1"),
            Account(api_key="k2", base_url="https://proxy.example", params={"timeout": 30}),
        ],
    )

    first, second = pool.routes()

    assert first.base_url == "https://default.example"
    assert first.params == {"temperature": 0, "timeout": 10}
    assert second.base_url == "https://proxy.example"
    # Account parameters win over the pool's, without dropping the rest.
    assert second.params == {"temperature": 0, "timeout": 30}


def test_a_key_set_on_the_pool_spec_is_replaced_by_each_account() -> None:
    pool = ModelPool(
        ModelSpec(provider="openrouter", model="some/model", api_key="ignored"),
        accounts=[Account(api_key="k1"), Account(api_key="k2")],
    )

    assert [r.api_key for r in pool.routes()] == ["k1", "k2"]
