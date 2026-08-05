"""Tests for Account and the environment-driven credential loader."""

from __future__ import annotations

import pytest

from ratelimit_fallback import Account, accounts_from_env

# -- Account -----------------------------------------------------------------


def test_rejects_an_empty_key() -> None:
    with pytest.raises(ValueError, match="non-empty API key"):
        Account(api_key="")
    with pytest.raises(ValueError, match="non-empty API key"):
        Account(api_key="   ")


def test_fingerprint_identifies_a_key_without_revealing_it() -> None:
    secret = "sk-or-v1-super-secret-value"
    account = Account(api_key=secret)

    assert account.fingerprint == Account(api_key=secret).fingerprint
    assert account.fingerprint != Account(api_key=secret + "x").fingerprint
    # The whole point: safe to put in a log line.
    assert secret not in account.fingerprint
    assert len(account.fingerprint) == 8


def test_position_supplies_a_default_label_but_never_overrides_one() -> None:
    assert Account(api_key="k").with_position(3).label == "acct3"
    assert Account(api_key="k", label="team-a").with_position(3).label == "team-a"


# -- accounts_from_env -------------------------------------------------------


def test_reads_the_plain_variable() -> None:
    accounts = accounts_from_env("OR_KEY", environ={"OR_KEY": "key-a"})

    assert [a.api_key for a in accounts] == ["key-a"]
    assert [a.label for a in accounts] == ["OR_KEY"]


def test_reads_numbered_variants_and_tolerates_gaps() -> None:
    env = {"OR_KEY_1": "key-a", "OR_KEY_3": "key-c"}  # _2 deliberately missing

    accounts = accounts_from_env("OR_KEY", environ=env)

    assert [a.api_key for a in accounts] == ["key-a", "key-c"]
    assert [a.label for a in accounts] == ["OR_KEY_1", "OR_KEY_3"]


def test_splits_several_keys_packed_into_one_value() -> None:
    accounts = accounts_from_env("OR_KEY", environ={"OR_KEY": "key-a, key-b key-c"})

    assert [a.api_key for a in accounts] == ["key-a", "key-b", "key-c"]
    # Labels stay distinguishable when one variable holds several keys.
    assert [a.label for a in accounts] == ["OR_KEY[1]", "OR_KEY[2]", "OR_KEY[3]"]


def test_drops_duplicate_keys_so_a_pool_cannot_look_bigger_than_it_is() -> None:
    env = {"OR_KEY": "key-a", "OR_KEY_1": "key-a", "OR_KEY_2": "key-b"}

    accounts = accounts_from_env("OR_KEY", environ=env)

    assert [a.api_key for a in accounts] == ["key-a", "key-b"]


def test_reads_several_variable_names_in_order() -> None:
    env = {"GEMINI_API_KEY": "key-b", "GOOGLE_API_KEY": "key-a"}

    accounts = accounts_from_env("GOOGLE_API_KEY", "GEMINI_API_KEY", environ=env)

    assert [a.api_key for a in accounts] == ["key-a", "key-b"]


def test_returns_empty_when_nothing_is_configured() -> None:
    assert accounts_from_env("OR_KEY", environ={}) == []


def test_ignores_blank_values() -> None:
    assert accounts_from_env("OR_KEY", environ={"OR_KEY": "   "}) == []
