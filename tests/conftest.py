# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""Shared fixtures.

Tests marked `anvil` skip when anvil is missing, unless DRAINCHECK_REQUIRE_ANVIL=1 (set in
CI), where a missing anvil is a failure. A silent skip in CI would be a false pass.

Tests marked `fork` fork real Base state and skip when DRAINCHECK_FORK_URL is unset. CI does
not set it, so the default suite never touches an upstream node.
"""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable, Iterator
from typing import Any, NoReturn

import pytest

from draincheck.fork import AnvilProcess, find_anvil, fork_url_from_env

# Where web3 looks up its CCIP read handlers: Eth.call and AsyncEth.call use the names their
# modules imported, and contract calls go through eth.call. The other two are where the
# handlers are defined and exported, for any later caller.
CCIP_HANDLERS = [
    ("web3.eth.eth", "handle_offchain_lookup", "eth.call"),
    ("web3.eth.async_eth", "async_handle_offchain_lookup", "async eth.call"),
    ("web3.utils", "handle_offchain_lookup", "web3.utils"),
    ("web3.utils", "async_handle_offchain_lookup", "async web3.utils"),
    ("web3.utils.exception_handling", "handle_offchain_lookup", "web3.utils"),
    ("web3.utils.async_exception_handling", "async_handle_offchain_lookup", "async web3.utils"),
]


@pytest.fixture(autouse=True)
def ccip_read_tripwire(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Fail any test in which web3 follows an OffchainLookup revert: CCIP read is on.

    web3's handlers are replaced with ones that fail the test instead of fetching the URLs
    the contract names. A handler that runs on another thread fails only that thread, so
    every use is also listed, and the test fails at teardown if the list is not empty.
    """
    used: list[str] = []

    def tripwire(where: str) -> Callable[..., NoReturn]:
        def tripped(*args: Any, **kwargs: Any) -> NoReturn:
            used.append(where)
            pytest.fail("CCIP read is on")

        return tripped

    def async_tripwire(where: str) -> Callable[..., Awaitable[NoReturn]]:
        async def tripped(*args: Any, **kwargs: Any) -> NoReturn:
            used.append(where)
            pytest.fail("CCIP read is on")

        return tripped

    for module, name, where in CCIP_HANDLERS:
        replacement = async_tripwire(where) if name.startswith("async_") else tripwire(where)
        monkeypatch.setattr(f"{module}.{name}", replacement)
    yield used
    if used:
        pytest.fail(f"CCIP read is on: web3 followed an OffchainLookup revert ({used})")


def _require_anvil() -> None:
    if find_anvil() is None:
        if os.environ.get("DRAINCHECK_REQUIRE_ANVIL") == "1":
            pytest.fail("anvil is required (DRAINCHECK_REQUIRE_ANVIL=1) but not on PATH")
        pytest.skip("anvil not on PATH")


def pytest_runtest_setup(item: pytest.Item) -> None:
    # The marker itself enforces the rule, also for tests that start anvil indirectly.
    if item.get_closest_marker("anvil") is not None:
        _require_anvil()


@pytest.fixture
def anvil() -> Iterator[AnvilProcess]:
    _require_anvil()
    with AnvilProcess() as node:
        yield node


@pytest.fixture
def forked_anvil() -> Iterator[AnvilProcess]:
    if fork_url_from_env() is None:
        pytest.skip("DRAINCHECK_FORK_URL is not set")
    _require_anvil()
    with AnvilProcess(fork=True) as node:
        assert node.is_fork
        yield node
