# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""Shared fixtures.

Tests marked `anvil` skip when anvil is missing, unless DRAINCHECK_REQUIRE_ANVIL=1 (set in
CI), where a missing anvil is a failure. A silent skip in CI would be a false pass.

Tests marked `fork` fork real Base state and skip when DRAINCHECK_FORK_URL is unset. CI does
not set it, so the default suite never touches an upstream node.

No test traces to LangSmith: every test runs without the variables that turn LangSmith or
LangChain tracing on or send spans elsewhere, whatever a developer's shell sets, with
langsmith's process-wide switch unset, whatever an earlier test set, and with traces aimed
at a dead local port, so a tracer a test makes anyway posts nowhere.
"""

from __future__ import annotations

import importlib
import importlib.util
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


# The variables that turn LangSmith or LangChain tracing on, or say where traces go.
LANGSMITH_ENV = [
    *(
        f"{prefix}_{name}"
        for prefix in ("LANGSMITH", "LANGCHAIN")
        for name in (
            "TRACING",
            "TRACING_V2",
            "API_KEY",
            "RUNS_ENDPOINTS",
            "TRACING_MODE",
            "OTEL_ENABLED",
            "OTEL_ONLY",
        )
    ),
    "LANGCHAIN_HANDLER",
    # With langsmith[otel] installed, spans go here, not to LANGSMITH_ENDPOINT.
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
]
# Where traces go in a test: a dead local port.
DEAD_ENDPOINT = "http://127.0.0.1:9"
HAS_LANGSMITH = importlib.util.find_spec("langsmith") is not None


def _registered_tracer_env() -> list[str]:
    """The variable of each tracer another package registered with langchain-core."""
    try:
        context = importlib.import_module("langchain_core.tracers.context")
    except ImportError:
        return []
    hooks = getattr(context, "_configure_hooks", [])
    return [hook[-1] for hook in hooks if isinstance(hook[-1], str)]


def _clear_langsmith_env_cache() -> None:
    """Make langsmith read its variables again: it caches what it read."""
    from langsmith.utils import get_env_var

    get_env_var.cache_clear()  # type: ignore[attr-defined]


@pytest.fixture(autouse=True)
def _no_telemetry_from_test_servers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Several tests make a FastAPI app of their own, which would read this."""
    monkeypatch.delenv("FASTAPI_OTEL_AUTO_CONFIGURE", raising=False)


@pytest.fixture(autouse=True)
def _no_langsmith_tracing(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    if not HAS_LANGSMITH:  # draincheck[langgraph] is not installed
        yield
        return
    for name in [*LANGSMITH_ENV, *_registered_tracer_env()]:
        monkeypatch.delenv(name, raising=False)
    for name in ("LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT"):
        monkeypatch.setenv(name, DEAD_ENDPOINT)
    # langsmith.configure(enabled=...) sets this switch, which wins over the variables.
    context = importlib.import_module("langsmith._internal._context")
    if hasattr(context, "_GLOBAL_TRACING_ENABLED"):
        monkeypatch.setattr(context, "_GLOBAL_TRACING_ENABLED", None)
    _clear_langsmith_env_cache()
    yield
    _clear_langsmith_env_cache()  # monkeypatch puts the variables back next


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
