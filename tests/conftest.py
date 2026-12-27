# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""Shared fixtures.

No test leaves this machine, except one marked `llm`. The autouse no_network fixture refuses
a DNS lookup, a connection or a send to a host that is not loopback, and a request to one on
a real httpx2 transport, before the call reaches the OS. The test fails there, and again at
teardown, in case something swallowed the failure. The guard works in this process, on
Python's socket module and httpx2, while a test runs. So it does not see:

- other processes: anvil (which reads a fork's state from its upstream node itself), a CLI
  started as a subprocess, or a proxy on this machine that passes a request on;
- code that calls the OS without the functions it guards: a C extension, the C class
  ``socket.SocketType``, asyncio's default event loop on Windows when it connects to an
  address, or code that kept a lookup function of its own from before the test
  (``from socket import getaddrinfo``);
- code that runs outside a test: at import, in a fixture with a wider scope than one test, or
  on a thread that outlives its test.

Tests marked `llm` call the real Claude API. They skip unless DRAINCHECK_LLM is 1, and fail if
it is 1 in CI, where draincheck.llm never runs.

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
import ipaddress
import os
import socket
from collections.abc import Awaitable, Callable, Iterator, Mapping
from types import ModuleType
from typing import Any, NoReturn

import pytest

from draincheck.fork import AnvilProcess, find_anvil, fork_url_from_env
from tests.offline import is_loopback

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


def _on_this_machine(host: object) -> bool:
    """True for localhost or a loopback address. Any other name would be looked up."""
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    return isinstance(host, str) and is_loopback(host.lower())


def _is_address(host: object) -> bool:
    """True for an IP address, which needs no lookup."""
    try:
        ipaddress.ip_address(host if isinstance(host, str) else "")
    except ValueError:
        return False
    return True


def _peer(sock: socket.socket, address: Any) -> object:
    """The host in `address`, for a socket like `sock`, or None on a Unix socket."""
    if sock.family == getattr(socket, "AF_UNIX", None):
        return None
    if sock.family in (socket.AF_INET, socket.AF_INET6):
        return address[0]
    return f"{address!r}, on a socket of family {int(sock.family)}"  # no host: refused


def _name_to_bind(sock: socket.socket, address: Any) -> object:
    """The name that binding `sock` to `address` would look up, or None. Binding to an address
    or to "" sends nothing."""
    host = _peer(sock, address)
    return None if host in ("", b"") or _is_address(host) else host


class NoNetwork:
    """Refuses the ways off this machine through Python's socket module and httpx2: a DNS
    lookup (binding to a name makes one too), a connection or a send to a host that is not
    loopback, and a request to one on a real httpx2 transport. Loopback and Unix sockets pass.
    A refused call never reaches the OS. The top of this file says what it does not see.

    DNS is guarded on purpose: a lookup is the first thing that leaves a machine. An httpx2
    request is judged by the host in its URL, so it is refused even if a proxy on this machine
    would carry it.

    A refusal fails the test where it happens. pytest's Failed is not an Exception, so a
    library cannot take it for a connection error, or retry it. It is recorded too, and fails
    the test at teardown, in case something swallowed it, such as another thread.

    The guard wraps what is installed when it is built. A test's own patches of the same
    functions, record_traffic's in tests/offline.py for one, go on top of it and run first.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.refused: list[str] = []
        self.on = False
        monkeypatch.setattr(self, "on", True)  # False again once `monkeypatch` is undone

        def guard(owner: ModuleType | type, name: str, host_of: Callable[..., object]) -> None:
            """Refuse a call to `owner`'s `name` for a host that is not this machine.

            `host_of` is given the call's arguments, and returns None if they name no host.
            """
            real = getattr(owner, name)

            def guarded(*args: Any, **kwargs: Any) -> Any:
                host = host_of(*args, **kwargs)
                if host is not None and not _on_this_machine(host):
                    what = f"{owner.__name__}.{name} to {host!r}"
                    self.refused.append(what)
                    pytest.fail(f"refused by the network guard in tests/conftest.py: {what}")
                return real(*args, **kwargs)

            monkeypatch.setattr(owner, name, guarded)

        guard(socket, "getaddrinfo", lambda host, *args, **kwargs: host)
        for name in ("gethostbyname", "gethostbyname_ex", "gethostbyaddr"):
            guard(socket, name, lambda host: host)
        guard(socket, "getnameinfo", lambda address, flags: address[0])
        guard(socket, "create_connection", lambda address, *args, **kwargs: address[0])
        guard(socket.socket, "bind", _name_to_bind)
        guard(socket.socket, "connect", _peer)
        guard(socket.socket, "connect_ex", _peer)
        # sendto(data, address) or sendto(data, flags, address).
        guard(socket.socket, "sendto", lambda sock, data, *args: _peer(sock, args[-1]))
        if hasattr(socket.socket, "sendmsg"):  # not on Windows
            # sendmsg(buffers, ancdata, flags, address). With no address, the data goes to the
            # peer that the socket's connect was checked for.
            guard(
                socket.socket,
                "sendmsg",
                lambda sock, buffers, ancdata=(), flags=0, address=None: (
                    None if address is None else _peer(sock, address)
                ),
            )
        try:
            import httpx2
        except ImportError:  # it comes with draincheck[mcp] and draincheck[claude]
            return
        guard(httpx2.HTTPTransport, "handle_request", lambda _, request: request.url.host)
        guard(
            httpx2.AsyncHTTPTransport, "handle_async_request", lambda _, request: request.url.host
        )


@pytest.fixture(autouse=True)
def no_network(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[NoNetwork | None]:
    """No test leaves this machine (see NoNetwork). A test marked llm may: it has no guard."""
    if request.node.get_closest_marker("llm") is not None:
        yield None
        return
    guard = NoNetwork(monkeypatch)
    yield guard
    if guard.refused:
        pytest.fail(f"the test tried to leave this machine: {guard.refused}")
    if not guard.on:
        pytest.fail("the test took the network guard off, with monkeypatch.undo()")


# What _require_llm reads. It is given only these: pytest prints the arguments of a function
# that fails, and the whole environment can hold a credential.
LLM_SWITCHES = ("DRAINCHECK_LLM", "CI", "GITHUB_ACTIONS")


def _require_llm(environ: Mapping[str, str]) -> None:
    """Skip a test marked llm unless DRAINCHECK_LLM is 1, and fail it if it is 1 in CI.

    CI and GITHUB_ACTIONS are read as draincheck.llm.egress reads them: "", "0", "false" and
    "no" do not count. The rule is repeated here because the claude extra may be missing; a
    test in tests/test_conftest.py checks that the two agree.
    """
    if environ.get("DRAINCHECK_LLM") != "1":
        pytest.skip("DRAINCHECK_LLM is not 1: this test calls the real Claude API")
    for name in ("CI", "GITHUB_ACTIONS"):
        if environ.get(name, "").strip().lower() not in {"", "0", "false", "no"}:
            pytest.fail(
                f"DRAINCHECK_LLM is 1 and {name} is set: tests marked llm never run in CI",
                pytrace=False,
            )


def _require_anvil() -> None:
    if find_anvil() is None:
        if os.environ.get("DRAINCHECK_REQUIRE_ANVIL") == "1":
            pytest.fail("anvil is required (DRAINCHECK_REQUIRE_ANVIL=1) but not on PATH")
        pytest.skip("anvil not on PATH")


def pytest_runtest_setup(item: pytest.Item) -> None:
    # First, so that a skipped llm test costs nothing.
    if item.get_closest_marker("llm") is not None:
        _require_llm({name: os.environ.get(name, "") for name in LLM_SWITCHES})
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
