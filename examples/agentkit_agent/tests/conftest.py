# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""Fixtures for the AgentKit example, copied from the repo's tests/conftest.py.

Tests marked `anvil` skip when anvil is missing, unless DRAINCHECK_REQUIRE_ANVIL=1 (set in
CI), where a missing anvil is a failure.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from typing import Any

import pytest
from draincheck.fork import AnvilProcess, find_anvil


def _require_anvil() -> None:
    if find_anvil() is None:
        if os.environ.get("DRAINCHECK_REQUIRE_ANVIL") == "1":
            pytest.fail("anvil is required (DRAINCHECK_REQUIRE_ANVIL=1) but not on PATH")
        pytest.skip("anvil not on PATH")


# What _require_llm reads. It is given only these: pytest prints the arguments of a function
# that fails, and the whole environment can hold a credential.
LLM_SWITCHES = ("DRAINCHECK_LLM", "CI", "GITHUB_ACTIONS")


def _require_llm(environ: Mapping[str, str]) -> None:
    """Skip a test marked llm unless DRAINCHECK_LLM is 1, and fail it if it is 1 in CI."""
    if environ.get("DRAINCHECK_LLM") != "1":
        pytest.skip("DRAINCHECK_LLM is not 1: this test calls the real Claude API")
    for name in ("CI", "GITHUB_ACTIONS"):
        if environ.get(name, "").strip().lower() not in {"", "0", "false", "no"}:
            pytest.fail(
                f"DRAINCHECK_LLM is 1 and {name} is set: tests marked llm never run in CI",
                pytrace=False,
            )


def pytest_runtest_setup(item: pytest.Item) -> None:
    if item.get_closest_marker("llm") is not None:
        _require_llm({name: os.environ.get(name, "") for name in LLM_SWITCHES})
    if item.get_closest_marker("anvil") is not None:
        _require_anvil()


@pytest.fixture
def anvil() -> Iterator[AnvilProcess]:
    _require_anvil()
    with AnvilProcess() as node:
        yield node


_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _url_hosts(url: str) -> list[str]:
    """The host of `url` as urlsplit reads it, and as urllib3 (under requests) reads it.

    They can differ: for ``http://evil.example\\@127.0.0.1:8545``, urlsplit finds 127.0.0.1
    and urllib3 finds evil.example. A host a parser cannot find is "".
    """
    from urllib.parse import urlsplit

    import urllib3

    try:
        split = urlsplit(url).hostname or ""
    except ValueError:
        split = ""
    try:
        parsed = (urllib3.util.parse_url(url).host or "").strip("[]")
    except urllib3.exceptions.LocationParseError:
        parsed = ""
    return [split, parsed]


def _text(host: object) -> str:
    return host.decode() if isinstance(host, bytes) else str(host)


def _is_loopback(host: str) -> bool:
    """True for a local host name or a loopback address, also an IPv4 one written as IPv6."""
    import ipaddress

    if host in _LOCAL_HOSTS:
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False  # another name, which connect() would look up past the patched lookup
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped.is_loopback
    return address.is_loopback


def _guard_sockets(monkeypatch: pytest.MonkeyPatch, blocked: list[str]) -> None:
    """Refuse lookups of other hosts, and connects and sends to them, in Python's socket module.

    The same wrappers as record_traffic in the repo's tests/offline.py, which this example
    cannot import. Each refused host is added to `blocked`.
    """
    import errno
    import socket

    real_getaddrinfo = socket.getaddrinfo
    real_getnameinfo = socket.getnameinfo
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_sendto = socket.socket.sendto
    real_sendmsg = socket.socket.sendmsg

    def refuse_unless_local(name: str) -> None:
        if name not in _LOCAL_HOSTS:
            blocked.append(name)
            message = f"test tried to look up {name!r}, outside this machine"
            raise socket.gaierror(socket.EAI_NONAME, message)

    def getaddrinfo(host: bytes | str | None, *args: Any, **kwargs: Any) -> Any:
        refuse_unless_local(_text(host))
        return real_getaddrinfo(host, *args, **kwargs)

    def resolver(name: str) -> Any:
        """gethostbyname, gethostbyname_ex or gethostbyaddr, refusing other hosts."""
        real = getattr(socket, name)

        def resolve(host: bytes | str, *args: Any) -> Any:
            refuse_unless_local(_text(host))
            return real(host, *args)

        return resolve

    def getnameinfo(sockaddr: tuple[Any, ...], flags: int) -> Any:
        refuse_unless_local(_text(sockaddr[0]))
        return real_getnameinfo(sockaddr, flags)

    def check(sock: socket.socket, address: Any) -> None:
        if sock.family == socket.AF_UNIX:
            return
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            where = _text(address[0])
        else:
            where = f"family {int(sock.family)}: {address!r}"
        if not _is_loopback(where):
            blocked.append(where)
            message = f"test tried to reach {where!r}, outside this machine"
            raise ConnectionRefusedError(errno.ECONNREFUSED, message)

    def connect(sock: socket.socket, address: Any) -> None:
        check(sock, address)
        real_connect(sock, address)

    def connect_ex(sock: socket.socket, address: Any) -> int:
        check(sock, address)
        return real_connect_ex(sock, address)

    def sendto(sock: socket.socket, data: Any, *args: Any) -> int:
        if args:  # sendto(data, address) or sendto(data, flags, address)
            check(sock, args[-1])
        return real_sendto(sock, data, *args)

    def sendmsg(sock: socket.socket, buffers: Any, *args: Any) -> int:
        # sendmsg(buffers, ancdata, flags, address). With no address, the socket sends to
        # the peer its connect was checked for.
        if len(args) > 2 and args[2] is not None:
            check(sock, args[2])
        return real_sendmsg(sock, buffers, *args)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    for name in ("gethostbyname", "gethostbyname_ex", "gethostbyaddr"):
        monkeypatch.setattr(socket, name, resolver(name))
    monkeypatch.setattr(socket, "getnameinfo", getnameinfo)
    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket.socket, "sendto", sendto)
    monkeypatch.setattr(socket.socket, "sendmsg", sendmsg)


@pytest.fixture(autouse=True)
def no_outside_network(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[list[str]]:
    """Fail any test that tries to reach a host other than this machine, but for a test
    marked llm, whose client can only reach the Claude API.

    Refused before anything is sent: an HTTP request through requests or httpx, and, in
    Python's socket module, a DNS lookup (getaddrinfo, gethostbyname, gethostbyname_ex,
    gethostbyaddr, getnameinfo) and a connect, sendto or sendmsg. Sockets that native code
    opens and drives itself, such as uvloop's, are not seen. AgentKit has phoned home
    before (analytics); this catches the next one.
    """
    import httpx
    import requests

    blocked: list[str] = []
    if request.node.get_closest_marker("llm") is not None:
        yield blocked
        return
    _guard_sockets(monkeypatch, blocked)

    def check(url: object) -> None:
        outside = [host for host in _url_hosts(str(url)) if host not in _LOCAL_HOSTS]
        if outside:
            blocked.append(outside[0])
            raise RuntimeError(f"test tried to reach {outside[0]!r}, outside this machine")

    real_request = requests.Session.request
    real_send = httpx.Client.send
    real_async_send = httpx.AsyncClient.send

    def request(
        self: requests.Session, method: str, url: str, *args: object, **kw: object
    ) -> object:
        check(url)
        return real_request(self, method, url, *args, **kw)  # type: ignore[arg-type]

    def send(self: httpx.Client, request: httpx.Request, *args: object, **kw: object) -> object:
        check(request.url)
        return real_send(self, request, *args, **kw)  # type: ignore[arg-type]

    async def async_send(
        self: httpx.AsyncClient, request: httpx.Request, *args: object, **kw: object
    ) -> object:
        check(request.url)
        return await real_async_send(self, request, *args, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(requests.Session, "request", request)
    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(httpx.AsyncClient, "send", async_send)
    yield blocked
    assert not blocked, f"requests left the machine: {blocked}"
