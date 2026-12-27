# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""Helpers that record what a test tries to reach, and refuse anything off this machine.

pytest does not collect this module, because its name does not start with ``test_``. Test
files import it.
"""

from __future__ import annotations

import errno
import ipaddress
import socket
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import pytest
import requests
import urllib3
from eth_abi.abi import encode

# The hosts a test may look up: none of them sends a DNS query.
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
# OffchainLookup(address sender, string[] urls, bytes callData, bytes4 callbackFunction,
# bytes extraData), from EIP-3668.
OFFCHAIN_LOOKUP = bytes.fromhex("556f1830")
CCIP_URLS = ["https://ccip.invalid/{sender}/{data}.json", "https://ccip2.invalid/lookup"]


def is_loopback(host: str) -> bool:
    """True for a local host name or a loopback address, also an IPv4 one written as IPv6."""
    if host in LOCAL_HOSTS:
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False  # another name, which connect() would look up past the patched lookup
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped.is_loopback
    return address.is_loopback


def url_hosts(url: str) -> list[str]:
    """The host of `url` as urlsplit reads it, and as urllib3 (under requests) reads it.

    They can differ: for ``http://evil.example\\@127.0.0.1:8545``, urlsplit finds 127.0.0.1
    and urllib3 finds evil.example. A host a parser cannot find is "".
    """
    try:
        split = urlsplit(url).hostname or ""
    except ValueError:
        split = ""
    try:
        parsed = (urllib3.util.parse_url(url).host or "").strip("[]")
    except urllib3.exceptions.LocationParseError:
        parsed = ""
    return [split, parsed]


def is_local_url(url: str) -> bool:
    """True if both parsers read the host of `url` as this machine."""
    return all(host in LOCAL_HOSTS for host in url_hosts(url))


@dataclass
class Traffic:
    """What a test looked up, requested through requests, connected and sent to."""

    hosts: list[str] = field(default_factory=list)  # every name or address looked up
    urls: list[str] = field(default_factory=list)
    addresses: list[str] = field(default_factory=list)  # where sockets connected or sent

    def off_machine(self) -> list[str]:
        """Every recorded host, URL and address that is not on this machine."""
        hosts = [host for host in self.hosts if host not in LOCAL_HOSTS]
        urls = [url for url in self.urls if not is_local_url(url)]
        return hosts + urls + [address for address in self.addresses if not is_loopback(address)]


def _text(host: object) -> str:
    return host.decode() if isinstance(host, bytes) else str(host)


def record_traffic(monkeypatch: pytest.MonkeyPatch) -> Traffic:
    """Record every lookup, request, connect and send, and refuse those that leave.

    A lookup of another host (getaddrinfo, gethostbyname, gethostbyname_ex, gethostbyaddr
    or getnameinfo) fails as an unknown name does, before any query is sent. A request to
    one fails as if it could not connect. A connect, or a sendto or sendmsg, to anything but
    a loopback address is refused before anything is sent, from any library that uses
    Python's socket module. Unix sockets may connect and send.
    """
    traffic = Traffic()
    real_lookup = socket.getaddrinfo
    real_getnameinfo = socket.getnameinfo
    real_request = requests.Session.request
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_sendto = socket.socket.sendto
    real_sendmsg = socket.socket.sendmsg

    def refuse_unless_local(name: str) -> None:
        traffic.hosts.append(name)
        if name not in LOCAL_HOSTS:
            raise socket.gaierror(socket.EAI_NONAME, f"the test refused to look up {name}")

    def lookup(host: bytes | str | None, *args: Any, **kwargs: Any) -> Any:
        refuse_unless_local(_text(host))
        return real_lookup(host, *args, **kwargs)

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

    def request(
        session: requests.Session, method: str | bytes, url: str | bytes, *args: Any, **kwargs: Any
    ) -> requests.Response:
        text = url.decode() if isinstance(url, bytes) else url
        traffic.urls.append(text)
        if not is_local_url(text):
            raise requests.ConnectionError(f"the test refused a request to {text}")
        return real_request(session, method, url, *args, **kwargs)

    def check(sock: socket.socket, address: Any) -> None:
        """Record where `sock` connects or sends, and refuse it unless that is this machine."""
        if sock.family == socket.AF_UNIX:
            return
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            where = _text(address[0])
        else:
            where = f"family {int(sock.family)}: {address!r}"
        traffic.addresses.append(where)
        if not is_loopback(where):
            message = f"the test refused to connect to {where}"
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

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    for name in ("gethostbyname", "gethostbyname_ex", "gethostbyaddr"):
        monkeypatch.setattr(socket, name, resolver(name))
    monkeypatch.setattr(socket, "getnameinfo", getnameinfo)
    monkeypatch.setattr(requests.Session, "request", request)
    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket.socket, "sendto", sendto)
    monkeypatch.setattr(socket.socket, "sendmsg", sendmsg)
    return traffic


def offchain_lookup_code(sender: str) -> str:
    """Runtime code that always reverts with OffchainLookup for `sender` and CCIP_URLS.

    web3 fetches nothing unless `sender` is the address it called, so install it there.
    """
    data = OFFCHAIN_LOOKUP + encode(
        ["address", "string[]", "bytes", "bytes4", "bytes"],
        [sender, CCIP_URLS, bytes.fromhex("1234"), bytes.fromhex("12345678"), b""],
    )
    size = len(data).to_bytes(2, "big")
    # PUSH2 size, PUSH1 14, PUSH1 0, CODECOPY: copy the data after these 14 bytes to memory.
    # PUSH2 size, PUSH1 0, REVERT: revert with it.
    code = b"\x61" + size + b"\x60\x0e\x60\x00\x39" + b"\x61" + size + b"\x60\x00\xfd"
    return "0x" + (code + data).hex()
