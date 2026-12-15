# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""The traffic recorder in tests/offline.py refuses every socket connect off this machine.

Each test replaces the real connect before the recorder wraps it, so nothing is sent,
even if the recorder lets an address through.
"""

from __future__ import annotations

import socket
from typing import Any

import pytest
import requests

from tests.offline import record_traffic

OFF_MACHINE = [
    pytest.param(socket.AF_INET, ("192.0.2.1", 9), id="ipv4"),  # TEST-NET-1 (RFC 5737)
    # The IPv6 documentation prefix (RFC 3849).
    pytest.param(socket.AF_INET6, ("2001:db8::1", 9, 0, 0), id="ipv6"),
    pytest.param(socket.AF_INET6, ("::ffff:192.0.2.1", 9, 0, 0), id="ipv4-as-ipv6"),
    # A name: connect() would look it up itself, past the patched lookup.
    pytest.param(socket.AF_INET, ("ccip.invalid", 9), id="a-name"),
]
ON_MACHINE = [
    pytest.param(socket.AF_INET, ("127.0.0.1", 9), id="127.0.0.1"),
    pytest.param(socket.AF_INET, ("localhost", 9), id="localhost"),
    pytest.param(socket.AF_INET6, ("::1", 9, 0, 0), id="::1"),
    pytest.param(socket.AF_INET6, ("::ffff:127.0.0.1", 9, 0, 0), id="127.0.0.1-as-ipv6"),
    pytest.param(socket.AF_UNIX, "draincheck-offline-test.sock", id="unix"),  # never created
]


def _fake_connect(monkeypatch: pytest.MonkeyPatch, method: str) -> list[Any]:
    """Make socket.socket's `method` record the address it gets and send nothing."""
    reached: list[Any] = []

    def fake(sock: socket.socket, address: Any) -> int:
        reached.append(address)
        return 0

    monkeypatch.setattr(socket.socket, method, fake)
    return reached


@pytest.mark.parametrize("method", ["connect", "connect_ex"])
@pytest.mark.parametrize(("family", "address"), OFF_MACHINE)
def test_the_recorder_refuses_to_connect_off_the_machine(
    monkeypatch: pytest.MonkeyPatch, method: str, family: socket.AddressFamily, address: Any
) -> None:
    reached = _fake_connect(monkeypatch, method)
    traffic = record_traffic(monkeypatch)
    with socket.socket(family, socket.SOCK_STREAM) as sock, pytest.raises(ConnectionRefusedError):
        getattr(sock, method)(address)
    assert reached == []
    assert traffic.off_machine() == [address[0]]


@pytest.mark.parametrize("method", ["connect", "connect_ex"])
@pytest.mark.parametrize(("family", "address"), ON_MACHINE)
def test_the_recorder_lets_local_connects_through(
    monkeypatch: pytest.MonkeyPatch, method: str, family: socket.AddressFamily, address: Any
) -> None:
    reached = _fake_connect(monkeypatch, method)
    traffic = record_traffic(monkeypatch)
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        getattr(sock, method)(address)
    assert reached == [address]
    assert traffic.off_machine() == []


def test_the_recorder_reads_a_request_url_as_urllib3_does(monkeypatch: pytest.MonkeyPatch) -> None:
    # urlsplit reads the host as 127.0.0.1, but urllib3 (and so requests) reads evil.example.
    url = "http://evil.example\\@127.0.0.1:8545"
    traffic = record_traffic(monkeypatch)
    with pytest.raises(requests.ConnectionError, match="refused a request"):
        requests.get(url, timeout=1)
    assert traffic.hosts == []  # refused before any lookup
    assert traffic.off_machine() == [url]
