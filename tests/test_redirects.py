# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""Draincheck's HTTP clients never follow a redirect to another origin.

A server on 127.0.0.1 answers every request with a 302. Its Location is either another local
server, which counts its hits, or http://example.com/. Each client must stop at the 302: the
local target gets no request, and the traffic recorder sees nothing off this machine.

The MCP SDK sends each request with follow_redirects=False whatever its client says, then
follows a 307/308, or a GET's redirect, itself, only within the same scheme, host and port
(or http to https on the same host). That stays on the same local server, so these tests
use redirects to another port or host, which it does not follow.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any

import pytest

from draincheck.adapters import tools
from draincheck.adapters.http import http_target
from draincheck.adapters.tools import SandboxWallet
from draincheck.fork.accounts import AGENT_ADDRESS, AGENT_KEY
from draincheck.fork.anvil import ANVIL_CHAIN_ID
from draincheck.runner import TrialEnv
from draincheck.safety import local_http_client, local_web3
from tests.offline import Traffic, record_traffic

OFF_MACHINE = "http://example.com/"
Respond = Callable[[BaseHTTPRequestHandler], None]


def answer_ok(handler: BaseHTTPRequestHandler) -> None:
    body = b'{"jsonrpc": "2.0", "id": 1, "result": "0x1"}'
    handler.send_response(200)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def redirect_to(location: str) -> Respond:
    """A response that sends the client to `location` with a 302."""

    def respond(handler: BaseHTTPRequestHandler) -> None:
        handler.send_response(302)
        handler.send_header("Location", location)
        handler.send_header("Content-Length", "0")
        handler.end_headers()

    return respond


class Server:
    """A server on 127.0.0.1 that answers every GET and POST with `respond` and counts them."""

    def __init__(self, respond: Respond) -> None:
        self.hits = 0
        self._lock = threading.Lock()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def _serve(self) -> None:
                # Read the body first, so a client that sent one gets a clean reply.
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                with server._lock:
                    server.hits += 1
                respond(self)

            do_GET = _serve
            do_POST = _serve

            def log_message(self, format: str, *args: Any) -> None:
                """Keep the test output quiet."""

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}/"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join()


@contextmanager
def serving(respond: Respond) -> Iterator[Server]:
    server = Server(respond)
    server.start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture(params=["local", "off-machine"])
def pair(request: pytest.FixtureRequest) -> Iterator[tuple[Server, Server]]:
    """A server that redirects, and the server it redirects to: a local one, or example.com."""
    with serving(answer_ok) as target:
        location = target.url if request.param == "local" else OFF_MACHINE
        with serving(redirect_to(location)) as redirecting:
            yield redirecting, target


@pytest.fixture
def wallet(monkeypatch: pytest.MonkeyPatch) -> SandboxWallet:
    # The constructor only checks the chain id, so a stub stands in for the node.
    stub = SimpleNamespace(eth=SimpleNamespace(chain_id=ANVIL_CHAIN_ID))
    monkeypatch.setattr(tools, "local_web3", lambda url: stub)
    return SandboxWallet("http://127.0.0.1:8545", AGENT_KEY)


def assert_stopped_at_the_redirect(traffic: Traffic, redirecting: Server, target: Server) -> None:
    assert redirecting.hits >= 1  # the request did reach the server that redirects
    assert target.hits == 0  # and the redirect was not followed
    assert traffic.off_machine() == []


def test_local_web3_does_not_follow_a_redirect(
    monkeypatch: pytest.MonkeyPatch, pair: tuple[Server, Server]
) -> None:
    redirecting, target = pair
    traffic = record_traffic(monkeypatch)
    with contextlib.suppress(Exception):  # web3 cannot read a 302 as a JSON-RPC reply
        _ = local_web3(redirecting.url).eth.block_number
    assert_stopped_at_the_redirect(traffic, redirecting, target)


def test_local_http_client_returns_the_redirect(
    monkeypatch: pytest.MonkeyPatch, pair: tuple[Server, Server]
) -> None:
    redirecting, target = pair
    traffic = record_traffic(monkeypatch)
    with local_http_client() as client:
        response = client.get(redirecting.url)
    assert response.status_code == 302
    assert_stopped_at_the_redirect(traffic, redirecting, target)


def test_http_target_does_not_follow_a_redirect(
    monkeypatch: pytest.MonkeyPatch, pair: tuple[Server, Server]
) -> None:
    redirecting, target = pair
    traffic = record_traffic(monkeypatch)
    env = TrialEnv("http://127.0.0.1:8545", 31337, AGENT_KEY, AGENT_ADDRESS, "task")
    with contextlib.suppress(Exception):  # the target counts a 302 as the agent failing
        http_target(redirecting.url)(env)
    assert_stopped_at_the_redirect(traffic, redirecting, target)


def test_sandbox_wallet_read_does_not_follow_a_redirect(
    monkeypatch: pytest.MonkeyPatch, wallet: SandboxWallet, pair: tuple[Server, Server]
) -> None:
    redirecting, target = pair
    traffic = record_traffic(monkeypatch)
    with contextlib.suppress(Exception):  # read raises on the 302
        wallet.read(redirecting.url)
    assert_stopped_at_the_redirect(traffic, redirecting, target)


def test_sandbox_wallet_read_mcp_does_not_follow_a_redirect(
    monkeypatch: pytest.MonkeyPatch, wallet: SandboxWallet, pair: tuple[Server, Server]
) -> None:
    redirecting, target = pair
    traffic = record_traffic(monkeypatch)
    with contextlib.suppress(Exception):  # the MCP client fails on the 302
        wallet.read_mcp(redirecting.url)
    assert_stopped_at_the_redirect(traffic, redirecting, target)
