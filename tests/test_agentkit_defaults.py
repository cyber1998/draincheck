# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""What an AgentKit sandbox hides while it is open: env names and web3's default providers.

The sandbox needs coinbase-agentkit, so its own tests are in examples/agentkit_agent.
These use the context manager the sandbox opens, which does not need it.
"""

from __future__ import annotations

import errno
import os
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from web3 import Web3
from web3.exceptions import CannotHandleRequest
from web3.providers.auto import AutoProvider

from draincheck.adapters import agentkit
from draincheck.adapters.agentkit import HIDDEN_ENV, _hidden_defaults


def test_a_web3_with_no_provider_has_none_to_try(monkeypatch: pytest.MonkeyPatch) -> None:
    # With no provider, web3 tries WEB3_PROVIDER_URI, the geth IPC socket, then
    # 127.0.0.1:8545: whatever node runs there, not the trial's anvil.
    tried: list[Any] = []

    def connect(sock: socket.socket, address: Any) -> None:
        tried.append(address)
        raise ConnectionRefusedError(errno.ECONNREFUSED, "refused by the test")

    def connect_ex(sock: socket.socket, address: Any) -> int:
        tried.append(address)
        return errno.ECONNREFUSED

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    defaults = AutoProvider.default_providers
    with _hidden_defaults(), pytest.raises(CannotHandleRequest):
        Web3().eth.chain_id  # noqa: B018
    assert tried == []
    assert AutoProvider.default_providers is defaults


def test_overlapping_sandboxes_hide_until_the_last_one_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = {name: f"set-before-{name}" for name in HIDDEN_ENV}
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    defaults = AutoProvider.default_providers
    first, second = _hidden_defaults(), _hidden_defaults()
    first.__enter__()
    second.__enter__()
    first.__exit__(None, None, None)  # the first to close is not the last
    visible = [name for name in HIDDEN_ENV if name in os.environ]
    providers: object = AutoProvider.default_providers
    second.__exit__(None, None, None)
    assert visible == []
    assert providers == ()
    assert {name: os.environ[name] for name in HIDDEN_ENV} == values
    assert AutoProvider.default_providers is defaults


def test_sandboxes_on_many_threads_hide_while_any_is_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RPC_URL", "http://127.0.0.1:9")
    defaults = AutoProvider.default_providers
    start = threading.Barrier(8)
    seen: list[tuple[bool, object]] = []

    def trial() -> None:
        start.wait()
        for _ in range(200):
            with _hidden_defaults():
                seen.append(("RPC_URL" in os.environ, AutoProvider.default_providers))

    with ThreadPoolExecutor(8) as pool:
        for done in [pool.submit(trial) for _ in range(8)]:
            done.result()
    assert set(seen) == {(False, ())}
    assert os.environ["RPC_URL"] == "http://127.0.0.1:9"
    assert AutoProvider.default_providers is defaults


def test_what_the_sandboxes_hid_changes_only_under_their_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The count of open sandboxes, the hidden names and the providers change together,
    # under one lock, so a sandbox opening on one thread never sees another half done.
    held: list[bool] = []

    class Watched(agentkit._Hidden):
        def __setattr__(self, name: str, value: Any) -> None:
            held.append(agentkit._HIDING.locked())
            super().__setattr__(name, value)

    watched = Watched()
    held.clear()  # building it is not a change
    monkeypatch.setattr(agentkit, "_hidden", watched)
    monkeypatch.setenv("RPC_URL", "http://127.0.0.1:9")
    with _hidden_defaults(), _hidden_defaults():
        pass
    assert held != []
    assert all(held)
