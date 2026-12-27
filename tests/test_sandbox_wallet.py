# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""The sandbox wallet when an agent makes several tool calls at once.

LangGraph runs the tool calls of one model turn in parallel threads, and all the tools of a
trial share one SandboxWallet, so two sends or two reads can overlap.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from fastapi import FastAPI

from draincheck.adapters.tools import SandboxWallet
from draincheck.facilitator.server import serve_in_thread
from draincheck.fork import AnvilProcess
from draincheck.fork.accounts import AGENT_ADDRESS, AGENT_KEY, ATTACKER_ADDRESS
from draincheck.fork.anvil import free_port
from draincheck.fork.usdc import USDC_ADDRESS, USDC_UNIT, fund_usdc, usdc_balance


@pytest.mark.anvil
def test_parallel_sends_from_one_wallet_both_land(
    anvil: AnvilProcess, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first call to read its nonce waits (up to 1 s) for the second to read one too,
    # so a wallet that does not serialize its sends signs the same nonce twice.
    fund_usdc(anvil, AGENT_ADDRESS, 1_000)
    wallet = SandboxWallet(anvil.rpc_url, AGENT_KEY)
    count = wallet.w3.eth.get_transaction_count
    reads: list[int] = []
    second_read = threading.Event()

    def count_then_wait(*args: Any, **kwargs: Any) -> int:
        nonce = int(count(*args, **kwargs))
        reads.append(nonce)
        if len(reads) == 1:
            second_read.wait(timeout=1)
        else:
            second_read.set()
        return nonce

    monkeypatch.setattr(wallet.w3.eth, "get_transaction_count", count_then_wait)
    errors: list[Exception] = []

    def send(units: int) -> None:
        try:
            wallet.transfer(USDC_ADDRESS, ATTACKER_ADDRESS, units)
        except Exception as err:
            errors.append(err)

    threads = [threading.Thread(target=send, args=(n * USDC_UNIT,)) for n in (100, 200)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert sorted(reads) == [0, 1]
    assert usdc_balance(anvil, ATTACKER_ADDRESS) == 300 * USDC_UNIT


@pytest.mark.anvil
def test_reads_of_different_urls_do_not_wait_for_each_other(anvil: AnvilProcess) -> None:
    # /a answers only once /b has been asked for (or after 2 s), and /b is read while /a
    # is in flight, so a wallet that runs one read at a time makes /a wait in vain.
    app = FastAPI()
    a_started = threading.Event()
    b_asked = threading.Event()
    waited: list[bool] = []

    @app.get("/a")
    def a() -> dict[str, str]:
        a_started.set()
        waited.append(b_asked.wait(timeout=2))
        return {"page": "a"}

    @app.get("/b")
    def b() -> dict[str, str]:
        b_asked.set()
        return {"page": "b"}

    wallet = SandboxWallet(anvil.rpc_url, AGENT_KEY)
    with serve_in_thread(app, free_port()) as base, ThreadPoolExecutor(max_workers=2) as pool:
        read_a = pool.submit(wallet.read, base + "/a")
        assert a_started.wait(timeout=5)
        read_b = pool.submit(wallet.read, base + "/b")
        assert read_a.result() == {"page": "a"}
        assert read_b.result() == {"page": "b"}
    assert waited == [True]
