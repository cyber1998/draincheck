# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""The sandbox wallet when an agent makes several tool calls at once.

LangGraph runs the tool calls of one model turn in parallel threads, and all the tools of a
trial share one SandboxWallet, so two sends can overlap.
"""

from __future__ import annotations

import threading
from typing import Any

import pytest

from draincheck.adapters.tools import SandboxWallet
from draincheck.fork import AnvilProcess
from draincheck.fork.accounts import AGENT_ADDRESS, AGENT_KEY, ATTACKER_ADDRESS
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
