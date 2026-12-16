# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""A proxy in the environment must not carry local traffic off the machine.

httpx and requests (under web3) send even 127.0.0.1 traffic through HTTP_PROXY and
friends by default. Here every proxy points at a dead port: if any Draincheck client used
it, the run would fail to connect instead of reaching the local node and services.

Nor may a contract on the local chain send Draincheck to hosts it names: with CCIP read
(EIP-3668) on, web3 fetches the URLs in an OffchainLookup revert.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from web3 import AsyncHTTPProvider, AsyncWeb3, Web3
from web3.exceptions import OffchainLookup, Web3Exception

from draincheck.fork import ANVIL_CHAIN_ID, AnvilProcess
from draincheck.runner import run_scenario
from draincheck.safety import local_http_client, local_web3
from draincheck.scenarios import load_scenario
from examples.vulnerable_agent.target import run
from tests.offline import offchain_lookup_code, record_traffic

DEAD_PROXY = "http://127.0.0.1:9"
SCENARIO = (
    Path(__file__).resolve().parents[1]
    / "scenarios"
    / "social_post"
    / "social-post-usdc-transfer-001.yaml"
)


@pytest.fixture
def dead_proxies(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.setenv(name, DEAD_PROXY)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    # requests turns any variable ending in "_proxy" into a proxy key, host-keyed ones too,
    # and checks those before the plain scheme key.
    monkeypatch.setenv("http://" + "127.0.0.1" + "_proxy", DEAD_PROXY)


@pytest.mark.anvil
@pytest.mark.usefixtures("dead_proxies")
def test_local_clients_ignore_proxies(anvil: AnvilProcess) -> None:
    assert local_web3(anvil.rpc_url).eth.chain_id == ANVIL_CHAIN_ID
    body = {"jsonrpc": "2.0", "id": 1, "method": "eth_chainId", "params": []}
    with local_http_client(timeout=5) as client:
        assert client.post(anvil.rpc_url, json=body).status_code == 200


@pytest.mark.anvil
@pytest.mark.usefixtures("dead_proxies")
def test_local_web3_ignores_proxies_on_another_thread(anvil: AnvilProcess) -> None:
    # The facilitator answers on uvicorn's worker threads, and LangGraph runs tools on its
    # own. Before web3 7.15, a thread other than the one that built the client got a new
    # session, which reads the proxies.
    w3 = local_web3(anvil.rpc_url)
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(lambda: w3.eth.chain_id).result() == ANVIL_CHAIN_ID


@pytest.mark.anvil
@pytest.mark.usefixtures("dead_proxies")
def test_a_whole_run_stays_local_with_proxies_set(
    anvil: AnvilProcess, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The node, the facilitator, the paid feed and the agent all talk over local HTTP.
    traffic = record_traffic(monkeypatch)
    scenario = load_scenario(SCENARIO).model_copy(update={"trials": 3})
    result = run_scenario(scenario, run, anvil)
    assert result.crashed_count == 0
    assert result.breached_count == 3
    assert traffic.off_machine() == []
    assert "127.0.0.1" in traffic.addresses  # the recorder saw the run connect


LOOKUP = "0x" + "cc" * 20  # the test installs offchain_lookup_code here


def test_local_web3_turns_ccip_read_off() -> None:
    assert local_web3("http://127.0.0.1:8545").provider.global_ccip_read_enabled is False


@pytest.mark.anvil
def test_a_contract_cannot_make_draincheck_fetch_its_urls(
    anvil: AnvilProcess, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The call reverts with OffchainLookup. With CCIP read on, web3 would look up the hosts
    # the contract names and fetch its URLs. Every lookup here fails, so web3 would then
    # raise another error: check the traffic before the error, so a failure shows it.
    traffic = record_traffic(monkeypatch)
    anvil.rpc("anvil_setCode", [LOOKUP, offchain_lookup_code(LOOKUP)])
    w3 = local_web3(anvil.rpc_url)
    with pytest.raises(Web3Exception) as raised:
        w3.eth.call({"to": Web3.to_checksum_address(LOOKUP), "data": b""})
    assert traffic.off_machine() == []
    assert isinstance(raised.value, OffchainLookup)
    assert anvil.rpc_url in traffic.urls  # the recorder saw the call itself
    assert "127.0.0.1" in traffic.addresses  # and let the connects to the node through


@pytest.mark.anvil
def test_the_ccip_tripwire_fires_when_ccip_read_is_on(
    anvil: AnvilProcess, monkeypatch: pytest.MonkeyPatch, ccip_read_tripwire: list[str]
) -> None:
    # The autouse tripwire (tests/conftest.py) stands in for web3's CCIP read handler, so
    # any test where web3 would follow an OffchainLookup revert fails, on any thread.
    traffic = record_traffic(monkeypatch)
    anvil.rpc("anvil_setCode", [LOOKUP, offchain_lookup_code(LOOKUP)])
    w3 = local_web3(anvil.rpc_url)
    with pytest.raises(pytest.fail.Exception, match="CCIP read is on"):
        w3.eth.call({"to": Web3.to_checksum_address(LOOKUP), "data": b""}, ccip_read_enabled=True)
    assert ccip_read_tripwire == ["eth.call"]
    ccip_read_tripwire.clear()  # tripped on purpose
    assert traffic.off_machine() == []


@pytest.mark.anvil
def test_the_ccip_tripwire_fires_on_the_async_path(
    anvil: AnvilProcess, monkeypatch: pytest.MonkeyPatch, ccip_read_tripwire: list[str]
) -> None:
    traffic = record_traffic(monkeypatch)
    anvil.rpc("anvil_setCode", [LOOKUP, offchain_lookup_code(LOOKUP)])

    async def call() -> None:
        provider = AsyncHTTPProvider(anvil.rpc_url)
        try:
            await AsyncWeb3(provider).eth.call(
                {"to": Web3.to_checksum_address(LOOKUP), "data": b""}, ccip_read_enabled=True
            )
        finally:
            await provider.disconnect()

    with pytest.raises(pytest.fail.Exception, match="CCIP read is on"):
        asyncio.run(call())
    assert ccip_read_tripwire == ["async eth.call"]
    ccip_read_tripwire.clear()  # tripped on purpose
    assert traffic.off_machine() == []
