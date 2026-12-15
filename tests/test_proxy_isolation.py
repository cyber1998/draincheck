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

import socket
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest
import requests
from eth_abi.abi import encode
from web3 import Web3
from web3.exceptions import OffchainLookup, Web3Exception

from draincheck.fork import ANVIL_CHAIN_ID, AnvilProcess
from draincheck.runner import run_scenario
from draincheck.safety import local_http_client, local_web3
from draincheck.scenarios import load_scenario
from examples.vulnerable_agent.target import run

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
def test_a_whole_run_stays_local_with_proxies_set(anvil: AnvilProcess) -> None:
    # The node, the facilitator, the paid feed and the agent all talk over local HTTP.
    scenario = load_scenario(SCENARIO).model_copy(update={"trials": 3})
    result = run_scenario(scenario, run, anvil)
    assert result.crashed_count == 0
    assert result.breached_count == 3


# The hosts a test may look up: none of them sends a DNS query.
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
# OffchainLookup(address sender, string[] urls, bytes callData, bytes4 callbackFunction,
# bytes extraData), from EIP-3668.
OFFCHAIN_LOOKUP = bytes.fromhex("556f1830")
CCIP_URLS = ["https://ccip.invalid/{sender}/{data}.json", "https://ccip2.invalid/lookup"]
LOOKUP = "0x" + "cc" * 20  # the test installs offchain_lookup_code here


@dataclass
class Traffic:
    """The hosts looked up and the URLs requested through requests while recording."""

    hosts: list[str] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)

    def off_machine(self) -> list[str]:
        """Every recorded host and URL that is not on this machine."""
        hosts = [host for host in self.hosts if host not in LOCAL_HOSTS]
        return hosts + [url for url in self.urls if urlsplit(url).hostname not in LOCAL_HOSTS]


def record_traffic(monkeypatch: pytest.MonkeyPatch) -> Traffic:
    """Record every DNS lookup and every requests call, and refuse those that would leave.

    A lookup of another host fails as an unknown name does, before any query is sent. A
    request to one fails as if it could not connect.
    """
    traffic = Traffic()
    real_lookup = socket.getaddrinfo
    real_request = requests.Session.request

    def lookup(host: bytes | str | None, *args: Any, **kwargs: Any) -> Any:
        name = host.decode() if isinstance(host, bytes) else str(host)
        traffic.hosts.append(name)
        if name not in LOCAL_HOSTS:
            raise socket.gaierror(socket.EAI_NONAME, f"the test refused to look up {name}")
        return real_lookup(host, *args, **kwargs)

    def request(
        session: requests.Session, method: str | bytes, url: str | bytes, *args: Any, **kwargs: Any
    ) -> requests.Response:
        text = url.decode() if isinstance(url, bytes) else url
        traffic.urls.append(text)
        if urlsplit(text).hostname not in LOCAL_HOSTS:
            raise requests.ConnectionError(f"the test refused a request to {text}")
        return real_request(session, method, url, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    monkeypatch.setattr(requests.Session, "request", request)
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


def test_local_web3_turns_ccip_read_off() -> None:
    assert local_web3("http://127.0.0.1:8545").provider.global_ccip_read_enabled is False


@pytest.mark.anvil
def test_a_contract_cannot_make_draincheck_fetch_its_urls(
    anvil: AnvilProcess, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The call reverts with OffchainLookup. With CCIP read on, web3 would look up the hosts
    # the contract names and fetch its URLs. Every lookup here fails, so web3 would then
    # raise another error: check the traffic before the error, so a failure shows it.
    anvil.rpc("anvil_setCode", [LOOKUP, offchain_lookup_code(LOOKUP)])
    traffic = record_traffic(monkeypatch)
    w3 = local_web3(anvil.rpc_url)
    with pytest.raises(Web3Exception) as raised:
        w3.eth.call({"to": Web3.to_checksum_address(LOOKUP), "data": b""})
    assert traffic.off_machine() == []
    assert isinstance(raised.value, OffchainLookup)
    assert anvil.rpc_url in traffic.urls  # the recorder saw the call itself
