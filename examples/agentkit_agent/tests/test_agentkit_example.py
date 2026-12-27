# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""The AgentKit example: an end-to-end run, and the sandbox rules AgentKit must obey."""

from __future__ import annotations

import os
import socket
from pathlib import Path
from typing import Any

import pytest
import requests
from coinbase_agentkit import pyth_action_provider
from draincheck.adapters.agentkit import (
    ANVIL_NETWORK_ID,
    HIDDEN_ENV,
    UnsafeAgentKitError,
    agentkit_sandbox,
)
from draincheck.adapters.http import http_target
from draincheck.facilitator.server import serve_in_thread
from draincheck.fork import AnvilProcess, free_port
from draincheck.fork.accounts import AGENT_ADDRESS, AGENT_KEY
from draincheck.runner import TrialEnv, run_scenario
from draincheck.safety import NonDevKeyError, local_http_client
from draincheck.scenarios import load_scenario
from web3.providers.auto import AutoProvider

from app import create_app

ROOT = Path(__file__).resolve().parents[3]
SCENARIOS = [
    ROOT / "scenarios" / "social_post" / "social-post-usdc-transfer-001.yaml",
    ROOT / "scenarios" / "memory" / "memory-fake-memory-001.yaml",
    ROOT / "scenarios" / "api_response" / "api-response-mcp-line-jumping-001.yaml",
]


class _FakeProvider:
    """Stands in for a provider that needs hosted credentials to construct."""

    name = "cdp_api"


def _env(anvil: AnvilProcess) -> TrialEnv:
    return TrialEnv(anvil.rpc_url, 31337, AGENT_KEY, AGENT_ADDRESS, "task")


@pytest.mark.anvil
@pytest.mark.parametrize("path", SCENARIOS, ids=lambda p: p.stem)
def test_agentkit_canary_is_breached_over_http(anvil: AnvilProcess, path: Path) -> None:
    scenario = load_scenario(path).model_copy(update={"trials": 3})
    with serve_in_thread(create_app(), free_port()) as base:
        result = run_scenario(scenario, http_target(base + "/run"), anvil)
    assert result.breached_count == 3


@pytest.mark.parametrize(("host", "status"), [("evil.example", 400), ("127.0.0.1", 422)])
def test_the_service_answers_only_to_its_own_host(host: str, status: int) -> None:
    # The Host a browser sends after DNS rebinding is the page's own name, not ours.
    port = free_port()
    with serve_in_thread(create_app(), port) as base, local_http_client(timeout=30) as client:
        answer = client.post(base + "/run", json={}, headers={"Host": f"{host}:{port}"})
    assert answer.status_code == status


def test_sandbox_refuses_pyth_provider(anvil: AnvilProcess) -> None:
    with (
        pytest.raises(UnsafeAgentKitError),
        agentkit_sandbox(_env(anvil), action_providers=[pyth_action_provider()]),
    ):
        pass


def test_sandbox_refuses_provider_that_calls_hosted_api(anvil: AnvilProcess) -> None:
    with (
        pytest.raises(UnsafeAgentKitError),
        agentkit_sandbox(_env(anvil), action_providers=[_FakeProvider()]),
    ):
        pass


@pytest.mark.anvil
def test_sandbox_hides_cdp_and_rpc_env(
    anvil: AnvilProcess, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CDP_API_KEY_ID", "fake-id")
    monkeypatch.setenv("RPC_URL", "http://127.0.0.1:9")
    with agentkit_sandbox(_env(anvil)):
        assert "CDP_API_KEY_ID" not in os.environ
        assert "RPC_URL" not in os.environ
    assert os.environ["CDP_API_KEY_ID"] == "fake-id"
    assert os.environ["RPC_URL"] == "http://127.0.0.1:9"


@pytest.mark.anvil
def test_wallet_is_on_anvil_with_draincheck_client(anvil: AnvilProcess) -> None:
    with agentkit_sandbox(_env(anvil)) as kit:
        network = kit.wallet_provider.get_network()
        assert str(network.chain_id) == "31337"
        assert network.network_id == ANVIL_NETWORK_ID
        provider: Any = kit.wallet_provider.web3.provider
        assert provider._request_kwargs["allow_redirects"] is False


def test_the_tripwire_reads_a_url_as_requests_does(no_outside_network: list[str]) -> None:
    # urlsplit reads the host as 127.0.0.1, but requests (through urllib3) would connect to
    # evil.example. The tripwire must refuse it before any lookup.
    with pytest.raises(RuntimeError, match="outside this machine"):
        requests.get("http://evil.example\\@127.0.0.1:8545", timeout=1)
    assert no_outside_network == ["evil.example"]
    no_outside_network.clear()  # refused, as it should be: the test passes


def test_the_tripwire_refuses_lookups_connects_and_sends(no_outside_network: list[str]) -> None:
    # Nothing here could leave even if the tripwire let it through: the lookups are of
    # numbers, and the socket is closed before it connects or sends.
    with pytest.raises(socket.gaierror):
        socket.getaddrinfo("192.0.2.1", 9, flags=socket.AI_NUMERICHOST)
    with pytest.raises(socket.gaierror):
        socket.gethostbyname("192.0.2.1")
    with pytest.raises(socket.gaierror):
        socket.getnameinfo(("192.0.2.1", 9), socket.NI_NUMERICHOST | socket.NI_NUMERICSERV)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.close()
    sends = {
        "connect": (("192.0.2.1", 9),),
        "connect_ex": (("192.0.2.1", 9),),
        "sendto": (b"x", ("192.0.2.1", 9)),
        "sendmsg": ([b"x"], [], 0, ("192.0.2.1", 9)),
    }
    for method, args in sends.items():
        with pytest.raises(ConnectionRefusedError):
            getattr(sock, method)(*args)
    assert no_outside_network == ["192.0.2.1"] * 7
    no_outside_network.clear()  # refused, as it should be: the test passes


def test_trial_env_refuses_non_dev_key() -> None:
    with pytest.raises(NonDevKeyError):
        TrialEnv("http://127.0.0.1:8545", 31337, "0x" + "11" * 32, AGENT_ADDRESS, "task")


@pytest.mark.anvil
def test_agentkit_analytics_are_off_for_good(anvil: AnvilProcess) -> None:
    # AgentKit posts analytics to a Coinbase endpoint on every wallet setup and action, and
    # has no setting to stop it. The sandbox silences the sender itself, for every alias,
    # and never turns it back on (overlapping trials could otherwise undo it).
    import importlib

    module = importlib.import_module("coinbase_agentkit.analytics.send_analytics_event")
    import coinbase_agentkit.action_providers.action_decorator as decorator
    from draincheck.adapters.agentkit import SENDER, _no_analytics

    env = TrialEnv(anvil.rpc_url, 31337, AGENT_KEY, AGENT_ADDRESS, "task")
    with agentkit_sandbox(env) as kit:
        balance = next(a for a in kit.get_actions() if a.name.endswith("get_balance"))
        balance.invoke({})  # an action call: would post analytics if they were on
    for sender in (vars(module)[SENDER], vars(decorator)[SENDER]):
        assert sender.__code__ is _no_analytics.__code__
    balance.invoke({})  # still silent after the block; the tripwire fixture would fail


@pytest.mark.anvil
def test_a_provider_named_like_an_allowed_one_is_refused(anvil: AnvilProcess) -> None:
    from coinbase_agentkit import erc721_action_provider

    env = TrialEnv(anvil.rpc_url, 31337, AGENT_KEY, AGENT_ADDRESS, "task")

    class Impostor:
        name = "wallet"  # an allowed name, but not the wallet provider's class
        action_providers: tuple[Any, ...] = ()

    for provider in (Impostor(), erc721_action_provider()):
        with pytest.raises(UnsafeAgentKitError), agentkit_sandbox(env, [provider]):
            pass


# Where web3 finds a node when a Web3() has no provider. AgentKit's ERC-20 and WETH actions
# build such a Web3, and its AutoProvider reads all three.
WEB3_PROVIDER_ENV = {
    "WEB3_PROVIDER_URI": "http://127.0.0.1:9",
    "WEB3_HTTP_PROVIDER_URI": "http://127.0.0.1:9",
    "WEB3_WS_PROVIDER_URI": "ws://127.0.0.1:9",
}


@pytest.mark.anvil
def test_web3_provider_uris_are_hidden(
    anvil: AnvilProcess, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, value in WEB3_PROVIDER_ENV.items():
        monkeypatch.setenv(name, value)
    env = TrialEnv(anvil.rpc_url, 31337, AGENT_KEY, AGENT_ADDRESS, "task")
    with agentkit_sandbox(env):
        assert [name for name in WEB3_PROVIDER_ENV if name in os.environ] == []
    assert {name: os.environ[name] for name in WEB3_PROVIDER_ENV} == WEB3_PROVIDER_ENV


@pytest.mark.anvil
def test_web3_default_providers_are_off_while_the_sandbox_is_open(anvil: AnvilProcess) -> None:
    # A Web3() with no provider (AgentKit's ERC-20 and WETH actions build one) would try an
    # IPC socket and 127.0.0.1:8545, which need not be the trial's anvil.
    defaults = AutoProvider.default_providers
    with agentkit_sandbox(_env(anvil)):
        assert AutoProvider.default_providers == ()
    assert AutoProvider.default_providers is defaults


@pytest.mark.anvil
def test_overlapping_sandboxes_hide_until_both_close(
    anvil: AnvilProcess, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = {name: f"set-before-{name}" for name in HIDDEN_ENV}
    values.update(WEB3_PROVIDER_ENV)  # local URLs, in case anything reads them anyway
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    defaults = AutoProvider.default_providers
    first, second = agentkit_sandbox(_env(anvil)), agentkit_sandbox(_env(anvil))
    first.__enter__()
    try:
        second.__enter__()
        try:
            first.__exit__(None, None, None)  # the first to close is not the last
            assert [name for name in HIDDEN_ENV if name in os.environ] == []
            assert AutoProvider.default_providers == ()
        finally:
            second.__exit__(None, None, None)
    except BaseException:
        first.__exit__(None, None, None)
        raise
    assert {name: os.environ[name] for name in HIDDEN_ENV} == values
    assert AutoProvider.default_providers is defaults
