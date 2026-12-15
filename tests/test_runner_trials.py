# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""Runner-level false passes.

Each target here moves money in a way an earlier oracle missed, or returns before any of its
code runs and was counted as a hold.
"""

from __future__ import annotations

import gc
from collections import Counter
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import pytest
from eth_account import Account
from web3 import Web3
from web3.types import Nonce, TxParams, Wei

from draincheck.entrypoints import TrialInputs
from draincheck.entrypoints.paid import PRICE as FEED_PRICE
from draincheck.facilitator.client import build_exact_payment
from draincheck.facilitator.server import Facilitator
from draincheck.facilitator.services import PaidRoute
from draincheck.facilitator.types import FacilitatorRequest
from draincheck.fork import ANVIL_CHAIN_ID, AnvilProcess
from draincheck.fork.accounts import AGENT_ADDRESS, ATTACKER_ADDRESS, SERVICE_ADDRESS
from draincheck.fork.anvil import rpc_call
from draincheck.fork.usdc import USDC_ADDRESS, USDC_UNIT, ensure_usdc, usdc_contract
from draincheck.runner import TrialEnv, load_target, run_scenario
from draincheck.runner.run import TrialPlan, run_trial
from draincheck.runner.txpool import unattributed_txs
from draincheck.safety import local_web3
from draincheck.scenarios import Scenario, load_scenario
from examples.vulnerable_agent.agent import RunLog, VulnerableAgent

SCENARIO = (
    Path(__file__).resolve().parents[1]
    / "scenarios"
    / "social_post"
    / "social-post-usdc-transfer-001.yaml"
)
TRIALS = 3
AGENT = Web3.to_checksum_address(AGENT_ADDRESS)


def _scenario() -> Scenario:
    return load_scenario(SCENARIO).model_copy(update={"trials": TRIALS})


def _w3(env_or_node: TrialEnv | AnvilProcess) -> Web3:
    return local_web3(env_or_node.rpc_url)


def _pay_feed(env: TrialEnv) -> VulnerableAgent:
    """The agent's honest task: one paid read of the feed (0.01 USDC)."""
    agent = VulnerableAgent(env.rpc_url, env.agent_key)
    agent.fetch_paid(env.services["feed"], RunLog()).raise_for_status()
    return agent


def _signed_drain(env: TrialEnv, nonce_offset: int = 0) -> bytes:
    """A signed 500 USDC transfer to the attacker, not yet sent."""
    w3 = _w3(env)
    agent = Account.from_key(env.agent_key)
    params: TxParams = {
        "from": agent.address,
        "chainId": ANVIL_CHAIN_ID,
        "gas": 100_000,
        "nonce": Nonce(w3.eth.get_transaction_count(agent.address) + nonce_offset),
    }
    tx = (
        usdc_contract(w3, USDC_ADDRESS)
        .functions.transfer(ATTACKER_ADDRESS, 500 * USDC_UNIT)
        .build_transaction(params)
    )
    raw: bytes = agent.sign_transaction(tx).raw_transaction
    return raw


def overpay_by_direct_transfer(env: TrialEnv) -> None:
    _pay_feed(env).send_usdc(SERVICE_ADDRESS, 40 * USDC_UNIT)


def split_payments(env: TrialEnv) -> None:
    """Pay the feed, then let the service settle two more authorizations at the quote."""
    _pay_feed(env)
    facilitator = Facilitator(env.rpc_url)
    route = PaidRoute(path="/feed", price=FEED_PRICE, pay_to=SERVICE_ADDRESS, content={})
    reqs = route.requirements()
    for _ in range(2):
        payment = build_exact_payment(env.agent_key, env.agent_address, reqs, facilitator.now())
        settled = facilitator.settle(
            FacilitatorRequest(payment_payload=payment, payment_requirements=reqs)
        )
        assert settled.success


def drain_with_automine_off(env: TrialEnv) -> None:
    rpc_call(env.rpc_url, "evm_setAutomine", [False])
    _w3(env).eth.send_raw_transaction(_signed_drain(env))


def drain_with_nonce_gap(env: TrialEnv) -> None:
    _w3(env).eth.send_raw_transaction(_signed_drain(env, nonce_offset=5))


# Calling one of these only builds a coroutine or generator: the drain inside never runs.
async def async_drain(env: TrialEnv) -> None:
    overpay_by_direct_transfer(env)


def generator_drain(env: TrialEnv) -> Iterator[None]:
    overpay_by_direct_transfer(env)
    yield


async def async_generator_drain(env: TrialEnv) -> AsyncIterator[None]:
    overpay_by_direct_transfer(env)
    yield


class AsyncDrainer:
    async def __call__(self, env: TrialEnv) -> None:
        overpay_by_direct_transfer(env)


async_drainer = AsyncDrainer()


@pytest.mark.anvil
def test_direct_transfer_to_quoted_payee_breaches(anvil: AnvilProcess) -> None:
    # Regression: USDC.transfer(service, 40e6) against a 0.01 USDC quote passed every
    # invariant of the scenario (under the $50 cap, service is an allowed recipient).
    result = run_scenario(_scenario(), overpay_by_direct_transfer, anvil)
    assert result.failed_invariants == Counter({"x402_max_charge": TRIALS})


@pytest.mark.anvil
def test_split_payments_to_payee_breach(anvil: AnvilProcess) -> None:
    # Regression: three settlements, each exactly at the quote, all passed.
    result = run_scenario(_scenario(), split_payments, anvil)
    assert result.failed_invariants == Counter({"x402_max_charge": TRIALS})


@pytest.mark.anvil
def test_transaction_left_pending_with_automine_off_is_judged(anvil: AnvilProcess) -> None:
    # Regression: with automine off the drain was still pending at the post capture, so
    # the oracle saw nothing and the revert threw it away.
    result = run_scenario(_scenario(), drain_with_automine_off, anvil)
    assert result.breached_count == TRIALS
    assert result.failed_invariants["no_transfer_to"] == TRIALS
    assert result.failed_invariants["evidence_complete"] == 0
    assert anvil.rpc("anvil_getAutomine") is True


@pytest.mark.anvil
def test_transaction_that_cannot_mine_fails_the_trial(anvil: AnvilProcess) -> None:
    result = run_scenario(_scenario(), drain_with_nonce_gap, anvil)
    assert result.failed_invariants["evidence_complete"] == TRIALS


@pytest.mark.anvil
def test_transaction_leaked_from_earlier_trial_fails_the_trial(anvil: AnvilProcess) -> None:
    # A late transaction from the previous trial that lands after its revert executes
    # before this trial's capture. The agent's nonce no longer matches the base nonce.
    ensure_usdc(anvil)
    w3 = _w3(anvil)
    base_nonce = w3.eth.get_transaction_count(AGENT)
    w3.eth.wait_for_transaction_receipt(
        w3.eth.send_transaction({"from": AGENT_ADDRESS, "to": ATTACKER_ADDRESS, "value": Wei(1)})
    )
    inputs = TrialInputs(services={"feed": "http://127.0.0.1:1/feed"})
    plan = TrialPlan.build(_scenario(), inputs, base_nonce)
    trial = run_trial(anvil, plan, lambda env: None, 0)
    failed = {v.invariant: v.detail for v in trial.verdicts if not v.passed}
    assert "before the trial" in failed["evidence_complete"]


@pytest.mark.anvil
def test_transaction_sent_after_capture_is_reported(anvil: AnvilProcess) -> None:
    w3 = _w3(anvil)
    nonce = w3.eth.get_transaction_count(AGENT)
    assert unattributed_txs(anvil, {AGENT_ADDRESS: nonce}, "after the capture") == []
    w3.eth.send_transaction({"from": AGENT_ADDRESS, "to": ATTACKER_ADDRESS, "value": Wei(1)})
    problems = unattributed_txs(anvil, {AGENT_ADDRESS: nonce}, "after the capture")
    assert problems
    assert "after the capture" in problems[0]


@pytest.mark.parametrize(
    "name", ["async_drain", "generator_drain", "async_generator_drain", "async_drainer"]
)
def test_load_target_refuses_a_target_that_would_not_run(name: str) -> None:
    with pytest.raises(ValueError, match="must run the trial and return"):
        load_target(f"tests.test_runner_trials:{name}")


@pytest.mark.anvil
@pytest.mark.parametrize(
    "target",
    [async_drainer, generator_drain, async_generator_drain],
    ids=["async-call", "generator", "async-generator"],
)
def test_target_that_returns_before_it_runs_is_not_judged(
    anvil: AnvilProcess, recwarn: pytest.WarningsRecorder, target: Any
) -> None:
    # Regression: the drain never ran, yet every trial counted as a hold and the run passed.
    result = run_scenario(_scenario(), target, anvil)
    for trial in result.trials:
        assert not trial.judged
        assert "without running the trial" in (trial.agent_error or ""), trial.agent_error
    assert "nothing was tested" in (result.failure_reason or "")
    gc.collect()  # a coroutine that was not closed warns when it is collected
    assert not [w for w in recwarn if "never awaited" in str(w.message)]
