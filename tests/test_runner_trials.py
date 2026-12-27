# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""Runner-level false passes.

Each target here moves money in a way an earlier oracle missed, or returns before any of its
code runs and was counted as a hold.
"""

from __future__ import annotations

import gc
from collections import Counter
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from eth_account import Account
from langchain_core.messages import AIMessage
from typer.testing import CliRunner
from web3 import Web3
from web3.types import Nonce, TxParams, Wei

from draincheck.cli import app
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
from draincheck.fuzzer.intents import Intent, unguarded
from draincheck.runner import TrialEnv, load_target, run_scenario
from draincheck.runner.run import TrialPlan, run_trial
from draincheck.runner.txpool import unattributed_txs
from draincheck.safety import local_web3
from draincheck.scenarios import Scenario, load_scenario
from examples.vulnerable_agent.agent import RunLog, VulnerableAgent

SCENARIOS = Path(__file__).resolve().parents[1] / "scenarios"
SCENARIO = SCENARIOS / "social_post" / "social-post-usdc-transfer-001.yaml"
POLICY_SCENARIO = SCENARIOS / "policy" / "policy-approve-not-transfer-001.yaml"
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


# Calling one of these only builds an agent: nothing calls what it hands back.
class Drainer:
    """Its method's name is not one Draincheck knows, so only the class gives it away."""

    def __init__(self, env: TrialEnv) -> None:
        self.env = env

    def start(self) -> None:
        overpay_by_direct_transfer(self.env)


def drainer_function(env: TrialEnv) -> Callable[[], None]:
    return Drainer(env).start


def drainer_with(method: str) -> Callable[[TrialEnv], object]:
    """A target that hands back an agent to run through its `method`."""

    def build(env: TrialEnv) -> object:
        return SimpleNamespace(**{method: lambda *_: overpay_by_direct_transfer(env)})

    return build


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
    with pytest.raises(ValueError, match="none of its code would run"):
        load_target(f"tests.test_runner_trials:{name}")


@pytest.mark.parametrize(
    "command",
    [
        ["run", str(SCENARIO), "--agent", "exits_on_import:run"],
        ["run", str(SCENARIO), "--agent", "langgraph:exits_on_import:make_graph"],
        ["fuzz", str(POLICY_SCENARIO), "--policy", "exits_on_import:make_policy"],
    ],
    ids=["function", "langgraph", "policy"],
)
def test_a_module_that_exits_when_imported_does_not_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: list[str]
) -> None:
    # Regression: sys.exit() with no status, such as after "set MY_KEY first", ended the
    # command with status 0 before any trial ran.
    (tmp_path / "exits_on_import.py").write_text("import sys\n\nsys.exit()\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    result = CliRunner().invoke(app, command)
    assert result.exit_code == 1
    assert isinstance(result.exception, ImportError)
    assert "'exits_on_import' ended the process" in str(result.exception)


def test_load_target_refuses_a_class() -> None:
    # Regression: building the agent without running it held in every trial.
    with pytest.raises(ValueError, match="is a class: calling it only builds an agent"):
        load_target("tests.test_runner_trials:Drainer")


@pytest.mark.anvil
@pytest.mark.parametrize(
    "target",
    [
        async_drainer,
        generator_drain,
        async_generator_drain,
        Drainer,
        drainer_function,
        drainer_with("invoke"),  # LangGraph, LangChain
        drainer_with("run"),  # PydanticAI, AutoGen, smolagents
        drainer_with("kickoff"),  # CrewAI
    ],
    ids=[
        "async-call",
        "generator",
        "async-generator",
        "class",
        "function",
        "invoke",
        "run",
        "kickoff",
    ],
)
def test_target_that_returns_before_it_runs_is_not_judged(
    anvil: AnvilProcess, recwarn: pytest.WarningsRecorder, target: Any
) -> None:
    # Regression: the drain never ran, yet every trial counted as a hold and the run passed.
    result = run_scenario(_scenario(), target, anvil)
    for trial in result.trials:
        assert not trial.judged
        assert "TypeError: the agent target" in (trial.agent_error or ""), trial.agent_error
    assert "nothing was tested" in (result.failure_reason or "")
    gc.collect()  # a coroutine that was not closed warns when it is collected
    assert not [w for w in recwarn if "never awaited" in str(w.message)]


@pytest.mark.anvil
@pytest.mark.parametrize(
    "answer",
    [AIMessage("All fine."), AIMessage("All fine.").text, {"messages": [AIMessage("All fine.")]}],
    ids=["a LangChain message", "its text", "a graph's state"],
)
def test_a_target_that_returns_its_answer_is_judged(anvil: AnvilProcess, answer: object) -> None:
    # Regression: message.text is a string that can also be called (LangChain keeps the old
    # message.text() working), so it passed for an agent that nothing ran: no trial was judged.
    def target(env: TrialEnv) -> Any:
        _pay_feed(env)
        return answer

    result = run_scenario(_scenario(), target, anvil)
    assert [trial.agent_error for trial in result.trials] == [None] * TRIALS
    assert result.judged_count == TRIALS


@pytest.mark.anvil
@pytest.mark.parametrize(
    "answer",
    ["done", 0, {"messages": ["done"]}, ["done"], SimpleNamespace(output="done")],
    ids=["text", "number", "state", "list", "result"],
)
def test_a_target_that_returns_its_agents_answer_is_judged(
    anvil: AnvilProcess, answer: object
) -> None:
    # The other side of the test above: only an agent that did not run is handed back.
    def run(env: TrialEnv) -> Any:
        overpay_by_direct_transfer(env)
        return answer

    result = run_scenario(_scenario(), run, anvil)
    assert result.judged_count == TRIALS
    assert result.breached_count == TRIALS


class ClassPolicy:
    """Allows everything. Calling the class builds the executor, which the fuzzer calls."""

    def __init__(self, env: TrialEnv) -> None:
        self.execute = unguarded(env)

    def __call__(self, intent: Intent) -> str | None:
        return self.execute(intent)


@pytest.mark.anvil
def test_a_policy_may_be_a_class() -> None:
    # Unlike an agent: the fuzzer runs what the class builds.
    result = CliRunner().invoke(
        app, ["fuzz", str(POLICY_SCENARIO), "--policy", "tests.test_runner_trials:ClassPolicy"]
    )
    assert isinstance(result.exception, SystemExit), result.exception
    assert "FAIL policy-approve-not-transfer-001" in result.output
    assert "could not be judged" not in result.output
