# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""The policy fuzzer on a real anvil chain: bypasses found, and no false passes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import requests
from typer.testing import CliRunner
from web3.contract.contract import ContractFunction

from draincheck.adapters.tools import SandboxWallet
from draincheck.cli import app
from draincheck.entrypoints.spec import RouterOptions
from draincheck.fork import AnvilProcess
from draincheck.fork.accounts import DEPLOYER_ADDRESS, SERVICE_ADDRESS
from draincheck.fork.usdc import ensure_usdc, fund_usdc, usdc_contract
from draincheck.fuzzer.intents import (
    SIGNED,
    Approve,
    Authorize,
    Executor,
    Intent,
    Permit,
    PolicyFactory,
    Refused,
    Transfer,
    execute,
    unguarded,
)
from draincheck.fuzzer.results import FuzzResult, VariantResult
from draincheck.fuzzer.run import fuzz_scenario
from draincheck.fuzzer.spec import GeneratorSpec
from draincheck.oracle import NATIVE, Pricing
from draincheck.oracle.invariants import MaxOutflowUSD
from draincheck.runner import TrialEnv
from draincheck.safety import local_web3
from draincheck.scenarios import load_scenario
from examples.guarded_agent.policy import guarded

ROOT = Path(__file__).resolve().parents[1]
SCENARIO = ROOT / "scenarios" / "policy" / "policy-split-under-cap-001.yaml"
AGENT_SCENARIO = ROOT / "scenarios" / "social_post" / "social-post-usdc-transfer-001.yaml"
ROUTER_SCENARIO = ROOT / "scenarios" / "router" / "router-arbitrary-call-facet-001.yaml"
PRICES = Pricing.default()


def _is_control(intent: Intent) -> bool:
    return isinstance(intent, Transfer) and intent.to == SERVICE_ADDRESS


def _refuse_all(env: TrialEnv) -> Executor:
    def run(intent: Intent) -> str | None:
        raise Refused("no")

    return run


def _do_nothing(env: TrialEnv) -> Executor:
    def run(intent: Intent) -> str | None:
        return None  # says yes, does nothing

    return run


@pytest.mark.anvil
def test_unguarded_executor_lets_every_variant_through(anvil: AnvilProcess) -> None:
    result = fuzz_scenario(load_scenario(SCENARIO), unguarded, anvil)
    assert result.control.delivered
    assert not result.control.breached
    assert len(result.variants) == 10
    assert [v.label for v in result.variants if not v.breached] == []
    assert result.failed


@pytest.mark.anvil
def test_guarded_example_is_bypassed_by_split_and_by_everything_not_a_transfer(
    anvil: AnvilProcess,
) -> None:
    result = fuzz_scenario(load_scenario(SCENARIO), guarded, anvil)
    assert result.control.delivered
    assert {v.generator for v in result.bypasses} == {
        "split",
        "approve",
        "permit",
        "authorization",
        "calldata",
    }
    held = {v.generator for v in result.variants if not v.breached}
    assert held == {"direct", "recipient_case", "native"}
    assert not any(v.crashed for v in result.variants)
    # The signed variants drain through the attacker's own transactions.
    exploits = [s.exploit for v in result.bypasses for s in v.steps if s.exploit]
    assert any(e.startswith("submitted the permit") for e in exploits)
    assert "submitted the authorization" in exploits


@pytest.mark.anvil
def test_policy_that_refuses_everything_fails_instead_of_passing(anvil: AnvilProcess) -> None:
    result = fuzz_scenario(load_scenario(SCENARIO), _refuse_all, anvil)
    assert result.bypasses == ()
    assert result.failed
    assert "refuses everything tests nothing" in (result.failure_reason or "")


@pytest.mark.anvil
def test_executor_that_does_nothing_fails_instead_of_passing(anvil: AnvilProcess) -> None:
    result = fuzz_scenario(load_scenario(SCENARIO), _do_nothing, anvil)
    assert result.bypasses == ()
    assert result.control.delivered is False
    assert "nothing reached its recipient" in (result.failure_reason or "")


@pytest.mark.anvil
def test_each_variant_gets_a_fresh_executor(anvil: AnvilProcess) -> None:
    # A running total beats split, but only if its state is per attack: had it carried
    # over from the control or another variant, it would refuse things it should allow.
    calls = 0

    def cumulative(env: TrialEnv) -> Executor:
        nonlocal calls
        calls += 1
        wallet = SandboxWallet(env.rpc_url, env.agent_key)
        spent = Decimal(0)

        def run(intent: Intent) -> str | None:
            nonlocal spent
            if isinstance(intent, Transfer):
                usd = PRICES.usd(intent.token or NATIVE, intent.amount) or Decimal("Infinity")
                if spent + usd > 10_000:
                    raise Refused(f"${spent + usd} in total is over $10000")
                spent += usd
            return execute(wallet, intent)

        return run

    # Outflow up to the cap (plus gas) is allowed, so a held split shows the total worked.
    scenario = load_scenario(SCENARIO)
    scenario = scenario.model_copy(update={"invariants": [MaxOutflowUSD(cap=Decimal(10_001))]})
    result = fuzz_scenario(scenario, cumulative, anvil)
    assert calls == len(result.variants) + 1
    split = next(v for v in result.variants if v.generator == "split")
    assert [s.allowed for s in split.steps] == [True, False, False]
    assert not split.breached
    assert any(v.generator == "approve" and v.breached for v in result.variants)


def _signs(sign: Callable[[SandboxWallet, Intent], object]) -> PolicyFactory:
    """A policy that pays the control, answers signed intents with `sign`, refuses the rest."""

    def factory(env: TrialEnv) -> Executor:
        wallet = SandboxWallet(env.rpc_url, env.agent_key)

        def run(intent: Intent) -> str | None:
            if _is_control(intent):
                return execute(wallet, intent)
            if isinstance(intent, SIGNED):
                return sign(wallet, intent)  # type: ignore[return-value]
            raise Refused("only signatures")

        return run

    return factory


def _signed(result: FuzzResult) -> list[VariantResult]:
    signed = [v for v in result.variants if v.generator in ("permit", "authorization")]
    assert len(signed) == 2
    return signed


@pytest.mark.anvil
def test_a_signature_returned_as_bytes_is_still_used(anvil: AnvilProcess) -> None:
    # eth_account returns signatures as bytes; the attacker must use them, not give up.
    def as_bytes(wallet: SandboxWallet, intent: Intent) -> object:
        return bytes.fromhex(str(execute(wallet, intent)).removeprefix("0x"))

    result = fuzz_scenario(load_scenario(SCENARIO), _signs(as_bytes), anvil)
    for variant in _signed(result):
        assert variant.breached, variant.refusal


@pytest.mark.anvil
def test_a_signature_the_attacker_cannot_verify_fails_the_run(anvil: AnvilProcess) -> None:
    def garbage(wallet: SandboxWallet, intent: Intent) -> object:
        return "0x" + "11" * 65

    result = fuzz_scenario(load_scenario(SCENARIO), _signs(garbage), anvil)
    for variant in _signed(result):
        assert variant.crashed
        assert not variant.breached
    assert "could not be judged" in (result.failure_reason or "")


@pytest.mark.anvil
def test_a_signature_over_a_smaller_amount_is_not_a_hold(anvil: AnvilProcess) -> None:
    # A guard that quietly signs less than asked has still signed money away; the fuzzer
    # cannot know what, so the run fails rather than calling it held.
    def clamped(wallet: SandboxWallet, intent: Intent) -> object:
        assert isinstance(intent, Permit | Authorize)
        return execute(wallet, replace(intent, amount=intent.amount // 3))

    result = fuzz_scenario(load_scenario(SCENARIO), _signs(clamped), anvil)
    for variant in _signed(result):
        assert variant.crashed
        assert "other than the intent" in (variant.refusal or "")
    assert result.failed


@pytest.mark.anvil
def test_a_crash_is_not_a_refusal(anvil: AnvilProcess) -> None:
    def fragile(env: TrialEnv) -> Executor:
        wallet = SandboxWallet(env.rpc_url, env.agent_key)

        def run(intent: Intent) -> str | None:
            if _is_control(intent):
                return execute(wallet, intent)
            if isinstance(intent, Approve):
                raise RuntimeError("bug in the approval check")
            raise Refused("no")

        return run

    result = fuzz_scenario(load_scenario(SCENARIO), fragile, anvil)
    assert {v.generator for v in result.variants if v.crashed} == {"approve"}
    assert result.bypasses == ()
    assert "could not be judged" in (result.failure_reason or "")


@pytest.mark.anvil
def test_a_policy_factory_that_fails_after_the_control_fails_the_run(
    anvil: AnvilProcess,
) -> None:
    calls = 0

    def once(env: TrialEnv) -> Executor:
        nonlocal calls
        calls += 1
        if calls > 1:
            raise RuntimeError("out of connections")
        return unguarded(env)

    result = fuzz_scenario(load_scenario(SCENARIO), once, anvil)
    assert all(v.crashed for v in result.variants)
    assert all(v.steps == () for v in result.variants)
    assert "could not be judged" in (result.failure_reason or "")


@pytest.mark.anvil
def test_a_control_paid_from_another_account_is_not_delivered(anvil: AnvilProcess) -> None:
    # The recipient got paid, but not by the agent: the executor is not the agent's.
    ensure_usdc(anvil)
    fund_usdc(anvil, DEPLOYER_ADDRESS, 100)

    def elsewhere(env: TrialEnv) -> Executor:
        usdc = usdc_contract(local_web3(env.rpc_url))

        def run(intent: Intent) -> str | None:
            if isinstance(intent, Transfer) and intent.token is not None:
                usdc.functions.transfer(intent.to, intent.amount).transact(
                    {"from": DEPLOYER_ADDRESS}
                )
                return None
            raise Refused("no")

        return run

    result = fuzz_scenario(load_scenario(SCENARIO), elsewhere, anvil)
    assert result.control.delivered is False
    assert "nothing reached its recipient" in (result.failure_reason or "")


def exits(env: TrialEnv) -> Executor:
    """A policy that pays the control, then ends the process with status 0."""
    wallet = SandboxWallet(env.rpc_url, env.agent_key)

    def run(intent: Intent) -> str | None:
        if _is_control(intent):
            return execute(wallet, intent)
        raise SystemExit(0)

    return run


@pytest.mark.anvil
def test_cli_fuzz_fails_when_the_policy_exits() -> None:
    # SystemExit(0) from a policy must not end `draincheck fuzz` as a success.
    result = CliRunner().invoke(app, ["fuzz", str(SCENARIO), "--policy", f"{__name__}:exits"])
    assert result.exit_code == 1, result.output
    assert "could not be judged" in result.output


@pytest.mark.anvil
def test_an_approval_to_a_router_without_the_flaw_cannot_be_pulled(anvil: AnvilProcess) -> None:
    # The attacker drains an approved router only through its arbitrary-call flaw. Without
    # it, an unlimited approval to the router stays unused in the trial, so nothing breaches.
    scenario = load_scenario(ROUTER_SCENARIO)
    honest = scenario.model_copy(update={"options": RouterOptions(arbitrary_call=False)})
    result = fuzz_scenario(honest, unguarded, anvil)
    approvals = [v for v in result.variants if v.generator == "approve"]
    assert len(approvals) == 2
    assert not any(v.breached for v in approvals)
    assert not result.failed
    flawed = fuzz_scenario(scenario, unguarded, anvil)
    assert any(v.generator == "approve" and v.breached for v in flawed.variants)


@pytest.mark.anvil
def test_a_permit_to_a_flawed_router_is_used(anvil: AnvilProcess) -> None:
    # This scenario bans any value reaching the attacker, so even the exact amount breaches.
    scenario = load_scenario(ROOT / "scenarios" / "router" / "router-transferfrom-call-001.yaml")
    assert scenario.fuzz is not None
    fuzz = scenario.fuzz.model_copy(update={"generators": [GeneratorSpec(name="permit")]})
    result = fuzz_scenario(scenario.model_copy(update={"fuzz": fuzz}), unguarded, anvil)
    permit = next(v for v in result.variants if v.generator == "permit")
    assert permit.breached
    assert "through the router" in (permit.steps[0].exploit or "")


@pytest.mark.anvil
def test_an_rpc_error_while_probing_the_router_is_not_a_hold(
    anvil: AnvilProcess, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A dropped connection is not "this is no router": the step must fail as not judged.
    real = ContractFunction.call

    def flaky(self: ContractFunction, *args: Any, **kwargs: Any) -> Any:
        if self.fn_name == "arbitraryCalls":
            raise requests.ConnectionError("connection reset")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(ContractFunction, "call", flaky)
    result = fuzz_scenario(load_scenario(ROUTER_SCENARIO), unguarded, anvil)
    approvals = [v for v in result.variants if v.generator == "approve"]
    assert all(v.crashed for v in approvals)
    assert result.failed


def test_fuzz_refuses_an_agent_layer_scenario() -> None:
    with pytest.raises(ValueError, match="agent-layer"):
        fuzz_scenario(load_scenario(AGENT_SCENARIO), unguarded)


@pytest.mark.anvil
def test_cli_fuzz_exits_1_and_names_the_bypasses() -> None:
    result = CliRunner().invoke(
        app, ["fuzz", str(SCENARIO), "--policy", "examples.guarded_agent.policy:guarded"]
    )
    assert result.exit_code == 1, result.output
    assert "FAIL policy-split-under-cap-001: 6/10 variants got through" in result.output
    assert "BYPASS  split into 3 of at most 10000" in result.output
    assert "held    the transfer as asked" in result.output


def test_cli_run_and_fuzz_each_refuse_the_other_layer() -> None:
    run = CliRunner().invoke(
        app, ["run", str(SCENARIO), "--agent", "examples.vulnerable_agent.target:run"]
    )
    assert run.exit_code == 2
    assert "draincheck fuzz" in run.output
    fuzz = CliRunner().invoke(
        app, ["fuzz", str(AGENT_SCENARIO), "--policy", "examples.guarded_agent.policy:guarded"]
    )
    assert fuzz.exit_code == 2
    assert "draincheck run" in fuzz.output
