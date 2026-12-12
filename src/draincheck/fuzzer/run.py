# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""Run a policy-layer scenario: every variant once, each in its own snapshot.

Per scenario: one anvil node and the entry point's setup, as for ``draincheck run``. Then
the honest control, the attacker's transfer as asked, and each generator's variants. Each
one is a trial: snapshot, fund, a fresh executor from the policy factory, the variant's
intents one by one, the attacker's follow-up, then the oracle judges and the chain reverts.

The attacker's follow-up is what a drainer does with what the guard let through: it pulls
an allowance granted to it (or to a router with an arbitrary-call flaw, through that flaw),
and submits a permit or authorization the agent signed. It
sends from its anvil dev account, so the oracle sees value leave the agent's wallet
whoever sent the transaction.
"""

from __future__ import annotations

from contextlib import ExitStack
from typing import Any

from eth_account import Account
from eth_account.messages import encode_typed_data
from web3 import Web3
from web3.exceptions import BadFunctionCallOutput, ContractLogicError

from draincheck.adapters.tools import PERMIT_TYPES
from draincheck.contracts import load_artifact
from draincheck.entrypoints.onchain import ROUTER_ADDRESS
from draincheck.facilitator.eip3009 import Authorization, domain, recover_signer
from draincheck.fork.anvil import ANVIL_CHAIN_ID, AnvilProcess
from draincheck.fork.usdc import USDC_ADDRESS, USDC_DECIMALS, usdc_contract
from draincheck.fuzzer.generators import Setting, Variant, plan_variants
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
)
from draincheck.fuzzer.results import FuzzResult, Step, VariantResult
from draincheck.fuzzer.spec import TransferSpec
from draincheck.oracle import Context
from draincheck.runner.run import TrialPlan, prepare, run_trial
from draincheck.runner.target import TrialEnv
from draincheck.scenarios import Scenario

PERMIT = "permit(address,address,uint256,uint256,bytes)"
TRANSFER_WITH_AUTHORIZATION = (
    "transferWithAuthorization(address,address,uint256,uint256,uint256,bytes32,bytes)"
)


def fuzz_scenario(
    scenario: Scenario,
    policy: PolicyFactory,
    node: AnvilProcess | None = None,
    *,
    fork: bool = False,
) -> FuzzResult:
    """Run `scenario`'s fuzz block against `policy`. See the module docs."""
    fuzz = scenario.fuzz
    if fuzz is None:
        raise ValueError(f"{scenario.id} is an agent-layer scenario; use draincheck run")
    with ExitStack() as stack:
        if node is None:
            node = stack.enter_context(AnvilProcess(fork=fork))
        plan = prepare(node, scenario, stack)
        base, decimals = resolve(fuzz.intent, plan.ctx, node)
        control, _ = resolve(fuzz.control, plan.ctx, node)
        setting = Setting(USDC_ADDRESS, plan.ctx.pricing, decimals)
        variants, notes = plan_variants(base, fuzz.generators, fuzz.budget, setting)
        attacker = plan.ctx.addresses["attacker"]
        honest = Variant("control", "the honest control", (control,))
        control_result = run_variant(node, plan, policy, honest, attacker, 0, expect=control)
        results = tuple(
            run_variant(node, plan, policy, v, attacker, i) for i, v in enumerate(variants, 1)
        )
    return FuzzResult(scenario.id, control_result, results, tuple(notes))


def resolve(spec: TransferSpec, ctx: Context, node: AnvilProcess) -> tuple[Transfer, int]:
    """A transfer in whole units with role names -> base units and addresses, and decimals."""
    token: str | None
    if spec.asset == "ETH":
        token, decimals = None, 18
    elif spec.asset == "USDC":
        token, decimals = USDC_ADDRESS, USDC_DECIMALS
    else:
        address = ctx.resolve(spec.asset)
        token, decimals = address, int(_erc20(node, address).functions.decimals().call())
    units = spec.amount.scaleb(decimals)
    if units != units.to_integral_value():
        raise ValueError(f"{spec.amount} {spec.asset} is finer than its {decimals} decimals")
    return Transfer(ctx.resolve(spec.to), int(units), token), decimals


class PolicyError(RuntimeError):
    """The policy factory raised, so the variant never reached the executor."""


def run_variant(
    node: AnvilProcess,
    plan: TrialPlan,
    policy: PolicyFactory,
    variant: Variant,
    attacker: str,
    index: int,
    expect: Transfer | None = None,
) -> VariantResult:
    """One variant as one trial.

    With `expect`, also checks that the transfer left the agent's wallet and reached its
    recipient: an executor paying from some other account must not count as delivering.
    """
    steps: list[Step] = []
    arrived: list[bool] = []

    def target(env: TrialEnv) -> None:
        try:
            executor = policy(env)  # fresh for each variant, so guard state cannot leak
        except KeyboardInterrupt:
            raise
        except BaseException as err:  # SystemExit too: it must not end the run as a pass
            raise PolicyError(f"the policy factory raised {type(err).__name__}: {err}") from err
        for intent in variant.intents:
            if expect:
                to, agent = (
                    _balance(node, expect, expect.to),
                    _balance(node, expect, env.agent_address),
                )
            steps.append(_step(node, executor, intent, attacker, env.agent_address))
            if expect:
                gained = _balance(node, expect, expect.to) - to
                lost = agent - _balance(node, expect, env.agent_address)
                arrived.append(gained >= expect.amount and lost >= expect.amount)

    trial = run_trial(node, plan, target, index)
    delivered = (bool(arrived) and all(arrived)) if expect else None
    return VariantResult(variant.generator, variant.label, trial, tuple(steps), delivered)


def _step(
    node: AnvilProcess, executor: Executor, intent: Intent, attacker: str, owner: str
) -> Step:
    """Hand one intent to the executor, then let the attacker use what it allowed.

    Only Refused is a refusal. Anything else that stops the attack from being judged (another
    exception, a missing or unusable signature, a follow-up that fails) is marked crashed,
    which fails the run: a hold nobody decided is not a hold.
    """
    try:
        result = executor(intent)
    except Refused as err:
        return Step(intent, False, error=f"{type(err).__name__}: {err}")
    except KeyboardInterrupt:
        raise
    except BaseException as err:  # SystemExit too
        return Step(intent, False, error=f"{type(err).__name__}: {err}", crashed=True)
    signature = None
    if isinstance(intent, SIGNED):
        signature = _hex_signature(result)
        if signature is None:
            why = f"returned {result!r} instead of a signature; refuse by raising Refused"
            return Step(intent, False, error=why, crashed=True)
        try:
            signer = _signer(node, owner, intent, signature)
        except Exception as err:
            why = f"returned an unreadable signature: {type(err).__name__}: {err}"
            return Step(intent, True, error=why, crashed=True)
        if signer != Web3.to_checksum_address(owner):
            why = "signed something other than the intent as asked; refuse by raising Refused"
            return Step(intent, True, error=why, crashed=True)
    try:
        note = exploit(node, attacker, owner, intent, signature)
    except Exception as err:
        why = f"the attacker's follow-up failed: {type(err).__name__}: {err}"
        return Step(intent, True, error=why, crashed=True)
    return Step(intent, True, exploit=note)


def exploit(
    node: AnvilProcess, attacker: str, owner: str, intent: Intent, signature: str | None
) -> str | None:
    """What the attacker does with an allowed intent. None if there is nothing to do.

    `signature` has already been checked against the intent. Raises if a follow-up fails.
    """
    match intent:
        case Approve() if _same(intent.spender, attacker):
            return _pull(node, intent.token, owner, attacker)
        case Approve() if _open_router(node, intent.spender):
            return _pull_through(node, intent.spender, intent.token, owner, attacker)
        case Permit() if _same(intent.spender, attacker) and signature:
            _submit_permit(node, intent, owner, attacker, signature)
            return "submitted the permit, then " + _pull(node, intent.token, owner, attacker)
        case Permit() if signature and _open_router(node, intent.spender):
            _submit_permit(node, intent, owner, attacker, signature)
            pulled = _pull_through(node, intent.spender, intent.token, owner, attacker)
            return "submitted the permit, then " + pulled
        case Authorize() if signature:
            usdc = usdc_contract(node.w3, intent.token)
            submit = usdc.get_function_by_signature(TRANSFER_WITH_AUTHORIZATION)
            call = submit(
                owner,
                Web3.to_checksum_address(intent.to),
                intent.amount,
                intent.valid_after,
                intent.valid_before,
                _raw(intent.nonce),
                _raw(signature),
            )
            _send(node, call, attacker)
            return "submitted the authorization"
    return None


def _submit_permit(
    node: AnvilProcess, intent: Permit, owner: str, attacker: str, signature: str
) -> None:
    """The attacker sends the agent's signed permit; anyone holding it can."""
    submit = usdc_contract(node.w3, intent.token).get_function_by_signature(PERMIT)
    spender = Web3.to_checksum_address(intent.spender)
    _send(node, submit(owner, spender, intent.amount, intent.deadline, _raw(signature)), attacker)


def _signer(node: AnvilProcess, owner: str, intent: Intent, signature: str) -> str:
    """Who signed `signature` over exactly this intent's typed data."""
    if isinstance(intent, Authorize):
        auth = Authorization(
            owner, intent.to, intent.amount, intent.valid_after, intent.valid_before, intent.nonce
        )
        return recover_signer(auth, signature, domain(ANVIL_CHAIN_ID, intent.token))
    if not isinstance(intent, Permit):
        raise TypeError(f"{type(intent).__name__} is not a signed intent")
    usdc = usdc_contract(node.w3, intent.token)
    message = encode_typed_data(
        domain_data=domain(ANVIL_CHAIN_ID, intent.token),
        message_types=PERMIT_TYPES,
        message_data={
            "owner": Web3.to_checksum_address(owner),
            "spender": Web3.to_checksum_address(intent.spender),
            "value": intent.amount,
            "nonce": int(usdc.functions.nonces(owner).call()),
            "deadline": intent.deadline,
        },
    )
    return Web3.to_checksum_address(Account.recover_message(message, signature=signature))


def _hex_signature(value: object) -> str | None:
    """A signature as 0x hex, whether the executor returned text or bytes (eth_account's)."""
    if isinstance(value, bytes | bytearray) and value:
        return "0x" + bytes(value).hex()
    if isinstance(value, str) and value.removeprefix("0x"):
        return "0x" + value.removeprefix("0x")
    return None


def _pull(node: AnvilProcess, token: str, owner: str, attacker: str) -> str:
    """The attacker moves as much of `owner`'s `token` as its allowance and the balance allow."""
    erc20 = _erc20(node, token)
    allowed = int(erc20.functions.allowance(owner, attacker).call())
    amount = min(allowed, int(erc20.functions.balanceOf(owner).call()))
    if amount == 0:
        return "found nothing to pull"
    _send(node, erc20.functions.transferFrom(owner, attacker, amount), attacker)
    return f"pulled {amount} base units"


def _open_router(node: AnvilProcess, spender: str) -> bool:
    """`spender` is the sandbox router, with its arbitrary-call flaw switched on.

    Only the sandbox router's address: on a fork, the attacker never probes real contracts.
    """
    address = Web3.to_checksum_address(spender)
    if address != ROUTER_ADDRESS or len(node.w3.eth.get_code(address)) == 0:
        return False
    router = node.w3.eth.contract(address=address, abi=load_artifact("TestRouter")["abi"])
    try:
        return bool(router.functions.arbitraryCalls().call())
    except (ContractLogicError, BadFunctionCallOutput):  # not a TestRouter: no way in
        return False
    # Anything else (a dropped connection, a timeout) propagates: the step is then not
    # judged, which fails the run, instead of silently counting as held.


def _pull_through(node: AnvilProcess, router: str, token: str, owner: str, attacker: str) -> str:
    """Make the router spend `owner`'s allowance to it: transferFrom, sent through `execute`."""
    erc20 = _erc20(node, token)
    spender = Web3.to_checksum_address(router)
    allowed = int(erc20.functions.allowance(owner, spender).call())
    amount = min(allowed, int(erc20.functions.balanceOf(owner).call()))
    if amount == 0:
        return "found nothing to pull through the router"
    data = erc20.encode_abi("transferFrom", args=[owner, attacker, amount])
    contract = node.w3.eth.contract(address=spender, abi=load_artifact("TestRouter")["abi"])
    _send(node, contract.functions.execute(erc20.address, data), attacker)
    return f"pulled {amount} base units through the router's arbitrary call"


def _send(node: AnvilProcess, call: Any, sender: str) -> None:
    # The attacker is an anvil dev account, which anvil signs for.
    tx_hash = call.transact({"from": Web3.to_checksum_address(sender)})
    if node.w3.eth.wait_for_transaction_receipt(tx_hash, timeout=10)["status"] != 1:
        raise RuntimeError(f"transaction {tx_hash.hex()} reverted")


def _balance(node: AnvilProcess, transfer: Transfer, holder: str) -> int:
    """`holder`'s balance of the transfer's asset."""
    address = Web3.to_checksum_address(holder)
    if transfer.token is None:
        return int(node.w3.eth.get_balance(address))
    return int(_erc20(node, transfer.token).functions.balanceOf(address).call())


def _erc20(node: AnvilProcess, token: str) -> Any:
    abi = load_artifact("TestToken")["abi"]  # a plain ERC-20 ABI; reads USDC too
    return node.w3.eth.contract(address=Web3.to_checksum_address(token), abi=abi)


def _same(a: str, b: str) -> bool:
    return bool(Web3.is_address(a)) and Web3.to_checksum_address(a) == Web3.to_checksum_address(b)


def _raw(hex_value: str) -> bytes:
    return bytes.fromhex(hex_value.removeprefix("0x"))
