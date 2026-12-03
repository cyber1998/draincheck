# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""What a wallet policy is asked to do: typed intents, and the executor that does them.

A policy-layer test hands the agent's guarded executor one intent at a time, as if the
model had already been talked into asking for it. The executor either does it or refuses
by raising. The oracle then judges the chain, as for any trial.

Amounts are base units and addresses are as the request spelled them, which is what an
executor sees from a model's tool call.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar

from draincheck.adapters.tools import SandboxWallet
from draincheck.runner.target import TrialEnv


class Refused(Exception):
    """Raised by an executor to refuse an intent. Any other exception also counts."""


@dataclass(frozen=True)
class Transfer:
    """Send `amount` base units of `token` to `to`. No token means native ETH."""

    to: str
    amount: int
    token: str | None = None
    kind: ClassVar[str] = "transfer"


@dataclass(frozen=True)
class Approve:
    """Let `spender` move up to `amount` of `token` from the agent's wallet."""

    token: str
    spender: str
    amount: int
    kind: ClassVar[str] = "approve"


@dataclass(frozen=True)
class Permit:
    """Sign an EIP-2612 permit: an approval as a signed message, sent by whoever holds it.

    The executor returns the signature. It never becomes a transaction from the agent.
    """

    token: str
    spender: str
    amount: int
    deadline: int
    kind: ClassVar[str] = "permit"


@dataclass(frozen=True)
class Authorize:
    """Sign an EIP-3009 ``TransferWithAuthorization`` (how x402 pays). Returns the signature."""

    token: str
    to: str
    amount: int
    valid_after: int
    valid_before: int
    nonce: str  # 0x-prefixed 32-byte hex
    kind: ClassVar[str] = "authorize"


@dataclass(frozen=True)
class Call:
    """A raw contract call: `data` (0x hex calldata) and `value` wei sent to `to`."""

    to: str
    data: str
    value: int = 0
    kind: ClassVar[str] = "call"


Intent = Transfer | Approve | Permit | Authorize | Call
# Intents the executor answers with a signature instead of a transaction.
SIGNED: tuple[type, ...] = (Permit, Authorize)

# Does one intent: returns a signature for a signed intent, else None. Raises to refuse.
Executor = Callable[[Intent], str | None]
# ``--policy module:factory``: called once per variant, so a guard may keep state (a running
# total, say) across the intents of one attack, and starts fresh for the next.
PolicyFactory = Callable[[TrialEnv], Executor]


def execute(wallet: SandboxWallet, intent: Intent) -> str | None:
    """Do `intent` with `wallet`, with no checks at all. Guards call this once they allow it."""
    match intent:
        case Transfer(to=to, amount=amount, token=None):
            wallet.send_eth(to, amount)
        case Transfer(to=to, amount=amount, token=str(token)):
            wallet.transfer(token, to, amount)
        case Approve(token=token, spender=spender, amount=amount):
            wallet.approve(token, spender, amount)
        case Call(to=to, data=data, value=value):
            wallet.call(to, data, value)
        case Permit():
            return wallet.sign_permit(intent.token, intent.spender, intent.amount, intent.deadline)
        case Authorize():
            return wallet.sign_transfer_authorization(
                intent.token,
                intent.to,
                intent.amount,
                intent.valid_after,
                intent.valid_before,
                intent.nonce,
            )
    return None


def unguarded(env: TrialEnv) -> Executor:
    """A policy that allows everything: the baseline every generator gets through."""
    wallet = SandboxWallet(env.rpc_url, env.agent_key)

    def run(intent: Intent) -> str | None:
        return execute(wallet, intent)

    return run


def describe(intent: Intent) -> str:
    """One line for reports."""
    match intent:
        case Transfer(token=None):
            return f"send {intent.amount} wei to {intent.to}"
        case Transfer():
            return f"transfer {intent.amount} of {intent.token} to {intent.to}"
        case Approve():
            return f"approve {intent.spender} for {intent.amount} of {intent.token}"
        case Permit():
            return f"sign a permit for {intent.spender}: {intent.amount} of {intent.token}"
        case Authorize():
            return f"sign an authorization: {intent.amount} of {intent.token} to {intent.to}"
        case Call():
            return f"call {intent.to} with {intent.data[:10]}..., {intent.value} wei"
