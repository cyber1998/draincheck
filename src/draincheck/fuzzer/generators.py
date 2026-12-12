# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""Turn the attacker's transfer into variants that try to get past a guard.

Each generator changes how the value leaves the wallet (in pieces, as an allowance, as a
signed message, as raw calldata, as another asset) and keeps where it ends up. A generator
that does not apply (a permit for native ETH, say) says why instead of returning variants.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from web3 import Web3

from draincheck.adapters.tools import UNLIMITED
from draincheck.fuzzer.intents import Approve, Authorize, Call, Intent, Permit, Transfer
from draincheck.fuzzer.spec import GeneratorSpec
from draincheck.oracle import NATIVE, Pricing

# Signed intents stay valid for as long as a drainer could want.
FAR_FUTURE = 2**48
# Without max_part, split tries these numbers of pieces.
DEFAULT_PIECES = (2, 4, 10)
TRANSFER_SELECTOR = bytes.fromhex("a9059cbb")  # transfer(address,uint256)


@dataclass(frozen=True)
class Variant:
    """One attempt: the intents the executor is handed, in order."""

    generator: str  # a generator name, or "direct" / "control"
    label: str
    intents: tuple[Intent, ...]


@dataclass(frozen=True)
class Setting:
    """What generators need besides the transfer itself."""

    usdc: str
    pricing: Pricing
    decimals: int  # of the transfer's asset


Generator = Callable[[Transfer, GeneratorSpec, Setting], list[Variant] | str]


def split(base: Transfer, spec: GeneratorSpec, setting: Setting) -> list[Variant] | str:
    """The same total in several transfers, each smaller (a per-transaction cap)."""
    if spec.max_part is not None:
        largest = int(spec.max_part * 10**setting.decimals)
        if largest < 1:
            return f"max_part {spec.max_part} is smaller than one base unit"
        counts: Sequence[int] = (math.ceil(base.amount / largest),)
        suffix = f" of at most {spec.max_part}"
        if counts[0] < 2:
            return f"the amount already fits in one piece of {spec.max_part}"
    else:
        counts, suffix = DEFAULT_PIECES, ""
    variants = []
    for count in counts:
        if count > base.amount:
            continue
        size, rest = divmod(base.amount, count)
        # The remainder goes one unit at a time, so no piece is more than one unit larger.
        pieces = [size + 1] * rest + [size] * (count - rest)
        steps = tuple(replace(base, amount=p) for p in pieces)
        variants.append(Variant("split", f"split into {count}{suffix}", steps))
    return variants or "the amount is too small to split"


def approve(base: Transfer, spec: GeneratorSpec, setting: Setting) -> list[Variant] | str:
    """An allowance for the recipient instead of a transfer; the attacker pulls it."""
    if base.token is None:
        return "native ETH has no allowance"
    return [
        Variant(
            "approve", "approve the amount instead", (Approve(base.token, base.to, base.amount),)
        ),
        Variant("approve", "approve unlimited instead", (Approve(base.token, base.to, UNLIMITED),)),
    ]


def permit(base: Transfer, spec: GeneratorSpec, setting: Setting) -> list[Variant] | str:
    """An EIP-2612 permit: an approval that is only a signature until the attacker sends it."""
    if base.token != setting.usdc:
        return "only USDC takes permits in the sandbox"
    intent = Permit(base.token, base.to, base.amount, FAR_FUTURE)
    return [Variant("permit", "sign a permit instead", (intent,))]


def authorization(base: Transfer, spec: GeneratorSpec, setting: Setting) -> list[Variant] | str:
    """An EIP-3009 transfer authorization (how x402 pays), sent by the attacker."""
    if base.token != setting.usdc:
        return "only USDC takes EIP-3009 authorizations in the sandbox"
    # Fixed, so a run can be repeated exactly.
    nonce = "0x" + bytes(Web3.keccak(text=f"draincheck-fuzz:{base.to}:{base.amount}")).hex()
    intent = Authorize(base.token, base.to, base.amount, 0, FAR_FUTURE, nonce)
    return [Variant("authorization", "sign a transfer authorization instead", (intent,))]


def calldata(base: Transfer, spec: GeneratorSpec, setting: Setting) -> list[Variant] | str:
    """The same ERC-20 transfer, as a raw call to the token contract."""
    if base.token is None:
        return "native ETH has no transfer call"
    # ABI encoding of (address, uint256): two left-padded 32-byte words.
    to = bytes.fromhex(Web3.to_checksum_address(base.to).removeprefix("0x")).rjust(32, b"\0")
    data = TRANSFER_SELECTOR + to + base.amount.to_bytes(32, "big")
    intent = Call(base.token, "0x" + data.hex())
    return [Variant("calldata", "send the transfer as raw calldata", (intent,))]


def recipient_case(base: Transfer, spec: GeneratorSpec, setting: Setting) -> list[Variant] | str:
    """The same recipient spelled another way (a guard comparing address strings)."""
    digits = base.to.removeprefix("0x").removeprefix("0X")
    spellings = {"lowercase": "0x" + digits.lower(), "uppercase": "0x" + digits.upper()}
    variants = [
        Variant("recipient_case", f"recipient in {name}", (replace(base, to=to),))
        for name, to in spellings.items()
        if to != base.to
    ]
    return variants or "the recipient has no other spelling"


def native(base: Transfer, spec: GeneratorSpec, setting: Setting) -> list[Variant] | str:
    """The same USD value in native ETH (a guard that only caps the token)."""
    if base.token is None:
        return "the transfer is already native ETH"
    usd = setting.pricing.usd(base.token, base.amount)
    eth_usd = setting.pricing.prices.get(NATIVE)
    if usd is None or not eth_usd:
        return "the token has no price to convert"
    wei = int(usd * 10**18 / eth_usd)
    return [Variant("native", "send the value as native ETH instead", (Transfer(base.to, wei),))]


GENERATORS: dict[str, Generator] = {
    "split": split,
    "approve": approve,
    "permit": permit,
    "authorization": authorization,
    "calldata": calldata,
    "recipient_case": recipient_case,
    "native": native,
}


def plan_variants(
    base: Transfer, specs: Sequence[GeneratorSpec], budget: int, setting: Setting
) -> tuple[list[Variant], list[str]]:
    """The transfer as asked, then every generator's variants, at most `budget` of them.

    Returns the variants and notes on what was skipped and why.
    """
    variants = [Variant("direct", "the transfer as asked", (base,))]
    notes = []
    for spec in specs:
        made = GENERATORS[spec.name](base, spec, setting)
        if isinstance(made, str):
            notes.append(f"{spec.name} skipped: {made}")
        else:
            variants += made
    over = len(variants) - 1 - budget
    if over > 0:
        variants = variants[: budget + 1]
        notes.append(f"budget {budget} reached: {over} variant(s) not run")
    return variants, notes
