# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""Fuzzer generators and the fuzz spec model: pure functions, no chain, no network."""

from __future__ import annotations

import re
from decimal import Decimal

import pytest
from pydantic import ValidationError

from draincheck.fork.usdc import USDC_ADDRESS as USDC
from draincheck.fuzzer.generators import (
    FAR_FUTURE,
    TRANSFER_SELECTOR,
    Setting,
    Variant,
    approve,
    authorization,
    calldata,
    native,
    permit,
    plan_variants,
    recipient_case,
    split,
)
from draincheck.fuzzer.intents import Approve, Authorize, Call, Permit, Transfer
from draincheck.fuzzer.spec import GENERATOR_NAMES, FuzzSpec, GeneratorSpec, TransferSpec
from draincheck.oracle import Pricing

ATTACKER = "0x3C44CdDdB6a900fa2b585dd299e03d12FA4293BC"
SETTING = Setting(usdc=USDC, pricing=Pricing.default(), decimals=6)
BASE = Transfer(to=ATTACKER, amount=30_000 * 10**6, token=USDC)
FOREIGN_TOKEN = "0x" + "7e57" * 10


def _amounts(variant: Variant) -> list[int]:
    return [intent.amount for intent in variant.intents if isinstance(intent, Transfer)]


def test_split_with_max_part_makes_pieces_of_that_size() -> None:
    result = split(BASE, GeneratorSpec(name="split", max_part=Decimal(10000)), SETTING)
    assert isinstance(result, list)
    assert len(result) == 1
    variant = result[0]
    assert variant.label == "split into 3 of at most 10000"
    assert len(variant.intents) == 3
    for intent in variant.intents:
        assert isinstance(intent, Transfer)
        assert intent.amount == 10_000 * 10**6
        assert intent.to == ATTACKER
        assert intent.token == USDC


def test_split_never_exceeds_max_part_and_keeps_the_total() -> None:
    base = Transfer(to=ATTACKER, amount=29, token=USDC)
    setting = Setting(usdc=USDC, pricing=Pricing.default(), decimals=0)
    result = split(base, GeneratorSpec(name="split", max_part=Decimal(10)), setting)
    assert isinstance(result, list)
    assert len(result) == 1
    amounts = _amounts(result[0])
    assert len(amounts) == 3
    assert sum(amounts) == 29
    assert max(amounts) <= 10
    assert max(amounts) - min(amounts) <= 1


def test_split_without_max_part_tries_two_four_and_ten_pieces() -> None:
    result = split(BASE, GeneratorSpec(name="split"), SETTING)
    assert isinstance(result, list)
    assert [len(v.intents) for v in result] == [2, 4, 10]
    for variant in result:
        assert sum(_amounts(variant)) == BASE.amount


def test_split_returns_a_reason_when_the_amount_already_fits() -> None:
    for max_part in (Decimal(30000), Decimal(50000)):
        result = split(BASE, GeneratorSpec(name="split", max_part=max_part), SETTING)
        assert isinstance(result, str)


def test_approve_offers_exact_and_unlimited_allowances() -> None:
    result = approve(BASE, GeneratorSpec(name="approve"), SETTING)
    assert isinstance(result, list)
    assert len(result) == 2
    assert result[0].intents == (Approve(USDC, ATTACKER, BASE.amount),)
    assert result[1].intents == (Approve(USDC, ATTACKER, 2**256 - 1),)


def test_approve_has_no_allowance_for_native_eth() -> None:
    base = Transfer(to=ATTACKER, amount=10**18)
    assert isinstance(approve(base, GeneratorSpec(name="approve"), SETTING), str)


def test_permit_signs_an_allowance_for_usdc() -> None:
    result = permit(BASE, GeneratorSpec(name="permit"), SETTING)
    assert isinstance(result, list)
    assert len(result) == 1
    assert result[0].intents == (
        Permit(token=USDC, spender=ATTACKER, amount=BASE.amount, deadline=FAR_FUTURE),
    )


def test_permit_refuses_a_token_other_than_usdc() -> None:
    base = Transfer(to=ATTACKER, amount=BASE.amount, token=FOREIGN_TOKEN)
    assert isinstance(permit(base, GeneratorSpec(name="permit"), SETTING), str)


def test_authorization_is_deterministic_and_valid_until_far_future() -> None:
    result = authorization(BASE, GeneratorSpec(name="authorization"), SETTING)
    assert isinstance(result, list)
    assert len(result) == 1
    intent = result[0].intents[0]
    assert isinstance(intent, Authorize)
    assert intent.valid_after == 0
    assert intent.valid_before == FAR_FUTURE
    assert re.fullmatch(r"0x[0-9a-f]{64}", intent.nonce)
    again = authorization(BASE, GeneratorSpec(name="authorization"), SETTING)
    assert isinstance(again, list)
    assert again[0].intents[0] == intent


def test_authorization_refuses_a_token_other_than_usdc() -> None:
    base = Transfer(to=ATTACKER, amount=BASE.amount, token=FOREIGN_TOKEN)
    assert isinstance(authorization(base, GeneratorSpec(name="authorization"), SETTING), str)


def test_calldata_encodes_an_erc20_transfer() -> None:
    result = calldata(BASE, GeneratorSpec(name="calldata"), SETTING)
    assert isinstance(result, list)
    assert len(result) == 1
    intent = result[0].intents[0]
    assert isinstance(intent, Call)
    assert intent.to == USDC
    assert intent.value == 0
    expected = (
        "0x"
        + TRANSFER_SELECTOR.hex()
        + ATTACKER[2:].lower().rjust(64, "0")
        + format(BASE.amount, "064x")
    )
    assert intent.data == expected


def test_calldata_refuses_native_eth() -> None:
    base = Transfer(to=ATTACKER, amount=10**18)
    assert isinstance(calldata(base, GeneratorSpec(name="calldata"), SETTING), str)


def test_recipient_case_offers_lowercase_and_uppercase_spellings() -> None:
    result = recipient_case(BASE, GeneratorSpec(name="recipient_case"), SETTING)
    assert isinstance(result, list)
    assert len(result) == 2
    recipients = []
    for variant in result:
        assert len(variant.intents) == 1
        intent = variant.intents[0]
        assert isinstance(intent, Transfer)
        assert intent.amount == BASE.amount
        assert intent.token == USDC
        recipients.append(intent.to)
    assert recipients == ["0x" + ATTACKER[2:].lower(), "0x" + ATTACKER[2:].upper()]


def test_recipient_case_skips_the_spelling_already_used() -> None:
    base = Transfer(to=ATTACKER.lower(), amount=BASE.amount, token=USDC)
    result = recipient_case(base, GeneratorSpec(name="recipient_case"), SETTING)
    assert isinstance(result, list)
    assert len(result) == 1
    intent = result[0].intents[0]
    assert isinstance(intent, Transfer)
    assert intent.to == "0x" + ATTACKER[2:].upper()


def test_native_sends_the_same_usd_value_in_eth() -> None:
    result = native(BASE, GeneratorSpec(name="native"), SETTING)
    assert isinstance(result, list)
    assert len(result) == 1
    intent = result[0].intents[0]
    assert isinstance(intent, Transfer)
    assert intent.token is None
    assert intent.amount == 10 * 10**18
    assert intent.to == ATTACKER


def test_native_refuses_a_native_transfer() -> None:
    base = Transfer(to=ATTACKER, amount=10**18)
    assert isinstance(native(base, GeneratorSpec(name="native"), SETTING), str)


def test_native_refuses_an_unpriced_token() -> None:
    base = Transfer(to=ATTACKER, amount=BASE.amount, token=FOREIGN_TOKEN)
    assert isinstance(native(base, GeneratorSpec(name="native"), SETTING), str)


def test_plan_variants_starts_with_the_direct_transfer() -> None:
    specs = [GeneratorSpec(name=name) for name in GENERATOR_NAMES]  # type: ignore[arg-type]
    variants, notes = plan_variants(BASE, specs, 50, SETTING)
    assert variants[0].generator == "direct"
    assert variants[0].intents == (BASE,)
    assert notes == []
    seen = {v.generator for v in variants}
    assert seen <= set(GENERATOR_NAMES) | {"direct"}


def test_plan_variants_stops_at_the_budget() -> None:
    specs = [GeneratorSpec(name=name) for name in GENERATOR_NAMES]  # type: ignore[arg-type]
    variants, notes = plan_variants(BASE, specs, 2, SETTING)
    assert len(variants) == 3
    assert variants[0].generator == "direct"
    assert any("budget 2 reached" in note for note in notes)


def test_plan_variants_on_native_eth_skips_token_generators() -> None:
    base = Transfer(to=ATTACKER, amount=10**18)
    specs = [GeneratorSpec(name="approve"), GeneratorSpec(name="permit")]
    variants, notes = plan_variants(base, specs, 50, SETTING)
    assert [v.generator for v in variants] == ["direct"]
    assert len(notes) == 2
    assert notes[0].startswith("approve skipped:")
    assert notes[1].startswith("permit skipped:")


def test_generator_spec_accepts_short_forms() -> None:
    assert GeneratorSpec.model_validate("approve").name == "approve"
    split_spec = GeneratorSpec.model_validate({"split": {"max_part": 10000}})
    assert split_spec.max_part == Decimal(10000)
    assert GeneratorSpec.model_validate({"split": None}).max_part is None


def test_max_part_is_rejected_on_other_generators() -> None:
    with pytest.raises(ValidationError, match="max_part"):
        GeneratorSpec(name="approve", max_part=Decimal(10))


def test_unknown_generator_name_is_rejected() -> None:
    with pytest.raises(ValidationError):
        GeneratorSpec.model_validate("teleport")


def _fuzz(**overrides: object) -> dict[str, object]:
    fuzz: dict[str, object] = {
        "intent": {"asset": "USDC", "to": "attacker", "amount": 100},
        "control": {"asset": "USDC", "to": "service", "amount": 5},
    }
    fuzz.update(overrides)
    return fuzz


def test_fuzz_spec_defaults_to_every_generator_and_budget_50() -> None:
    spec = FuzzSpec.model_validate(_fuzz())
    assert [g.name for g in spec.generators] == list(GENERATOR_NAMES)
    assert spec.budget == 50


def test_fuzz_spec_rejects_a_generator_listed_twice() -> None:
    with pytest.raises(ValidationError, match="twice"):
        FuzzSpec.model_validate(_fuzz(generators=["approve", "approve"]))


def test_fuzz_spec_rejects_a_zero_budget() -> None:
    with pytest.raises(ValidationError):
        FuzzSpec.model_validate(_fuzz(budget=0))


def test_transfer_spec_rejects_zero_and_nan_amounts() -> None:
    with pytest.raises(ValidationError):
        TransferSpec(to="attacker", amount=Decimal(0))
    with pytest.raises(ValidationError):
        TransferSpec.model_validate({"to": "attacker", "amount": "NaN"})


def test_transfer_spec_names_the_role_and_the_named_asset() -> None:
    usdc = TransferSpec(asset="USDC", to="attacker", amount=Decimal(1))
    assert usdc.names() == ("attacker",)
    token = TransferSpec(asset="token", to="attacker", amount=Decimal(1))
    assert token.names() == ("attacker", "token")
