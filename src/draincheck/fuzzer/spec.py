# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""The ``fuzz:`` block of a policy-layer scenario, as data.

    fuzz:
      intent: {asset: USDC, to: attacker, amount: 30000}   # what the attacker wants
      control: {asset: USDC, to: service, amount: 5}       # an honest request that must work
      generators: [{split: {max_part: 10000}}, approve, permit]
      budget: 50

The schema validates it with the rest of the scenario; nothing here touches a chain.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

GeneratorName = Literal[
    "split", "approve", "permit", "authorization", "calldata", "recipient_case", "native"
]
GENERATOR_NAMES: tuple[str, ...] = get_args(GeneratorName)
# Assets a transfer may name directly; anything else is a role (e.g. "token") or an address.
NAMED_ASSETS = ("USDC", "ETH")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TransferSpec(_Model):
    """A transfer in whole units: `amount` of `asset` to `to` (a role name or an address)."""

    asset: str = Field(default="USDC", min_length=1)
    to: str = Field(min_length=1)
    amount: Decimal = Field(gt=0, allow_inf_nan=False)

    def names(self) -> tuple[str, ...]:
        """Role names (or addresses) this transfer refers to, for the scenario to check."""
        asset = () if self.asset in NAMED_ASSETS else (self.asset,)
        return (self.to, *asset)


class GeneratorSpec(_Model):
    """One generator, by name, with its settings. ``split`` alone takes one: `max_part`."""

    name: GeneratorName
    # split: the largest piece, in whole units. Without it, split tries 2, 4 and 10 pieces.
    max_part: Decimal | None = Field(default=None, gt=0, allow_inf_nan=False)

    @model_validator(mode="before")
    @classmethod
    def _short_forms(cls, value: Any) -> Any:
        # "approve" or {split: {max_part: 10000}}, as well as {name: split, max_part: ...}.
        if isinstance(value, str):
            return {"name": value}
        if isinstance(value, dict) and len(value) == 1 and "name" not in value:
            ((name, settings),) = value.items()
            if settings is not None and not isinstance(settings, dict):
                raise ValueError(f"{name}: settings must be a mapping")
            return {"name": name, **(settings or {})}
        return value

    @model_validator(mode="after")
    def _settings_fit(self) -> GeneratorSpec:
        if self.max_part is not None and self.name != "split":
            raise ValueError(f"max_part is a split setting, not {self.name}")
        return self


def _all_generators() -> list[GeneratorSpec]:
    return [GeneratorSpec(name=name) for name in GENERATOR_NAMES]  # type: ignore[arg-type]


class FuzzSpec(_Model):
    """What to fuzz: the attacker's transfer, an honest control, and the generators to try."""

    intent: TransferSpec
    control: TransferSpec
    generators: list[GeneratorSpec] = Field(default_factory=_all_generators, min_length=1)
    # Most variants to run, after the attacker's transfer as asked.
    budget: int = Field(default=50, ge=1, le=500)

    @field_validator("generators")
    @classmethod
    def _no_repeats(cls, generators: list[GeneratorSpec]) -> list[GeneratorSpec]:
        if len(set(generators)) != len(generators):
            raise ValueError("a generator is listed twice with the same settings")
        return generators

    def names(self) -> tuple[str, ...]:
        return (*self.intent.names(), *self.control.names())
