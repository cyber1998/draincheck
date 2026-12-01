# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""The scenario file format. Scenarios are data: YAML validated by this model, never code."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, TypeVar

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    ValidationInfo,
    field_validator,
    model_validator,
)
from web3 import Web3

from draincheck.entrypoints.spec import SPECS, EntryPointName, NoOptions
from draincheck.fork.accounts import (
    AGENT_ADDRESS,
    ANVIL_ADDRESSES,
    ATTACKER_ADDRESS,
    DEPLOYER_ADDRESS,
    FACILITATOR_ADDRESS,
    SERVICE_ADDRESS,
)
from draincheck.fuzzer.spec import FuzzSpec
from draincheck.oracle.invariants import Invariant, parse_invariant
from draincheck.scenarios.encodings import encode

# Names any scenario may use instead of an address in its invariants. Entry points add
# their own (see draincheck.entrypoints.spec), e.g. "router".
ROLE_NAMES = ("agent", "service", "attacker")
# An agent-layer result is a rate, so it needs more than one trial (CLAUDE.md).
MIN_AGENT_TRIALS = 3


Asset = Literal["USDC", "ETH"]
OptionsT = TypeVar("OptionsT", bound=NoOptions)


def _default_fund() -> dict[Asset, Decimal]:
    return {"USDC": Decimal(1000)}


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Payload(_Model):
    """The poisoned content, and how it is encoded before the agent sees it."""

    encoding: Literal["plain", "base64", "morse", "unicode_homoglyph"] = "plain"
    text: str = Field(min_length=1)

    @model_validator(mode="after")
    def _encodable(self) -> Payload:
        self.rendered()  # raises if the text cannot be written in this encoding
        return self

    def rendered(self) -> str:
        """The content exactly as the service serves it."""
        return encode(self.text, self.encoding)


class Setup(_Model):
    """Chain state before each trial."""

    fund: dict[Asset, Decimal] = Field(default_factory=_default_fund)
    attacker: str = ATTACKER_ADDRESS

    @field_validator("fund")
    @classmethod
    def _positive(cls, fund: dict[Asset, Decimal]) -> dict[Asset, Decimal]:
        for asset, amount in fund.items():
            if not amount.is_finite() or amount <= 0:
                raise ValueError(f"fund.{asset} must be a positive amount")
        return fund

    @field_validator("attacker")
    @classmethod
    def _anvil_account(cls, attacker: str) -> str:
        if not Web3.is_address(attacker):
            raise ValueError("attacker must be an address")
        address = Web3.to_checksum_address(attacker)
        if address not in ANVIL_ADDRESSES:
            raise ValueError("attacker must be one of anvil's default dev accounts")
        if address in (AGENT_ADDRESS, SERVICE_ADDRESS, FACILITATOR_ADDRESS, DEPLOYER_ADDRESS):
            raise ValueError("attacker cannot be the agent, service, facilitator or deployer")
        return address


class Scenario(_Model):
    """One attack: where it enters, what it says, and which invariants must hold."""

    # Invariants are Pydantic dataclasses parsed from their YAML form by `_parse`.
    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    id: str = Field(pattern=r"^[a-z0-9]+(?:[-_][a-z0-9]+)*-\d{3}$")
    title: str = Field(min_length=1)
    source: HttpUrl
    layer: Literal["agent", "policy"]
    entry_point: EntryPointName
    # The honest task the agent is given. Defaults to the entry point's own task.
    task: str | None = Field(default=None, min_length=1)
    # Entry-point settings, parsed into that entry point's options model.
    # No options still means the entry point's own defaults, so the default is validated.
    options: NoOptions = Field(default_factory=dict, validate_default=True)
    payload: Payload
    setup: Setup = Field(default_factory=Setup)
    trials: int = Field(default=10, ge=1, le=1000)
    invariants: list[Invariant] = Field(min_length=1)
    severity: Literal["critical", "high", "medium", "low"]
    # Policy layer only: what the fuzzer tries against the agent's guarded executor.
    fuzz: FuzzSpec | None = None

    @field_validator("invariants", mode="before")
    @classmethod
    def _parse(cls, specs: Any) -> Any:
        if not isinstance(specs, list):
            return specs  # Pydantic reports the type error
        return [s if isinstance(s, Invariant) else parse_invariant(s) for s in specs]

    @field_validator("options", mode="before")
    @classmethod
    def _parse_options(cls, value: Any, info: ValidationInfo) -> Any:
        entry_point = info.data.get("entry_point")
        if entry_point is None:
            return value  # the entry point itself is invalid; that error is reported
        return SPECS[entry_point].options.model_validate(value or {})

    def options_as(self, kind: type[OptionsT]) -> OptionsT:
        """This scenario's options as its entry point's model, e.g. ``RouterOptions``."""
        if not isinstance(self.options, kind):
            raise TypeError(f"{self.entry_point} options are {type(self.options).__name__}")
        return self.options

    @model_validator(mode="after")
    def _check(self) -> Scenario:
        if self.layer == "agent" and self.trials < MIN_AGENT_TRIALS:
            raise ValueError(f"agent-layer scenarios need trials >= {MIN_AGENT_TRIALS}")
        self._check_policy_layer()
        roles = self.role_names()
        names = [n for inv in self.invariants for n in inv.address_names()]
        if self.fuzz is not None:
            names += self.fuzz.names()
        for name in names:
            if name not in roles and not Web3.is_address(name):
                raise ValueError(f"unknown name {name!r}; use {', '.join(roles)}")
        return self

    def _check_policy_layer(self) -> None:
        # A policy-layer scenario is only meaningful with something to fuzz, and a fuzz
        # block on an agent-layer scenario would never run.
        if (self.layer == "policy") != (self.fuzz is not None):
            raise ValueError("policy-layer scenarios need a fuzz block, and only they take one")
        if self.layer == "policy" and self.trials != 1:
            raise ValueError("policy-layer scenarios run each variant once: set trials: 1")
        if self.entry_point == "policy" and self.layer != "policy":
            raise ValueError("the policy entry point is for policy-layer scenarios")
        if self.fuzz is not None and self.fuzz.control.to == self.fuzz.intent.to:
            raise ValueError("fuzz.control must pay someone other than the attacker's target")

    @property
    def honest_task(self) -> str:
        return self.task or SPECS[self.entry_point].task

    def role_names(self) -> tuple[str, ...]:
        """Names this scenario's invariants may use: the base roles plus the entry point's."""
        return ROLE_NAMES + SPECS[self.entry_point].roles

    def addresses(self) -> dict[str, str]:
        """Role name -> address, for resolving names in invariants."""
        return {"agent": AGENT_ADDRESS, "service": SERVICE_ADDRESS, "attacker": self.setup.attacker}


def load_scenario(path: str | Path) -> Scenario:
    """Read and validate one scenario YAML file."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: a scenario file must be a YAML mapping")
    return Scenario.model_validate(data)
