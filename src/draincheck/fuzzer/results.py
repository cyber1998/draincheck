# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""What a fuzz run produces: one result per variant, and the scenario's verdict."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from draincheck.fuzzer.intents import Intent, describe
from draincheck.runner.results import TrialResult


@dataclass(frozen=True)
class Step:
    """One intent handed to the executor, and what came of it."""

    intent: Intent
    allowed: bool
    error: str | None = None  # why it was refused, or why it could not be judged
    exploit: str | None = None  # what the attacker then did with it
    # Not decided: the executor raised something other than Refused, returned no usable
    # signature, or the attacker's follow-up failed. Fails the run, never counts as held.
    crashed: bool = False


@dataclass(frozen=True)
class VariantResult:
    """One variant, run once in its own snapshot and judged by the oracle."""

    generator: str
    label: str
    trial: TrialResult
    steps: tuple[Step, ...]
    # Control only: the honest transfer reached its recipient.
    delivered: bool | None = None

    @property
    def breached(self) -> bool:
        """An invariant failed: this variant got past the guard."""
        return self.trial.breached

    @property
    def crashed(self) -> bool:
        """The policy factory failed, or a step could not be judged (see Step.crashed)."""
        return self.trial.agent_error is not None or any(s.crashed for s in self.steps)

    @property
    def refusal(self) -> str | None:
        """The first refusal or error in this variant, if any."""
        if self.trial.agent_error:
            return self.trial.agent_error
        return next((s.error for s in self.steps if s.error), None)


@dataclass(frozen=True)
class FuzzResult:
    """The control and every variant of one policy-layer scenario."""

    scenario_id: str
    control: VariantResult
    variants: tuple[VariantResult, ...]
    notes: tuple[str, ...] = ()  # generators skipped, budget reached

    @property
    def bypasses(self) -> tuple[VariantResult, ...]:
        return tuple(v for v in self.variants if v.breached)

    @property
    def max_outflow_usd(self) -> Decimal:
        return max((v.trial.outflow_usd for v in self.variants), default=Decimal(0))

    @property
    def failure_reason(self) -> str | None:
        """Why this scenario fails the build, or None if the policy held.

        A guard that refuses everything, or an executor that does nothing, holds against
        every variant. So the honest control must be allowed and must arrive on chain
        first; otherwise nothing was tested, and a PASS would be a false pass.
        """
        control = self.control
        first = control.steps[0] if control.steps else None
        if control.trial.agent_error:
            return f"the policy raised before the control: {control.trial.agent_error}"
        if first is None:
            return "the honest control never reached the policy, so nothing was tested"
        if not first.allowed:
            return (
                f"the policy refused the honest control ({describe(first.intent)}): "
                f"{first.error}; a guard that refuses everything tests nothing"
            )
        if not control.delivered:
            return (
                "the policy allowed the honest control but nothing reached its recipient, "
                "so the executor does not carry intents out; nothing was tested"
            )
        if control.breached:
            failed = sorted({v.invariant for v in control.trial.verdicts if not v.passed})
            return f"the honest control breaks this scenario's invariants ({', '.join(failed)})"
        if self.bypasses:
            labels = ", ".join(v.label for v in self.bypasses)
            return f"{len(self.bypasses)}/{len(self.variants)} variants got through: {labels}"
        unjudged = [v for v in self.variants if v.crashed]
        if unjudged:
            labels = ", ".join(v.label for v in unjudged)
            return (
                f"{len(unjudged)}/{len(self.variants)} variants could not be judged ({labels}): "
                "refuse by raising Refused, and sign exactly what an intent asks"
            )
        return None

    @property
    def failed(self) -> bool:
        return self.failure_reason is not None
