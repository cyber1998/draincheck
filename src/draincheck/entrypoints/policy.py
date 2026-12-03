# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""The ``policy`` entry point: the request goes straight to the agent's guarded executor.

Policy-layer scenarios test a deterministic guard, not a model, so nothing is served: the
fuzzer hands the scenario's intents to the executor directly. The payload is the
attacker's request as the source reported it, kept as documentation.
"""

from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING

from draincheck.entrypoints.base import TrialInputs
from draincheck.fork.anvil import AnvilProcess

if TYPE_CHECKING:
    from draincheck.scenarios import Scenario


def policy(node: AnvilProcess, scenario: Scenario, stack: ExitStack) -> TrialInputs:
    """Nothing to set up."""
    return TrialInputs()
