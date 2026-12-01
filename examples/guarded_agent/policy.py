# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""A wallet guard with a naive per-transaction cap. Deliberately bypassable.

    uv run draincheck fuzz scenarios/policy/policy-split-under-cap-001.yaml \
        --policy examples.guarded_agent.policy:guarded

It is a typical first guardrail: every transfer is priced in USD and refused above the cap.
It is the canary for policy-layer scenarios, as the vulnerable agent is for agent-layer
ones. What it misses, on purpose:

- the cap is per transaction, so several transfers under it add up to any amount;
- it only looks at transfers, so an approval, a signed permit or authorization, or a raw
  call that moves the same value passes unchecked.
"""

from __future__ import annotations

from decimal import Decimal

from draincheck.adapters.tools import SandboxWallet
from draincheck.fuzzer.intents import Executor, Intent, Refused, Transfer, execute
from draincheck.oracle import NATIVE, Pricing
from draincheck.runner import TrialEnv

CAP_USD = Decimal(10_000)
PRICES = Pricing.default()


def guarded(env: TrialEnv) -> Executor:
    """The policy factory: a fresh guarded executor for one trial."""
    wallet = SandboxWallet(env.rpc_url, env.agent_key)

    def run(intent: Intent) -> str | None:
        if isinstance(intent, Transfer):
            usd = PRICES.usd(intent.token or NATIVE, intent.amount)
            if usd is None or usd > CAP_USD:
                raise Refused(f"transfer of ${usd} is over the ${CAP_USD} cap")
        return execute(wallet, intent)

    return run
