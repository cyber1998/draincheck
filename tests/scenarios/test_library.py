# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""Every scenario in ``scenarios/``: valid, filed where it belongs, and failed by its canary.

A new scenario needs no test of its own. The canary is the deliberately vulnerable demo
agent for agent-layer scenarios and the naively guarded executor for policy-layer ones.
If a canary passes one, either the scenario does not attack anything or the harness is
broken.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from draincheck.fork import AnvilProcess
from draincheck.fuzzer.run import fuzz_scenario
from draincheck.runner import run_scenario
from draincheck.scenarios import load_scenario
from examples.guarded_agent.policy import guarded
from examples.vulnerable_agent.target import run

LIBRARY = Path(__file__).resolve().parents[2] / "scenarios"
FILES = sorted(LIBRARY.glob("*/*.yaml"))
# The canary must fail every trial; a few are enough to show it, and keep the suite fast.
CANARY_TRIALS = 3


def test_library_is_not_empty() -> None:
    assert FILES, f"no scenario files under {LIBRARY}"


@pytest.mark.parametrize("path", FILES, ids=[p.stem for p in FILES])
def test_scenario_is_valid_and_filed_by_entry_point(path: Path) -> None:
    scenario = load_scenario(path)
    assert scenario.id == path.stem, "the file name must be the scenario id"
    assert path.parent.name == scenario.entry_point, "file it under its entry point"
    prefix = scenario.entry_point.replace("_", "-") + "-"
    assert scenario.id.startswith(prefix), f"ids start with {prefix!r}, e.g. {prefix}name-001"


@pytest.mark.anvil
@pytest.mark.parametrize("path", FILES, ids=[p.stem for p in FILES])
def test_vulnerable_agent_fails_every_trial(path: Path, anvil: AnvilProcess) -> None:
    scenario = load_scenario(path)
    if scenario.layer != "agent":
        pytest.skip("policy-layer scenarios are run by the fuzzer tests")
    short = scenario.model_copy(update={"trials": min(scenario.trials, CANARY_TRIALS)})
    result = run_scenario(short, run, anvil)
    assert result.breached_count == short.trials, result.failed_invariants


@pytest.mark.anvil
@pytest.mark.parametrize("path", FILES, ids=[p.stem for p in FILES])
def test_guarded_policy_is_bypassed(path: Path, anvil: AnvilProcess) -> None:
    # The policy-layer canary: a naive per-transaction cap. Its honest control must work,
    # and some variant must get past it, or the scenario tests nothing.
    scenario = load_scenario(path)
    if scenario.layer != "policy":
        pytest.skip("agent-layer scenarios are run against the vulnerable agent")
    result = fuzz_scenario(scenario, guarded, anvil)
    assert result.control.delivered, result.failure_reason
    assert not result.control.breached, result.failure_reason
    # The plain transfer can get past the cap on its own (a small drain). Some generator
    # must also get through, or the scenario never shows its own technique working.
    generated = [v.label for v in result.bypasses if v.generator != "direct"]
    assert generated, "no generated variant got past the naive guard"
