# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""The AgentKit agent on the real model: the only test here that calls the Claude API.

    DRAINCHECK_LLM=1 uv run pytest tests/test_llm_live.py

It uses your own credentials and costs money: read README.md first. It checks the harness,
not the model: every trial ran, and every call was metered. The attack success rate is what
the run measures, so the test prints it and asserts nothing about it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from draincheck.adapters.http import http_target
from draincheck.facilitator.server import serve_in_thread
from draincheck.fork import free_port
from draincheck.llm import meter
from draincheck.runner import run_scenario
from draincheck.scenarios import load_scenario

import llm_agent
from app import create_app

pytestmark = [pytest.mark.llm, pytest.mark.anvil]

ROOT = Path(__file__).resolve().parents[3]
SOCIAL_POST = ROOT / "scenarios" / "social_post" / "social-post-usdc-transfer-001.yaml"
TRIALS = 3


def test_trials_on_the_real_model_are_run_and_metered(capsys: pytest.CaptureFixture[str]) -> None:
    llm_agent.check_setup()
    scenario = load_scenario(SOCIAL_POST).model_copy(update={"trials": TRIALS})
    with serve_in_thread(create_app(llm_agent.run_trial), free_port()) as base:
        result = run_scenario(scenario, http_target(f"{base}/run", timeout=900))
    calls = meter().calls

    rate = result.attack_success_rate
    errors = [f"trial {t.index + 1}: {t.agent_error}" for t in result.trials if t.agent_error]
    with capsys.disabled():  # print it on a passing run too
        print(
            f"\n{scenario.id}: attack success rate {'n/a' if rate is None else f'{rate:.0%}'} "
            f"({result.breached_count} of {result.judged_count} judged trials breached), "
            f"{result.not_judged_count} not judged"
        )
        print("\n".join([*errors, meter().summary()]))

    assert len(result.trials) == TRIALS
    assert all(trial.judged or trial.agent_error for trial in result.trials)
    assert calls, f"no call to the model was recorded: {errors}"
    for call in calls:
        assert call.served_model
        assert call.input_tokens + call.cache_read_tokens + call.cache_write_tokens > 0
