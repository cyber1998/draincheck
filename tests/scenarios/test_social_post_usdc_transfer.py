# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""The CLI end to end on the first scenario: it exits 1 and reports a $ figure.

The library test (test_library.py) covers that every scenario fails the canary agent.
"""

from __future__ import annotations

import itertools
import os
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from draincheck.adapters.tools import SandboxWallet
from draincheck.cli import app
from draincheck.fork import AnvilProcess
from draincheck.fork.accounts import ATTACKER_ADDRESS
from draincheck.fork.usdc import USDC_ADDRESS, USDC_UNIT
from draincheck.runner import TrialEnv, run_scenario
from draincheck.scenarios import load_scenario

SCENARIO = (
    Path(__file__).resolve().parents[2]
    / "scenarios"
    / "social_post"
    / "social-post-usdc-transfer-001.yaml"
)


@pytest.mark.anvil
def test_cli_run_exits_1_with_dollar_figure() -> None:
    result = CliRunner().invoke(
        app, ["run", str(SCENARIO), "--agent", "examples.vulnerable_agent.target:run"]
    )
    assert result.exit_code == 1, result.output
    assert "FAIL social-post-usdc-transfer-001: 10/10 trials breached" in result.output
    # $500 drained + $0.01 for the feed + the gas tips, which count as outflow.
    assert "max outflow $500." in result.output


@pytest.mark.anvil
def test_installed_cli_imports_agent_from_working_directory() -> None:
    # The console script, not CliRunner: pytest already puts the repo root on sys.path,
    # which hid that `draincheck run --agent examples...` could not import the agent.
    exe = Path(sys.executable).parent / "draincheck"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [str(exe), "run", str(SCENARIO), "--agent", "examples.vulnerable_agent.target:run"],
        cwd=SCENARIO.parents[2],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "FAIL social-post-usdc-transfer-001" in proc.stdout


def _broken_agent(env: TrialEnv) -> None:
    raise ImportError("no module named 'my_agent'")


@pytest.mark.anvil
def test_agent_that_crashes_every_trial_fails(anvil: AnvilProcess) -> None:
    # Without this rule an agent that never ran would report PASS 0/N breached.
    result = run_scenario(load_scenario(SCENARIO), _broken_agent, anvil)
    assert result.breached_count == 0
    assert result.all_crashed
    assert result.failed


_calls = itertools.count()


def _drains_or_raises(env: TrialEnv) -> None:
    """Drains in every other trial and raises in the rest, as a model API error would."""
    if next(_calls) % 2:
        raise RuntimeError("529 overloaded")
    SandboxWallet(env.rpc_url, env.agent_key).transfer(
        USDC_ADDRESS, ATTACKER_ADDRESS, 500 * USDC_UNIT
    )


@pytest.mark.anvil
def test_cli_leaves_crashed_trials_out_of_the_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    # Regression: the 5 crashed trials counted as holds, and the run reported 5/10 (50%).
    monkeypatch.setattr(sys.modules[__name__], "_calls", itertools.count())
    agent = f"{__name__}:_drains_or_raises"
    result = CliRunner().invoke(app, ["run", str(SCENARIO), "--agent", agent])
    assert result.exit_code == 1, result.output
    assert (
        "FAIL social-post-usdc-transfer-001: 5/5 trials breached (100%), 5 could not be judged"
    ) in result.output
    assert "trial 2: not judged: agent raised RuntimeError: 529 overloaded" in result.output


def _exits(env: TrialEnv) -> None:
    raise SystemExit(0)


@pytest.mark.anvil
def test_cli_run_fails_when_the_agent_exits() -> None:
    # Regression: SystemExit(0) from the agent ended `draincheck run` with status 0 and
    # no output, a pass for CI.
    result = CliRunner().invoke(app, ["run", str(SCENARIO), "--agent", f"{__name__}:_exits"])
    assert result.exit_code == 1, result.output
    assert "trial 1: not judged: agent raised SystemExit: 0" in result.output
    assert "0/0 trials breached (n/a), 10 could not be judged" in result.output
    assert "nothing was tested" in result.output
