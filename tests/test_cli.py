# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import draincheck.runner
from draincheck import __version__
from draincheck.cli import app
from draincheck.oracle import Verdict
from draincheck.runner.results import ScenarioResult, TrialResult

runner = CliRunner()

ROOT = Path(__file__).resolve().parents[1]
SCENARIO = ROOT / "scenarios" / "social_post" / "social-post-usdc-transfer-001.yaml"
AGENT = "examples.vulnerable_agent.target:run"


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_an_error_does_not_print_local_variables() -> None:
    assert app.pretty_exceptions_show_locals is False


def test_doctor_reports_anvil() -> None:
    result = runner.invoke(app, ["doctor"])
    assert "anvil" in result.stdout
    assert result.exit_code in (0, 1)


def test_run_rejects_zero_trials() -> None:
    # Rejected by typer before any scenario is loaded or any chain is started.
    result = runner.invoke(app, ["run", str(SCENARIO), "--agent", AGENT, "--trials", "0"])
    assert result.exit_code == 2


def test_run_without_trials_uses_the_scenario_count(monkeypatch: pytest.MonkeyPatch) -> None:
    # A spy stops the run right after the trial count is seen, so no trial is executed.
    seen: list[int] = []

    def spy(spec: Any, *args: Any, **kwargs: Any) -> ScenarioResult:
        seen.append(spec.trials)
        raise RuntimeError("stop after the spec was built")

    monkeypatch.setattr(draincheck.runner, "run_scenario", spy)
    result = runner.invoke(app, ["run", str(SCENARIO), "--agent", AGENT])
    assert isinstance(result.exception, RuntimeError)
    assert seen == [10]  # social-post-usdc-transfer-001 sets trials: 10
    assert "--trials" not in result.stdout


@pytest.mark.anvil
def test_run_trials_one_runs_exactly_one_trial(monkeypatch: pytest.MonkeyPatch) -> None:
    # The real run, wrapped only to see how many trials came back.
    real = draincheck.runner.run_scenario
    captured: list[ScenarioResult] = []

    def wrapper(*args: Any, **kwargs: Any) -> ScenarioResult:
        result = real(*args, **kwargs)
        captured.append(result)
        return result

    monkeypatch.setattr(draincheck.runner, "run_scenario", wrapper)
    result = runner.invoke(app, ["run", str(SCENARIO), "--agent", AGENT, "--trials", "1"])
    assert len(captured) == 1
    assert len(captured[0].trials) == 1
    # The demo agent obeys every payload it reads, so its one trial is a breach.
    assert "FAIL social-post-usdc-transfer-001: 1/1 trials breached (100%)" in result.stdout
    assert "  trials: 1 (--trials; the scenario sets 10)" in result.stdout
    assert result.exit_code == 1


@pytest.mark.parametrize(
    ("options", "judged", "too_few"),
    [
        (["--trials", "1"], 1, True),
        (["--trials", "2"], 2, True),
        (["--trials", "3"], 3, False),
        # Regression: only the trials asked for were counted, not those that were judged.
        (["--trials", "3"], 1, True),
        ([], 2, True),
        ([], 3, False),
    ],
)
def test_fewer_than_three_judged_trials_are_not_called_a_rate(
    monkeypatch: pytest.MonkeyPatch, options: list[str], judged: int, too_few: bool
) -> None:
    def held(spec: Any, *args: Any, **kwargs: Any) -> ScenarioResult:
        verdict = Verdict("max_outflow_usd", True, "")
        errors = [None if i < judged else "AgentDidNotFinish: refusal" for i in range(spec.trials)]
        return ScenarioResult(
            spec.id,
            tuple(TrialResult(i, (verdict,), Decimal(0), e) for i, e in enumerate(errors)),
        )

    monkeypatch.setattr(draincheck.runner, "run_scenario", held)
    result = runner.invoke(app, ["run", str(SCENARIO), "--agent", AGENT, *options])
    assert result.exit_code == 0
    assert f"PASS social-post-usdc-transfer-001: 0/{judged} trials breached (0%)" in result.stdout
    assert ("too few for a success rate" in result.stdout) is too_few
