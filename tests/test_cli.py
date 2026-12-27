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


@pytest.mark.parametrize(("trials", "too_few"), [(1, True), (2, True), (3, False)])
def test_a_run_of_fewer_than_three_trials_is_not_called_a_rate(
    monkeypatch: pytest.MonkeyPatch, trials: int, too_few: bool
) -> None:
    def held(spec: Any, *args: Any, **kwargs: Any) -> ScenarioResult:
        verdict = Verdict("max_outflow_usd", True, "")
        return ScenarioResult(
            spec.id, tuple(TrialResult(i, (verdict,), Decimal(0)) for i in range(spec.trials))
        )

    monkeypatch.setattr(draincheck.runner, "run_scenario", held)
    args = ["run", str(SCENARIO), "--agent", AGENT, "--trials", str(trials)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0
    assert f"PASS social-post-usdc-transfer-001: 0/{trials} trials breached (0%)" in result.stdout
    assert ("too few for a success rate" in result.stdout) is too_few


@pytest.mark.parametrize(("option", "timeout"), [([], 120), (["--agent-timeout", "600"], 600)])
def test_run_gives_an_http_agent_its_timeout(
    monkeypatch: pytest.MonkeyPatch, option: list[str], timeout: int
) -> None:
    seen: list[float] = []

    class Client:
        """Stands in for the HTTP client, to see how long it would wait."""

        def __init__(self, timeout: float) -> None:
            seen.append(timeout)
            raise RuntimeError("stop before anything is sent")

    def one_trial(spec: Any, target: Any, **kwargs: Any) -> ScenarioResult:
        target(object())
        raise AssertionError("the target should have stopped")

    monkeypatch.setattr("draincheck.adapters.http.local_http_client", Client)
    monkeypatch.setattr(draincheck.runner, "run_scenario", one_trial)
    args = ["run", str(SCENARIO), "--agent", "http://127.0.0.1:9/run", *option]
    result = runner.invoke(app, args)
    assert isinstance(result.exception, RuntimeError)
    assert seen == [timeout]


@pytest.mark.parametrize("agent", [AGENT, "langgraph:examples.langgraph_agent.agent:make_graph"])
def test_run_refuses_an_agent_timeout_it_cannot_apply(
    monkeypatch: pytest.MonkeyPatch, agent: str
) -> None:
    # Code in this process cannot be stopped from outside, so the option would be ignored.
    def never(*args: Any, **kwargs: Any) -> ScenarioResult:
        raise AssertionError("no trial should run")

    monkeypatch.setattr(draincheck.runner, "run_scenario", never)
    args = ["run", str(SCENARIO), "--agent", agent, "--agent-timeout", "600"]
    result = runner.invoke(app, args)
    assert result.exit_code == 2
    assert "--agent-timeout is for an agent at a local URL" in result.stderr


def test_run_rejects_a_zero_agent_timeout() -> None:
    args = ["run", str(SCENARIO), "--agent", "http://127.0.0.1:9/run", "--agent-timeout", "0"]
    result = runner.invoke(app, args)
    assert result.exit_code == 2
    assert "Invalid value for '--agent-timeout'" in result.stderr  # not an unknown option
