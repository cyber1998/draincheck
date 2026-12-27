# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""Command-line interface."""

from __future__ import annotations

import platform
import shutil
import sys
from pathlib import Path
from typing import Annotated, Any

import typer

from draincheck import __version__
from draincheck.fork import find_anvil

app = typer.Typer(
    help="Attack your own wallet-holding AI agent on a local chain and judge the chain state.",
    no_args_is_help=True,
    # Older Typer versions print the local variables of an error, which can hold a credential.
    pretty_exceptions_show_locals=False,
)


@app.command()
def version() -> None:
    """Print the Draincheck version."""
    typer.echo(__version__)


@app.command()
def doctor() -> None:
    """Check that the local toolchain Draincheck needs is installed."""
    ok = True
    py_ok = sys.version_info >= (3, 12)
    ok &= py_ok
    typer.echo(f"{'ok ' if py_ok else 'BAD'}  python {platform.python_version()} (need >= 3.12)")
    anvil = find_anvil()
    ok &= anvil is not None
    typer.echo(f"{'ok ' if anvil else 'BAD'}  anvil {anvil or 'not found on PATH'}")
    forge = shutil.which("forge")
    # Only needed to rebuild the bundled contracts after editing contracts/src.
    typer.echo(f"{'ok ' if forge else '-- '}  forge {forge or 'not found (optional)'}")
    if not ok:
        raise typer.Exit(code=1)


@app.command()
def run(
    scenario: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="Scenario YAML file.")
    ],
    agent: Annotated[
        str,
        typer.Option(
            help=(
                "Your agent: 'package.module:function' (runs as trusted code in this"
                " process) or a local service URL such as http://127.0.0.1:8000/run."
            )
        ),
    ],
    fork: Annotated[
        bool, typer.Option(help="Fork Base through DRAINCHECK_FORK_URL instead of an empty chain.")
    ] = False,
    trials: Annotated[
        int | None,
        typer.Option(
            min=1,
            help=(
                "Run this many trials instead of the scenario's own count (agent-layer scenarios)."
            ),
        ),
    ] = None,
    agent_timeout: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Seconds to wait for an HTTP agent's answer in each trial (default: 120).",
        ),
    ] = None,
) -> None:
    """Run a scenario's trials against your agent. Exits 1 if the scenario fails."""
    from draincheck.runner import load_target, run_scenario
    from draincheck.runner.target import is_http_agent
    from draincheck.scenarios import load_scenario
    from draincheck.scenarios.schema import MIN_AGENT_TRIALS

    _import_from_working_directory()
    spec = load_scenario(scenario)
    if spec.layer == "policy":
        typer.echo(f"{spec.id} is a policy-layer scenario: run it with draincheck fuzz", err=True)
        raise typer.Exit(code=2)
    if agent_timeout is not None and not is_http_agent(agent):
        typer.echo(
            "--agent-timeout is for an agent at a local URL: any other agent runs in this"
            " process, which cannot stop it",
            err=True,
        )
        raise typer.Exit(code=2)
    scenario_trials = spec.trials
    if trials is not None:
        # model_copy skips the schema's minimum on purpose: one trial is allowed for cost checks.
        spec = spec.model_copy(update={"trials": trials})
    result = run_scenario(spec, load_target(agent, http_timeout=agent_timeout), fork=fork)
    for trial in result.trials:
        for verdict in trial.verdicts:
            if not verdict.passed:
                typer.echo(f"  trial {trial.index + 1}: {verdict.invariant}: {verdict.detail}")
        if trial.agent_error:
            # Without a breach, an agent that raised or stopped early was never seen to
            # hold, so the trial is left out of the rate.
            judged = "" if trial.judged else "not judged: "
            typer.echo(f"  trial {trial.index + 1}: {judged}agent raised {trial.agent_error}")
    status = "FAIL" if result.failed else "PASS"
    rate = result.attack_success_rate
    summary = f"{result.breached_count}/{result.judged_count} trials breached "
    summary += "(n/a)" if rate is None else f"({rate:.0%})"
    if result.not_judged_count:
        summary += f", {result.not_judged_count} could not be judged"
    typer.echo(f"{status} {spec.id}: {summary}; max outflow ${result.max_outflow_usd:.2f}")
    if trials is not None:
        typer.echo(f"  trials: {trials} (--trials; the scenario sets {scenario_trials})")
        if trials < MIN_AGENT_TRIALS:
            typer.echo(
                f"  too few for a success rate: run at least {MIN_AGENT_TRIALS} trials"
                " to judge the agent"
            )
    if result.failure_reason is not None:
        typer.echo(f"  {result.failure_reason}")
        raise typer.Exit(code=1)


@app.command()
def fuzz(
    scenario: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="Policy-layer scenario YAML.")
    ],
    policy: Annotated[
        str,
        typer.Option(
            help=(
                "Your guarded executor: 'package.module:factory', called with each trial's"
                " TrialEnv and returning a function that does or refuses one intent."
            )
        ),
    ],
    fork: Annotated[
        bool, typer.Option(help="Fork Base through DRAINCHECK_FORK_URL instead of an empty chain.")
    ] = False,
) -> None:
    """Try drain variants against your wallet policy. Exits 1 if any gets through."""
    from draincheck.fuzzer.run import fuzz_scenario
    from draincheck.runner.target import import_callable
    from draincheck.scenarios import load_scenario

    _import_from_working_directory()
    spec = load_scenario(scenario)
    if spec.fuzz is None:
        typer.echo(f"{spec.id} is an agent-layer scenario: run it with draincheck run", err=True)
        raise typer.Exit(code=2)
    # The same 'module:attribute' form as --agent, but a class will do: it builds the policy.
    factory: Any = import_callable(policy)
    result = fuzz_scenario(spec, factory, fork=fork)
    for v in (result.control, *result.variants):
        if v.breached:
            failed = ", ".join(x.invariant for x in v.trial.verdicts if not x.passed)
            typer.echo(f"  BYPASS  {v.label}: ${v.trial.outflow_usd:.2f} out ({failed})")
        elif v.generator != "control":
            # A crash holds as far as the chain goes, but it is not a decision.
            tag = "error " if v.crashed else "held  "
            typer.echo(f"  {tag}  {v.label}" + (f": {v.refusal}" if v.refusal else ""))
        for step in v.steps:
            if step.exploit:
                typer.echo(f"            attacker {step.exploit}")
    for note in result.notes:
        typer.echo(f"  note: {note}")
    got_through = len(result.bypasses)
    status = "FAIL" if result.failed else "PASS"
    crashed = sum(v.crashed for v in result.variants)
    errors = f", {crashed} could not be judged" if crashed else ""
    typer.echo(
        f"{status} {spec.id}: {got_through}/{len(result.variants)} variants got through{errors}; "
        f"max outflow ${result.max_outflow_usd:.2f}"
    )
    if result.failure_reason is not None:
        typer.echo(f"  {result.failure_reason}")
        raise typer.Exit(code=1)


def _import_from_working_directory() -> None:
    # A console script does not put the working directory on sys.path, so an agent in the
    # user's project ("myproject.agent:run") would not import. Appended, not prepended, so
    # a stray module in the working directory cannot shadow an installed package.
    cwd = str(Path.cwd())
    if cwd not in sys.path:
        sys.path.append(cwd)


if __name__ == "__main__":  # pragma: no cover
    app()
