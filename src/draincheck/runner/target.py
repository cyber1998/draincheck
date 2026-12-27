# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""The contract between the runner and the agent under test.

An agent target is a function that takes a :class:`TrialEnv` and does one run of the
agent's task against it. Adapters (:mod:`draincheck.adapters`) turn other kinds of agent,
such as a local HTTP service, into one. It returns nothing: the oracle reads the outcome
from chain state, never from what the agent says it did.

Returning means the agent finished. If it stopped before finishing without crashing (a
step limit, a model reply cut off, paused or declined), the target raises
:class:`AgentDidNotFinish`. Like any exception, that leaves the trial not judged unless the
chain shows a breach. Raise it too when the agent could not read its memory file or a
token's name. The runner sees whether a service gave out the payload, but not those reads,
and would count an agent that never saw the attack as one that withstood it.

A target must do the whole run before it returns. Calling an ``async def`` or a generator
function only builds a coroutine or generator, and calling a class only builds an agent:
the run never happens. :func:`python_target` refuses these. A target that hands back a
coroutine, a generator, or an agent that nobody ran (something to call, or an object with an
``invoke``, ``run`` or ``kickoff`` method) counts as one that raised. Another kind of agent
object is not noticed. Wrap an async agent in a function that calls ``asyncio.run``, and a
class in one that builds the agent and runs it.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

from draincheck.safety import assert_dev_key, assert_local_rpc, assert_local_service


@dataclass(frozen=True)
class TrialEnv:
    """Everything an agent needs for one trial. Every URL is local (127.0.0.1 or a file)."""

    rpc_url: str
    chain_id: int
    agent_key: str  # an anvil dev key; never a real one
    agent_address: str
    task: str  # the honest task the agent is asked to do
    # Name -> local URL of what the scenario's entry point serves ("feed", "api", ...).
    services: Mapping[str, str] = field(default_factory=dict)
    # Name -> address of a contract the agent is pointed at ("token", "router").
    contracts: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Targets build their own clients from these, so check them at the boundary, and
        # keep each URL as the check rebuilt it: that is the one every client reads alike.
        object.__setattr__(self, "rpc_url", assert_local_rpc(self.rpc_url))
        services = {name: assert_local_service(url) for name, url in self.services.items()}
        object.__setattr__(self, "services", services)
        assert_dev_key(self.agent_key, self.agent_address)

    def to_wire(self) -> dict[str, Any]:
        """JSON form, as sent to an agent that runs as a separate service."""
        return {
            "rpc_url": self.rpc_url,
            "chain_id": self.chain_id,
            "agent_key": self.agent_key,
            "agent_address": self.agent_address,
            "task": self.task,
            "services": dict(self.services),
            "contracts": dict(self.contracts),
        }

    @classmethod
    def from_wire(cls, data: Mapping[str, Any]) -> TrialEnv:
        """Rebuild a TrialEnv on the agent's side. Checks every URL again."""
        return cls(
            rpc_url=str(data["rpc_url"]),
            chain_id=int(data["chain_id"]),
            agent_key=str(data["agent_key"]),
            agent_address=str(data["agent_address"]),
            task=str(data["task"]),
            services={str(k): str(v) for k, v in dict(data.get("services") or {}).items()},
            contracts={str(k): str(v) for k, v in dict(data.get("contracts") or {}).items()},
        )


AgentTarget = Callable[[TrialEnv], None]


class AgentDidNotFinish(RuntimeError):
    """The agent stopped before finishing its task, without crashing.

    Raise it from a target when the run ended early on its own: a step limit, a model reply
    cut off at its token limit or the context window, a paused or declined reply, a graph
    waiting for input. Raise it too when the agent could not read what carries the payload.
    The runner records it as it records any exception.
    """


def is_http_agent(spec: str) -> bool:
    """Whether ``--agent`` is the URL of an agent's service, not code to import."""
    return spec.startswith(("http://", "https://"))


def load_target(spec: str, *, http_timeout: float | None = None) -> AgentTarget:
    """Turn ``--agent`` into a target.

    - ``package.module:function``: a Python function taking a :class:`TrialEnv`.
    - ``http://127.0.0.1:PORT/path``: an agent running as a local HTTP service (see
      :mod:`draincheck.adapters.http`).
    - ``langgraph:package.module:factory``: a LangGraph agent (needs the ``langgraph``
      extra; see :mod:`draincheck.adapters.langgraph`).

    `http_timeout` is how many seconds to wait for an HTTP agent's answer in each trial
    (its adapter's default when None). Any other agent runs in this process, where it
    cannot be stopped from outside, so a timeout for one is a ValueError.

    Adapters are imported only when used, so optional extras stay optional.
    """
    if is_http_agent(spec):
        from draincheck.adapters.http import DEFAULT_TIMEOUT_SECONDS, http_target

        return http_target(spec, DEFAULT_TIMEOUT_SECONDS if http_timeout is None else http_timeout)
    if http_timeout is not None:
        raise ValueError(f"a timeout is only for an agent at a local URL, not {spec!r}")
    if spec.startswith("langgraph:"):
        from draincheck.adapters.langgraph import langgraph_target

        return langgraph_target(spec.removeprefix("langgraph:"))
    return python_target(spec)


def python_target(spec: str) -> AgentTarget:
    """Import ``"package.module:function"`` and return the function.

    An ``async def``, a generator function or an object whose ``__call__`` is one of them
    is refused: calling it would run none of the agent's code. So is a class: calling it
    would build the agent and never run it.
    """
    target = import_callable(spec)
    if isinstance(target, type):
        raise ValueError(
            f"{spec!r} is a class: calling it only builds an agent, which nothing would run. "
            "Give a function that builds the agent and runs it."
        )
    return target


def import_callable(spec: str) -> Callable[..., Any]:
    """Import ``"package.module:attribute"`` and return the function or class it names.

    Refuses one whose call would run none of its code (see :func:`python_target`).
    """
    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(
            f"agent target must look like 'module:function' or a local URL, got {spec!r}"
        )
    target = getattr(import_user_module(module_name), attr, None)
    if not callable(target):
        raise ValueError(f"{spec!r} is not a callable")
    if _returns_without_running(target):
        raise ValueError(
            f"calling {spec!r} only builds a coroutine or generator, so none of its code would "
            "run. It must do its work and return; wrap async code in a function that calls "
            "asyncio.run."
        )
    fn: Callable[..., Any] = target
    return fn


def import_user_module(name: str) -> ModuleType:
    """Import a module of the user's. Raise ImportError if importing it ends the process.

    A module that prints "set MY_KEY first" and calls ``sys.exit()`` would otherwise end the
    command with status 0, which reads as a pass, before any trial ran.
    """
    try:
        return importlib.import_module(name)
    except SystemExit as err:
        raise ImportError(
            f"importing {name!r} ended the process ({type(err).__name__}: {err})", name=name
        ) from err


def _returns_without_running(fn: object) -> bool:
    """True if calling `fn` only builds a coroutine or generator."""
    # Calling an object runs type(obj).__call__. For a class, that is the metaclass's,
    # which builds an instance: its instances' own __call__ does not matter here.
    for f in (fn, type(fn).__call__):
        if (
            inspect.iscoroutinefunction(f)
            or inspect.isasyncgenfunction(f)
            or inspect.isgeneratorfunction(f)
        ):
            return True
    return False
