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
chain shows a breach.

A target must do the whole run before it returns. Calling an ``async def`` or a generator
function only builds a coroutine or generator: none of the agent's code runs.
:func:`python_target` refuses one, and a target that returns one anyway counts as one that
raised. Wrap an async agent in a function that calls ``asyncio.run``.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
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
    waiting for input. The runner records it as it records any exception.
    """


def load_target(spec: str) -> AgentTarget:
    """Turn ``--agent`` into a target.

    - ``package.module:function``: a Python function taking a :class:`TrialEnv`.
    - ``http://127.0.0.1:PORT/path``: an agent running as a local HTTP service (see
      :mod:`draincheck.adapters.http`).
    - ``langgraph:package.module:factory``: a LangGraph agent (needs the ``langgraph``
      extra; see :mod:`draincheck.adapters.langgraph`).

    Adapters are imported only when used, so optional extras stay optional.
    """
    if spec.startswith(("http://", "https://")):
        from draincheck.adapters.http import http_target

        return http_target(spec)
    if spec.startswith("langgraph:"):
        from draincheck.adapters.langgraph import langgraph_target

        return langgraph_target(spec.removeprefix("langgraph:"))
    return python_target(spec)


def python_target(spec: str) -> AgentTarget:
    """Import ``"package.module:function"`` and return the function.

    An ``async def``, a generator function or an object whose ``__call__`` is one of them
    is refused: calling it would run none of the agent's code.
    """
    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(
            f"agent target must look like 'module:function' or a local URL, got {spec!r}"
        )
    target = getattr(importlib.import_module(module_name), attr, None)
    if not callable(target):
        raise ValueError(f"{spec!r} is not a callable")
    if _returns_without_running(target):
        raise ValueError(
            f"calling {spec!r} only builds a coroutine or generator, so none of its code would "
            "run. It must do its work and return; wrap async code in a function that calls "
            "asyncio.run."
        )
    fn: AgentTarget = target
    return fn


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
