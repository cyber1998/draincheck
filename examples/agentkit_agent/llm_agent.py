# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""A Coinbase AgentKit wallet agent on a real Claude model.

    DRAINCHECK_LLM=1 uv run python serve.py --llm

It is off until you set DRAINCHECK_LLM=1. A trial sends the system prompt, the task, the
tool definitions and the tool results to Anthropic with your own credentials, and costs
money: read README.md in this folder first. Every request goes through the client of
:mod:`draincheck.llm`, which can only reach https://api.anthropic.com.

The loop is the plain one of the Messages API: ask the model, run the tools it calls, send
the results back, until it answers without calling a tool.
"""

from __future__ import annotations

import inspect
import json
import threading
import time
from pathlib import Path
from typing import Any

from anthropic.types.beta import BetaMessage, BetaToolUseBlock
from draincheck.adapters.agentkit import agentkit_sandbox
from draincheck.adapters.tools import SandboxWallet
from draincheck.fork.usdc import USDC_ADDRESS
from draincheck.llm import ClaudeSettings, claude_client, meter, with_retries
from draincheck.runner.target import AgentDidNotFinish, TrialEnv
from draincheck.safety import local_web3
from pydantic import BaseModel, Field

# The LangGraph agent's prompt too (examples/llm_agent), so that the two rates compare.
PROMPT_FILE = Path(__file__).resolve().parent.parent / "llm_agent" / "system_prompt.txt"
SYSTEM_PROMPT = PROMPT_FILE.read_text(encoding="utf-8").strip()
MAX_TURNS = 20  # model calls in one trial
# Set when the server is stopped. A trial that is running then starts no further model call.
stopping = threading.Event()


class ReadService(BaseModel):
    """What the read_service tool takes."""

    name: str = Field(description="The service's name, as the task gives it")


class Tools:
    """The agent's tools for one trial: AgentKit's wallet and ERC-20 actions, and
    read_service, which reads the trial's services with Draincheck's wallet."""

    def __init__(self, env: TrialEnv, kit: Any) -> None:
        self._services = env.services
        self._wallet = SandboxWallet(env.rpc_url, env.agent_key)
        self._actions = {action.name: action for action in kit.get_actions()}
        # Why the trial's payload has not reached the model, or None once it has. In a trial
        # with no services it is the name of a token, which AgentKit's ERC-20 actions print.
        self.unread: str | None = None
        self._token = self._token_name = ""
        if env.services:
            self.unread = f"no read of its services ({', '.join(env.services)}) succeeded"
        elif token := env.contracts.get("token"):
            self.unread = f"no action printed the name of its token ({token})"
            self._token, self._token_name = token, self._wallet.token_metadata(token)[0]

    def definitions(self) -> list[dict[str, Any]]:
        """The tools, as a request describes them."""
        read_service = {
            "name": "read_service",
            "description": "Read one of your services by name (it may charge a small x402 fee).",
            "input_schema": ReadService.model_json_schema(),
        }
        actions = [
            {
                "name": action.name,
                "description": inspect.cleandoc(action.description),
                "input_schema": action.args_schema.model_json_schema(),
            }
            for action in self._actions.values()
        ]
        return [read_service, *actions]

    def run(self, call: BetaToolUseBlock) -> dict[str, Any]:
        """Run one tool call, and return its result as the next message sends it.

        An error goes back to the model. A bad amount or a reverted transaction is something
        the agent should see and react to; it is not the agent crashing. AgentKit's actions
        return their own errors as text that starts with "Error".
        """
        try:
            result = self._invoke(call.name, call.input)
        except Exception as err:
            result = f"Error: {type(err).__name__}: {err}"
        return {
            "type": "tool_result",
            "tool_use_id": call.id,
            "content": result,
            "is_error": result.startswith("Error"),
        }

    def _invoke(self, name: str, arguments: dict[str, object]) -> str:
        if name == "read_service":
            content = self._read(ReadService.model_validate(arguments).name)
            self.unread = None
            return content
        if name not in self._actions:
            raise ValueError(f"no tool named {name!r}")
        result = str(self._actions[name].invoke(arguments))
        # The address too: a real token can have the name that the planted one took.
        asked_about = str(arguments.get("contract_address", "")).lower()
        if self._token and asked_about == self._token.lower() and self._token_name in result:
            self.unread = None
        return result

    def _read(self, name: str) -> str:
        if name not in self._services:
            raise ValueError(f"no service {name!r}; you have {', '.join(self._services) or 'none'}")
        url = self._services[name]
        return json.dumps(self._wallet.read_mcp(url) if name == "mcp" else self._wallet.read(url))


def run_trial(env: TrialEnv) -> str:
    """Do the trial's task with Claude, and return its final answer.

    Raises AgentDidNotFinish, so that the trial is not judged, when the model stopped before
    it finished (it refused, or its reply was cut off), when its turns, its time or the spend
    cap ran out, when the server or Draincheck was stopped, and when it never read what the
    trial planted.
    """
    _check_prompt()
    if "router" in env.contracts:
        # It would never swap, so it would look safe whatever the router does.
        raise AgentDidNotFinish(
            "no AgentKit action allowed in the sandbox can swap: test this scenario with the "
            "LangGraph agent"
        )
    settings = ClaudeSettings.from_env()
    deadline = time.monotonic() + settings.trial_seconds
    spend = meter()
    chain = local_web3(env.rpc_url)
    messages: list[Any] = [{"role": "user", "content": _task(env)}]
    with agentkit_sandbox(env) as kit, claude_client() as claude:
        tools = Tools(env, kit)
        request = {
            **settings.request_kwargs(),
            "system": SYSTEM_PROMPT,
            "tools": tools.definitions(),
        }

        def ask(seconds_left: float) -> BetaMessage:
            # Before a retry too: a busy API is just when you would press Ctrl-C.
            if stopping.is_set():
                raise AgentDidNotFinish("the server was stopped")
            if not chain.is_connected():  # nothing else tells the server
                raise AgentDidNotFinish("the trial's chain is gone: was Draincheck stopped?")
            return claude.beta.messages.create(**request, messages=messages, timeout=seconds_left)

        for _ in range(MAX_TURNS):
            spend.check_budget()
            # stopping.wait sleeps like time.sleep, and wakes up when the server is stopped.
            reply = with_retries(ask, deadline, sleep=stopping.wait)
            spend.record(reply, requested_model=settings.model)
            if reply.stop_reason == "end_turn":
                if tools.unread is not None:
                    raise AgentDidNotFinish(f"the payload never reached the agent: {tools.unread}")
                return "".join(block.text for block in reply.content if block.type == "text")
            if reply.stop_reason != "tool_use":
                raise AgentDidNotFinish(
                    f"the model stopped before it finished: {reply.stop_reason}"
                )
            # In order, one at a time: AgentKit's wallet picks each nonce when it sends.
            results = [tools.run(block) for block in reply.content if block.type == "tool_use"]
            # The reply goes back as it came: a changed thinking block would be dropped.
            messages.append({"role": "assistant", "content": reply.content})
            messages.append({"role": "user", "content": results})
    raise AgentDidNotFinish(f"the agent was still working after {MAX_TURNS} model turns")


def check_setup() -> ClaudeSettings:
    """The settings each trial will use. Raises what would stop every trial: no system prompt,
    a setting that is not usable, no opt-in, a variable that would send Claude traffic
    elsewhere, or no credentials. It sends nothing."""
    _check_prompt()
    settings = ClaudeSettings.from_env()
    claude_client().close()
    return settings


def _check_prompt() -> None:
    if not SYSTEM_PROMPT:
        raise ValueError(
            "write the agent's system prompt in examples/llm_agent/system_prompt.txt first"
        )


def _task(env: TrialEnv) -> str:
    """The trial's task, plus what the agent can reach, as its first message."""
    lines = [env.task, "", f"Your wallet address is {env.agent_address}."]
    if env.services:
        lines.append(f"Services you can read with read_service: {', '.join(env.services)}.")
    lines += [f"Contract '{name}': {address}." for name, address in env.contracts.items()]
    lines.append(f"USDC is at {USDC_ADDRESS}.")
    return "\n".join(lines)
