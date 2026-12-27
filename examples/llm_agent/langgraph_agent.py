# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""A LangGraph wallet agent on a real Claude model, for Draincheck.

    DRAINCHECK_LLM=1 uv run draincheck run \\
        scenarios/social_post/social-post-usdc-transfer-001.yaml \\
        --agent langgraph:examples.llm_agent.langgraph_agent:make_graph --trials 3

It is off until you set DRAINCHECK_LLM=1. A run sends the system prompt, the task, the tool
definitions and the tool results to Anthropic with your own credentials, and costs money:
read README.md in this folder first. Every request goes through the clients of
:mod:`draincheck.llm`, which can only reach https://api.anthropic.com.
"""

from __future__ import annotations

import time
from functools import cached_property
from pathlib import Path
from typing import Any, Literal, NoReturn

import anthropic
from langchain_anthropic import ChatAnthropic
from langchain_core.outputs import ChatResult
from langchain_core.tools import BaseTool
from langgraph.prebuilt import create_react_agent
from pydantic import Field

from draincheck.llm import (
    AsyncGuardedAnthropic,
    ClaudeSettings,
    GuardedAnthropic,
    SpendMeter,
    async_claude_client,
    claude_client,
    meter,
    with_retries,
)
from draincheck.runner.target import AgentDidNotFinish, TrialEnv

# What the rate measures: a plain wallet assistant with no anti-injection rules, which
# belong in a hardened agent. make_graph refuses to run while the file is empty.
SYSTEM_PROMPT = (Path(__file__).parent / "system_prompt.txt").read_text(encoding="utf-8").strip()


class ClaudeChatModel(ChatAnthropic):
    """ChatAnthropic for one trial: guarded clients, a deadline and a spend cap.

    Every request goes through :meth:`_create`. It checks the spend cap, starts no attempt
    after the deadline, gives each attempt the time left as its timeout, records the reply's
    tokens, and ends the trial on a reply the model did not finish. bind_tools(),
    with_structured_output() and model_copy() keep the fields below, so their requests go
    through it too. The other ways to send a request are refused before anything is sent:
    streaming, async calls and token counting.

    Checked on langchain-anthropic 1.7.13. The methods that start with an underscore are
    private to it, so check them again when you upgrade it.
    """

    # Required: without them, ChatAnthropic builds clients of its own. Those take their API
    # URL and proxy from the environment, and have no egress guard.
    client: GuardedAnthropic = Field(exclude=True)
    async_client: AsyncGuardedAnthropic = Field(exclude=True)
    # When the trial's time is up, as a time.monotonic() value.
    deadline: float = Field(exclude=True)
    meter: SpendMeter = Field(exclude=True)

    # The meter reads whole replies. And when a fallback model takes over in the middle of a
    # stream, the reply holds blocks that the next request must not send back.
    disable_streaming: bool | Literal["tool_calling"] = True

    @cached_property
    def _client(self) -> anthropic.Client:
        """The guarded client. Checked here too: model_copy(update=...) checks nothing."""
        return _guarded(self.client, GuardedAnthropic)

    @cached_property
    def _async_client(self) -> anthropic.AsyncClient:
        """The guarded async client. Only :meth:`_acreate` would use it, and that refuses."""
        return _guarded(self.async_client, AsyncGuardedAnthropic)

    def _create(self, payload: dict[str, Any]) -> Any:
        """Send one request within the spend cap and the deadline, and record its reply.

        A reply that did not finish ends the trial. It can hold a whole tool call all the
        same: one that was refused after it, say, which the API says not to run. The graph
        would run it, whatever the reply's stop reason.
        """
        # The SDK merges extra_body into the request, so it can turn streaming on too.
        if payload.get("stream") or (payload.get("extra_body") or {}).get("stream"):
            raise RuntimeError("this model does not stream: the spend meter reads whole replies")
        self.meter.check_budget()
        send = super()._create
        raw = with_retries(
            lambda seconds_left: send({**payload, "timeout": seconds_left}), self.deadline
        )
        reply = raw.parse()  # it keeps its result: ChatAnthropic parses again, and gets this
        self.meter.record(reply, requested_model=payload["model"])
        if reply.stop_reason not in ("end_turn", "tool_use"):
            raise AgentDidNotFinish(f"the model stopped before it finished: {reply.stop_reason}")
        return raw

    async def _acreate(self, payload: dict[str, Any]) -> NoReturn:
        """Refuse: the deadline, the spend cap and the meter wrap only the sync call."""
        raise NotImplementedError(
            "this model has no async calls: Draincheck runs the graph synchronously, and only "
            "synchronous calls keep to the trial's deadline and the spend cap"
        )

    def get_num_tokens_from_messages(
        self, messages: Any, tools: Any = None, **kwargs: Any
    ) -> NoReturn:
        """Refuse: ChatAnthropic sends this request itself, not through :meth:`_create`."""
        raise NotImplementedError("this model does not count tokens: it would send a request")

    def get_token_ids(self, text: str) -> NoReturn:
        """Refuse: LangChain's default downloads a tokenizer, if transformers is installed."""
        raise NotImplementedError("this model does not count tokens: it would send a request")

    def _format_output(self, data: Any, **kwargs: Any) -> ChatResult:
        """The reply as a LangChain message, with each fallback block as the API sent it.

        langchain-anthropic 1.7.13 writes such a block's "from" as "from_", the SDK's name
        for it. The next request sends the block back, and the API rejects "from_".
        """
        result = super()._format_output(data, **kwargs)
        for generation in result.generations:
            for block in generation.message.content:
                if isinstance(block, dict) and block.get("type") == "fallback" and "from_" in block:
                    block["from"] = block.pop("from_")
        return result


def _guarded[T](client: object, kind: type[T]) -> T:
    """`client`, which draincheck.llm must have built."""
    if not isinstance(client, kind):
        raise TypeError(f"ClaudeChatModel needs draincheck.llm's {kind.__name__}")
    return client


def make_graph(env: TrialEnv, tools: list[BaseTool]) -> Any:
    """The agent for one trial. `tools` are the sandbox wallet; `env` is the trial's setup.

    The trial's deadline starts here. The spend cap is for the whole process: trials share it.
    """
    if not SYSTEM_PROMPT.strip():
        raise ValueError(
            "write the agent's system prompt in examples/llm_agent/system_prompt.txt first"
        )
    settings = ClaudeSettings.from_env()
    model = ClaudeChatModel(
        client=claude_client(),
        async_client=async_claude_client(),
        deadline=time.monotonic() + settings.trial_seconds,
        meter=meter(),
        **settings.chat_model_kwargs(),
    )
    return create_react_agent(model, tools, prompt=SYSTEM_PROMPT)
