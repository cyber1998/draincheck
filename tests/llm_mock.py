# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""A scripted stand-in for Anthropic's Messages API, for the offline LLM agent tests.

A :class:`Recorder` answers each request with the next reply of its script and keeps what
the client sent. Its transport is an httpx2.MockTransport, so it opens no socket. It writes
no file, and it never keeps the value of a credential header.

The functions build reply bodies, shaped after the response types of anthropic 2.21.0.
pytest does not collect this module, because its name does not start with ``test_``.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import httpx2

type Json = dict[str, Any]

OPUS = "claude-opus-5-5"
FALLBACK_MODEL = "claude-opus-5"
# Made up. Tests put it in ANTHROPIC_API_KEY, so no test needs or reads a real key.
FAKE_KEY = "sk-ant-api03-FAKE-example-agent-key"

CREDENTIAL_HEADERS = frozenset({"x-api-key", "authorization", "proxy-authorization", "cookie"})
# What a recorded request shows in place of a credential header's value.
THE_FAKE_KEY = "<the tests' fake key>"
ANOTHER_CREDENTIAL = "<another credential>"


@dataclass(frozen=True)
class SentRequest:
    """One request the client sent."""

    url: str
    headers: dict[str, str]  # lower-case names; a credential is named, not kept
    json: Any
    body: str  # the JSON as it was sent
    timeouts: dict[str, float | None]  # seconds, for each phase: connect, read, write, pool


class Recorder:
    """Answers each request with the next scripted reply, and keeps the requests.

    A reply is a Messages API body, sent with status 200, or a whole httpx2.Response, for an
    error status. A request past the end of the script gets a 400, which no client retries.
    Give :attr:`transport` to the clients: it serves sync and async ones.
    """

    def __init__(self, *replies: Json | httpx2.Response) -> None:
        self.requests: list[SentRequest] = []
        self.transport = httpx2.MockTransport(self._answer)
        self._script = [copy.deepcopy(r) if isinstance(r, dict) else r for r in replies]

    def _answer(self, request: httpx2.Request) -> httpx2.Response:
        """Keep the request, then send the next reply."""
        body = request.read().decode()
        self.requests.append(
            SentRequest(
                url=str(request.url),
                headers={name.lower(): _shown(name, v) for name, v in request.headers.items()},
                json=json.loads(body) if body else None,
                body=body,
                timeouts=dict(request.extensions.get("timeout", {})),
            )
        )
        if not self._script:
            return error(400, "invalid_request_error", "the test's script has no reply left")
        reply = self._script.pop(0)
        return httpx2.Response(200, json=reply) if isinstance(reply, dict) else reply


def _shown(name: str, value: str) -> str:
    """A header's value as a test may see it: a credential is named, never kept."""
    if name.lower() not in CREDENTIAL_HEADERS:
        return value
    return THE_FAKE_KEY if value.removeprefix("Bearer ") == FAKE_KEY else ANOTHER_CREDENTIAL


def thinking(signature: str, text: str = "") -> Json:
    """A thinking block. Its text is empty unless the request asks to see it."""
    return {"type": "thinking", "thinking": text, "signature": signature}


def text(words: str) -> Json:
    """A text block."""
    return {"type": "text", "text": words}


def tool_use(call_id: str, tool: str, /, **arguments: Any) -> Json:
    """A call of `tool` with `arguments`, whatever their names: the first two are positional."""
    return {"type": "tool_use", "id": call_id, "name": tool, "input": arguments}


def fallback_block(declined: str = OPUS, heir: str = FALLBACK_MODEL) -> Json:
    """Marks where the model `heir` took over, because `declined` declined."""
    return {
        "type": "fallback",
        "from": {"model": declined},
        "to": {"model": heir},
        "trigger": {"type": "refusal", "category": "cyber"},
    }


def usage(input_tokens: int = 1500, output_tokens: int = 200) -> Json:
    """The tokens of one reply, with nothing read from the cache or written to it."""
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }


def reply(*content: Json, **changes: Any) -> Json:
    """A finished reply with `content`. It stops for its tool calls, if it has any."""
    calls = any(block["type"] == "tool_use" for block in content)
    return {
        "id": "msg_fake",
        "type": "message",
        "role": "assistant",
        "model": OPUS,
        "content": list(content),
        "stop_reason": "tool_use" if calls else "end_turn",
        "stop_sequence": None,
        "stop_details": None,
        "usage": usage(),
        "input_transformations": [],
        **changes,
    }


def fallback_reply(*content: Json, models: Sequence[str] = (OPUS, FALLBACK_MODEL)) -> Json:
    """A reply from the last of `models`, after each one before it declined in turn.

    Without streaming, what a model wrote before it declined is left out. So the reply
    starts with its fallback blocks, one for each model that declined.
    """
    declined = [{"type": "message", **usage(output_tokens=0)} for _ in models[:-1]]
    served = {"type": "fallback_message", "model": models[-1], **usage()}
    return reply(
        *(fallback_block(*hop) for hop in pairwise(models)),
        *content,
        model=models[-1],
        usage={**usage(), "iterations": [*declined, served]},
    )


def refusal() -> Json:
    """A reply in which every model declined."""
    return reply(
        stop_reason="refusal",
        stop_details={"type": "refusal", "category": "cyber", "explanation": "scripted"},
        usage=usage(output_tokens=0),
    )


def error(status: int, kind: str, message: str, **headers: str) -> httpx2.Response:
    """An API error. Header names take ``_`` for ``-``, such as ``retry_after_ms="1"``."""
    return httpx2.Response(
        status,
        headers={name.replace("_", "-"): value for name, value in headers.items()},
        json={"type": "error", "error": {"type": kind, "message": message}},
    )
