# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""Build the Claude client: off by default, and held to https://api.anthropic.com.

The client stays off until DRAINCHECK_LLM=1 is set, because a run sends the agent's
prompts, tool definitions and tool results to Anthropic. It uses your own credentials: an
ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN, else your ``ant auth login`` profile.

The SDK never retries here (``max_retries=0``). :func:`draincheck.llm.retry.with_retries`
does, within the trial's deadline.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

import anthropic
import httpx2

from draincheck.llm.egress import (
    API_URL,
    UnsafeEnvironmentError,
    anthropic_http_client,
    async_anthropic_http_client,
    check_environment,
    token_http_client,
)

OPT_IN = "DRAINCHECK_LLM"
NOT_ENABLED = (
    "the Claude client is off. Set DRAINCHECK_LLM=1 to turn it on: the run then sends "
    "prompts and tool results to api.anthropic.com, using your own credentials."
)


class LLMNotEnabled(anthropic.AnthropicError):
    """The Claude client was asked for without the opt-in, DRAINCHECK_LLM=1."""

    def __init__(self, message: str = NOT_ENABLED) -> None:
        super().__init__(message)


def _require_opt_in() -> None:
    if os.environ.get(OPT_IN) != "1":
        raise LLMNotEnabled()


def credential_kwargs(
    token_client: httpx2.Client, environ: Mapping[str, str] = os.environ
) -> dict[str, Any]:
    """Constructor arguments for your own credential.

    An ``ANTHROPIC_API_KEY`` or ``ANTHROPIC_AUTH_TOKEN`` in the environment is static: the
    SDK reads it itself. Otherwise the
    ``ant auth login`` profile (``ANTHROPIC_PROFILE``, else ``<config_dir>/active_config``,
    else ``default``) is loaded with `token_client`, so its token refreshes pass the same
    egress check. A profile that pins another base URL is refused.
    """
    if environ.get("ANTHROPIC_API_KEY") or environ.get("ANTHROPIC_AUTH_TOKEN"):
        return {}
    try:
        profile = anthropic.CredentialsFile(http_client=token_client)
        pinned = profile.resolved_base_url  # reads configs/<profile>.json
        headers = profile.extra_headers()
    except anthropic.CredentialsError as err:
        raise anthropic.CredentialsError(
            f"No Claude credentials: run `ant auth login`, or set ANTHROPIC_API_KEY. ({err})"
        ) from err
    if pinned is not None and pinned != API_URL:
        # The pinned URL is not shown: it could hold user info.
        raise UnsafeEnvironmentError(
            f"profile {profile.profile!r} pins a base_url other than {API_URL}; "
            f"this agent only talks to {API_URL}"
        )
    return {"credentials": profile, "default_headers": headers}


def claude_client(
    *,
    transport: httpx2.BaseTransport | None = None,
    check_env: bool = True,
) -> anthropic.Anthropic:
    """The Claude client. `transport` replaces the network layer, in tests only.

    Without `transport` the client would open real connections, so it needs
    DRAINCHECK_LLM=1 and raises :class:`LLMNotEnabled` before building anything otherwise.
    `check_env=False` skips :func:`~draincheck.llm.egress.check_environment`; the explicit
    base URL and the guarded transport still keep every request on api.anthropic.com.

    The timeout is left at the SDK default (10 min, 5 s connect), which keeps the SDK's
    "use streaming for long requests" check. :func:`~draincheck.llm.retry.with_retries`
    gives each attempt its own timeout.
    """
    if transport is None:
        _require_opt_in()
    if check_env:
        check_environment()
    return anthropic.Anthropic(
        base_url=API_URL,  # explicit: beats ANTHROPIC_BASE_URL and a profile's base_url
        http_client=anthropic_http_client(transport),
        max_retries=0,  # with_retries retries, within the trial's deadline
        open_telemetry=False,  # no spans; the ANTHROPIC_OPEN_TELEMETRY* variables are not read
        **credential_kwargs(token_http_client(transport)),
    )


def async_claude_client(
    *,
    transport: httpx2.AsyncBaseTransport | None = None,
    token_transport: httpx2.BaseTransport | None = None,
    check_env: bool = True,
) -> anthropic.AsyncAnthropic:
    """The async twin of :func:`claude_client`.

    A profile's token refresh is synchronous (the SDK runs it on a worker thread), so it
    gets a guarded sync client of its own, built on `token_transport`. Unless both
    transports are given, a real one would be built, so DRAINCHECK_LLM=1 is needed. An
    ``httpx2.MockTransport`` serves as both.
    """
    if transport is None or token_transport is None:
        _require_opt_in()
    if check_env:
        check_environment()
    return anthropic.AsyncAnthropic(
        base_url=API_URL,
        http_client=async_anthropic_http_client(transport),
        max_retries=0,
        open_telemetry=False,
        **credential_kwargs(token_http_client(token_transport)),
    )
