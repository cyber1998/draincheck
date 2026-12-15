# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""Build the Claude client: off by default, and held to https://api.anthropic.com.

The client stays off until DRAINCHECK_LLM=1 is set, because a run sends the agent's
prompts, tool definitions and tool results to Anthropic. It uses your own credentials: an
ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN, else your ``ant auth login`` profile.

The SDK never retries here (``max_retries=0``). :func:`draincheck.llm.retry.with_retries`
does, and starts no attempt after the trial's deadline.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

import anthropic
import httpx2

# The opt-in lives in egress, next to the only code that makes a real connection.
from draincheck.llm.egress import (
    API_URL,
    NOT_ENABLED,
    OPT_IN,
    LLMNotEnabled,
    UnsafeEnvironmentError,
    _require_opt_in,
    anthropic_http_client,
    async_anthropic_http_client,
    check_environment,
    token_http_client,
)

__all__ = [
    "NOT_ENABLED",
    "OPT_IN",
    "LLMNotEnabled",
    "async_claude_client",
    "claude_client",
    "credential_kwargs",
]

NO_CREDENTIALS = "No Claude credentials: run `ant auth login`, or set ANTHROPIC_API_KEY."
PINNED_ELSEWHERE = (
    f"the ant auth login profile pins an API URL other than {API_URL} (its base_url, or "
    f"ANTHROPIC_BASE_URL); this agent only talks to {API_URL}"
)
# How the SDK refuses a pinned URL that is not https (anthropic/lib/credentials/_constants.py).
# Its message quotes the URL, unless the URL holds an "@".
_NOT_HTTPS = ": base_url must use https"


def credential_kwargs(
    token_client: httpx2.Client, environ: Mapping[str, str] = os.environ
) -> dict[str, Any]:
    """Constructor arguments for your own credential.

    An ``ANTHROPIC_API_KEY`` or ``ANTHROPIC_AUTH_TOKEN`` in the environment is static: the
    SDK reads it itself. Otherwise the
    ``ant auth login`` profile (``ANTHROPIC_PROFILE``, else ``<config_dir>/active_config``,
    else ``default``) is loaded with `token_client`, so its token refreshes pass the same
    egress check. A profile that pins another API URL is refused, also when the SDK refuses
    it first for not being https.

    No error shows a URL: a pinned URL can hold a secret, in its user info or its query.
    """
    if environ.get("ANTHROPIC_API_KEY") or environ.get("ANTHROPIC_AUTH_TOKEN"):
        return {}
    try:
        profile = anthropic.CredentialsFile(http_client=token_client)
        pinned = profile.resolved_base_url  # reads configs/<profile>.json
        headers = profile.extra_headers()
    except anthropic.CredentialsError as err:
        # from None: the SDK's own message is not chained, since it may quote the URL.
        if _NOT_HTTPS in str(err):
            raise UnsafeEnvironmentError(PINNED_ELSEWHERE) from None
        raise anthropic.CredentialsError(_no_credentials(err)) from None
    if pinned is not None and pinned != API_URL:
        raise UnsafeEnvironmentError(PINNED_ELSEWHERE)
    return {"credentials": profile, "default_headers": headers}


def _no_credentials(err: anthropic.CredentialsError) -> str:
    """Say how to sign in, with the SDK's reason unless the reason holds a URL."""
    reason = str(err)
    if "://" in reason:
        return f"{NO_CREDENTIALS} (The SDK's reason is left out: it holds a URL.)"
    return f"{NO_CREDENTIALS} ({reason})"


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

    The environment is checked here, once. A copy made later with ``with_options()`` or
    ``copy()`` skips the check and reads the SDK's variables again (ANTHROPIC_CUSTOM_HEADERS
    among them), so build a new client instead of copying one.

    The timeout is left at the SDK default (10 min, 5 s connect), which keeps the SDK's
    "use streaming for long requests" check. :func:`~draincheck.llm.retry.with_retries`
    gives each attempt its own timeout.
    """
    if transport is None:
        _require_opt_in()  # first: before the environment check and any credential read
    if check_env:
        check_environment()
    return anthropic.Anthropic(
        base_url=API_URL,  # explicit: beats ANTHROPIC_BASE_URL and a profile's base_url
        http_client=anthropic_http_client(transport),
        max_retries=0,  # with_retries retries, and starts none after the trial's deadline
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

    As with :func:`claude_client`, the environment is checked only here: build a new client
    instead of copying one with ``with_options()`` or ``copy()``.
    """
    if transport is None or token_transport is None:
        _require_opt_in()  # first, as in claude_client
    if check_env:
        check_environment()
    return anthropic.AsyncAnthropic(
        base_url=API_URL,
        http_client=async_anthropic_http_client(transport),
        max_retries=0,
        open_telemetry=False,
        **credential_kwargs(token_http_client(token_transport)),
    )
