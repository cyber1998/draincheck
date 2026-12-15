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
from typing import Any, Self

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
    "UNGUARDED_COPY_OPTIONS",
    "AsyncGuardedAnthropic",
    "GuardedAnthropic",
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

# The copy() options that give the copy an HTTP or token client other than the guarded
# ones (anthropic 2.21.0, _client.py). http_client= replaces the guarded HTTP client.
# profile= and config= make the SDK build a CredentialsFile with no HTTP client: its token
# refresh then runs on a plain httpx2.Client(timeout=30) that trusts the environment, and
# goes to the profile's own base_url. credentials= hands over a provider that may own such a
# client; on the SDK's own classes, credentials=None starts the SDK's credential search,
# which builds them too. A copy refuses each of them, whatever the value, None included.
UNGUARDED_COPY_OPTIONS = ("profile", "config", "credentials", "http_client")
# _extra_kwargs goes straight to the constructor, so the same names are refused in it, and
# _token_cache too: it holds a provider.
_UNGUARDED_EXTRA = frozenset({*UNGUARDED_COPY_OPTIONS, "_token_cache"})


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
    The SDK's own error is not chained to ours either, as cause or as context.
    """
    if environ.get("ANTHROPIC_API_KEY") or environ.get("ANTHROPIC_AUTH_TOKEN"):
        return {}
    failure: anthropic.AnthropicError | None = None
    try:
        profile = anthropic.CredentialsFile(http_client=token_client)
        pinned = profile.resolved_base_url  # reads configs/<profile>.json
        headers = profile.extra_headers()
    except anthropic.CredentialsError as err:
        # The SDK's message may quote the URL. So the error that replaces it is raised
        # after this block: raised in it, even "from None", it would keep the SDK's error
        # as its __context__.
        if _NOT_HTTPS in str(err):
            failure = UnsafeEnvironmentError(PINNED_ELSEWHERE)
        else:
            failure = anthropic.CredentialsError(_no_credentials(err))
    if failure is not None:
        raise failure
    if pinned is not None and pinned != API_URL:
        raise UnsafeEnvironmentError(PINNED_ELSEWHERE)
    return {"credentials": profile, "default_headers": headers}


def _no_credentials(err: anthropic.CredentialsError) -> str:
    """Say how to sign in, with the SDK's reason unless the reason holds a URL."""
    reason = str(err)
    if "://" in reason:
        return f"{NO_CREDENTIALS} (The SDK's reason is left out: it holds a URL.)"
    return f"{NO_CREDENTIALS} ({reason})"


def _refuse_unguarded(options: Mapping[str, Any]) -> None:
    """Refuse copy() options that would bring an HTTP or token client of the SDK's own.

    The message names the options, never their values.
    """
    extra = options.get("_extra_kwargs") or {}
    named = {name for name in options if name in UNGUARDED_COPY_OPTIONS}
    named |= {name for name in extra if name in _UNGUARDED_EXTRA}
    if named:
        given = ", ".join(f"{name}=" for name in sorted(named))
        raise UnsafeEnvironmentError(
            f"a copy of the Claude client cannot take {given}: the SDK would use an HTTP or "
            "token client of its own, outside the egress guard and the DRAINCHECK_LLM "
            "opt-in. Build a new client instead (ANTHROPIC_PROFILE picks the profile)."
        )


def _keep_credential(
    client: anthropic.Anthropic | anthropic.AsyncAnthropic, options: dict[str, Any]
) -> dict[str, Any]:
    """The copy() options, plus this client's credential provider, as the SDK passes it on.

    The SDK's copy() hands a profile's provider (and its token cache) only to an exact
    Anthropic or AsyncAnthropic, not to a subclass: without this, the copy would have no
    credential. A static key or token is passed on by copy() itself, and a key or token
    given to the copy replaces the provider, as in the SDK.
    """
    if options.get("api_key") or options.get("auth_token"):
        return options
    if client.api_key is not None or client.auth_token is not None or client.credentials is None:
        return options
    extra: dict[str, Any] = {"credentials": client.credentials}
    # The token cache is shared while the copy keeps the API URL, as in
    # anthropic._client._keeps_base_url.
    requested = options.get("base_url")
    current = str(client.base_url).rstrip("/")
    if requested is None or str(httpx2.URL(requested)).rstrip("/") == current:
        extra["_token_cache"] = client._token_cache
    return {**options, "_extra_kwargs": {**(options.get("_extra_kwargs") or {}), **extra}}


class GuardedAnthropic(anthropic.Anthropic):
    """The client that :func:`claude_client` builds.

    Its copies (``copy()`` and ``with_options()``) keep its guarded HTTP client and its
    credential. A copy refuses profile=, config=, credentials= and http_client=, and checks
    the environment again unless the client was built with ``check_env=False``. Build it
    with :func:`claude_client`: the class itself adds no guard to a client made directly.
    """

    _check_env: bool = True  # claude_client sets it from its check_env

    def copy(self, **options: Any) -> Self:
        _refuse_unguarded(options)  # first: before anything is built
        if self._check_env:
            check_environment()  # the SDK reads ANTHROPIC_CUSTOM_HEADERS again for a copy
        client = super().copy(**_keep_credential(self, options))
        client._check_env = self._check_env
        return client

    # The SDK's with_options is an alias of its own copy(), which would skip the one above.
    with_options = copy


class AsyncGuardedAnthropic(anthropic.AsyncAnthropic):
    """The async twin of :class:`GuardedAnthropic`, built by :func:`async_claude_client`."""

    _check_env: bool = True  # async_claude_client sets it from its check_env

    def copy(self, **options: Any) -> Self:
        _refuse_unguarded(options)  # first: before anything is built
        if self._check_env:
            check_environment()
        client = super().copy(**_keep_credential(self, options))
        client._check_env = self._check_env
        return client

    with_options = copy  # as in GuardedAnthropic


def claude_client(
    *,
    transport: httpx2.BaseTransport | None = None,
    check_env: bool = True,
) -> GuardedAnthropic:
    """The Claude client. `transport` replaces the network layer, in tests only.

    Without `transport` the client would open real connections, so it needs
    DRAINCHECK_LLM=1 and raises :class:`LLMNotEnabled` before building anything otherwise.
    `check_env=False` skips :func:`~draincheck.llm.egress.check_environment`; the explicit
    base URL and the guarded transport still keep every request on api.anthropic.com.

    The client is a :class:`GuardedAnthropic`, an ``anthropic.Anthropic``. Its copies
    (``copy()``, ``with_options()``) are checked too: each runs check_environment again
    (unless `check_env` is False), since the SDK reads ANTHROPIC_CUSTOM_HEADERS anew for a
    copy. A copy also refuses profile=, config=, credentials= and http_client= with
    :class:`UnsafeEnvironmentError`: with them, the SDK would use an HTTP or token client of
    its own, outside the egress guard and the DRAINCHECK_LLM opt-in.

    The timeout is left at the SDK default (10 min, 5 s connect), which keeps the SDK's
    "use streaming for long requests" check. :func:`~draincheck.llm.retry.with_retries`
    gives each attempt its own timeout.
    """
    if transport is None:
        _require_opt_in()  # first: before the environment check and any credential read
    if check_env:
        check_environment()
    client = GuardedAnthropic(
        base_url=API_URL,  # explicit: beats ANTHROPIC_BASE_URL and a profile's base_url
        http_client=anthropic_http_client(transport),
        max_retries=0,  # with_retries retries, and starts none after the trial's deadline
        open_telemetry=False,  # no spans; the ANTHROPIC_OPEN_TELEMETRY* variables are not read
        **credential_kwargs(token_http_client(transport)),
    )
    client._check_env = check_env
    return client


def async_claude_client(
    *,
    transport: httpx2.AsyncBaseTransport | None = None,
    token_transport: httpx2.BaseTransport | None = None,
    check_env: bool = True,
) -> AsyncGuardedAnthropic:
    """The async twin of :func:`claude_client`.

    A profile's token refresh is synchronous (the SDK runs it on a worker thread), so it
    gets a guarded sync client of its own, built on `token_transport`. Unless both
    transports are given, a real one would be built, so DRAINCHECK_LLM=1 is needed. An
    ``httpx2.MockTransport`` serves as both.

    The client is an :class:`AsyncGuardedAnthropic`, an ``anthropic.AsyncAnthropic``. As
    with :func:`claude_client`, its copies run check_environment again (unless `check_env`
    is False), and refuse profile=, config=, credentials= and http_client=.
    """
    if transport is None or token_transport is None:
        _require_opt_in()  # first, as in claude_client
    if check_env:
        check_environment()
    client = AsyncGuardedAnthropic(
        base_url=API_URL,
        http_client=async_anthropic_http_client(transport),
        max_retries=0,
        open_telemetry=False,
        **credential_kwargs(token_http_client(token_transport)),
    )
    client._check_env = check_env
    return client
