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

import asyncio
import contextlib
import importlib
import os
import re
import threading
from collections.abc import Callable, Mapping
from typing import Any, Self

import anthropic
import httpx2
from anthropic import _client as sdk_client

# The opt-in lives in egress, next to the only code that makes a real connection.
from draincheck.llm.egress import (
    API_URL,
    NOT_ENABLED,
    OPT_IN,
    AnthropicOnlyTransport,
    AsyncAnthropicOnlyTransport,
    LLMNotEnabled,
    UnsafeEnvironmentError,
    _refuse_unless_mock,
    _require_opt_in,
    anthropic_http_client,
    async_anthropic_http_client,
    check_environment,
    token_http_client,
)

__all__ = [
    "ALLOWED_COPY_OPTIONS",
    "NOT_ENABLED",
    "OPT_IN",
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
# The variables whose values the SDK's profile errors can quote: the profile's name, and the
# config directory in a file's path.
_PROFILE_VARIABLES = ("ANTHROPIC_PROFILE", "ANTHROPIC_CONFIG_DIR")

# A static credential is printable ASCII, with no space.
_CREDENTIAL = re.compile(r"[\x21-\x7e]+")

# The options a copy (copy(), with_options()) may take. Each is a copy() option of both
# Anthropic and AsyncAnthropic in anthropic 2.20.0 and 2.21.0. None of them brings an HTTP or
# token client: the copy keeps the guarded HTTP client, so a key, a token, a base URL or a
# header given here still goes through the egress guard. open_telemetry= is allowed only
# when the copy's traces stay off (see _without_traces).
# The copy() options left out, and so refused:
# - http_client: it replaces the guarded HTTP client.
# - profile, config: the SDK builds a CredentialsFile with no HTTP client. Its token refresh
#   then runs on a plain httpx2.Client(timeout=30) that trusts the environment, and goes to
#   the profile's own base_url.
# - credentials: it hands over a provider that may own such a client. On the SDK's own
#   classes, credentials=None starts the SDK's credential search, which builds them too.
# - _extra_kwargs: the SDK passes it straight to the constructor, so it can carry any of the
#   above. A caller's is refused unless it is empty; copy() passes its own (_copy_options).
# An option that a later 2.x adds is refused too, until it is checked and listed here.
ALLOWED_COPY_OPTIONS = (
    "api_key",
    "auth_token",
    "webhook_key",
    "base_url",
    "timeout",
    "max_retries",
    "default_headers",
    "set_default_headers",
    "default_query",
    "set_default_query",
    "middleware",
    "open_telemetry",
)

# The mark of a client this module builds. claude_client, async_claude_client and copy()
# pass it to the constructor as _draincheck_guard=, and the constructor refuses to build a
# client without it.
_BUILT_HERE = object()


def credential_kwargs(
    token_client: Callable[[], httpx2.Client], environ: Mapping[str, str] = os.environ
) -> dict[str, Any]:
    """Constructor arguments for your own credential.

    An ``ANTHROPIC_API_KEY`` or ``ANTHROPIC_AUTH_TOKEN`` in the environment is static: the
    SDK reads it itself, and `token_client` is not called. One with a space, a line break or
    a character outside ASCII in it was not copied right, and is refused by its variable's
    name. When it shadows a profile, the
    SDK's own warning is logged once, for the process environment only (see
    :func:`_warn_if_a_profile_is_shadowed`). Otherwise the ``ant auth login`` profile
    (``ANTHROPIC_PROFILE``, else ``<config_dir>/active_config``, else ``default``) is loaded
    with the client that ``token_client()`` builds, so its token refreshes pass the same
    egress check. A profile that pins another API URL is refused, also when the SDK refuses
    it first for not being https. When the profile fails, the token client is closed.

    No error shows a URL: a pinned URL can hold a secret, in its user info or its query.
    Nor does it show the value of ANTHROPIC_PROFILE or ANTHROPIC_CONFIG_DIR. The SDK's own
    error is not chained to ours either, as cause or as context.
    """
    __tracebackhide__ = True  # pytest would print `environ`, which can hold a credential
    static = [n for n in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN") if environ.get(n)]
    for name in static:
        if not _CREDENTIAL.fullmatch(environ[name]):
            raise anthropic.CredentialsError(
                f"{name} has a space, a line break or another character in it that no "
                "credential has. Copy it again."
            )
    if static:
        if environ is os.environ:
            _warn_if_a_profile_is_shadowed()
        return {}
    http_client = token_client()
    failure: anthropic.AnthropicError | None = None
    try:
        profile = anthropic.CredentialsFile(http_client=http_client)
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
    except BaseException:
        http_client.close()
        raise
    if failure is None and pinned is not None and pinned != API_URL:
        failure = UnsafeEnvironmentError(PINNED_ELSEWHERE)
    if failure is not None:
        http_client.close()  # the profile is refused, so nothing will use its token client
        raise failure
    return {"credentials": profile, "default_headers": headers}


def _warn_if_a_profile_is_shadowed() -> None:
    """Log the SDK's warning that a key or token in the environment shadows a profile.

    The SDK logs it when it builds an Anthropic or AsyncAnthropic, but not a subclass such
    as ours. So this calls the SDK's own check, ``static_credential_from_env(warn=True)``.
    It warns when a profile or federation setting is there to shadow (ANTHROPIC_PROFILE,
    ANTHROPIC_CONFIG_DIR, an active_config file, the federation variables), and when both
    ANTHROPIC_API_KEY and ANTHROPIC_AUTH_TOKEN are set. It reads os.environ and the
    active_config file only, builds no HTTP client, and logs each warning once per process.
    The warning names the variable, never its value. If a later SDK drops the function, or
    the check fails (on an active_config that is not UTF-8, say), nothing is logged.
    """
    check = getattr(sdk_client, "static_credential_from_env", None)
    if callable(check):
        # Only a warning: a file it cannot read must not stop the client from being built.
        with contextlib.suppress(Exception):
            check(warn=True)


def _no_credentials(err: anthropic.CredentialsError) -> str:
    """Say how to sign in, with the SDK's reason unless the reason holds a URL, or may quote
    the value of a variable: a key pasted into the wrong variable must not be printed.

    This covers only the errors raised while the client is built. The SDK reads the profile's
    credentials file on the first request, and its errors there can still quote the profile's
    name.
    """
    reason = str(err)
    if "://" in reason:
        return f"{NO_CREDENTIALS} (The SDK's reason is left out: it holds a URL.)"
    quoted = [name for name in _PROFILE_VARIABLES if os.environ.get(name)]
    if quoted:
        return (
            f"{NO_CREDENTIALS} (The SDK's reason is left out: it may quote the value of "
            f"{' or '.join(quoted)}. Run `ant auth status` to see why.)"
        )
    return f"{NO_CREDENTIALS} ({reason})"


# What _without_traces returns for an open_telemetry= value that a copy refuses.
_TRACES_ON = object()


def _without_traces(option: object) -> object:
    """The open_telemetry= value to give the SDK for a copy given ``open_telemetry=option``,
    or _TRACES_ON when the copy would have traces.

    None keeps this client's own option (the SDK's _copy_open_telemetry), which the
    factories turned off, and False is off: both are given as they are. A mapping is
    resolved once, as the SDK resolves it. In anthropic 2.20.0 and 2.21.0, resolving a
    mapping never reads the environment (only None does), so the result is the copy's: it
    must have traces off. The copy is given a snapshot of that result, with every mapping in
    it copied into a plain dict, and other values (a tracer_provider, say) kept as they are.
    The SDK resolves the snapshot again, never the caller's mapping, so what it uses is what
    was checked. True, any other value, and a mapping the SDK cannot resolve, are refused.
    """
    if option is None or option is False:
        return option
    if not isinstance(option, Mapping):
        return _TRACES_ON
    try:
        tracing = importlib.import_module("anthropic._tracing")
        snapshot = _plain(tracing.resolve_open_telemetry(option))
    except Exception:  # a later SDK without the resolver, or a mapping it cannot resolve
        return _TRACES_ON
    traces = snapshot.get("traces") if isinstance(snapshot, dict) else None
    if isinstance(traces, dict) and traces.get("enabled") is False:
        return snapshot
    return _TRACES_ON


def _plain(value: object) -> object:
    """`value` with every mapping in it, at any depth, copied into a plain dict. Other values
    are kept as they are."""
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    return value


def _refuse_unlisted(options: Mapping[str, Any]) -> dict[str, Any]:
    """Refuse every copy() option outside ALLOWED_COPY_OPTIONS, and open_telemetry= with
    traces on. Return the options to copy with: open_telemetry=, if given, is the value that
    was checked (see _without_traces).

    A caller's _extra_kwargs= is refused unless it is empty, whatever it holds. The message
    names the options, never their values. This runs before anything is built, and before
    the SDK's own TypeError for a name it does not know.
    """
    checked = dict(options)
    refused = {name for name in options if name not in ALLOWED_COPY_OPTIONS}
    extra = options.get("_extra_kwargs", {})
    if isinstance(extra, Mapping) and len(extra) == 0:
        refused.discard("_extra_kwargs")
    if "open_telemetry" in options:
        checked["open_telemetry"] = _without_traces(options["open_telemetry"])
        if checked["open_telemetry"] is _TRACES_ON:
            refused.add("open_telemetry")
    if refused:
        given = ", ".join(f"{name}=" for name in sorted(refused))
        raise UnsafeEnvironmentError(
            f"a copy of the Claude client cannot take {given}. A copy takes only the options "
            "in draincheck.llm.client.ALLOWED_COPY_OPTIONS, and open_telemetry= only with "
            "traces off. Other options can give the SDK an HTTP or token client of its own, "
            "outside the egress guard and the DRAINCHECK_LLM opt-in; traces go to the "
            "process's OpenTelemetry exporters. Build a new client instead (ANTHROPIC_PROFILE "
            "picks the profile)."
        )
    return checked


def _copy_options(
    client: anthropic.Anthropic | anthropic.AsyncAnthropic, options: Mapping[str, Any]
) -> dict[str, Any]:
    """The checked copy() options, plus the _extra_kwargs that the copy's constructor needs.

    They hold the mark that this module built the copy, and this client's credential
    provider, as the SDK passes it on. The SDK's copy() hands a profile's provider (and its
    token cache) only to an exact Anthropic or AsyncAnthropic, not to a subclass: without
    this, the copy would have no credential. A static key or token is passed on by copy()
    itself, and a key or token given to the copy replaces the provider, as in the SDK.
    """
    extra: dict[str, Any] = {"_draincheck_guard": _BUILT_HERE}
    replaced = bool(options.get("api_key") or options.get("auth_token"))
    static = client.api_key is not None or client.auth_token is not None
    if not replaced and not static and client.credentials is not None:
        extra["credentials"] = client.credentials
        # The token cache is shared while the copy keeps the API URL, as in
        # anthropic._client._keeps_base_url.
        requested = options.get("base_url")
        current = str(client.base_url).rstrip("/")
        if requested is None or str(httpx2.URL(requested)).rstrip("/") == current:
            extra["_token_cache"] = client._token_cache
    # The caller's own _extra_kwargs, if any, is empty (_refuse_unlisted): this replaces it.
    return {**options, "_extra_kwargs": extra}


def _refuse_unless_built_here(
    kwargs: dict[str, Any],
    factory: str,
    http_type: type[httpx2.Client] | type[httpx2.AsyncClient],
    guard_type: type[AnthropicOnlyTransport] | type[AsyncAnthropicOnlyTransport],
) -> None:
    """Refuse to build a guarded client that this module is not building.

    It pops the mark (``_draincheck_guard=``) that the factories and copy() pass: without
    it, the client is being built directly. Then it checks what they pass, in case a later
    SDK builds a copy some other way: the guarded HTTP client, no profile= or config=, and a
    credentials= provider only if it refreshes through the guarded token client. That one
    is checked because copy() passes on ``client.credentials``, which can be assigned to.
    Each refusal comes before anything is built.
    """
    if kwargs.pop("_draincheck_guard", None) is not _BUILT_HERE:
        raise UnsafeEnvironmentError(
            f"build the Claude client with {factory}(). Built directly, the SDK would give it "
            "an HTTP client of its own that reads proxies and ANTHROPIC_BASE_URL from the "
            "environment, with no DRAINCHECK_LLM opt-in and no egress guard."
        )
    named = [name for name in ("profile", "config") if name in kwargs]
    if named:
        given = ", ".join(f"{name}=" for name in named)
        raise UnsafeEnvironmentError(
            f"the Claude client cannot take {given}: the SDK would refresh the profile's "
            "token on an HTTP client of its own, outside the egress guard."
        )
    if not _is_guarded(kwargs.get("http_client"), http_type, guard_type):
        raise UnsafeEnvironmentError(
            "the Claude client needs the guarded HTTP client that draincheck.llm.egress "
            "builds: an AnthropicOnlyTransport, no mounts, trust_env off and "
            "follow_redirects off."
        )
    provider = kwargs.get("credentials")
    if provider is not None and not _refreshes_through_the_guard(provider):
        raise UnsafeEnvironmentError(
            "the Claude client cannot take credentials= from a provider that refreshes its "
            "token outside the egress guard. Build a new client instead (ANTHROPIC_PROFILE "
            "picks the profile)."
        )


def _refreshes_through_the_guard(provider: object) -> bool:
    """Whether the credential `provider` gets its tokens only through the guarded token client.

    Only an ``anthropic.CredentialsFile`` is taken, not a subclass or another kind of
    provider. In anthropic 2.20.0 and 2.21.0 it refreshes a user_oauth token, and builds its
    oidc_federation delegate, on its ``_http_client``; without one, it builds a plain
    ``httpx2.Client(timeout=30)`` that trusts the environment and needs no opt-in.
    credential_kwargs gives it the client that token_http_client builds, a sync client for
    the async Claude client too, and the SDK keeps that client when it binds the provider,
    or a copy of it, to a copy's URL (for_base_url).
    """
    if type(provider) is not anthropic.CredentialsFile:
        return False
    token_client = getattr(provider, "_http_client", None)
    return _is_guarded(token_client, httpx2.Client, AnthropicOnlyTransport)


def _is_guarded(
    http_client: object,
    http_type: type[httpx2.Client] | type[httpx2.AsyncClient],
    guard_type: type[AnthropicOnlyTransport] | type[AsyncAnthropicOnlyTransport],
) -> bool:
    """Whether `http_client` sends only through the egress guard, as egress builds it.

    httpx2 (2.16) has no public name for a client's transport or its mounts, so this reads
    ``_transport`` and ``_mounts``; if a later httpx2 drops them, the check fails. Every mount
    counts, not only a proxy's: a request that a mount matches skips the transport.
    ``trust_env`` and ``follow_redirects`` are public. A redirect would go through the
    transport too, so redirects off is a second layer, as in egress.

    The transport must be exactly `guard_type`: a subclass could override handle_request and
    skip the check. The HTTP client may be a subclass of `http_type`, because
    ``anthropic.DefaultHttpxClient``, which egress builds, is one. So a subclass of
    ``httpx2.Client`` that overrides ``send`` is not caught.
    """
    if not isinstance(http_client, http_type):
        return False
    transport = getattr(http_client, "_transport", None)
    mounts = getattr(http_client, "_mounts", None)
    return (
        type(transport) is guard_type
        and isinstance(mounts, Mapping)
        and len(mounts) == 0
        and http_client.trust_env is False
        and http_client.follow_redirects is False
    )


def _sdk_copy[Client](copy: Callable[..., Client], options: Mapping[str, Any]) -> Client:
    """Call the SDK's copy() with `options`, keeping the SDK's echo of a URL out of the error.

    For an oidc_federation profile that pins no URL, the SDK binds the copy's provider to
    the copy's base_url, and refuses one that is not https with an error that quotes it,
    query included. That error, and any other credential error that holds a URL, is
    replaced, and the replacement is raised after the except block, as in credential_kwargs,
    so that the SDK's error is neither its cause nor its context. Other errors are raised as
    they are.
    """
    failure: UnsafeEnvironmentError | None = None
    try:
        return copy(**options)
    except anthropic.CredentialsError as err:
        if _NOT_HTTPS in str(err):
            failure = UnsafeEnvironmentError(
                "a copy of the Claude client cannot take this base_url=: the profile needs an "
                f"https URL, and the Claude client sends only to {API_URL}"
            )
        elif "://" in str(err):
            failure = UnsafeEnvironmentError(
                "the SDK refused the profile for the base_url= given to a copy of the Claude "
                "client. Its reason is left out: it holds a URL."
            )
        else:
            raise
    raise failure


class GuardedAnthropic(anthropic.Anthropic):
    """The client that :func:`claude_client` builds. Built any other way, it is refused.

    The constructor raises :class:`UnsafeEnvironmentError`, before anything is built, unless
    claude_client() or copy() calls it. So ``GuardedAnthropic()`` and ``type(client)()`` are
    refused: the SDK would give such a client an HTTP client of its own, which reads proxies
    and ANTHROPIC_BASE_URL from the environment, with no opt-in and no egress guard. The
    constructor also checks that it gets the guarded HTTP client (an AnthropicOnlyTransport,
    no mounts, trust_env off, follow_redirects off), no profile= or config=, and a
    credentials= provider only if it refreshes through the guarded token client.

    Its copies (``copy()`` and ``with_options()``) keep the guarded HTTP client and the
    credential. A copy takes only the options in :data:`ALLOWED_COPY_OPTIONS`, and
    open_telemetry= only with traces off. It refuses every other one, http_client=, profile=,
    config=, credentials= and _extra_kwargs= among them. A copy also checks the environment
    again, unless the client was built with ``check_env=False``, as only a test client is.
    """

    _check_env: bool = True  # claude_client sets it from its check_env

    def __init__(self, **kwargs: Any) -> None:
        _refuse_unless_built_here(kwargs, "claude_client", httpx2.Client, AnthropicOnlyTransport)
        super().__init__(**kwargs)

    def copy(self, **options: Any) -> Self:
        checked = _refuse_unlisted(options)  # first: before anything is built
        if self._check_env:
            check_environment()  # the SDK reads ANTHROPIC_CUSTOM_HEADERS again for a copy
        client = _sdk_copy(super().copy, _copy_options(self, checked))
        client._check_env = self._check_env
        return client

    # The SDK's with_options is an alias of its own copy(), which would skip the one above.
    with_options = copy


class AsyncGuardedAnthropic(anthropic.AsyncAnthropic):
    """The client that :func:`async_claude_client` builds. Built any other way, it is
    refused: the async twin of :class:`GuardedAnthropic`.

    Its constructor needs the guarded async HTTP client (an AsyncAnthropicOnlyTransport). A
    credentials= provider must refresh through the guarded token client, a sync one as for
    the sync client. A copy takes only the options in :data:`ALLOWED_COPY_OPTIONS`, and
    open_telemetry= only with traces off. It refuses every other one, http_client=,
    profile=, config=, credentials= and _extra_kwargs= among them.
    """

    _check_env: bool = True  # async_claude_client sets it from its check_env

    def __init__(self, **kwargs: Any) -> None:
        _refuse_unless_built_here(
            kwargs, "async_claude_client", httpx2.AsyncClient, AsyncAnthropicOnlyTransport
        )
        super().__init__(**kwargs)

    def copy(self, **options: Any) -> Self:
        checked = _refuse_unlisted(options)  # first: before anything is built
        if self._check_env:
            check_environment()
        client = _sdk_copy(super().copy, _copy_options(self, checked))
        client._check_env = self._check_env
        return client

    with_options = copy  # as in GuardedAnthropic


def _kept(
    built: list[httpx2.Client | httpx2.AsyncClient], build: Callable[[], httpx2.Client]
) -> Callable[[], httpx2.Client]:
    """`build`, adding the client it builds to `built`."""

    def build_and_keep() -> httpx2.Client:
        client = build()
        built.append(client)
        return client

    return build_and_keep


def _close(built: list[httpx2.Client | httpx2.AsyncClient]) -> None:
    """Close the HTTP clients that a factory built before one of its steps failed.

    None of them has sent anything. An async one is closed on an event loop of its own, in a
    thread: this is sync code, and may run inside the caller's event loop. A client that
    fails to close is left: the error to raise is the one that made the factory fail.
    """
    for http_client in built:
        if isinstance(http_client, httpx2.Client):
            with contextlib.suppress(Exception):
                http_client.close()
        else:
            closer = threading.Thread(target=_aclose, args=(http_client,))
            closer.start()
            closer.join()


def _aclose(http_client: httpx2.AsyncClient) -> None:
    """Close `http_client` on an event loop of its own (see _close)."""
    with contextlib.suppress(Exception):
        asyncio.run(http_client.aclose())


def _refuse_test_hooks_outside_tests(check_env: bool, *transports: object) -> None:
    """Refuse the factories' test hooks outside tests, before anything is built.

    An injected transport must be an ``httpx2.MockTransport``. ``check_env=False`` needs
    every transport injected: so a client that skips the environment check, and each of its
    copies, is a test client on a mock.
    """
    for transport in transports:
        if transport is not None:
            _refuse_unless_mock(transport)
    if not check_env and any(transport is None for transport in transports):
        raise UnsafeEnvironmentError(
            "check_env=False is for tests only: it needs every transport injected, as an "
            "httpx2.MockTransport. A client that connects for real always checks the "
            "environment."
        )


def claude_client(
    *,
    transport: httpx2.BaseTransport | None = None,
    check_env: bool = True,
) -> GuardedAnthropic:
    """The Claude client. `transport` replaces the network layer, in tests only.

    Without `transport` the client would open real connections, so it needs
    DRAINCHECK_LLM=1 and raises :class:`LLMNotEnabled` before building anything otherwise.
    `transport` must be an ``httpx2.MockTransport``. `check_env=False` skips
    :func:`~draincheck.llm.egress.check_environment` and needs `transport`: only a test
    client may skip it. Another transport, or check_env=False without one, raises
    :class:`UnsafeEnvironmentError` before anything is built. The explicit base URL and the
    guarded transport keep every request on api.anthropic.com either way.

    The client is a :class:`GuardedAnthropic`, an ``anthropic.Anthropic``. Its copies
    (``copy()``, ``with_options()``) are checked too: each runs check_environment again
    (unless `check_env` is False), since the SDK reads ANTHROPIC_CUSTOM_HEADERS anew for a
    copy. A copy takes only the options in :data:`ALLOWED_COPY_OPTIONS`, and open_telemetry=
    only with traces off. It refuses every other one with :class:`UnsafeEnvironmentError`,
    http_client=, profile=, config=, credentials= and _extra_kwargs= among them: with those,
    the SDK would use an HTTP or token client of its own, outside the egress guard and the
    DRAINCHECK_LLM opt-in.

    A profile's token client is built only when the profile is used: with a key, it is not.
    The credential is read before the client's HTTP client is built, and if a step fails,
    the HTTP clients built so far are closed.
    The timeout is left at the SDK default (10 min, 5 s connect), which keeps the SDK's
    "use streaming for long requests" check. :func:`~draincheck.llm.retry.with_retries`
    gives each attempt its own timeout.
    """
    _refuse_test_hooks_outside_tests(check_env, transport)  # first: arguments only
    if transport is None:
        _require_opt_in()  # before the environment check and any credential read
    if check_env:
        check_environment()
    built: list[httpx2.Client | httpx2.AsyncClient] = []  # closed if a later step fails
    try:
        # The credential first: if it fails, the client's HTTP client is never built.
        credentials = credential_kwargs(_kept(built, lambda: token_http_client(transport)))
        http_client = anthropic_http_client(transport)
        built.append(http_client)
        client = GuardedAnthropic(
            base_url=API_URL,  # explicit: beats ANTHROPIC_BASE_URL and a profile's base_url
            http_client=http_client,
            max_retries=0,  # with_retries retries, and starts none after the trial's deadline
            open_telemetry=False,  # no spans; the ANTHROPIC_OPEN_TELEMETRY* variables unread
            _draincheck_guard=_BUILT_HERE,
            **credentials,
        )
    except BaseException:
        _close(built)
        raise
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
    gets a guarded sync client of its own, built on `token_transport` when the profile is
    used. Unless both transports are given, a real one could be built, so DRAINCHECK_LLM=1
    is needed. An ``httpx2.MockTransport`` serves as both; any other transport is refused,
    and ``check_env=False`` needs both. As in :func:`claude_client`, the credential is read
    first, and if a step fails, the HTTP clients built so far are closed.

    The client is an :class:`AsyncGuardedAnthropic`, an ``anthropic.AsyncAnthropic``. As
    with :func:`claude_client`, its copies run check_environment again (unless `check_env`
    is False). A copy takes only the options in :data:`ALLOWED_COPY_OPTIONS`, and
    open_telemetry= only with traces off. It refuses every other one, http_client=,
    profile=, config=, credentials= and _extra_kwargs= among them.
    """
    _refuse_test_hooks_outside_tests(check_env, transport, token_transport)  # first
    if transport is None or token_transport is None:
        _require_opt_in()  # then the gate, as in claude_client
    if check_env:
        check_environment()
    built: list[httpx2.Client | httpx2.AsyncClient] = []  # closed if a later step fails
    try:
        credentials = credential_kwargs(_kept(built, lambda: token_http_client(token_transport)))
        http_client = async_anthropic_http_client(transport)
        built.append(http_client)
        client = AsyncGuardedAnthropic(
            base_url=API_URL,
            http_client=http_client,
            max_retries=0,
            open_telemetry=False,
            _draincheck_guard=_BUILT_HERE,
            **credentials,
        )
    except BaseException:
        _close(built)
        raise
    client._check_env = check_env
    return client
