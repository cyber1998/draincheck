# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""Keep every Claude request on https://api.anthropic.com.

Three layers, each enough on its own to keep traffic on api.anthropic.com:

1. :func:`check_environment` refuses to start when a variable would change where Claude
   traffic goes or what it carries. It fails closed, with a message saying what to unset.
2. The client is built with an explicit ``base_url`` (see :mod:`draincheck.llm.client`),
   which beats ``ANTHROPIC_BASE_URL`` and a profile's ``base_url`` for API requests.
3. Its HTTP client ignores proxy and CA-bundle variables (``trust_env=False``), follows no
   redirect by default, and sends through :class:`AnthropicOnlyTransport`, which refuses any
   request that is not for https://api.anthropic.com:443 before a socket opens. Token
   refreshes for an ``ant auth login`` profile use :func:`token_http_client`, held to the
   same rule.

Only :func:`_direct_transport` and its async twin make a real network transport, and only
with DRAINCHECK_LLM=1, outside CI. Otherwise every builder here raises
:class:`LLMNotEnabled` unless it is given a transport. Only tests give one, and it must be
an ``httpx2.MockTransport``: any other is refused with :class:`UnsafeEnvironmentError`.
"""

from __future__ import annotations

import os
import re
import socket
import sys
from collections.abc import Mapping

import anthropic
import httpx2

API_URL = "https://api.anthropic.com"
API_HOST = "api.anthropic.com"

OPT_IN = "DRAINCHECK_LLM"
NOT_ENABLED = (
    "the Claude client is off. Set DRAINCHECK_LLM=1 to turn it on: the run then sends "
    "prompts and tool results to api.anthropic.com, using your own credentials."
)
# draincheck.llm never runs in CI. CI systems set these; a value other than the ones below
# (compared after strip() and lower()) counts as CI, so an unknown value fails safe.
CI_VARIABLES = ("CI", "GITHUB_ACTIONS")
_NOT_CI = frozenset({"", "0", "false", "no"})

# The LANGSMITH_GATEWAY values that leave the gateway off in langchain-core 1.8.5, besides
# unset and empty. It compares value.lower() with them, without strip(): " false" and "off"
# turn the gateway on, with the value as its URL.
_GATEWAY_OFF = frozenset({"false", "0", "no"})
# What h11, under httpx2, refuses in a header's value: a space or tab at either end, and these
# control characters anywhere.
_NOT_A_HEADER_VALUE = re.compile(rb"\A[ \t]|[ \t]\Z|[\x00\n\v\f\r]")
# The SDK's own timeout for token exchanges (anthropic/lib/credentials/_constants.py).
TOKEN_TIMEOUT = 30.0


class EgressBlockedError(anthropic.AnthropicError):
    """A request was about to leave for somewhere other than https://api.anthropic.com.

    It subclasses `anthropic.AnthropicError`, so the SDK raises it as it is: it is not
    wrapped in `APIConnectionError`, and so it is never retried.
    """


class UnsafeEnvironmentError(anthropic.AnthropicError):
    """A variable in the environment, or an option given to a copy of the client, would
    redirect or alter Claude traffic."""


class LLMNotEnabled(anthropic.AnthropicError):
    """A real connection to Claude was asked for without the opt-in, DRAINCHECK_LLM=1, or
    in CI."""

    def __init__(self, message: str = NOT_ENABLED) -> None:
        super().__init__(message)


def _require_opt_in() -> None:
    """Raise LLMNotEnabled in CI, and unless DRAINCHECK_LLM is exactly 1.

    CI or GITHUB_ACTIONS set to anything but "", "0", "false" or "no" counts as CI. The
    message names the variable, never its value.
    """
    for name in CI_VARIABLES:
        value = os.environ.get(name)
        if value is not None and value.strip().lower() not in _NOT_CI:
            raise LLMNotEnabled(
                f"the Claude client is off: {name} is set, and draincheck.llm never runs in "
                "CI, not even with DRAINCHECK_LLM=1."
            )
    if os.environ.get(OPT_IN) != "1":
        raise LLMNotEnabled()


def _keepalive_options() -> list[tuple[int, int, int]]:
    """The TCP keepalive options the SDK sets on its own transport (anthropic/_base_client.py)."""
    options = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    if hasattr(socket, "TCP_KEEPINTVL"):
        options.append((socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 60))
    elif sys.platform == "darwin":
        options.append((socket.IPPROTO_TCP, getattr(socket, "TCP_KEEPALIVE", 0x10), 60))
    if hasattr(socket, "TCP_KEEPCNT"):
        options.append((socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 5))
    if hasattr(socket, "TCP_KEEPIDLE"):
        options.append((socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 60))
    return options


def _direct_transport() -> httpx2.HTTPTransport:
    """A real network transport, so it needs DRAINCHECK_LLM=1.

    Only this function and its async twin make one.
    """
    _require_opt_in()
    # trust_env=False: no SSL_CERT_FILE or SSL_CERT_DIR. On macOS and Windows the system
    # trust store is used, through truststore. A transport takes a proxy only when given one.
    return httpx2.HTTPTransport(
        trust_env=False,
        limits=anthropic.DEFAULT_CONNECTION_LIMITS,
        socket_options=_keepalive_options(),
    )


def _async_direct_transport() -> httpx2.AsyncHTTPTransport:
    """The async twin of :func:`_direct_transport`. It needs DRAINCHECK_LLM=1 too."""
    _require_opt_in()
    return httpx2.AsyncHTTPTransport(
        trust_env=False,
        limits=anthropic.DEFAULT_CONNECTION_LIMITS,
        socket_options=_keepalive_options(),
    )


def _refuse_unless_mock(inner: object) -> None:
    """Refuse an injected transport that is not an ``httpx2.MockTransport`` (or a subclass).

    Injecting a transport skips the DRAINCHECK_LLM opt-in and the CI refusal, so it is for
    tests only. A mock serves both sync and async clients. The check is on the type only, so
    a mock whose handler forwards to a real transport passes it (the URL and Host check,
    :func:`_refuse`, still runs first), and the test suite's network guard, in
    tests/conftest.py, is the layer that stops such a handler.
    """
    if not isinstance(inner, httpx2.MockTransport):
        raise UnsafeEnvironmentError(
            "an injected transport is for tests only, and must be an httpx2.MockTransport. "
            "Leave it out to connect for real, with DRAINCHECK_LLM=1."
        )


def _allowed(url: httpx2.URL) -> bool:
    return url.scheme == "https" and url.host == API_HOST and url.port in (None, 443)


def _refuse(request: httpx2.Request) -> None:
    """Raise EgressBlockedError unless `request` is for https://api.anthropic.com:443, and
    each of its headers can be sent.

    h11 would refuse such a header too, but its error quotes the whole value, which can be a
    credential. This one names the header.
    """
    if not _allowed(request.url):
        # netloc is host[:port]: it never holds user info.
        raise EgressBlockedError(
            f"refused a request to {request.url.scheme}://{request.url.netloc.decode()}: "
            f"only {API_URL} is allowed"
        )
    if request.headers.get("host", API_HOST) != API_HOST:
        raise EgressBlockedError("refused a request whose Host header is not api.anthropic.com")
    for name, value in request.headers.raw:
        if _NOT_A_HEADER_VALUE.search(value):
            raise EgressBlockedError(
                f"refused a request whose {name.decode()} header has a line break in it, or a "
                "space at an end: is there one in your credential?"
            )


class AnthropicOnlyTransport(httpx2.BaseTransport):
    """Sends a request only if it is for https://api.anthropic.com:443.

    This transport is the boundary: every request and every redirect hop goes through it.
    ``follow_redirects=False`` is a second layer by default: the SDK can turn redirects on for
    one request, and this transport still checks each hop.

    `inner` is the transport that does the sending. By default it is a direct connection that
    ignores proxy and CA-bundle variables, which needs DRAINCHECK_LLM=1 (:class:`LLMNotEnabled`
    otherwise). Only tests pass one, and it must be an ``httpx2.MockTransport``
    (:class:`UnsafeEnvironmentError` otherwise).
    """

    def __init__(self, inner: httpx2.BaseTransport | None = None) -> None:
        if inner is None:
            inner = _direct_transport()
        else:
            _refuse_unless_mock(inner)
        self._inner = inner

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        _refuse(request)
        return self._inner.handle_request(request)

    def close(self) -> None:
        self._inner.close()


class AsyncAnthropicOnlyTransport(httpx2.AsyncBaseTransport):
    """The async twin of :class:`AnthropicOnlyTransport`. An injected `inner` must be an
    ``httpx2.MockTransport`` here too: it serves async requests as well."""

    def __init__(self, inner: httpx2.AsyncBaseTransport | None = None) -> None:
        if inner is None:
            inner = _async_direct_transport()
        else:
            _refuse_unless_mock(inner)
        self._inner = inner

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        _refuse(request)
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self._inner.aclose()


def anthropic_http_client(inner: httpx2.BaseTransport | None = None) -> httpx2.Client:
    """The SDK's default client settings, minus proxies, CA-bundle variables and redirects.

    Without `inner` it connects for real, so it needs DRAINCHECK_LLM=1. An `inner` (tests
    only) must be an ``httpx2.MockTransport``.
    """
    return anthropic.DefaultHttpxClient(
        transport=AnthropicOnlyTransport(inner),
        # No HTTP(S)_PROXY / ALL_PROXY / system proxy, no SSL_CERT_FILE / SSL_CERT_DIR.
        trust_env=False,
        follow_redirects=False,  # a 3xx becomes an APIStatusError, not a second request
    )


def async_anthropic_http_client(
    inner: httpx2.AsyncBaseTransport | None = None,
) -> httpx2.AsyncClient:
    """The async twin of :func:`anthropic_http_client`."""
    return anthropic.DefaultAsyncHttpxClient(
        transport=AsyncAnthropicOnlyTransport(inner),
        trust_env=False,
        follow_redirects=False,
    )


def token_http_client(inner: httpx2.BaseTransport | None = None) -> httpx2.Client:
    """For ``ant auth login`` token refreshes: the same rules, and the SDK's 30 s timeout.

    Without `inner` it connects for real, so it needs DRAINCHECK_LLM=1. An `inner` (tests
    only) must be an ``httpx2.MockTransport``.
    """
    return httpx2.Client(
        transport=AnthropicOnlyTransport(inner),
        trust_env=False,
        follow_redirects=False,
        timeout=TOKEN_TIMEOUT,
    )


def check_environment(environ: Mapping[str, str] = os.environ) -> None:
    """Refuse to start when the environment would send Claude traffic elsewhere.

    The messages name the variable, never its value: a URL or a header line can hold a
    credential.

    :func:`~draincheck.llm.client.claude_client` and its async twin run this check when they
    build the client, and their copies (``copy()``, ``with_options()``) run it again, since
    the SDK reads ANTHROPIC_CUSTOM_HEADERS anew for a copy. Only a test client, built on a
    mock transport, may skip it (``check_env=False``).

    A copy also takes only the options in
    :data:`~draincheck.llm.client.ALLOWED_COPY_OPTIONS`, and open_telemetry= only with traces
    off. It refuses every other one, http_client=, profile=, config=, credentials= and
    _extra_kwargs= among them: with those, the SDK would use an HTTP or token client of its
    own, outside the egress guard and the DRAINCHECK_LLM opt-in.
    """
    __tracebackhide__ = True  # pytest would print `environ`, which can hold a credential
    for name in ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_URL"):
        value = environ.get(name)
        if value and value.rstrip("/") != API_URL:
            raise UnsafeEnvironmentError(
                f"{name} points somewhere other than {API_URL}; this agent only talks to "
                f"{API_URL}. Unset it."
            )
    if "ANTHROPIC_CUSTOM_HEADERS" in environ:
        raise UnsafeEnvironmentError(
            "ANTHROPIC_CUSTOM_HEADERS is set; it can replace the credential or API version "
            "on every request. Unset it."
        )
    # ChatAnthropic only: a proxy for every call, and the LangSmith gateway as base URL.
    if environ.get("ANTHROPIC_PROXY"):
        raise UnsafeEnvironmentError(
            "ANTHROPIC_PROXY is set; this agent never uses a proxy. Unset it."
        )
    gateway = environ.get("LANGSMITH_GATEWAY")
    if gateway and gateway.lower() not in _GATEWAY_OFF:
        raise UnsafeEnvironmentError("LANGSMITH_GATEWAY is set; it reroutes model calls. Unset it.")
