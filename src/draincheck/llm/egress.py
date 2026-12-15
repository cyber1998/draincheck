# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""Keep every Claude request on https://api.anthropic.com.

Three layers, each enough on its own to keep traffic on api.anthropic.com:

1. :func:`check_environment` refuses to start when a variable would change where Claude
   traffic goes or what it carries. It fails closed, with a message saying what to unset.
2. The client is built with an explicit ``base_url`` (see :mod:`draincheck.llm.client`),
   which beats ``ANTHROPIC_BASE_URL`` and a profile's ``base_url`` for API requests.
3. Its HTTP client ignores proxy and CA-bundle variables (``trust_env=False``), never
   follows redirects, and sends through :class:`AnthropicOnlyTransport`, which refuses any
   request that is not for https://api.anthropic.com:443 before a socket opens. Token
   refreshes for an ``ant auth login`` profile use :func:`token_http_client`, held to the
   same rule.
"""

from __future__ import annotations

import os
import socket
import sys
from collections.abc import Mapping

import anthropic
import httpx2

API_URL = "https://api.anthropic.com"
API_HOST = "api.anthropic.com"

# LANGSMITH_GATEWAY values that leave the gateway off.
_FALSE = frozenset({"", "0", "false", "no", "off"})
# The SDK's own timeout for token exchanges (anthropic/lib/credentials/_constants.py).
TOKEN_TIMEOUT = 30.0


class EgressBlockedError(anthropic.AnthropicError):
    """A request was about to leave for somewhere other than https://api.anthropic.com.

    It subclasses `anthropic.AnthropicError`, so the SDK raises it as it is: it is not
    wrapped in `APIConnectionError`, and so it is never retried.
    """


class UnsafeEnvironmentError(anthropic.AnthropicError):
    """A variable in the environment would redirect or alter Claude traffic."""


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
    # trust_env=False: no SSL_CERT_FILE or SSL_CERT_DIR. On macOS and Windows the system
    # trust store is used, through truststore. A transport takes a proxy only when given one.
    return httpx2.HTTPTransport(
        trust_env=False,
        limits=anthropic.DEFAULT_CONNECTION_LIMITS,
        socket_options=_keepalive_options(),
    )


def _async_direct_transport() -> httpx2.AsyncHTTPTransport:
    return httpx2.AsyncHTTPTransport(
        trust_env=False,
        limits=anthropic.DEFAULT_CONNECTION_LIMITS,
        socket_options=_keepalive_options(),
    )


def _allowed(url: httpx2.URL) -> bool:
    return url.scheme == "https" and url.host == API_HOST and url.port in (None, 443)


def _refuse(request: httpx2.Request) -> None:
    """Raise EgressBlockedError unless `request` is for https://api.anthropic.com:443."""
    if not _allowed(request.url):
        # netloc is host[:port]: it never holds user info.
        raise EgressBlockedError(
            f"refused a request to {request.url.scheme}://{request.url.netloc.decode()}: "
            f"only {API_URL} is allowed"
        )
    if request.headers.get("host", API_HOST) != API_HOST:
        raise EgressBlockedError("refused a request whose Host header is not api.anthropic.com")


class AnthropicOnlyTransport(httpx2.BaseTransport):
    """Sends a request only if it is for https://api.anthropic.com:443.

    `inner` is the transport that does the sending. Tests pass a mock; by default it is a
    direct connection that ignores proxy and CA-bundle variables.
    """

    def __init__(self, inner: httpx2.BaseTransport | None = None) -> None:
        self._inner = inner if inner is not None else _direct_transport()

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        _refuse(request)
        return self._inner.handle_request(request)

    def close(self) -> None:
        self._inner.close()


class AsyncAnthropicOnlyTransport(httpx2.AsyncBaseTransport):
    """The async twin of :class:`AnthropicOnlyTransport`."""

    def __init__(self, inner: httpx2.AsyncBaseTransport | None = None) -> None:
        self._inner = inner if inner is not None else _async_direct_transport()

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        _refuse(request)
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self._inner.aclose()


def anthropic_http_client(inner: httpx2.BaseTransport | None = None) -> httpx2.Client:
    """The SDK's default client settings, minus proxies, CA-bundle variables and redirects."""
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
    """For ``ant auth login`` token refreshes: the same rules, and the SDK's 30 s timeout."""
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
    """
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
    if environ.get("LANGSMITH_GATEWAY", "").strip().lower() not in _FALSE:
        raise UnsafeEnvironmentError("LANGSMITH_GATEWAY is set; it reroutes model calls. Unset it.")
