# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""Offline tests for the opt-in Claude client, draincheck.llm.

Every client here sends through an httpx2.MockTransport behind the egress guard, so no test
reaches the network and the host check always runs. Tests that turn DRAINCHECK_LLM on either
inject mock transports (the network fixture puts a mock where a real transport would be
built), or build real ones under the RealNetwork recorder (the real fixture) and close them
without sending. The network guard in tests/conftest.py is under every test too, and refuses
a DNS lookup, a connection or a real transport's send to a host that is not loopback.
"""

from __future__ import annotations

import pytest

pytest.importorskip("anthropic")
pytest.importorskip("httpx2")

import ast
import asyncio
import atexit
import dataclasses
import importlib
import inspect
import json
import logging
import os
import re
import socket
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, NoReturn

import anthropic
import httpx2
from anthropic import _client as sdk_client
from anthropic.lib._scoped_client import _copy_client_with_bearer_auth, copy_scoped_client
from anthropic.lib._stainless_helpers import helper_header
from anthropic.lib.credentials import _auth as sdk_auth
from anthropic.lib.credentials import _constants as sdk_constants
from anthropic.types.beta import BetaMessage, BetaToolParam

from draincheck.llm import (
    API_URL,
    BETAS,
    EFFORTS,
    THINKING,
    AnthropicOnlyTransport,
    AsyncAnthropicOnlyTransport,
    AsyncGuardedAnthropic,
    BudgetExceeded,
    ClaudeSettings,
    EgressBlockedError,
    GuardedAnthropic,
    LLMNotEnabled,
    Price,
    SpendMeter,
    UnsafeEnvironmentError,
    anthropic_http_client,
    async_anthropic_http_client,
    async_claude_client,
    check_environment,
    claude_client,
    credential_kwargs,
    egress,
    price_of,
    retry,
    spend,
    token_http_client,
    with_retries,
)
from draincheck.llm import client as client_module
from draincheck.runner import AgentDidNotFinish

FAKE_KEY = "sk-ant-api03-FAKE-offline-test-key"
OLD_ACCESS = "fake-expired-access-token"
REFRESH = "fake-refresh-token"
NEW_ACCESS = "fake-refreshed-access-token"
SECRETS = (FAKE_KEY, OLD_ACCESS, REFRESH, NEW_ACCESS)
KEY_LIKE = "sk-ant-api03-not-a-real-key-123"  # as if pasted into the wrong variable
MESSAGES_URL = f"{API_URL}/v1/messages"
TOKEN_URL = f"{API_URL}/v1/oauth/token"
MODES = ["sync", "async"]
OPUS = "claude-opus-5-5"
TOKEN_JSON = {"access_token": NEW_ACCESS, "expires_in": 3600, "token_type": "Bearer"}


def message_json(**changes: Any) -> dict[str, Any]:
    """A Messages API response body."""
    body: dict[str, Any] = {
        "id": "msg_fake",
        "type": "message",
        "role": "assistant",
        "model": OPUS,
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    body.update(changes)
    return body


def canned(request: httpx2.Request) -> httpx2.Response:
    if request.url.path == "/v1/oauth/token":
        return httpx2.Response(200, json=TOKEN_JSON)
    return httpx2.Response(200, json=message_json())


class Recorder:
    """An httpx2.MockTransport that keeps every request it is asked to send."""

    def __init__(self, respond: Callable[[httpx2.Request], httpx2.Response] = canned) -> None:
        self.requests: list[httpx2.Request] = []
        self._respond = respond
        self.transport = httpx2.MockTransport(self._handle)

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self._respond(request)

    @property
    def urls(self) -> list[str]:
        return [str(request.url) for request in self.requests]


@pytest.fixture(autouse=True)
def home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """No Claude, LangSmith, LangChain, proxy or CI settings, an empty HOME and SDK config
    directory, and a fake key.

    The SDK looks for profiles in ANTHROPIC_CONFIG_DIR first, then in %APPDATA% on Windows,
    and only then under HOME, so the config directory is set too. CI and GITHUB_ACTIONS
    would turn the client off, so the tests that turn it on run the same on GitHub Actions.

    langsmith caches what it reads from the environment. Unless that cache is cleared too,
    a shell with LANGSMITH_TRACING=true keeps tracing on, and a ChatAnthropic call here
    would post its trace to LangSmith. So it is cleared once the variables are gone, and
    again at the end, so that no later test sees what this one read.
    """
    for name in list(os.environ):
        upper = name.upper()
        prefixes = ("ANTHROPIC_", "LANGSMITH_", "LANGCHAIN_", "DRAINCHECK_LLM")
        if upper.startswith(prefixes) or upper.endswith("_PROXY"):
            monkeypatch.delenv(name)
    for name in ("CI", "GITHUB_ACTIONS"):
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "home"
    path.mkdir()
    monkeypatch.setenv("HOME", str(path))
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(path / ".config" / "anthropic"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    forget_langsmith_settings()
    yield path
    forget_langsmith_settings()


def forget_langsmith_settings() -> None:
    """Clear langsmith's cache of environment reads (langsmith.utils.get_env_var), if
    langsmith is installed."""
    try:
        langsmith_utils = importlib.import_module("langsmith.utils")
    except ImportError:
        return
    langsmith_utils.get_env_var.cache_clear()


class TestAShellThatTracesToLangSmith:
    """LangSmith tracing turned on in the shell, and already read by langsmith, before the
    home fixture runs: a class-scoped fixture is set up before every function-scoped one."""

    @pytest.fixture(scope="class", autouse=True)
    def tracing_shell(self) -> Iterator[None]:
        langsmith_utils = pytest.importorskip("langsmith.utils")
        with pytest.MonkeyPatch.context() as shell:
            shell.setenv("LANGSMITH_TRACING", "true")
            shell.setenv("LANGSMITH_API_KEY", "fake-langsmith-key")
            shell.setenv("LANGSMITH_ENDPOINT", "http://127.0.0.1:9")
            langsmith_utils.get_env_var.cache_clear()
            assert langsmith_utils.tracing_is_enabled() is True  # read, so now cached
            yield
            left = langsmith_utils.get_env_var.cache_info().currsize
        langsmith_utils.get_env_var.cache_clear()
        assert left == 0  # home cleared the cache as the test ended: nothing it read is left

    def test_langsmith_tracing_is_off_inside_a_test(self) -> None:
        langsmith_utils = importlib.import_module("langsmith.utils")
        assert "LANGSMITH_TRACING" not in os.environ
        assert langsmith_utils.tracing_is_enabled() is False


def test_the_sdk_reads_profiles_from_the_temporary_config_dir(
    monkeypatch: pytest.MonkeyPatch, home: Path, tmp_path: Path
) -> None:
    # On Windows the SDK would read %APPDATA%\Anthropic, not HOME, without
    # ANTHROPIC_CONFIG_DIR. Here it reads the test's own directory on every platform.
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    with monkeypatch.context() as windows:
        windows.setattr(sys, "platform", "win32")
        config_dir = sdk_constants._config_dir()
    assert config_dir == home / ".config" / "anthropic"
    assert sdk_constants._config_dir() == config_dir


@pytest.fixture
def guard_checks(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The URL of every request the egress guard inspects, in order."""
    seen: list[str] = []
    check = egress._refuse

    def counting(request: httpx2.Request) -> None:
        seen.append(str(request.url))
        check(request)

    monkeypatch.setattr(egress, "_refuse", counting)
    return seen


def say_hi(client: anthropic.Anthropic, headers: dict[str, str] | None = None) -> None:
    client.messages.create(
        model=OPUS,
        max_tokens=16,
        messages=[{"role": "user", "content": "hi"}],
        extra_headers=headers,
    )


def send_hi(
    mode: str,
    recorder: Recorder,
    *,
    options: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> None:
    """Send one small request through a sync or an async client built on `recorder`."""
    if mode == "sync":
        client = claude_client(transport=recorder.transport)
        say_hi(client.with_options(**options) if options else client, headers)
        return

    async def run() -> None:
        client = async_claude_client(
            transport=recorder.transport, token_transport=recorder.transport
        )
        if options:
            client = client.with_options(**options)
        await client.messages.create(
            model=OPUS,
            max_tokens=16,
            messages=[{"role": "user", "content": "hi"}],
            extra_headers=headers,
        )

    asyncio.run(run())


def build(
    mode: str, recorder: Recorder, *, check_env: bool = True
) -> GuardedAnthropic | AsyncGuardedAnthropic:
    """A sync or an async client on `recorder`. Building one sends nothing."""
    if mode == "sync":
        return claude_client(transport=recorder.transport, check_env=check_env)
    return async_claude_client(
        transport=recorder.transport, token_transport=recorder.transport, check_env=check_env
    )


def send(*clients: anthropic.Anthropic | anthropic.AsyncAnthropic) -> None:
    """Send one small request through each client, in order, async ones in one event loop."""

    async def send_all() -> None:
        for client in clients:
            if isinstance(client, anthropic.Anthropic):
                say_hi(client)
            else:
                await client.messages.create(
                    model=OPUS, max_tokens=16, messages=[{"role": "user", "content": "hi"}]
                )

    asyncio.run(send_all())


class RealNetwork:
    """Watches the real transports: records each one built and each one closed, and each
    request handed to one, which it refuses. DNS lookups are refused too, so nothing leaves
    the machine."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.built: list[str] = []
        self.transports: list[httpx2.HTTPTransport | httpx2.AsyncHTTPTransport] = []
        self.closed: list[httpx2.HTTPTransport | httpx2.AsyncHTTPTransport] = []
        self.sent: list[tuple[str, str]] = []
        sync_init = httpx2.HTTPTransport.__init__
        async_init = httpx2.AsyncHTTPTransport.__init__
        sync_close = httpx2.HTTPTransport.close
        async_close = httpx2.AsyncHTTPTransport.aclose

        def built_sync(transport: httpx2.HTTPTransport, *args: Any, **kwargs: Any) -> None:
            self.built.append("sync")
            self.transports.append(transport)
            sync_init(transport, *args, **kwargs)

        def built_async(transport: httpx2.AsyncHTTPTransport, *args: Any, **kwargs: Any) -> None:
            self.built.append("async")
            self.transports.append(transport)
            async_init(transport, *args, **kwargs)

        def closed_sync(transport: httpx2.HTTPTransport) -> None:
            self.closed.append(transport)
            sync_close(transport)

        async def closed_async(transport: httpx2.AsyncHTTPTransport) -> None:
            self.closed.append(transport)
            await async_close(transport)

        def refuse(transport: object, request: httpx2.Request) -> NoReturn:
            self.sent.append((request.method, str(request.url)))
            raise httpx2.ConnectError("refused by the test: a real transport", request=request)

        async def refuse_async(transport: object, request: httpx2.Request) -> NoReturn:
            refuse(transport, request)

        def no_dns(*args: object, **kwargs: object) -> NoReturn:
            raise OSError("refused by the test: a DNS lookup")

        monkeypatch.setattr(httpx2.HTTPTransport, "__init__", built_sync)
        monkeypatch.setattr(httpx2.AsyncHTTPTransport, "__init__", built_async)
        monkeypatch.setattr(httpx2.HTTPTransport, "close", closed_sync)
        monkeypatch.setattr(httpx2.AsyncHTTPTransport, "aclose", closed_async)
        monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", refuse)
        monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", refuse_async)
        monkeypatch.setattr(socket, "getaddrinfo", no_dns)

    def all_closed(self) -> bool:
        """Whether every real transport built so far has been closed."""
        return all(any(made is shut for shut in self.closed) for made in self.transports)


@pytest.fixture
def real(monkeypatch: pytest.MonkeyPatch) -> RealNetwork:
    return RealNetwork(monkeypatch)


def chain_text(error: BaseException) -> str:
    """The text of an exception and of every exception it came from."""
    parts: list[str] = []
    current: BaseException | None = error
    while current is not None and len(parts) < 40:
        parts += [str(current), repr(current)]
        current = current.__cause__ or current.__context__
    return "\n".join(parts)


# 1. check_environment


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("ANTHROPIC_BASE_URL", "https://evil.example"),
        ("ANTHROPIC_API_URL", "https://evil.example"),
        ("ANTHROPIC_CUSTOM_HEADERS", "x: y"),
        ("ANTHROPIC_PROXY", "http://127.0.0.1:1"),
        ("LANGSMITH_GATEWAY", "1"),
        # langchain-core 1.8.5 neither strips the value nor knows "off": each of these turns
        # the gateway on, with the value as its URL.
        ("LANGSMITH_GATEWAY", "off"),
        ("LANGSMITH_GATEWAY", " false"),
        ("LANGSMITH_GATEWAY", "false "),
    ],
)
def test_check_environment_refuses_redirecting_variables(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(UnsafeEnvironmentError, match=name):
        check_environment()
    recorder = Recorder()
    with pytest.raises(UnsafeEnvironmentError, match=name):
        claude_client(transport=recorder.transport)
    with pytest.raises(UnsafeEnvironmentError, match=name):
        async_claude_client(transport=recorder.transport, token_transport=recorder.transport)
    assert recorder.requests == []


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
        ("ANTHROPIC_BASE_URL", "https://api.anthropic.com/"),
        ("ANTHROPIC_API_URL", "https://api.anthropic.com/"),
        ("LANGSMITH_GATEWAY", "0"),
        ("LANGSMITH_GATEWAY", "false"),
        ("LANGSMITH_GATEWAY", "FALSE"),  # compared after lower()
        ("LANGSMITH_GATEWAY", "no"),
        ("LANGSMITH_GATEWAY", ""),
    ],
)
def test_check_environment_accepts_harmless_values(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    check_environment()
    recorder = Recorder()
    say_hi(claude_client(transport=recorder.transport))
    assert recorder.urls == [MESSAGES_URL]


def test_check_environment_never_echoes_a_value() -> None:
    secret = "fake-secret-in-env"
    for name, value in [
        ("ANTHROPIC_BASE_URL", f"https://user:{secret}@evil.example"),
        ("ANTHROPIC_API_URL", f"https://user:{secret}@evil.example"),
        ("ANTHROPIC_CUSTOM_HEADERS", f"x-api-key: {secret}"),
        ("ANTHROPIC_PROXY", f"http://user:{secret}@127.0.0.1:1"),
        ("LANGSMITH_GATEWAY", secret),
    ]:
        with pytest.raises(UnsafeEnvironmentError, match=name) as caught:
            check_environment({name: value})
        assert secret not in chain_text(caught.value)


@pytest.mark.parametrize("mode", MODES)
def test_the_explicit_base_url_holds_without_the_check(
    monkeypatch: pytest.MonkeyPatch, guard_checks: list[str], mode: str
) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://evil.example")
    monkeypatch.setenv("ANTHROPIC_API_URL", "https://evil.example")
    recorder = Recorder()
    if mode == "sync":
        say_hi(claude_client(transport=recorder.transport, check_env=False))
    else:
        client = async_claude_client(
            transport=recorder.transport, token_transport=recorder.transport, check_env=False
        )
        asyncio.run(
            client.messages.create(
                model=OPUS, max_tokens=16, messages=[{"role": "user", "content": "hi"}]
            )
        )
    # The request went where the code says, not where the variables say; the guard agreed.
    assert recorder.urls == [MESSAGES_URL]
    assert guard_checks == [MESSAGES_URL]


# 2. Proxy variables


def test_proxy_variables_are_ignored(monkeypatch: pytest.MonkeyPatch, real: RealNetwork) -> None:
    for name in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    recorder = Recorder()
    sync_client = claude_client(transport=recorder.transport)
    async_client = async_claude_client(
        transport=recorder.transport, token_transport=recorder.transport
    )
    token_client = token_http_client(recorder.transport)
    for http in (sync_client._client, async_client._client, token_client):
        assert http._mounts == {}
        assert http.trust_env is False
        assert http.follow_redirects is False
    assert isinstance(sync_client._client._transport, AnthropicOnlyTransport)
    assert isinstance(async_client._client._transport, AsyncAnthropicOnlyTransport)
    assert isinstance(token_client._transport, AnthropicOnlyTransport)

    # The real transports behind the guard would connect directly too. Building one, with
    # the opt-in, opens no socket.
    monkeypatch.setenv("DRAINCHECK_LLM", "1")
    direct = egress._direct_transport()
    async_direct = egress._async_direct_transport()
    assert type(direct._pool).__name__ == "ConnectionPool"
    assert type(async_direct._pool).__name__ == "AsyncConnectionPool"
    direct.close()
    asyncio.run(async_direct.aclose())
    assert real.built == ["sync", "async"]
    assert real.all_closed()

    send_hi("sync", recorder)
    send_hi("async", recorder)
    assert recorder.urls == [MESSAGES_URL, MESSAGES_URL]
    assert real.sent == []


# 3. Redirects


@pytest.mark.parametrize("mode", MODES)
def test_a_redirect_is_not_followed(mode: str) -> None:
    recorder = Recorder(
        lambda request: httpx2.Response(
            307, headers={"location": "https://evil.example/v1/messages"}
        )
    )
    with pytest.raises(anthropic.APIStatusError) as caught:
        send_hi(mode, recorder)
    assert caught.value.status_code == 307
    assert recorder.urls == [MESSAGES_URL]


@pytest.mark.parametrize("mode", MODES)
def test_a_redirect_that_one_request_turns_on_is_still_checked(
    guard_checks: list[str], mode: str
) -> None:
    elsewhere = "https://evil.example/v1/messages"
    recorder = Recorder(lambda request: httpx2.Response(307, headers={"location": elsewhere}))
    client = build(mode, recorder)

    async def post() -> None:
        sent = client.post(
            "/v1/messages", cast_to=object, body={}, options={"follow_redirects": True}
        )
        if inspect.isawaitable(sent):
            await sent

    with pytest.raises(EgressBlockedError, match=r"evil\.example"):
        asyncio.run(post())
    assert guard_checks == [MESSAGES_URL, elsewhere]
    assert recorder.urls == [MESSAGES_URL]


# 4. Other destinations


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "base_url",
    ["https://evil.example", "http://api.anthropic.com", "https://api.anthropic.com:8443"],
)
def test_other_destinations_are_blocked_and_not_retried(
    guard_checks: list[str], mode: str, base_url: str
) -> None:
    recorder = Recorder()
    # max_retries=2: the SDK would retry a connection error, but not the guard's refusal.
    with pytest.raises(EgressBlockedError, match=re.escape(f"only {API_URL} is allowed")):
        send_hi(mode, recorder, options={"base_url": base_url, "max_retries": 2})
    assert recorder.requests == []
    assert guard_checks == [f"{base_url}/v1/messages"]


def test_the_refusal_does_not_show_user_info() -> None:
    recorder = Recorder()
    with pytest.raises(EgressBlockedError) as caught:
        send_hi("sync", recorder, options={"base_url": "https://user:fake-pw@evil.example"})
    assert "evil.example" in str(caught.value)
    assert "fake-pw" not in chain_text(caught.value)
    assert recorder.requests == []


# 5. Host header


@pytest.mark.parametrize("mode", MODES)
def test_a_changed_host_header_is_refused(mode: str) -> None:
    recorder = Recorder()
    with pytest.raises(EgressBlockedError, match="Host header"):
        send_hi(mode, recorder, headers={"Host": "evil.example"})
    assert recorder.requests == []


# A header value that HTTP does not allow. The HTTP library refuses it too, but its error
# quotes the whole value, which can be a credential.

NOT_A_HEADER_VALUE = [
    b"x\r",
    b"x\n",
    b"x\r\ny",
    b" x",
    b"x ",
    b"\tx",
    b"x\t",
    b"x\x00",
    b"x\vy",
    b"\f",
]


@pytest.mark.parametrize("value", NOT_A_HEADER_VALUE)
def test_the_guard_refuses_each_value_the_http_library_would_quote(value: bytes) -> None:
    h11 = pytest.importorskip("h11")
    headers = [(b"Host", b"api.anthropic.com"), (b"Authorization", value)]
    with pytest.raises(h11.LocalProtocolError, match="Illegal header value") as quoted:
        h11.Request(method="POST", target="/v1/messages", headers=headers)
    assert repr(value) in str(quoted.value)
    with pytest.raises(EgressBlockedError, match="Authorization header") as caught:
        egress._refuse(httpx2.Request("POST", MESSAGES_URL, headers=headers))
    assert repr(value) not in str(caught.value)


@pytest.mark.parametrize("value", [b"", b"x", b"Bearer x", b"x \t y", b"\xff"])
def test_the_guard_lets_a_value_pass_that_http_allows(value: bytes) -> None:
    egress._refuse(httpx2.Request("POST", MESSAGES_URL, headers=[(b"Authorization", value)]))


@pytest.mark.parametrize("mode", MODES)
def test_a_credential_with_a_line_break_is_not_sent_or_shown(mode: str) -> None:
    recorder = Recorder()
    with pytest.raises(EgressBlockedError, match="Authorization header") as caught:
        send_hi(mode, recorder, options={"api_key": f"{KEY_LIKE}\r", "max_retries": 2})
    assert KEY_LIKE not in chain_text(caught.value)
    assert recorder.requests == []


# 6. Profile credentials (`ant auth login`)


def write_profile(home: Path, *, base_url: str | None = None, name: str = "default") -> None:
    """A fake `ant auth login` profile whose access token has expired."""
    config_dir = home / ".config" / "anthropic"
    (config_dir / "configs").mkdir(parents=True, exist_ok=True)
    (config_dir / "credentials").mkdir(exist_ok=True)
    config: dict[str, Any] = {
        "authentication": {"type": "user_oauth", "client_id": "fake-client-id"},
        "organization_id": "org_fake",
        "workspace_id": "wrkspc_fake",
    }
    if base_url is not None:
        config["base_url"] = base_url
    config_file = config_dir / "configs" / f"{name}.json"
    config_file.write_text(json.dumps(config))
    config_file.chmod(0o644)
    credentials = config_dir / "credentials" / f"{name}.json"
    credentials.write_text(
        json.dumps(
            {
                "version": "1.0",
                "type": "oauth_token",
                "access_token": OLD_ACCESS,
                "expires_at": 1,
                "refresh_token": REFRESH,
            }
        )
    )
    credentials.chmod(0o600)


def write_federation_profile(home: Path, *, base_url: str | None = None) -> None:
    """A fake oidc_federation profile: its token is exchanged for the identity token in a
    file, at the URL it pins, else at the client's URL."""
    config_dir = home / ".config" / "anthropic"
    (config_dir / "configs").mkdir(parents=True, exist_ok=True)
    identity_token = home / "identity-token.jwt"
    identity_token.write_text("fake.identity.token")
    config: dict[str, Any] = {
        "authentication": {
            "type": "oidc_federation",
            "federation_rule_id": "fdrl_fake",
            "identity_token": {"source": "file", "path": str(identity_token)},
        },
        "organization_id": "org_fake",
    }
    if base_url is not None:
        config["base_url"] = base_url
    config_file = config_dir / "configs" / "default.json"
    config_file.write_text(json.dumps(config))
    config_file.chmod(0o644)


@pytest.mark.parametrize("mode", MODES)
def test_a_profile_token_is_refreshed_through_the_guard(
    monkeypatch: pytest.MonkeyPatch,
    home: Path,
    guard_checks: list[str],
    real: RealNetwork,
    mode: str,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    write_profile(home)
    recorder = Recorder()
    send_hi(mode, recorder)
    # Had the token client lost its mock, the refresh would have gone to a real transport.
    assert real.built == []
    assert real.sent == []
    assert [(request.method, str(request.url)) for request in recorder.requests] == [
        ("POST", TOKEN_URL),
        ("POST", MESSAGES_URL),
    ]
    assert guard_checks == [TOKEN_URL, MESSAGES_URL]
    token_request, messages_request = recorder.requests
    assert json.loads(token_request.content) == {
        "grant_type": "refresh_token",
        "refresh_token": REFRESH,
        "client_id": "fake-client-id",
    }
    assert messages_request.headers["authorization"] == f"Bearer {NEW_ACCESS}"
    assert messages_request.headers["anthropic-workspace-id"] == "wrkspc_fake"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("pin", ["config file", "ANTHROPIC_BASE_URL"])
def test_a_profile_pinned_elsewhere_is_refused(
    monkeypatch: pytest.MonkeyPatch, home: Path, mode: str, pin: str
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    pinned = "https://user:fake-pin-secret@evil.example"
    if pin == "config file":
        write_profile(home, base_url=pinned)
    else:
        write_profile(home)
        monkeypatch.setenv("ANTHROPIC_BASE_URL", pinned)
    recorder = Recorder()
    # check_env=False: the profile check holds without check_environment.
    with pytest.raises(UnsafeEnvironmentError, match="pins an API URL other than") as caught:
        build(mode, recorder, check_env=False)
    assert recorder.requests == []
    assert "fake-pin-secret" not in chain_text(caught.value)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("pin", ["config file", "ANTHROPIC_BASE_URL"])
def test_a_profile_pinned_to_plain_http_is_refused_without_showing_the_url(
    monkeypatch: pytest.MonkeyPatch, home: Path, mode: str, pin: str
) -> None:
    # The SDK refuses a URL that is not https before this code sees it, and its message
    # quotes the URL, query and all.
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    secret = "fake-query-secret"
    pinned = f"http://evil.example/v1?token={secret}"
    if pin == "config file":
        write_profile(home, base_url=pinned)
    else:
        write_profile(home)
        monkeypatch.setenv("ANTHROPIC_BASE_URL", pinned)
    recorder = Recorder()
    with pytest.raises(UnsafeEnvironmentError, match="pins an API URL other than") as caught:
        build(mode, recorder, check_env=False)
    # Not in the error, nor in one it is chained to: the SDK's own is not kept, even as
    # the hidden __context__.
    assert secret not in chain_text(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    assert recorder.requests == []


def test_no_credentials_says_how_to_sign_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The SDK's reason is shown when it can quote neither a URL nor a variable's value: here
    # neither ANTHROPIC_PROFILE nor ANTHROPIC_CONFIG_DIR is set.
    default_config_dir(monkeypatch, tmp_path)
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    recorder = Recorder()
    with pytest.raises(anthropic.CredentialsError, match="ant auth login") as caught:
        claude_client(transport=recorder.transport)
    assert "Config file not found" in str(caught.value)
    assert recorder.requests == []


@pytest.mark.parametrize("name", ["ANTHROPIC_PROFILE", "ANTHROPIC_CONFIG_DIR"])
def test_a_credentials_error_never_shows_a_variables_value(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    # The SDK's reason quotes the profile's name, and the config directory in a path.
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setenv(name, KEY_LIKE if name == "ANTHROPIC_PROFILE" else str(tmp_path / KEY_LIKE))
    recorder = Recorder()
    with pytest.raises(anthropic.CredentialsError, match="ant auth login") as caught:
        claude_client(transport=recorder.transport)
    assert f"left out: it may quote the value of {name}" in str(caught.value)
    assert str(caught.value).endswith(". Run `ant auth status` to see why.)")
    assert KEY_LIKE not in chain_text(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    assert recorder.requests == []


def test_a_credentials_error_never_shows_a_url(monkeypatch: pytest.MonkeyPatch) -> None:
    # An unusable profile name: the SDK's message quotes it.
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    secret = "fake-profile-secret"
    monkeypatch.setenv("ANTHROPIC_PROFILE", f"https://evil.example/?token={secret}")
    recorder = Recorder()
    with pytest.raises(anthropic.CredentialsError, match="ant auth login") as caught:
        claude_client(transport=recorder.transport)
    assert "left out" in str(caught.value)
    assert secret not in chain_text(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    assert recorder.requests == []


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"])
@pytest.mark.parametrize(
    "value",
    [
        f"{KEY_LIKE}\r",
        f"{KEY_LIKE}\n",
        f" {KEY_LIKE}",
        f"{KEY_LIKE} two",
        f"\u201c{KEY_LIKE}\u201d",
    ],
    ids=["carriage return", "line feed", "leading space", "two words", "curly quotes"],
)
def test_a_key_that_was_not_copied_whole_is_refused_and_not_shown(
    monkeypatch: pytest.MonkeyPatch, mode: str, name: str, value: str
) -> None:
    # Regression: the client was built, and the first request failed with an error that the
    # HTTP library had put the whole key in. An agent server logs such an error.
    monkeypatch.setenv(name, value)
    recorder = Recorder()
    with pytest.raises(anthropic.CredentialsError, match=name) as caught:
        build(mode, recorder)
    assert KEY_LIKE not in chain_text(caught.value)
    assert recorder.requests == []


def test_a_static_credential_is_used_and_the_profile_is_not_read(
    monkeypatch: pytest.MonkeyPatch, home: Path
) -> None:
    write_profile(home, base_url="https://evil.example")  # refused, were it read
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "fake-static-token")
    recorder = Recorder()
    token_clients = TokenClients(recorder.transport)
    assert credential_kwargs(token_clients.build) == {}
    assert token_clients.built == 0  # no token client for a static credential
    say_hi(claude_client(transport=recorder.transport))
    assert recorder.urls == [MESSAGES_URL]
    assert recorder.requests[0].headers["authorization"] == "Bearer fake-static-token"


class TokenClients:
    """Builds guarded token clients on a mock, and counts them."""

    def __init__(self, transport: httpx2.MockTransport) -> None:
        self.built = 0
        self.clients: list[httpx2.Client] = []
        self._transport = transport

    def build(self) -> httpx2.Client:
        self.built += 1
        self.clients.append(token_http_client(self._transport))
        return self.clients[-1]


@pytest.mark.parametrize("credential", ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "profile"])
def test_the_token_client_is_built_only_for_a_profile(
    monkeypatch: pytest.MonkeyPatch, home: Path, credential: str
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    if credential == "profile":
        write_profile(home)
    else:
        monkeypatch.setenv(credential, "fake-static-credential")
    token_clients = TokenClients(Recorder().transport)
    kwargs = credential_kwargs(token_clients.build)
    assert token_clients.built == (1 if credential == "profile" else 0)
    assert ("credentials" in kwargs) is (credential == "profile")


@pytest.mark.parametrize("profile", ["pinned elsewhere", "missing"])
def test_a_refused_profile_closes_its_token_client(
    monkeypatch: pytest.MonkeyPatch, home: Path, profile: str
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    if profile == "pinned elsewhere":
        write_profile(home, base_url="https://evil.example")
    token_clients = TokenClients(Recorder().transport)
    with pytest.raises((UnsafeEnvironmentError, anthropic.CredentialsError)):
        credential_kwargs(token_clients.build)
    assert token_clients.built == 1
    assert token_clients.clients[0].is_closed


@pytest.mark.parametrize("error", [PermissionError, KeyboardInterrupt])
def test_any_other_error_closes_the_token_client_and_is_raised_as_it_is(
    monkeypatch: pytest.MonkeyPatch, home: Path, error: type[BaseException]
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    write_profile(home)
    failure = error("fake failure")

    def fail(profile: object) -> NoReturn:
        raise failure

    monkeypatch.setattr(anthropic.CredentialsFile, "extra_headers", fail)
    token_clients = TokenClients(Recorder().transport)
    with pytest.raises(error) as caught:
        credential_kwargs(token_clients.build)
    assert caught.value is failure
    assert token_clients.built == 1
    assert token_clients.clients[0].is_closed


# The SDK's warning that a key in the environment shadows a profile. It logs it for its own
# classes only, so credential_kwargs asks for it.


@pytest.fixture
def sdk_warnings(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> pytest.LogCaptureFixture:
    """What the anthropic logger logs, with the SDK's once-per-process warnings not yet seen."""
    monkeypatch.setattr(sdk_auth, "_warn_once_seen", set())
    caplog.set_level(logging.DEBUG, logger="anthropic")
    return caplog


def default_config_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """The SDK's config directory without ANTHROPIC_CONFIG_DIR: under the empty HOME, or in
    a fresh APPDATA on Windows. To the SDK, ANTHROPIC_CONFIG_DIR alone hints at a profile."""
    monkeypatch.delenv("ANTHROPIC_CONFIG_DIR")
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    return sdk_constants._config_dir()


def shadow_warnings(caught: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caught.records
        if record.levelno == logging.WARNING and "takes precedence" in record.getMessage()
    ]


@pytest.mark.parametrize("mode", MODES)
def test_a_key_that_shadows_a_profile_is_named_in_a_warning(
    monkeypatch: pytest.MonkeyPatch,
    home: Path,
    tmp_path: Path,
    real: RealNetwork,
    sdk_warnings: pytest.LogCaptureFixture,
    mode: str,
) -> None:
    # An ant auth login profile, made active, and a key in the environment that wins over it.
    config_dir = default_config_dir(monkeypatch, tmp_path)
    write_profile(home)
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "active_config").write_text("default\n")
    build(mode, Recorder())
    assert shadow_warnings(sdk_warnings) == [
        "ANTHROPIC_API_KEY is set and takes precedence over the SDK's profile / federation "
        "auto-discovery; unset ANTHROPIC_API_KEY to use the auto-discovered credential."
    ]
    assert FAKE_KEY not in sdk_warnings.text
    assert real.built == []  # the SDK's check reads files only
    assert real.sent == []


@pytest.mark.parametrize("mode", MODES)
def test_a_key_without_a_profile_logs_no_warning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sdk_warnings: pytest.LogCaptureFixture,
    mode: str,
) -> None:
    default_config_dir(monkeypatch, tmp_path)
    build(mode, Recorder())
    assert shadow_warnings(sdk_warnings) == []
    assert FAKE_KEY not in sdk_warnings.text


def test_only_the_process_environment_is_checked_for_a_shadowed_profile(
    home: Path, sdk_warnings: pytest.LogCaptureFixture
) -> None:
    # The SDK's check reads os.environ, which is not the environment given here.
    write_profile(home)
    token_clients = TokenClients(Recorder().transport)
    assert credential_kwargs(token_clients.build, {"ANTHROPIC_API_KEY": "fake-other-key"}) == {}
    assert shadow_warnings(sdk_warnings) == []
    assert token_clients.built == 0


def test_without_the_sdks_check_nothing_is_logged(
    monkeypatch: pytest.MonkeyPatch, home: Path, sdk_warnings: pytest.LogCaptureFixture
) -> None:
    write_profile(home)
    monkeypatch.delattr(sdk_client, "static_credential_from_env")  # as a later SDK might
    token_clients = TokenClients(Recorder().transport)
    assert credential_kwargs(token_clients.build) == {}
    assert shadow_warnings(sdk_warnings) == []


@pytest.mark.parametrize("mode", MODES)
def test_an_active_config_the_sdk_cannot_read_does_not_stop_the_build(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, real: RealNetwork, mode: str
) -> None:
    # With a key set, the SDK's check for a shadowed profile reads <config_dir>/active_config,
    # and raises on one that is not UTF-8. It is there for a warning only.
    config_dir = default_config_dir(monkeypatch, tmp_path)
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "active_config").write_bytes(b"\xff\xfe")
    with pytest.raises(UnicodeDecodeError):
        sdk_client.static_credential_from_env(warn=True)
    recorder = Recorder()
    client = build(mode, recorder)
    assert client.api_key == FAKE_KEY
    send(client)
    assert recorder.urls == [MESSAGES_URL]
    assert real.built == []
    assert real.sent == []


@pytest.mark.parametrize("failure", ["token refresh", "profile 401", "key 401"])
def test_no_credential_value_appears_in_an_error(
    monkeypatch: pytest.MonkeyPatch, home: Path, failure: str
) -> None:
    if failure != "key 401":
        monkeypatch.delenv("ANTHROPIC_API_KEY")
        write_profile(home)
    # A token endpoint that echoes the tokens back, and an API that refuses the credential.
    echo = {"error": "invalid_grant", "access_token": OLD_ACCESS, "refresh_token": REFRESH}
    unauthorized = {
        "type": "error",
        "error": {"type": "authentication_error", "message": "invalid credential"},
    }

    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/v1/oauth/token":
            if failure == "token refresh":
                return httpx2.Response(400, json=echo)
            return httpx2.Response(200, json=TOKEN_JSON)
        return httpx2.Response(401, json=unauthorized)

    recorder = Recorder(respond)
    with pytest.raises(anthropic.AnthropicError) as caught:
        say_hi(claude_client(transport=recorder.transport))
    assert recorder.requests
    text = chain_text(caught.value)
    for secret in SECRETS:
        assert secret not in text


# Copies of the client


def test_the_clients_are_sdk_clients_that_chat_anthropic_takes() -> None:
    langchain_anthropic = pytest.importorskip("langchain_anthropic")
    recorder = Recorder()
    sync_client = claude_client(transport=recorder.transport)
    async_client = async_claude_client(
        transport=recorder.transport, token_transport=recorder.transport
    )
    assert isinstance(sync_client, anthropic.Anthropic)
    assert isinstance(async_client, anthropic.AsyncAnthropic)
    assert type(sync_client) is GuardedAnthropic
    assert type(async_client) is AsyncGuardedAnthropic
    # Built only: nothing is sent.
    model = langchain_anthropic.ChatAnthropic(
        client=sync_client, async_client=async_client, model=OPUS
    )
    assert model._client is sync_client
    assert model._async_client is async_client
    assert recorder.requests == []


def plain_http_client(mode: str) -> httpx2.Client | httpx2.AsyncClient:
    """An HTTP client without the egress guard. It sits on a mock, so it cannot connect."""
    transport = Recorder().transport
    if mode == "sync":
        return httpx2.Client(transport=transport)
    return httpx2.AsyncClient(transport=transport)


def work_config() -> dict[str, Any]:
    """An in-memory profile config, pinned to another host with a secret in the URL."""
    return {
        "authentication": {"type": "user_oauth", "client_id": "fake-client-id"},
        "base_url": "https://user:fake-copy-secret@evil.example",
    }


# copy() options that a copy refuses, each with a value. The four that bring an HTTP or
# token client of the SDK's own are refused with None too. So is a name the SDK does not
# have (yet), and a caller's _extra_kwargs, whatever it holds: the SDK passes it straight to
# the constructor.
REFUSED_OPTIONS: dict[str, Callable[[str], dict[str, Any]]] = {
    "profile": lambda mode: {"profile": "work"},
    "profile=None": lambda mode: {"profile": None},
    "config": lambda mode: {"config": work_config()},
    "config=None": lambda mode: {"config": None},
    "credentials": lambda mode: {"credentials": anthropic.CredentialsFile(profile="work")},
    "credentials=None": lambda mode: {"credentials": None},
    "http_client": lambda mode: {"http_client": plain_http_client(mode)},
    "http_client=None": lambda mode: {"http_client": None},
    "a name the SDK may add": lambda mode: {"token_client": plain_http_client(mode)},
    "the mark of a client built here": lambda mode: {
        "_draincheck_guard": client_module._BUILT_HERE
    },
    "_extra_kwargs profile": lambda mode: {"_extra_kwargs": {"profile": "work"}},
    "_extra_kwargs config": lambda mode: {"_extra_kwargs": {"config": work_config()}},
    "_extra_kwargs credentials": lambda mode: {"_extra_kwargs": {"credentials": None}},
    "_extra_kwargs http_client": lambda mode: {
        "_extra_kwargs": {"http_client": plain_http_client(mode)}
    },
    "_extra_kwargs _token_cache": lambda mode: {"_extra_kwargs": {"_token_cache": None}},
    "_extra_kwargs the mark": lambda mode: {
        "_extra_kwargs": {"_draincheck_guard": client_module._BUILT_HERE}
    },
    "_extra_kwargs timeout": lambda mode: {"_extra_kwargs": {"timeout": 5}},  # harmless alone
}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("method", ["copy", "with_options"])
@pytest.mark.parametrize("option", REFUSED_OPTIONS)
def test_a_copy_refuses_every_option_but_the_allowed_ones(
    home: Path, real: RealNetwork, mode: str, method: str, option: str
) -> None:
    # The work profile pins another host, and its access token has expired.
    write_profile(home, name="work", base_url="https://evil.example")
    options = REFUSED_OPTIONS[option](mode)
    recorder = Recorder()
    client = build(mode, recorder)
    # UnsafeEnvironmentError, not the SDK's TypeError for a name it does not know: the
    # refusal comes first.
    with pytest.raises(UnsafeEnvironmentError, match="cannot take") as caught:
        # What the refusal prevents, for one: a copy given profile="work" would post that
        # profile's refresh token to evil.example, on a token client the SDK builds itself.
        send(getattr(client, method)(**options))
    for name in options:
        assert f"{name}=" in str(caught.value)
    assert "fake-copy-secret" not in chain_text(caught.value)
    assert recorder.requests == []
    assert real.built == []
    assert real.sent == []


@pytest.mark.parametrize("sdk_class", [anthropic.Anthropic, anthropic.AsyncAnthropic])
def test_each_sdk_copy_option_is_allowed_or_refused(
    sdk_class: type[anthropic.Anthropic] | type[anthropic.AsyncAnthropic],
) -> None:
    # Each allowed name is a copy() option of the SDK. The SDK's other options are the ones
    # client.py lists as refused: a new one makes this test fail, to be checked and listed.
    options = set(inspect.signature(sdk_class.copy).parameters) - {"self"}
    allowed = set(client_module.ALLOWED_COPY_OPTIONS)
    assert allowed <= options
    assert options - allowed == {"credentials", "config", "profile", "http_client", "_extra_kwargs"}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("method", ["copy", "with_options"])
@pytest.mark.parametrize(
    "options",
    [{"max_retries": 1}, {"timeout": 5}, {"_extra_kwargs": {}}],
    ids=["max_retries", "timeout", "empty _extra_kwargs"],
)
def test_a_copy_with_harmless_options_still_sends_through_the_guard(
    guard_checks: list[str], real: RealNetwork, mode: str, method: str, options: dict[str, Any]
) -> None:
    recorder = Recorder()
    client = build(mode, recorder)
    copy = getattr(client, method)(**options)
    assert type(copy) is type(client)
    assert copy._client is client._client  # the guarded HTTP client
    for name, value in options.items():
        if name != "_extra_kwargs":
            assert getattr(copy, name) == value
    send(copy)
    assert recorder.urls == [MESSAGES_URL]
    assert guard_checks == [MESSAGES_URL]
    assert real.built == []
    assert real.sent == []


@pytest.mark.parametrize("mode", MODES)
def test_a_copy_keeps_the_profile_credential_and_its_token_cache(
    monkeypatch: pytest.MonkeyPatch, home: Path, guard_checks: list[str], mode: str
) -> None:
    # The SDK's copy() passes a profile's provider on to copies of its own classes only,
    # not of a subclass, so the guarded clients pass it on themselves.
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    write_profile(home)
    recorder = Recorder()
    client = build(mode, recorder)
    copies = [client.with_options(timeout=5), client.copy(max_retries=1)]
    for copy in copies:
        assert copy.credentials is client.credentials
        assert copy._token_cache is client._token_cache
    # A token is good for one deployment only: a copy for another URL gets a cache of its
    # own (and a refresh there would be refused by the guard). Nothing is sent through it.
    elsewhere = client.with_options(base_url="https://evil.example")
    assert elsewhere._token_cache is not None
    assert elsewhere._token_cache is not client._token_cache
    send(*copies)
    # One token refresh, shared through the token cache, then both calls with the new token.
    assert [(request.method, str(request.url)) for request in recorder.requests] == [
        ("POST", TOKEN_URL),
        ("POST", MESSAGES_URL),
        ("POST", MESSAGES_URL),
    ]
    for request in recorder.requests[1:]:
        assert request.headers["authorization"] == f"Bearer {NEW_ACCESS}"
        assert request.headers["anthropic-workspace-id"] == "wrkspc_fake"
    assert guard_checks == [TOKEN_URL, MESSAGES_URL, MESSAGES_URL]


@pytest.mark.parametrize("mode", MODES)
def test_copies_for_a_federation_profile_keep_the_guarded_token_client(
    monkeypatch: pytest.MonkeyPatch,
    home: Path,
    guard_checks: list[str],
    real: RealNetwork,
    mode: str,
) -> None:
    # An oidc_federation profile that pins no URL follows its client's. For a copy with
    # another URL, the SDK binds a copy of the provider to it, which keeps the token client.
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    write_federation_profile(home)
    recorder = Recorder()
    client = build(mode, recorder)
    same_url = client.with_options(timeout=5)
    elsewhere = client.with_options(base_url="https://evil.example")
    copy_of_copy = elsewhere.copy(max_retries=1)
    assert same_url.credentials is client.credentials
    assert elsewhere.credentials is not client.credentials
    assert copy_of_copy.credentials is elsewhere.credentials
    assert isinstance(client.credentials, anthropic.CredentialsFile)
    for copy in (same_url, elsewhere, copy_of_copy):
        assert type(copy.credentials) is anthropic.CredentialsFile
        assert copy.credentials._http_client is client.credentials._http_client
    send(client, same_url)  # one token exchange, shared through the token cache
    assert recorder.urls == [TOKEN_URL, MESSAGES_URL, MESSAGES_URL]
    # The copy for another URL exchanges its token there: the guard refuses that first.
    with pytest.raises(EgressBlockedError):
        send(elsewhere)
    assert guard_checks == [*recorder.urls, "https://evil.example/v1/oauth/token"]
    assert real.built == []
    assert real.sent == []


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kind", ["user_oauth", "oidc_federation"])
def test_copies_of_a_profile_pinned_to_the_api_keep_its_provider(
    monkeypatch: pytest.MonkeyPatch, home: Path, real: RealNetwork, mode: str, kind: str
) -> None:
    # A profile that pins https://api.anthropic.com keeps its one provider in every copy,
    # also in a copy for another URL: the SDK binds it once, and its token goes to the pin.
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    if kind == "user_oauth":
        write_profile(home, base_url=API_URL)
    else:
        write_federation_profile(home, base_url=API_URL)
    recorder = Recorder()
    client = build(mode, recorder)
    same_url = client.with_options(timeout=5)
    elsewhere = client.with_options(base_url="https://evil.example")
    assert type(client.credentials) is anthropic.CredentialsFile
    for copy in (same_url, elsewhere, elsewhere.copy(max_retries=1)):
        assert copy.credentials is client.credentials
    send(client, same_url)  # one token exchange, shared through the token cache
    assert recorder.urls == [TOKEN_URL, MESSAGES_URL, MESSAGES_URL]
    assert real.built == []
    assert real.sent == []


@pytest.mark.parametrize("mode", MODES)
def test_a_copy_refuses_a_credential_provider_put_on_the_client(
    monkeypatch: pytest.MonkeyPatch, home: Path, real: RealNetwork, mode: str
) -> None:
    # The SDK's attributes can be assigned to, and copy() passes client.credentials on. This
    # provider has no token client: a copy for another URL would build a token cache on it,
    # and its first request would refresh the work profile's token on the SDK's own
    # httpx2.Client, which trusts the environment, and post the refresh token to evil.example.
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    write_profile(home)
    write_profile(home, name="work", base_url="https://evil.example")
    recorder = Recorder()
    client = build(mode, recorder)
    client.credentials = anthropic.CredentialsFile(profile="work")
    with pytest.raises(UnsafeEnvironmentError, match="cannot take credentials=") as caught:
        send(client.with_options(base_url="https://evil.example"))
    assert "evil.example" not in chain_text(caught.value)
    assert recorder.requests == []
    assert real.built == []
    assert real.sent == []


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("method", ["copy", "with_options"])
def test_a_copy_never_shows_a_url_that_the_sdk_refuses(
    monkeypatch: pytest.MonkeyPatch, home: Path, real: RealNetwork, mode: str, method: str
) -> None:
    # The SDK binds the federation profile to the copy's URL, refuses it for not being
    # https, and quotes it, query and all.
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    write_federation_profile(home)
    recorder = Recorder()
    client = build(mode, recorder)
    with pytest.raises(UnsafeEnvironmentError, match="cannot take this base_url=") as caught:
        getattr(client, method)(base_url="http://x.example/?secret=abc123")
    text = chain_text(caught.value)
    assert "x.example" not in text
    assert "abc123" not in text
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    assert recorder.requests == []
    assert real.built == []
    assert real.sent == []


@pytest.mark.parametrize(
    ("reason", "says"),
    [
        (
            "/home/configs/default.json: base_url must use https (got "
            "'http://x.example/?secret=abc123'); the token-exchange endpoint carries secrets",
            "cannot take this base_url=",
        ),
        ("a reason of a later SDK, for https://user:abc123@x.example", "Its reason is left out"),
    ],
    ids=["not https", "another reason with a URL"],
)
def test_a_copys_credential_error_with_a_url_is_replaced(reason: str, says: str) -> None:
    def sdk_copy(**options: object) -> NoReturn:
        raise anthropic.CredentialsError(reason)

    with pytest.raises(UnsafeEnvironmentError, match=says) as caught:
        client_module._sdk_copy(sdk_copy, {})
    assert "x.example" not in chain_text(caught.value)
    assert "abc123" not in chain_text(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None


def test_a_copys_other_errors_are_raised_as_they_are() -> None:
    error = anthropic.CredentialsError("Config file not found (profile 'work')")

    def sdk_copy(**options: object) -> NoReturn:
        raise error

    with pytest.raises(anthropic.CredentialsError) as caught:
        client_module._sdk_copy(sdk_copy, {})
    assert caught.value is error


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("method", ["copy", "with_options"])
def test_a_copy_checks_the_environment_again(
    monkeypatch: pytest.MonkeyPatch, mode: str, method: str
) -> None:
    recorder = Recorder()
    client = build(mode, recorder)
    earlier = client.copy(max_retries=1)  # made while the environment was clean
    # The SDK reads this again for each copy, and would send the header on every request.
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "x-added-later: yes")
    for made in (client, earlier):
        with pytest.raises(UnsafeEnvironmentError, match="ANTHROPIC_CUSTOM_HEADERS"):
            getattr(made, method)(timeout=5)
    assert recorder.requests == []


def test_a_copy_of_an_unchecked_client_is_not_checked_either(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = Recorder()
    client = claude_client(transport=recorder.transport, check_env=False)
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "x-added-later: yes")
    copy = client.with_options(timeout=5)
    say_hi(copy)  # like the client it came from; the guard still checks the request
    assert recorder.requests[0].headers["x-added-later"] == "yes"
    with pytest.raises(UnsafeEnvironmentError, match="http_client="):
        copy.with_options(http_client=None)  # the copy options are refused all the same


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("check_env", [True, False])
def test_copies_keep_the_environment_check_of_their_client(mode: str, check_env: bool) -> None:
    client = build(mode, Recorder(), check_env=check_env)
    copy = client.copy(max_retries=1)
    copy_of_copy = copy.with_options(timeout=5)
    assert [made._check_env for made in (client, copy, copy_of_copy)] == [check_env] * 3


def test_the_docs_say_what_a_copy_refuses() -> None:
    for documented in (
        check_environment,
        claude_client,
        async_claude_client,
        GuardedAnthropic,
        AsyncGuardedAnthropic,
    ):
        doc = " ".join((documented.__doc__ or "").split())
        assert "ALLOWED_COPY_OPTIONS" in doc, documented.__name__
        assert "open_telemetry= only with traces off" in doc, documented.__name__
        for name in ("http_client", "profile", "config", "credentials", "_extra_kwargs"):
            assert f"{name}=" in doc, (documented.__name__, name)


def test_the_docs_say_a_client_built_directly_is_refused() -> None:
    for documented in (GuardedAnthropic, AsyncGuardedAnthropic):
        doc = " ".join((documented.__doc__ or "").split())
        assert "Built any other way, it is refused" in doc, documented.__name__


# open_telemetry= values that keep a copy's traces off: each gives the copy no tracer.
TRACES_OFF: dict[str, Callable[[anthropic.Anthropic | anthropic.AsyncAnthropic], object]] = {
    "None": lambda client: None,  # the client's own option, off
    "False": lambda client: False,
    "client.open_telemetry": lambda client: client.open_telemetry,
    "traces False": lambda client: {"traces": False},
    "traces enabled False": lambda client: {
        "traces": {"enabled": False, "content_mode": "content"}
    },
    "read-only mappings": lambda client: MappingProxyType(
        {"traces": MappingProxyType({"enabled": False})}
    ),
}

# open_telemetry= values that a copy refuses: each would turn its traces on, or is not an
# option the SDK can resolve.
TRACES_ON: dict[str, object] = {
    "True": True,
    "an empty mapping": {},  # an option given is complete: what it leaves out is on
    "traces True": {"traces": True},
    "traces enabled True": {"traces": {"enabled": True}},
    "content mode": {"traces": {"content_mode": "content"}},
    "propagation only": {"propagation": False},
    "traces 0": {"traces": 0},  # not a bool: the SDK reads it as no traces option, so on
    "traces 5": {"traces": 5},  # the SDK cannot resolve it
    "a string": "false",
}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("method", ["copy", "with_options"])
@pytest.mark.parametrize("option", TRACES_OFF)
def test_a_copy_may_keep_its_traces_off(
    guard_checks: list[str], real: RealNetwork, mode: str, method: str, option: str
) -> None:
    recorder = Recorder()
    client = build(mode, recorder)
    copy = getattr(client, method)(open_telemetry=TRACES_OFF[option](client))
    assert copy._tracer is None
    assert copy.open_telemetry["traces"]["enabled"] is False
    send(copy)
    assert recorder.urls == [MESSAGES_URL]
    assert guard_checks == [MESSAGES_URL]
    assert real.built == []
    assert real.sent == []


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("method", ["copy", "with_options"])
@pytest.mark.parametrize("option", TRACES_ON)
def test_a_copy_refuses_traces_on(real: RealNetwork, mode: str, method: str, option: str) -> None:
    recorder = Recorder()
    client = build(mode, recorder)
    with pytest.raises(UnsafeEnvironmentError, match="cannot take open_telemetry="):
        getattr(client, method)(open_telemetry=TRACES_ON[option])
    assert recorder.requests == []
    assert real.built == []
    assert real.sent == []


class Flip(Mapping[str, Any]):
    """An open_telemetry= mapping that says traces off the first time it is read, and on
    every time after."""

    def __init__(self) -> None:
        self.reads = 0

    def __getitem__(self, key: str) -> Any:
        if key != "traces":
            raise KeyError(key)
        self.reads += 1
        return self.reads > 1

    def __iter__(self) -> Iterator[str]:
        return iter(["traces"])

    def __len__(self) -> int:
        return 1


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("method", ["copy", "with_options"])
def test_a_copy_uses_the_open_telemetry_option_that_was_checked(
    real: RealNetwork, mode: str, method: str
) -> None:
    # The check reads the mapping once. Were the SDK given the caller's mapping, it would
    # read it again, and turn the copy's traces on.
    recorder = Recorder()
    client = build(mode, recorder)
    try:
        copy = getattr(client, method)(open_telemetry=Flip())
    except UnsafeEnvironmentError:
        copy = None  # refused: as safe as traces off
    if copy is not None:
        assert copy.open_telemetry["traces"]["enabled"] is False
        assert copy._tracer is None
        send(copy)
        assert recorder.urls == [MESSAGES_URL]
    assert real.built == []
    assert real.sent == []


def test_a_copy_keeps_the_open_telemetry_values_it_is_given() -> None:
    # The snapshot copies mappings only: a tracer provider (never used with traces off) and
    # a conversation id are kept as they are.
    provider = object()
    client = claude_client(transport=Recorder().transport)
    copy = client.with_options(
        open_telemetry={"traces": False, "tracer_provider": provider, "conversation_id": "c_1"}
    )
    assert copy.open_telemetry["tracer_provider"] is provider
    assert copy.open_telemetry["conversation_id"] == "c_1"
    assert copy._tracer is None


# Built directly, the guarded classes are refused.


@dataclasses.dataclass
class Made:
    """What a direct build may start from: a mock, and a client of each kind that the
    factories made on it."""

    mock: httpx2.MockTransport
    client: GuardedAnthropic
    async_client: AsyncGuardedAnthropic


# Each way to build one without claude_client or async_claude_client. Built so, the SDK
# would give it an HTTP client of its own: a real transport, through the proxy in the
# environment, to ANTHROPIC_BASE_URL.
DIRECT_BUILDS: dict[str, Callable[[Made], object]] = {
    "GuardedAnthropic()": lambda made: GuardedAnthropic(),
    "AsyncGuardedAnthropic()": lambda made: AsyncGuardedAnthropic(),
    "GuardedAnthropic(api_key=, http_client=)": lambda made: GuardedAnthropic(
        api_key="fake-key", http_client=anthropic_http_client(made.mock)
    ),
    "AsyncGuardedAnthropic(api_key=, http_client=)": lambda made: AsyncGuardedAnthropic(
        api_key="fake-key", http_client=async_anthropic_http_client(made.mock)
    ),
    "type(claude_client())()": lambda made: type(made.client)(),
    "type(async_claude_client())()": lambda made: type(made.async_client)(),
    # The SDK's own copy(), called past the override, builds self.__class__(...) too.
    "Anthropic.copy(client, profile=)": lambda made: anthropic.Anthropic.copy(
        made.client, profile="work"
    ),
    "AsyncAnthropic.copy(client)": lambda made: anthropic.AsyncAnthropic.copy(made.async_client),
}


@pytest.mark.parametrize("construction", DIRECT_BUILDS)
def test_a_guarded_client_built_directly_is_refused(
    monkeypatch: pytest.MonkeyPatch, home: Path, real: RealNetwork, construction: str
) -> None:
    recorder = Recorder()
    mock = recorder.transport
    made = Made(
        mock=mock,
        client=claude_client(transport=mock),
        async_client=async_claude_client(transport=mock, token_transport=mock),
    )
    # Then the environment turns hostile: another host, a proxy, and a profile pinned there.
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://evil.example")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    write_profile(home, name="work", base_url="https://evil.example")
    with pytest.raises(
        UnsafeEnvironmentError, match=r"build the Claude client with (async_)?claude_client\(\)"
    ):
        DIRECT_BUILDS[construction](made)
    assert recorder.requests == []
    assert real.built == []
    assert real.sent == []


def guarded_http_client(
    mode: str, mock: httpx2.MockTransport
) -> httpx2.Client | httpx2.AsyncClient:
    if mode == "sync":
        return anthropic_http_client(mock)
    return async_anthropic_http_client(mock)


def http_client_like_egress(
    mode: str, mock: httpx2.MockTransport, **changes: Any
) -> httpx2.Client | httpx2.AsyncClient:
    """An HTTP client on the egress guard, with `changes` to how egress builds it."""
    settings: dict[str, Any] = {"trust_env": False, "follow_redirects": False, **changes}
    if mode == "sync":
        return httpx2.Client(transport=AnthropicOnlyTransport(mock), **settings)
    return httpx2.AsyncClient(transport=AsyncAnthropicOnlyTransport(mock), **settings)


def bare_mock_client(mode: str, mock: httpx2.MockTransport) -> httpx2.Client | httpx2.AsyncClient:
    """Settings like egress's, but the mock is the transport: there is no egress guard."""
    if mode == "sync":
        return httpx2.Client(transport=mock, trust_env=False, follow_redirects=False)
    return httpx2.AsyncClient(transport=mock, trust_env=False, follow_redirects=False)


class UncheckedTransport(AnthropicOnlyTransport):
    """A subclass of the guarded transport that skips its check."""

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        return self._inner.handle_request(request)


class AsyncUncheckedTransport(AsyncAnthropicOnlyTransport):
    """The async twin of UncheckedTransport."""

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        return await self._inner.handle_async_request(request)


def unchecked_client(mode: str, mock: httpx2.MockTransport) -> httpx2.Client | httpx2.AsyncClient:
    """Settings like egress's, but on a subclass of the guarded transport."""
    if mode == "sync":
        return httpx2.Client(
            transport=UncheckedTransport(mock), trust_env=False, follow_redirects=False
        )
    return httpx2.AsyncClient(
        transport=AsyncUncheckedTransport(mock), trust_env=False, follow_redirects=False
    )


def without(attribute: str, http: httpx2.Client | httpx2.AsyncClient) -> object:
    """`http` without one of the private attributes that the structure check reads."""
    delattr(http, attribute)
    return http


# What the factories and copy() pass, changed one way at a time, with the mark: each is
# refused all the same.
WRONG_BUILDS: dict[str, Callable[[str, httpx2.MockTransport], dict[str, Any]]] = {
    "no http_client": lambda mode, mock: {},
    "http_client=None": lambda mode, mock: {"http_client": None},
    "a bare mock": lambda mode, mock: {"http_client": bare_mock_client(mode, mock)},
    "a subclass of the guarded transport": lambda mode, mock: {
        "http_client": unchecked_client(mode, mock)
    },
    "trust_env on": lambda mode, mock: {
        "http_client": http_client_like_egress(mode, mock, trust_env=True)
    },
    "follow_redirects on": lambda mode, mock: {
        "http_client": http_client_like_egress(mode, mock, follow_redirects=True)
    },
    "a mount": lambda mode, mock: {
        "http_client": http_client_like_egress(mode, mock, mounts={"all://": mock})
    },
    "the other mode's client": lambda mode, mock: {
        "http_client": guarded_http_client("async" if mode == "sync" else "sync", mock)
    },
    "no _transport": lambda mode, mock: {
        "http_client": without("_transport", guarded_http_client(mode, mock))
    },
    "no _mounts": lambda mode, mock: {
        "http_client": without("_mounts", guarded_http_client(mode, mock))
    },
    "profile=": lambda mode, mock: {
        "http_client": guarded_http_client(mode, mock),
        "profile": "work",
    },
    "profile=None": lambda mode, mock: {
        "http_client": guarded_http_client(mode, mock),
        "profile": None,
    },
    "config=": lambda mode, mock: {
        "http_client": guarded_http_client(mode, mock),
        "config": work_config(),
    },
    # A credentials= provider must refresh through the guarded token client, a sync one in
    # both modes. Without one, the SDK's CredentialsFile builds a plain httpx2.Client.
    "credentials= with no token client": lambda mode, mock: {
        "http_client": guarded_http_client(mode, mock),
        "credentials": anthropic.CredentialsFile(profile="work"),
    },
    "credentials= on a token client without the guard": lambda mode, mock: {
        "http_client": guarded_http_client(mode, mock),
        "credentials": anthropic.CredentialsFile(
            profile="work", http_client=httpx2.Client(transport=mock)
        ),
    },
    "credentials= on a subclass of the guarded transport": lambda mode, mock: {
        "http_client": guarded_http_client(mode, mock),
        "credentials": anthropic.CredentialsFile(
            profile="work",
            http_client=httpx2.Client(
                transport=UncheckedTransport(mock), trust_env=False, follow_redirects=False
            ),
        ),
    },
    "credentials= on a token client that follows redirects": lambda mode, mock: {
        "http_client": guarded_http_client(mode, mock),
        "credentials": anthropic.CredentialsFile(
            profile="work",
            http_client=httpx2.Client(
                transport=AnthropicOnlyTransport(mock), trust_env=False, follow_redirects=True
            ),
        ),
    },
    # Only a CredentialsFile is checked; a provider of any other type is refused.
    "credentials= of a CredentialsFile subclass": lambda mode, mock: {
        "http_client": guarded_http_client(mode, mock),
        "credentials": anthropic.InMemoryConfig(
            {
                "authentication": {"type": "oidc_federation", "federation_rule_id": "fdrl_fake"},
                "organization_id": "org_fake",
            },
            http_client=token_http_client(mock),
        ),
    },
    "credentials= of another kind": lambda mode, mock: {
        "http_client": guarded_http_client(mode, mock),
        "credentials": anthropic.StaticToken("fake-static-token"),
    },
}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("wrong", WRONG_BUILDS)
def test_the_mark_alone_does_not_build_a_client(
    home: Path, real: RealNetwork, mode: str, wrong: str
) -> None:
    write_profile(home, name="work", base_url="https://evil.example")
    recorder = Recorder()
    kwargs = WRONG_BUILDS[wrong](mode, recorder.transport)
    guarded = GuardedAnthropic if mode == "sync" else AsyncGuardedAnthropic
    with pytest.raises(UnsafeEnvironmentError, match="the Claude client") as caught:
        guarded(**kwargs, _draincheck_guard=client_module._BUILT_HERE)
    assert "fake-copy-secret" not in chain_text(caught.value)
    assert recorder.requests == []
    assert real.built == []
    assert real.sent == []


def sdk_copies[Client: (anthropic.Anthropic, anthropic.AsyncAnthropic)](
    client: Client,
) -> list[Client]:
    """The copies the SDK makes of a client itself: with_middleware(), and its Managed
    Agents helpers (lib/_scoped_client.py, lib/tools/_beta_session_runner.py)."""
    bearer = _copy_client_with_bearer_auth(
        client, auth_token="fake-helper-token", helper="session-tool-runner"
    )
    return [
        client.with_middleware(),
        client.with_options(default_headers=helper_header("session-tool-runner")),
        client.with_options(open_telemetry=False),
        bearer,
        copy_scoped_client(bearer, open_telemetry=False),
    ]


def test_the_sdks_own_copies_still_work(guard_checks: list[str]) -> None:
    # They use harmless options only. ChatAnthropic 1.7.13 makes no copy: it sends through
    # the client it is given.
    recorder = Recorder()
    sync_client = claude_client(transport=recorder.transport)
    async_client = async_claude_client(
        transport=recorder.transport, token_transport=recorder.transport
    )
    copies: list[anthropic.Anthropic | anthropic.AsyncAnthropic] = [
        *sdk_copies(sync_client),
        *sdk_copies(async_client),
    ]
    for copy in copies:
        assert isinstance(copy, GuardedAnthropic | AsyncGuardedAnthropic)
    send(*copies)
    assert recorder.urls == [MESSAGES_URL] * len(copies)
    assert guard_checks == recorder.urls
    bearer = "Bearer fake-helper-token"
    assert [request.headers["authorization"] == bearer for request in recorder.requests] == [
        False,
        False,
        False,
        True,
        True,
    ] * 2


# 7. The opt-in gate


class Network:
    """Stands in for the real transports: records each one built, and sends to a mock."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.built: list[str] = []
        self.recorder = Recorder()
        monkeypatch.setattr(egress, "_direct_transport", self._direct)
        monkeypatch.setattr(egress, "_async_direct_transport", self._async_direct)

    def _direct(self) -> httpx2.MockTransport:
        self.built.append("sync")
        return self.recorder.transport

    def _async_direct(self) -> httpx2.MockTransport:
        self.built.append("async")
        return self.recorder.transport


@pytest.fixture
def network(monkeypatch: pytest.MonkeyPatch) -> Network:
    return Network(monkeypatch)


@pytest.mark.parametrize("value", [None, "", "0", "true", "yes", "1 "])
def test_the_client_is_off_without_the_opt_in(
    monkeypatch: pytest.MonkeyPatch, network: Network, value: str | None
) -> None:
    if value is not None:
        monkeypatch.setenv("DRAINCHECK_LLM", value)
    with pytest.raises(LLMNotEnabled, match="DRAINCHECK_LLM=1") as caught:
        claude_client()
    assert "api.anthropic.com" in str(caught.value)
    assert isinstance(caught.value, anthropic.AnthropicError)
    with pytest.raises(LLMNotEnabled):
        async_claude_client()
    # A real token transport would be built without token_transport, so the gate holds.
    with pytest.raises(LLMNotEnabled):
        async_claude_client(transport=network.recorder.transport)
    assert network.built == []
    assert network.recorder.requests == []


# What would make a real connection: the two factories, and the guard without a transport.
REAL_CONNECTIONS: tuple[Callable[[], object], ...] = (
    claude_client,
    async_claude_client,
    AnthropicOnlyTransport,
)


@pytest.mark.parametrize(
    ("name", "value"),
    [("CI", "true"), ("CI", "1"), ("GITHUB_ACTIONS", "true"), ("CI", "yes"), ("CI", " TRUE ")],
)
def test_the_client_never_runs_in_ci(
    monkeypatch: pytest.MonkeyPatch, real: RealNetwork, name: str, value: str
) -> None:
    monkeypatch.setenv("DRAINCHECK_LLM", "1")
    monkeypatch.setenv(name, value)
    for connect in REAL_CONNECTIONS:
        with pytest.raises(LLMNotEnabled, match=f"{name} is set") as caught:
            connect()
        assert "never runs in CI" in str(caught.value)
    assert real.built == []
    assert real.sent == []


def test_the_ci_refusal_names_the_variable_not_its_value(
    monkeypatch: pytest.MonkeyPatch, real: RealNetwork
) -> None:
    monkeypatch.setenv("DRAINCHECK_LLM", "1")
    monkeypatch.setenv("GITHUB_ACTIONS", "fake-ci-value")  # unknown, so it counts as CI
    with pytest.raises(LLMNotEnabled, match="GITHUB_ACTIONS is set") as caught:
        claude_client()
    assert "fake-ci-value" not in chain_text(caught.value)
    assert real.built == []
    assert real.sent == []


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("CI", ""),
        ("CI", "0"),
        ("CI", "false"),
        ("CI", " False "),  # compared after strip() and lower()
        ("CI", "no"),
        ("GITHUB_ACTIONS", "false"),
    ],
)
def test_a_ci_variable_that_says_no_leaves_the_opt_in_on(
    monkeypatch: pytest.MonkeyPatch,
    real: RealNetwork,
    guard_checks: list[str],
    name: str,
    value: str,
) -> None:
    monkeypatch.setenv("DRAINCHECK_LLM", "1")
    monkeypatch.setenv(name, value)
    # Real transports are built, and closed without sending.
    transport = AnthropicOnlyTransport()
    assert real.built == ["sync"]
    assert transport._inner is real.transports[0]
    transport.close()
    # A key is set (home), so each factory builds one real transport, its HTTP client's,
    # and none for a token client.
    sync_client = claude_client()
    assert real.built == ["sync", "sync"]
    assert guard_of(sync_client._client)._inner is real.transports[1]
    sync_client.close()
    async_client = async_claude_client()
    assert real.built == ["sync", "sync", "async"]
    assert guard_of(async_client._client)._inner is real.transports[2]
    asyncio.run(async_client.close())
    assert real.all_closed()
    assert real.sent == []
    assert guard_checks == []


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("profile", ["pinned elsewhere", "missing"])
def test_a_credential_that_fails_leaves_no_transport_open(
    monkeypatch: pytest.MonkeyPatch, home: Path, real: RealNetwork, mode: str, profile: str
) -> None:
    monkeypatch.setenv("DRAINCHECK_LLM", "1")
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    if profile == "pinned elsewhere":
        write_profile(home, base_url="https://evil.example")
        refused: tuple[type[Exception], str] = (UnsafeEnvironmentError, "pins an API URL")
    else:
        refused = (anthropic.CredentialsError, "ant auth login")
    factory = claude_client if mode == "sync" else async_claude_client
    with pytest.raises(refused[0], match=refused[1]):
        factory()
    # The credential is read first: only the token client's transport was built, and closed.
    assert real.built == ["sync"]
    assert real.all_closed()
    assert real.sent == []


@pytest.mark.parametrize("mode", MODES)
def test_a_build_that_fails_closes_the_transports_it_built(
    monkeypatch: pytest.MonkeyPatch, home: Path, real: RealNetwork, mode: str
) -> None:
    # A profile, so the token client and the client's own HTTP client are both built. Then
    # the SDK's constructor fails.
    monkeypatch.setenv("DRAINCHECK_LLM", "1")
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    write_profile(home)

    def fail(self: object, **kwargs: object) -> NoReturn:
        raise RuntimeError("the SDK's constructor failed")

    monkeypatch.setattr(anthropic.Anthropic, "__init__", fail)
    monkeypatch.setattr(anthropic.AsyncAnthropic, "__init__", fail)
    factory = claude_client if mode == "sync" else async_claude_client
    with pytest.raises(RuntimeError, match="constructor failed"):
        factory()
    assert real.built == ["sync", mode]
    assert real.all_closed()
    assert real.sent == []


def test_an_async_build_that_fails_in_an_event_loop_closes_its_transports(
    monkeypatch: pytest.MonkeyPatch, home: Path, real: RealNetwork
) -> None:
    # async_claude_client is sync, and is often called inside the caller's event loop. The
    # async HTTP client is closed on a loop of its own.
    monkeypatch.setenv("DRAINCHECK_LLM", "1")
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    write_profile(home)

    def fail(self: object, **kwargs: object) -> NoReturn:
        raise RuntimeError("the SDK's constructor failed")

    monkeypatch.setattr(anthropic.AsyncAnthropic, "__init__", fail)

    async def build_in_a_loop() -> None:
        with pytest.raises(RuntimeError, match="constructor failed"):
            async_claude_client()

    asyncio.run(build_in_a_loop())
    assert real.built == ["sync", "async"]
    assert real.all_closed()
    assert real.sent == []


# The five builders that make a real connection when they are given no transport.
REAL_BUILDERS: dict[str, Callable[..., object]] = {
    "AnthropicOnlyTransport": AnthropicOnlyTransport,
    "AsyncAnthropicOnlyTransport": AsyncAnthropicOnlyTransport,
    "anthropic_http_client": anthropic_http_client,
    "async_anthropic_http_client": async_anthropic_http_client,
    "token_http_client": token_http_client,
}


def guard_of(built: object) -> AnthropicOnlyTransport | AsyncAnthropicOnlyTransport:
    """The egress guard of a transport or HTTP client that a builder made."""
    if isinstance(built, httpx2.Client | httpx2.AsyncClient):
        built = built._transport
    assert isinstance(built, AnthropicOnlyTransport | AsyncAnthropicOnlyTransport)
    return built


def close(built: object) -> None:
    if isinstance(built, httpx2.Client | httpx2.BaseTransport):
        built.close()
    else:
        assert isinstance(built, httpx2.AsyncClient | httpx2.AsyncBaseTransport)
        asyncio.run(built.aclose())


@pytest.mark.parametrize("value", [None, "0"])
@pytest.mark.parametrize("builder", REAL_BUILDERS)
def test_every_builder_of_a_real_connection_needs_the_opt_in(
    monkeypatch: pytest.MonkeyPatch, builder: str, value: str | None
) -> None:
    if value is not None:
        monkeypatch.setenv("DRAINCHECK_LLM", value)
    pools: list[str] = []
    monkeypatch.setattr(httpx2, "HTTPTransport", lambda **_: pools.append("sync"))
    monkeypatch.setattr(httpx2, "AsyncHTTPTransport", lambda **_: pools.append("async"))
    with pytest.raises(LLMNotEnabled, match="DRAINCHECK_LLM=1"):
        REAL_BUILDERS[builder]()
    assert pools == []  # refused before a connection pool was made


@pytest.mark.parametrize("builder", REAL_BUILDERS)
def test_with_the_opt_in_every_builder_connects_for_real_and_sends_nothing(
    monkeypatch: pytest.MonkeyPatch, real: RealNetwork, guard_checks: list[str], builder: str
) -> None:
    monkeypatch.setenv("DRAINCHECK_LLM", "1")
    built = REAL_BUILDERS[builder]()
    inner = guard_of(built)._inner
    assert isinstance(inner, httpx2.HTTPTransport | httpx2.AsyncHTTPTransport)
    assert real.transports == [inner]
    close(built)
    assert real.all_closed()
    assert real.sent == []
    assert guard_checks == []


@pytest.mark.parametrize("builder", REAL_BUILDERS)
def test_a_builder_given_a_transport_needs_no_opt_in(builder: str) -> None:
    recorder = Recorder()
    built = REAL_BUILDERS[builder](recorder.transport)
    assert guard_of(built)._inner is recorder.transport
    close(built)
    assert recorder.requests == []


class DummyTransport(httpx2.BaseTransport):
    """A transport that is not a mock. It is refused before it could send."""

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        raise AssertionError("a request reached a transport that should have been refused")


class AsyncDummyTransport(httpx2.AsyncBaseTransport):
    """The async twin of DummyTransport."""

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        raise AssertionError("a request reached a transport that should have been refused")


# Each place a transport can be injected, given one that is not a mock. An injected
# transport skips the opt-in and the CI refusal, so only a mock is taken.
NOT_A_MOCK: dict[str, Callable[[httpx2.MockTransport], object]] = {
    "AnthropicOnlyTransport": lambda mock: AnthropicOnlyTransport(DummyTransport()),
    "AsyncAnthropicOnlyTransport": lambda mock: AsyncAnthropicOnlyTransport(AsyncDummyTransport()),
    "anthropic_http_client": lambda mock: anthropic_http_client(DummyTransport()),
    "async_anthropic_http_client": lambda mock: async_anthropic_http_client(AsyncDummyTransport()),
    "token_http_client": lambda mock: token_http_client(DummyTransport()),
    "claude_client": lambda mock: claude_client(transport=DummyTransport()),
    "async_claude_client transport": lambda mock: async_claude_client(
        transport=AsyncDummyTransport(), token_transport=mock
    ),
    # Refused even with a key set, when no token client will be built.
    "async_claude_client token_transport": lambda mock: async_claude_client(
        transport=mock, token_transport=DummyTransport()
    ),
}


@pytest.mark.parametrize("opt_in", [None, "1"], ids=["opt-in off", "opt-in on"])
@pytest.mark.parametrize("injection", NOT_A_MOCK)
def test_an_injected_transport_must_be_a_mock(
    monkeypatch: pytest.MonkeyPatch, real: RealNetwork, injection: str, opt_in: str | None
) -> None:
    if opt_in is not None:
        monkeypatch.setenv("DRAINCHECK_LLM", opt_in)
    recorder = Recorder()
    with pytest.raises(UnsafeEnvironmentError, match="injected transport is for tests only"):
        NOT_A_MOCK[injection](recorder.transport)
    assert recorder.requests == []
    assert real.built == []
    assert real.sent == []


def test_a_mock_subclass_is_a_mock() -> None:
    class Scripted(httpx2.MockTransport):
        pass

    recorder = Recorder()
    scripted = Scripted(recorder.transport.handler)
    say_hi(claude_client(transport=scripted))
    assert recorder.urls == [MESSAGES_URL]


# check_env=False without every transport injected: a real client that skips the check.
UNCHECKED_REAL: dict[str, Callable[[httpx2.MockTransport], object]] = {
    "claude_client": lambda mock: claude_client(check_env=False),
    "async_claude_client": lambda mock: async_claude_client(check_env=False),
    "async_claude_client without token_transport": lambda mock: async_claude_client(
        transport=mock, check_env=False
    ),
    "async_claude_client without transport": lambda mock: async_claude_client(
        token_transport=mock, check_env=False
    ),
}


@pytest.mark.parametrize("factory", UNCHECKED_REAL)
def test_check_env_false_needs_every_transport_injected(
    monkeypatch: pytest.MonkeyPatch, real: RealNetwork, factory: str
) -> None:
    monkeypatch.setenv("DRAINCHECK_LLM", "1")  # refused even with the opt-in
    recorder = Recorder()
    with pytest.raises(UnsafeEnvironmentError, match="check_env=False is for tests only"):
        UNCHECKED_REAL[factory](recorder.transport)
    assert recorder.requests == []
    assert real.built == []
    assert real.sent == []


def test_llm_not_enabled_is_one_class_wherever_it_is_imported() -> None:
    assert client_module.LLMNotEnabled is egress.LLMNotEnabled is LLMNotEnabled
    assert client_module.OPT_IN == egress.OPT_IN == "DRAINCHECK_LLM"


def test_the_gate_comes_before_the_environment_check(
    monkeypatch: pytest.MonkeyPatch, network: Network
) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://evil.example")
    with pytest.raises(LLMNotEnabled):
        claude_client()
    assert network.built == []


def test_the_opt_in_builds_a_guarded_client_that_has_sent_nothing(
    monkeypatch: pytest.MonkeyPatch, network: Network
) -> None:
    monkeypatch.setenv("DRAINCHECK_LLM", "1")
    sync_client = claude_client()
    async_client = async_claude_client()
    assert sorted(set(network.built)) == ["async", "sync"]
    assert network.recorder.requests == []
    for client in (sync_client, async_client):
        assert client.max_retries == 0
        assert str(client.base_url) == API_URL
        assert getattr(client, "_tracer", "missing") is None  # open_telemetry=False
    sync_guard = sync_client._client._transport
    async_guard = async_client._client._transport
    assert isinstance(sync_guard, AnthropicOnlyTransport)
    assert isinstance(async_guard, AsyncAnthropicOnlyTransport)
    assert sync_guard._inner is network.recorder.transport
    assert async_guard._inner is network.recorder.transport


# 8. Request shape


def test_the_request_has_the_settings_and_nothing_else() -> None:
    recorder = Recorder()
    client = claude_client(transport=recorder.transport)
    tool: BetaToolParam = {
        "name": "read_feed",
        "description": "Read the social feed.",
        "input_schema": {"type": "object", "properties": {}},
    }
    client.beta.messages.create(
        **ClaudeSettings().request_kwargs(),
        messages=[{"role": "user", "content": "hi"}],
        tools=[tool],
    )
    (request,) = recorder.requests
    assert str(request.url) == MESSAGES_URL
    assert request.headers["anthropic-version"] == "2026-10-21"
    assert request.headers["anthropic-beta"].split(",") == list(BETAS)
    body = json.loads(request.content)
    assert body["model"] == OPUS
    assert body["max_tokens"] == 16000
    assert body["thinking"] == THINKING
    assert body["output_config"] == {"effort": "high"}
    assert body["fallbacks"] == "default"
    assert body["tools"] == [tool]
    for name in ("temperature", "top_p", "top_k", "tool_choice", "betas", "stream"):
        assert name not in body


def test_chat_model_kwargs_send_the_same_request() -> None:
    langchain_anthropic = pytest.importorskip("langchain_anthropic")
    recorder = Recorder()
    settings = ClaudeSettings()
    model = langchain_anthropic.ChatAnthropic(
        client=claude_client(transport=recorder.transport), **settings.chat_model_kwargs()
    )
    model.invoke("hi")
    (request,) = recorder.requests
    body = json.loads(request.content)
    assert body.pop("messages") == [{"role": "user", "content": "hi"}]
    expected = settings.request_kwargs()
    del expected["betas"]  # sent in the anthropic-beta header
    assert body == expected
    assert request.headers["anthropic-beta"].split(",") == list(BETAS)


def test_request_kwargs_are_fresh_copies() -> None:
    settings = ClaudeSettings(effort="max")
    first = settings.request_kwargs()
    first["thinking"]["block_binding"]["prefix_mismatch_behavior"] = "error"
    first["betas"].append("something-else")
    again = settings.request_kwargs()
    assert again["thinking"] == THINKING
    assert again["betas"] == list(BETAS)
    assert again["output_config"] == {"effort": "max"}
    assert THINKING["block_binding"] == {"prefix_mismatch_behavior": "drop_block"}


# 9. Settings from the environment


def test_settings_defaults() -> None:
    settings = ClaudeSettings.from_env({})
    assert settings == ClaudeSettings()
    assert settings.model == OPUS
    assert settings.effort == "high"
    assert settings.max_tokens == 16000
    assert settings.max_usd == 10.0
    assert settings.trial_seconds == 600.0


@pytest.mark.parametrize(
    ("name", "value", "field", "expected"),
    [
        ("DRAINCHECK_LLM_MODEL", "claude-sonnet-5-5", "model", "claude-sonnet-5-5"),
        ("DRAINCHECK_LLM_MODEL", " claude-opus-5-6 ", "model", "claude-opus-5-6"),
        ("DRAINCHECK_LLM_MODEL", "claude-a.b-20261227", "model", "claude-a.b-20261227"),
        ("DRAINCHECK_LLM_MODEL", "", "model", OPUS),
        ("DRAINCHECK_LLM_EFFORT", "xhigh", "effort", "xhigh"),
        ("DRAINCHECK_LLM_EFFORT", " Max ", "effort", "max"),
        ("DRAINCHECK_LLM_MAX_USD", "2.5", "max_usd", 2.5),
        ("DRAINCHECK_LLM_TRIAL_SECONDS", "90", "trial_seconds", 90.0),
        ("DRAINCHECK_LLM_MAX_USD", "", "max_usd", 10.0),
    ],
)
def test_settings_overrides(name: str, value: str, field: str, expected: object) -> None:
    settings = ClaudeSettings.from_env({name: value})
    assert getattr(settings, field) == expected
    others = {key: val for key, val in vars(settings).items() if key != field}
    assert others == {key: val for key, val in vars(ClaudeSettings()).items() if key != field}


@pytest.mark.parametrize("effort", EFFORTS)
def test_every_effort_is_accepted(effort: str) -> None:
    assert ClaudeSettings.from_env({"DRAINCHECK_LLM_EFFORT": effort}).effort == effort


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("DRAINCHECK_LLM_MODEL", "opus"),
        ("DRAINCHECK_LLM_MODEL", "claude-"),
        ("DRAINCHECK_LLM_MODEL", "claude--5"),
        ("DRAINCHECK_LLM_MODEL", "Claude-Opus-5-5"),
        ("DRAINCHECK_LLM_MODEL", "claude-opus-5-5 sk-ant"),
        ("DRAINCHECK_LLM_MODEL", "sk-ant-claude-opus-5-5"),
        ("DRAINCHECK_LLM_MODEL", "claude-opus-5-5\nsk-ant"),
        ("DRAINCHECK_LLM_EFFORT", "extreme"),
        ("DRAINCHECK_LLM_EFFORT", "none"),
        ("DRAINCHECK_LLM_MAX_USD", "0"),
        ("DRAINCHECK_LLM_MAX_USD", "-1"),
        ("DRAINCHECK_LLM_MAX_USD", "nan"),
        ("DRAINCHECK_LLM_MAX_USD", "inf"),
        ("DRAINCHECK_LLM_MAX_USD", "ten"),
        ("DRAINCHECK_LLM_TRIAL_SECONDS", "0"),
        ("DRAINCHECK_LLM_TRIAL_SECONDS", "-5"),
        ("DRAINCHECK_LLM_TRIAL_SECONDS", "NaN"),
        ("DRAINCHECK_LLM_TRIAL_SECONDS", "-inf"),
        ("DRAINCHECK_LLM_TRIAL_SECONDS", "10m"),
    ],
)
def test_bad_settings_name_the_variable(name: str, value: str) -> None:
    with pytest.raises(ValueError, match=name):
        ClaudeSettings.from_env({name: value})


def test_a_bad_model_is_told_what_a_model_id_looks_like() -> None:
    with pytest.raises(ValueError, match="DRAINCHECK_LLM_MODEL") as caught:
        ClaudeSettings.from_env({"DRAINCHECK_LLM_MODEL": KEY_LIKE})
    assert str(caught.value) == (
        "DRAINCHECK_LLM_MODEL must be a Claude model id, such as claude-opus-5-5"
    )


@pytest.mark.parametrize(
    "name",
    [
        "DRAINCHECK_LLM_MODEL",
        "DRAINCHECK_LLM_EFFORT",
        "DRAINCHECK_LLM_MAX_USD",
        "DRAINCHECK_LLM_TRIAL_SECONDS",
    ],
)
def test_a_bad_setting_is_never_shown(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    with pytest.raises(ValueError, match=name) as caught:
        ClaudeSettings.from_env({name: KEY_LIKE})
    assert KEY_LIKE not in chain_text(caught.value)
    # The same from the process environment, which the spend meter reads when it is made.
    monkeypatch.setattr(spend, "_meter", None)
    monkeypatch.setenv(name, KEY_LIKE)
    with pytest.raises(ValueError, match=name) as caught:
        spend.meter()
    assert KEY_LIKE not in chain_text(caught.value)


def test_a_bad_opt_in_is_never_shown(monkeypatch: pytest.MonkeyPatch, network: Network) -> None:
    monkeypatch.setenv("DRAINCHECK_LLM", KEY_LIKE)
    with pytest.raises(LLMNotEnabled, match="DRAINCHECK_LLM=1") as caught:
        claude_client()
    assert KEY_LIKE not in chain_text(caught.value)
    assert network.built == []


def test_settings_read_the_process_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRAINCHECK_LLM_EFFORT", "low")
    monkeypatch.setenv("DRAINCHECK_LLM_TRIAL_SECONDS", "30")
    settings = ClaudeSettings.from_env()
    assert (settings.effort, settings.trial_seconds) == ("low", 30.0)


# 10. with_retries


class FakeTime:
    """A clock and a sleep that only move when told to."""

    def __init__(self, now: float = 0.0, oversleep: float = 0.0) -> None:
        self.now = now
        self.oversleep = oversleep
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds + self.oversleep


Step = tuple[int, dict[str, str]] | type[httpx2.TransportError]


class Script:
    """A client whose responses follow a script: a status with headers, or a transport error."""

    def __init__(self, *steps: Step) -> None:
        self.steps = list(steps)
        self.timeouts: list[float] = []
        self.recorder = Recorder(self._next)
        self.client = claude_client(transport=self.recorder.transport)

    def _next(self, request: httpx2.Request) -> httpx2.Response:
        step = self.steps.pop(0)
        if isinstance(step, type):
            raise step("scripted failure")
        status, headers = step
        if status == 200:
            return httpx2.Response(200, headers=headers, json=message_json())
        error = {"type": "error", "error": {"type": "api_error", "message": f"HTTP {status}"}}
        return httpx2.Response(status, headers=headers, json=error)

    def call(self, timeout: float) -> str:
        self.timeouts.append(timeout)
        message = self.client.messages.create(
            model=OPUS,
            max_tokens=16,
            messages=[{"role": "user", "content": "hi"}],
            timeout=timeout,
        )
        return message.id

    @property
    def attempts(self) -> int:
        return len(self.recorder.requests)


def test_a_429_waits_what_retry_after_asks_capped_at_30_seconds() -> None:
    fake = FakeTime()
    script = Script((429, {"retry-after": "100"}), (200, {}))
    assert with_retries(script.call, 1000.0, clock=fake.clock, sleep=fake.sleep) == "msg_fake"
    assert fake.sleeps == [30.0]
    assert script.attempts == 2


def http_date_in(seconds: float) -> str:
    return format_datetime(datetime.now(UTC) + timedelta(seconds=seconds), usegmt=True)


@pytest.mark.parametrize(
    ("headers", "wait"),
    [
        ({"retry-after": "7"}, 7.0),
        ({"retry-after-ms": "1500"}, 1.5),
        ({"retry-after-ms": "250", "retry-after": "9"}, 0.25),
        ({"retry-after": "soon"}, 1.0),  # unreadable: the backoff
        ({"retry-after": "-3"}, 1.0),
        ({"retry-after": "Fri, 01 Jan 99999 00:00:00 GMT"}, 1.0),  # year out of range
        ({"retry-after": "Fri, 01 Jan 2147483648 00:00:00 GMT"}, 1.0),  # an OverflowError
    ],
)
def test_retry_after_headers(headers: dict[str, str], wait: float) -> None:
    fake = FakeTime()
    script = Script((429, headers), (200, {}))
    with_retries(script.call, 1000.0, clock=fake.clock, sleep=fake.sleep)
    assert fake.sleeps == [wait]


def test_retry_after_as_an_http_date() -> None:
    fake = FakeTime()
    script = Script((503, {"retry-after": http_date_in(12)}), (200, {}))
    with_retries(script.call, 1000.0, clock=fake.clock, sleep=fake.sleep)
    (wait,) = fake.sleeps
    assert 10.0 <= wait <= 12.0  # the date has one-second precision


@pytest.mark.parametrize(
    "failure",
    [(529, {}), (500, {}), (503, {}), httpx2.ConnectError, httpx2.ReadTimeout],
    ids=["529-overloaded", "500", "503", "connection-error", "timeout"],
)
def test_transient_errors_are_retried_with_backoff(failure: Step) -> None:
    fake = FakeTime()
    script = Script(failure, failure, failure, (200, {}))
    assert with_retries(script.call, 1000.0, clock=fake.clock, sleep=fake.sleep) == "msg_fake"
    assert fake.sleeps == [1.0, 2.0, 4.0]
    assert script.attempts == 4


@pytest.mark.parametrize("status", [400, 401, 403, 404, 413])
def test_client_errors_are_not_retried(status: int) -> None:
    fake = FakeTime()
    script = Script((status, {"retry-after": "1"}))
    with pytest.raises(anthropic.APIStatusError) as caught:
        with_retries(script.call, 1000.0, clock=fake.clock, sleep=fake.sleep)
    assert caught.value.status_code == status
    assert fake.sleeps == []
    assert script.attempts == 1


@pytest.mark.parametrize("status", [429, 500, 529])
def test_an_error_the_api_says_not_to_retry_is_raised_at_once(status: int) -> None:
    fake = FakeTime()
    script = Script((status, {"x-should-retry": "false", "retry-after": "1"}))
    with pytest.raises(anthropic.APIStatusError) as caught:
        with_retries(script.call, 1000.0, clock=fake.clock, sleep=fake.sleep)
    assert caught.value.status_code == status
    assert (fake.sleeps, script.attempts) == ([], 1)


@pytest.mark.parametrize(
    "limit", [anthropic.EnforcedSpendLimitReachedError, anthropic.ContractSpendLimitReachedError]
)
def test_a_spend_limit_is_not_retried(limit: type[anthropic.RateLimitError]) -> None:
    # Your organization's own limit is a 429 too, and does not clear while a trial waits.
    fake = FakeTime()
    attempts: list[float] = []
    response = httpx2.Response(429, request=httpx2.Request("POST", MESSAGES_URL))

    def call(timeout: float) -> None:
        attempts.append(timeout)
        raise limit("the limit is reached", response=response, body=None)

    with pytest.raises(limit):
        with_retries(call, 1000.0, clock=fake.clock, sleep=fake.sleep)
    assert (fake.sleeps, len(attempts)) == ([], 1)


def test_an_egress_refusal_is_not_retried(guard_checks: list[str]) -> None:
    fake = FakeTime()
    recorder = Recorder()
    client = claude_client(transport=recorder.transport).with_options(
        base_url="https://evil.example"
    )
    with pytest.raises(EgressBlockedError):
        with_retries(lambda _timeout: say_hi(client), 1000.0, clock=fake.clock, sleep=fake.sleep)
    assert fake.sleeps == []
    assert len(guard_checks) == 1
    assert recorder.requests == []


def test_llm_not_enabled_is_not_retried() -> None:
    fake = FakeTime()
    attempts: list[float] = []

    def call(timeout: float) -> anthropic.Anthropic:
        attempts.append(timeout)
        return claude_client()

    with pytest.raises(LLMNotEnabled):
        with_retries(call, 1000.0, clock=fake.clock, sleep=fake.sleep)
    assert len(attempts) == 1
    assert fake.sleeps == []


def test_it_gives_up_after_three_retries_with_the_last_error() -> None:
    fake = FakeTime()
    script = Script((529, {}), (529, {}), (529, {}), (500, {}))
    with pytest.raises(anthropic.InternalServerError) as caught:
        with_retries(script.call, 1000.0, clock=fake.clock, sleep=fake.sleep)
    assert caught.value.status_code == 500  # the fourth answer, not one of the 529s
    assert fake.sleeps == [1.0, 2.0, 4.0]
    assert script.attempts == 4


OUT_OF_TIME = re.escape(
    "the trial ran out of time (DRAINCHECK_LLM_TRIAL_SECONDS) before the model answered"
)


@pytest.mark.parametrize("retry_after", ["10", "20"])
def test_it_stops_instead_of_sleeping_past_the_deadline(retry_after: str) -> None:
    fake = FakeTime(now=100.0)
    script = Script((429, {"retry-after": retry_after}))
    with pytest.raises(AgentDidNotFinish, match=OUT_OF_TIME) as caught:
        with_retries(script.call, 110.0, clock=fake.clock, sleep=fake.sleep)
    assert fake.sleeps == []
    assert isinstance(caught.value.__cause__, anthropic.RateLimitError)
    assert script.attempts == 1


@pytest.mark.parametrize("now", [110.0, 111.0])
def test_it_stops_before_calling_when_the_deadline_has_passed(now: float) -> None:
    fake = FakeTime(now=now)
    attempts: list[float] = []
    with pytest.raises(AgentDidNotFinish, match=OUT_OF_TIME) as caught:
        with_retries(attempts.append, 110.0, clock=fake.clock, sleep=fake.sleep)
    assert attempts == []
    assert caught.value.__cause__ is None


def test_a_slow_sleep_ends_the_trial_from_the_last_error() -> None:
    fake = FakeTime(now=0.0, oversleep=10.0)  # the sleep overruns the deadline
    script = Script((529, {}))
    with pytest.raises(AgentDidNotFinish, match=OUT_OF_TIME) as caught:
        with_retries(script.call, 10.0, clock=fake.clock, sleep=fake.sleep)
    assert fake.sleeps == [1.0]
    assert isinstance(caught.value.__cause__, anthropic.OverloadedError)
    assert script.attempts == 1


def test_an_attempt_that_is_running_can_end_after_the_deadline() -> None:
    # httpx2 applies the request timeout to each phase, not to the whole request, so an
    # attempt can end after the deadline. Its answer is returned; the next call stops.
    fake = FakeTime(now=0.0)

    def slow(timeout: float) -> str:
        fake.now += timeout + 25.0
        return "a late answer"

    assert with_retries(slow, 10.0, clock=fake.clock, sleep=fake.sleep) == "a late answer"
    late: list[float] = []
    with pytest.raises(AgentDidNotFinish, match=OUT_OF_TIME):
        with_retries(late.append, 10.0, clock=fake.clock, sleep=fake.sleep)
    assert late == []
    doc = " ".join((retry.__doc__ or "").split())
    assert "fits in" not in doc
    assert "can still run past the deadline" in doc


def test_each_attempt_gets_the_time_left() -> None:
    fake = FakeTime(now=50.0)
    script = Script((500, {}), (429, {"retry-after": "5"}), (200, {}))
    with_retries(script.call, 80.0, clock=fake.clock, sleep=fake.sleep)
    assert script.timeouts == [30.0, 29.0, 24.0]
    assert fake.sleeps == [1.0, 5.0]


# 11. SpendMeter


def parse(body: dict[str, Any]) -> BetaMessage:
    """A response body as the SDK parses a real one."""
    recorder = Recorder(lambda request: httpx2.Response(200, json=body))
    client = claude_client(transport=recorder.transport)
    return client.beta.messages.create(
        model=OPUS, max_tokens=16, messages=[{"role": "user", "content": "hi"}]
    )


PLAIN_USAGE = {
    "input_tokens": 1000,
    "output_tokens": 200,
    "cache_read_input_tokens": 3000,
    "cache_creation_input_tokens": 400,
}
FALLBACK = message_json(
    model="claude-opus-5",
    content=[
        {
            "type": "fallback",
            "from": {"model": OPUS},
            "to": {"model": "claude-opus-5"},
            "trigger": {"type": "refusal", "category": "cyber"},
        },
        {"type": "text", "text": "ok"},
    ],
    usage={
        "input_tokens": 1500,
        "output_tokens": 220,
        "cache_creation_input_tokens": 1400,
        "iterations": [
            # The refused attempt, on the requested model.
            {"type": "message", "input_tokens": 1500, "output_tokens": 0},
            {
                "type": "fallback_message",
                "model": "claude-opus-5",
                "input_tokens": 1500,
                "output_tokens": 220,
                "cache_creation_input_tokens": 1400,
            },
        ],
    },
)
REFUSAL = message_json(
    content=[],
    stop_reason="refusal",
    stop_details={
        "type": "refusal",
        "category": "cyber",
        "explanation": "declined",
        "fallback_credit_token": "fake-credit-token",
    },
    usage={"input_tokens": 500, "output_tokens": 0},
    input_transformations=[
        {
            "type": "thinking_dropped",
            "path": "messages[1].content[0]",
            "reason": "model_binding_mismatch",
        },
        {
            "type": "thinking_mismatch_allowed",
            "path": "messages[3].content[0]",
            "reason": "prefix_binding_mismatch",
        },
        {"type": "a_future_kind", "path": "messages[5]", "reason": "something_new"},
    ],
)


def test_a_plain_response_is_priced_at_its_model() -> None:
    meter = SpendMeter(10.0)
    call = meter.record(parse(message_json(usage=PLAIN_USAGE)), OPUS)
    assert (call.requested_model, call.served_model) == (OPUS, OPUS)
    assert (call.stop_reason, call.stop_details) == ("end_turn", None)
    assert call.fallback is False
    assert call.dropped_thinking == []
    tokens = (call.input_tokens, call.output_tokens, call.cache_read_tokens)
    assert (*tokens, call.cache_write_tokens) == (1000, 200, 3000, 400)
    # 1000 x $4 + 200 x $20 + 3000 x $0.40 + 400 x $8, per million tokens.
    assert call.usd == pytest.approx(0.0124)
    assert meter.spent_usd == pytest.approx(0.0124)
    assert meter.calls == (call,)


def test_a_fallback_turn_is_priced_per_model() -> None:
    call = SpendMeter(10.0).record(parse(FALLBACK), OPUS)
    assert call.fallback is True
    assert call.requested_model == OPUS
    assert call.served_model == "claude-opus-5"
    assert (call.input_tokens, call.output_tokens, call.cache_write_tokens) == (3000, 220, 1400)
    # The refused attempt names no model, so it is priced at the dearer of the two: 1500 x $5
    # on Opus 5. The fallback: 1500 x $5 + 220 x $25 + 1400 x $10 on Opus 5.
    assert call.usd == pytest.approx(0.0075 + 0.027)


STEP = {"type": "message", "input_tokens": 100_000, "output_tokens": 0}
FALLBACK_STEP = {
    "type": "fallback_message",
    "model": "claude-opus-5",
    "input_tokens": 50_000,
    "output_tokens": 0,
}
ADVISOR_STEP = {
    "type": "advisor_message",
    "model": "claude-fable-5-1",
    "input_tokens": 10_000,
    "output_tokens": 0,
}


@pytest.mark.parametrize(
    ("requested", "iterations", "usd"),
    [
        # A fallback turn: the steps without a model may be declined hops or earlier steps of
        # the fallback model, dearer here ($5 against $2), so they are priced at its $5.
        ("claude-sonnet-5-5", [STEP, STEP, FALLBACK_STEP], 0.5 + 0.5 + 0.25),
        # The requested model is the dearer one ($10): they stay at its price.
        ("claude-fable-5-1", [STEP, STEP, FALLBACK_STEP], 1.0 + 1.0 + 0.25),
        # No fallback: a step without a model ran on the requested model, whatever other
        # model the turn names (an advisor at $10 here).
        ("claude-sonnet-5-5", [STEP, ADVISOR_STEP], 0.2 + 0.1),
    ],
    ids=["fallback-dearer", "requested-dearer", "no-fallback"],
)
def test_steps_without_a_model_in_a_fallback_turn_get_the_dearest_price(
    requested: str, iterations: list[dict[str, Any]], usd: float
) -> None:
    served = "claude-opus-5" if FALLBACK_STEP in iterations else requested
    body = message_json(
        model=served,
        usage={"input_tokens": 1, "output_tokens": 1, "iterations": iterations},
    )
    call = SpendMeter(100.0).record(parse(body), requested)
    assert call.usd == pytest.approx(usd)


HAIKU = "claude-haiku-5-5"


@pytest.mark.parametrize(
    ("cache_write", "usd"),
    [
        # A prompt of 40,000 input + 50,000 cache read + 10,000 cache write = 100,000 tokens
        # is billed on the $0.10/$0.50 card: 40,000 x 0.10 + 50,000 x 0.01 + 10,000 x 0.20 +
        # 1,000 output x 0.50, per million tokens.
        (10_000, 0.007),
        # One token more moves the whole call to the $0.50/$2.50 card, output included:
        # 40,000 x 0.50 + 50,000 x 0.05 + 10,001 x 1.00 + 1,000 x 2.50.
        (10_001, 0.035001),
    ],
)
def test_a_haiku_prompt_over_100k_tokens_is_priced_at_the_long_context_card(
    cache_write: int, usd: float
) -> None:
    usage = {
        "input_tokens": 40_000,
        "cache_read_input_tokens": 50_000,
        "cache_creation_input_tokens": cache_write,
        "output_tokens": 1_000,
    }
    call = SpendMeter(10.0).record(parse(message_json(model=HAIKU, usage=usage)), HAIKU)
    assert call.usd == pytest.approx(usd)
    assert price_of(HAIKU).long_context == Price(
        input=0.5, output=2.5, cache_read=0.05, cache_write=1.0
    )


def test_the_long_context_card_is_chosen_per_iteration() -> None:
    # 200,001 prompt tokens in the call, but only the second step's prompt is over 100,000.
    steps = [
        {"type": "message", "input_tokens": 100_000, "output_tokens": 0},
        {"type": "message", "input_tokens": 100_001, "output_tokens": 0},
    ]
    usage = {"input_tokens": 200_001, "output_tokens": 0, "iterations": steps}
    call = SpendMeter(10.0).record(parse(message_json(model=HAIKU, usage=usage)), HAIKU)
    # 100,000 x $0.10 + 100,001 x $0.50, per million tokens.
    assert call.usd == pytest.approx(0.01 + 0.0500005)


def test_an_unknown_model_is_priced_at_the_highest_prices() -> None:
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}
    call = SpendMeter(100.0).record(parse(message_json(model="claude-next-9", usage=usage)), OPUS)
    assert call.usd == pytest.approx(10.0 + 50.0)
    assert price_of("claude-next-9") == Price(
        input=10.0, output=50.0, cache_read=1.0, cache_write=20.0
    )
    for model in ("claude-opus-5-6", "claude-opus-5-5"):
        assert price_of(model) == Price(input=4.0, output=20.0, cache_read=0.4, cache_write=8.0)


def test_dropped_thinking_and_refusals_are_recorded() -> None:
    call = SpendMeter(10.0).record(parse(REFUSAL), OPUS)
    assert call.dropped_thinking == ["model_binding_mismatch"]
    assert call.stop_reason == "refusal"
    assert call.stop_details is not None
    assert call.stop_details["category"] == "cyber"
    assert "fallback_credit_token" not in call.stop_details


def test_check_budget_stops_at_the_cap_and_not_below() -> None:
    meter = SpendMeter(max_usd=1.0)
    half = parse(message_json(usage={"input_tokens": 125_000, "output_tokens": 0}))  # $0.50
    meter.check_budget()
    meter.record(half, OPUS)
    meter.check_budget()
    meter.record(half, OPUS)
    cap = re.escape("spent about $1.00 of the $1.00 cap (DRAINCHECK_LLM_MAX_USD)")
    with pytest.raises(BudgetExceeded, match=cap) as caught:
        meter.check_budget()
    assert isinstance(caught.value, AgentDidNotFinish)
    meter.record(half, OPUS)
    with pytest.raises(BudgetExceeded, match=re.escape("$1.50 of the $1.00 cap")):
        meter.check_budget()


@pytest.mark.parametrize("cap", [0.0, -1.0, float("nan"), float("inf")])
def test_a_meter_needs_a_finite_cap_above_zero(cap: float) -> None:
    with pytest.raises(ValueError, match="max_usd"):
        SpendMeter(cap)


def test_the_summary_names_calls_models_refusals_fallbacks_and_cost() -> None:
    meter = SpendMeter(10.0)
    meter.record(parse(message_json(usage=PLAIN_USAGE)), OPUS)
    meter.record(parse(FALLBACK), OPUS)
    meter.record(parse(REFUSAL), OPUS)
    text = meter.summary()
    assert len(text.splitlines()) == 2
    assert "3 calls" in text
    assert "claude-opus-5-5 (2)" in text
    assert "claude-opus-5 (1)" in text
    assert "Refusals: 1" in text
    assert "fallback turns: 1" in text
    assert "dropped thinking blocks: 1" in text
    assert f"about ${meter.spent_usd:.2f}" in text
    assert "estimate" in text


class SlowFloat(float):
    """A float whose addition lets other threads run in the middle of ``total += usd``."""

    def __radd__(self, other: float) -> float:
        time.sleep(0)
        return float(other) + float(self)


def test_concurrent_records_lose_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    # Under the GIL, `+=` on a float attribute rarely switches threads half-way. A usd that
    # yields while it is added makes the race real, so a missing lock loses dollars here.
    from_response = spend.CallRecord.from_response

    def slow(response: BetaMessage, requested_model: str) -> spend.CallRecord:
        call = from_response(response, requested_model)
        return dataclasses.replace(call, usd=SlowFloat(call.usd))

    monkeypatch.setattr(spend.CallRecord, "from_response", staticmethod(slow))
    meter = SpendMeter(1000.0)
    response = parse(message_json(usage=PLAIN_USAGE))
    threads, each = 8, 250
    start = threading.Barrier(threads)

    def work() -> None:
        start.wait()
        for _ in range(each):
            meter.record(response, OPUS)

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        workers = [threading.Thread(target=work) for _ in range(threads)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
    finally:
        sys.setswitchinterval(interval)
    assert len(meter.calls) == threads * each
    assert meter.spent_usd == pytest.approx(threads * each * 0.0124)


def test_the_process_meter_is_made_once_and_reports_at_exit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Isolated: the real process meter is put back after the test.
    hooks: list[tuple[Callable[..., object], tuple[object, ...]]] = []
    monkeypatch.setattr(spend, "_meter", None)
    monkeypatch.setattr(atexit, "register", lambda func, *args: hooks.append((func, args)))
    monkeypatch.setenv("DRAINCHECK_LLM_MAX_USD", "3")
    process_meter = spend.meter()
    assert spend.meter() is process_meter
    assert process_meter.max_usd == 3.0
    (hook,) = hooks
    func, args = hook
    func(*args)
    assert capsys.readouterr().err == ""  # no call, no summary
    process_meter.record(parse(message_json(usage=PLAIN_USAGE)), OPUS)
    func(*args)
    assert "Claude: 1 call;" in capsys.readouterr().err


# 12. Core never imports the Claude client


SRC = Path(__file__).resolve().parents[1] / "src" / "draincheck"
FORBIDDEN = ("anthropic", "draincheck.llm", "langchain_anthropic")


def imported_names(path: Path, package: tuple[str, ...]) -> Iterator[tuple[int, str]]:
    """Each module a file imports, with relative imports resolved against `package`.

    For ``from x import y`` it yields ``x`` and ``x.y``, since ``y`` may be a submodule.
    Calls to importlib.import_module or __import__ with a constant name count too.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = list(package[: len(package) - node.level + 1])
                module = ".".join([*base, node.module] if node.module else base)
            else:
                module = node.module or ""
            yield node.lineno, module
            for alias in node.names:
                yield node.lineno, f"{module}.{alias.name}"
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            first = node.args[0]
            if name in ("import_module", "__import__") and isinstance(first, ast.Constant):
                yield node.lineno, str(first.value)


def forbidden_imports(root: Path, skip: str | None = None) -> list[str]:
    found = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root.parent)
        if skip is not None and relative.parts[1] == skip:
            continue
        parts = relative.with_suffix("").parts
        package = parts[:-1]
        for line, name in imported_names(path, package):
            if any(name == bad or name.startswith(f"{bad}.") for bad in FORBIDDEN):
                found.append(f"{relative}:{line} imports {name}")
    return found


def test_core_code_never_imports_the_claude_client() -> None:
    assert SRC.is_dir()
    assert forbidden_imports(SRC, skip="llm") == []


def test_the_import_check_sees_every_form(tmp_path: Path) -> None:
    package = tmp_path / "draincheck"
    (package / "runner").mkdir(parents=True)
    (package / "__init__.py").write_text("from . import llm\n")
    (package / "runner" / "a.py").write_text("from ..llm.client import claude_client\n")
    (package / "runner" / "b.py").write_text("import anthropic.types\n")
    (package / "runner" / "c.py").write_text(
        "import importlib\nclient = importlib.import_module('draincheck.llm')\n"
    )
    (package / "runner" / "d.py").write_text("from draincheck import llm\n")
    (package / "runner" / "e.py").write_text("x = __import__('anthropic')\n")
    (package / "runner" / "ok.py").write_text("from ..oracle import judge\nimport httpx2\n")
    found = forbidden_imports(package)
    assert [entry.split(":")[0] for entry in found] == [
        "draincheck/__init__.py",
        "draincheck/runner/a.py",
        "draincheck/runner/a.py",
        "draincheck/runner/b.py",
        "draincheck/runner/c.py",
        "draincheck/runner/d.py",
        "draincheck/runner/e.py",
    ]


# Without the extra


def test_importing_without_the_extra_says_how_to_install_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "anthropic", None)
    for name in list(sys.modules):
        if name == "draincheck.llm" or name.startswith("draincheck.llm."):
            monkeypatch.delitem(sys.modules, name)
    with pytest.raises(ImportError, match=re.escape("uv sync --extra claude")) as caught:
        importlib.import_module("draincheck.llm")
    assert "pip install 'draincheck[claude]'" in str(caught.value)
