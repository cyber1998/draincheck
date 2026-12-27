# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""The network guard and the llm marker in tests/conftest.py.

No test here can reach another machine, not even when the guard is broken. The targets are
reserved, so nobody owns them: TEST-NET-1 (RFC 5737), the IPv6 documentation prefix (RFC 3849)
and a name under .invalid (RFC 2606). And every refusal is tested on top of the `reached`
fixture, whose sentinels stand in for the real functions.
"""

from __future__ import annotations

import asyncio
import itertools
import os
import socket
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, NoReturn

import pytest

from draincheck.facilitator.server import serve_in_thread
from draincheck.fork.anvil import free_port
from tests import conftest
from tests.conftest import NoNetwork

pytest_plugins = ("pytester",)  # runs a small pytest session inside a test

ROOT = Path(__file__).resolve().parent.parent
OFF_MACHINE = ["192.0.2.1", "2001:db8::1", "::ffff:192.0.2.1", "guard.invalid"]
ON_MACHINE = ["127.0.0.1", "127.8.9.10", "::1", "::ffff:127.0.0.1", "localhost", "LocalHost"]


class ReachedTheOS(Exception):
    """A call got past the guard, to a sentinel in place of the real function."""


@pytest.fixture
def reached(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Puts a sentinel in place of each function the guard wraps, and lists those called.

    A sentinel records its name and raises, so nothing gets past it. A guard built after this
    fixture goes on top of the sentinels.
    """
    calls: list[str] = []

    def sentinel(owner: Any, name: str) -> None:
        def reach(*args: object, **kwargs: object) -> NoReturn:
            calls.append(name)
            raise ReachedTheOS(name)

        monkeypatch.setattr(owner, name, reach)

    lookups = ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr", "getnameinfo")
    for name in (*lookups, "create_connection"):
        sentinel(socket, name)
    for name in ("bind", "connect", "connect_ex", "sendto", "sendmsg"):
        sentinel(socket.socket, name)
    try:
        import httpx2
    except ImportError:
        return calls
    sentinel(httpx2.HTTPTransport, "handle_request")
    sentinel(httpx2.AsyncHTTPTransport, "handle_async_request")
    return calls


def on_a_socket(host: str, kind: int, use: Callable[[socket.socket, Any], object]) -> object:
    """Call `use` with a new socket that fits `host`, and an address at `host`."""
    if ":" in host:
        with socket.socket(socket.AF_INET6, kind) as sock:
            return use(sock, (host, 9, 0, 0))
    with socket.socket(socket.AF_INET, kind) as sock:
        return use(sock, (host, 9))


def url_at(host: str) -> str:
    return f"https://[{host}]/" if ":" in host else f"https://{host}/"


def httpx2_request(host: str) -> object:
    httpx2 = pytest.importorskip("httpx2")
    with httpx2.HTTPTransport(trust_env=False) as transport:  # building one opens no socket
        return transport.handle_request(httpx2.Request("GET", url_at(host)))


def httpx2_async_request(host: str) -> object:
    httpx2 = pytest.importorskip("httpx2")

    async def send() -> object:
        async with httpx2.AsyncHTTPTransport(trust_env=False) as transport:
            return await transport.handle_async_request(httpx2.Request("GET", url_at(host)))

    return asyncio.run(send())


STREAM, DGRAM = socket.SOCK_STREAM, socket.SOCK_DGRAM
# Every function the guard wraps, called for a host. The first word is the function's name.
WAYS_OUT: dict[str, Callable[[str], object]] = {
    "getaddrinfo": lambda host: socket.getaddrinfo(host, 9),
    "getaddrinfo by keyword": lambda host: socket.getaddrinfo(port=9, host=host),
    "getaddrinfo of bytes": lambda host: socket.getaddrinfo(host.encode(), 9),
    "gethostbyname": lambda host: socket.gethostbyname(host),
    "gethostbyname_ex": lambda host: socket.gethostbyname_ex(host),
    "gethostbyaddr": lambda host: socket.gethostbyaddr(host),
    "getnameinfo": lambda host: socket.getnameinfo((host, 9), 0),
    "create_connection": lambda host: socket.create_connection((host, 9), timeout=1),
    "connect": lambda host: on_a_socket(host, STREAM, lambda sock, at: sock.connect(at)),
    "connect_ex": lambda host: on_a_socket(host, STREAM, lambda sock, at: sock.connect_ex(at)),
    "sendto": lambda host: on_a_socket(host, DGRAM, lambda sock, at: sock.sendto(b"x", at)),
    "sendto with flags": lambda host: on_a_socket(
        host, DGRAM, lambda sock, at: sock.sendto(b"x", 0, at)
    ),
    "sendmsg": lambda host: on_a_socket(
        host, DGRAM, lambda sock, at: sock.sendmsg([b"x"], [], 0, at)
    ),
    "handle_request": httpx2_request,
    "handle_async_request": httpx2_async_request,
}


@pytest.mark.parametrize("host", OFF_MACHINE)
@pytest.mark.parametrize("way", WAYS_OUT)
def test_the_guard_refuses_what_would_leave_the_machine(
    monkeypatch: pytest.MonkeyPatch, reached: list[str], way: str, host: str
) -> None:
    guard = NoNetwork(monkeypatch)
    with pytest.raises(pytest.fail.Exception, match=r"network guard in tests/conftest\.py"):
        WAYS_OUT[way](host)
    assert reached == []
    assert len(guard.refused) == 1


@pytest.mark.parametrize("host", ON_MACHINE)
@pytest.mark.parametrize("way", WAYS_OUT)
def test_the_guard_lets_loopback_through(
    monkeypatch: pytest.MonkeyPatch, reached: list[str], way: str, host: str
) -> None:
    guard = NoNetwork(monkeypatch)
    with pytest.raises(ReachedTheOS):
        WAYS_OUT[way](host)
    assert reached == [way.split()[0]]
    assert guard.refused == []


# Each of these binds a socket. Binding looks a name up, but sends nothing for an address.
BINDS: dict[str, Callable[[str], object]] = {
    "bind": lambda host: on_a_socket(host, STREAM, lambda sock, at: sock.bind(at)),
    "create_server": lambda host: socket.create_server((host, 0)),
}


@pytest.mark.parametrize("way", BINDS)
def test_binding_to_a_name_is_refused(
    monkeypatch: pytest.MonkeyPatch, reached: list[str], way: str
) -> None:
    guard = NoNetwork(monkeypatch)
    with pytest.raises(pytest.fail.Exception, match=r"socket\.bind to 'guard\.invalid'"):
        BINDS[way]("guard.invalid")
    assert reached == []
    assert len(guard.refused) == 1


@pytest.mark.parametrize("host", ["", "127.0.0.1", "localhost", "192.0.2.1", "::", "::1"])
def test_binding_to_an_address_is_allowed(
    monkeypatch: pytest.MonkeyPatch, reached: list[str], host: str
) -> None:
    guard = NoNetwork(monkeypatch)
    with pytest.raises(ReachedTheOS):
        BINDS["bind"](host)
    assert reached == ["bind"]
    assert guard.refused == []


def on_a_unix_socket(use: Callable[[socket.socket], object]) -> object:
    with socket.socket(socket.AF_UNIX, DGRAM) as sock:
        return use(sock)


UNIX_PATH = "draincheck-guard-test.sock"  # never created
# Calls that name no other machine: this one's own address, a Unix socket, and a connected
# socket, whose connect was checked.
NO_HOST: dict[str, Callable[[], object]] = {
    "getaddrinfo of None": lambda: socket.getaddrinfo(None, 9),
    "bind on a Unix socket": lambda: on_a_unix_socket(lambda sock: sock.bind(UNIX_PATH)),
    "connect on a Unix socket": lambda: on_a_unix_socket(lambda sock: sock.connect(UNIX_PATH)),
    "connect_ex on a Unix socket": lambda: on_a_unix_socket(
        lambda sock: sock.connect_ex(UNIX_PATH)
    ),
    "sendto on a Unix socket": lambda: on_a_unix_socket(lambda sock: sock.sendto(b"x", UNIX_PATH)),
    "sendmsg on a Unix socket": lambda: on_a_unix_socket(
        lambda sock: sock.sendmsg([b"x"], [], 0, UNIX_PATH)
    ),
    "sendmsg with no address": lambda: on_a_socket(
        "127.0.0.1", DGRAM, lambda sock, at: sock.sendmsg([b"x"])
    ),
    "sendmsg with address None": lambda: on_a_socket(
        "127.0.0.1", DGRAM, lambda sock, at: sock.sendmsg([b"x"], [], 0, None)
    ),
}


@pytest.mark.parametrize("call", NO_HOST)
def test_the_guard_lets_a_call_that_names_no_host_through(
    monkeypatch: pytest.MonkeyPatch, reached: list[str], call: str
) -> None:
    guard = NoNetwork(monkeypatch)
    with pytest.raises(ReachedTheOS):
        NO_HOST[call]()
    assert reached == [call.split()[0]]
    assert guard.refused == []


def test_the_guard_refuses_a_socket_of_another_family(
    monkeypatch: pytest.MonkeyPatch, reached: list[str]
) -> None:
    # A virtual machine or Bluetooth address, say: not a host, so nothing shows it is local.
    guard = NoNetwork(monkeypatch)
    with socket.socket() as sock:
        monkeypatch.setattr(socket.socket, "family", 99)
        with pytest.raises(pytest.fail.Exception, match="family 99"):
            sock.connect(("127.0.0.1", 9))
    assert reached == []
    assert len(guard.refused) == 1


def test_the_guard_works_without_httpx2(
    monkeypatch: pytest.MonkeyPatch, reached: list[str]
) -> None:
    monkeypatch.setitem(sys.modules, "httpx2", None)  # importing it fails, as without the extras
    guard = NoNetwork(monkeypatch)
    with pytest.raises(pytest.fail.Exception, match="network guard"):
        socket.getaddrinfo("guard.invalid", 9)
    assert reached == []
    assert len(guard.refused) == 1


# Real traffic on this machine, through the guard that every test here runs under.


def test_sockets_on_this_machine_work_through_the_guard() -> None:
    with socket.create_server(("127.0.0.1", 0)) as server:
        with (
            socket.create_connection(server.getsockname(), timeout=5) as client,
            server.accept()[0] as peer,
        ):
            client.sendall(b"hello")
            assert peer.recv(16) == b"hello"
        with socket.socket() as client:
            assert client.connect_ex(server.getsockname()) == 0
    with socket.socket(type=DGRAM) as sender, socket.socket(type=DGRAM) as receiver:
        receiver.bind(("127.0.0.1", 0))
        receiver.settimeout(5)
        sender.sendto(b"one", receiver.getsockname())
        assert receiver.recv(16) == b"one"
        sender.sendmsg([b"two"], [], 0, receiver.getsockname())
        assert receiver.recv(16) == b"two"


async def hello(scope: Any, receive: Any, send: Any) -> None:
    """An ASGI app that says hello, and has no startup or shutdown of its own."""
    if scope["type"] == "http":
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"hello"})


def test_httpx2_works_on_this_machine_through_the_guard() -> None:
    httpx2 = pytest.importorskip("httpx2")

    async def get(url: str) -> object:
        async with httpx2.AsyncClient(trust_env=False) as client:
            return (await client.get(url)).text

    with serve_in_thread(hello, free_port()) as url, httpx2.Client(trust_env=False) as client:
        assert client.get(url).text == "hello"
        assert asyncio.run(get(url)) == "hello"


# The fixture and the marker, as a pytest session applies them.

RunTests = Callable[..., pytest.RunResult]
SECRET = "not-a-real-credential"


@pytest.fixture
def run_tests(
    monkeypatch: pytest.MonkeyPatch, pytester: pytest.Pytester, reached: list[str]
) -> RunTests:
    """Runs a test file in a pytest session of its own, in this process, with this project's
    settings and conftest. Its guard goes on top of the sentinels, so nothing is sent."""
    for name in ("DRAINCHECK_LLM", "CI", "GITHUB_ACTIONS"):
        monkeypatch.delenv(name, raising=False)

    def run(source: str, *options: str) -> pytest.RunResult:
        path = pytester.makepyfile(source)
        settings = ("-c", str(ROOT / "pyproject.toml"), "-p", "no:cacheprovider")
        # Without --confcutdir, pytest lists every folder from here up to the project's.
        here = ("--confcutdir", str(pytester.path), str(path))
        return pytester.runpytest_inprocess(*settings, "-p", "tests.conftest", *options, *here)

    return run


def test_a_swallowed_refusal_fails_the_test_at_teardown(
    run_tests: RunTests, reached: list[str]
) -> None:
    before = socket.getaddrinfo
    result = run_tests(
        """
        import contextlib
        import socket

        def test_swallowed():
            with contextlib.suppress(BaseException):
                socket.getaddrinfo("guard.invalid", 9)
        """
    )
    result.assert_outcomes(passed=1, errors=1)
    result.stdout.fnmatch_lines(["*tried to leave this machine: *guard.invalid*"])
    assert reached == []
    assert socket.getaddrinfo is before  # the session's guard is gone


def test_a_test_cannot_take_the_guard_off_unseen(run_tests: RunTests) -> None:
    result = run_tests("def test_undone(monkeypatch): monkeypatch.undo()")
    result.assert_outcomes(passed=1, errors=1)
    result.stdout.fnmatch_lines(["*took the network guard off*"])


LLM_TEST = """
    import socket
    import pytest

    @pytest.mark.llm
    @pytest.mark.anvil
    def test_marked():
        socket.getaddrinfo("guard.invalid", 9)
"""


@pytest.fixture
def anvil_checks(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Lists each check for anvil, which then finds it."""
    checks: list[str] = []

    def found() -> str:
        checks.append("anvil")
        return "anvil"

    monkeypatch.setattr(conftest, "find_anvil", found)
    return checks


def test_an_llm_test_is_skipped_before_the_anvil_check(
    run_tests: RunTests, reached: list[str], anvil_checks: list[str]
) -> None:
    result = run_tests(LLM_TEST)
    result.assert_outcomes(skipped=1)
    result.stdout.fnmatch_lines(["SKIPPED*DRAINCHECK_LLM is not 1*"])
    assert anvil_checks == []
    assert reached == []


@pytest.mark.parametrize("option", ["-q", "-vvv", "--showlocals", "--full-trace"])
def test_an_llm_test_fails_in_ci_before_it_runs(
    monkeypatch: pytest.MonkeyPatch,
    run_tests: RunTests,
    reached: list[str],
    anvil_checks: list[str],
    option: str,
) -> None:
    # Regression: pytest prints the arguments of the function that failed. One was the whole
    # environment, in the CI log, where a real credential may be set.
    monkeypatch.setenv("DRAINCHECK_LLM", "1")
    monkeypatch.setenv("CI", "true")
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    result = run_tests(LLM_TEST, option)
    result.assert_outcomes(errors=1)
    result.stdout.fnmatch_lines(["*DRAINCHECK_LLM is 1 and CI is set*"])
    result.stdout.no_fnmatch_line(f"*{SECRET}*")
    assert anvil_checks == []
    assert reached == []


def test_an_llm_test_that_runs_has_no_network_guard(
    monkeypatch: pytest.MonkeyPatch,
    run_tests: RunTests,
    reached: list[str],
    anvil_checks: list[str],
) -> None:
    monkeypatch.setenv("DRAINCHECK_LLM", "1")
    result = run_tests(LLM_TEST)
    result.assert_outcomes(failed=1)  # on the sentinel: that session put no guard on top
    result.stdout.fnmatch_lines(["*ReachedTheOS*"])
    assert anvil_checks == ["anvil"]
    assert reached == ["getaddrinfo"]


# The rule for a test marked llm.


def llm_outcome(environ: Mapping[str, str]) -> str:
    try:
        conftest._require_llm(environ)
    except pytest.skip.Exception:
        return "skipped"
    except pytest.fail.Exception:
        return "failed"
    return "runs"


@pytest.mark.parametrize(
    ("environ", "outcome"),
    [
        ({}, "skipped"),
        ({"DRAINCHECK_LLM": ""}, "skipped"),
        ({"DRAINCHECK_LLM": "0"}, "skipped"),
        ({"DRAINCHECK_LLM": "true"}, "skipped"),
        ({"CI": "true"}, "skipped"),
        ({"DRAINCHECK_LLM": "0", "GITHUB_ACTIONS": "true"}, "skipped"),
        ({"DRAINCHECK_LLM": "1"}, "runs"),
        ({"DRAINCHECK_LLM": "1", "CI": "", "GITHUB_ACTIONS": "false"}, "runs"),
        ({"DRAINCHECK_LLM": "1", "CI": "true"}, "failed"),
        ({"DRAINCHECK_LLM": "1", "GITHUB_ACTIONS": "true"}, "failed"),
        ({"DRAINCHECK_LLM": "1", "CI": "false", "GITHUB_ACTIONS": "true"}, "failed"),
        ({"DRAINCHECK_LLM": "1", "CI": "some-ci"}, "failed"),
    ],
)
def test_an_llm_test_runs_only_with_the_opt_in_and_never_in_ci(
    environ: dict[str, str], outcome: str
) -> None:
    assert llm_outcome(environ) == outcome


def test_an_llm_test_runs_exactly_when_the_client_would_connect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("anthropic")
    pytest.importorskip("httpx2")
    from draincheck.llm import LLMNotEnabled, egress

    def client_connects() -> bool:
        try:
            egress._require_opt_in()  # only the check: nothing is built
        except LLMNotEnabled:
            return False
        return True

    said = [None, "", " ", "0", "1", " 1", "false", "False", "no", "NO ", "true", "yes", "some-ci"]
    seen = set()
    for opt_in, ci, actions in itertools.product(said, said, [None, "false", "true"]):
        with monkeypatch.context() as shell:
            values = {"DRAINCHECK_LLM": opt_in, "CI": ci, "GITHUB_ACTIONS": actions}
            for name, value in values.items():
                if value is None:
                    shell.delenv(name, raising=False)
                else:
                    shell.setenv(name, value)
            runs = llm_outcome(os.environ) == "runs"
            assert runs is client_connects(), values
            seen.add(runs)
    assert seen == {True, False}


# What reads the environment and can fail, and a variable that makes it fail.
READS_THE_ENVIRONMENT = {
    "from_env": ("DRAINCHECK_LLM_MODEL", "ClaudeSettings.from_env()"),
    "a number": ("DRAINCHECK_LLM_MAX_USD", "ClaudeSettings.from_env()"),
    "check_environment": ("ANTHROPIC_CUSTOM_HEADERS", "check_environment()"),
    "credential_kwargs": ("ANTHROPIC_PROFILE", "credential_kwargs(token_client)"),
}


@pytest.mark.parametrize("option", ["-q", "-vvv", "--showlocals"])
@pytest.mark.parametrize("what", READS_THE_ENVIRONMENT)
def test_an_error_about_the_environment_does_not_print_it(
    monkeypatch: pytest.MonkeyPatch, run_tests: RunTests, tmp_path: Path, what: str, option: str
) -> None:
    # Regression: our messages leave the value out, but pytest printed the function's argument.
    pytest.importorskip("anthropic")
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path))  # no profile
    variable, call = READS_THE_ENVIRONMENT[what]
    monkeypatch.setenv(variable, SECRET)
    result = run_tests(
        f"""
        import httpx2

        from draincheck.llm.client import credential_kwargs
        from draincheck.llm.egress import check_environment, token_http_client
        from draincheck.llm.settings import ClaudeSettings

        def token_client():
            return token_http_client(httpx2.MockTransport(lambda request: httpx2.Response(500)))

        def test_it():
            {call}
        """,
        option,
    )
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines([f"*{variable}*"])  # the message names the variable
    result.stdout.no_fnmatch_line(f"*{SECRET}*")
