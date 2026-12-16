# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
from __future__ import annotations

import importlib.metadata
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from draincheck import safety
from draincheck.adapters import tools
from draincheck.adapters.tools import SandboxWallet
from draincheck.fork.accounts import AGENT_ADDRESS, AGENT_KEY
from draincheck.fork.anvil import ANVIL_CHAIN_ID
from draincheck.runner import TrialEnv
from draincheck.safety import (
    NonDevKeyError,
    NonLocalRPCError,
    assert_dev_key,
    assert_local_rpc,
    assert_local_service,
    local_web3,
)
from tests.offline import Traffic, record_traffic

TEMP = Path(tempfile.gettempdir())
# urlsplit reads the host as 127.0.0.1, but requests (under web3) ends the host at the
# backslash and connects to evil.example.
BACKSLASH = "http://evil.example\\@127.0.0.1:8545"


@pytest.mark.parametrize(
    ("url", "canonical"),
    [
        ("http://127.0.0.1:8545", "http://127.0.0.1:8545"),
        ("http://localhost:8545", "http://localhost:8545"),
        ("ws://127.0.0.1:8546", "ws://127.0.0.1:8546"),
        ("http://[::1]:8545", "http://[::1]:8545"),
        ("http://127.0.0.2:8545", "http://127.0.0.2:8545"),
        ("http://127.0.0.1", "http://127.0.0.1"),
        ("http://127.0.0.1:8545/rpc?a=1", "http://127.0.0.1:8545/rpc?a=1"),
        # The URL returned is rebuilt from the parts that were checked.
        ("HTTP://LocalHost:8545", "http://localhost:8545"),
        ("http://127.0.0.1:08545/", "http://127.0.0.1:8545/"),
        ("http://[0:0:0:0:0:0:0:1]:8545", "http://[::1]:8545"),
        ("http://127.0.0.1:8545/rpc?#", "http://127.0.0.1:8545/rpc"),
    ],
)
def test_local_urls_are_allowed(url: str, canonical: str) -> None:
    assert assert_local_rpc(url) == canonical


@pytest.mark.parametrize(
    "url",
    [
        "https://mainnet.base.org",
        "https://base-mainnet.g.alchemy.com/v2/key",
        "http://localhost.attacker.example:8545",
        "http://127.0.0.1.nip.io:8545",
        "http://10.0.0.5:8545",
        "127.0.0.1:8545",
        "file:///etc/passwd",
        "http://user@evil.example:8545",
        # Clients read these differently. urlsplit finds a local host in each, but requests,
        # httpx or the resolver may not, or may go elsewhere.
        pytest.param(BACKSLASH, id="backslash"),
        pytest.param("http://evil.example%5C@127.0.0.1:8545", id="backslash-escaped"),
        pytest.param("http://user:pass@127.0.0.1:8545", id="user-info"),
        pytest.param("http://127.0.0.1\t:8545", id="tab"),
        pytest.param("http://127.0.0.1:8545\n", id="newline"),
        pytest.param(" http://127.0.0.1:8545", id="leading-space"),
        pytest.param("http://127.0.0.1:8545/\u00a0", id="non-ascii-space"),
        pytest.param("http://[::1%25lo0]:8545", id="zone-id"),
        pytest.param("http://127.0.0.1:99999", id="port-out-of-range"),
        pytest.param("http://127.0.0.1:0", id="port-0"),
        pytest.param("http://127.0.0.1:85a45", id="port-not-a-number"),
        pytest.param("http://127.0.0.1:/rpc", id="empty-port"),
        pytest.param("http://%31%32%37.0.0.1:8545", id="escaped-host"),
        pytest.param("http://[::1:8545", id="unclosed-bracket"),
        pytest.param("http://127.0.0.1:8545#@evil.example", id="fragment"),
    ],
)
def test_non_local_urls_are_rejected(url: str) -> None:
    with pytest.raises(NonLocalRPCError):
        assert_local_rpc(url)


def _from_wire(url: str) -> None:
    """What an agent service does with a trial: rebuild the TrialEnv, then open a wallet."""
    wire = TrialEnv("http://127.0.0.1:8545", 31337, AGENT_KEY, AGENT_ADDRESS, "task").to_wire()
    env = TrialEnv.from_wire({**wire, "rpc_url": url})
    SandboxWallet(env.rpc_url, env.agent_key)


@pytest.mark.parametrize(
    "connect",
    [
        pytest.param(lambda url: local_web3(url).eth.chain_id, id="local_web3"),
        pytest.param(lambda url: SandboxWallet(url, AGENT_KEY), id="SandboxWallet"),
        pytest.param(_from_wire, id="TrialEnv.from_wire"),
    ],
)
def test_a_url_clients_read_differently_is_refused_before_any_traffic(
    monkeypatch: pytest.MonkeyPatch, connect: Callable[[str], object]
) -> None:
    # The way out found in review: a POST to an agent service's /run, TrialEnv.from_wire,
    # SandboxWallet, local_web3, then requests, which would connect to evil.example.
    traffic = record_traffic(monkeypatch)
    with pytest.raises(NonLocalRPCError):
        connect(BACKSLASH)
    assert traffic == Traffic()  # nothing looked up, requested or connected


@pytest.mark.parametrize(
    ("url", "path"),
    [
        ((TEMP / "draincheck" / "notes.json").as_uri(), TEMP / "draincheck" / "notes.json"),
        ("file://localhost" + (TEMP / "notes.json").as_posix(), TEMP / "notes.json"),
    ],
)
def test_local_file_services_are_allowed(url: str, path: Path) -> None:
    # A file URL comes back as the URI of the resolved path. On macOS, TEMP is a symlink.
    assert assert_local_service(url) == path.resolve().as_uri()
    assert safety.local_file_path(url) == path.resolve()


def test_local_http_services_are_allowed() -> None:
    assert assert_local_service("http://127.0.0.1:9/x") == "http://127.0.0.1:9/x"


def test_a_service_url_comes_back_rebuilt() -> None:
    assert assert_local_service("HTTP://LocalHost:09/feed?#") == "http://localhost:9/feed"


def test_a_trial_env_keeps_its_urls_as_the_check_rebuilt_them() -> None:
    # A target reads these to build its clients, so they must be the checked, rebuilt URLs.
    env = TrialEnv(
        "HTTP://LocalHost:08545",
        31337,
        AGENT_KEY,
        AGENT_ADDRESS,
        "task",
        services={"feed": "http://[0:0:0:0:0:0:0:1]:9/feed#"},
    )
    assert env.rpc_url == "http://localhost:8545"
    assert env.services == {"feed": "http://[::1]:9/feed"}
    assert TrialEnv.from_wire(env.to_wire()) == env


@pytest.mark.parametrize(
    "url",
    [
        "file://evil.example/notes.json",
        "file:notes.json",
        "https://example.com/feed",
        "ftp://127.0.0.1/x",
        pytest.param(BACKSLASH, id="backslash"),
        pytest.param("http://[::1:8545/feed", id="unclosed-bracket"),
        # Decode to "//host/...": a network share path on Windows.
        "file:////host/share",
        "file:///%2F%2Fhost/x",
        "file:///tmp//host",
        "file:///%5C%5Chost%5Cshare",  # backslashes: a UNC path on Windows
        "file:///net/fileserver/share",  # automounted from another host on macOS
        "file:///etc/passwd",  # local, but not a file Draincheck made
        # The check and the read must see the same path, so a backslash is refused, literal
        # or escaped. On POSIX it is a filename character the check would read as "/".
        pytest.param(
            "file://" + (TEMP / "x%5Cy" / "notes.json").as_posix(), id="escaped-backslash"
        ),
        pytest.param("file://" + (TEMP / "x\\y" / "notes.json").as_posix(), id="file-backslash"),
        pytest.param("file://" + (TEMP / "x%00y" / "notes.json").as_posix(), id="nul"),
        pytest.param("file://" + (TEMP / "notes.json").as_posix() + "?x=1", id="query"),
        pytest.param("file://" + (TEMP / "notes.json").as_posix() + "#x", id="fragment"),
    ],
)
def test_non_local_services_are_rejected(url: str) -> None:
    with pytest.raises(NonLocalRPCError):
        assert_local_service(url)


@pytest.mark.parametrize(
    "path",
    [
        f"{TEMP.as_posix()}/draincheck/../notes.json",
        f"{TEMP.as_posix()}/./notes.json",
        f"{TEMP.as_posix()}/draincheck/",
    ],
)
def test_a_file_url_with_dot_dot_dot_or_a_trailing_slash_is_refused(path: str) -> None:
    # A link before ".." makes it mean another folder, so only plain names pass.
    with pytest.raises(NonLocalRPCError):
        safety.local_file_path("file://" + path)


@pytest.fixture
def wallet(monkeypatch: pytest.MonkeyPatch) -> SandboxWallet:
    """A wallet whose chain is a stand-in: these tests only read files."""
    monkeypatch.setattr(tools, "local_web3", _fake_chain)
    return SandboxWallet("http://127.0.0.1:8545", AGENT_KEY)


def _refused_everywhere(url: str, wallet: SandboxWallet) -> None:
    """Assert every way Draincheck takes a file URL refuses `url`."""
    with pytest.raises(NonLocalRPCError):
        safety.local_file_path(url)
    with pytest.raises(NonLocalRPCError):
        assert_local_service(url)
    with pytest.raises(NonLocalRPCError):
        TrialEnv("http://127.0.0.1:8545", 31337, AGENT_KEY, AGENT_ADDRESS, "t", {"m": url})
    with pytest.raises(NonLocalRPCError):
        wallet.read(url)


def test_a_symlink_loop_cannot_hide_a_link_out_of_the_temp_dir(
    tmp_path: Path, wallet: SandboxWallet
) -> None:
    # Path.resolve() stops at a loop and keeps the rest as text, and its normpath then drops
    # "loop/..": file://<base>/loop/../x came back as <base>/x, a link the read followed out.
    base = tmp_path.resolve()
    (base / "loop").symlink_to("loop")
    (base / "x").symlink_to("/")
    (base / "m").symlink_to("loop/../x")  # the "..", inside a link's target
    _refused_everywhere((base / "loop").as_uri() + "/../x", wallet)
    _refused_everywhere((base / "m").as_uri(), wallet)
    _refused_everywhere((base / "loop" / "z").as_uri(), wallet)


def test_a_symlink_below_the_temp_dir_is_refused_without_being_read(
    tmp_path: Path, wallet: SandboxWallet, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = tmp_path.resolve()
    (base / "real").mkdir()
    (base / "real" / "notes.json").write_text('{"notes": []}', encoding="utf-8")
    (base / "out").symlink_to("/etc")  # a folder outside the temp dir
    (base / "in").symlink_to(base / "real")  # even a link that stays inside
    (base / "real" / "end.json").symlink_to(base / "real" / "notes.json")
    touched: list[str] = []
    for name in ("readlink", "stat"):
        real = getattr(os, name)

        def spy(path: Any, *args: Any, real: Any = real, **kwargs: Any) -> Any:
            touched.append(os.fspath(path))
            return real(path, *args, **kwargs)

        monkeypatch.setattr(os, name, spy)
    for url in [
        (base / "out" / "hosts").as_uri(),
        (base / "in" / "notes.json").as_uri(),
        (base / "real" / "end.json").as_uri(),
    ]:
        _refused_everywhere(url, wallet)
    # The check looked at each link, but never read one below the temp dir or went through it.
    assert not [path for path in touched if path.startswith(str(base))]


def test_a_file_url_inside_the_temp_dir_is_read(tmp_path: Path, wallet: SandboxWallet) -> None:
    base = tmp_path.resolve()
    (base / "memory").mkdir()
    (base / "memory" / "notes.json").write_text('{"notes": ["kept"]}', encoding="utf-8")
    url = (base / "memory" / "notes.json").as_uri()
    assert safety.local_file_path(url) == base / "memory" / "notes.json"
    assert wallet.read(url) == {"notes": ["kept"]}


@pytest.mark.parametrize("swapped", ["memory", "memory/notes.json"])
def test_a_folder_or_file_swapped_for_a_link_after_the_check_is_not_followed(
    tmp_path: Path, wallet: SandboxWallet, monkeypatch: pytest.MonkeyPatch, swapped: str
) -> None:
    base = tmp_path.resolve()
    for folder, notes in [("memory", "checked"), ("elsewhere", "swapped in")]:
        (base / folder).mkdir()
        (base / folder / "notes.json").write_text(f'{{"notes": ["{notes}"]}}', encoding="utf-8")
    url = (base / "memory" / "notes.json").as_uri()
    check = safety._below_temp

    def check_then_swap(url: str) -> tuple[Path, tuple[str, ...]]:
        checked = check(url)
        (base / swapped).rename(base / "old")
        (base / swapped).symlink_to(base / "elsewhere" / Path(swapped).relative_to("memory"))
        return checked

    monkeypatch.setattr(safety, "_below_temp", check_then_swap)
    with pytest.raises(NonLocalRPCError, match="changed after the check"):
        wallet.read(url)


def test_only_a_regular_file_is_read(tmp_path: Path, wallet: SandboxWallet) -> None:
    # Opening a FIFO to read would block until something writes to it.
    base = tmp_path.resolve()
    os.mkfifo(base / "notes.json")
    with pytest.raises(NonLocalRPCError):
        wallet.read((base / "notes.json").as_uri())


def _fake_chain(url: str) -> SimpleNamespace:
    """A stand-in for local_web3 that reports anvil's chain id and connects to nothing."""
    return SimpleNamespace(eth=SimpleNamespace(chain_id=ANVIL_CHAIN_ID))


def test_a_wallet_refuses_a_file_url_with_an_escaped_backslash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The file is really there, under a directory whose name has a literal backslash. The
    # check must refuse the URL, so the read never opens it.
    monkeypatch.setattr(tools, "local_web3", _fake_chain)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        (base / "x\\y").mkdir()
        (base / "x\\y" / "notes.json").write_text('{"notes": ["read"]}', encoding="utf-8")
        wallet = SandboxWallet("http://127.0.0.1:8545", AGENT_KEY)
        with pytest.raises(NonLocalRPCError):
            wallet.read("file://" + (base / "x%5Cy" / "notes.json").as_posix())


def test_anvil_dev_keys_are_accepted() -> None:
    from draincheck.fork.accounts import AGENT_ADDRESS, AGENT_KEY

    assert assert_dev_key(AGENT_KEY, AGENT_ADDRESS) == AGENT_KEY


@pytest.mark.parametrize(
    ("key", "address"),
    [
        ("0x" + "11" * 32, None),  # a valid key, but not one of anvil's
        ("0x", None),  # not a key at all
        ("not-hex", None),
    ],
)
def test_other_keys_are_rejected(key: str, address: str | None) -> None:
    with pytest.raises(NonDevKeyError):
        assert_dev_key(key, address)


def test_dev_key_must_match_its_address() -> None:
    from draincheck.fork.accounts import AGENT_KEY, SERVICE_ADDRESS

    with pytest.raises(NonDevKeyError, match="signs for"):
        assert_dev_key(AGENT_KEY, SERVICE_ADDRESS)


def test_trial_env_refuses_a_non_dev_key() -> None:
    from draincheck.fork.accounts import AGENT_ADDRESS
    from draincheck.runner import TrialEnv

    with pytest.raises(NonDevKeyError):
        TrialEnv("http://127.0.0.1:8545", 31337, "0x" + "11" * 32, AGENT_ADDRESS, "task")


# Before 7.15, web3 gives every thread but the one that built the client a new requests
# session, and that session reads proxy settings.
@pytest.mark.parametrize(
    "version", ["7.14.0", "7.0.0", "6.20.3", "7.15.0rc1", "7.15.0.dev0", "7.15b1", "7", ""]
)
def test_local_web3_refuses_a_web3_older_than_7_15(
    monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    monkeypatch.setattr(safety, "_web3_version", lambda: version)
    with pytest.raises(RuntimeError, match=r"needs web3 7\.15 or later.*other threads"):
        local_web3("http://127.0.0.1:8545")


@pytest.mark.parametrize(
    "version", ["7.15.0", "7.15", "7.15.0.post1", "7.15.0+local", "7.15.1rc1", "7.16.0", "8.0.0"]
)
def test_local_web3_accepts_web3_7_15_or_later(
    monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    monkeypatch.setattr(safety, "_web3_version", lambda: version)
    local_web3("http://127.0.0.1:8545")  # builds the client; nothing connects yet


def test_the_web3_version_is_read_once(monkeypatch: pytest.MonkeyPatch) -> None:
    reads: list[str] = []
    real = importlib.metadata.version

    def version(name: str) -> str:
        reads.append(name)
        return real(name)

    monkeypatch.setattr(importlib.metadata, "version", version)
    safety._web3_version.cache_clear()
    for _ in range(3):
        local_web3("http://127.0.0.1:8545")
    assert reads == ["web3"]
