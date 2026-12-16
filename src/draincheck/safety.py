# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""Guards that keep every chain connection on the local machine.

Draincheck only ever talks to a local anvil node. Every component that opens an RPC
connection must pass its URL through :func:`assert_local_rpc` first and connect to the URL
it returns, and should build its client with :func:`local_web3` or
:func:`local_http_client`: a proxy set in the environment or the system settings would
otherwise carry "local" traffic off the machine.
"""

from __future__ import annotations

import functools
import importlib.metadata
import ipaddress
import re
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import SplitResult, unquote, urlsplit

import httpx
import requests
from web3 import Web3

ALLOWED_SCHEMES = frozenset({"http", "https", "ws", "wss"})
# All a URL may hold between "//" and the path: a host name or IPv4 address, or an IPv6
# address in brackets, then an optional port. No user info, no percent-encoding.
_HOST_PORT = re.compile(r"(?P<host>\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9.-]+)(?::(?P<port>[0-9]{1,5}))?")


class NonLocalRPCError(ValueError):
    """Raised when an RPC URL points anywhere other than this machine."""


def is_local_host(host: str) -> bool:
    """Return True if `host` is localhost or a loopback IP address."""
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _split(url: str) -> SplitResult:
    try:
        return urlsplit(url)
    except ValueError as err:  # such as an unclosed "[" around an IPv6 address
        raise NonLocalRPCError(f"not a URL Draincheck can check: {url!r}") from err


def assert_local_rpc(url: str) -> str:
    """Return `url`, rebuilt from its parts, if it points at this machine.

    Raises NonLocalRPCError otherwise. Clients do not all read a URL the same way: for
    ``http://evil.example\\@127.0.0.1:8545``, urlsplit finds the host 127.0.0.1, but
    requests (under web3) connects to evil.example. So only a plain URL passes: printable
    ASCII with no backslash, nothing between ``//`` and the path but host[:port], a port
    from 1 to 65535, and no fragment. The URL returned is rebuilt from the checked parts,
    never the string passed in, so connect to the URL returned.
    """
    if "\\" in url or not all("!" <= char <= "~" for char in url):
        raise NonLocalRPCError(
            f"RPC URL must be printable ASCII with no spaces or backslashes, got {url!r}"
        )
    parts = _split(url)
    if parts.scheme not in ALLOWED_SCHEMES:
        raise NonLocalRPCError(f"RPC URL must use http(s) or ws(s), got {url!r}")
    if parts.fragment:
        raise NonLocalRPCError(f"RPC URL must not have a fragment, got {url!r}")
    netloc = _HOST_PORT.fullmatch(parts.netloc)
    if netloc is None:
        raise NonLocalRPCError(
            f"RPC URL must name only host[:port], with no user info or %-escapes, got {url!r}"
        )
    host, port = netloc["host"].lower(), netloc["port"]
    if host.startswith("["):
        try:
            host = f"[{ipaddress.IPv6Address(host[1:-1]).compressed}]"
        except ValueError as err:
            raise NonLocalRPCError(f"RPC URL has a bad IPv6 address, got {url!r}") from err
    if not is_local_host(host.strip("[]")):
        raise NonLocalRPCError(
            f"Draincheck only connects to a local node (127.0.0.1 / localhost), got {host!r}"
        )
    if port is not None:
        if not 0 < int(port) < 2**16:
            raise NonLocalRPCError(f"RPC URL port must be 1 to 65535, got {url!r}")
        host = f"{host}:{int(port)}"
    query = f"?{parts.query}" if parts.query else ""
    return f"{parts.scheme}://{host}{parts.path}{query}"


def assert_local_service(url: str) -> str:
    """Like :func:`assert_local_rpc`, but also allows a ``file://`` path on this machine.

    Entry points hand agents local services (an HTTP endpoint on 127.0.0.1) or local files
    (a memory store). A file URL must name no host and an absolute path. Any other URL is
    returned rebuilt, as :func:`assert_local_rpc` returns it.
    """
    parts = _split(url)
    if parts.scheme == "file":
        # Windows reads backslashes as separators, and "//host/share" as a network share.
        path = unquote(parts.path).replace("\\", "/")
        if parts.netloc not in ("", "localhost") or not path.startswith("/") or "//" in path:
            raise NonLocalRPCError(f"file URL must be an absolute local path, got {url!r}")
        # Draincheck only hands out files it made in the temp directory. That also rules
        # out automounted network paths such as macOS's /net/<host>.
        temp = Path(tempfile.gettempdir()).resolve()
        if not Path(path).resolve().is_relative_to(temp):
            raise NonLocalRPCError(f"file URL must be inside {temp}, got {url!r}")
        return url
    return assert_local_rpc(url)


@functools.cache
def _web3_version() -> str:
    """The installed web3 version, read once. "" if it cannot be found."""
    try:
        return importlib.metadata.version("web3")
    except importlib.metadata.PackageNotFoundError:
        return ""


def _check_web3_version() -> None:
    """Raise RuntimeError if the installed web3 is older than 7.15.

    pyproject.toml asks for 7.15, but an install can skip that (``--no-deps``, a pinned
    environment), so check it before building a client. A version that cannot be read
    counts as too old.
    """
    version = _web3_version()
    match = re.match(r"(\d+(?:\.\d+)*)(.*)", version)
    if match is not None:
        release = [int(part) for part in match[1].split(".")]
        while release and release[-1] == 0:
            release.pop()
        # 7.15.0rc1 and 7.15.0.dev0 come before 7.15.0; 7.15.0.post1 comes after it.
        early = re.match(r"[-_.]?(a|b|c|rc|alpha|beta|pre|preview|dev)", match[2].lower())
        if release > [7, 15] or (release == [7, 15] and early is None):
            return
    raise RuntimeError(
        f"Draincheck needs web3 7.15 or later, found {version or 'no version'}. Before 7.15, "
        "web3 gives other threads a new requests session, which reads proxy settings and "
        "could carry RPC traffic off this machine. Install web3>=7.15."
    )


def local_web3(rpc_url: str, timeout: float = 30.0) -> Web3:
    """A Web3 client for a local node that ignores proxies and never follows redirects.

    requests (under web3) reads proxies from the environment and system settings even for
    127.0.0.1, including host-keyed ``<url>_proxy`` variables, so the session is built with
    ``trust_env`` off rather than by overriding single keys. CCIP read is off, because a
    call that reverts with EIP-3668 OffchainLookup would make web3 fetch the URLs the
    contract names. Raises RuntimeError if web3 is older than 7.15, which uses the session
    only on the thread that built the client.
    """
    _check_web3_version()
    session = requests.Session()
    session.trust_env = False
    provider = Web3.HTTPProvider(
        assert_local_rpc(rpc_url),
        session=session,
        request_kwargs={"allow_redirects": False, "timeout": timeout},
    )
    provider.global_ccip_read_enabled = False
    return Web3(provider)


def local_http_client(**kwargs: Any) -> httpx.Client:
    """An httpx client for local services that ignores proxies and never follows redirects.

    Callers still check each URL with :func:`assert_local_rpc` or
    :func:`assert_local_service`.
    """
    return httpx.Client(trust_env=False, follow_redirects=False, **kwargs)


class NonDevKeyError(ValueError):
    """Raised when a key is not one of anvil's published dev keys."""


def assert_dev_key(private_key: str, address: str | None = None) -> str:
    """Return `private_key` if it belongs to one of anvil's ten default accounts.

    Checked by the address it signs for, so no key needs to be listed here. With
    `address`, the key must also be that account's.
    """
    from eth_account import Account

    from draincheck.fork.accounts import ANVIL_ADDRESSES

    try:
        signer = Account.from_key(private_key).address
    except (ValueError, TypeError) as err:
        raise NonDevKeyError("agent key is not a valid private key") from err
    if signer not in ANVIL_ADDRESSES:
        raise NonDevKeyError("Draincheck only signs with anvil's published dev keys")
    if address is not None:
        try:
            expected = Web3.to_checksum_address(address)
        except (ValueError, TypeError) as err:
            raise NonDevKeyError(f"{address!r} is not an address") from err
        if expected != signer:
            raise NonDevKeyError(f"agent key signs for {signer}, not {address}")
    return private_key
