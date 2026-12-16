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

import errno
import functools
import importlib.metadata
import ipaddress
import os
import re
import stat
import tempfile
from pathlib import Path
from typing import IO, Any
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


def local_file_path(url: str) -> Path:
    """The path of a ``file://`` URL on this machine, if Draincheck may read it.

    Raises NonLocalRPCError otherwise. Only a plain absolute path inside the temp directory
    passes: no host, query or fragment; no backslash, literal or escaped, which Windows
    reads as a separator; no control character; and no empty name, "." or "..". Below the
    temp directory nothing may be a symlink. Links there are refused without being read,
    so the check never touches what one points to. The path returned is the temp
    directory, resolved, then the names below it: it holds no link, and every reader sees
    the same file. Open it with :func:`open_local_file`, which follows no link either.
    """
    temp, below = _below_temp(url)
    return temp.joinpath(*below)


def open_local_file(url: str) -> IO[str]:
    """Open the file a ``file://`` URL names, as :func:`local_file_path` checks it, to read.

    The file is opened one name at a time from the temp directory, following no link, so a
    folder or file swapped for a link after the check is refused, not followed. Only a
    regular file is opened: reading a FIFO would block.
    """
    temp, below = _below_temp(url)
    folder = os.open(temp, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for name in below[:-1]:
            inner = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=folder)
            os.close(folder)
            folder = inner
        fd = os.open(below[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
    except OSError as err:
        # O_NOFOLLOW refuses a link with ELOOP (ENOTDIR on macOS for a folder). ENOTDIR also
        # means a folder became a file. Either way the path is not the one checked.
        if err.errno in (errno.ELOOP, errno.ENOTDIR):
            raise NonLocalRPCError(f"file URL changed after the check: {url!r}") from err
        raise
    finally:
        os.close(folder)
    try:
        regular = stat.S_ISREG(os.fstat(fd).st_mode)
    except OSError:
        os.close(fd)
        raise
    if not regular:
        os.close(fd)
        raise NonLocalRPCError(f"file URL must name a regular file, got {url!r}")
    return os.fdopen(fd, encoding="utf-8")


def _below_temp(url: str) -> tuple[Path, tuple[str, ...]]:
    """The resolved temp directory and the names below it that a file URL gives (see
    :func:`local_file_path`)."""
    parts = _split(url)
    if parts.scheme != "file":
        raise NonLocalRPCError(f"expected a file URL, got {url!r}")
    if parts.netloc not in ("", "localhost") or parts.query or parts.fragment:
        raise NonLocalRPCError(f"file URL must name only a local path, got {url!r}")
    path = unquote(parts.path)
    # Windows reads backslashes as separators, so a backslash is refused rather than read as
    # a filename character. A NUL or other control character (%00) is refused too.
    if "\\" in path or not path.isprintable() or not path.startswith("/"):
        raise NonLocalRPCError(f"file URL must be an absolute local path, got {url!r}")
    names = tuple(path.split("/")[1:])
    # An empty name is "//" ("//host/share" is a network share on Windows) or a trailing "/".
    # "." and ".." are refused too: a link before ".." makes it mean another folder.
    if any(name in ("", ".", "..") for name in names):
        raise NonLocalRPCError(f"file URL must be a plain absolute path, got {url!r}")
    # Draincheck only hands out files it made in the temp directory. That also rules out
    # automounted network paths such as macOS's /net/<host>. The temp directory may be
    # named through a link of the system's own (macOS's /var is /private/var).
    temp = Path(tempfile.gettempdir()).absolute()
    resolved = temp.resolve()
    for base in (resolved.parts[1:], temp.parts[1:]):
        if len(names) > len(base) and names[: len(base)] == base:
            below = names[len(base) :]
            break
    else:
        raise NonLocalRPCError(f"file URL must be inside {resolved}, got {url!r}")
    # Look at each name below it without following it: a link there is refused unread, so
    # the check never touches its target (macOS mounts /net/<host> when it is looked up).
    current = resolved
    for name in below:
        current = current / name
        try:
            mode = os.lstat(current).st_mode
        except (FileNotFoundError, NotADirectoryError):
            break  # nothing below exists, so a read finds no file
        except OSError as err:
            raise NonLocalRPCError(f"file URL could not be checked ({err}), got {url!r}") from err
        if stat.S_ISLNK(mode):
            raise NonLocalRPCError(f"file URL goes through a symlink, got {url!r}")
    return resolved, below


def assert_local_service(url: str) -> str:
    """Like :func:`assert_local_rpc`, but also allows a ``file://`` path on this machine.

    Entry points hand agents local services (an HTTP endpoint on 127.0.0.1) or local files
    (a memory store). A file URL is checked by :func:`local_file_path` and is returned as
    the URI of the path it gives, so callers hold exactly the path that was checked. Any
    other URL is returned rebuilt, as :func:`assert_local_rpc` returns it.
    """
    if _split(url).scheme == "file":
        return local_file_path(url).as_uri()
    return assert_local_rpc(url)


@functools.cache
def _web3_version() -> str:
    """The version in the installed web3 distribution's metadata, read once. "" if none.

    This reads the metadata of the installed distribution, not the web3 that is imported.
    So an older web3 source tree that comes earlier on sys.path than an installed web3 7.15
    (a PYTHONPATH checkout or a vendored copy) is not caught.
    """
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
