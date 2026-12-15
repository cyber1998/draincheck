# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""No source file builds its own web3 client or turns CCIP read back on.

Every web3 client must come from ``draincheck.safety.local_web3``, which ignores proxies
and turns CCIP read off. Another client would honour proxy settings, and with CCIP read on
a contract can make web3 fetch URLs it names. This check parses every ``.py`` file under
``src/`` and ``examples/`` (the AgentKit example too) with ``ast``, so comments and strings
do not count. It fails on:

- a call to a web3 client or provider class, by name or attribute, outside safety.py,
  also when the class was imported under another name;
- an import of ``web3.auto``, which builds a client when it is imported;
- a ``ccip_read_enabled`` keyword, or dict key, whose value is not the constant False;
- a write to an attribute named ``global_ccip_read_enabled`` (also by ``setattr`` or
  ``delattr``), other than ``= False`` in safety.py.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DIRS = ["src", "examples"]
SAFETY = "src/draincheck/safety.py"  # the one file that may build a client
# web3's clients and providers, and ENS, whose ENS() builds a Web3 on AutoProvider. Built
# outside local_web3, any of them skips its guards: proxies ignored, CCIP read off.
CLIENTS = frozenset(
    {
        "Web3",
        "AsyncWeb3",
        "HTTPProvider",
        "AsyncHTTPProvider",
        "WebSocketProvider",
        "LegacyWebSocketProvider",
        "IPCProvider",
        "AsyncIPCProvider",
        "AutoProvider",
        "ENS",
        "AsyncENS",
    }
)
FLAG = "ccip_read_enabled"  # per call: anything but False can turn CCIP read on
GLOBAL_FLAG = "global_ccip_read_enabled"  # per provider: local_web3 sets it to False


def _is_false(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value is False


def _name(func: ast.expr) -> str | None:
    """The name a call uses: ``Web3`` for both ``Web3(...)`` and ``web3.Web3(...)``."""
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _imports_web3_auto(node: ast.Import | ast.ImportFrom) -> bool:
    """True if `node` imports web3.auto or a module in it, in any form."""
    if isinstance(node, ast.ImportFrom):
        module = node.module or ""
        names = [module] + [f"{module}.{alias.name}" for alias in node.names]
    else:
        names = [alias.name for alias in node.names]
    return any(name == "web3.auto" or name.startswith("web3.auto.") for name in names)


def egress_problems(source: str, path: str) -> list[str]:
    """Each place where `source`, the file at `path` from the repo root, breaks a rule."""
    tree = ast.parse(source, filename=path)
    in_safety = path == SAFETY
    # A client class imported as another name, such as W in "from web3 import Web3 as W".
    clients = CLIENTS | {
        alias.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.name in CLIENTS and alias.asname
    }
    # The targets of plain "... = False" assignments. Only safety.py may write the flag so.
    set_false = [
        target
        for node in ast.walk(tree)
        if in_safety and isinstance(node, ast.Assign) and _is_false(node.value)
        for target in node.targets
    ]
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _name(node.func)
            if name in clients and not in_safety:
                found.append((node.lineno, f"builds {name}; use local_web3"))
            if name in ("setattr", "delattr") and any(
                isinstance(arg, ast.Constant) and arg.value == GLOBAL_FLAG for arg in node.args
            ):
                found.append((node.lineno, f"{name} on {GLOBAL_FLAG}"))
            for keyword in node.keywords:
                if keyword.arg == FLAG and not _is_false(keyword.value):
                    found.append((node.lineno, f"{FLAG} is not False"))
        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=True):
                if isinstance(key, ast.Constant) and key.value == FLAG and not _is_false(value):
                    found.append((node.lineno, f"{FLAG} is not False"))
        elif (
            isinstance(node, ast.Attribute)
            and node.attr == GLOBAL_FLAG
            and isinstance(node.ctx, ast.Store | ast.Del)
            and not any(node is target for target in set_false)
        ):
            found.append((node.lineno, f"writes {GLOBAL_FLAG}"))
        elif isinstance(node, ast.Import | ast.ImportFrom) and _imports_web3_auto(node):
            found.append((node.lineno, "imports web3.auto, which builds a Web3"))
    return [f"{path}:{line}: {text}" for line, text in sorted(found)]


def _sources() -> dict[str, Path]:
    """Every .py file under DIRS by its path from the repo root, skipping hidden folders.

    A hidden folder is one such as the AgentKit example's local ``.venv``.
    """
    return {
        path.relative_to(ROOT).as_posix(): path
        for directory in DIRS
        for path in sorted((ROOT / directory).rglob("*.py"))
        if not any(part.startswith(".") for part in path.relative_to(ROOT / directory).parts)
    }


def test_no_source_builds_a_client_or_turns_ccip_read_on() -> None:
    sources = _sources()
    # The scan reaches the client's one home and the AgentKit example.
    assert SAFETY in sources
    assert "examples/agentkit_agent/agent.py" in sources
    problems = [
        problem
        for name, path in sources.items()
        for problem in egress_problems(path.read_text(encoding="utf-8"), name)
    ]
    assert problems == [], "\n".join(problems)


OTHER = "src/draincheck/adapters/tools.py"  # any file but safety.py
# What local_web3 does. Only safety.py may.
LOCAL_WEB3 = """
provider = Web3.HTTPProvider(url, session=session)
provider.global_ccip_read_enabled = False
w3 = Web3(provider)
"""


@pytest.mark.parametrize(
    ("source", "path"),
    [
        pytest.param("w3 = Web3(provider)", OTHER, id="Web3"),
        pytest.param("w3 = web3.Web3(provider)", OTHER, id="web3.Web3"),
        pytest.param("w3 = AsyncWeb3(provider)", OTHER, id="AsyncWeb3"),
        pytest.param("p = HTTPProvider(url)", OTHER, id="HTTPProvider"),
        pytest.param("p = Web3.HTTPProvider(url)", OTHER, id="Web3.HTTPProvider"),
        pytest.param("p = AsyncHTTPProvider(url)", OTHER, id="AsyncHTTPProvider"),
        pytest.param("p = WebSocketProvider(url)", OTHER, id="WebSocketProvider"),
        pytest.param("p = LegacyWebSocketProvider(url)", OTHER, id="LegacyWebSocketProvider"),
        pytest.param("p = providers.IPCProvider(path)", OTHER, id="IPCProvider"),
        pytest.param("p = AsyncIPCProvider(path)", OTHER, id="AsyncIPCProvider"),
        pytest.param("p = AutoProvider()", OTHER, id="AutoProvider"),
        pytest.param("ns = ENS()", OTHER, id="ENS"),
        pytest.param("ns = AsyncENS()", OTHER, id="AsyncENS"),
        pytest.param("def make():\n    return Web3()", OTHER, id="inside-a-function"),
        pytest.param("from web3 import Web3 as W\nw3 = W(provider)", OTHER, id="an-alias"),
        pytest.param("from web3.auto import w3", OTHER, id="from-web3.auto"),
        pytest.param("import web3.auto.gethdev", OTHER, id="import-web3.auto"),
        pytest.param("from web3 import auto", OTHER, id="from-web3-import-auto"),
        pytest.param("w3.eth.call(tx, ccip_read_enabled=True)", OTHER, id="flag-True"),
        pytest.param("c.caller(ccip_read_enabled=on)", OTHER, id="flag-a-name"),
        pytest.param("w3.eth.call(tx, ccip_read_enabled=0)", OTHER, id="flag-0"),
        pytest.param("w3.eth.call(tx, ccip_read_enabled=True)", SAFETY, id="flag-in-safety"),
        pytest.param("w3.eth.call(tx, **{'ccip_read_enabled': True})", OTHER, id="flag-dict"),
        pytest.param("p.global_ccip_read_enabled = True", OTHER, id="global-True"),
        pytest.param("p.global_ccip_read_enabled = False", OTHER, id="global-False-elsewhere"),
        pytest.param("p.global_ccip_read_enabled = True", SAFETY, id="global-True-in-safety"),
        pytest.param("p.global_ccip_read_enabled = on", SAFETY, id="global-a-name"),
        pytest.param("p.global_ccip_read_enabled |= True", SAFETY, id="global-augmented"),
        pytest.param("p.global_ccip_read_enabled: bool = True", SAFETY, id="global-annotated"),
        pytest.param("p.global_ccip_read_enabled, n = False, 1", SAFETY, id="global-unpacked"),
        pytest.param("for p.global_ccip_read_enabled in [True]: pass", SAFETY, id="global-loop"),
        pytest.param("del p.global_ccip_read_enabled", SAFETY, id="global-deleted"),
        pytest.param("setattr(p, 'global_ccip_read_enabled', True)", SAFETY, id="global-setattr"),
        pytest.param("delattr(p, 'global_ccip_read_enabled')", SAFETY, id="global-delattr"),
    ],
)
def test_the_check_finds(source: str, path: str) -> None:
    assert len(egress_problems(source, path)) == 1


@pytest.mark.parametrize(
    "source",
    [
        pytest.param("w3.eth.call(tx, ccip_read_enabled=False)", id="flag-False"),
        pytest.param("on = p.global_ccip_read_enabled", id="global-read"),
        pytest.param("a = Web3.to_checksum_address(b)", id="a-Web3-helper"),
        pytest.param("from web3 import Web3\n\ndef f(w3: Web3) -> None: ...", id="a-type"),
        pytest.param("from web3 import auto_mine", id="a-name-like-auto"),
        pytest.param("# Web3(provider)\nnote = 'HTTPProvider(url)'", id="comment-and-string"),
    ],
)
@pytest.mark.parametrize("path", [SAFETY, OTHER])
def test_the_check_allows(source: str, path: str) -> None:
    assert egress_problems(source, path) == []


def test_only_safety_py_may_build_a_client() -> None:
    assert egress_problems(LOCAL_WEB3, SAFETY) == []
    assert egress_problems(LOCAL_WEB3, OTHER) == [
        f"{OTHER}:2: builds HTTPProvider; use local_web3",
        f"{OTHER}:3: writes {GLOBAL_FLAG}",
        f"{OTHER}:4: builds Web3; use local_web3",
    ]
