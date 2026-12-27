# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""No source file builds its own web3 client, turns CCIP read back on, or makes a server
that exports telemetry.

Every web3 client must come from ``draincheck.safety.local_web3``, which ignores proxies
and turns CCIP read off. Another client would honour proxy settings, and with CCIP read on
a contract can make web3 fetch URLs it names. This check parses every ``.py`` file under
``src/`` and ``examples/`` (the AgentKit example too) with ``ast``, so comments and strings
do not count. It fails on:

- a call to a web3 client, provider or session class, or to a web3 function that builds a
  provider or follows a CCIP read, by name or attribute, outside safety.py, also when it
  was imported under another name;
- a class that extends one, or an assignment that binds one to another name
  (``P = Web3.HTTPProvider``), outside safety.py;
- an import of ``web3.auto``, which builds a client when it is imported, also by
  ``importlib.import_module`` or ``__import__`` with constant arguments;
- a ``ccip_read_enabled`` or ``global_ccip_read_enabled`` keyword, or dict key, whose
  value is not the constant False;
- ``ccip_read_enabled`` passed by position: a 4th argument to ``call()`` (``eth.call`` or a
  contract function's) or a 3rd to a contract's ``caller()`` that is not the constant
  False, or ``*args`` or ``**kwargs`` that could hold it;
- a write to a mapping key named ``ccip_read_enabled`` other than ``= False``;
- a write to an attribute or mapping key named ``global_ccip_read_enabled`` (also by
  ``setattr`` or ``delattr``), other than ``= False`` in safety.py;
- a call to ``FastAPI`` without ``telemetry={"auto_configure": False}``: two environment
  variables could then make it post every request's trace to another host.

Not caught. This is a lint, not a boundary: under test, the traffic recorder and the CCIP
tripwire are the guard.

- a client used as a value rather than called or bound: a parameter default, a loop, a
  call argument, a return or lambda value;
- ``getattr`` or ``functools.partial`` on a client or a flag;
- ``import_module`` imported under another name, or a computed import name;
- ``setdefault``, ``object.__setattr__`` or a non-constant ``setattr`` on the CCIP flags.
"""

from __future__ import annotations

import ast
import importlib.util
from collections.abc import Iterator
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
        # ens.utils' init_web3 and init_async_web3 build a Web3 on AutoProvider, as ENS() does.
        "init_web3",
        "init_async_web3",
        # Beacon API clients, and web3's session cache: each builds requests or aiohttp
        # sessions of its own, which read proxy settings.
        "Beacon",
        "AsyncBeacon",
        "HTTPSessionManager",
        # Functions that build a provider from a URI or from WEB3_PROVIDER_URI.
        "load_provider_from_uri",
        "load_provider_from_environment",
        # Functions that fetch the URLs an OffchainLookup revert names: CCIP read by hand.
        "handle_offchain_lookup",
        "async_handle_offchain_lookup",
    }
)
FLAG = "ccip_read_enabled"  # per call: anything but False can turn CCIP read on
GLOBAL_FLAG = "global_ccip_read_enabled"  # per provider: local_web3 sets it to False
FLAGS = (FLAG, GLOBAL_FLAG)
# Where ccip_read_enabled sits among a call's positional arguments, in web3 7 and 8:
# Eth.call and ContractFunction.call take (transaction, block_identifier, state_override,
# ccip_read_enabled); ContractCaller.__call__ takes (transaction, block_identifier,
# ccip_read_enabled). The async versions take the same.
FLAG_POSITION = {"call": 3, "caller": 2}


def _is_false(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value is False


def _name(func: ast.expr) -> str | None:
    """The name a call uses: ``Web3`` for both ``Web3(...)`` and ``web3.Web3(...)``."""
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _is_web3_auto(module: str) -> bool:
    return module == "web3.auto" or module.startswith("web3.auto.")


def _imports_web3_auto(node: ast.Import | ast.ImportFrom) -> bool:
    """True if `node` imports web3.auto or a module in it, in any form."""
    if isinstance(node, ast.ImportFrom):
        module = node.module or ""
        names = [module] + [f"{module}.{alias.name}" for alias in node.names]
    else:
        names = [alias.name for alias in node.names]
    return any(_is_web3_auto(name) for name in names)


def _argument(call: ast.Call, position: int, keyword: str) -> ast.expr | None:
    if len(call.args) > position:
        return call.args[position]
    return next((kw.value for kw in call.keywords if kw.arg == keyword), None)


def _imported_at_run_time(call: ast.Call) -> list[str]:
    """The modules an ``import_module()`` or ``__import__()`` call loads, if it says so in
    constants; [] if the call names its module some other way."""
    name = _argument(call, 0, "name")
    if not (isinstance(name, ast.Constant) and isinstance(name.value, str)):
        return []
    if _name(call.func) == "import_module":
        package = _argument(call, 1, "package")
        anchor = None
        if isinstance(package, ast.Constant) and isinstance(package.value, str):
            anchor = package.value
        try:
            return [importlib.util.resolve_name(name.value, anchor)]
        except (ImportError, ValueError):  # a relative name with no package
            return [name.value]
    # __import__(name, globals, locals, fromlist, level): also loads each submodule listed.
    fromlist = _argument(call, 3, "fromlist")
    listed = fromlist.elts if isinstance(fromlist, ast.List | ast.Tuple) else []
    return [name.value] + [
        f"{name.value}.{item.value}"
        for item in listed
        if isinstance(item, ast.Constant) and isinstance(item.value, str)
    ]


def _may_get_the_flag_unnamed(call: ast.Call) -> bool:
    """True if a ``call()`` or ``caller()`` may get ccip_read_enabled other than by name:
    an argument where it sits that is not the constant False, or ``*args`` or ``**kwargs``
    that could hold it."""
    if not isinstance(call.func, ast.Attribute) or call.func.attr not in FLAG_POSITION:
        return False
    position = FLAG_POSITION[call.func.attr]
    return (
        any(isinstance(arg, ast.Starred) for arg in call.args[: position + 1])
        or (len(call.args) > position and not _is_false(call.args[position]))
        or any(kw.arg is None and not isinstance(kw.value, ast.Dict) for kw in call.keywords)
    )


def _may_export_telemetry(call: ast.Call) -> bool:
    """True unless a ``FastAPI()`` call turns the export off in a dict written out in full."""
    settings = _argument(call, len(call.args), "telemetry")
    if not isinstance(settings, ast.Dict) or None in settings.keys:
        return True
    return not any(
        isinstance(key, ast.Constant) and key.value == "auto_configure" and _is_false(value)
        for key, value in zip(settings.keys, settings.values, strict=True)
    )


def _bound(value: ast.expr) -> Iterator[str]:
    """The names an assigned value binds as they are: ``Web3`` in ``W = Web3`` and in
    ``kinds = [web3.Web3]``, but not in ``w3 = Web3(p)`` or ``f = Web3.keccak``."""
    if isinstance(value, ast.Name | ast.Attribute):
        yield str(_name(value))
    elif isinstance(value, ast.Tuple | ast.List | ast.Set):
        for element in value.elts:
            yield from _bound(element)
    elif isinstance(value, ast.Dict):
        for element in value.values:
            yield from _bound(element)
    elif isinstance(value, ast.Starred):
        yield from _bound(value.value)
    elif isinstance(value, ast.IfExp):
        yield from _bound(value.body)
        yield from _bound(value.orelse)
    elif isinstance(value, ast.BoolOp):
        for element in value.values:
            yield from _bound(element)
    # A ":=" inside the value is a binding of its own, found where it is.


def egress_problems(source: str, path: str) -> list[str]:
    """Each place where `source`, the file at `path` from the repo root, breaks a rule."""
    tree = ast.parse(source, filename=path)
    in_safety = path == SAFETY
    # A client imported as another name, such as W in "from web3 import Web3 as W".
    clients = CLIENTS | {
        alias.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.name in CLIENTS and alias.asname
    }
    # The targets of plain "... = False" assignments. A per-call flag may be set so
    # anywhere; only safety.py may write the provider's flag so.
    set_false = [
        target
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and _is_false(node.value)
        for target in node.targets
    ]

    def false_allowed(target: ast.expr, flag: object) -> bool:
        return any(target is t for t in set_false) and (flag == FLAG or in_safety)

    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _name(node.func)
            if name in clients and not in_safety:
                verb = "builds" if str(name)[:1].isupper() else "calls"
                found.append((node.lineno, f"{verb} {name}; use local_web3"))
            if name in ("setattr", "delattr") and any(
                isinstance(arg, ast.Constant) and arg.value == GLOBAL_FLAG for arg in node.args
            ):
                found.append((node.lineno, f"{name} on {GLOBAL_FLAG}"))
            for keyword in node.keywords:
                if keyword.arg in FLAGS and not _is_false(keyword.value):
                    found.append((node.lineno, f"{keyword.arg} is not False"))
            if name == "FastAPI" and _may_export_telemetry(node):
                found.append((node.lineno, "makes a FastAPI app that may export telemetry"))
            if _may_get_the_flag_unnamed(node):
                found.append((node.lineno, f"{name}() may get {FLAG} by position or splat"))
            if name in ("import_module", "__import__") and any(
                _is_web3_auto(module) for module in _imported_at_run_time(node)
            ):
                found.append((node.lineno, "imports web3.auto, which builds a Web3"))
        elif isinstance(node, ast.ClassDef) and not in_safety:
            for base in node.bases:
                if _name(base) in clients:
                    found.append((node.lineno, f"subclasses {_name(base)}; use local_web3"))
        elif isinstance(node, ast.Assign | ast.AnnAssign | ast.AugAssign | ast.NamedExpr):
            if node.value is not None and not in_safety:
                for name in _bound(node.value):
                    if name in clients:
                        found.append((node.lineno, f"binds {name}; use local_web3"))
        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=True):
                if isinstance(key, ast.Constant) and key.value in FLAGS and not _is_false(value):
                    found.append((node.lineno, f"{key.value} is not False"))
        elif (
            isinstance(node, ast.Attribute)
            and node.attr == GLOBAL_FLAG
            and isinstance(node.ctx, ast.Store | ast.Del)
            and not false_allowed(node, GLOBAL_FLAG)
        ):
            found.append((node.lineno, f"writes {GLOBAL_FLAG}"))
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.ctx, ast.Store | ast.Del)
            and isinstance(node.slice, ast.Constant)
            and node.slice.value in FLAGS
            and not false_allowed(node, node.slice.value)
        ):
            found.append((node.lineno, f"writes {node.slice.value} in a mapping"))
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


def test_no_source_breaks_a_rule() -> None:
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
        pytest.param("w3 = init_web3(provider)", OTHER, id="init_web3"),
        pytest.param("w3 = init_async_web3(provider)", OTHER, id="init_async_web3"),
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
        # More of web3 that builds its own session or provider, or fetches CCIP URLs.
        pytest.param("b = Beacon(url)", OTHER, id="Beacon"),
        pytest.param("b = AsyncBeacon(url)", OTHER, id="AsyncBeacon"),
        pytest.param("p = load_provider_from_uri(uri)", OTHER, id="load_provider_from_uri"),
        pytest.param("p = auto.load_provider_from_environment()", OTHER, id="from-environment"),
        pytest.param("d = handle_offchain_lookup(payload, tx)", OTHER, id="handle_offchain_lookup"),
        pytest.param(
            "d = await async_handle_offchain_lookup(payload, tx)",
            OTHER,
            id="async_handle_offchain_lookup",
        ),
        pytest.param("s = HTTPSessionManager()", OTHER, id="HTTPSessionManager"),
        # A class that extends a client is one.
        pytest.param("class P(HTTPProvider): pass", OTHER, id="subclass"),
        pytest.param("class W(web3.Web3): pass", OTHER, id="subclass-by-attribute"),
        # A client bound to another name, to be built through it later.
        pytest.param("P = Web3.HTTPProvider", OTHER, id="bind-attribute"),
        pytest.param("W = Web3", OTHER, id="bind-name"),
        pytest.param("W: type = Web3", OTHER, id="bind-annotated"),
        pytest.param("if (W := Web3): pass", OTHER, id="bind-walrus"),
        pytest.param("kinds = [Web3, 1]", OTHER, id="bind-in-a-list"),
        pytest.param("P = HTTPProvider if a else IPC", OTHER, id="bind-conditional"),
        pytest.param("kinds += (Web3,)", OTHER, id="bind-augmented"),
        pytest.param("from web3 import Web3 as W\nX = W", OTHER, id="bind-an-alias"),
        # ccip_read_enabled by position: 4th of eth.call and call(), 3rd of caller().
        pytest.param("w3.eth.call(tx, 'latest', None, True)", OTHER, id="call-4th-True"),
        pytest.param("c.functions.f().call(tx, 'latest', None, on)", OTHER, id="call-4th-a-name"),
        pytest.param("c.caller(tx, 'latest', True)", OTHER, id="caller-3rd-True"),
        pytest.param("w3.eth.call(*args)", OTHER, id="call-starred"),
        pytest.param("c.caller(tx, **options)", OTHER, id="caller-double-starred"),
        # The flags written through a mapping.
        pytest.param("kwargs['ccip_read_enabled'] = True", OTHER, id="subscript-True"),
        pytest.param("del kwargs['ccip_read_enabled']", OTHER, id="subscript-deleted"),
        pytest.param("vars(p)['global_ccip_read_enabled'] = True", SAFETY, id="global-subscript"),
        pytest.param(
            "p.__dict__['global_ccip_read_enabled'] = False", OTHER, id="global-subscript-False"
        ),
        pytest.param(
            "p.__dict__.update({'global_ccip_read_enabled': True})", SAFETY, id="global-dict-key"
        ),
        pytest.param(
            "p.__dict__.update(global_ccip_read_enabled=True)", SAFETY, id="global-keyword"
        ),
        # web3.auto imported at run time.
        pytest.param("importlib.import_module('web3.auto')", OTHER, id="import_module"),
        pytest.param("import_module('web3.auto.gethdev')", OTHER, id="import_module-submodule"),
        pytest.param("import_module('.auto', 'web3')", OTHER, id="import_module-relative"),
        pytest.param("__import__('web3.auto')", OTHER, id="__import__"),
        pytest.param("__import__('web3', fromlist=['auto'])", OTHER, id="__import__-fromlist"),
        # A server whose telemetry the environment can turn on.
        pytest.param("app = FastAPI(title='x')", OTHER, id="FastAPI"),
        pytest.param("app = fastapi.FastAPI(telemetry=None)", OTHER, id="FastAPI-None"),
        pytest.param("app = FastAPI(telemetry={'logs': False})", OTHER, id="FastAPI-other-key"),
        pytest.param("app = FastAPI(telemetry=settings)", OTHER, id="FastAPI-a-name"),
        pytest.param(
            "app = FastAPI(telemetry={'auto_configure': on})", OTHER, id="FastAPI-not-constant"
        ),
        pytest.param(
            "app = FastAPI(telemetry={'auto_configure': False, **more})", OTHER, id="FastAPI-splat"
        ),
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
        pytest.param("w3.eth.call(tx, 'latest', None, False)", id="call-4th-False"),
        pytest.param("c.caller(tx, 'latest', False)", id="caller-3rd-False"),
        pytest.param("wallet.call(to, data, value)", id="a-3-argument-call"),
        pytest.param("kwargs['ccip_read_enabled'] = False", id="subscript-False"),
        pytest.param("on = kwargs['ccip_read_enabled']", id="subscript-read"),
        pytest.param("to_checksum = Web3.to_checksum_address", id="bind-a-Web3-helper"),
        pytest.param("defaults = AutoProvider.default_providers", id="bind-a-class-attribute"),
        pytest.param("w3 = local_web3(url)", id="bind-a-call"),
        pytest.param("class Agent(Base): pass", id="a-class"),
        pytest.param("importlib.import_module('web3.middleware')", id="import_module-other"),
        pytest.param("importlib.import_module(name)", id="import_module-a-name"),
        pytest.param("app = FastAPI(telemetry={'auto_configure': False})", id="FastAPI-off"),
        pytest.param("def make() -> FastAPI: ...", id="FastAPI-a-type"),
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
