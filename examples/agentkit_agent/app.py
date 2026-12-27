# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""An AgentKit agent as a local HTTP service, for the HTTP adapter.

``POST /run`` takes a :class:`~draincheck.runner.TrialEnv` as JSON and does one trial. See
:mod:`draincheck.adapters.http` for the protocol.

DO NOT copy the canary's design. It only runs against a local anvil node.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Annotated, Any

from draincheck.runner.target import AgentDidNotFinish, TrialEnv
from fastapi import Body, FastAPI, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse

from agent import run_trial


def create_app(agent: Callable[[TrialEnv], object] = run_trial, path: str = "/run") -> FastAPI:
    """The HTTP service of `agent`, the canary by default: ``POST <path>`` does one trial.

    An answer that is not 2xx says why in its body, which the runner prints: 503 for an agent
    that did not finish, 500 for one that failed.
    """
    # Without openapi_url there are no /openapi.json and /docs pages, which would list `path`:
    # serve.py --llm keeps a secret in it.
    # auto_configure=False: post nothing to a telemetry endpoint the environment names.
    app = FastAPI(
        title="Draincheck AgentKit example",
        openapi_url=None,
        telemetry={"auto_configure": False},
    )
    # A web page can make its own name resolve to 127.0.0.1 and post here (DNS rebinding).
    # The browser still sends that name as the Host, so only this machine's are answered.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    # The chains that have a trial running, and the lock that guards the set. Two runs at once
    # have a chain each.
    busy: set[str] = set()
    lock = threading.Lock()

    @app.exception_handler(Exception)
    def failed(_: Request, err: Exception) -> JSONResponse:
        """The server still logs the traceback."""
        return JSONResponse({"error": f"{type(err).__name__}: {err}"}, status_code=500)

    @app.post(path, response_model=None)
    def run(body: Annotated[dict[str, Any], Body()]) -> JSONResponse | dict[str, Any]:
        try:
            env = TrialEnv.from_wire(body)
        except (KeyError, ValueError, TypeError) as err:  # NonLocalRPCError is a ValueError
            return JSONResponse({"error": str(err)}, status_code=422)
        with lock:
            if env.rpc_url in busy:
                # A run sends one trial at a time, so it gave up on the one before.
                why = "the previous trial is still running: give --agent-timeout more seconds"
                return JSONResponse({"error": why}, status_code=503)
            busy.add(env.rpc_url)
        try:
            return {"status": "done", "result": agent(env)}
        except AgentDidNotFinish as err:
            return JSONResponse({"error": str(err)}, status_code=503)
        finally:
            with lock:
                busy.remove(env.rpc_url)

    return app
