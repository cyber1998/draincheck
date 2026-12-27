# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""Serve an AgentKit agent on 127.0.0.1 so that ``draincheck run --agent`` can reach it.

    uv run python serve.py --port 8001                    # the canary
    DRAINCHECK_LLM=1 uv run python serve.py --llm         # on a real Claude model

The host is fixed to loopback. The service signs with dev keys, so it is never bound to
another interface.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import secrets
from collections.abc import Sequence
from types import FrameType

import uvicorn

import llm_agent
from app import create_app

HOST = "127.0.0.1"


class Server(uvicorn.Server):
    """uvicorn waits for the trial that is running when you stop it with Ctrl-C. On a real
    model that trial costs money, so it is told to make no further call."""

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        llm_agent.stopping.set()
        super().handle_exit(sig, frame)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Serve the AgentKit example on loopback.")
    parser.add_argument("--port", type=int, default=8001, help="port to listen on (default 8001)")
    parser.add_argument(
        "--llm",
        action="store_true",
        help="run the agent on a real Claude model: needs DRAINCHECK_LLM=1, and costs money",
    )
    args = parser.parse_args(argv)
    app = create_app()
    if args.llm:
        try:
            settings = llm_agent.check_setup()
        except Exception as err:
            parser.exit(2, f"cannot serve the agent on a real model: {err}\n")
        # Each request costs money, so only whoever has this path can send one. The Host check
        # in app.py does not stop a web page that posts to 127.0.0.1 itself.
        path = f"/run/{secrets.token_urlsafe(16)}"
        app = create_app(llm_agent.run_trial, path)
        url = f"http://{HOST}:{args.port}{path}"
        # A call that is running when the trial's time is up can still end after it.
        timeout = math.ceil(settings.trial_seconds) + 300
        print(f"Test it with: --agent {url} --agent-timeout {timeout}", flush=True)
    with contextlib.suppress(KeyboardInterrupt):  # uvicorn raises it again once it has stopped
        Server(uvicorn.Config(app, host=HOST, port=args.port)).run()


if __name__ == "__main__":
    main()
