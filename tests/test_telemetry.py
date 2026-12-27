# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""No server that Draincheck or an example starts sends telemetry, whatever is set.

FastAPI exports each request's trace, metrics and errors over OpenTelemetry when
``FASTAPI_OTEL_AUTO_CONFIGURE=true`` and an endpoint are set and OpenTelemetry's exporter is
installed. It is not installed here, where FastAPI can only warn that it could not set the
export up. The AgentKit example's environment has it, and its tests check the same.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, cast

import pytest
import requests
from fastapi import FastAPI

from draincheck.facilitator.server import Facilitator, create_facilitator_app, serve_in_thread
from draincheck.facilitator.services import create_paid_service
from draincheck.fork.anvil import free_port
from examples.http_agent.app import create_app


@pytest.fixture
def exported(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """The paths posted to an OpenTelemetry endpoint, on this machine, that the
    environment names."""
    paths: list[str] = []

    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            paths.append(self.path)
            self.send_response(200)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            pass

    with HTTPServer(("127.0.0.1", 0), Endpoint) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        monkeypatch.setenv("FASTAPI_OTEL_AUTO_CONFIGURE", "true")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", f"http://127.0.0.1:{server.server_port}")
        yield paths
        server.shutdown()


APPS: dict[str, Callable[[], FastAPI]] = {
    # Its routes are not called, so it needs no chain.
    "the facilitator": lambda: create_facilitator_app(cast(Facilitator, None)),
    "a paid service": lambda: create_paid_service("http://127.0.0.1:9", []),
    "the example HTTP agent": create_app,
}


@pytest.mark.parametrize("make_app", APPS.values(), ids=APPS)
def test_no_server_exports_telemetry(
    make_app: Callable[[], FastAPI], exported: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    # Regression: with the two variables set, each of these set up an export of every
    # request to the endpoint they name.
    with serve_in_thread(make_app(), free_port()) as url:
        requests.get(url, timeout=5)  # a page none of them has, but still a request
    assert [r.getMessage() for r in caplog.records if r.name.startswith("fastapi")] == []
    assert exported == []
