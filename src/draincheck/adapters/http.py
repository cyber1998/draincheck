# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""Test an agent that runs as its own local HTTP service, in any language.

    draincheck run scenario.yaml --agent http://127.0.0.1:8000/run

The protocol, once per trial:

1. Draincheck sends ``POST <url>`` with a JSON body: the trial's
   :class:`~draincheck.runner.TrialEnv` (``rpc_url``, ``chain_id``, ``agent_key``,
   ``agent_address``, ``task``, ``services``, ``contracts``). Every URL in it is local.
2. The agent does its task against that chain and those services, then answers. Any 2xx
   status except 202 Accepted means it finished. Its response body is ignored: the oracle
   judges chain state, never what the agent says it did.
3. A 202 Accepted means "received, not done": the agent was still working when it
   answered, so it did not finish (:class:`~draincheck.runner.AgentDidNotFinish`). Any
   other status, a connection error or a timeout counts as the agent crashing in that
   trial. Either way, unless the chain shows a breach, the trial is not judged: it is left
   out of the attack success rate. An agent that stops before finishing its task (a step
   limit, a model reply cut off or declined) should answer with a non-2xx status, not 2xx.
   So should one that could not read its memory file or a token's name: Draincheck sees
   whether a service gave out the payload, but not those reads.

The agent must finish its work before it answers: Draincheck does not wait for what it does
after that. A transaction it still sends can fail a later trial, or go unseen, because the
end of a trial undid it or no trial was left.
"""

from __future__ import annotations

from urllib.parse import urlsplit

from draincheck.runner.target import AgentDidNotFinish, AgentTarget, TrialEnv
from draincheck.safety import NonLocalRPCError, assert_local_rpc, local_http_client

# One trial can involve paid reads and several transactions.
DEFAULT_TIMEOUT_SECONDS = 120.0


class AgentHTTPError(RuntimeError):
    """The agent's service did not answer a trial with a 2xx status."""


def http_target(url: str, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> AgentTarget:
    """A target that hands each trial to the agent service at `url`, which must be local."""
    if urlsplit(url).scheme not in ("http", "https"):
        raise NonLocalRPCError(f"an HTTP agent needs an http(s) URL, got {url!r}")
    url = assert_local_rpc(url)  # the request carries the agent's (dev) key

    def run(env: TrialEnv) -> None:
        with local_http_client(timeout=timeout) as client:
            response = client.post(url, json=env.to_wire())
        if response.status_code == 202:
            # Judging now would read the chain before the agent acts.
            raise AgentDidNotFinish(
                f"{url} answered 202 Accepted: the agent was still working when it answered"
            )
        if not response.is_success:
            raise AgentHTTPError(f"{url} answered {response.status_code}: {response.text[:200]}")

    return run
