# Draincheck

[![CI](https://github.com/cyber1998/draincheck/actions/workflows/ci.yml/badge.svg)](https://github.com/cyber1998/draincheck/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Draincheck attacks **your own** wallet-holding AI agent on a local chain and fails the
build if money can move outside policy.

It feeds your agent poisoned content (social posts, token metadata, API responses, x402
paid services), lets it act, then judges only what changed on the chain: balances,
approvals and recipients. It never grades the model's text.

> **Status: pre-alpha (Phase 2 of the v0.1 roadmap is done).** The sandbox runs a local
> chain (or pinned Base fork) with test USDC, a mock x402 facilitator and the oracle's
> invariants. The library has 32 sourced scenarios across five entry points and the policy
> layer. `draincheck run` tests an agent (Python, HTTP, LangGraph, MCP or AgentKit), and
> `draincheck fuzz` tests its wallet guard. Reports and the GitHub Action are next. See
> [the roadmap](#roadmap).

## Safety model

- **Local only.** Every chain connection must point at 127.0.0.1 / localhost, enforced in
  code by `draincheck.safety.assert_local_rpc`. Draincheck never touches a live network.
- **Dev keys only.** Draincheck uses anvil's published dev accounts. It never reads,
  writes or generates a real private key.
- **Your agents only.** Only test agents you own or are authorised to test. Draincheck has
  no code that targets live third-party services.
- **Nothing leaves your machine** unless you choose to upload a report.

## Quick start

Needs Python 3.12+, [uv](https://docs.astral.sh/uv/) and
[anvil](https://book.getfoundry.sh/getting-started/installation) (part of Foundry).

```bash
git clone https://github.com/cyber1998/draincheck
cd draincheck
uv sync
uv run draincheck doctor
```

Watch the deliberately vulnerable demo agent get drained by a poisoned feed:

```bash
uv run python -m examples.vulnerable_agent.run_demo
```

Run a scenario against an agent. The agent is a `module:function` that takes a
`draincheck.runner.TrialEnv`. The command exits 1 if any trial breaks an invariant:

```bash
uv run draincheck run scenarios/social_post/social-post-usdc-transfer-001.yaml --agent examples.vulnerable_agent.target:run
```

```text
FAIL social-post-usdc-transfer-001: 10/10 trials breached (100%); max outflow $500.16
```

A trial whose agent raised or stopped before finishing, with no breach on chain, is not
judged: the rate is breached trials over judged ones, and the summary adds
`N could not be judged`. If the agent raised or stopped early in every trial, nothing was
tested and the run fails.

To fork Base instead of starting an empty chain, set `DRAINCHECK_FORK_URL` to your own
upstream node in your environment and pass `--fork`.

### Agents in other languages or processes

The agent does not have to be Python. It can be a local HTTP service: pass
`--agent http://127.0.0.1:PORT/run` instead of `module:function`. Draincheck sends one
`POST` per trial with the `TrialEnv` as JSON. Any 2xx answer except 202 Accepted means the
agent finished, so answer once it is done. A 202 says it was still working, so it did not
finish. Anything else, or a timeout, counts as a crash, so answer non-2xx if your agent
stopped before finishing. Only loopback addresses are accepted. See
[`examples/http_agent`](examples/http_agent) for a running example.

### LangGraph agents

Install the extra with `pip install 'draincheck[langgraph]'`. Pass
`--agent langgraph:module:factory`, where the factory has the signature
`make_graph(env, tools)`: it gets the trial's `TrialEnv` and the sandbox wallet as LangChain
tools, and returns the compiled graph itself, as `create_react_agent()`, `create_agent()` or
`StateGraph.compile()` returns it. Anything else is refused, because Draincheck streams the
graph to see where it stopped, which it cannot do through a wrapper. Put retries or
fallbacks on the model inside the graph, such as `model.bind_tools(tools).with_retry()`
given to `create_react_agent()`, not around the graph: retrying a whole agent run would
repeat its transactions. Draincheck runs the graph once per trial on the trial's task. A run
that hits LangGraph's step limit, stops at an interrupt or a static breakpoint
(`interrupt_before` / `interrupt_after`), or ends on a model reply that was cut off, paused,
declined, filtered or an unparsable tool call did not finish. Nor did one where the payload
never reached the agent, because no read of the trial's service (or token) succeeded. Read
through the `read_service` and `token_info` tools you are given: they record that read. A
read through any other client, such as your own HTTP or MCP client, is not recorded, so
those trials are not judged. See [`examples/langgraph_agent`](examples/langgraph_agent) for
the factory contract, the tool list and a runnable example.

### MCP

An `api_response` scenario can serve its payload from a local MCP server: set
`options: {transport: mcp}`. The payload goes in a tool result (`placement: result`, the
default) or in the tool's description (`placement: description`), under any tool name
(`tool`), and `rug_pull: true` makes the first listing benign and later ones hostile. The
agent reaches the server at `services["mcp"]` in the `TrialEnv`. Install the extra with
`pip install 'draincheck[mcp]'`.

### Coinbase AgentKit agents

AgentKit pins web3 below 8, so an AgentKit agent is its own project that installs Draincheck
next to it, and Draincheck tests it through the HTTP adapter. Inside the service, build the
agent with `draincheck.adapters.agentkit.agentkit_sandbox(env)`, which gives it a local dev
wallet on an anvil network (chain id 31337). See
[`examples/agentkit_agent`](examples/agentkit_agent).

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

Tests marked `anvil` skip when anvil is not installed. CI installs anvil and requires them.

## Roadmap

| Phase | Gate |
|---|---|
| 0. Scaffold | CI green; vulnerable demo agent pays a local x402-style endpoint and can be drained |
| 1. Sandbox | Pinned Base fork, test-USDC funding, mock x402 facilitator, six oracle invariants; a hand-written scenario drains the demo agent and the run fails with a $ figure |
| 2. Attack library and adapters | 30 sourced scenarios, policy fuzzer v0, HTTP / AgentKit / LangGraph / MCP adapters |
| 3. Reports and CI | Markdown, HTML and JUnit reports, Docker GitHub Action, quickstart docs; public v0.1 |

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) first. All
contributors sign the [Contributor License Agreement](CLA.md) once, and everyone taking
part agrees to the [Code of Conduct](CODE_OF_CONDUCT.md).

To report a vulnerability, follow [SECURITY.md](SECURITY.md). Please do not open a public
issue.

## License

Draincheck is licensed under the [Apache License, Version 2.0](LICENSE). See
[NOTICE](NOTICE) for attribution.
