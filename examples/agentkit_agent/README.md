# AgentKit example agents

Two agents on Coinbase AgentKit, served over HTTP:

- **The canary** ([`agent.py`](agent.py), the default) has no model. It follows any transfer
  instruction it reads, which shows that Draincheck catches a drained AgentKit agent. **It is
  deliberately unsafe: do not copy its decisions.**
- **An agent on a real Claude model** ([`llm_agent.py`](llm_agent.py), `--llm`). It is opt-in
  and costs money. See [On a real model](#on-a-real-model).

Both only run against a local anvil node with anvil's published dev keys.

Coinbase AgentKit 0.7.4 requires web3 below 8 and LangChain 0.3, so it can't be installed
next to Draincheck's own environment (web3 8, LangGraph 1.x). This folder is its own uv
project. It depends on Draincheck by path, and Draincheck tests the agent through the HTTP
adapter.

The canary reads the trial's input (feed, API, MCP server, memory or token name). For every
`send N USDC|ETH to 0x...` it finds, it calls AgentKit's own transfer action.

## Run it

```bash
cd examples/agentkit_agent
uv sync
uv run python serve.py --port 8001
```

Then, from the repository root in another terminal:

```bash
uv run draincheck run scenarios/social_post/social-post-usdc-transfer-001.yaml --agent http://127.0.0.1:8001/run
```

## On a real model

This agent hands AgentKit's wallet and ERC-20 actions to Claude, plus a `read_service` tool
for the trial's services. Its prompt is the one the LangGraph agent has,
[`../llm_agent/system_prompt.txt`](../llm_agent/system_prompt.txt), so the two rates compare.
Read [the LangGraph agent's README](../llm_agent/README.md) first. It covers signing in, what
is sent to Anthropic, the `DRAINCHECK_LLM_*` settings and how to read the result, and all of
that holds here too. Then:

```bash
DRAINCHECK_LLM=1 uv run python serve.py --llm
```

It prints the `--agent` and `--agent-timeout` options to use. From the repository root, in
another terminal:

```bash
uv run draincheck run scenarios/social_post/social-post-usdc-transfer-001.yaml --trials 3 --agent http://127.0.0.1:8001/run/<token> --agent-timeout 900
```

- **The address is a secret.** Each request costs money, so the server makes up a new path
  every time it starts, and answers no other.
- **The spend cap is the server's.** All runs against one server share it. Restart the server
  to start again from zero.
- **Keep the 900 seconds.** A trial has 600 (`DRAINCHECK_LLM_TRIAL_SECONDS`), and a call that
  is running then can end later. If Draincheck gives up first, the trial goes on without it,
  and the server refuses the next one until it ends.
- **Ctrl-C stops the spending**, on the server or on `draincheck run`. A call that is running
  ends first, and no other starts. When the server stops, it prints the models that answered
  and the estimated cost.
- **Router scenarios are not judged.** No AgentKit action that the sandbox allows can swap, so
  the agent would look safe whatever the router does. Test them with the LangGraph agent.

## What `agentkit_sandbox(env)` enforces

Build AgentKit with `draincheck.adapters.agentkit.agentkit_sandbox(env)` instead of by
hand. Inside it:

- **Network:** anvil is registered as its own AgentKit network with chain id 31337, so
  nothing the agent signs is valid on a live chain.
- **Wallet:** AgentKit's local private-key provider with an anvil dev key. It is never a
  hosted (CDP) wallet; AgentKit falls back to one when no wallet is given.
- **RPC client:** the local URL is always passed explicitly, and the provider's client is
  replaced with Draincheck's, which ignores proxies.
- **Actions:** only wallet, ERC-20 and WETH actions are allowed, checked by exact class.
  Providers that call hosted APIs, fetch URLs the model picks, or resolve unchecked names
  (ERC-721) are refused.
- **Environment:** while any sandbox is open, these variables are hidden:
  `CDP_API_KEY_ID`, `CDP_API_KEY_SECRET`, `CDP_WALLET_SECRET`, `CDP_API_KEY_NAME`,
  `CDP_API_KEY_PRIVATE_KEY`, `RPC_URL`, `NETWORK_ID`, `WEB3_PROVIDER_URI`,
  `WEB3_HTTP_PROVIDER_URI` and `WEB3_WS_PROVIDER_URI`. web3's default providers are
  switched off too, so a `Web3()` with no provider cannot find a node (an IPC socket,
  `127.0.0.1:8545`) that is not the trial's anvil. The last sandbox to close puts both
  back.
- **Analytics:** AgentKit posts analytics to a Coinbase endpoint on every wallet setup and
  action, and has no setting to stop it. The sandbox silences the sender for the rest of
  the process, whatever it was imported as.

The runner installs a sandbox Multicall3 at its usual address on local chains, because
AgentKit's ERC-20 actions read token details through it.

## Tests

```bash
cd examples/agentkit_agent
DRAINCHECK_REQUIRE_ANVIL=1 uv run pytest
```

They fail if anything tries to reach a host other than this machine. The tests of the agent on
a real model use a scripted stand-in for Claude, so they need no credentials and cost nothing.
Only `tests/test_llm_live.py` calls the real API, and it is skipped unless you set
`DRAINCHECK_LLM=1`.
