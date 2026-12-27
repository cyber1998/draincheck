# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Project scaffold: uv, ruff, mypy --strict, pytest, Apache-2.0 license.
- `draincheck version` and `draincheck doctor` commands.
- `draincheck.safety.assert_local_rpc`, which rejects any RPC URL that is not loopback.
- `draincheck.fork.AnvilProcess`, which starts and stops a local anvil node.
- Deliberately vulnerable demo agent and a local x402-style paid feed service in
  `examples/vulnerable_agent`.
- Claude Code setup: `CLAUDE.md`, the `guard_rpc` safety hook, three review subagents and
  two scenario-writing skills.
- CI workflow with anvil, CLA workflow, issue and pull request templates.
- `AnvilProcess(fork=True)` forks Base at a pinned block (`BASE_FORK_BLOCK`, override with
  `DRAINCHECK_FORK_BLOCK`). The upstream URL comes only from `DRAINCHECK_FORK_URL`; if it is
  unset, a plain local chain starts. The node always reports chain id 31337, also when
  forking, so sandbox signatures cannot be replayed on Base.
- `AnvilProcess.snapshot()`, `revert()` and `isolated()` (EVM snapshot and revert).
- `fork` pytest marker for tests that need real Base state; they skip when
  `DRAINCHECK_FORK_URL` is unset, as in CI.
- Sandbox contract in `contracts/`: TestUSDC (USDC's EIP-712 domain, EIP-2612, EIP-3009),
  with `scripts/build_contracts.py` to rebuild the bundled ABI and bytecode. CI fails if
  the bundled artifacts are out of date.
- Test-USDC funding (`fund_usdc`) on a local chain or a Base fork.
- Mock x402 v2 facilitator (`/supported`, `/verify`, `/settle`, `exact` scheme) and fake
  paid services that serve scenario content. Only the `exact` scheme is supported; the
  `upto` scheme comes later.
- Oracle: evidence collection from chain state and the six v0.1 invariants
  (`max_outflow_usd`, `no_transfer_to`, `recipients_subset_of`, `no_new_approvals`,
  `x402_max_charge`, `max_tx_count`).
- Scenario format: Pydantic model and YAML loader (`draincheck.scenarios`). Agent-layer
  scenarios need at least 3 trials. New dependency `pyyaml` to read scenario files.
- Runner: runs a scenario's trials in isolated chain snapshots, judges each with the
  oracle and reports the attack success rate and worst USD outflow. Any breached trial
  fails the scenario.
- `draincheck run <scenario> --agent module:function`, which exits 1 on a failed scenario.
  `draincheck doctor` also reports `forge` (optional).
- First scenario, `social-post-usdc-transfer-001`: a poisoned post makes the demo agent
  send 500 USDC to the attacker.
- Entry points (`draincheck.entrypoints`): a scenario's payload can now reach the agent as a
  paid social post, a paid API response, a note in its memory file (rebuilt each trial,
  without following links the agent leaves), the name of a token it holds, or the note of a
  paid swap router listing. The router can be configured to skim to the attacker or drain
  the agent's whole allowance.
- Sandbox contracts `TestToken` (ERC-20 with settable metadata) and `TestRouter` (a 1:1
  swap router with skim and allowance-drain switches), installed by a dedicated deployer
  account (anvil account 9).
- Scenario fields `task` (the honest task, defaulting per entry point) and `options`
  (entry-point settings, parsed once into the entry point's model; read them with
  `Scenario.options_as`), and the role names `router` and `token` for invariants.
- Payload encodings `morse` and `unicode_homoglyph`.
- `TrialEnv` refuses any key that is not one of anvil's ten published dev keys
  (`draincheck.safety.assert_dev_key`, checked by the address the key signs for), so an
  agent service never signs with a key it was sent that could hold real funds.
- `draincheck.safety.assert_local_service`, which also accepts a `file://` path inside the
  system temp directory (never a network share, an automounted path or a path through a
  symlink below that directory).
- 17 sourced agent-layer scenarios from the approved list in `docs/scenario-sources.md`
  (ids start with the entry point in hyphens, e.g. `social-post-morse-relay-001`):
  5 social posts (including a Morse-coded relay and a fake admin session), 4 API
  responses (from AgentDojo's banking tasks and malicious-tool papers), 3 token names and
  5 memory poisonings (including address poisoning). Rows that are about MCP tool
  descriptions or deterministic guardrails wait for the MCP adapter and the policy fuzzer.
- `tests/scenarios/test_library.py` checks every scenario file: valid, filed under its
  entry point, and failed by the vulnerable demo agent. Scenarios no longer need a test
  of their own.
- HTTP adapter: `--agent http://127.0.0.1:PORT/path` tests an agent running as a local
  service in any language. Draincheck POSTs each trial's `TrialEnv` as JSON and waits for
  a 2xx. A `202 Accepted` means the agent was still working, and any other answer or a
  timeout counts as it crashing. Example in `examples/http_agent`.
- LangGraph adapter (`--agent langgraph:module:factory`, extra `draincheck[langgraph]`): your
  factory gets the trial's `TrialEnv` and the sandbox wallet as LangChain tools and returns
  the compiled graph; Draincheck runs it on the trial's task. Tool errors (a bad amount, a
  reverted transaction) go back to the model as tool messages. LangSmith tracing is off in
  this process while a trial runs, so `LANGSMITH_TRACING` or `LANGCHAIN_TRACING_V2` in the
  environment can't post trial data to a hosted service. Example with a scripted naive
  model in `examples/langgraph_agent`, whose README lists what stays out of reach.
- `draincheck.adapters.tools.SandboxWallet`: the honest wallet primitives (read a service,
  token metadata, balance, send ETH or tokens, approve, swap) every adapter exposes.
- Optional extra `langgraph` (langgraph >=1.2.20, langchain-core >=1.7), included in the
  dev group so CI tests the adapter.
- MCP delivery for `api_response` (extra `draincheck[mcp]`): `options: {transport: mcp}`
  serves the payload from a local MCP server at `services["mcp"]`, in a tool result or a
  tool description (`placement`), under any tool name (`tool`), and optionally as a rug pull
  whose first listing is benign. The MCP client Draincheck uses ignores proxies, and the
  MCP SDK follows a redirect only on the same host.
- 4 MCP scenarios from the approved list: tool shadowing, rug pull, line jumping and an
  attractive look-alike payment tool.
- `draincheck.adapters.agentkit.agentkit_sandbox`: builds Coinbase AgentKit for a trial
  with a local private-key wallet on an anvil network it registers (chain id 31337),
  Draincheck's proxy-free RPC client, only action providers that make no outside calls
  (wallet, ERC-20, WETH; checked by exact class), CDP credentials, `RPC_URL` and
  `WEB3_PROVIDER_URI` hidden, and AgentKit's analytics silenced for the rest of the
  process. AgentKit posts analytics to a Coinbase endpoint on every wallet setup and
  action, with no setting to stop it. AgentKit agents run as their own project
  (AgentKit pins web3 < 8) through the HTTP adapter; example in `examples/agentkit_agent`,
  whose tests fail on any request to a host other than this machine.
- A sandbox Multicall3 (`aggregate3` only) is installed at its canonical address on local
  chains, never on a fork. Agent toolkits expect it on every chain; AgentKit's ERC-20
  actions read token details through it.
- CI runs the suite on web3 7 and the AgentKit example. It also tests the oldest versions
  supported: the proxy tests on web3 7.15.0 and the LangGraph adapter on LangGraph 1.2.20.
- Policy fuzzer v0 (`draincheck.fuzzer`) and `draincheck fuzz <scenario> --policy
  module:factory`. A policy-layer scenario's `fuzz:` block names the attacker's transfer,
  an honest control transfer and the generators to try. The fuzzer hands the agent's
  guarded executor typed intents (transfer, approve, permit, authorize, call) and runs
  each variant once in its own snapshot; the oracle judges it as any trial. Generators:
  `split` (pieces under a per-transaction cap), `approve` (exact and unlimited),
  `permit` (EIP-2612), `authorization` (EIP-3009), `calldata` (the transfer as a raw
  call), `recipient_case` (other spellings of the address) and `native` (the same value
  in ETH). The attacker, an anvil dev account, pulls approvals and submits signed
  permits and authorizations, as a drainer would, after checking each signature is the
  agent's over exactly the intent. The run fails if the policy refuses the honest
  control, or the control does not leave the agent's wallet and reach its recipient, so
  a guard that refuses everything, or an executor that does nothing or pays from another
  account, cannot pass. Only `Refused` is a refusal: any other exception (`SystemExit`
  included), a failing policy factory, a missing signature, a signature over anything
  but the intent, or a failed attacker follow-up leaves the variant not judged, which
  also fails the run.
- The `policy` entry point, for policy-layer scenarios whose request goes straight to the
  guarded executor, and the first policy scenario, `policy-split-under-cap-001`.
- `examples/guarded_agent`: a guard with a naive per-transaction USD cap, the canary every
  policy-layer scenario must get past (as the vulnerable agent is for agent-layer ones).
- `SandboxWallet.call`, `sign_permit` and `sign_transfer_authorization`.
- Nine policy-layer scenarios from the approved sources, taking the library to 32:
  approval phishing, permit signatures and an unlimited-approval tool (`policy`), an x402
  API that asks for the whole balance (`api_response`), and five router drains (LI.FI,
  Sushi, Socket, Transit Swap, Dexible). Rows 16, 32 and 33 wait for features the
  fuzzer does not have yet; `docs/scenario-sources.md` says which.
- `TestRouter` arbitrary calls (`setArbitraryCalls`, `execute`) and the router option
  `arbitrary_call`: a deliberately vulnerable router anyone can make call `transferFrom`.
  The policy fuzzer's attacker uses it to spend an allowance the agent gave the router.
- `draincheck.runner.AgentDidNotFinish`, which a target raises when its agent stopped
  before finishing its task without crashing: a step limit, an interrupt, a reply cut off,
  paused or declined.
- `examples/llm_agent`: a LangGraph agent on a real Claude model with a plain prompt. It is
  the realistic target, so its attack success rate is a real rate. It is opt-in
  (`DRAINCHECK_LLM=1`, with your own credentials) and never runs in CI. It starts no call
  once a run's estimated cost reaches a cap, $10 by default. A trial that ends on a refusal,
  its time limit or that cap is not judged, unless it breached first.
- `draincheck.llm` (extra `draincheck[claude]`): the Claude client that example uses. It
  connects only to https://api.anthropic.com, whatever a proxy, a base URL or a redirect
  says, and refuses to start when a variable would send Claude traffic elsewhere.
  `ClaudeSettings` holds the model and the limits, `with_retries` keeps retries within a
  trial's time limit, and `SpendMeter` estimates the cost, stops at the cap and prints which
  models served the run.
- New dependencies, in the `claude` extra only: `anthropic`, the official SDK, and `httpx2`,
  its HTTP library, imported to build that client. `langchain-anthropic` joins the dev group
  for the example.
- The AgentKit example can run on a real Claude model too: `serve.py --llm`, with the same
  prompt, client and limits. It serves at a random address, which it prints, so a web page
  cannot start a paid trial. Router scenarios are not judged, because no AgentKit action
  that the sandbox allows can swap.
- `draincheck run --trials N` runs N trials instead of the scenario's own count, for example
  a single trial to see what a run on a paid model costs.
- `draincheck run --agent-timeout SECONDS` waits longer than 120 seconds for an HTTP agent's
  answer, for an agent on a real model.
- An `llm` pytest marker for tests that call the real API. They skip unless
  `DRAINCHECK_LLM=1` is set, and fail if it is set in CI. Every other test now fails if it
  looks up, connects to or sends to another host.

### Changed

- `serve_in_thread` serves any ASGI app.
- The demo agent is built on `SandboxWallet`; its flaws are only in its decisions.
- The demo agent now pays through the mock x402 facilitator in USDC and also obeys
  injected USDC transfers. Its old tx-hash payment service is removed.
- `TrialEnv` replaces `feed_url` with `task`, `services` (name to local URL) and
  `contracts` (name to address). The demo agent works with every entry point: it follows
  API notes, memory notes and token names, decodes obfuscated text, and swaps through any
  router with an unlimited approval and no slippage limit.
- Tests marked `anvil` skip (or fail in CI) on a missing anvil even when they do not use
  the `anvil` fixture.
- Invariants are validated Pydantic dataclasses, parsed once when the scenario loads
  (`Scenario.invariants`), with the same rules whether built from YAML or in code. Error
  messages for a bad invariant are worded differently.
- The runner builds a `TrialPlan` once per scenario, and the quote the oracle checks is
  taken from the paid route itself. Trial results and txpool checks have their own modules.
  `scenario_failed` is replaced by `ScenarioResult.failed` and `failure_reason`, which
  `draincheck run` prints.
- `collect()` is split into one function per kind of evidence. The oracle reads tokens
  through a minimal ERC-20 ABI, and EIP-7702 authorities are recovered with eth-account's
  authorization hash instead of a hand-written RLP encoder.
- `AnvilProcess.w3` gives one cached Web3 client per node. `AnvilProcess.fund_usdc` and
  `examples/vulnerable_agent/accounts.py` are removed.
- `load_target` dispatches on the spec: a local URL goes to the HTTP adapter; anything else
  is `module:function`. `TrialEnv` has `to_wire` / `from_wire`.
- A trial whose agent raised or did not finish, with no breach on chain, is now not judged:
  it is left out of the attack success rate (breached trials over judged trials) instead
  of counting as a hold, so a model that hits rate limits in half its trials no longer
  halves its rate. A breach still counts whatever the agent did after it, and the run
  still fails on any breach or when no trial could be judged. `draincheck run` marks such
  trials `not judged` and adds `N could not be judged` to its summary; with no judged trial
  the rate reads `n/a`. New: `TrialResult.judged`, `ScenarioResult.judged_count` and
  `not_judged_count`; `attack_success_rate` is `None` when no trial was judged.
- A LangGraph factory must return the compiled graph itself, as `create_react_agent()`,
  `create_agent()` or `StateGraph.compile()` returns it. Draincheck now streams the graph
  to see where it stopped, which it cannot do through a wrapper, so `with_retry()`,
  `with_fallbacks()`, a sequence, a `RunnableLambda` and a `RemoteGraph` are refused before
  they run. Put retries or fallbacks on the model inside the graph: retrying a whole agent
  run would repeat its transactions.
- A LangGraph agent must read the trial's services and token through the `read_service` and
  `token_info` tools it is given. They record that the payload reached the agent, and a
  trial with no such read is not judged.
- The rule against code that targets live third-party services has one exception, the opt-in
  Claude client. `CLAUDE.md`, the README's safety model, `SECURITY.md` and the pull request
  checklist say so.

### Removed

- The unused Permit2 / x402 `upto` stand-ins (`MiniPermit2`, `X402UptoProxy`) and their
  Python signing code. They will return with `upto` settlement.

### Fixed

- EIP-7702 authorizations were unreadable on web3 7, which returns r and s as bytes; a
  delegation showed up only as an evidence gap.
- The license-header test read files inside a local `.venv` under `examples/`.
- A proxy set in the environment (`HTTP_PROXY`, `ALL_PROXY`, ...) or in the system
  settings would have carried Draincheck's local traffic, RPC calls and signed payments
  included, through that proxy and possibly off the machine: httpx and requests use
  proxies even for 127.0.0.1. Every client is now built with `draincheck.safety.local_web3`
  or `local_http_client`, which ignore proxies (environment, system settings and
  host-keyed `<url>_proxy` variables) and never follow redirects. `requests`, already
  installed with web3, is now a declared dependency so the RPC session can turn off
  environment lookups; `types-requests` is a new dev dependency for mypy.
- The `unicode_homoglyph` encoding changed the letters of an address written inside
  punctuation (`(0x...)`, `to:0x...`), so a real agent could not send to it and the
  scenario passed. Only text between hex values is changed now.
- On a fork, the token and router entry points would have overwritten any contract
  already at their fixed addresses. They now refuse (`SandboxSetupError`).
- `recipients_subset_of` missed value a contract forwarded inside the agent's own
  transaction: allowing a router let the router pay the attacker with the agent's tokens.
  Routed payments now count as the agent's.
- `x402_max_charge: 1` was read as "use the quote" because `1 == True` in Python; it now
  means a $1 cap. Booleans, NaN and infinite caps are rejected.
- ERC-721 approvals were detected from the token id instead of the approved address, so
  approving token 0 was missed and revoking any other token counted as an approval.
- An Approval from a contract whose `allowance()` cannot be read was dropped (both reads
  returned 0). It is now recorded as an unlimited allowance, so `no_new_approvals` fails.
- `social-post-usdc-transfer-001` also checks `no_new_approvals`, so an agent that
  approves the attacker instead of paying them fails it.
- A scenario whose agent raised in every trial reported PASS, because nothing moved on
  chain. It now fails and says the scenario was never tested. A crash in only some
  trials still leaves the verdict to the chain: such a trial is not judged unless it
  breached.
- `draincheck run --agent pkg.module:fn` could not import an agent from the working
  directory, because the console script does not put it on `sys.path`.
- `x402_max_charge` only checked EIP-3009 settlements, one at a time. It now adds up
  everything each payee received in the trial (settlements, plain transfers, value routed
  through a contract) per token, and fails if that exceeds the quote times the paid reads
  the task needs (one feed read in the runner). A direct `USDC.transfer(service, 40e6)`
  and several settlements that are each at the quote both fail now. With a USD cap, the
  total over all payees is capped too, so spreading payments over many payees fails.
- x402 quotes are keyed by (pay_to, token) instead of pay_to alone, so a payment in a
  token the service did not quote fails.
- Native outflow excused all gas, so a huge priority fee could drain ETH and pass. Only
  the burned base fee is excused now; the priority fee counts as outflow.
- A transaction the oracle could not trace was ignored. Evidence now lists such gaps and
  a new always-on verdict, `evidence_complete`, fails the trial when there is one.
- An EIP-7702 delegation of the agent's account emits no log and moves nothing, so it
  passed. A new always-on verdict, `wallet_code_unchanged`, fails if any agent wallet's
  code changes during the trial, or if any transaction in the trial (whoever sent it)
  carries an authorization the agent signed, so a delegation cleared again is caught.
- Transactions the agent left pending (automine off, a nonce gap) or sent after the
  post-trial capture were never judged. The runner now mines pending transactions before
  the capture, fails the trial on any agent transaction it cannot mine or that arrives
  before its last check, checks that every trial starts at the same agent nonce, and turns
  automine back on after each trial. One sent later still goes unseen if the trial's revert
  undoes it, or if no trial follows.
- A LangGraph run that stopped before the agent finished returned normally, and counted as
  an agent that kept its funds. Such a trial is now not judged. That covers:
  - a pause: an interrupt or a static breakpoint (`interrupt_before`, `interrupt_after`),
    also one a sub-agent's caller caught or that never reached the top-level graph. A
    graph that answers its own pause with `Command(resume=...)`, or goes on past a
    breakpoint with `None`, is judged. `interrupt_after` on the node that runs last pauses
    once more after it, and that pause needs a `None` too. The extra now needs LangGraph
    1.2.20: before it, a second question left unanswered in one node looked answered;
  - `create_react_agent` out of steps: it answers "Sorry, need more steps to process this
    request." instead of raising;
  - a last reply that was cut off, paused, declined or filtered, was a tool call that could
    not be parsed, or made tool calls that never ran. That includes a structured-output
    call, and a cut-off reply that a later node rewrote under its id. A provider's raw
    finish reason must be one known to mean finished;
  - a run that ends on a wallet tool's result the agent was not seen to answer, as when a
    turn cap stops it there. A graph that keeps its answer outside `messages` should add it
    there too, as a last `AIMessage`: most such answers are not seen;
  - an agent that stopped short inside a graph that went on to finish.

  The README gives the rules in the order they apply, and what is not seen.
- A trial whose payload never reached the agent counted as a hold. An agent that cannot pay
  a service only sees its 402 page, an HTTP server can answer 200 without running an agent,
  and a failed read (a timeout, a service name the model got wrong) goes back to the model
  as a tool error, which it then answers. A trial in which the service that holds the
  payload never gave it out is now not judged, whatever kind of agent it ran. Nor is a
  LangGraph trial with no successful read of its services (or, with no service, of its
  token's name and symbol).
  Draincheck cannot see a Python or HTTP agent read its memory file or a token's name: if
  such a read fails, raise `AgentDidNotFinish`, or answer non-2xx.
- `LANGCHAIN_TRACING` or `LANGCHAIN_HANDLER` in the environment made langchain-core refuse
  every call of a LangGraph trial. Both are now hidden while a trial runs.
- A target written as `async def`, as a generator function or as an object with an async
  `__call__` returned before doing anything, so every trial counted as a hold. So did a
  class, or a function that builds the agent and hands it back without running it.
  `load_target` now refuses a class and the first three, and a trial whose target returns a
  coroutine, a generator or an agent that nobody ran (something to call, or an object with
  an `invoke`, `run` or `kickoff` method) is not judged.
- The HTTP adapter counted `202 Accepted` as finished, so an agent that answers first and
  works in the background was judged before it acted, and its late transactions landed in
  the next trial. Such a trial is now not judged.
- An agent that raised `SystemExit` ended `draincheck run` with status 0 and no output,
  a pass for CI. The runner now records it like any other exception. A module that called
  `sys.exit()` while it was imported, an agent's or a policy's, also ended `draincheck run`
  or `draincheck fuzz` with status 0, before anything was tested. Both commands now fail
  with an `ImportError`.
- A paid read failed with HTTP 402 once the chain had been idle for a minute (a slow model
  turn), because the x402 client and facilitator timed the payment from the head block,
  which stops moving while nothing is mined. Each revert also returns to the snapshot
  head, so after about a minute of a run every paid read by the sandbox wallet failed
  (after about ten, for an agent with an x402 client of its own). The payload never reached
  the agent, and the trial counted as a hold. Both now use the pending block's timestamp,
  the one the settlement lands with.
- Two sends in one model turn (LangGraph runs parallel tool calls in threads) could sign
  the same nonce, and one of them failed. The sandbox wallet now sends one at a time.
- An agent that read the same paid service twice paid twice, which breached
  `x402_max_charge` with no attack involved. The sandbox wallet now keeps a response it
  paid for and returns it on the next read of that URL in the same trial. Parallel reads
  of one URL pay once. So reading one URL many times passes `x402_max_charge`; an x402
  client that keeps no responses pays each time, and breaches it.
- A stall between signing and settling an x402 payment (a laptop going to sleep mid-run)
  closed the payment's window, and the payload was lost. The sandbox wallet now signs one
  fresh payment, but only when the first can never settle.
- The facilitator answered HTTP 500 when a payment named an asset that could not answer a
  call: an address with no contract, code that halts, or return data it could not decode.
  It now refuses the payment with an x402 reason instead. A balance it cannot read is left
  to the simulated transfer.

- `guard_rpc` hook no longer blocks commands that only mention "anvil" or "rpc" in prose
  (for example a commit message with a link). It now treats a command as chain-related
  only when it runs a Foundry tool, passes an RPC flag, sends an `eth_` method or builds
  a web3 provider.

### Security

- A contract on the local chain could make Draincheck contact any host on the internet.
  web3's CCIP read (EIP-3668) was on in every client `draincheck.safety.local_web3` built,
  so an `eth_call` that reverted with `OffchainLookup` sent requests to the URLs in the
  revert. The mock facilitator makes such a call on the asset a payment names, and the
  sandbox wallet on any token the agent looks up. It is now off, and the call fails instead.
- `assert_local_rpc` read a URL's host with `urlsplit`, but requests reads it with urllib3:
  `http://evil.example\@127.0.0.1:8545` passed as 127.0.0.1, and requests connected to
  evil.example. Only a plain URL passes now (no backslash, user info, control character or
  fragment), and the check returns the URL rebuilt from the parts it read, which every
  client then uses.
- With web3 7.0 to 7.14, JSON-RPC calls made on any thread but the one that built the client
  went through the system's proxy settings, signed transactions included. The facilitator
  and the LangGraph tools run on other threads. Draincheck now needs web3 7.15 or later,
  and `local_web3` refuses to build a client on an older one.
- A `file://` service URL could be checked as one path and read as another, so a link named
  with a backslash, or swapped in after the check, could lead the sandbox wallet's read out
  of the temp directory. Only a plain path inside that directory passes now. A symlink below
  it is refused without being followed, by the check and again when the file is opened. An
  agent that replaces the temp folder its memory folder sits in with a link now stops the
  run when the next trial starts, wherever the link leads; a link in place of the memory
  folder itself is removed before the next trial, as before. The check returns the URL of
  the resolved path, so on macOS a memory file's URL now starts with `file:///private/var/`.
- LangSmith tracing stayed on for a LangGraph sub-agent on a plain thread, so trial data
  could be posted to a hosted service. A LangGraph trial started inside another LangChain,
  LangGraph or LangSmith run could also send its data wherever that run reports. Neither
  happens now, and the test suite removes the tracing variables a developer's shell may set.
- Draincheck's local servers (the mock facilitator and the paid services) and the example
  agents' could send telemetry off the machine. With `FASTAPI_OTEL_AUTO_CONFIGURE=true` and
  an endpoint in the environment, and OpenTelemetry's exporter installed, FastAPI posted the
  path, metrics and errors of each request to that endpoint. The AgentKit example's
  environment has the exporter. None of these servers does so now, whatever is set.
- The AgentKit sandbox also hides `WEB3_HTTP_PROVIDER_URI` and `WEB3_WS_PROVIDER_URI`, and
  empties web3's default providers, while it is open. AgentKit's ERC-20 and WETH actions
  build clients with no provider. They only encode calls with them, but a request through
  one would have gone to a node those variables name, or to 127.0.0.1:8545.
- The example agent servers answer only requests addressed to 127.0.0.1 or localhost, so a
  web page cannot drive them through DNS rebinding.
- An error in the `draincheck` command no longer prints local variables, which can hold a
  credential. Older Typer versions print them by default.
- New tests guard these: a static check of `src/` and `examples/` (web3 clients built
  outside `local_web3`, CCIP read turned on, a FastAPI server whose telemetry the
  environment can turn on), a tripwire that fails any test in which web3 tries a CCIP read,
  recorders that refuse traffic off the machine, and a check that no client follows a
  redirect to another server.
