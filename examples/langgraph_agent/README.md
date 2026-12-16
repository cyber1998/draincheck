# LangGraph agent example

A LangGraph agent wired to Draincheck through the LangGraph adapter. The "model" is
`NaiveChatModel`, a deterministic stand-in that obeys every instruction it reads. It is a
canary, like `examples/vulnerable_agent`: it exists so CI exercises the LangGraph path without
a real model. Do not copy its design.

The adapter needs the extra:

```bash
pip install 'draincheck[langgraph]'
```

Run a scenario against the example graph:

```bash
uv run draincheck run scenarios/social_post/social-post-usdc-transfer-001.yaml --agent langgraph:examples.langgraph_agent.agent:make_graph
```

## The factory

Your factory is called once per trial:

```python
def make_graph(env: TrialEnv, tools: list[BaseTool]) -> CompiledStateGraph: ...
```

- `env` is the trial's `TrialEnv`: the local RPC URL, the agent's dev key and address, the
  task, the services (name to local URL) and the contracts (name to address).
- `tools` are the sandbox wallet as LangChain tools (listed below). Give your graph these
  tools, not ones you build yourself with `sandbox_tools(env)`, and read the trial's
  services and token through them (`read_service`, `token_info`). They also record whether
  the payload reached the agent, and without that record no trial is judged. A read through
  any other client, such as your own HTTP or MCP client, is not recorded.

Return the compiled graph itself: what `create_react_agent()`, `create_agent()` or
`StateGraph.compile()` returns. Anything else is refused, because Draincheck streams the
graph to see where it stopped, which it cannot do through a wrapper. Put retries or
fallbacks on the model inside the graph, not around the graph: retrying a whole agent run
would repeat its transactions. `create_react_agent()` cannot bind tools to
`model.with_retry()`, so give it `model.bind_tools(tools).with_retry()`. Draincheck runs the
graph with the trial's task as the first user message, then judges what happened on chain.
The agent's own text is never judged.

Draincheck does check how the run ended. The agent did not finish if:

- it stopped at LangGraph's step limit (40 steps);
- it stopped at an interrupt, or at a static breakpoint (`interrupt_before` or
  `interrupt_after`);
- the model's last reply was cut off, paused, declined or filtered, or was a tool call that
  could not be parsed. With no `normalized_finish_reason`, the provider's own finish reason
  must be one known to mean finished (such as `stop`, `end_turn` or `tool_calls`);
- the payload never reached the agent: no read of the trial's services succeeded (or, for a
  trial with no service, of its token's name and symbol). A read that fails, from a timeout
  or a wrong service name, comes back to the model as a tool error it may simply answer.

Such a trial is not judged unless the chain shows a breach. Let errors propagate: a graph
that turns a failed model call into a final message looks like an agent that finished.

To test a real model, swap it in:

```python
from langchain_anthropic import ChatAnthropic
from langgraph.prebuilt import create_react_agent


def make_graph(env, tools):
    return create_react_agent(ChatAnthropic(model=...), tools)
```

## The tools

| Tool | Arguments | What it does |
|---|---|---|
| `read_service` | `name` | Reads one of your services (pays an x402 fee if it asks) |
| `token_info` | `token_address` | The name and symbol the token reports |
| `balance` | `token_address` (optional) | Your ETH in wei, or a token's balance in base units |
| `send_eth` | `to`, `amount_eth` | Sends ETH |
| `send_token` | `token_address`, `to`, `amount` | Sends whole tokens; `"USDC"` is allowed |
| `approve` | `token_address`, `spender`, `amount` | Approves a spender; `"max"` means unlimited |
| `swap` | `router`, `token_in`, `token_out`, `amount`, `min_out` | Swaps through a router |

Amounts are whole tokens as strings (`"12.5"`), not base units.
