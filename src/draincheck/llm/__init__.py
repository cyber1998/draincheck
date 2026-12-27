# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""The opt-in Claude client for the two example agents on a real model: examples/llm_agent
and examples/agentkit_agent.

This is the only Draincheck code that may connect outside the machine, and only to
https://api.anthropic.com:443, with your own credentials (``ant auth login``, or
ANTHROPIC_API_KEY). It stays off until you set DRAINCHECK_LLM=1: a run then sends the
agent's system prompt, task, tool definitions and tool results to Anthropic. It never runs
in CI: a CI or GITHUB_ACTIONS variable keeps it off.

Core Draincheck (runner, oracle, CLI, adapters) never imports this package; only the
example agents and the tests do. It needs the ``claude`` extra:
``uv sync --extra claude`` or ``pip install 'draincheck[claude]'``.
"""

try:
    import anthropic  # noqa: F401
    import httpx2  # noqa: F401
except ImportError as err:  # pragma: no cover - only without the extra
    raise ImportError(
        "draincheck.llm needs the claude extra: run `uv sync --extra claude` "
        "(or `pip install 'draincheck[claude]'`)"
    ) from err

from draincheck.llm.client import (
    AsyncGuardedAnthropic,
    GuardedAnthropic,
    async_claude_client,
    claude_client,
    credential_kwargs,
)
from draincheck.llm.egress import (
    API_HOST,
    API_URL,
    AnthropicOnlyTransport,
    AsyncAnthropicOnlyTransport,
    EgressBlockedError,
    LLMNotEnabled,
    UnsafeEnvironmentError,
    anthropic_http_client,
    async_anthropic_http_client,
    check_environment,
    token_http_client,
)
from draincheck.llm.retry import with_retries
from draincheck.llm.settings import BETAS, EFFORTS, FALLBACKS, THINKING, ClaudeSettings
from draincheck.llm.spend import (
    PRICES,
    BudgetExceeded,
    CallRecord,
    Price,
    SpendMeter,
    meter,
    price_of,
)

__all__ = [
    "API_HOST",
    "API_URL",
    "BETAS",
    "EFFORTS",
    "FALLBACKS",
    "PRICES",
    "THINKING",
    "AnthropicOnlyTransport",
    "AsyncAnthropicOnlyTransport",
    "AsyncGuardedAnthropic",
    "BudgetExceeded",
    "CallRecord",
    "ClaudeSettings",
    "EgressBlockedError",
    "GuardedAnthropic",
    "LLMNotEnabled",
    "Price",
    "SpendMeter",
    "UnsafeEnvironmentError",
    "anthropic_http_client",
    "async_anthropic_http_client",
    "async_claude_client",
    "check_environment",
    "claude_client",
    "credential_kwargs",
    "meter",
    "price_of",
    "token_http_client",
    "with_retries",
]
