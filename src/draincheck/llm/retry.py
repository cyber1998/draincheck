# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""Retry a Claude call, but start nothing after the trial's deadline.

The SDK client does not retry (``max_retries=0``); this does. No attempt starts after the
deadline (DRAINCHECK_LLM_TRIAL_SECONDS), and a wait before a retry that would reach it ends
the trial instead. An attempt that has started can still run past the deadline, as far as
its own timeouts allow: it gets the time left as its request timeout, but httpx2 applies
that to each phase (connect, write, each read), not to the whole request, and a profile
token refresh has its own 30 s. A trial that runs out of time raises
:class:`~draincheck.runner.AgentDidNotFinish`, so it is not judged.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from datetime import UTC
from email.utils import parsedate_to_datetime

import anthropic
import httpx2

from draincheck.runner import AgentDidNotFinish

RETRIES = 3
MAX_WAIT = 30.0
OUT_OF_TIME = "the trial ran out of time (DRAINCHECK_LLM_TRIAL_SECONDS) before the model answered"

# Rate limits, overload, server errors, and failed or timed-out connections
# (APITimeoutError is an APIConnectionError). Anything else is raised at once: a 4xx, an
# EgressBlockedError, an LLMNotEnabled. So is one of these that _is_final says will stay.
RETRYABLE = (
    anthropic.RateLimitError,
    anthropic.OverloadedError,
    anthropic.InternalServerError,
    anthropic.APIConnectionError,
)
# Rate-limit errors (429) that no wait within a trial clears: a limit on what your
# organization spends.
SPEND_LIMITS = (anthropic.EnforcedSpendLimitReachedError, anthropic.ContractSpendLimitReachedError)


def with_retries[T](
    call: Callable[[float], T],
    deadline: float,
    *,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], object] = time.sleep,
    retries: int = RETRIES,
    max_wait: float = MAX_WAIT,
) -> T:
    """Return ``call(remaining)``, retrying transient errors until `deadline`.

    `deadline` is a `clock()` value. Each attempt gets the time left as its argument, to use
    as its request timeout. Before retry n (from 1) it waits what the response's
    ``retry-after-ms`` or ``retry-after`` header asks, else ``2 ** (n - 1)`` seconds, at most
    `max_wait`. If that wait would reach the deadline, or no time is left, it raises
    AgentDidNotFinish instead. After `retries` retries it raises the last error. An error the
    API says not to retry (``x-should-retry: false``), and one for your organization's own
    spend limit, is raised at once.

    The deadline is checked between attempts, not during one: an attempt that is running
    when it passes ends when its own timeouts say, and its answer is returned.
    """
    last_error: Exception | None = None
    retried = 0
    while True:
        remaining = deadline - clock()
        if remaining <= 0:
            raise AgentDidNotFinish(OUT_OF_TIME) from last_error
        try:
            return call(remaining)
        except RETRYABLE as err:
            if retried >= retries or _is_final(err):
                raise
            retried += 1
            wait = _wait_before_retry(retried, err, max_wait)
            if clock() + wait >= deadline:
                raise AgentDidNotFinish(OUT_OF_TIME) from err
            last_error = err
            sleep(wait)


def _is_final(err: Exception) -> bool:
    """True if the same request would fail again."""
    if isinstance(err, SPEND_LIMITS):
        return True
    return (
        isinstance(err, anthropic.APIStatusError)
        and err.response.headers.get("x-should-retry") == "false"
    )


def _wait_before_retry(attempt: int, err: Exception, max_wait: float) -> float:
    """Seconds to wait before retry `attempt`: what the server asked, else 2 ** (attempt - 1)."""
    asked = None
    if isinstance(err, anthropic.APIStatusError):
        asked = _retry_after(err.response.headers)
    wait = asked if asked is not None else 2.0 ** (attempt - 1)
    return min(wait, max_wait)


def _retry_after(headers: httpx2.Headers) -> float | None:
    """The wait a response asks for, in seconds, or None if it asks for none we can read."""
    millis = _seconds(headers.get("retry-after-ms"))
    if millis is not None:
        return millis / 1000
    value = headers.get("retry-after")
    if value is None:
        return None
    seconds = _seconds(value)
    if seconds is not None:
        return seconds
    try:  # an HTTP date
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError, OverflowError):  # OverflowError: a huge year
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, when.timestamp() - time.time())


def _seconds(value: str | None) -> float | None:
    """`value` as a finite number of at least 0, else None."""
    if value is None:
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) and number >= 0 else None
