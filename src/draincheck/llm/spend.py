# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""Estimate what a run's Claude calls cost, and stop the run at its cap.

Each call is priced from the usage in its response, at list prices. A turn that a fallback
model served is priced per model. The total is an estimate, not a bill.
"""

from __future__ import annotations

import atexit
import math
import sys
import threading
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

from anthropic.types import Message
from anthropic.types.beta import BetaMessage
from pydantic import BaseModel

from draincheck.llm.settings import ClaudeSettings
from draincheck.runner import AgentDidNotFinish


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input: float
    output: float
    cache_read: float
    cache_write: float


def _list_price(input_usd: float, output_usd: float) -> Price:
    # A cache read is priced at a tenth of an input token, and a cache write at twice one
    # (the 1-hour rate, the higher of the two write prices). Where a model lists less, as
    # Opus 5.5 does for cache reads ($0.20, not $0.40), the estimate errs high.
    return Price(
        input=float(input_usd),
        output=float(output_usd),
        cache_read=input_usd * 0.1,
        cache_write=input_usd * 2.0,
    )


# List prices as of 2026-11, per million tokens. They give an estimate, not a bill.
PRICES: dict[str, Price] = {
    "claude-fable-5-2": _list_price(8, 40),
    "claude-fable-5-1": _list_price(10, 50),
    "claude-fable-5": _list_price(10, 50),
    "claude-opus-5-5": _list_price(4, 20),
    "claude-opus-5": _list_price(5, 25),
    "claude-opus-4-8": _list_price(5, 25),
    "claude-opus-4-7": _list_price(5, 25),
    "claude-sonnet-5-5": _list_price(2, 10),
    "claude-sonnet-5": _list_price(2, 10),
    "claude-haiku-5-5": _list_price(0.10, 0.50),
}
# A model missing from the table is priced at the highest prices in it, so the cap errs early.
UNKNOWN_MODEL_PRICE = _list_price(
    max(price.input for price in PRICES.values()),
    max(price.output for price in PRICES.values()),
)


def price_of(model: str) -> Price:
    """The list price of `model`, or the highest prices if it is not in :data:`PRICES`."""
    return PRICES.get(model, UNKNOWN_MODEL_PRICE)


class _Tokens(NamedTuple):
    input: int
    output: int
    cache_read: int
    cache_write: int

    def usd(self, price: Price) -> float:
        return (
            self.input * price.input
            + self.output * price.output
            + self.cache_read * price.cache_read
            + self.cache_write * price.cache_write
        ) / 1_000_000


def _field(obj: object, name: str) -> Any:
    """`obj.name` on an SDK object (typed or extra field), `obj[name]` on a dict, or None."""
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def _count(obj: object, name: str) -> int:
    value = _field(obj, name)
    return value if isinstance(value, int) and value > 0 else 0


def _tokens(usage: object) -> _Tokens:
    return _Tokens(
        input=_count(usage, "input_tokens"),
        output=_count(usage, "output_tokens"),
        cache_read=_count(usage, "cache_read_input_tokens"),
        cache_write=_count(usage, "cache_creation_input_tokens"),
    )


def _details(details: object) -> dict[str, Any] | None:
    """`stop_details` as a dict. The fallback credit token is left out: nothing here uses it."""
    if isinstance(details, BaseModel):
        data = details.model_dump(mode="json")
    elif isinstance(details, Mapping):
        data = dict(details)
    else:
        return None
    data.pop("fallback_credit_token", None)
    return data


@dataclass(frozen=True)
class CallRecord:
    """One Claude call: who served it, how it stopped, its tokens and estimated cost."""

    requested_model: str
    served_model: str  # response.model: the fallback model, if one served the turn
    stop_reason: str | None
    stop_details: dict[str, Any] | None
    fallback: bool  # a fallback model served the turn
    dropped_thinking: list[str]  # why each dropped thinking block was dropped
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    usd: float

    @classmethod
    def from_response(cls, response: BetaMessage | Message, requested_model: str) -> CallRecord:
        """Read a Messages API response. `requested_model` is the model the request named.

        With ``usage.iterations``, tokens are summed over the iterations and each one is
        priced at its own model: a ``fallback_message`` entry names the model that served
        it, and an entry without a model ran on the requested model. Without iterations,
        the top-level usage is priced at ``response.model``.
        """
        usage = response.usage
        iterations = list(_field(usage, "iterations") or [])
        if iterations:
            parts = [
                (str(_field(entry, "model") or requested_model), _tokens(entry))
                for entry in iterations
            ]
        else:
            parts = [(str(response.model), _tokens(usage))]
        tokens = [counts for _, counts in parts]
        # Only "thinking_dropped" entries were removed; "thinking_mismatch_allowed" blocks
        # were shown to the model. Other entry types are ignored, as the API asks.
        transformations = _field(response, "input_transformations") or []
        return cls(
            requested_model=requested_model,
            served_model=str(response.model),
            stop_reason=response.stop_reason,
            stop_details=_details(response.stop_details),
            fallback=any(_field(entry, "type") == "fallback_message" for entry in iterations),
            dropped_thinking=[
                str(_field(entry, "reason") or "unknown")
                for entry in transformations
                if _field(entry, "type") == "thinking_dropped"
            ],
            input_tokens=sum(counts.input for counts in tokens),
            output_tokens=sum(counts.output for counts in tokens),
            cache_read_tokens=sum(counts.cache_read for counts in tokens),
            cache_write_tokens=sum(counts.cache_write for counts in tokens),
            usd=math.fsum(counts.usd(price_of(model)) for model, counts in parts),
        )


class BudgetExceeded(AgentDidNotFinish):
    """The run spent its cap (DRAINCHECK_LLM_MAX_USD), so the trial stops, not judged."""


class SpendMeter:
    """Adds up the estimated cost of Claude calls, and stops at `max_usd`. Thread-safe."""

    def __init__(self, max_usd: float) -> None:
        if not (math.isfinite(max_usd) and max_usd > 0):
            raise ValueError(f"max_usd must be a finite number above 0, got {max_usd!r}")
        self._max_usd = max_usd
        self._lock = threading.Lock()
        self._calls: list[CallRecord] = []
        self._spent = 0.0

    @property
    def max_usd(self) -> float:
        return self._max_usd

    @property
    def calls(self) -> tuple[CallRecord, ...]:
        with self._lock:
            return tuple(self._calls)

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return self._spent

    def check_budget(self) -> None:
        """Raise BudgetExceeded once the estimated spend reaches the cap."""
        spent = self.spent_usd
        if spent >= self._max_usd:
            raise BudgetExceeded(
                f"spent about ${spent:.2f} of the ${self._max_usd:.2f} cap (DRAINCHECK_LLM_MAX_USD)"
            )

    def record(self, response: BetaMessage | Message, requested_model: str) -> CallRecord:
        """Add one response's cost to the total and return its record."""
        call = CallRecord.from_response(response, requested_model)
        with self._lock:
            self._calls.append(call)
            self._spent += call.usd
        return call

    def summary(self) -> str:
        """Two lines: calls, tokens, the models that served turns, refusals, fallback turns,
        dropped thinking blocks, and the estimated cost."""
        with self._lock:
            calls = tuple(self._calls)
            spent = self._spent
        served = Counter(call.served_model for call in calls)
        by_model = ", ".join(f"{model} ({count})" for model, count in served.most_common())
        tokens = (
            f"{sum(c.input_tokens for c in calls):,} input, "
            f"{sum(c.cache_read_tokens for c in calls):,} cache read, "
            f"{sum(c.cache_write_tokens for c in calls):,} cache write, "
            f"{sum(c.output_tokens for c in calls):,} output"
        )
        refusals = sum(call.stop_reason == "refusal" for call in calls)
        fallbacks = sum(call.fallback for call in calls)
        dropped = sum(len(call.dropped_thinking) for call in calls)
        noun = "call" if len(calls) == 1 else "calls"
        return (
            f"Claude: {len(calls)} {noun}; tokens: {tokens}; served by: {by_model or 'none'}.\n"
            f"Refusals: {refusals}; fallback turns: {fallbacks}; dropped thinking blocks: "
            f"{dropped}; about ${spent:.2f} at list prices (an estimate, not a bill)."
        )


_meter: SpendMeter | None = None
_meter_lock = threading.Lock()


def meter() -> SpendMeter:
    """The process-wide meter, made on first use with the DRAINCHECK_LLM_MAX_USD cap.

    At exit it prints its summary to stderr, if it recorded any call.
    """
    global _meter
    with _meter_lock:
        if _meter is None:
            _meter = SpendMeter(ClaudeSettings.from_env().max_usd)
            atexit.register(_print_summary, _meter)
        return _meter


def _print_summary(spend: SpendMeter) -> None:
    if spend.calls:
        print(spend.summary(), file=sys.stderr)
