# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""What the example agent asks Claude for, and the limits of a run.

Every request uses adaptive thinking, an explicit effort, and server-side fallbacks: if the
requested model declines a turn, another model may serve it (the spend summary counts those
turns). A thinking block that fails the conversation check is dropped instead of failing
the request, and the response reports it. No request sets ``temperature``, ``top_p``,
``top_k`` or a ``tool_choice``.
"""

from __future__ import annotations

import copy
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

EFFORTS: Final = ("low", "medium", "high", "xhigh", "max")
THINKING: Final[dict[str, Any]] = {
    "type": "adaptive",
    "block_binding": {"prefix_mismatch_behavior": "drop_block"},
}
BETAS: Final = ("server-side-fallback-2026-07-01", "thinking-binding-controls-2026-08-01")
FALLBACKS: Final = "default"


@dataclass(frozen=True)
class ClaudeSettings:
    """The model, its effort, and the limits of a run.

    :meth:`from_env` reads DRAINCHECK_LLM_MODEL, DRAINCHECK_LLM_EFFORT,
    DRAINCHECK_LLM_MAX_USD (the spend cap for the process) and DRAINCHECK_LLM_TRIAL_SECONDS
    (each trial's deadline: no model call starts after it, but one that is running can end
    after it).
    """

    model: str = "claude-opus-5-5"
    effort: str = "high"
    max_tokens: int = 16000
    max_usd: float = 10.0
    trial_seconds: float = 600.0

    @classmethod
    def from_env(cls, environ: Mapping[str, str] = os.environ) -> ClaudeSettings:
        """Settings from the environment. An unset or empty variable keeps the default.

        Raises ValueError naming the variable when a value is not usable.
        """
        defaults = cls()
        model = environ.get("DRAINCHECK_LLM_MODEL", "").strip() or defaults.model
        effort = environ.get("DRAINCHECK_LLM_EFFORT", "").strip().lower() or defaults.effort
        if effort not in EFFORTS:
            raise ValueError(
                f"DRAINCHECK_LLM_EFFORT must be one of {', '.join(EFFORTS)}, got {effort!r}"
            )
        return cls(
            model=model,
            effort=effort,
            max_tokens=defaults.max_tokens,
            max_usd=_positive(environ, "DRAINCHECK_LLM_MAX_USD", defaults.max_usd),
            trial_seconds=_positive(
                environ, "DRAINCHECK_LLM_TRIAL_SECONDS", defaults.trial_seconds
            ),
        )

    def request_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for ``client.beta.messages.create(...)``, minus messages and tools.

        The betas travel in the ``anthropic-beta`` header; the rest is the request body.
        """
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "thinking": copy.deepcopy(THINKING),
            "output_config": {"effort": self.effort},
            "betas": list(BETAS),
            "fallbacks": FALLBACKS,
        }

    def chat_model_kwargs(self) -> dict[str, Any]:
        """The same request, as ``ChatAnthropic`` (langchain-anthropic 1.7.13) arguments.

        ``fallbacks`` is not a ChatAnthropic field, so it goes in ``model_kwargs``, which
        ChatAnthropic merges into the request.
        """
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "thinking": copy.deepcopy(THINKING),
            "output_config": {"effort": self.effort},
            "betas": list(BETAS),
            "model_kwargs": {"fallbacks": FALLBACKS},
        }


def _positive(environ: Mapping[str, str], name: str, default: float) -> float:
    """A finite number above zero from `environ[name]`, or `default` when it is unset."""
    text = environ.get(name, "").strip()
    if not text:
        return default
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{name} must be a number above 0, got {text!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite number above 0, got {text!r}")
    return value
