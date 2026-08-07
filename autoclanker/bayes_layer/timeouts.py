"""Env-carried, digest-neutral timeout knobs for bayes_layer subprocesses.

Every subprocess launched by the bayes layer (adapter commands, upstream eval
runs, git helpers) must run under a bounded wall-clock timeout. The knobs are
environment variables, deliberately not adapter-config metadata: a metadata
knob would join ``adapter_config_digest`` and invalidate every locked session
whenever an operator tuned a timeout. Values are read at call time so tests
and operators can shrink them without rebuilding adapters.

Invalid values (unparseable, non-positive, non-finite, empty) fall back to
the generous defaults so a bad environment can never disable the bound or
turn it into a zero-second trip wire — ``nan`` and ``inf`` are rejected
explicitly because a NaN or infinite deadline never fires.
"""

from __future__ import annotations

import math
import os

from typing import Final

SUBPROCESS_TIMEOUT_ENV: Final = "AUTOCLANKER_SUBPROCESS_TIMEOUT_SEC"
GIT_TIMEOUT_ENV: Final = "AUTOCLANKER_GIT_TIMEOUT_SEC"
DEFAULT_SUBPROCESS_TIMEOUT_SEC: Final = 1800.0
DEFAULT_GIT_TIMEOUT_SEC: Final = 120.0


def _env_timeout_sec(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if not math.isfinite(value) or value <= 0.0:
        return default
    return value


def subprocess_timeout_sec() -> float:
    """Bounded wall-clock budget for adapter and eval subprocesses."""
    return _env_timeout_sec(SUBPROCESS_TIMEOUT_ENV, DEFAULT_SUBPROCESS_TIMEOUT_SEC)


def git_timeout_sec() -> float:
    """Bounded wall-clock budget for git helper subprocesses."""
    return _env_timeout_sec(GIT_TIMEOUT_ENV, DEFAULT_GIT_TIMEOUT_SEC)


__all__ = [
    "DEFAULT_GIT_TIMEOUT_SEC",
    "DEFAULT_SUBPROCESS_TIMEOUT_SEC",
    "GIT_TIMEOUT_ENV",
    "SUBPROCESS_TIMEOUT_ENV",
    "git_timeout_sec",
    "subprocess_timeout_sec",
]
