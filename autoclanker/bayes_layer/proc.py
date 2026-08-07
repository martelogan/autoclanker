"""Bounded no-shell subprocess execution: one runner, whole-tree kill.

The bayes layer's sibling of ``goalloop/proc.py``: adapter commands and
upstream eval runs (``JsonSubprocessAdapter`` and the live-upstream adapters)
execute through this runner so a timed-out evaluation terminates as a whole
process tree instead of leaving the direct child's descendants (worker
processes, shell wrappers, trainers) running and mutating the workspace after
the honest ``timeout`` observation is recorded. On POSIX the command runs as
the leader of its own session, and when the wall-clock budget expires the
entire process group is SIGKILLed — covering every descendant that did not
itself escape into a new session via ``setsid()``. Such escapees are the known
residual (they defeat any process-group-based runner, coreutils ``timeout``
included) and are bounded by the post-kill pipe drain, so they can never turn
the enforced timeout back into an unbounded hang.

The primitive is deliberately a sibling of — not an import from —
``goalloop/proc.py``: the bayes-layer core keeps no dependency on the goalloop
package (goalloop is reachable only through its optional adapter), and the two
runners differ in shape by contract — charter gates are shell strings,
adapter commands are no-shell argv vectors.

Expiry surfaces as ``subprocess.TimeoutExpired`` raised after the group kill
and the bounded drain, so call sites keep the exact
``subprocess.run(timeout=...)`` exception contract they had before routing
through this runner.
"""

from __future__ import annotations

import os
import signal
import subprocess

from collections.abc import Sequence
from pathlib import Path
from typing import Final

_IS_POSIX: Final = os.name == "posix"
# Budget for draining the pipes after the kill. Normally the drain is instant
# (SIGKILL closed the command's ends), but a descendant that escaped into its
# own session can hold the pipes open; the drain must stay bounded rather
# than turn the enforced timeout back into a hang.
DEFAULT_DRAIN_TIMEOUT_SEC: Final = 5.0


def kill_process_group(process: subprocess.Popen[str]) -> None:
    """SIGKILL the command's whole process group, falling back to the child."""
    if _IS_POSIX:
        try:
            # start_new_session made the command a session leader, so its pid
            # doubles as the process-group id covering every descendant that
            # did not itself escape into a new session.
            os.killpg(process.pid, signal.SIGKILL)
            return
        except OSError:
            # The group is already gone (the command exited between the
            # timeout and the kill); fall back to the direct child.
            pass
    process.kill()


def _drained_text(value: object) -> str:
    """Coerce partial drain output (str, raw bytes chunks, or None) to text."""
    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return ""


def run_bounded_argv(
    command: Sequence[str],
    *,
    timeout_sec: float,
    cwd: Path | str | None = None,
    input_text: str | None = None,
    drain_timeout_sec: float = DEFAULT_DRAIN_TIMEOUT_SEC,
) -> subprocess.CompletedProcess[str]:
    """Run the no-shell ``command`` argv under ``timeout_sec`` seconds.

    On expiry the command's entire process group is killed (POSIX; elsewhere
    only the direct child can be killed), the partial output gathered so far
    is drained under a bounded budget, and ``subprocess.TimeoutExpired`` is
    raised — the same exception contract as ``subprocess.run(timeout=...)``,
    so callers' timeout handling is unchanged by routing through this runner.
    """
    argv = list(command)
    stdout: str
    stderr: str
    with subprocess.Popen(
        argv,
        shell=False,
        cwd=cwd,
        stdin=subprocess.PIPE if input_text is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=_IS_POSIX,
    ) as process:
        try:
            stdout, stderr = process.communicate(input=input_text, timeout=timeout_sec)
        except subprocess.TimeoutExpired as expiry:
            kill_process_group(process)
            try:
                # Retrying communication after TimeoutExpired loses no
                # output, and the kill closed the command's pipe ends, so
                # this drain is normally instant — but it stays bounded in
                # case an escaped descendant still holds the pipes open.
                stdout, stderr = process.communicate(timeout=drain_timeout_sec)
            except subprocess.TimeoutExpired as drain_expiry:
                stdout = _drained_text(drain_expiry.output)
                stderr = _drained_text(drain_expiry.stderr)
            raise subprocess.TimeoutExpired(
                argv, timeout_sec, output=stdout, stderr=stderr
            ) from expiry
    returncode = process.returncode
    if returncode is None:  # pragma: no cover - Popen.__exit__ waits the child
        returncode = -1
    return subprocess.CompletedProcess(
        args=argv,
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


__all__ = [
    "DEFAULT_DRAIN_TIMEOUT_SEC",
    "kill_process_group",
    "run_bounded_argv",
]
