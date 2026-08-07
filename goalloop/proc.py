"""Bounded shell execution for charter gates: one runner, whole-tree kill.

Both gate runners — the goalloop CLI (``gate``/``goal``) and autoclanker's
goalloop adapter — execute charter gates through this module so the timeout
semantics can never drift between them. On POSIX each gate runs as the leader
of its own session, and when the wall-clock budget expires the entire process
group is killed — not just the shell — taking with it every descendant
(``&&`` chains, backgrounded children, build or test runners) that did not
itself escape into a new session via ``setsid()``. Such escapees are the
known residual — they defeat any process-group-based runner, coreutils
``timeout`` included — and are bounded by the post-kill pipe drain below, so
they can never turn the enforced timeout back into a hang.
Output is captured as raw bytes and replace-decoded, so a gate killed mid
UTF-8 sequence still yields a usable forensic tail instead of a decode error.
"""

from __future__ import annotations

import os
import signal
import subprocess

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from goalloop.model import decoded_stream

_IS_POSIX: Final = os.name == "posix"
# Budget for draining the pipes after the kill. Normally the drain is instant
# (SIGKILL closed the gate's ends), but a descendant that escaped into its
# own session can hold the pipes open; the drain must stay bounded rather
# than turn the enforced timeout back into a hang.
DEFAULT_DRAIN_TIMEOUT_SEC: Final = 5.0


@dataclass(frozen=True, slots=True)
class ShellRunResult:
    """Outcome of one bounded shell command.

    ``exit_code`` is the shell's raw status (negative for a signal death; a
    timed-out run typically reports the SIGKILL). Callers own the mapping of
    a timeout onto their documented conventions — goalloop reports exit 124 —
    so ``timed_out`` is the authoritative flag here.
    """

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool


def kill_process_group(process: subprocess.Popen[bytes]) -> None:
    """SIGKILL the gate's whole process group, falling back to the child."""
    if _IS_POSIX:
        try:
            # start_new_session made the shell a session leader, so its pid
            # doubles as the process-group id covering every descendant that
            # did not itself escape into a new session.
            os.killpg(process.pid, signal.SIGKILL)
            return
        except OSError:
            # The group is already gone (the shell exited between the timeout
            # and the kill); fall back to the direct child.
            pass
    process.kill()


def run_bounded_shell(
    command: str,
    *,
    cwd: Path | str,
    timeout_sec: float,
    env: Mapping[str, str] | None = None,
    drain_timeout_sec: float = DEFAULT_DRAIN_TIMEOUT_SEC,
) -> ShellRunResult:
    """Run ``command`` through the shell under ``timeout_sec`` seconds.

    On expiry the command's entire process group is killed (POSIX; elsewhere
    only the direct child can be killed) and the partial output gathered so
    far is returned with ``timed_out=True`` — expiry is always reported,
    never an unbounded hang.
    """
    stdout: bytes | None
    stderr: bytes | None
    timed_out = False
    with subprocess.Popen(
        command,
        shell=True,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=_IS_POSIX,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            timed_out = True
            kill_process_group(process)
            try:
                # Retrying communication after TimeoutExpired loses no
                # output, and the kill closed the gate's pipe ends, so this
                # drain is normally instant — but it stays bounded in case
                # an escaped descendant still holds the pipes open.
                stdout, stderr = process.communicate(timeout=drain_timeout_sec)
            except subprocess.TimeoutExpired as drain_exc:
                stdout = drain_exc.stdout
                stderr = drain_exc.stderr
    exit_code = process.returncode
    if exit_code is None:  # pragma: no cover - Popen.__exit__ waits the child
        exit_code = -1
    return ShellRunResult(
        exit_code=exit_code,
        stdout=decoded_stream(stdout),
        stderr=decoded_stream(stderr),
        timed_out=timed_out,
    )


__all__ = [
    "DEFAULT_DRAIN_TIMEOUT_SEC",
    "ShellRunResult",
    "kill_process_group",
    "run_bounded_shell",
]
