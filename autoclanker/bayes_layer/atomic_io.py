"""Shared robustness primitives for file-backed session state.

Three mechanics that every state-write site builds on:

- ``atomic_write_text``: temp file in the destination directory + ``os.replace``
  so a crash mid-write can never corrupt an existing artifact;
- ``locked_file``: a bounded exclusive advisory lock (``fcntl.flock``) with a
  retry loop that raises a typed :class:`LockTimeout` instead of waiting
  forever;
- ``locked_append_line``: a single ``write()`` call under the advisory lock so
  concurrent appenders can never interleave partial lines.

On platforms without ``fcntl`` the lock helpers degrade to unlocked I/O
(fcntl-only advisory locking is established repo precedent in
``eval_contract.py``); atomic writes remain fully atomic everywhere.
"""

from __future__ import annotations

import os
import tempfile
import time

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Final

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms have no fcntl
    _fcntl = None

DEFAULT_LOCK_TIMEOUT_SEC: Final = 10.0
_LOCK_RETRY_INTERVAL_SEC: Final = 0.05


class LockTimeout(TimeoutError):
    """A bounded advisory-lock wait expired without acquiring the lock."""


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> Path:
    """Write ``text`` to ``path`` atomically (temp file + ``os.replace``).

    The temp file lives in ``path``'s directory (same filesystem, so the
    rename is atomic), is fsynced before the rename, and is removed on any
    failure so a crashed write never leaves residue or a torn artifact.
    """
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def _flock_exclusive_bounded(
    handle: IO[str], *, path: Path, timeout_sec: float
) -> None:
    if _fcntl is None:  # pragma: no cover - non-POSIX platforms have no fcntl
        return
    deadline = time.monotonic() + timeout_sec
    while True:
        try:
            _fcntl.flock(handle.fileno(), _fcntl.LOCK_EX | _fcntl.LOCK_NB)
            return
        except OSError as exc:
            if time.monotonic() >= deadline:
                raise LockTimeout(
                    f"Timed out after {timeout_sec:g}s waiting for an exclusive "
                    f"advisory lock on {path}."
                ) from exc
            time.sleep(_LOCK_RETRY_INTERVAL_SEC)


@contextmanager
def locked_file(
    path: Path,
    *,
    timeout_sec: float = DEFAULT_LOCK_TIMEOUT_SEC,
    mode: str = "a",
    encoding: str = "utf-8",
) -> Generator[IO[str]]:
    """Open ``path`` holding a bounded exclusive advisory lock on it.

    Lock either the file itself (appends) or a ``<path>.lock`` sidecar by
    passing that sidecar path explicitly. Waits at most ``timeout_sec``
    (50 ms retry loop), then raises :class:`LockTimeout` — never unbounded.
    """
    with path.open(mode, encoding=encoding) as handle:
        _flock_exclusive_bounded(handle, path=path, timeout_sec=timeout_sec)
        try:
            yield handle
        finally:
            handle.flush()
            if _fcntl is not None:
                _fcntl.flock(handle.fileno(), _fcntl.LOCK_UN)


def locked_append_line(
    path: Path,
    line: str,
    *,
    timeout_sec: float = DEFAULT_LOCK_TIMEOUT_SEC,
    encoding: str = "utf-8",
) -> Path:
    """Append ``line`` + newline to ``path`` as one write under the lock."""
    with locked_file(
        path, timeout_sec=timeout_sec, mode="a", encoding=encoding
    ) as handle:
        handle.write(line + "\n")
    return path
