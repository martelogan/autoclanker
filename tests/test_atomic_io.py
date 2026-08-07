from __future__ import annotations

import json
import threading
import time

from pathlib import Path
from typing import cast

import pytest

from autoclanker.bayes_layer.atomic_io import (
    LockTimeout,
    atomic_write_text,
    locked_append_line,
    locked_file,
)


def test_atomic_write_survives_simulated_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "artifact.json"
    atomic_write_text(target, '{"generation": 1}\n')

    def _crash(src: object, dst: object) -> None:
        raise OSError("simulated crash during rename")

    monkeypatch.setattr("autoclanker.bayes_layer.atomic_io.os.replace", _crash)
    with pytest.raises(OSError, match="simulated crash"):
        atomic_write_text(target, '{"generation": 2}\n')
    # The original artifact bytes are intact after the simulated crash.
    assert target.read_text(encoding="utf-8") == '{"generation": 1}\n'

    monkeypatch.undo()
    atomic_write_text(target, '{"generation": 3}\n')
    assert target.read_text(encoding="utf-8") == '{"generation": 3}\n'
    # No orphan temp files after a subsequent successful write.
    assert [item.name for item in tmp_path.iterdir()] == ["artifact.json"]


def test_locked_append_serializes_concurrent_writers(tmp_path: Path) -> None:
    target = tmp_path / "observations.jsonl"
    lines_per_worker = 200

    def _writer(worker: int) -> None:
        for index in range(lines_per_worker):
            locked_append_line(target, json.dumps({"worker": worker, "index": index}))

    threads = [threading.Thread(target=_writer, args=(worker,)) for worker in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    lines = target.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 * lines_per_worker
    parsed = [cast(dict[str, int], json.loads(line)) for line in lines]
    seen = {(item["worker"], item["index"]) for item in parsed}
    assert len(seen) == 2 * lines_per_worker


def test_lock_times_out_bounded(tmp_path: Path) -> None:
    target = tmp_path / "contended.jsonl"
    started = time.monotonic()
    with (
        locked_file(target, timeout_sec=5.0),
        pytest.raises(LockTimeout),
        locked_file(target, timeout_sec=0.4),
    ):
        pass  # pragma: no cover - the lock acquisition must fail
    elapsed = time.monotonic() - started
    assert elapsed < 15.0
