from __future__ import annotations

import json
import threading

from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
import yaml

from autoclanker.bayes_layer.adapters.fixture import FixtureAdapter
from autoclanker.bayes_layer.session_store import FilesystemSessionStore
from autoclanker.bayes_layer.types import (
    JsonValue,
    SessionManifest,
    ValidAdapterConfig,
    to_json_value,
)
from autoclanker.cli import main
from goalloop.model import LoopPaths, atomic_write_text, loop_lock

ROOT = Path(__file__).resolve().parents[1]


def _manifest(session_root: Path, *, era_id: str) -> SessionManifest:
    return SessionManifest(
        session_id="atomic_demo",
        era_id=era_id,
        adapter_kind="fixture",
        adapter_execution_mode="fixture",
        session_root=str(session_root),
        created_at="2026-07-17T00:00:00+00:00",
        preview_required=True,
    )


def _fixture_adapter() -> FixtureAdapter:
    return FixtureAdapter(
        ValidAdapterConfig(
            kind="fixture",
            mode="fixture",
            session_root=".autoclanker",
        )
    )


def _tmp_residue(root: Path) -> list[Path]:
    return [item for item in root.rglob("*") if item.is_file() and ".tmp" in item.name]


def test_manifest_write_is_atomic_under_simulated_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FilesystemSessionStore(root=tmp_path)
    store.write_manifest(_manifest(tmp_path, era_id="era_001"))
    manifest_path = tmp_path / "atomic_demo" / "session_manifest.yaml"
    original_bytes = manifest_path.read_bytes()

    def _crash(src: object, dst: object) -> None:
        raise OSError("simulated crash during rename")

    monkeypatch.setattr("autoclanker.bayes_layer.atomic_io.os.replace", _crash)
    with pytest.raises(OSError, match="simulated crash"):
        store.write_manifest(_manifest(tmp_path, era_id="era_002"))
    monkeypatch.undo()

    # The prior manifest is byte-identical and still parseable.
    assert manifest_path.read_bytes() == original_bytes
    assert store.load_manifest("atomic_demo").era_id == "era_001"


def test_artifact_bytes_keep_sorted_keys_and_trailing_newline(
    tmp_path: Path,
) -> None:
    store = FilesystemSessionStore(root=tmp_path)
    payload: dict[str, JsonValue] = {"zeta": 1, "alpha": {"b": 2, "a": 3}}
    written = store.write_surface_snapshot("atomic_demo", payload)
    assert written.read_text(encoding="utf-8") == (
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )

    manifest = _manifest(tmp_path, era_id="era_001")
    manifest_path = store.write_manifest(manifest)
    manifest_payload = cast(dict[str, object], to_json_value(manifest))
    assert manifest_path.read_text(encoding="utf-8") == yaml.safe_dump(
        manifest_payload,
        sort_keys=False,
    )


def test_concurrent_observation_appends_do_not_interleave(tmp_path: Path) -> None:
    store = FilesystemSessionStore(root=tmp_path)
    store.write_manifest(_manifest(tmp_path, era_id="era_003"))
    adapter = _fixture_adapter()
    genotype = adapter.build_registry().default_genotype()
    per_worker = 25

    def _writer(worker: int) -> None:
        for index in range(per_worker):
            observation = adapter.evaluate_candidate(
                era_id="era_003",
                candidate_id=f"cand_w{worker}_{index}",
                genotype=genotype,
                seed=worker * per_worker + index,
            )
            store.append_observation("atomic_demo", observation)

    threads = [threading.Thread(target=_writer, args=(worker,)) for worker in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    observations = store.read_observations("atomic_demo")
    assert len(observations) == 2 * per_worker
    assert len({item.candidate_id for item in observations}) == 2 * per_worker


def test_observation_serializers_refuse_non_finite_values(tmp_path: Path) -> None:
    """Belt and braces under the validation walk: even if a non-finite value
    escaped every intake check, the observation serializers (allow_nan=False)
    fail before any bytes are written, so observations.jsonl can never gain
    a line that strict RFC 8259 readers cannot parse."""
    store = FilesystemSessionStore(root=tmp_path)
    store.write_manifest(_manifest(tmp_path, era_id="era_004"))
    adapter = _fixture_adapter()
    observation = adapter.evaluate_candidate(
        era_id="era_004",
        candidate_id="cand_nan",
        genotype=adapter.build_registry().default_genotype(),
        seed=0,
    )
    poisoned = replace(
        observation,
        raw_metrics={**observation.raw_metrics, "custom": float("nan")},
        run_id="sha256:" + "cd" * 32,
    )
    observations_path = tmp_path / "atomic_demo" / "observations.jsonl"
    with pytest.raises(ValueError, match="not JSON compliant"):
        store.append_observation("atomic_demo", poisoned)
    with pytest.raises(ValueError, match="not JSON compliant"):
        store.append_observation_if_absent("atomic_demo", poisoned)
    assert not observations_path.exists()


def test_no_tmp_residue_after_session_pipeline(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    session_root = tmp_path / "sessions"
    beliefs_path = ROOT / "examples/human_beliefs/basic_session.yaml"

    assert (
        main(
            [
                "session",
                "init",
                "--beliefs-input",
                str(beliefs_path),
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    init_output = json.loads(capsys.readouterr().out)
    session_id = str(init_output["session_id"])
    assert (
        main(
            [
                "session",
                "apply-beliefs",
                "--session-id",
                session_id,
                "--preview-digest",
                str(init_output["preview_digest"]),
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    capsys.readouterr()

    adapter = _fixture_adapter()
    eval_result = adapter.evaluate_candidate(
        era_id="era_003",
        candidate_id="cand_atomic",
        genotype=adapter.build_registry().default_genotype(),
        seed=11,
    )
    eval_path = tmp_path / "eval.json"
    eval_path.write_text(
        json.dumps(to_json_value(eval_result), indent=2), encoding="utf-8"
    )
    assert (
        main(
            [
                "session",
                "ingest-eval",
                "--session-id",
                session_id,
                "--input",
                str(eval_path),
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        main(
            [
                "session",
                "fit",
                "--session-id",
                session_id,
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    capsys.readouterr()

    # Every artifact write (JSON, YAML, JSONL, markdown, figures) went through
    # a temp-file + rename; nothing may leave temp residue behind.
    assert _tmp_residue(session_root / session_id) == []


def test_goalloop_atomic_write_survives_simulated_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "goalloop.tracker.md"
    atomic_write_text(target, "# generation 1\n")

    def _crash(src: object, dst: object) -> None:
        raise OSError("simulated crash during rename")

    monkeypatch.setattr("goalloop.model.os.replace", _crash)
    with pytest.raises(OSError, match="simulated crash"):
        atomic_write_text(target, "# generation 2\n")
    monkeypatch.undo()

    assert target.read_text(encoding="utf-8") == "# generation 1\n"
    assert [item.name for item in tmp_path.iterdir()] == ["goalloop.tracker.md"]


def test_goalloop_loop_lock_times_out_bounded(tmp_path: Path) -> None:
    paths = LoopPaths(root=tmp_path)
    with (
        loop_lock(paths),
        pytest.raises(ValueError, match="Timed out"),
        loop_lock(paths, timeout_sec=0.4),
    ):
        pass  # pragma: no cover - the lock acquisition must fail
