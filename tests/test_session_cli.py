from __future__ import annotations

import json

from pathlib import Path
from typing import cast

import pytest

from autoclanker.bayes_layer.adapters.fixture import FixtureAdapter
from autoclanker.bayes_layer.types import ValidAdapterConfig, to_json_value
from autoclanker.cli import main

ROOT = Path(__file__).resolve().parents[1]


def _fixture_adapter() -> FixtureAdapter:
    return FixtureAdapter(
        ValidAdapterConfig(
            kind="fixture",
            mode="fixture",
            session_root=".autoclanker",
        )
    )


def _build_session_with_one_observation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> tuple[Path, str]:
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
        candidate_id="cand_quarantine",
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
    return session_root, session_id


def test_corrupt_observation_line_is_quarantined_not_fatal(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    session_root, session_id = _build_session_with_one_observation(tmp_path, capsys)
    observations_path = session_root / session_id / "observations.jsonl"
    quarantine_path = session_root / session_id / "observations.quarantine.jsonl"
    with observations_path.open("a", encoding="utf-8") as handle:
        handle.write("{broken\n")

    # status stays readable: rc 0, corrupt line counted, valid count unchanged.
    assert (
        main(
            [
                "session",
                "status",
                "--session-id",
                session_id,
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    status_output = json.loads(capsys.readouterr().out)
    assert status_output["observation_count"] == 1
    assert status_output["quarantined_observation_count"] == 1
    artifact_paths = cast(dict[str, str], status_output["artifact_paths"])
    assert artifact_paths["observations_quarantine"] == str(quarantine_path)

    # The corrupt line was copied to the sidecar; the log itself is untouched.
    assert quarantine_path.exists()
    sidecar_lines = quarantine_path.read_text(encoding="utf-8").splitlines()
    assert len(sidecar_lines) == 1
    record = cast(dict[str, object], json.loads(sidecar_lines[0]))
    assert record["raw_line"] == "{broken"
    assert record["source_line"] == 2
    assert "Invalid JSON line" in str(record["error"])
    assert isinstance(record["line_sha256"], str)
    assert "{broken" in observations_path.read_text(encoding="utf-8")

    # fit proceeds over the remaining valid rows.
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
    fit_output = json.loads(capsys.readouterr().out)
    assert fit_output["observation_count"] == 1

    # A second status call adds no duplicate sidecar entries (idempotent).
    assert (
        main(
            [
                "session",
                "status",
                "--session-id",
                session_id,
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    second_status = json.loads(capsys.readouterr().out)
    assert second_status["quarantined_observation_count"] == 1
    assert second_status["observation_count"] == 1
    assert len(quarantine_path.read_text(encoding="utf-8").splitlines()) == 1
