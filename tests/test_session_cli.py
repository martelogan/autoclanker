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


def _init_plain_session(
    *,
    session_root: Path,
    session_id: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        main(
            [
                "session",
                "init",
                "--session-id",
                session_id,
                "--era-id",
                "era_dedup_v1",
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    capsys.readouterr()


def _write_candidate(tmp_path: Path, candidate_id: str) -> Path:
    candidate_path = tmp_path / f"{candidate_id}.json"
    candidate_path.write_text(
        json.dumps(
            {
                "candidate_id": candidate_id,
                "genotype": [
                    {"gene_id": "parser.matcher", "state_id": "matcher_compiled"}
                ],
            }
        ),
        encoding="utf-8",
    )
    return candidate_path


def _run_eval(
    *,
    session_root: Path,
    session_id: str,
    candidate_path: Path,
    capsys: pytest.CaptureFixture[str],
    seed: int = 7,
    replication_index: int = 0,
) -> dict[str, object]:
    assert (
        main(
            [
                "session",
                "run-eval",
                "--session-id",
                session_id,
                "--candidate-input",
                str(candidate_path),
                "--seed",
                str(seed),
                "--replication-index",
                str(replication_index),
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    return cast(dict[str, object], json.loads(capsys.readouterr().out))


def test_run_eval_is_idempotent_per_seed_replication_contract(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    session_root = tmp_path / "sessions"
    session_id = "run_id_dedup_demo"
    _init_plain_session(session_root=session_root, session_id=session_id, capsys=capsys)
    candidate_path = _write_candidate(tmp_path, "cand_dedup")

    first = _run_eval(
        session_root=session_root,
        session_id=session_id,
        candidate_path=candidate_path,
        capsys=capsys,
    )
    assert first["observation_count"] == 1
    assert first["deduplicated"] is False
    run_id = first["run_id"]
    assert isinstance(run_id, str) and run_id.startswith("sha256:")

    # A byte-identical re-run is deduplicated: the observation log keeps one
    # line and the existing observation is returned unchanged.
    second = _run_eval(
        session_root=session_root,
        session_id=session_id,
        candidate_path=candidate_path,
        capsys=capsys,
    )
    assert second["observation_count"] == 1
    assert second["deduplicated"] is True
    assert second["run_id"] == run_id
    assert cast(dict[str, object], second["result"])["run_id"] == run_id
    observations_path = session_root / session_id / "observations.jsonl"
    assert len(observations_path.read_text(encoding="utf-8").splitlines()) == 1

    # A different replication index is a deliberate replication, not a retry.
    third = _run_eval(
        session_root=session_root,
        session_id=session_id,
        candidate_path=candidate_path,
        capsys=capsys,
        replication_index=1,
    )
    assert third["observation_count"] == 2
    assert third["deduplicated"] is False
    assert third["run_id"] != run_id


def test_ingest_eval_dedups_identical_result(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    session_root = tmp_path / "sessions"
    session_id = "ingest_dedup_demo"
    _init_plain_session(session_root=session_root, session_id=session_id, capsys=capsys)
    candidate_path = _write_candidate(tmp_path, "cand_ingest_dedup")
    run_payload = _run_eval(
        session_root=session_root,
        session_id=session_id,
        candidate_path=candidate_path,
        capsys=capsys,
        seed=3,
    )
    result_payload = dict(cast(dict[str, object], run_payload["result"]))
    # Strip the stamped run_id: ingest must recompute the identical identity
    # from (session, candidate, seed, replication, contract digest).
    result_payload.pop("run_id", None)
    eval_path = tmp_path / "eval-dedup.json"
    eval_path.write_text(json.dumps(result_payload), encoding="utf-8")

    for _ in range(2):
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
        ingest_payload = json.loads(capsys.readouterr().out)
        assert ingest_payload["deduplicated"] is True
        assert ingest_payload["observation_count"] == 1
        assert ingest_payload["run_id"] == run_payload["run_id"]

    observations_path = session_root / session_id / "observations.jsonl"
    assert len(observations_path.read_text(encoding="utf-8").splitlines()) == 1


def test_session_init_refuses_existing_session_without_force(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    session_root = tmp_path / "sessions"
    session_id = "clobber_demo"
    _init_plain_session(session_root=session_root, session_id=session_id, capsys=capsys)
    candidate_path = _write_candidate(tmp_path, "cand_clobber")
    _run_eval(
        session_root=session_root,
        session_id=session_id,
        candidate_path=candidate_path,
        capsys=capsys,
    )
    session_path = session_root / session_id
    manifest_bytes = (session_path / "session_manifest.yaml").read_bytes()
    observations_bytes = (session_path / "observations.jsonl").read_bytes()

    assert (
        main(
            [
                "session",
                "init",
                "--session-id",
                session_id,
                "--era-id",
                "era_dedup_v2",
                "--session-root",
                str(session_root),
            ]
        )
        == 3
    )
    stderr = capsys.readouterr().err
    assert "already exists" in stderr
    assert "--force" in stderr
    assert "relock-contract" in stderr
    # The refused init left every prior artifact byte-intact.
    assert (session_path / "session_manifest.yaml").read_bytes() == manifest_bytes
    assert (session_path / "observations.jsonl").read_bytes() == observations_bytes


def test_session_init_force_archives_observations_and_records_event(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    session_root = tmp_path / "sessions"
    session_id = "force_reinit_demo"
    _init_plain_session(session_root=session_root, session_id=session_id, capsys=capsys)
    candidate_path = _write_candidate(tmp_path, "cand_force")
    _run_eval(
        session_root=session_root,
        session_id=session_id,
        candidate_path=candidate_path,
        capsys=capsys,
    )
    session_path = session_root / session_id
    previous_digest = json.loads(
        (session_path / "eval_contract.json").read_text(encoding="utf-8")
    )["contract_digest"]

    assert (
        main(
            [
                "session",
                "init",
                "--session-id",
                session_id,
                "--era-id",
                "era_dedup_v2",
                "--session-root",
                str(session_root),
                "--force",
            ]
        )
        == 0
    )
    reinit_payload = json.loads(capsys.readouterr().out)
    assert reinit_payload["observation_count"] == 0
    assert reinit_payload["era_id"] == "era_dedup_v2"
    artifact_paths = cast(dict[str, str], reinit_payload["artifact_paths"])
    assert artifact_paths["contract_events"] == str(
        session_path / "contract_events.jsonl"
    )

    # Stale evidence is archived, never mixed with the fresh contract.
    archived_observations = list(session_path.glob("observations.pre-reinit-*.jsonl"))
    assert len(archived_observations) == 1
    assert len(archived_observations[0].read_text(encoding="utf-8").splitlines()) == 1
    observations_path = session_path / "observations.jsonl"
    assert (
        not observations_path.exists()
        or not observations_path.read_text(encoding="utf-8").strip()
    )
    archived_eval_runs = list(session_path.glob("eval_runs.pre-reinit-*"))
    assert len(archived_eval_runs) == 1
    assert (archived_eval_runs[0] / "cand_force.json").exists()

    events = [
        cast(dict[str, object], json.loads(line))
        for line in (session_path / "contract_events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(events) == 1
    event = events[0]
    assert event["event"] == "force_reinit"
    assert event["archived_observations"] == 1
    assert event["previous_contract_digest"] == previous_digest
    assert isinstance(event["new_contract_digest"], str)
    assert isinstance(event["at"], str)
    assert isinstance(event["actor"], str) and event["actor"]
