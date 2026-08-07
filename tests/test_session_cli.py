from __future__ import annotations

import argparse
import json
import threading

from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest

from autoclanker.bayes_layer import cli_session
from autoclanker.bayes_layer.adapters.fixture import FixtureAdapter
from autoclanker.bayes_layer.cli_session import (
    handle_apply_beliefs,
    handle_ingest_eval,
    handle_relock_contract,
    handle_run_eval,
)
from autoclanker.bayes_layer.session_store import FilesystemSessionStore
from autoclanker.bayes_layer.types import (
    JsonValue,
    SessionFailure,
    ValidAdapterConfig,
    ValidationFailure,
    to_json_value,
)
from autoclanker.cli import EXIT_SESSION_ERROR, EXIT_VALIDATION_ERROR, main
from tests.compliance import covers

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


def test_concurrent_quarantine_readers_append_corrupt_line_once(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two readers race the corrupt-line quarantine against a session holding
    one corrupt observation. The load-existing-digests + membership test +
    append must happen under one held sidecar lock, so both readers observing
    the same corrupt line can never both append it. Synchronizing both threads
    at the entry of the quarantine helper forces the window the pre-fix code
    left open (load outside the lock → two appends); the fix must collapse it
    to exactly one sidecar record, honoring the reader's content-hash
    idempotence docstring cross-thread and cross-process."""
    session_root, session_id = _build_session_with_one_observation(tmp_path, capsys)
    observations_path = session_root / session_id / "observations.jsonl"
    quarantine_path = session_root / session_id / "observations.quarantine.jsonl"
    with observations_path.open("a", encoding="utf-8") as handle:
        handle.write("{broken\n")

    # Force both readers inside the quarantine helper simultaneously, so the
    # load+check+append genuinely races. With the check-under-lock fix the
    # sidecar append lock serializes them into a single record.
    entry_barrier = threading.Barrier(2)
    original_quarantine = (
        FilesystemSessionStore._quarantine_observation_line  # pyright: ignore[reportPrivateUsage]
    )

    def _barriered_quarantine(
        self: FilesystemSessionStore, *args: object, **kwargs: object
    ) -> None:
        entry_barrier.wait(timeout=10)
        original_quarantine(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        FilesystemSessionStore,
        "_quarantine_observation_line",
        _barriered_quarantine,
    )

    store = FilesystemSessionStore(root=session_root)
    start_barrier = threading.Barrier(2)
    counts: list[int] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def _read() -> None:
        start_barrier.wait(timeout=10)
        try:
            _observations, quarantined = store.read_observations_with_quarantine(
                session_id
            )
        except BaseException as exc:  # noqa: BLE001 - surfaced via assertion
            with lock:
                errors.append(exc)
            return
        with lock:
            counts.append(quarantined)

    threads = [threading.Thread(target=_read) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors
    # Each reader still reports the one corrupt line it skipped...
    assert counts == [1, 1]
    # ...but the sidecar holds exactly one record: the concurrent readers did
    # not double-append the same content-hashed digest.
    sidecar_lines = quarantine_path.read_text(encoding="utf-8").splitlines()
    assert len(sidecar_lines) == 1
    record = cast(dict[str, object], json.loads(sidecar_lines[0]))
    assert record["raw_line"] == "{broken"
    assert isinstance(record["line_sha256"], str)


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

    # A payload carrying the matching content-derived run_id round-trips:
    # the caller key agrees with the recomputed identity, so it is accepted
    # and dedups against the same observation.
    stamped_payload = dict(cast(dict[str, object], run_payload["result"]))
    assert stamped_payload["run_id"] == run_payload["run_id"]
    stamped_path = tmp_path / "eval-dedup-stamped.json"
    stamped_path.write_text(json.dumps(stamped_payload), encoding="utf-8")
    assert (
        main(
            [
                "session",
                "ingest-eval",
                "--session-id",
                session_id,
                "--input",
                str(stamped_path),
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    stamped_ingest = json.loads(capsys.readouterr().out)
    assert stamped_ingest["deduplicated"] is True
    assert stamped_ingest["observation_count"] == 1
    assert stamped_ingest["run_id"] == run_payload["run_id"]

    observations_path = session_root / session_id / "observations.jsonl"
    assert len(observations_path.read_text(encoding="utf-8").splitlines()) == 1


def test_ingest_eval_rejects_spoofed_run_id(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A caller-supplied run_id that disagrees with the content-derived
    identity is rejected fail-closed: byte-identical results can never be
    split into separate observations by relabeling the run_id."""
    session_root = tmp_path / "sessions"
    session_id = "ingest_spoof_demo"
    _init_plain_session(session_root=session_root, session_id=session_id, capsys=capsys)
    candidate_path = _write_candidate(tmp_path, "cand_ingest_spoof")
    run_payload = _run_eval(
        session_root=session_root,
        session_id=session_id,
        candidate_path=candidate_path,
        capsys=capsys,
        seed=4,
    )
    spoofed_payload = dict(cast(dict[str, object], run_payload["result"]))
    spoofed_payload["run_id"] = "caller-chosen-alias"
    spoofed_path = tmp_path / "eval-spoofed.json"
    spoofed_path.write_text(json.dumps(spoofed_payload), encoding="utf-8")

    exit_code = main(
        [
            "session",
            "ingest-eval",
            "--session-id",
            session_id,
            "--input",
            str(spoofed_path),
            "--session-root",
            str(session_root),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == EXIT_SESSION_ERROR
    assert "content-derived" in captured.err
    assert "caller-chosen-alias" in captured.err

    # The rejected payload appended nothing: the log still holds exactly the
    # one observation with its content-derived identity.
    observations_path = session_root / session_id / "observations.jsonl"
    lines = observations_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert (
        cast(dict[str, object], json.loads(lines[0]))["run_id"] == run_payload["run_id"]
    )


def _write_candidate_with_state(
    tmp_path: Path, candidate_id: str, *, state_id: str
) -> Path:
    candidate_path = tmp_path / f"{candidate_id}_{state_id}.json"
    candidate_path.write_text(
        json.dumps(
            {
                "candidate_id": candidate_id,
                "genotype": [{"gene_id": "parser.matcher", "state_id": state_id}],
            }
        ),
        encoding="utf-8",
    )
    return candidate_path


def test_run_eval_refuses_reused_candidate_id_with_changed_genotype(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A candidate_id reused under a *different* genotype (a caller mistake or
    positional-pool regeneration drift) is refused fail-closed: the
    content-derived run_id hashes the id but not the genotype, so without this
    check the changed candidate would be silently deduplicated and the stored
    candidate's measurement returned as if it were the new one. Observation
    identity stays honest — a changed candidate must use a distinct id."""
    session_root = tmp_path / "sessions"
    session_id = "run_eval_alias_demo"
    _init_plain_session(session_root=session_root, session_id=session_id, capsys=capsys)

    first_candidate = _write_candidate_with_state(
        tmp_path, "same-id", state_id="matcher_compiled"
    )
    first = _run_eval(
        session_root=session_root,
        session_id=session_id,
        candidate_path=first_candidate,
        capsys=capsys,
    )
    assert first["deduplicated"] is False
    run_id = first["run_id"]

    aliased_candidate = _write_candidate_with_state(
        tmp_path, "same-id", state_id="matcher_jit"
    )
    exit_code = main(
        [
            "session",
            "run-eval",
            "--session-id",
            session_id,
            "--candidate-input",
            str(aliased_candidate),
            "--seed",
            "7",
            "--replication-index",
            "0",
            "--session-root",
            str(session_root),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == EXIT_SESSION_ERROR
    assert "reused for a different genotype" in captured.err
    assert "same-id" in captured.err

    # Nothing was appended and nothing overwritten: the one stored observation
    # keeps its original genotype and content-derived identity.
    observations_path = session_root / session_id / "observations.jsonl"
    lines = observations_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    stored = cast(dict[str, object], json.loads(lines[0]))
    assert stored["run_id"] == run_id
    stored_genotype = cast("list[dict[str, str]]", stored["intended_genotype"])
    assert [ref["state_id"] for ref in stored_genotype] == ["matcher_compiled"]

    # A byte-identical re-run of the ORIGINAL candidate still dedups cleanly.
    replay = _run_eval(
        session_root=session_root,
        session_id=session_id,
        candidate_path=first_candidate,
        capsys=capsys,
    )
    assert replay["deduplicated"] is True
    assert replay["run_id"] == run_id


def test_ingest_eval_refuses_reused_candidate_id_with_changed_genotype(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The ingest-side dedup shares the run-eval aliasing exposure: a result
    reusing (candidate, seed, replication, contract) under a changed genotype
    must be refused, not silently absorbed as a dedup that keeps the stored
    candidate's measurement."""
    session_root = tmp_path / "sessions"
    session_id = "ingest_alias_demo"
    _init_plain_session(session_root=session_root, session_id=session_id, capsys=capsys)
    candidate_path = _write_candidate_with_state(
        tmp_path, "same-id", state_id="matcher_compiled"
    )
    run_payload = _run_eval(
        session_root=session_root,
        session_id=session_id,
        candidate_path=candidate_path,
        capsys=capsys,
        seed=5,
    )
    run_id = run_payload["run_id"]

    # Reuse the stored result but swap the intended_genotype to a different
    # gene state and strip the stamped run_id so ingest recomputes the same
    # (id-derived) identity.
    aliased_payload = dict(cast(dict[str, object], run_payload["result"]))
    aliased_payload.pop("run_id", None)
    aliased_payload["intended_genotype"] = [
        {"gene_id": "parser.matcher", "state_id": "matcher_jit"}
    ]
    aliased_payload["realized_genotype"] = [
        {"gene_id": "parser.matcher", "state_id": "matcher_jit"}
    ]
    aliased_path = tmp_path / "eval-aliased.json"
    aliased_path.write_text(json.dumps(aliased_payload), encoding="utf-8")

    exit_code = main(
        [
            "session",
            "ingest-eval",
            "--session-id",
            session_id,
            "--input",
            str(aliased_path),
            "--session-root",
            str(session_root),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == EXIT_SESSION_ERROR
    assert "reused for a different genotype" in captured.err

    observations_path = session_root / session_id / "observations.jsonl"
    lines = observations_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    stored = cast(dict[str, object], json.loads(lines[0]))
    assert stored["run_id"] == run_id
    stored_genotype = cast("list[dict[str, str]]", stored["intended_genotype"])
    assert [ref["state_id"] for ref in stored_genotype] == ["matcher_compiled"]


def test_run_eval_concurrent_changed_genotype_refused_not_aliased(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two run-eval writers race the SAME content-derived run_id under
    DIFFERENT genotypes. The pre-read genotype gate (checked before execution)
    only fires when the winner's line is already visible; a concurrent writer
    that clears the pre-read before either appends must still be refused at the
    post-append dedup, not silently aliased onto the winner's measurement.

    Both adapter runs are synchronized on a barrier so each thread provably
    clears the pre-read observation scan before either performs the atomic
    append. The winner appends (deduplicated=False); the loser observes
    deduplicated=True and must raise the fail-closed SessionFailure rather than
    return the stored (different-genotype) observation. Regression for the
    execution-path sibling of the ingest-path recheck (SPEC invariant 4)."""
    session_root = tmp_path / "sessions"
    session_id = "run_eval_concurrent_alias_demo"
    _init_plain_session(session_root=session_root, session_id=session_id, capsys=capsys)

    compiled_candidate = _write_candidate_with_state(
        tmp_path, "same-id", state_id="matcher_compiled"
    )
    jit_candidate = _write_candidate_with_state(
        tmp_path, "same-id", state_id="matcher_jit"
    )

    # Release both adapter calls together so each thread is provably past the
    # pre-read observation scan before either can win the atomic append.
    adapter_barrier = threading.Barrier(2)
    original_evaluate = FixtureAdapter.evaluate_candidate

    def _barriered_evaluate(
        self: FixtureAdapter, *args: object, **kwargs: object
    ) -> object:
        adapter_barrier.wait(timeout=10)
        return original_evaluate(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(FixtureAdapter, "evaluate_candidate", _barriered_evaluate)

    start_barrier = threading.Barrier(2)
    outputs: list[dict[str, JsonValue]] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def _run(candidate_path: Path) -> None:
        namespace = argparse.Namespace(
            adapter_config=None,
            session_root=str(session_root),
            session_id=session_id,
            candidate_input=str(candidate_path),
            seed=7,
            replication_index=0,
        )
        start_barrier.wait(timeout=10)
        try:
            payload = handle_run_eval(namespace)
        except BaseException as exc:  # noqa: BLE001 - surfaced via assertion
            with lock:
                errors.append(exc)
            return
        with lock:
            outputs.append(payload)

    threads = [
        threading.Thread(target=_run, args=(compiled_candidate,)),
        threading.Thread(target=_run, args=(jit_candidate,)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    # Exactly one writer succeeded; the concurrent different-genotype writer
    # was refused fail-closed instead of silently aliased.
    assert len(outputs) == 1
    assert outputs[0]["deduplicated"] is False
    assert len(errors) == 1
    assert isinstance(errors[0], SessionFailure)
    assert "reused for a different genotype" in str(errors[0])
    assert "same-id" in str(errors[0])

    # Only the winner's observation is on disk, byte-intact with its own
    # genotype — nothing overwritten, nothing aliased.
    observations_path = session_root / session_id / "observations.jsonl"
    lines = observations_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    stored = cast(dict[str, object], json.loads(lines[0]))
    stored_genotype = cast("list[dict[str, str]]", stored["intended_genotype"])
    winning_state = [ref["state_id"] for ref in stored_genotype]
    assert winning_state in (["matcher_compiled"], ["matcher_jit"])


def _ingest_namespace(
    *, session_root: Path, session_id: str, input_path: Path
) -> argparse.Namespace:
    return argparse.Namespace(
        adapter_config=None,
        session_root=str(session_root),
        session_id=session_id,
        input=str(input_path),
    )


def test_ingest_eval_dedup_check_and_append_are_atomic(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Two concurrent ingests of the same content race the dedup check: the
    membership scan and the append happen under one advisory lock, so
    exactly one appends and the other honestly reports deduplicated."""
    session_root = tmp_path / "sessions"
    session_id = "ingest_race_demo"
    _init_plain_session(session_root=session_root, session_id=session_id, capsys=capsys)
    candidate_path = _write_candidate(tmp_path, "cand_ingest_race")
    run_payload = _run_eval(
        session_root=session_root,
        session_id=session_id,
        candidate_path=candidate_path,
        capsys=capsys,
        seed=6,
    )
    raced_payload = dict(cast(dict[str, object], run_payload["result"]))
    # A fresh identity not yet in the log: same content, later replication.
    raced_payload["replication_index"] = 1
    raced_payload.pop("run_id", None)
    raced_path = tmp_path / "eval-raced.json"
    raced_path.write_text(json.dumps(raced_payload), encoding="utf-8")

    barrier = threading.Barrier(2)
    outputs: list[dict[str, JsonValue]] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def _ingest() -> None:
        namespace = _ingest_namespace(
            session_root=session_root, session_id=session_id, input_path=raced_path
        )
        barrier.wait()
        try:
            payload = handle_ingest_eval(namespace)
        except BaseException as exc:  # noqa: BLE001 - surfaced via assertion
            with lock:
                errors.append(exc)
            return
        with lock:
            outputs.append(payload)

    threads = [threading.Thread(target=_ingest) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors
    flags = sorted(bool(payload["deduplicated"]) for payload in outputs)
    assert flags == [False, True]
    raced_run_ids = [payload["run_id"] for payload in outputs]
    assert raced_run_ids[0] == raced_run_ids[1]
    raced_run_id = raced_run_ids[0]
    assert isinstance(raced_run_id, str) and raced_run_id.startswith("sha256:")

    observations_path = session_root / session_id / "observations.jsonl"
    lines = observations_path.read_text(encoding="utf-8").splitlines()
    logged_run_ids = [
        cast(dict[str, object], json.loads(line))["run_id"] for line in lines
    ]
    assert logged_run_ids.count(raced_run_id) == 1
    assert len(lines) == 2  # the seeded observation plus exactly one raced append


def test_run_eval_concurrent_same_content_appends_once(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The execution path shares the atomic check-then-append: two racing
    run-eval calls for the same candidate/seed/replication append exactly
    one observation and the loser reports deduplicated."""
    session_root = tmp_path / "sessions"
    session_id = "run_eval_race_demo"
    _init_plain_session(session_root=session_root, session_id=session_id, capsys=capsys)
    candidate_path = _write_candidate(tmp_path, "cand_run_race")

    barrier = threading.Barrier(2)
    outputs: list[dict[str, JsonValue]] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def _run() -> None:
        namespace = argparse.Namespace(
            adapter_config=None,
            session_root=str(session_root),
            session_id=session_id,
            candidate_input=str(candidate_path),
            seed=9,
            replication_index=0,
        )
        barrier.wait()
        try:
            payload = handle_run_eval(namespace)
        except BaseException as exc:  # noqa: BLE001 - surfaced via assertion
            with lock:
                errors.append(exc)
            return
        with lock:
            outputs.append(payload)

    threads = [threading.Thread(target=_run) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors
    flags = sorted(bool(payload["deduplicated"]) for payload in outputs)
    assert flags == [False, True]
    run_ids = [payload["run_id"] for payload in outputs]
    assert run_ids[0] == run_ids[1]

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
    archived_artifact_names = cast(list[str], event["archived_artifacts"])
    assert archived_observations[0].name in archived_artifact_names
    assert archived_eval_runs[0].name in archived_artifact_names


_OVERLAY_IDEA = '["A repeated-format fast path probably helps this parser."]'
_BELIEF_EPOCH_ARTIFACTS = (
    "beliefs.yaml",
    "surface_overlay.json",
    "compiled_preview.json",
    "compiled_priors.json",
    "canonicalization_summary.json",
)


def _init_overlay_session(
    *,
    session_root: Path,
    session_id: str,
    capsys: pytest.CaptureFixture[str],
) -> dict[str, object]:
    assert (
        main(
            [
                "session",
                "init",
                "--session-id",
                session_id,
                "--era-id",
                "era_overlay_v1",
                "--session-root",
                str(session_root),
                "--ideas-json",
                _OVERLAY_IDEA,
                "--canonicalization-model",
                "stub",
            ]
        )
        == 0
    )
    payload = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert payload["surface_overlay_active"] is True
    return payload


def _write_overlay_probe_candidates(tmp_path: Path) -> Path:
    """A candidate whose genotype only resolves through the stale overlay."""
    candidates_path = tmp_path / "overlay_probe_candidates.json"
    candidates_path.write_text(
        json.dumps(
            {
                "candidates": [
                    {
                        "candidate_id": "cand_overlay_probe",
                        "genotype": [
                            {
                                "gene_id": "search.repeated_format_fast_path",
                                "state_id": "path_compiled_context",
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return candidates_path


def test_session_init_force_archives_belief_epoch_artifacts_r5_02(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R5-02 part 1: force re-init archives the whole belief epoch, never
    leaving a stale overlay behind a manifest that says it is inactive."""
    session_root = tmp_path / "sessions"
    session_id = "force_overlay_epoch"
    init_payload = _init_overlay_session(
        session_root=session_root,
        session_id=session_id,
        capsys=capsys,
    )
    assert (
        main(
            [
                "session",
                "apply-beliefs",
                "--session-id",
                session_id,
                "--preview-digest",
                str(init_payload["preview_digest"]),
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    capsys.readouterr()
    session_path = session_root / session_id
    for artifact_name in _BELIEF_EPOCH_ARTIFACTS:
        assert (session_path / artifact_name).exists()

    assert (
        main(
            [
                "session",
                "init",
                "--session-id",
                session_id,
                "--era-id",
                "era_overlay_v2",
                "--session-root",
                str(session_root),
                "--force",
            ]
        )
        == 0
    )
    reinit_payload = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert reinit_payload["surface_overlay_active"] is False

    # Every belief-epoch artifact is renamed aside — archived, never deleted.
    archived_names: list[str] = []
    for artifact_name in _BELIEF_EPOCH_ARTIFACTS:
        assert not (session_path / artifact_name).exists()
        stem, suffix = artifact_name.rsplit(".", 1)
        archived = list(session_path.glob(f"{stem}.pre-reinit-*.{suffix}"))
        assert len(archived) == 1, artifact_name
        archived_names.append(archived[0].name)

    events = [
        cast(dict[str, object], json.loads(line))
        for line in (session_path / "contract_events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    force_events = [event for event in events if event["event"] == "force_reinit"]
    assert len(force_events) == 1
    recorded = cast(list[str], force_events[0]["archived_artifacts"])
    assert sorted(recorded) == sorted(archived_names)

    # Original repro closure: a candidate that only resolves through the old
    # overlay is now refused exactly like on a never-overlaid session.
    candidates_path = _write_overlay_probe_candidates(tmp_path)
    assert (
        main(
            [
                "session",
                "suggest",
                "--session-id",
                session_id,
                "--session-root",
                str(session_root),
                "--candidates-input",
                str(candidates_path),
            ]
        )
        == EXIT_VALIDATION_ERROR
    )
    assert "Unknown registry reference" in capsys.readouterr().err


def test_session_overlay_flag_file_disagreement_fails_closed_r5_02(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R5-02 part 2: handlers refuse when `surface_overlay_active` and the
    overlay artifact disagree — in either direction."""
    session_root = tmp_path / "sessions"
    overlay_payload = _init_overlay_session(
        session_root=session_root,
        session_id="overlay_source",
        capsys=capsys,
    )
    del overlay_payload

    # Direction 1: stale file present, manifest says inactive.
    _init_plain_session(
        session_root=session_root, session_id="stale_file", capsys=capsys
    )
    stale_overlay = session_root / "stale_file" / "surface_overlay.json"
    stale_overlay.write_bytes(
        (session_root / "overlay_source" / "surface_overlay.json").read_bytes()
    )
    candidates_path = _write_overlay_probe_candidates(tmp_path)
    assert (
        main(
            [
                "session",
                "suggest",
                "--session-id",
                "stale_file",
                "--session-root",
                str(session_root),
                "--candidates-input",
                str(candidates_path),
            ]
        )
        == EXIT_SESSION_ERROR
    )
    assert "stale overlay" in capsys.readouterr().err
    assert (
        main(
            [
                "session",
                "fit",
                "--session-id",
                "stale_file",
                "--session-root",
                str(session_root),
            ]
        )
        == EXIT_SESSION_ERROR
    )
    assert "stale overlay" in capsys.readouterr().err

    # Direction 2: manifest records an active overlay, artifact is missing.
    (session_root / "overlay_source" / "surface_overlay.json").unlink()
    assert (
        main(
            [
                "session",
                "fit",
                "--session-id",
                "overlay_source",
                "--session-root",
                str(session_root),
            ]
        )
        == EXIT_SESSION_ERROR
    )
    assert "overlay artifact is missing" in capsys.readouterr().err


_RUN_DERIVED_ARTIFACTS = (
    "posterior_summary.json",
    "belief_delta_summary.json",
    "query.json",
    "frontier_status.json",
    "commit_decision.json",
    "proposal_ledger.json",
    "influence_summary.json",
    "RESULTS.md",
    "convergence.png",
    "candidate_rankings.png",
    "belief_graph_prior.png",
    "belief_graph_posterior.png",
    "observations.quarantine.jsonl",
)


@covers("M11-006")
def test_session_init_force_archives_run_derived_artifacts_r6_03(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R6-03: force re-init archives the run-derived artifacts too, so
    status/frontier-status/review-bundle never present the previous era's
    frontier, backends, or proposals as the fresh session's current state."""
    session_root = tmp_path / "sessions"
    session_id = "force_run_derived"
    _init_plain_session(session_root=session_root, session_id=session_id, capsys=capsys)
    candidate_path = _write_candidate(tmp_path, "cand_run_derived")
    _run_eval(
        session_root=session_root,
        session_id=session_id,
        candidate_path=candidate_path,
        capsys=capsys,
    )
    for command in ("fit", "suggest", "recommend-commit"):
        assert (
            main(
                [
                    "session",
                    command,
                    "--session-id",
                    session_id,
                    "--session-root",
                    str(session_root),
                ]
            )
            == 0
        )
        capsys.readouterr()
    session_path = session_root / session_id
    # The report/plot artifacts and the quarantine are part of the same
    # closure even when this particular flow did not emit them.
    for placeholder in (
        "RESULTS.md",
        "convergence.png",
        "candidate_rankings.png",
        "belief_graph_prior.png",
        "belief_graph_posterior.png",
        "observations.quarantine.jsonl",
    ):
        artifact_path = session_path / placeholder
        if not artifact_path.exists():
            artifact_path.write_bytes(b"stale-era placeholder")
    for artifact_name in _RUN_DERIVED_ARTIFACTS:
        assert (session_path / artifact_name).exists(), artifact_name

    # Sanity guard: pre-reinit the stale artifacts really do drive status.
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
    stale_status = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert cast(int, stale_status["frontier_candidate_count"]) > 0
    assert stale_status["last_objective_backend"] is not None
    assert cast(int, stale_status["proposal_entry_count"]) > 0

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
    reinit_payload = cast(dict[str, object], json.loads(capsys.readouterr().out))

    # Every run-derived artifact was renamed aside — archived, never deleted.
    archived_names: list[str] = []
    for artifact_name in _RUN_DERIVED_ARTIFACTS:
        assert not (session_path / artifact_name).exists(), artifact_name
        stem, suffix = artifact_name.rsplit(".", 1)
        archived = list(session_path.glob(f"{stem}.pre-reinit-*.{suffix}"))
        assert len(archived) == 1, artifact_name
        archived_names.append(archived[0].name)
    # The provenance log itself is append-only and never archived.
    assert (session_path / "contract_events.jsonl").exists()
    assert not list(session_path.glob("contract_events.pre-reinit-*"))

    # The archived names surface in both the init output and the event.
    force_reinit = cast(dict[str, object], reinit_payload["force_reinit"])
    reported = cast(list[str], force_reinit["archived_artifacts"])
    assert set(archived_names) <= set(reported)
    assert force_reinit["archived_observations"] == 1
    assert isinstance(force_reinit["previous_contract_digest"], str)
    events = [
        cast(dict[str, object], json.loads(line))
        for line in (session_path / "contract_events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    force_events = [event for event in events if event["event"] == "force_reinit"]
    assert len(force_events) == 1
    assert cast(list[str], force_events[0]["archived_artifacts"]) == reported

    # status: zero frontier candidates, no proposals, null backends.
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
    status_payload = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert status_payload["era_id"] == "era_dedup_v2"
    assert status_payload["observation_count"] == 0
    assert status_payload["quarantined_observation_count"] == 0
    assert status_payload["frontier_candidate_count"] == 0
    assert status_payload["pending_query_count"] == 0
    assert status_payload["proposal_entry_count"] == 0
    assert status_payload.get("latest_proposal_id") is None
    assert status_payload.get("last_objective_backend") is None
    assert status_payload.get("last_acquisition_backend") is None
    assert status_payload.get("last_follow_up_query_type") is None

    # frontier-status: an empty frontier, not the previous era's.
    assert (
        main(
            [
                "session",
                "frontier-status",
                "--session-id",
                session_id,
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    frontier_payload = cast(dict[str, object], json.loads(capsys.readouterr().out))
    frontier_summary = cast(dict[str, object], frontier_payload["frontier_summary"])
    assert frontier_summary["candidate_count"] == 0
    assert frontier_summary["family_count"] == 0

    # review-bundle: fresh era, no inherited proposals.
    assert (
        main(
            [
                "session",
                "review-bundle",
                "--session-id",
                session_id,
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    bundle_payload = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert cast(dict[str, object], bundle_payload["session"])["era_id"] == (
        "era_dedup_v2"
    )
    assert bundle_payload["proposals"] == []

    # Defense-in-depth: a hand-restored stale-era artifact is dropped at
    # read (era gate) instead of being presented as current state.
    for restored in ("proposal_ledger.json", "posterior_summary.json"):
        stem, suffix = restored.rsplit(".", 1)
        archived_file = next(session_path.glob(f"{stem}.pre-reinit-*.{suffix}"))
        (session_path / restored).write_bytes(archived_file.read_bytes())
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
    tampered_status = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert tampered_status["proposal_entry_count"] == 0
    assert tampered_status.get("latest_proposal_id") is None
    assert tampered_status.get("last_objective_backend") is None
    assert (
        main(
            [
                "session",
                "review-bundle",
                "--session-id",
                session_id,
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    tampered_bundle = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert tampered_bundle["proposals"] == []


@covers("M11-010")
def test_session_init_force_era_race_refuses_old_era_append_r7_04(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R7-04: an eval in flight across ``session init --force`` used to
    append its old-era observation into the freshly re-initialized session
    (the executor kept the pre-force manifest in memory and the append had
    no era check under the observations lock), silently seeding the new
    era's posterior with previous-era evidence.

    The adapter is paused on an event so the force re-init provably
    completes mid-evaluation (the triage's repro ordering:
    eval_started -> force_reinit_completed -> eval_resumed). The resumed
    append must re-read the manifest under the observations write lock and
    refuse fail-closed; the fresh era keeps zero observations."""
    session_root = tmp_path / "sessions"
    session_id = "force_era_race_demo"
    _init_plain_session(session_root=session_root, session_id=session_id, capsys=capsys)
    candidate_path = _write_candidate(tmp_path, "cand_era_race")

    in_eval = threading.Event()
    resume = threading.Event()
    events: list[str] = []
    original_evaluate = FixtureAdapter.evaluate_candidate

    def _paused_evaluate(
        self: FixtureAdapter, *args: object, **kwargs: object
    ) -> object:
        events.append("eval_started")
        in_eval.set()
        assert resume.wait(timeout=30), "force re-init never released the eval"
        events.append("eval_resumed")
        return original_evaluate(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(FixtureAdapter, "evaluate_candidate", _paused_evaluate)

    errors: list[BaseException] = []
    outputs: list[dict[str, JsonValue]] = []

    def _run() -> None:
        namespace = argparse.Namespace(
            adapter_config=None,
            session_root=str(session_root),
            session_id=session_id,
            candidate_input=str(candidate_path),
            seed=7,
            replication_index=0,
        )
        try:
            outputs.append(handle_run_eval(namespace))
        except BaseException as exc:  # noqa: BLE001 - surfaced via assertion
            errors.append(exc)

    worker = threading.Thread(target=_run)
    worker.start()
    try:
        assert in_eval.wait(timeout=30), "worker never reached the adapter"
        # Force re-init to a new era while the eval is provably paused.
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
        capsys.readouterr()
        events.append("force_reinit_completed")
    finally:
        resume.set()
        worker.join(timeout=60)
    assert not worker.is_alive()

    # The re-init provably completed before the paused eval resumed.
    assert events == ["eval_started", "force_reinit_completed", "eval_resumed"]

    # The old-era append was refused fail-closed, never silently stored.
    assert outputs == []
    assert len(errors) == 1
    assert isinstance(errors[0], SessionFailure)
    assert "did not match session era 'era_dedup_v2'" in str(errors[0])

    # The fresh era holds zero observations — nothing leaked across.
    observations_path = session_root / session_id / "observations.jsonl"
    if observations_path.exists():
        assert observations_path.read_text(encoding="utf-8").strip() == ""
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
    status_payload = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert status_payload["era_id"] == "era_dedup_v2"
    assert status_payload["observation_count"] == 0


@covers("M11-010")
def test_append_observation_era_gate_refuses_mismatch_under_lock_r7_04(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R7-04 store-level gate: both append paths re-read the manifest inside
    the observations write lock and refuse an era-mismatched observation
    with the ingest-mirroring message; a matching-era append still lands."""
    session_root = tmp_path / "sessions"
    session_id = "era_gate_store_demo"
    _init_plain_session(session_root=session_root, session_id=session_id, capsys=capsys)
    store = FilesystemSessionStore(root=session_root)
    adapter = _fixture_adapter()
    genotype = adapter.build_registry().default_genotype()

    stale = adapter.evaluate_candidate(
        era_id="era_rogue", candidate_id="cand_stale", genotype=genotype, seed=3
    )
    with pytest.raises(SessionFailure, match="did not match session era"):
        store.append_observation(session_id, stale)
    with pytest.raises(SessionFailure, match="did not match session era"):
        store.append_observation_if_absent(session_id, stale)
    with pytest.raises(SessionFailure, match="did not match session era"):
        store.append_observation_if_absent(
            session_id, replace(stale, run_id="sha256:" + "0" * 64)
        )
    observations_path = session_root / session_id / "observations.jsonl"
    assert (
        not observations_path.exists()
        or observations_path.read_text(encoding="utf-8").strip() == ""
    )

    fresh = adapter.evaluate_candidate(
        era_id="era_dedup_v1", candidate_id="cand_fresh", genotype=genotype, seed=3
    )
    store.append_observation(session_id, fresh)
    assert len(store.read_observations(session_id)) == 1


@covers("M11-010")
def test_read_observations_quarantines_era_mismatched_rows_r7_04(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R7-04 read-side defense-in-depth: a syntactically valid observation
    whose era contradicts the manifest (a hand-restored archive line that
    bypassed the append-time gate) is quarantined with reason
    ``era_mismatch`` instead of surfacing as current-era evidence; status
    and fit stay readable."""
    session_root = tmp_path / "sessions"
    session_id = "era_read_gate_demo"
    _init_plain_session(session_root=session_root, session_id=session_id, capsys=capsys)
    candidate_path = _write_candidate(tmp_path, "cand_current_era")
    _run_eval(
        session_root=session_root,
        session_id=session_id,
        candidate_path=candidate_path,
        capsys=capsys,
    )

    # Simulate a hand-restored stale-era archive line: valid shape, wrong
    # era, written directly to the log behind the store's write gate.
    adapter = _fixture_adapter()
    stale = adapter.evaluate_candidate(
        era_id="era_stale",
        candidate_id="cand_stale_row",
        genotype=adapter.build_registry().default_genotype(),
        seed=9,
    )
    observations_path = session_root / session_id / "observations.jsonl"
    with observations_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(to_json_value(stale), sort_keys=True) + "\n")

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
    status_payload = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert status_payload["observation_count"] == 1
    assert status_payload["quarantined_observation_count"] == 1

    quarantine_path = session_root / session_id / "observations.quarantine.jsonl"
    records = [
        cast(dict[str, object], json.loads(line))
        for line in quarantine_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 1
    assert records[0]["reason"] == "era_mismatch"
    assert "did not match session era" in str(records[0]["error"])
    # The log itself is append-only: the stale line stays in place.
    assert "era_stale" in observations_path.read_text(encoding="utf-8")

    # fit proceeds over the current-era rows only.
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
    fit_payload = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert fit_payload["observation_count"] == 1


@covers("M11-011")
def test_apply_beliefs_reinit_race_fails_closed_r8_01(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R8-01: an apply-beliefs in flight across ``session init --force`` used
    to write its compiled priors and round-trip its stale manifest snapshot
    back over the fresh session — silently undoing the re-init (the manifest
    reverted to the old era with beliefs applied, and old-era observations
    were accepted into the supposedly fresh session again).

    ``compile_beliefs`` is paused on an event so the force re-init provably
    completes mid-apply (apply_reached_compile -> force_reinit_completed ->
    apply_resumed). The resumed install must re-read the manifest under the
    observations write lock and refuse fail-closed: the fresh manifest
    survives untouched and no compiled-priors artifact is written."""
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
    init_output = cast(dict[str, object], json.loads(capsys.readouterr().out))
    session_id = str(init_output["session_id"])
    preview_digest = str(init_output["preview_digest"])

    in_compile = threading.Event()
    resume = threading.Event()
    events: list[str] = []
    original_compile = cli_session.compile_beliefs

    def _paused_compile(*args: object, **kwargs: object) -> object:
        events.append("apply_reached_compile")
        in_compile.set()
        assert resume.wait(timeout=30), "force re-init never released the apply"
        events.append("apply_resumed")
        return original_compile(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(cli_session, "compile_beliefs", _paused_compile)

    errors: list[BaseException] = []
    outputs: list[dict[str, JsonValue]] = []

    def _run() -> None:
        namespace = argparse.Namespace(
            adapter_config=None,
            session_root=str(session_root),
            session_id=session_id,
            preview_digest=preview_digest,
        )
        try:
            outputs.append(handle_apply_beliefs(namespace))
        except BaseException as exc:  # noqa: BLE001 - surfaced via assertion
            errors.append(exc)

    worker = threading.Thread(target=_run)
    worker.start()
    try:
        assert in_compile.wait(timeout=30), "worker never reached compile_beliefs"
        # Force re-init to a fresh era while the apply is provably paused.
        assert (
            main(
                [
                    "session",
                    "init",
                    "--session-id",
                    session_id,
                    "--era-id",
                    "era_fresh_v2",
                    "--session-root",
                    str(session_root),
                    "--force",
                ]
            )
            == 0
        )
        capsys.readouterr()
        events.append("force_reinit_completed")
    finally:
        resume.set()
        worker.join(timeout=60)
    assert not worker.is_alive()

    # The re-init provably completed before the paused apply resumed.
    assert events == [
        "apply_reached_compile",
        "force_reinit_completed",
        "apply_resumed",
    ]

    # The stale install was refused fail-closed, never silently applied.
    assert outputs == []
    assert len(errors) == 1
    assert isinstance(errors[0], SessionFailure)
    assert "re-initialized while beliefs were being applied" in str(errors[0])

    # The fresh manifest survives the race untouched...
    store = FilesystemSessionStore(root=session_root)
    manifest = store.load_manifest(session_id)
    assert manifest.era_id == "era_fresh_v2"
    assert manifest.beliefs_status == "absent"
    assert manifest.compiled_priors_active is False
    # ...and no compiled-priors artifact was written for the fresh epoch.
    assert not (session_root / session_id / "compiled_priors.json").exists()


@covers("M11-011")
def test_relock_contract_reinit_race_fails_closed_r8_01(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R8-01 sibling hole: relock-contract round-tripped the same stale
    load-manifest-then-write_manifest snapshot as apply-beliefs, so a relock
    in flight across ``session init --force`` wrote the pre-reinit manifest
    (old era, old belief epoch) back over the fresh session. The install must
    re-read the manifest under the observations write lock and refuse
    fail-closed, recording no relock provenance event for the refused act."""
    session_root = tmp_path / "sessions"
    session_id = "relock_race_demo"
    _init_plain_session(session_root=session_root, session_id=session_id, capsys=capsys)

    in_capture = threading.Event()
    resume = threading.Event()
    pause_taken = threading.Event()
    events: list[str] = []
    original_capture = FixtureAdapter.capture_eval_contract

    def _paused_capture(
        self: FixtureAdapter, *args: object, **kwargs: object
    ) -> object:
        # Pause only the first capture — the relock's. The force re-init and
        # the status paths capture the contract too and must pass through.
        if not pause_taken.is_set():
            pause_taken.set()
            events.append("relock_capture_started")
            in_capture.set()
            assert resume.wait(timeout=30), "force re-init never released relock"
            events.append("relock_resumed")
        return original_capture(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(FixtureAdapter, "capture_eval_contract", _paused_capture)

    errors: list[BaseException] = []
    outputs: list[dict[str, JsonValue]] = []

    def _run() -> None:
        namespace = argparse.Namespace(
            adapter_config=None,
            session_root=str(session_root),
            session_id=session_id,
            reason="race regression probe",
        )
        try:
            outputs.append(handle_relock_contract(namespace))
        except BaseException as exc:  # noqa: BLE001 - surfaced via assertion
            errors.append(exc)

    worker = threading.Thread(target=_run)
    worker.start()
    store = FilesystemSessionStore(root=session_root)
    try:
        assert in_capture.wait(timeout=30), "worker never reached capture"
        assert (
            main(
                [
                    "session",
                    "init",
                    "--session-id",
                    session_id,
                    "--era-id",
                    "era_fresh_v2",
                    "--session-root",
                    str(session_root),
                    "--force",
                ]
            )
            == 0
        )
        capsys.readouterr()
        events.append("force_reinit_completed")
        reinit_digest = store.load_manifest(session_id).eval_contract_digest
    finally:
        resume.set()
        worker.join(timeout=60)
    assert not worker.is_alive()

    assert events == [
        "relock_capture_started",
        "force_reinit_completed",
        "relock_resumed",
    ]

    # The stale relock was refused fail-closed.
    assert outputs == []
    assert len(errors) == 1
    assert isinstance(errors[0], SessionFailure)
    assert "re-initialized while the contract was being relocked" in str(errors[0])

    # The fresh manifest — era and the re-init's own locked digest — survives.
    manifest = store.load_manifest(session_id)
    assert manifest.era_id == "era_fresh_v2"
    assert manifest.eval_contract_digest == reinit_digest

    # No relock provenance event was recorded for the refused act.
    contract_events_path = session_root / session_id / "contract_events.jsonl"
    recorded_events = [
        cast(dict[str, object], json.loads(line))
        for line in contract_events_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [event["event"] for event in recorded_events] == ["force_reinit"]


@covers("M11-011")
def test_guarded_installs_reject_changed_expectations_store_level_r8_01(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R8-01 store-level contract: both guarded installs re-read the manifest
    under the observations write lock and refuse when the session no longer
    matches the expectations the caller started from — writing nothing on
    refusal — while matching expectations install against the freshly
    re-read manifest, never a stale snapshot."""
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
    init_output = cast(dict[str, object], json.loads(capsys.readouterr().out))
    session_id = str(init_output["session_id"])
    preview_digest = str(init_output["preview_digest"])
    store = FilesystemSessionStore(root=session_root)
    manifest = store.load_manifest(session_id)
    payload: dict[str, JsonValue] = {"marker": "r8_01_store_level"}

    # A changed era refuses before anything is written.
    with pytest.raises(SessionFailure, match="re-initialized while beliefs"):
        store.install_compiled_priors(
            session_id,
            payload,
            expected_era_id="era_someone_else",
            expected_preview_digest=preview_digest,
        )
    # A changed preview digest refuses too.
    with pytest.raises(SessionFailure, match="re-initialized while beliefs"):
        store.install_compiled_priors(
            session_id,
            payload,
            expected_era_id=manifest.era_id,
            expected_preview_digest="sha256:" + "0" * 64,
        )
    assert not (session_root / session_id / "compiled_priors.json").exists()
    untouched = store.load_manifest(session_id)
    assert untouched.beliefs_status == manifest.beliefs_status
    assert untouched.compiled_priors_active is False

    # Matching expectations install: priors written, manifest flipped.
    updated = store.install_compiled_priors(
        session_id,
        payload,
        expected_era_id=manifest.era_id,
        expected_preview_digest=preview_digest,
    )
    assert updated.beliefs_status == "applied"
    assert updated.compiled_priors_active is True
    assert store.load_manifest(session_id).beliefs_status == "applied"
    assert (session_root / session_id / "compiled_priors.json").exists()

    # The relock install refuses a changed era the same way...
    contract = _fixture_adapter().capture_eval_contract()
    with pytest.raises(SessionFailure, match="re-initialized while the contract"):
        store.install_relocked_contract(
            session_id, contract, expected_era_id="era_someone_else"
        )
    # ...and applies its digest flip to the FRESH manifest when eras match:
    # the beliefs_status the apply above installed survives the relock.
    relocked = store.install_relocked_contract(
        session_id, contract, expected_era_id=manifest.era_id
    )
    assert relocked.eval_contract_digest == contract.contract_digest
    assert relocked.beliefs_status == "applied"
    assert store.load_manifest(session_id).eval_contract_digest == (
        contract.contract_digest
    )


@covers("M11-008")
def test_session_init_rejects_traversal_and_absolute_session_ids(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    session_root = tmp_path / "outer" / "root"
    for bad_session_id in ("../../escape", "/absolute/escape"):
        exit_code = main(
            [
                "session",
                "init",
                "--session-id",
                bad_session_id,
                "--era-id",
                "era_traversal_v1",
                "--session-root",
                str(session_root),
            ]
        )
        captured = capsys.readouterr()
        assert exit_code == EXIT_VALIDATION_ERROR
        assert "session_id" in captured.err
        assert "single path component" in captured.err
    # Nothing escaped the root and nothing was written at all.
    assert not (tmp_path / "escape").exists()
    assert not session_root.exists()
    assert list(tmp_path.rglob("session_manifest.yaml")) == []


@covers("M11-008")
def test_session_init_round_trips_a_normal_session_id(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    session_root = tmp_path / "outer" / "root"
    _init_plain_session(
        session_root=session_root,
        session_id="normal_session-1.2",
        capsys=capsys,
    )
    session_path = session_root / "normal_session-1.2"
    assert (session_path / "session_manifest.yaml").exists()

    assert (
        main(
            [
                "session",
                "status",
                "--session-id",
                "normal_session-1.2",
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    status_payload = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert status_payload["session_id"] == "normal_session-1.2"
    assert status_payload["session_path"] == str(session_path)


@covers("M11-008")
def test_session_store_refuses_unsafe_session_ids(tmp_path: Path) -> None:
    store = FilesystemSessionStore(root=tmp_path / "sessions")
    for bad_session_id in (
        "../../escape",
        "/absolute/escape",
        "a/b",
        "a\\b",
        "..",
        ".",
        "",
        " ",
    ):
        with pytest.raises(ValidationFailure, match="single path component"):
            store.session_path(bad_session_id)
        with pytest.raises(ValidationFailure, match="single path component"):
            store.artifact_path(bad_session_id, "session_manifest.yaml")
    assert not (tmp_path / "sessions").exists()
    assert list(tmp_path.rglob("*")) == []

    good_path = store.session_path("sess_ok")
    assert good_path == tmp_path / "sessions" / "sess_ok"
