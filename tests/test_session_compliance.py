from __future__ import annotations

import json

from pathlib import Path
from typing import cast

import pytest

from autoclanker.bayes_layer.adapters.fixture import FixtureAdapter
from autoclanker.bayes_layer.session_store import FilesystemSessionStore
from autoclanker.bayes_layer.types import ValidAdapterConfig, to_json_value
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


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(to_json_value(payload), indent=2), encoding="utf-8")


@covers("M3-002", "M3-014", "M6-001", "M6-003")
def test_session_manifest_and_status_record_preview_gate_state(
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

    assert init_output["beliefs_status"] == "preview_pending"
    assert init_output["compiled_priors_active"] is False
    assert init_output["preview_digest"]
    assert init_output["adapter_execution_mode"] == "fixture"

    store = FilesystemSessionStore(root=session_root)
    manifest = store.load_manifest(session_id)
    assert manifest.beliefs_status == "preview_pending"
    assert manifest.compiled_priors_active is False
    assert manifest.preview_digest is not None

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
    applied_output = json.loads(capsys.readouterr().out)

    assert applied_output["beliefs_status"] == "applied"
    assert applied_output["compiled_priors_active"] is True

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
    artifact_paths = status_output["artifact_paths"]
    assert artifact_paths["results_markdown"].endswith("RESULTS.md")
    assert artifact_paths["convergence_plot"].endswith("convergence.png")
    assert artifact_paths["candidate_rankings_plot"].endswith("candidate_rankings.png")
    assert artifact_paths["prior_graph_plot"].endswith("belief_graph_prior.png")
    assert artifact_paths["posterior_graph_plot"].endswith("belief_graph_posterior.png")
    assert artifact_paths["belief_delta_summary"].endswith("belief_delta_summary.json")
    assert artifact_paths["proposal_ledger"].endswith("proposal_ledger.json")


@covers("M3-004", "M6-002")
def test_session_ingest_eval_rejects_wrong_era(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    session_root = tmp_path / "sessions"
    assert (
        main(
            [
                "session",
                "init",
                "--session-id",
                "session_wrong_era",
                "--era-id",
                "era_expected",
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    capsys.readouterr()

    eval_result = _fixture_adapter().evaluate_candidate(
        era_id="era_other",
        candidate_id="cand_wrong_era",
        genotype=_fixture_adapter().build_registry().default_genotype(),
        seed=7,
    )
    eval_path = tmp_path / "wrong-era.json"
    _write_json(eval_path, eval_result)

    exit_code = main(
        [
            "session",
            "ingest-eval",
            "--session-id",
            "session_wrong_era",
            "--input",
            str(eval_path),
            "--session-root",
            str(session_root),
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == EXIT_SESSION_ERROR
    assert '"ok": false' in captured.err
    assert "era_expected" in captured.err


@covers("M1-002", "M6-002")
def test_candidate_input_validation_returns_stable_validation_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    session_root = tmp_path / "sessions"
    assert (
        main(
            [
                "session",
                "init",
                "--session-id",
                "session_bad_candidates",
                "--era-id",
                "era_003",
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    capsys.readouterr()

    candidates_path = tmp_path / "bad-candidates.json"
    candidates_path.write_text(
        json.dumps({"candidates": [{"candidate_id": "cand_bad", "genotype": [{}]}]}),
        encoding="utf-8",
    )

    exit_code = main(
        [
            "session",
            "suggest",
            "--session-id",
            "session_bad_candidates",
            "--session-root",
            str(session_root),
            "--candidates-input",
            str(candidates_path),
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == EXIT_VALIDATION_ERROR
    assert '"ok": false' in captured.err
    assert "gene_id" in captured.err


def _init_fixture_session(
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
                "era_next_v1",
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    capsys.readouterr()


def _session_next(
    *,
    session_root: Path,
    session_id: str,
    capsys: pytest.CaptureFixture[str],
    extra_args: tuple[str, ...] = (),
) -> dict[str, object]:
    assert (
        main(
            [
                "session",
                "next",
                "--session-id",
                session_id,
                "--session-root",
                str(session_root),
                *extra_args,
            ]
        )
        == 0
    )
    return dict(json.loads(capsys.readouterr().out))


def _write_single_candidate_frontier(
    tmp_path: Path, candidate_id: str
) -> tuple[str, str]:
    """Write a one-candidate frontier so retries re-select the same
    candidate and seed (their content-derived run_id dedups)."""
    frontier_path = tmp_path / f"{candidate_id}-frontier.json"
    frontier_path.write_text(
        json.dumps(
            {
                "candidates": [
                    {
                        "candidate_id": candidate_id,
                        "genotype": [
                            {
                                "gene_id": "parser.matcher",
                                "state_id": "matcher_compiled",
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return ("--candidates-input", str(frontier_path))


@covers("M3-016")
def test_session_next_chains_suggest_eval_and_fit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    session_root = tmp_path / "sessions"
    session_id = "session_next_chain"
    _init_fixture_session(
        session_root=session_root, session_id=session_id, capsys=capsys
    )

    payload = _session_next(
        session_root=session_root, session_id=session_id, capsys=capsys
    )

    assert payload["evaluated"] is True
    assert payload["replayed"] is False
    assert payload["deduplicated"] is False
    assert payload["observation_count"] == 1
    selected = payload["selected_candidate"]
    assert isinstance(selected, dict)
    ranked = payload["ranked_candidates"]
    assert isinstance(ranked, list) and ranked
    first_ranked = cast("dict[str, object]", ranked[0])
    assert selected["candidate_id"] == first_ranked["candidate_id"]
    run_id = payload["run_id"]
    assert isinstance(run_id, str) and run_id.startswith("sha256:")
    assert "report_artifacts" in payload

    observations_path = session_root / session_id / "observations.jsonl"
    assert len(observations_path.read_text(encoding="utf-8").splitlines()) == 1
    assert (session_root / session_id / "posterior_summary.json").exists()
    assert (session_root / session_id / "frontier_status.json").exists()

    # A deliberate replication advances the loop by exactly one more
    # observation: the posterior refresh feeds the next selection.
    second = _session_next(
        session_root=session_root,
        session_id=session_id,
        capsys=capsys,
        extra_args=("--replication-index", "1"),
    )
    assert second["evaluated"] is True
    assert second["observation_count"] == 2
    assert len(observations_path.read_text(encoding="utf-8").splitlines()) == 2


@covers("M3-016")
def test_session_next_respects_preview_gate(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    session_root = tmp_path / "sessions"
    session_id = "session_next_preview_gate"
    beliefs_path = ROOT / "examples/human_beliefs/basic_session.yaml"
    assert (
        main(
            [
                "session",
                "init",
                "--session-id",
                session_id,
                "--era-id",
                "era_next_v1",
                "--beliefs-input",
                str(beliefs_path),
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    capsys.readouterr()

    exit_code = main(
        [
            "session",
            "next",
            "--session-id",
            session_id,
            "--session-root",
            str(session_root),
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == EXIT_SESSION_ERROR
    assert '"ok": false' in captured.err
    assert (
        "Beliefs were previewed but not applied. Run `autoclanker session "
        "apply-beliefs` with the preview digest." in captured.err
    )
    assert not (session_root / session_id / "observations.jsonl").exists()


def test_session_next_dry_run_appends_nothing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    session_root = tmp_path / "sessions"
    session_id = "session_next_dry_run"
    _init_fixture_session(
        session_root=session_root, session_id=session_id, capsys=capsys
    )

    payload = _session_next(
        session_root=session_root,
        session_id=session_id,
        capsys=capsys,
        extra_args=("--dry-run",),
    )

    assert payload["evaluated"] is False
    assert payload["replayed"] is False
    assert payload["observation_count"] == 0
    assert "result" not in payload
    selected = payload["selected_candidate"]
    assert isinstance(selected, dict) and selected["candidate_id"]
    assert not (session_root / session_id / "observations.jsonl").exists()


def test_session_next_run_id_replays_without_reevaluating(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    session_root = tmp_path / "sessions"
    session_id = "session_next_replay"
    _init_fixture_session(
        session_root=session_root, session_id=session_id, capsys=capsys
    )

    first = _session_next(
        session_root=session_root,
        session_id=session_id,
        capsys=capsys,
        extra_args=("--run-id", "step-1"),
    )
    assert first["evaluated"] is True
    assert first["replayed"] is False
    assert first["observation_count"] == 1
    first_result = first["result"]
    assert isinstance(first_result, dict)

    second = _session_next(
        session_root=session_root,
        session_id=session_id,
        capsys=capsys,
        extra_args=("--run-id", "step-1"),
    )
    assert second["evaluated"] is False
    assert second["replayed"] is True
    assert second["run_id"] == "step-1"
    assert second["observation_count"] == 1
    second_result = second["result"]
    assert isinstance(second_result, dict)
    assert second_result["run_id"] == first_result["run_id"]

    observations_path = session_root / session_id / "observations.jsonl"
    assert len(observations_path.read_text(encoding="utf-8").splitlines()) == 1


@covers("M3-016")
def test_session_next_replay_key_survives_observation_dedup(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A crash between the observation append and the eval-run record write
    must not orphan the replay key: when the retry's observation dedups
    against the already-appended one, the caller-supplied run_id is still
    persisted so the following retry takes the replay path."""
    session_root = tmp_path / "sessions"
    session_id = "session_next_replay_dedup"
    _init_fixture_session(
        session_root=session_root, session_id=session_id, capsys=capsys
    )
    # A single-candidate frontier makes the retry re-select the same
    # candidate and seed, so its content-derived run_id dedups.
    frontier_path = tmp_path / "single-candidate-frontier.json"
    frontier_path.write_text(
        json.dumps(
            {
                "candidates": [
                    {
                        "candidate_id": "cand_replay_dedup",
                        "genotype": [
                            {
                                "gene_id": "parser.matcher",
                                "state_id": "matcher_compiled",
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    frontier_args = ("--candidates-input", str(frontier_path))

    first = _session_next(
        session_root=session_root,
        session_id=session_id,
        capsys=capsys,
        extra_args=("--run-id", "step-1", *frontier_args),
    )
    assert first["evaluated"] is True
    assert first["replayed"] is False
    assert first["observation_count"] == 1

    # Simulate a crash after the observation append but before the eval-run
    # record write: the observation survives, the replay key does not.
    eval_runs_dir = session_root / session_id / "eval_runs"
    for record_path in eval_runs_dir.glob("*.json"):
        record_path.unlink()

    retry = _session_next(
        session_root=session_root,
        session_id=session_id,
        capsys=capsys,
        extra_args=("--run-id", "step-1", *frontier_args),
    )
    # The retry re-evaluates (no record to replay), dedups on the
    # content-derived run_id, and re-persists the replay key.
    assert retry["evaluated"] is True
    assert retry["replayed"] is False
    assert retry["deduplicated"] is True
    assert retry["observation_count"] == 1
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in eval_runs_dir.glob("*.json")
    ]
    assert [record["run_id"] for record in records] == ["step-1"]

    # With the key persisted, the next retry takes the replay path.
    replayed = _session_next(
        session_root=session_root,
        session_id=session_id,
        capsys=capsys,
        extra_args=("--run-id", "step-1", *frontier_args),
    )
    assert replayed["evaluated"] is False
    assert replayed["replayed"] is True
    assert replayed["run_id"] == "step-1"
    assert replayed["observation_count"] == 1
    replayed_result = replayed["result"]
    assert isinstance(replayed_result, dict)
    retry_result = retry["result"]
    assert isinstance(retry_result, dict)
    assert replayed_result["run_id"] == retry_result["run_id"]

    observations_path = session_root / session_id / "observations.jsonl"
    assert len(observations_path.read_text(encoding="utf-8").splitlines()) == 1


@covers("M3-016")
def test_session_next_distinct_replay_keys_coexist_per_candidate(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A newer ``--run-id`` must not evict an older key for the same
    candidate: records are stored one per replay key, so a driver retrying
    an earlier step after a later step still takes the replay path instead
    of re-evaluating."""
    session_root = tmp_path / "sessions"
    session_id = "session_next_replay_coexist"
    _init_fixture_session(
        session_root=session_root, session_id=session_id, capsys=capsys
    )
    frontier_args = _write_single_candidate_frontier(tmp_path, "cand_replay_coexist")

    first = _session_next(
        session_root=session_root,
        session_id=session_id,
        capsys=capsys,
        extra_args=("--run-id", "step-1", *frontier_args),
    )
    assert first["evaluated"] is True
    assert first["replayed"] is False
    assert first["observation_count"] == 1

    # Same candidate and seed: the observation dedups on its content-derived
    # run_id, and step-2's replay key is persisted alongside step-1's.
    second = _session_next(
        session_root=session_root,
        session_id=session_id,
        capsys=capsys,
        extra_args=("--run-id", "step-2", *frontier_args),
    )
    assert second["evaluated"] is True
    assert second["deduplicated"] is True
    assert second["observation_count"] == 1

    eval_runs_dir = session_root / session_id / "eval_runs"
    record_paths = sorted(eval_runs_dir.glob("*.json"))
    assert all(path.name.startswith("run-") for path in record_paths)
    records = [json.loads(path.read_text(encoding="utf-8")) for path in record_paths]
    assert sorted(str(record["run_id"]) for record in records) == [
        "step-1",
        "step-2",
    ]

    # The step-1 retry replays the stored record: no re-evaluation, no
    # observation growth.
    retry = _session_next(
        session_root=session_root,
        session_id=session_id,
        capsys=capsys,
        extra_args=("--run-id", "step-1", *frontier_args),
    )
    assert retry["evaluated"] is False
    assert retry["replayed"] is True
    assert retry["run_id"] == "step-1"
    assert retry["observation_count"] == 1

    observations_path = session_root / session_id / "observations.jsonl"
    assert len(observations_path.read_text(encoding="utf-8").splitlines()) == 1


@covers("M3-016")
def test_session_next_replays_legacy_candidate_keyed_record(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Sessions written before replay-keyed filenames stored the keyed
    record at ``<candidate_id>.json``. Replay lookup matches on the embedded
    run_id across every record file, so the legacy single-record layout
    keeps replaying without migration."""
    session_root = tmp_path / "sessions"
    session_id = "session_next_replay_legacy"
    _init_fixture_session(
        session_root=session_root, session_id=session_id, capsys=capsys
    )
    frontier_args = _write_single_candidate_frontier(tmp_path, "cand_replay_legacy")

    first = _session_next(
        session_root=session_root,
        session_id=session_id,
        capsys=capsys,
        extra_args=("--run-id", "step-1", *frontier_args),
    )
    assert first["evaluated"] is True

    # Rebuild the pre-coexistence layout: the keyed record lives at
    # <candidate_id>.json instead of a run-keyed filename.
    eval_runs_dir = session_root / session_id / "eval_runs"
    record_paths = sorted(eval_runs_dir.glob("*.json"))
    assert len(record_paths) == 1
    record_paths[0].rename(eval_runs_dir / "cand_replay_legacy.json")

    replayed = _session_next(
        session_root=session_root,
        session_id=session_id,
        capsys=capsys,
        extra_args=("--run-id", "step-1", *frontier_args),
    )
    assert replayed["evaluated"] is False
    assert replayed["replayed"] is True
    assert replayed["observation_count"] == 1
