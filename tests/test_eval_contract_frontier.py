from __future__ import annotations

import io
import json
import os
import subprocess

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from autoclanker.bayes_layer.eval_contract import (
    capture_eval_contract,
    compare_eval_contracts,
    drift_status_for_contracts,
    isolated_execution_workspace,
)
from autoclanker.bayes_layer.frontier import parse_frontier_payload, summarize_frontier
from autoclanker.bayes_layer.session_store import FilesystemSessionStore
from autoclanker.bayes_layer.timeouts import GIT_TIMEOUT_ENV
from autoclanker.bayes_layer.types import (
    FrontierCandidate,
    FrontierDocument,
    RankedCandidate,
    SessionFailure,
    ValidAdapterConfig,
    ValidationFailure,
)
from autoclanker.cli import EXIT_SESSION_ERROR, EXIT_VALIDATION_ERROR, main
from tests.compliance import covers


def _require_mapping(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise AssertionError("Expected a JSON object.")
    return cast(dict[str, object], value)


def _run_cli(argv: list[str]) -> dict[str, object]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        exit_code = main(argv)
    if exit_code != 0:
        raise AssertionError(
            f"autoclanker {' '.join(argv)!r} failed: {stderr.getvalue().strip()}"
        )
    return _require_mapping(json.loads(stdout.getvalue()))


def _run_cli_expect_failure(argv: list[str]) -> tuple[int, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        exit_code = main(argv)
    return exit_code, stderr.getvalue()


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _init_git_workspace(root: Path) -> None:
    (root / "benchmarks").mkdir(parents=True, exist_ok=True)
    (root / "benchmarks" / "fixture.txt").write_text("benchmark:v1\n", encoding="utf-8")
    (root / "autoclanker.eval.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    (root / "requirements.lock").write_text("fixture==1\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=root, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "autoclanker-tests@example.com"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "autoclanker tests"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "commit.gpgsign", "false"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "add", "."], cwd=root, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"],
        cwd=root,
        check=True,
        capture_output=True,
    )


def _write_fixture_adapter_config(
    path: Path,
    *,
    workspace_root: Path,
    eval_policy: dict[str, object] | None = None,
) -> None:
    metadata: dict[str, object] = {
        "benchmark_root": str(workspace_root / "benchmarks"),
        "eval_harness_path": str(workspace_root / "autoclanker.eval.sh"),
        "environment_paths": [str(workspace_root / "requirements.lock")],
        "workspace_root": str(workspace_root),
        "workspace_snapshot_mode": "git_worktree",
    }
    if eval_policy is not None:
        metadata["eval_policy"] = eval_policy
    _write_json(
        path,
        {
            "adapter": {
                "kind": "fixture",
                "mode": "fixture",
                "session_root": ".autoclanker",
                "metadata": metadata,
            }
        },
    )


def _candidate_payload(
    candidate_id: str, genotype: list[dict[str, str]]
) -> dict[str, object]:
    return {"candidate_id": candidate_id, "genotype": genotype}


@covers("M3-007", "M3-008")
def test_session_init_persists_eval_contract_and_reports_drift(
    tmp_path: Path,
) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    _init_git_workspace(workspace_root)
    adapter_config = tmp_path / "adapter.json"
    session_root = tmp_path / "sessions"
    _write_fixture_adapter_config(adapter_config, workspace_root=workspace_root)

    init_payload = _run_cli(
        [
            "session",
            "init",
            "--session-id",
            "contract_demo",
            "--era-id",
            "era_contract_v1",
            "--session-root",
            str(session_root),
            "--adapter-config",
            str(adapter_config),
        ]
    )
    assert init_payload["eval_contract_matches_current"] is True
    assert init_payload["eval_contract_drift_status"] == "locked"
    contract = _require_mapping(init_payload["eval_contract"])
    assert contract["measurement_mode"] == "parallel_ok"
    assert contract["stabilization_mode"] == "soft"
    session_path = session_root / "contract_demo"
    assert (session_path / "eval_contract.json").exists()

    (workspace_root / "benchmarks" / "fixture.txt").write_text(
        "benchmark:v2\n",
        encoding="utf-8",
    )
    drifted = _run_cli(
        [
            "session",
            "status",
            "--session-id",
            "contract_demo",
            "--session-root",
            str(session_root),
            "--adapter-config",
            str(adapter_config),
        ]
    )
    assert drifted["eval_contract_drift_status"] == "drifted"
    assert drifted["eval_contract_matches_current"] is False


@covers("M3-015")
def test_review_bundle_uses_same_eval_contract_drift_truth_as_status(
    tmp_path: Path,
) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    _init_git_workspace(workspace_root)
    adapter_config = tmp_path / "adapter.json"
    session_root = tmp_path / "sessions"
    _write_fixture_adapter_config(adapter_config, workspace_root=workspace_root)

    _run_cli(
        [
            "session",
            "init",
            "--session-id",
            "review_contract_demo",
            "--era-id",
            "era_review_contract_v1",
            "--session-root",
            str(session_root),
            "--adapter-config",
            str(adapter_config),
        ]
    )
    review_bundle = _run_cli(
        [
            "session",
            "review-bundle",
            "--session-id",
            "review_contract_demo",
            "--session-root",
            str(session_root),
            "--adapter-config",
            str(adapter_config),
        ]
    )
    status = _run_cli(
        [
            "session",
            "status",
            "--session-id",
            "review_contract_demo",
            "--session-root",
            str(session_root),
            "--adapter-config",
            str(adapter_config),
        ]
    )
    assert _require_mapping(review_bundle["trust"])["status"] == "locked"
    assert (
        _require_mapping(review_bundle["trust"])["locked_eval_contract_digest"]
        == status["eval_contract_digest"]
    )
    assert (
        _require_mapping(review_bundle["trust"])["current_eval_contract_digest"]
        == status["current_eval_contract_digest"]
    )
    assert (
        _require_mapping(review_bundle["trust"])["status"]
        == status["eval_contract_drift_status"]
    )

    (workspace_root / "benchmarks" / "fixture.txt").write_text(
        "benchmark:v2\n",
        encoding="utf-8",
    )
    drifted_review_bundle = _run_cli(
        [
            "session",
            "review-bundle",
            "--session-id",
            "review_contract_demo",
            "--session-root",
            str(session_root),
            "--adapter-config",
            str(adapter_config),
        ]
    )
    drifted_status = _run_cli(
        [
            "session",
            "status",
            "--session-id",
            "review_contract_demo",
            "--session-root",
            str(session_root),
            "--adapter-config",
            str(adapter_config),
        ]
    )
    assert _require_mapping(drifted_review_bundle["trust"])["status"] == "drifted"
    assert (
        _require_mapping(drifted_review_bundle["trust"])["status"]
        == drifted_status["eval_contract_drift_status"]
    )
    assert (
        _require_mapping(drifted_review_bundle["trust"])[
            "eval_contract_matches_current"
        ]
        is False
    )


@covers("M3-009", "M3-011", "M3-013")
def test_session_run_eval_uses_isolated_worktree_and_records_eval_run_artifact(
    tmp_path: Path,
) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    _init_git_workspace(workspace_root)
    adapter_config = tmp_path / "adapter.json"
    session_root = tmp_path / "sessions"
    candidate_path = tmp_path / "candidate.json"
    _write_fixture_adapter_config(
        adapter_config,
        workspace_root=workspace_root,
        eval_policy={"mode": "exclusive", "stabilization": "soft"},
    )
    _write_json(
        candidate_path,
        _candidate_payload(
            "cand_compiled",
            [{"gene_id": "parser.matcher", "state_id": "matcher_compiled"}],
        ),
    )

    _run_cli(
        [
            "session",
            "init",
            "--session-id",
            "run_eval_demo",
            "--era-id",
            "era_contract_v1",
            "--session-root",
            str(session_root),
            "--adapter-config",
            str(adapter_config),
        ]
    )
    result = _run_cli(
        [
            "session",
            "run-eval",
            "--session-id",
            "run_eval_demo",
            "--candidate-input",
            str(candidate_path),
            "--seed",
            "7",
            "--session-root",
            str(session_root),
            "--adapter-config",
            str(adapter_config),
        ]
    )
    eval_result = _require_mapping(result["result"])
    execution = _require_mapping(eval_result["execution_metadata"])
    assert execution["isolation_mode"] == "git_worktree"
    assert isinstance(execution["workspace_root"], str)
    assert not str(execution["workspace_root"]).startswith(str(workspace_root))
    assert execution["measurement_mode"] == "exclusive"
    assert execution["stabilization_mode"] == "soft"
    assert execution["lease_acquired"] is True
    assert isinstance(execution["lease_scope"], str)
    assert isinstance(execution["lease_wait_sec"], int | float)
    assert isinstance(execution["stabilization_delay_sec"], int | float)
    assert execution["lease_wait_sec"] >= 0
    assert execution["stabilization_delay_sec"] >= 0
    assert (
        session_root / "run_eval_demo" / "eval_runs" / "cand_compiled.json"
    ).exists()
    status = _run_cli(
        [
            "session",
            "status",
            "--session-id",
            "run_eval_demo",
            "--session-root",
            str(session_root),
            "--adapter-config",
            str(adapter_config),
        ]
    )
    assert status["last_eval_measurement_mode"] == "exclusive"
    assert status["last_eval_stabilization_mode"] == "soft"
    assert status["last_eval_used_lease"] is True
    assert isinstance(status["last_eval_noisy_system"], bool)


@covers("M3-010")
def test_session_ingest_eval_rejects_contract_drift(
    tmp_path: Path,
) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    _init_git_workspace(workspace_root)
    adapter_config = tmp_path / "adapter.json"
    session_root = tmp_path / "sessions"
    eval_result_path = tmp_path / "eval.json"
    candidate_path = tmp_path / "temp-candidate.json"
    _write_fixture_adapter_config(adapter_config, workspace_root=workspace_root)
    _write_json(
        candidate_path,
        _candidate_payload(
            "cand_temp",
            [{"gene_id": "parser.matcher", "state_id": "matcher_compiled"}],
        ),
    )

    _run_cli(
        [
            "session",
            "init",
            "--session-id",
            "ingest_contract_demo",
            "--era-id",
            "era_contract_v1",
            "--session-root",
            str(session_root),
            "--adapter-config",
            str(adapter_config),
        ]
    )
    valid_result = _require_mapping(
        _run_cli(
            [
                "session",
                "run-eval",
                "--session-id",
                "ingest_contract_demo",
                "--candidate-input",
                str(candidate_path),
                "--session-root",
                str(session_root),
                "--adapter-config",
                str(adapter_config),
            ]
        )["result"]
    )
    # Remove the auto-appended observation and reuse the result as an external ingest payload.
    observations_path = session_root / "ingest_contract_demo" / "observations.jsonl"
    observations_path.write_text("", encoding="utf-8")
    contract = _require_mapping(valid_result["eval_contract"])
    contract["benchmark_tree_digest"] = "sha256:mismatched"
    valid_result["eval_contract"] = contract
    _write_json(eval_result_path, valid_result)

    exit_code, stderr = _run_cli_expect_failure(
        [
            "session",
            "ingest-eval",
            "--session-id",
            "ingest_contract_demo",
            "--input",
            str(eval_result_path),
            "--session-root",
            str(session_root),
            "--adapter-config",
            str(adapter_config),
        ]
    )
    assert exit_code == EXIT_SESSION_ERROR
    assert "locked session contract" in stderr


def _drift_session_setup(
    tmp_path: Path,
    *,
    session_id: str,
) -> tuple[Path, Path, Path]:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    _init_git_workspace(workspace_root)
    adapter_config = tmp_path / "adapter.json"
    session_root = tmp_path / "sessions"
    _write_fixture_adapter_config(adapter_config, workspace_root=workspace_root)
    _run_cli(
        [
            "session",
            "init",
            "--session-id",
            session_id,
            "--era-id",
            "era_contract_v1",
            "--session-root",
            str(session_root),
            "--adapter-config",
            str(adapter_config),
        ]
    )
    return workspace_root, adapter_config, session_root


def test_relock_contract_records_provenance_and_updates_manifest(
    tmp_path: Path,
) -> None:
    session_id = "relock_demo"
    workspace_root, adapter_config, session_root = _drift_session_setup(
        tmp_path, session_id=session_id
    )
    locked_digest = json.loads(
        (session_root / session_id / "eval_contract.json").read_text(encoding="utf-8")
    )["contract_digest"]

    (workspace_root / "benchmarks" / "fixture.txt").write_text(
        "benchmark:v2\n",
        encoding="utf-8",
    )
    drifted_status = _run_cli(
        [
            "session",
            "status",
            "--session-id",
            session_id,
            "--session-root",
            str(session_root),
            "--adapter-config",
            str(adapter_config),
        ]
    )
    assert drifted_status["eval_contract_drift_status"] == "drifted"

    relock = _run_cli(
        [
            "session",
            "relock-contract",
            "--session-id",
            session_id,
            "--reason",
            "intentional benchmark refresh",
            "--session-root",
            str(session_root),
            "--adapter-config",
            str(adapter_config),
        ]
    )
    assert relock["previous_digest"] == locked_digest
    assert relock["new_digest"] != locked_digest
    assert relock["changed"] is True
    assert relock["eval_contract_digest"] == relock["new_digest"]
    assert relock["eval_contract_drift_status"] == "locked"
    assert relock["eval_contract_matches_current"] is True

    events = [
        _require_mapping(json.loads(line))
        for line in (session_root / session_id / "contract_events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(events) == 1
    event = events[0]
    assert event["event"] == "relock"
    assert event["previous_digest"] == locked_digest
    assert event["new_digest"] == relock["new_digest"]
    assert event["reason"] == "intentional benchmark refresh"
    assert isinstance(event["at"], str)
    assert isinstance(event["actor"], str) and event["actor"]


def test_relock_requires_reason(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "session",
                "relock-contract",
                "--session-id",
                "relock_missing_reason",
                "--session-root",
                str(tmp_path / "sessions"),
            ]
        )
    assert excinfo.value.code == EXIT_VALIDATION_ERROR


def test_status_surfaces_mixed_observation_digests(tmp_path: Path) -> None:
    session_id = "mixed_digest_demo"
    workspace_root, adapter_config, session_root = _drift_session_setup(
        tmp_path, session_id=session_id
    )
    candidate_path = tmp_path / "candidate.json"
    _write_json(
        candidate_path,
        _candidate_payload(
            "cand_mixed",
            [{"gene_id": "parser.matcher", "state_id": "matcher_compiled"}],
        ),
    )
    common_argv = [
        "--session-id",
        session_id,
        "--session-root",
        str(session_root),
        "--adapter-config",
        str(adapter_config),
    ]
    _run_cli(
        ["session", "run-eval", "--candidate-input", str(candidate_path), "--seed", "0"]
        + common_argv
    )
    (workspace_root / "benchmarks" / "fixture.txt").write_text(
        "benchmark:v2\n",
        encoding="utf-8",
    )
    _run_cli(
        ["session", "relock-contract", "--reason", "benchmark refresh"] + common_argv
    )
    _run_cli(
        ["session", "run-eval", "--candidate-input", str(candidate_path), "--seed", "1"]
        + common_argv
    )

    status = _run_cli(["session", "status"] + common_argv)
    digest_counts = _require_mapping(status["observation_contract_digest_counts"])
    assert len(digest_counts) == 2
    assert sorted(cast(int, value) for value in digest_counts.values()) == [1, 1]
    assert str(status["eval_contract_digest"]) in digest_counts


@covers("M3-010")
def test_run_eval_refuses_drifted_surface(tmp_path: Path) -> None:
    session_id = "run_eval_drift_demo"
    workspace_root, adapter_config, session_root = _drift_session_setup(
        tmp_path, session_id=session_id
    )
    candidate_path = tmp_path / "candidate.json"
    _write_json(
        candidate_path,
        _candidate_payload(
            "cand_drift",
            [{"gene_id": "parser.matcher", "state_id": "matcher_compiled"}],
        ),
    )
    common_argv = [
        "--session-id",
        session_id,
        "--session-root",
        str(session_root),
        "--adapter-config",
        str(adapter_config),
    ]
    run_eval_argv = [
        "session",
        "run-eval",
        "--candidate-input",
        str(candidate_path),
    ] + common_argv
    first = _run_cli(run_eval_argv)
    assert first["observation_count"] == 1
    observations_path = session_root / session_id / "observations.jsonl"
    observations_bytes = observations_path.read_bytes()

    (workspace_root / "benchmarks" / "fixture.txt").write_text(
        "benchmark:v2\n",
        encoding="utf-8",
    )
    exit_code, stderr = _run_cli_expect_failure(run_eval_argv)
    assert exit_code == EXIT_SESSION_ERROR
    assert "Current evaluation surface drifted from the locked session contract" in (
        stderr
    )
    assert "relock-contract" in stderr
    # Nothing was appended: no observation stamped with the stale digest.
    assert observations_path.read_bytes() == observations_bytes

    relock = _run_cli(
        ["session", "relock-contract", "--reason", "benchmark refresh"] + common_argv
    )
    after_relock = _run_cli(run_eval_argv)
    assert after_relock["observation_count"] == 2
    assert after_relock["deduplicated"] is False
    new_result_contract = _require_mapping(
        _require_mapping(after_relock["result"])["eval_contract"]
    )
    assert new_result_contract["contract_digest"] == relock["new_digest"]


@covers("M3-010")
def test_run_frontier_checks_drift_once_before_the_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = "frontier_drift_demo"
    workspace_root, adapter_config, session_root = _drift_session_setup(
        tmp_path, session_id=session_id
    )
    frontier_path = tmp_path / "frontier.json"
    _write_json(
        frontier_path,
        {
            "candidates": [
                {
                    "candidate_id": "cand_default",
                    "genotype": [
                        {"gene_id": "parser.matcher", "state_id": "matcher_basic"}
                    ],
                },
                {
                    "candidate_id": "cand_compiled",
                    "genotype": [
                        {"gene_id": "parser.matcher", "state_id": "matcher_compiled"}
                    ],
                },
            ]
        },
    )
    from autoclanker.bayes_layer import cli_session as cli_session_module

    real_compare = cli_session_module.compare_eval_contracts
    compare_calls = {"count": 0}

    def _counting_compare(*args: Any, **kwargs: Any) -> Any:
        compare_calls["count"] += 1
        return real_compare(*args, **kwargs)

    monkeypatch.setattr(cli_session_module, "compare_eval_contracts", _counting_compare)
    run_frontier_argv = [
        "session",
        "run-frontier",
        "--session-id",
        session_id,
        "--frontier-input",
        str(frontier_path),
        "--session-root",
        str(session_root),
        "--adapter-config",
        str(adapter_config),
    ]

    # Clean surface: one preflight drift check hoisted before the candidate
    # loop, plus one post-execution recheck per executed candidate (N+1 for
    # N candidates) — the append path re-verifies the surface after every
    # adapter run so a mid-batch mutation can never be stamped as locked.
    result = _run_cli(run_frontier_argv)
    assert len(cast(list[object], result["results"])) == 2
    assert compare_calls["count"] == 3

    (workspace_root / "benchmarks" / "fixture.txt").write_text(
        "benchmark:v2\n",
        encoding="utf-8",
    )
    observations_path = session_root / session_id / "observations.jsonl"
    observations_bytes = observations_path.read_bytes()
    compare_calls["count"] = 0
    exit_code, stderr = _run_cli_expect_failure(run_frontier_argv)
    assert exit_code == EXIT_SESSION_ERROR
    assert "Current evaluation surface drifted from the locked session contract" in (
        stderr
    )
    assert compare_calls["count"] == 1
    # The batch refused up front: no candidate ran, nothing was appended.
    assert observations_path.read_bytes() == observations_bytes


@covers("M3-010")
def test_run_frontier_refuses_surface_mutated_during_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A candidate whose evaluation mutates the benchmark surface is refused
    at append time: the post-execution recheck catches drift the batch
    preflight cannot see, so neither the mutating candidate nor any
    successor is recorded against the stale locked contract."""
    session_id = "frontier_mid_eval_drift"
    workspace_root, adapter_config, session_root = _drift_session_setup(
        tmp_path, session_id=session_id
    )
    frontier_path = tmp_path / "frontier.json"
    _write_json(
        frontier_path,
        {
            "candidates": [
                {
                    "candidate_id": "cand_mutator",
                    "genotype": [
                        {"gene_id": "parser.matcher", "state_id": "matcher_basic"}
                    ],
                },
                {
                    "candidate_id": "cand_victim",
                    "genotype": [
                        {"gene_id": "parser.matcher", "state_id": "matcher_compiled"}
                    ],
                },
            ]
        },
    )
    from autoclanker.bayes_layer.adapters.fixture import FixtureAdapter

    real_evaluate = FixtureAdapter.evaluate_candidate
    evaluate_calls = {"count": 0}

    def _mutating_evaluate(self: FixtureAdapter, **kwargs: Any) -> Any:
        evaluate_calls["count"] += 1
        result = real_evaluate(self, **kwargs)
        # Candidate-controlled code mutates the locked benchmark surface
        # while its own evaluation is still in flight.
        (workspace_root / "benchmarks" / "fixture.txt").write_text(
            "benchmark:poisoned\n",
            encoding="utf-8",
        )
        return result

    monkeypatch.setattr(FixtureAdapter, "evaluate_candidate", _mutating_evaluate)
    observations_path = session_root / session_id / "observations.jsonl"
    exit_code, stderr = _run_cli_expect_failure(
        [
            "session",
            "run-frontier",
            "--session-id",
            session_id,
            "--frontier-input",
            str(frontier_path),
            "--session-root",
            str(session_root),
            "--adapter-config",
            str(adapter_config),
        ]
    )
    assert exit_code == EXIT_SESSION_ERROR
    assert "Current evaluation surface drifted from the locked session contract" in (
        stderr
    )
    # The mutating candidate executed, but its post-execution recheck refused
    # the append: no observation exists, and the second candidate never ran
    # on the drifted surface.
    assert evaluate_calls["count"] == 1
    assert not observations_path.exists()


@covers("M4-006")
def test_session_suggest_and_frontier_status_preserve_frontier_metadata(
    tmp_path: Path,
) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    _init_git_workspace(workspace_root)
    adapter_config = tmp_path / "adapter.json"
    session_root = tmp_path / "sessions"
    frontier_path = tmp_path / "frontier.json"
    _write_fixture_adapter_config(adapter_config, workspace_root=workspace_root)
    _write_json(
        frontier_path,
        {
            "frontier_id": "frontier_parser",
            "default_family_id": "family_default",
            "candidates": [
                {
                    "candidate_id": "cand_default",
                    "family_id": "baseline",
                    "origin_kind": "seed",
                    "genotype": [
                        {"gene_id": "parser.matcher", "state_id": "matcher_basic"}
                    ],
                },
                {
                    "candidate_id": "cand_compiled",
                    "family_id": "matcher_family",
                    "origin_kind": "belief",
                    "parent_belief_ids": ["belief_compiled"],
                    "budget_weight": 2.0,
                    "genotype": [
                        {"gene_id": "parser.matcher", "state_id": "matcher_compiled"}
                    ],
                },
                {
                    "candidate_id": "cand_context_pair",
                    "family_id": "plan_family",
                    "origin_kind": "merge",
                    "parent_candidate_ids": ["cand_compiled", "cand_default"],
                    "origin_query_ids": ["query_compare_001"],
                    "notes": "combine matcher and plan",
                    "genotype": [
                        {"gene_id": "parser.matcher", "state_id": "matcher_compiled"},
                        {"gene_id": "parser.plan", "state_id": "plan_context_pair"},
                    ],
                },
            ],
        },
    )

    _run_cli(
        [
            "session",
            "init",
            "--session-id",
            "frontier_demo",
            "--era-id",
            "era_contract_v1",
            "--session-root",
            str(session_root),
            "--adapter-config",
            str(adapter_config),
        ]
    )
    suggest = _run_cli(
        [
            "session",
            "suggest",
            "--session-id",
            "frontier_demo",
            "--candidates-input",
            str(frontier_path),
            "--session-root",
            str(session_root),
            "--adapter-config",
            str(adapter_config),
        ]
    )
    ranked_candidates = cast(list[object], suggest["ranked_candidates"])
    top_candidate = _require_mapping(ranked_candidates[0])
    assert top_candidate["family_id"] in {"matcher_family", "plan_family", "baseline"}
    assert "frontier_summary" in suggest
    compiled_candidate = next(
        _require_mapping(item)
        for item in ranked_candidates
        if _require_mapping(item)["candidate_id"] == "cand_compiled"
    )
    assert compiled_candidate["origin_kind"] == "belief"
    assert compiled_candidate["parent_belief_ids"] == ["belief_compiled"]
    assert compiled_candidate["budget_weight"] == 2.0
    merged_candidate = next(
        _require_mapping(item)
        for item in ranked_candidates
        if _require_mapping(item)["candidate_id"] == "cand_context_pair"
    )
    assert merged_candidate["origin_kind"] == "merge"
    assert merged_candidate["parent_candidate_ids"] == [
        "cand_compiled",
        "cand_default",
    ]
    assert merged_candidate["origin_query_ids"] == ["query_compare_001"]
    assert merged_candidate["notes"] == "combine matcher and plan"

    frontier_status = _run_cli(
        [
            "session",
            "frontier-status",
            "--session-id",
            "frontier_demo",
            "--session-root",
            str(session_root),
            "--adapter-config",
            str(adapter_config),
        ]
    )
    summary = _require_mapping(frontier_status["frontier_summary"])
    assert summary["family_count"] == 3
    assert _require_mapping(summary["budget_allocations"]) == {
        "baseline": 0.25,
        "matcher_family": 0.5,
        "plan_family": 0.25,
    }
    pending_merges = cast(list[object], summary["pending_merge_suggestions"])
    assert pending_merges
    merge = _require_mapping(pending_merges[0])
    assert set(cast(list[object], merge["candidate_ids"])) <= {
        "cand_default",
        "cand_compiled",
        "cand_context_pair",
    }
    assert set(cast(list[object], merge["family_ids"])) <= {
        "baseline",
        "matcher_family",
        "plan_family",
    }
    assert (session_root / "frontier_demo" / "frontier_status.json").exists()
    proposal_ledger = _require_mapping(
        json.loads(
            (session_root / "frontier_demo" / "proposal_ledger.json").read_text(
                encoding="utf-8"
            )
        )
    )
    assert (
        proposal_ledger["current_proposal_id"]
        == f"proposal_{top_candidate['candidate_id']}"
    )
    proposal_entries = cast(list[object], proposal_ledger["entries"])
    assert any(
        _require_mapping(item)["readiness_state"] in {"candidate", "deferred"}
        for item in proposal_entries
    )
    delta_summary = _require_mapping(
        json.loads(
            (session_root / "frontier_demo" / "belief_delta_summary.json").read_text(
                encoding="utf-8"
            )
        )
    )
    assert "notes" in delta_summary
    query_artifact = _require_mapping(
        json.loads((session_root / "frontier_demo" / "query.json").read_text("utf-8"))
    )
    assert query_artifact["objective_backend"] == "heuristic_independent_normal"
    assert query_artifact["acquisition_backend"] == "optimistic_upper_confidence"
    assert query_artifact["follow_up_query_type"] == "pairwise_preference"
    assert isinstance(query_artifact["follow_up_comparison"], str)
    persisted_ranked = cast(list[object], query_artifact["ranked_candidates"])
    persisted_compiled = next(
        _require_mapping(item)
        for item in persisted_ranked
        if _require_mapping(item)["candidate_id"] == "cand_compiled"
    )
    assert persisted_compiled["parent_belief_ids"] == ["belief_compiled"]
    status = _run_cli(
        [
            "session",
            "status",
            "--session-id",
            "frontier_demo",
            "--session-root",
            str(session_root),
            "--adapter-config",
            str(adapter_config),
        ]
    )
    assert status["last_objective_backend"] == "heuristic_independent_normal"
    assert status["last_acquisition_backend"] == "optimistic_upper_confidence"
    assert status["last_follow_up_query_type"] == "pairwise_preference"
    assert isinstance(status["last_follow_up_comparison"], str)
    assert cast(int, status["proposal_entry_count"]) >= 1
    assert status["latest_proposal_id"] == f"proposal_{top_candidate['candidate_id']}"
    assert status["latest_proposal_state"] in {"candidate", "deferred"}


@covers("M3-012", "M4-006")
def test_session_run_frontier_executes_batch_and_persists_frontier_summary(
    tmp_path: Path,
) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    _init_git_workspace(workspace_root)
    adapter_config = tmp_path / "adapter.json"
    session_root = tmp_path / "sessions"
    frontier_path = tmp_path / "frontier.json"
    _write_fixture_adapter_config(adapter_config, workspace_root=workspace_root)
    _write_json(
        frontier_path,
        {
            "frontier_id": "frontier_run_batch",
            "default_family_id": "family_default",
            "candidates": [
                {
                    "candidate_id": "cand_default",
                    "family_id": "baseline",
                    "origin_kind": "seed",
                    "genotype": [
                        {"gene_id": "parser.matcher", "state_id": "matcher_basic"}
                    ],
                },
                {
                    "candidate_id": "cand_compiled",
                    "family_id": "matcher_family",
                    "origin_kind": "belief",
                    "genotype": [
                        {"gene_id": "parser.matcher", "state_id": "matcher_compiled"}
                    ],
                },
            ],
        },
    )

    _run_cli(
        [
            "session",
            "init",
            "--session-id",
            "frontier_batch_demo",
            "--era-id",
            "era_contract_v1",
            "--session-root",
            str(session_root),
            "--adapter-config",
            str(adapter_config),
        ]
    )
    result = _run_cli(
        [
            "session",
            "run-frontier",
            "--session-id",
            "frontier_batch_demo",
            "--frontier-input",
            str(frontier_path),
            "--session-root",
            str(session_root),
            "--adapter-config",
            str(adapter_config),
        ]
    )
    results = cast(list[object], result["results"])
    assert len(results) == 2
    ranked_candidates = cast(list[object], result["ranked_candidates"])
    assert len(ranked_candidates) == 2
    summary = _require_mapping(result["frontier_summary"])
    assert summary["candidate_count"] == 2
    assert summary["family_count"] == 2
    assert (
        session_root / "frontier_batch_demo" / "eval_runs" / "cand_default.json"
    ).exists()
    assert (
        session_root / "frontier_batch_demo" / "eval_runs" / "cand_compiled.json"
    ).exists()
    assert (session_root / "frontier_batch_demo" / "frontier_status.json").exists()


@covers("M4-004")
def test_legacy_candidate_pool_still_normalizes_into_default_frontier_family(
    tmp_path: Path,
) -> None:
    session_root = tmp_path / "sessions"
    candidates_path = tmp_path / "legacy-candidates.json"
    _write_json(
        candidates_path,
        {
            "candidates": [
                {
                    "candidate_id": "cand_legacy",
                    "genotype": [
                        {"gene_id": "parser.matcher", "state_id": "matcher_compiled"}
                    ],
                }
            ]
        },
    )
    _run_cli(
        [
            "session",
            "init",
            "--session-id",
            "legacy_demo",
            "--era-id",
            "era_contract_v1",
            "--session-root",
            str(session_root),
        ]
    )
    suggest = _run_cli(
        [
            "session",
            "suggest",
            "--session-id",
            "legacy_demo",
            "--candidates-input",
            str(candidates_path),
            "--session-root",
            str(session_root),
        ]
    )
    ranked_candidates = cast(list[object], suggest["ranked_candidates"])
    first = _require_mapping(ranked_candidates[0])
    assert first["family_id"] == "family_default"


def _git_worktree_adapter_config(workspace_root: Path) -> ValidAdapterConfig:
    return ValidAdapterConfig(
        kind="fixture",
        mode="fixture",
        session_root=".autoclanker",
        metadata={
            "benchmark_root": str(workspace_root / "benchmarks"),
            "eval_harness_path": str(workspace_root / "autoclanker.eval.sh"),
            "environment_paths": [str(workspace_root / "requirements.lock")],
            "workspace_root": str(workspace_root),
            "workspace_snapshot_mode": "git_worktree",
        },
    )


def test_git_helpers_treat_timeout_as_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    _init_git_workspace(workspace_root)
    config = _git_worktree_adapter_config(workspace_root)

    baseline = capture_eval_contract(config, kind="fixture")
    assert baseline.workspace_snapshot_mode == "git_worktree"
    assert (baseline.workspace_snapshot_id or "").startswith("git:")

    # With an unmeetable git budget every git helper times out; capture must
    # degrade exactly as if git were unavailable (copy mode, tree snapshot id).
    monkeypatch.setenv(GIT_TIMEOUT_ENV, "0.000001")
    timed_out = capture_eval_contract(config, kind="fixture")
    assert timed_out.workspace_snapshot_mode == "copy"
    assert (timed_out.workspace_snapshot_id or "").startswith("tree:")

    # Isolation for an already-locked git_worktree contract falls back to copy
    # mode instead of hanging or crashing.
    with isolated_execution_workspace(baseline) as (mode, root):
        assert mode == "copy"
        assert root is not None
        assert Path(root).exists()


def test_worktree_add_and_remove_timeouts_degrade_safely(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    _init_git_workspace(workspace_root)
    config = _git_worktree_adapter_config(workspace_root)
    baseline = capture_eval_contract(config, kind="fixture")
    assert baseline.workspace_snapshot_mode == "git_worktree"

    real_run = subprocess.run

    def _timeout_when(fragment: str) -> Any:
        def _fake(*args: Any, **kwargs: Any) -> Any:
            command = args[0] if args else kwargs["args"]
            rendered = " ".join(str(item) for item in command)
            if fragment in rendered:
                raise subprocess.TimeoutExpired(cmd=rendered, timeout=0.01)
            return cast(Any, real_run)(*args, **kwargs)

        return _fake

    # `git worktree add` timing out falls through to copy isolation.
    monkeypatch.setattr(subprocess, "run", _timeout_when("worktree add"))
    with isolated_execution_workspace(baseline) as (mode, root):
        assert mode == "copy"
        assert root is not None

    # `git worktree remove` timing out is suppressed cleanup, never an error.
    monkeypatch.setattr(subprocess, "run", _timeout_when("worktree remove"))
    with isolated_execution_workspace(baseline) as (mode, root):
        assert mode == "git_worktree"
        assert root is not None
        assert Path(root).exists()

    # `git rev-parse HEAD` timing out (no snapshot revision recorded) also
    # falls back to copy isolation.
    headless = replace(baseline, workspace_snapshot_id=None)
    monkeypatch.setattr(subprocess, "run", _timeout_when("rev-parse HEAD"))
    with isolated_execution_workspace(headless) as (mode, root):
        assert mode == "copy"
        assert root is not None


@covers("M11-008")
def test_run_eval_rejects_path_traversal_candidate_id(tmp_path: Path) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    _init_git_workspace(workspace_root)
    adapter_config = tmp_path / "adapter.json"
    session_root = tmp_path / "sessions"
    candidate_path = tmp_path / "candidate.json"
    _write_fixture_adapter_config(adapter_config, workspace_root=workspace_root)
    _write_json(
        candidate_path,
        _candidate_payload(
            "../../escape",
            [{"gene_id": "parser.matcher", "state_id": "matcher_compiled"}],
        ),
    )

    _run_cli(
        [
            "session",
            "init",
            "--session-id",
            "traversal_demo",
            "--era-id",
            "era_contract_v1",
            "--session-root",
            str(session_root),
            "--adapter-config",
            str(adapter_config),
        ]
    )
    exit_code, stderr = _run_cli_expect_failure(
        [
            "session",
            "run-eval",
            "--session-id",
            "traversal_demo",
            "--candidate-input",
            str(candidate_path),
            "--session-root",
            str(session_root),
            "--adapter-config",
            str(adapter_config),
        ]
    )

    assert exit_code == EXIT_VALIDATION_ERROR
    assert "candidate_id" in stderr
    assert "../../escape" in stderr
    assert list(tmp_path.rglob("escape.json")) == []
    eval_runs_dir = session_root / "traversal_demo" / "eval_runs"
    assert not eval_runs_dir.exists() or not any(eval_runs_dir.iterdir())


@covers("M11-008")
def test_frontier_payload_rejects_separator_candidate_ids() -> None:
    genotype = [{"gene_id": "parser.matcher", "state_id": "matcher_compiled"}]
    for bad_candidate_id in ("../../escape", "a/b", "a\\b", "..", ".", "", " "):
        with pytest.raises(ValidationFailure):
            parse_frontier_payload(
                {
                    "frontier_id": "frontier_bad",
                    "candidates": [
                        {"candidate_id": bad_candidate_id, "genotype": genotype}
                    ],
                }
            )


@covers("M11-009")
def test_frontier_payload_rejects_duplicate_gene_states_r5_03() -> None:
    """R5-03 intake boundary: a candidate genotype carrying two states of the
    same gene passed the frontier parser, was scored as two active genes plus
    an impossible pair effect, and then collapsed to one arbitrary state at
    the adapters' gene-keyed materialization. The parser now refuses it."""
    with pytest.raises(ValidationFailure, match="conflicting states"):
        parse_frontier_payload(
            {
                "frontier_id": "frontier_dup_gene",
                "candidates": [
                    {
                        "candidate_id": "cand_dup",
                        "genotype": [
                            {"gene_id": "tuning.chunk", "state_id": "chunk_small"},
                            {"gene_id": "tuning.chunk", "state_id": "chunk_large"},
                        ],
                    }
                ],
            }
        )
    # A single state per gene still parses.
    document = parse_frontier_payload(
        {
            "frontier_id": "frontier_ok",
            "candidates": [
                {
                    "candidate_id": "cand_ok",
                    "genotype": [
                        {"gene_id": "tuning.chunk", "state_id": "chunk_large"},
                        {"gene_id": "parser.matcher", "state_id": "matcher_compiled"},
                    ],
                }
            ],
        }
    )
    assert len(document.candidates[0].genotype) == 2


@covers("M11-008")
def test_write_eval_run_record_refuses_multi_component_ids(tmp_path: Path) -> None:
    store = FilesystemSessionStore(root=tmp_path / "sessions")
    for bad_candidate_id in ("../../escape", "nested/id", "..", ".", ""):
        with pytest.raises(SessionFailure, match="single path component"):
            store.write_eval_run_record(
                "session_a",
                candidate_id=bad_candidate_id,
                payload={"ok": True},
            )
    assert list((tmp_path / "sessions").rglob("*.json")) == []

    record_path = store.write_eval_run_record(
        "session_a",
        candidate_id="cand_ok",
        payload={"ok": True},
    )
    assert record_path.name == "cand_ok.json"
    assert record_path.parent.name == "eval_runs"


def test_frontier_payload_rejects_non_finite_budget_weight() -> None:
    """A non-finite candidate budget_weight (the value a YAML ``.nan`` or
    ``.inf`` produces) is refused at parse: without this it would flow through
    summarize_frontier into the frontier-status artifact and serialize as the
    non-RFC-JSON token NaN, which the store's own reader then rejects on
    reload. Finite weights still pass. (Since R7-06 the schema's
    ``minimum: 0`` intercepts ``-inf`` first; NaN and ``+inf`` still reach
    the finiteness check.)"""
    genotype = [{"gene_id": "parser.matcher", "state_id": "matcher_compiled"}]
    for bad_weight in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValidationFailure, match="finite|minimum of 0"):
            parse_frontier_payload(
                {
                    "frontier_id": "frontier_bad_weight",
                    "candidates": [
                        {
                            "candidate_id": "cand_ok",
                            "genotype": genotype,
                            "budget_weight": bad_weight,
                        }
                    ],
                }
            )

    document = parse_frontier_payload(
        {
            "frontier_id": "frontier_good_weight",
            "candidates": [
                {
                    "candidate_id": "cand_ok",
                    "genotype": genotype,
                    "budget_weight": 2.5,
                }
            ],
        }
    )
    assert document.candidates[0].budget_weight == 2.5


def test_write_frontier_status_refuses_non_finite_allocation(tmp_path: Path) -> None:
    """Belt-and-braces on the write path: even a non-finite value that reached
    a frontier summary by some route can never be emitted as non-RFC JSON —
    _json_dump passes allow_nan=False, so the store raises instead of writing a
    bare NaN token that it could not read back."""
    from autoclanker.bayes_layer.types import FrontierSummary

    store = FilesystemSessionStore(root=tmp_path / "sessions")
    summary = FrontierSummary(
        frontier_id="frontier_nan",
        candidate_count=0,
        family_count=0,
        family_representatives=(),
        dropped_family_reasons={},
        pending_queries=(),
        pending_merge_suggestions=(),
        budget_allocations={"family_nan": float("nan")},
    )
    with pytest.raises(ValueError, match="Out of range float|not JSON compliant"):
        store.write_frontier_status("session_nan", summary)


def _weighted_frontier_payload(weights: dict[str, float]) -> dict[str, object]:
    return {
        "frontier_id": "frontier_weighted",
        "candidates": [
            {
                "candidate_id": f"cand_{family_id}",
                "genotype": [{"gene_id": "parser.matcher", "state_id": family_id}],
                "family_id": family_id,
                "budget_weight": weight,
            }
            for family_id, weight in weights.items()
        ],
    }


def _ranked_for_family(candidate_id: str, family_id: str) -> RankedCandidate:
    return RankedCandidate(
        candidate_id=candidate_id,
        genotype=(),
        predicted_utility=0.9,
        uncertainty=0.1,
        valid_probability=1.0,
        acquisition_score=0.9,
        family_id=family_id,
    )


@covers("M4-006")
def test_frontier_payload_rejects_negative_budget_weight_r7_06() -> None:
    """R7-06: a negative candidate budget_weight used to flow straight into
    budget_allocations — emitting a negative allocation, an allocation set
    summing to 0 instead of 1, or (all-negative) an inverted priority order.
    The schema's ``minimum: 0`` refuses it at intake."""
    for weights in (
        {"famA": -1.0, "famB": 2.0},
        {"famA": -1.0, "famB": 1.0},
        {"famA": -2.0, "famB": -1.0},
    ):
        with pytest.raises(ValidationFailure, match="minimum of 0"):
            parse_frontier_payload(_weighted_frontier_payload(weights))


@covers("M4-006")
def test_frontier_payload_rejects_all_zero_budget_weights_r7_06() -> None:
    """R7-06: budget weights that are all explicitly zero leave normalization
    undefined (allocations would sum to 0, not 1); intake refuses the payload
    naming each family and its total."""
    with pytest.raises(
        ValidationFailure, match=r"must not all be zero.*famA=0\.0, famB=0\.0"
    ):
        parse_frontier_payload(_weighted_frontier_payload({"famA": 0.0, "famB": 0.0}))


@covers("M4-006")
def test_summarize_frontier_rejects_negative_weight_naming_family_r7_06() -> None:
    """R7-06 defense in depth: a document built without the schema-validated
    parser still cannot push a negative weight through summarization — the
    consumption point raises a ValidationFailure naming the family and
    value."""
    document = FrontierDocument(
        candidates=(
            FrontierCandidate(
                candidate_id="cand_neg",
                genotype=(),
                family_id="famX",
                budget_weight=-1.5,
            ),
        )
    )
    with pytest.raises(
        ValidationFailure, match=r"nonnegative; got -1\.5 for family 'famX'"
    ):
        summarize_frontier(
            document,
            ranked_candidates=[_ranked_for_family("cand_neg", "famX")],
            queries=(),
        )


@covers("M4-006")
def test_summarize_frontier_rejects_zero_total_ranked_budget_r7_06() -> None:
    """R7-06: when every ranked family carries an explicit zero budget the
    total is zero and normalization is undefined; summarization refuses
    instead of emitting allocations that sum to 0."""
    document = parse_frontier_payload(
        _weighted_frontier_payload({"famA": 0.0, "famB": 2.0})
    )
    with pytest.raises(ValidationFailure, match=r"total zero across ranked families"):
        summarize_frontier(
            document,
            ranked_candidates=[_ranked_for_family("cand_famA", "famA")],
            queries=(),
        )


@covers("M4-006")
def test_frontier_valid_weight_mixes_normalize_to_one_r7_06() -> None:
    """Valid mixes keep working: an explicit zero weight yields a zero
    allocation (never the silent ``or 1.0`` coercion to the default), and
    allocations always sum to 1."""
    document = parse_frontier_payload(
        _weighted_frontier_payload({"famA": 0.0, "famB": 2.0})
    )
    summary = summarize_frontier(
        document,
        ranked_candidates=[
            _ranked_for_family("cand_famA", "famA"),
            _ranked_for_family("cand_famB", "famB"),
        ],
        queries=(),
    )
    assert summary.budget_allocations == {"famA": 0.0, "famB": 1.0}

    document = parse_frontier_payload(
        _weighted_frontier_payload({"famA": 1.0, "famB": 3.0})
    )
    summary = summarize_frontier(
        document,
        ranked_candidates=[
            _ranked_for_family("cand_famA", "famA"),
            _ranked_for_family("cand_famB", "famB"),
        ],
        queries=(),
    )
    assert summary.budget_allocations == {"famA": 0.25, "famB": 0.75}
    assert sum(summary.budget_allocations.values()) == 1.0


# Computed with the pre-R6-01 tree-digest algorithm over the exact tree built
# in the frozen-vector test below. Symlink-free trees must keep emitting this
# byte-identical digest forever: existing locked eval contracts over
# symlink-free surfaces must never drift because the digest algorithm learned
# about symlinks.
_R6_01_FROZEN_SYMLINK_FREE_TREE_DIGEST = (
    "sha256:9bdbab61808b91d69f9e32c97ad88c4f540ce860e33f8afd481dfc67894202a7"
)


def _benchmark_only_config(benchmark_root: Path) -> ValidAdapterConfig:
    return ValidAdapterConfig(
        kind="fixture",
        mode="fixture",
        session_root=".autoclanker",
        metadata={"benchmark_root": str(benchmark_root)},
    )


def test_r6_01_symlink_free_tree_digest_frozen_vector(tmp_path: Path) -> None:
    """R6-01 compatibility guard: the symlink-aware digest emits the exact
    historical entry stream for symlink-free trees, so this vector — computed
    with the pre-fix algorithm — must hold byte-for-byte."""
    tree = tmp_path / "tree"
    (tree / "sub").mkdir(parents=True)
    (tree / "a.txt").write_text("alpha\n", encoding="utf-8")
    (tree / "sub" / "b.txt").write_text("bravo\n", encoding="utf-8")
    (tree / "__pycache__").mkdir()
    (tree / "__pycache__" / "skip.txt").write_text("ignored\n", encoding="utf-8")

    snapshot = capture_eval_contract(_benchmark_only_config(tree), kind="fixture")
    assert snapshot.benchmark_tree_digest == _R6_01_FROZEN_SYMLINK_FREE_TREE_DIGEST


def test_r6_01_dir_symlink_tamper_and_retarget_drift_locked_contract(
    tmp_path: Path,
) -> None:
    """R6-01: files reached through a nested directory symlink used to be
    invisible to the tree digest (``rglob`` never descends into dir symlinks
    and the ``is_dir()`` skip discarded the link itself), while the copytree
    execution snapshot materialized exactly that content. Both tampering the
    file behind the link and retargeting the link — even to a same-content
    tree — must now drift the locked contract."""
    bench = tmp_path / "bench"
    (bench / "cases").mkdir(parents=True)
    (bench / "cases" / "real.txt").write_text("real\n", encoding="utf-8")
    dataset_a = tmp_path / "dataset_a"
    dataset_a.mkdir()
    (dataset_a / "dataset.txt").write_text("AAA\n", encoding="utf-8")
    dataset_b = tmp_path / "dataset_b"
    dataset_b.mkdir()
    # Same content as dataset_a: retargeting alone must still drift.
    (dataset_b / "dataset.txt").write_text("AAA\n", encoding="utf-8")
    link = bench / "cases" / "data"
    link.symlink_to(dataset_a, target_is_directory=True)

    config = _benchmark_only_config(bench)
    locked = capture_eval_contract(config, kind="fixture")

    # Tampering the file behind the link drifts the digest.
    (dataset_a / "dataset.txt").write_text("TAMPERED\n", encoding="utf-8")
    tampered = capture_eval_contract(config, kind="fixture")
    assert "benchmark_tree_digest" in compare_eval_contracts(locked, tampered)

    # Restoring the content restores the locked contract exactly.
    (dataset_a / "dataset.txt").write_text("AAA\n", encoding="utf-8")
    restored = capture_eval_contract(config, kind="fixture")
    assert compare_eval_contracts(locked, restored) == ()

    # Retargeting the link to a byte-identical tree still drifts: the link's
    # readlink target is part of the contract.
    link.unlink()
    link.symlink_to(dataset_b, target_is_directory=True)
    retargeted = capture_eval_contract(config, kind="fixture")
    assert "benchmark_tree_digest" in compare_eval_contracts(locked, retargeted)


def test_r6_01_dir_symlink_cycle_terminates_deterministically(
    tmp_path: Path,
) -> None:
    """R6-01: recursing into resolved dir-symlink targets must not loop when a
    link points back at an ancestor; the capture terminates and stays
    deterministic."""
    bench = tmp_path / "bench"
    (bench / "inner").mkdir(parents=True)
    (bench / "inner" / "leaf.txt").write_text("leaf\n", encoding="utf-8")
    (bench / "inner" / "loop").symlink_to(bench, target_is_directory=True)

    config = _benchmark_only_config(bench)
    first = capture_eval_contract(config, kind="fixture")
    second = capture_eval_contract(config, kind="fixture")
    assert first.benchmark_tree_digest == second.benchmark_tree_digest


# Computed with the R7-01 empty-dir-aware algorithm over the exact tree built
# in the frozen-vector test below (the R6-01 symlink-free tree plus one empty
# directory and one directory whose only child the copy-ignore filter drops).
# Trees containing empty-materialized directories must keep emitting this
# byte-identical digest forever.
_R7_01_FROZEN_EMPTY_DIR_TREE_DIGEST = (
    "sha256:2b3ed69e9ce6dc961f342d3c8a51c6bb6421075ffd1e8b624bb1078bccb06be1"
)


def test_r7_01_empty_dir_tree_digest_frozen_vector(tmp_path: Path) -> None:
    """R7-01 compatibility guard: a directory the copy-mode snapshot
    materializes as empty contributes a pinned marker entry, and the
    resulting digest — computed once at fix time — must hold byte-for-byte.
    The tree extends the R6-01 frozen tree with one truly empty directory
    and one directory whose only child is dropped by the copy-ignore
    filter (both materialize as empty directories in the execution copy)."""
    tree = tmp_path / "tree"
    (tree / "sub").mkdir(parents=True)
    (tree / "a.txt").write_text("alpha\n", encoding="utf-8")
    (tree / "sub" / "b.txt").write_text("bravo\n", encoding="utf-8")
    (tree / "__pycache__").mkdir()
    (tree / "__pycache__" / "skip.txt").write_text("ignored\n", encoding="utf-8")
    (tree / "required-empty").mkdir()
    (tree / "holder" / "__pycache__").mkdir(parents=True)
    (tree / "holder" / "__pycache__" / "skip.txt").write_text(
        "ignored\n", encoding="utf-8"
    )

    snapshot = capture_eval_contract(_benchmark_only_config(tree), kind="fixture")
    assert snapshot.benchmark_tree_digest == _R7_01_FROZEN_EMPTY_DIR_TREE_DIGEST


def test_r7_01_empty_dir_add_and_remove_drift_locked_contract(
    tmp_path: Path,
) -> None:
    """R7-01: the historical ``is_dir()`` skip made empty directories
    invisible to the tree digest while the copytree execution snapshot
    materialized them — a benchmark could gain (or lose) a directory that
    candidate code observes, with the locked contract still reporting
    ``locked``. Adding an empty directory must drift the digest, removing
    it must restore the locked contract exactly, and a directory whose
    only children the copy-ignore filter drops digests identically to a
    truly empty one (both materialize the same execution-copy layout)."""
    bench = tmp_path / "bench"
    bench.mkdir()
    (bench / "task.txt").write_text("payload-v1\n", encoding="utf-8")

    config = _benchmark_only_config(bench)
    locked = capture_eval_contract(config, kind="fixture")

    # Adding an empty directory drifts the locked contract.
    sentinel = bench / "required-empty-sentinel"
    sentinel.mkdir()
    with_empty = capture_eval_contract(config, kind="fixture")
    assert "benchmark_tree_digest" in compare_eval_contracts(locked, with_empty)
    assert drift_status_for_contracts(locked, with_empty) == "drifted"

    # A directory holding only copy-ignored children materializes as the
    # same empty directory in the execution copy — identical digest.
    (sentinel / "__pycache__").mkdir()
    (sentinel / "__pycache__" / "skip.txt").write_text("ignored\n", encoding="utf-8")
    with_ignored_only = capture_eval_contract(config, kind="fixture")
    assert with_ignored_only.benchmark_tree_digest == with_empty.benchmark_tree_digest

    # A surviving file inside flips the directory to non-empty: the marker
    # disappears and the file's own entry pins the content instead.
    (sentinel / "now-a-file.txt").write_text("x\n", encoding="utf-8")
    with_file = capture_eval_contract(config, kind="fixture")
    assert with_file.benchmark_tree_digest != with_empty.benchmark_tree_digest

    # Removing the directory restores the locked contract exactly.
    (sentinel / "now-a-file.txt").unlink()
    (sentinel / "__pycache__" / "skip.txt").unlink()
    (sentinel / "__pycache__").rmdir()
    sentinel.rmdir()
    restored = capture_eval_contract(config, kind="fixture")
    assert compare_eval_contracts(locked, restored) == ()
    assert drift_status_for_contracts(locked, restored) == "locked"


# Computed with the R8-04 exec-aware algorithm over the exact tree built in the
# frozen-vector test below (the R6-01 symlink-free files plus one executable
# file carrying an ``:exec`` marker). Trees containing executable files must
# keep emitting this byte-identical digest forever.
_R8_04_FROZEN_EXEC_TREE_DIGEST = (
    "sha256:eb7c65f7296a256c8a8ef142e33e40851c64a69ce06d1c895545eddd4330be56"
)


def test_r8_04_exec_bit_tree_digest_frozen_vector(tmp_path: Path) -> None:
    """R8-04 compatibility guard: an executable regular file contributes an
    ``:exec`` marker on its entry, and the resulting digest — computed once at
    fix time — must hold byte-for-byte. Modes are set explicitly so the vector
    is independent of the host umask."""
    tree = tmp_path / "tree"
    (tree / "sub").mkdir(parents=True)
    (tree / "a.txt").write_text("alpha\n", encoding="utf-8")
    os.chmod(tree / "a.txt", 0o644)
    (tree / "sub" / "b.txt").write_text("bravo\n", encoding="utf-8")
    os.chmod(tree / "sub" / "b.txt", 0o644)
    (tree / "run.sh").write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    os.chmod(tree / "run.sh", 0o755)

    snapshot = capture_eval_contract(_benchmark_only_config(tree), kind="fixture")
    assert snapshot.benchmark_tree_digest == _R8_04_FROZEN_EXEC_TREE_DIGEST


def test_r8_04_exec_bit_flip_drifts_locked_tree_contract(tmp_path: Path) -> None:
    """R8-04: the historical entry stream digested only a file's bytes, so
    ``chmod +x`` on a benchmark script left the locked contract reporting
    ``locked`` while the copy-mode snapshot — ``copy2`` preserves the mode —
    materialized an executable candidate code could now run. Setting any exec
    bit must drift the digest, clearing it must restore the locked contract
    exactly, and byte-identical non-executable files keep the historical
    entry stream."""
    bench = tmp_path / "bench"
    bench.mkdir()
    script = bench / "run.sh"
    script.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    os.chmod(script, 0o644)

    config = _benchmark_only_config(bench)
    locked = capture_eval_contract(config, kind="fixture")

    # Flipping on an exec bit — content byte-identical — drifts the contract.
    os.chmod(script, 0o755)
    executable = capture_eval_contract(config, kind="fixture")
    assert "benchmark_tree_digest" in compare_eval_contracts(locked, executable)
    assert drift_status_for_contracts(locked, executable) == "drifted"

    # A single owner-exec bit (0o744) is enough — any of the 0o111 bits marks
    # the file executable.
    os.chmod(script, 0o744)
    owner_exec = capture_eval_contract(config, kind="fixture")
    assert owner_exec.benchmark_tree_digest == executable.benchmark_tree_digest

    # Clearing every exec bit restores the locked contract exactly.
    os.chmod(script, 0o644)
    restored = capture_eval_contract(config, kind="fixture")
    assert compare_eval_contracts(locked, restored) == ()
    assert drift_status_for_contracts(locked, restored) == "locked"


def test_r8_04_exec_bit_flip_drifts_standalone_eval_harness(tmp_path: Path) -> None:
    """R8-04: the ``_path_digest`` single-file branch (a standalone
    ``eval_harness_path``, digested with no logical prefix) was equally blind
    to the exec bit. Flipping it must drift the harness digest, clearing it
    must restore the locked contract."""
    harness = tmp_path / "harness.py"
    harness.write_text("print('run')\n", encoding="utf-8")
    os.chmod(harness, 0o644)
    config = ValidAdapterConfig(
        kind="fixture",
        mode="fixture",
        session_root=".autoclanker",
        metadata={"eval_harness_path": str(harness)},
    )
    locked = capture_eval_contract(config, kind="fixture")

    os.chmod(harness, 0o755)
    executable = capture_eval_contract(config, kind="fixture")
    assert "eval_harness_digest" in compare_eval_contracts(locked, executable)
    assert drift_status_for_contracts(locked, executable) == "drifted"

    os.chmod(harness, 0o644)
    restored = capture_eval_contract(config, kind="fixture")
    assert compare_eval_contracts(locked, restored) == ()


def test_r8_04_symlink_to_executable_file_exec_marked(tmp_path: Path) -> None:
    """R8-04: a symlink whose file target is executable follows the symlink to
    the target's mode (``os.stat`` follows links, matching ``copy2`` in the
    execution snapshot), so flipping the exec bit on the target behind the
    link must drift the locked contract."""
    bench = tmp_path / "bench"
    bench.mkdir()
    target = tmp_path / "tool.sh"
    target.write_text("#!/bin/sh\necho tool\n", encoding="utf-8")
    os.chmod(target, 0o644)
    (bench / "tool").symlink_to(target)

    config = _benchmark_only_config(bench)
    locked = capture_eval_contract(config, kind="fixture")

    os.chmod(target, 0o755)
    executable = capture_eval_contract(config, kind="fixture")
    assert "benchmark_tree_digest" in compare_eval_contracts(locked, executable)

    os.chmod(target, 0o644)
    restored = capture_eval_contract(config, kind="fixture")
    assert compare_eval_contracts(locked, restored) == ()


def test_r6_02_run_eval_refuses_response_that_does_not_echo_request(
    tmp_path: Path,
) -> None:
    """R6-02: the run path used to stamp the request-derived run_id onto
    whatever the adapter returned, persisting observations whose stored
    identity fields (era, candidate, seed, replication, genotype) could not
    recompute their own run_id — the exact shape ingest-eval refuses under
    SPEC invariant 4. A lying python_module delegate is now a recorded
    refusal naming every mismatched field, and nothing is appended."""
    adapter_config = tmp_path / "adapter.json"
    session_root = tmp_path / "sessions"
    _write_json(
        adapter_config,
        {
            "adapter": {
                "kind": "python_module",
                "mode": "installed_module",
                "session_root": ".autoclanker",
                "python_module": (
                    "tests.fixtures.python_module_lying_identity_adapter"
                ),
            }
        },
    )
    session_id = "lying_echo_demo"
    common_argv = [
        "--session-id",
        session_id,
        "--session-root",
        str(session_root),
        "--adapter-config",
        str(adapter_config),
    ]
    _run_cli(["session", "init", "--era-id", "era_contract_v1"] + common_argv)
    candidate_path = tmp_path / "candidate.json"
    _write_json(
        candidate_path,
        _candidate_payload(
            "cand_requested",
            [{"gene_id": "parser.matcher", "state_id": "matcher_basic"}],
        ),
    )

    exit_code, stderr = _run_cli_expect_failure(
        [
            "session",
            "run-eval",
            "--candidate-input",
            str(candidate_path),
            "--seed",
            "3",
            "--replication-index",
            "0",
        ]
        + common_argv
    )

    assert exit_code == EXIT_SESSION_ERROR
    assert "did not echo the requested run identity" in stderr
    for field_name in (
        "era_id",
        "candidate_id",
        "seed",
        "replication_index",
        "intended_genotype",
    ):
        assert field_name in stderr
    # The lied identities are named alongside the requested ones.
    assert "era-other" in stderr
    assert "cand-other" in stderr
    # Fail closed: no observation appended, no eval-run record written, so the
    # legitimate identity's dedup cell is never poisoned by the lie.
    observations_path = session_root / session_id / "observations.jsonl"
    assert not observations_path.exists() or not (
        observations_path.read_text(encoding="utf-8").strip()
    )
    eval_runs_dir = session_root / session_id / "eval_runs"
    assert not eval_runs_dir.exists() or not any(eval_runs_dir.iterdir())
