from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import time

from pathlib import Path
from typing import cast

import pytest

from autoclanker.bayes_layer.adapters import available_adapter_kinds, load_adapter
from autoclanker.bayes_layer.adapters.autoresearch import AutoresearchAdapter
from autoclanker.bayes_layer.adapters.cevolve import CevolveAdapter
from autoclanker.bayes_layer.adapters.fixture import FixtureAdapter
from autoclanker.bayes_layer.belief_io import (
    effective_metric_provenance,
    validate_adapter_config,
    validate_eval_result,
)
from autoclanker.bayes_layer.feature_encoder import objective_eligible
from autoclanker.bayes_layer.proc import kill_process_group, run_bounded_argv
from autoclanker.bayes_layer.session_store import FilesystemSessionStore
from autoclanker.bayes_layer.timeouts import (
    DEFAULT_GIT_TIMEOUT_SEC,
    DEFAULT_SUBPROCESS_TIMEOUT_SEC,
    GIT_TIMEOUT_ENV,
    SUBPROCESS_TIMEOUT_ENV,
    git_timeout_sec,
    subprocess_timeout_sec,
)
from autoclanker.bayes_layer.types import (
    AdapterFailure,
    AdapterKind,
    AdapterTimeout,
    EvalExecutionContext,
    GeneStateRef,
    JsonValue,
    ValidAdapterConfig,
    ValidationFailure,
)
from autoclanker.cli import EXIT_ADAPTER_ERROR, main as autoclanker_main
from clankerprof.cli import main as clankerprof_main
from goalloop.cli import main as goalloop_main
from goalloop.model import LoopPaths, contract_digest, load_charter
from tests.compliance import covers
from tests.fixtures.pprof_builder import PprofFixtureBuilder


def _fixture_config() -> ValidAdapterConfig:
    return ValidAdapterConfig(
        kind="fixture",
        mode="fixture",
        session_root=".autoclanker",
    )


@covers("M4-001")
def test_fixture_adapter_probe_and_evaluate() -> None:
    adapter = FixtureAdapter(_fixture_config())
    probe = adapter.probe()
    registry = adapter.build_registry()
    genotype = registry.default_genotype()
    evaluation = adapter.evaluate_candidate(
        era_id="era_001",
        candidate_id="cand_fixture",
        genotype=genotype,
        seed=7,
    )
    commit_result = adapter.commit_candidate("cand_fixture")

    assert probe.available is True
    assert probe.kind == "fixture"
    assert "registry_genes" in (probe.metadata or {})
    assert evaluation.patch_hash.startswith("sha256:")
    assert evaluation.realized_genotype == genotype
    assert commit_result["applied"] is False


@covers("M5-001")
def test_autoresearch_adapter_falls_back_when_missing_path_allowed() -> None:
    adapter = AutoresearchAdapter(
        ValidAdapterConfig(
            kind="autoresearch",
            mode="auto",
            session_root=".autoclanker",
            repo_path=str(Path(".local") / "missing-autoresearch"),
            allow_missing=True,
        )
    )
    registry = adapter.build_registry()
    evaluation = adapter.evaluate_candidate(
        era_id="era_001",
        candidate_id="cand_autoresearch",
        genotype=registry.default_genotype(),
    )
    probe = adapter.probe()
    metadata = probe.metadata

    assert probe.available is True
    assert metadata is not None
    assert metadata["execution_mode"] == "fixture_fallback"
    assert evaluation.candidate_id == "cand_autoresearch"


@covers("M5-001", "M5-002")
def test_mid_session_fixture_fallback_is_stamped() -> None:
    """A fixture-fallback evaluation must never masquerade as real metrics."""

    for adapter_cls, kind, missing_dir in (
        (AutoresearchAdapter, "autoresearch", "missing-autoresearch"),
        (CevolveAdapter, "cevolve", "missing-cevolve"),
    ):
        adapter = adapter_cls(
            ValidAdapterConfig(
                kind=cast(AdapterKind, kind),
                mode="auto",
                session_root=".autoclanker",
                repo_path=str(Path(".local") / missing_dir),
                allow_missing=True,
            )
        )
        evaluation = adapter.evaluate_candidate(
            era_id="era_001",
            candidate_id=f"cand_{kind}_fallback",
            genotype=adapter.build_registry().default_genotype(),
        )

        assert evaluation.metric_provenance == "fixture"
        assert evaluation.raw_metrics["execution_mode"] == "fixture_fallback"
        assert evaluation.raw_metrics["adapter_kind"] == kind
        assert effective_metric_provenance(evaluation) == "fixture"


@covers("M4-001")
def test_fixture_adapter_stamps_fixture_provenance() -> None:
    adapter = FixtureAdapter(_fixture_config())
    evaluation = adapter.evaluate_candidate(
        era_id="era_001",
        candidate_id="cand_fixture_provenance",
        genotype=adapter.build_registry().default_genotype(),
    )

    assert evaluation.metric_provenance == "fixture"
    # The honest-fixture raw_metrics surface stays untouched: no fallback
    # marker is present on a first-class fixture evaluation.
    assert "execution_mode" not in evaluation.raw_metrics


@covers("M5-002")
def test_cevolve_adapter_reports_missing_path_when_required() -> None:
    adapter = CevolveAdapter(
        ValidAdapterConfig(
            kind="cevolve",
            mode="auto",
            session_root=".autoclanker",
            repo_path=str(Path(".local") / "missing-cevolve"),
            allow_missing=False,
        )
    )

    probe = adapter.probe()

    assert probe.available is False
    with pytest.raises(AdapterFailure):
        adapter.build_registry()


@covers("M4-002")
def test_generic_python_module_adapter_probe_and_execute() -> None:
    adapter = load_adapter(
        ValidAdapterConfig(
            kind="python_module",
            mode="installed_module",
            session_root=".autoclanker",
            python_module="tests.fixtures.python_module_adapter",
        )
    )

    probe = adapter.probe()
    registry = adapter.build_registry()
    materialized = adapter.materialize_candidate(registry.default_genotype())
    evaluation = adapter.evaluate_candidate(
        era_id="era_001",
        candidate_id="cand_python_module",
        genotype=registry.default_genotype(),
    )

    assert probe.available is True
    assert probe.metadata is not None
    assert probe.metadata["execution_mode"] == "installed_module"
    assert materialized["execution_mode"] == "installed_module"
    assert evaluation.raw_metrics["execution_mode"] == "installed_module"


@covers("M4-002", "M11-005")
def test_module_contract_adapter_preserves_delegate_provenance_and_run_id() -> None:
    """Wrapping a python_module delegate must not launder heuristic metrics
    into the objective posterior: the delegate's explicit metric_provenance
    marker and content-derived run_id survive the adapter's raw_metrics
    stamping (a field-by-field rebuild once silently reset both to None,
    which effective_metric_provenance resolved to \"real\")."""
    from tests.fixtures.python_module_provenance_adapter import HEURISTIC_RUN_ID

    adapter = load_adapter(
        ValidAdapterConfig(
            kind="python_module",
            mode="installed_module",
            session_root=".autoclanker",
            python_module="tests.fixtures.python_module_provenance_adapter",
        )
    )
    evaluation = adapter.evaluate_candidate(
        era_id="era_001",
        candidate_id="cand_provenance_wrap",
        genotype=adapter.build_registry().default_genotype(),
    )

    # The adapter's own stamps still land...
    assert evaluation.raw_metrics["adapter_kind"] == "python_module"
    assert evaluation.raw_metrics["execution_mode"] == "installed_module"
    # ...while the delegate's honesty markers survive the wrap.
    assert evaluation.status == "valid"
    assert evaluation.metric_provenance == "heuristic"
    assert evaluation.run_id == HEURISTIC_RUN_ID
    assert effective_metric_provenance(evaluation) == "heuristic"
    assert objective_eligible(evaluation) is False


@covers("M5-001")
def test_autoresearch_local_repo_probe_and_execute_contract_shim() -> None:
    adapter = AutoresearchAdapter(
        ValidAdapterConfig(
            kind="autoresearch",
            mode="auto",
            session_root=".autoclanker",
            repo_path=str(Path("tests/fixtures/autoresearch_repo")),
        )
    )
    probe = adapter.probe()
    materialized = adapter.materialize_candidate(
        adapter.build_registry().default_genotype()
    )
    commit_result = adapter.commit_candidate("cand_autoresearch")

    assert probe.available is True
    assert probe.metadata is not None
    assert probe.metadata["execution_mode"] == "local_repo_path"
    assert materialized["adapter_kind"] == "autoresearch"
    assert materialized["execution_mode"] == "local_repo_path"
    assert commit_result["adapter_kind"] == "autoresearch"


@covers("M5-002")
def test_cevolve_local_repo_probe_and_execute_contract_shim() -> None:
    adapter = CevolveAdapter(
        ValidAdapterConfig(
            kind="cevolve",
            mode="auto",
            session_root=".autoclanker",
            repo_path=str(Path("tests/fixtures/cevolve_repo")),
        )
    )
    probe = adapter.probe()
    materialized = adapter.materialize_candidate(
        adapter.build_registry().default_genotype()
    )
    commit_result = adapter.commit_candidate("cand_cevolve")

    assert probe.available is True
    assert probe.metadata is not None
    assert probe.metadata["execution_mode"] == "local_repo_path"
    assert materialized["adapter_kind"] == "cevolve"
    assert materialized["execution_mode"] == "local_repo_path"
    assert commit_result["adapter_kind"] == "cevolve"


@covers("M5-001")
def test_autoresearch_auto_module_probe_and_execute_contract_shim() -> None:
    adapter = AutoresearchAdapter(
        ValidAdapterConfig(
            kind="autoresearch",
            mode="auto",
            session_root=".autoclanker",
            python_module="tests.fixtures.python_module_adapter",
        )
    )

    probe = adapter.probe()
    materialized = adapter.materialize_candidate(
        adapter.build_registry().default_genotype()
    )
    evaluation = adapter.evaluate_candidate(
        era_id="era_001",
        candidate_id="cand_autoresearch_auto_module",
        genotype=adapter.build_registry().default_genotype(),
    )

    assert probe.available is True
    assert probe.metadata is not None
    assert probe.metadata["execution_mode"] == "installed_module"
    assert materialized["execution_mode"] == "installed_module"
    assert evaluation.raw_metrics["execution_mode"] == "installed_module"


@covers("M5-002")
def test_cevolve_auto_subprocess_probe_and_execute_contract_shim() -> None:
    adapter = CevolveAdapter(
        ValidAdapterConfig(
            kind="cevolve",
            mode="auto",
            session_root=".autoclanker",
            command=(
                sys.executable,
                "-m",
                "tests.fixtures.subprocess_adapter",
            ),
        )
    )

    probe = adapter.probe()
    materialized = adapter.materialize_candidate(
        adapter.build_registry().default_genotype()
    )
    evaluation = adapter.evaluate_candidate(
        era_id="era_001",
        candidate_id="cand_cevolve_auto_subprocess",
        genotype=adapter.build_registry().default_genotype(),
    )

    assert probe.available is True
    assert probe.metadata is not None
    assert probe.metadata["execution_mode"] == "subprocess_cli"
    assert materialized["execution_mode"] == "subprocess_cli"
    assert evaluation.raw_metrics["execution_mode"] == "subprocess_cli"


@covers("M4-003")
def test_generic_subprocess_adapter_probe_and_execute() -> None:
    adapter = load_adapter(
        ValidAdapterConfig(
            kind="subprocess",
            mode="subprocess_cli",
            session_root=".autoclanker",
            command=(
                sys.executable,
                "-m",
                "tests.fixtures.subprocess_adapter",
            ),
        )
    )
    probe = adapter.probe()
    registry = adapter.build_registry()
    materialized = adapter.materialize_candidate(registry.default_genotype())
    evaluation = adapter.evaluate_candidate(
        era_id="era_001",
        candidate_id="cand_subprocess",
        genotype=registry.default_genotype(),
    )

    assert probe.available is True
    assert probe.metadata is not None
    assert probe.metadata["execution_mode"] == "subprocess_cli"
    assert materialized["execution_mode"] == "subprocess_cli"
    assert evaluation.raw_metrics["execution_mode"] == "subprocess_cli"


@covers("M4-007")
def test_first_party_adapters_capture_eval_contracts_and_execution_context() -> None:
    for adapter in (
        AutoresearchAdapter(
            ValidAdapterConfig(
                kind="autoresearch",
                mode="auto",
                session_root=".autoclanker",
                repo_path=str(Path("tests/fixtures/autoresearch_repo")),
            )
        ),
        CevolveAdapter(
            ValidAdapterConfig(
                kind="cevolve",
                mode="auto",
                session_root=".autoclanker",
                repo_path=str(Path("tests/fixtures/cevolve_repo")),
            )
        ),
    ):
        contract = adapter.capture_eval_contract()
        execution_context = EvalExecutionContext(
            session_id="session_contract_demo",
            era_id="era_contract_v1",
            contract=contract,
            isolation_mode="copy",
            workspace_root="/tmp/autoclanker-isolated-workspace",
            seed=11,
            replication_index=2,
        )
        evaluation = adapter.evaluate_candidate(
            era_id="era_contract_v1",
            candidate_id=f"cand_{adapter.kind}_context",
            genotype=adapter.build_registry().default_genotype(),
            seed=11,
            replication_index=2,
            execution_context=execution_context,
        )

        assert contract.contract_digest.startswith("sha256:")
        assert evaluation.eval_contract is not None
        assert evaluation.execution_metadata is not None
        assert evaluation.eval_contract.contract_digest == contract.contract_digest
        assert evaluation.execution_metadata.contract_digest == contract.contract_digest
        assert (
            evaluation.execution_metadata.workspace_root
            == execution_context.workspace_root
        )
        assert evaluation.execution_metadata.isolation_mode == "copy"


def _goalloop_genes() -> dict[str, object]:
    return {
        "tuning.chunk": {
            "states": ["chunk_small", "chunk_large"],
            "default_state": "chunk_small",
        }
    }


def _goalloop_loop_config(
    root: Path, *, allow_missing_metrics: bool = False
) -> ValidAdapterConfig:
    metadata: dict[str, JsonValue] = {"genes": cast(JsonValue, _goalloop_genes())}
    if allow_missing_metrics:
        metadata["allow_missing_metrics"] = True
    return ValidAdapterConfig(
        kind="goalloop",
        mode="local_repo_path",
        session_root=".autoclanker",
        repo_path=str(root),
        metadata=metadata,
    )


def _scaffold_goalloop_loop(
    root: Path,
    *,
    gates: list[str] | None = None,
    gate_timeout_sec: int | None = None,
) -> None:
    argv = ["init", "--name", "adapter-demo", "--root", str(root)]
    for gate in gates or [
        "echo CHUNK=$GOALLOOP_GENE_TUNING_CHUNK",
        'printf \'GOALLOOP_METRICS={"delta_perf": 0.25, "custom_count": 3}\n\'',
        'test "$GOALLOOP_GENE_TUNING_CHUNK" = "chunk_large"',
    ]:
        argv.extend(["--gate", gate])
    if gate_timeout_sec is not None:
        argv.extend(["--gate-timeout-sec", str(gate_timeout_sec)])
    assert goalloop_main(argv) == 0


# A schema-valid designated compare-evidence payload (the shape
# `clankerprof compare --emit-eval-evidence` emits, minus the row detail).
_COMPARE_EVIDENCE: dict[str, object] = {
    "after_total_ns": 80,
    "before_total_ns": 100,
    "has_regression": False,
    "projection": "slices",
    "rows": [],
    "schema_version": "clankerprof.compare.v2",
}


def _evidence_gate(evidence: dict[str, object]) -> str:
    """A charter gate that prints the given GOALLOOP_EVIDENCE object."""
    rendered = json.dumps(evidence, sort_keys=True)
    return f"printf 'GOALLOOP_EVIDENCE={rendered}\\n'"


@covers("M4-008")
def test_goalloop_adapter_runs_gates_with_genotype_environment(
    tmp_path: Path,
) -> None:
    _scaffold_goalloop_loop(tmp_path)
    adapter = load_adapter(_goalloop_loop_config(tmp_path))
    probe = adapter.probe()
    assert probe.available is True
    probe_metadata = dict(probe.metadata or {})
    assert probe_metadata["contract_locked"] is True
    assert probe_metadata["contract_drifted"] is False
    assert probe_metadata["gates"] == 3

    registry = adapter.build_registry()
    assert registry.known_gene_ids() == ("tuning.chunk",)

    genotype = (GeneStateRef(gene_id="tuning.chunk", state_id="chunk_large"),)
    materialized = adapter.materialize_candidate(genotype)
    assert materialized["environment"] == {"GOALLOOP_GENE_TUNING_CHUNK": "chunk_large"}

    result = adapter.evaluate_candidate(
        era_id="era_001",
        candidate_id="cand_goalloop",
        genotype=genotype,
        seed=3,
    )
    assert result.status == "valid"
    assert result.delta_perf == 0.25
    assert result.utility == 0.25
    assert result.raw_metrics["custom_count"] == 3
    assert result.raw_metrics["gates_passed"] == 3
    assert result.raw_metrics["metrics_reported"] is True
    assert result.metric_provenance == "real"
    assert result.raw_metrics["goalloop_contract_locked"] is True
    assert result.patch_hash.startswith("sha256:")
    assert result.eval_contract is not None
    assert result.execution_metadata is not None
    assert (
        result.execution_metadata.contract_digest
        == result.eval_contract.contract_digest
    )
    assert (result.evidence_metadata or {})["goalloop_loop_name"] == "adapter-demo"

    commit_result = adapter.commit_candidate("cand_goalloop")
    assert commit_result["applied"] is False


@covers("M4-008")
def test_goalloop_adapter_maps_gate_failures_and_refuses_contract_drift(
    tmp_path: Path,
) -> None:
    _scaffold_goalloop_loop(tmp_path)
    adapter = load_adapter(_goalloop_loop_config(tmp_path))
    registry = adapter.build_registry()

    failed = adapter.evaluate_candidate(
        era_id="era_001",
        candidate_id="cand_default",
        genotype=registry.default_genotype(),
    )
    assert failed.status == "runtime_fail"
    assert failed.failure_metadata is not None
    assert failed.failure_metadata["reason"] == "gate_failed"
    assert failed.raw_metrics["gates_passed"] == 2
    assert failed.delta_perf == 0.25

    charter_path = tmp_path / "goalloop.charter.md"
    charter_path.write_text(
        charter_path.read_text(encoding="utf-8").replace(
            "echo CHUNK", "echo DRIFTED_CHUNK"
        ),
        encoding="utf-8",
    )
    drifted_probe = load_adapter(_goalloop_loop_config(tmp_path)).probe()
    assert dict(drifted_probe.metadata or {})["contract_drifted"] is True
    with pytest.raises(AdapterFailure, match="drifted"):
        adapter.evaluate_candidate(
            era_id="era_001",
            candidate_id="cand_drift",
            genotype=registry.default_genotype(),
        )


@covers("M4-008")
def test_goalloop_adapter_refuses_pinned_file_drift(tmp_path: Path) -> None:
    """A drifted pinned referent is refused before any gate runs, mirroring
    the loop's own goal-time named-drift block."""
    _scaffold_goalloop_loop(tmp_path)
    script = tmp_path / "probe.sh"
    script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    assert (
        goalloop_main(["lock", "--pin-files", "probe.sh", "--root", str(tmp_path)]) == 0
    )
    adapter = load_adapter(_goalloop_loop_config(tmp_path))
    registry = adapter.build_registry()

    script.write_text("#!/bin/sh\n# gutted\nexit 0\n", encoding="utf-8")
    with pytest.raises(AdapterFailure, match="probe.sh"):
        adapter.evaluate_candidate(
            era_id="era_001",
            candidate_id="cand_pin_drift",
            genotype=registry.default_genotype(),
        )


_DUPLICATE_CHUNK_GENOTYPE = (
    GeneStateRef(gene_id="tuning.chunk", state_id="chunk_small"),
    GeneStateRef(gene_id="tuning.chunk", state_id="chunk_large"),
)


@covers("M11-009", "M4-008")
def test_goalloop_adapter_refuses_duplicate_gene_states_r5_03(
    tmp_path: Path,
) -> None:
    """R5-03 adapter boundary: a genotype with two states of one gene used to
    materialize as a single GOALLOOP_GENE_TUNING_CHUNK variable (one state
    silently dropped) while the recorded genotype listed both states. Both
    materialize and evaluate now refuse it before any environment is built,
    so no gate ever runs a collapsed genotype."""
    _scaffold_goalloop_loop(tmp_path)
    adapter = load_adapter(_goalloop_loop_config(tmp_path))

    with pytest.raises(AdapterFailure, match="conflicting states.*tuning.chunk"):
        adapter.materialize_candidate(_DUPLICATE_CHUNK_GENOTYPE)
    with pytest.raises(AdapterFailure, match="conflicting states.*tuning.chunk"):
        adapter.evaluate_candidate(
            era_id="era_001",
            candidate_id="cand_dup_gene",
            genotype=_DUPLICATE_CHUNK_GENOTYPE,
            seed=1,
        )
    # A single state per gene still materializes to exactly one variable.
    materialized = adapter.materialize_candidate(
        (GeneStateRef(gene_id="tuning.chunk", state_id="chunk_large"),)
    )
    assert materialized["environment"] == {"GOALLOOP_GENE_TUNING_CHUNK": "chunk_large"}


@covers("M11-009")
def test_fixture_adapter_refuses_duplicate_gene_states_r5_03() -> None:
    """The fixture adapter used to score both states of one gene as active
    (an outcome no real executor can realize); it now fails closed like the
    other adapter boundaries."""
    adapter = FixtureAdapter(_fixture_config())
    conflicted = (
        GeneStateRef(gene_id="io.chunk", state_id="chunk_default"),
        GeneStateRef(gene_id="io.chunk", state_id="chunk_large"),
    )
    with pytest.raises(AdapterFailure, match="conflicting states.*io.chunk"):
        adapter.materialize_candidate(conflicted)
    with pytest.raises(AdapterFailure, match="conflicting states.*io.chunk"):
        adapter.evaluate_candidate(
            era_id="era_001",
            candidate_id="cand_dup_fixture",
            genotype=conflicted,
        )


@covers("M11-009")
def test_subprocess_adapter_refuses_duplicate_gene_states_r5_03() -> None:
    """The genotype is refused before it ever crosses the JSON pipe: the
    configured command is bogus, so reaching the subprocess at all would
    fail with a different error than the guard's."""
    adapter = load_adapter(
        ValidAdapterConfig(
            kind="subprocess",
            mode="subprocess_cli",
            session_root=".autoclanker",
            command=("/nonexistent-adapter-command",),
        )
    )
    with pytest.raises(AdapterFailure, match="conflicting states.*tuning.chunk"):
        adapter.materialize_candidate(_DUPLICATE_CHUNK_GENOTYPE)
    with pytest.raises(AdapterFailure, match="conflicting states.*tuning.chunk"):
        adapter.evaluate_candidate(
            era_id="era_001",
            candidate_id="cand_dup_subprocess",
            genotype=_DUPLICATE_CHUNK_GENOTYPE,
        )


@covers("M11-009")
def test_validate_eval_result_rejects_duplicate_gene_states_r5_03() -> None:
    """Observation intake is a genotype boundary too: an eval result whose
    intended or realized genotype carries two states of one gene is refused
    at validation, so a conflicted genotype can never enter observations.jsonl
    and later poison fit-time aggregation."""
    payload: dict[str, object] = {
        "era_id": "era_001",
        "candidate_id": "cand_dup_result",
        "intended_genotype": [
            {"gene_id": "tuning.chunk", "state_id": "chunk_small"},
            {"gene_id": "tuning.chunk", "state_id": "chunk_large"},
        ],
        "realized_genotype": [{"gene_id": "tuning.chunk", "state_id": "chunk_small"}],
        "patch_hash": "sha256:dup",
        "status": "valid",
        "seed": 0,
        "runtime_sec": 1.0,
        "peak_vram_mb": 0.0,
        "raw_metrics": {},
        "delta_perf": 0.1,
        "utility": 0.1,
        "replication_index": 0,
    }
    with pytest.raises(ValidationFailure, match="intended_genotype.*conflicting"):
        validate_eval_result(payload)

    realized_conflict = {
        **payload,
        "intended_genotype": [{"gene_id": "tuning.chunk", "state_id": "chunk_small"}],
        "realized_genotype": [
            {"gene_id": "tuning.chunk", "state_id": "chunk_small"},
            {"gene_id": "tuning.chunk", "state_id": "chunk_large"},
        ],
    }
    with pytest.raises(ValidationFailure, match="realized_genotype.*conflicting"):
        validate_eval_result(realized_conflict)


@covers("M4-008")
def test_goalloop_adapter_flags_absent_metrics_as_failure(tmp_path: Path) -> None:
    """Gates that pass without printing metrics are a recorded failure.

    The inverse of the CL-08a probe: a passing gate that never prints
    GOALLOOP_METRICS must never masquerade as an honestly measured 0.0.
    """
    _scaffold_goalloop_loop(tmp_path, gates=["echo hello"])
    adapter = load_adapter(_goalloop_loop_config(tmp_path))
    result = adapter.evaluate_candidate(
        era_id="era_001",
        candidate_id="cand_absent_metrics",
        genotype=adapter.build_registry().default_genotype(),
    )
    assert result.status == "runtime_fail"
    assert result.failure_metadata is not None
    assert result.failure_metadata["reason"] == "metrics_absent"
    assert result.failure_metadata["detail"] == (
        "gates passed but no GOALLOOP_METRICS line was printed"
    )
    assert result.metric_provenance == "absent"
    assert result.raw_metrics["metrics_reported"] is False
    assert result.raw_metrics["gates_passed"] == 1
    assert result.delta_perf == 0.0
    assert result.utility == 0.0
    assert result.peak_vram_mb == 0.0


@covers("M4-008")
def test_goalloop_adapter_allow_missing_metrics_optout(tmp_path: Path) -> None:
    """Binary-gate loops can opt out; the run stays honest about provenance."""
    _scaffold_goalloop_loop(tmp_path, gates=["echo hello"])
    adapter = load_adapter(_goalloop_loop_config(tmp_path, allow_missing_metrics=True))
    result = adapter.evaluate_candidate(
        era_id="era_001",
        candidate_id="cand_binary_gates",
        genotype=adapter.build_registry().default_genotype(),
    )
    assert result.status == "valid"
    assert result.failure_metadata is None
    assert result.metric_provenance == "absent"
    assert result.raw_metrics["metrics_reported"] is False
    assert result.delta_perf == 0.0
    assert result.utility == 0.0


@covers("M4-008")
def test_goalloop_adapter_rejects_multiple_metrics_lines(tmp_path: Path) -> None:
    """Two metrics lines fail closed instead of silent last-line-wins."""
    _scaffold_goalloop_loop(
        tmp_path,
        gates=[
            "printf 'GOALLOOP_METRICS={\"delta_perf\": 0.1}\n'",
            "printf 'GOALLOOP_METRICS={\"delta_perf\": 0.9}\n'",
        ],
    )
    adapter = load_adapter(_goalloop_loop_config(tmp_path))
    with pytest.raises(AdapterFailure, match="multiple GOALLOOP_METRICS lines"):
        adapter.evaluate_candidate(
            era_id="era_001",
            candidate_id="cand_two_lines",
            genotype=adapter.build_registry().default_genotype(),
        )


@covers("M4-007", "M4-008")
def test_goalloop_adapter_runs_gates_in_isolated_workspace(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The full run-eval flow keeps gate side effects out of the live loop.

    The inverse of the CL-09a probe: the marker a gate touches must land in
    the session's isolated workspace copy, and the stored observation must
    truthfully record that temp path rather than stamping isolation over an
    in-place run.
    """
    loop_root = tmp_path / "loop"
    _scaffold_goalloop_loop(
        loop_root,
        gates=[
            "touch RAN_HERE.marker",
            "printf 'GOALLOOP_METRICS={\"delta_perf\": 0.5}\n'",
        ],
    )
    session_root = tmp_path / "sessions"
    adapter_config_path = tmp_path / "adapter.json"
    adapter_config_path.write_text(
        json.dumps(
            {
                "adapter": {
                    "kind": "goalloop",
                    "mode": "local_repo_path",
                    "repo_path": str(loop_root),
                    "session_root": str(session_root),
                    "metadata": {"genes": _goalloop_genes()},
                }
            }
        ),
        encoding="utf-8",
    )
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(
        json.dumps(
            {
                "candidate_id": "cand_isolated",
                "genotype": [{"gene_id": "tuning.chunk", "state_id": "chunk_large"}],
            }
        ),
        encoding="utf-8",
    )
    assert (
        autoclanker_main(
            [
                "session",
                "init",
                "--session-id",
                "session_isolated",
                "--era-id",
                "era_isolated_v1",
                "--adapter-config",
                str(adapter_config_path),
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        autoclanker_main(
            [
                "session",
                "run-eval",
                "--session-id",
                "session_isolated",
                "--candidate-input",
                str(candidate_path),
                "--adapter-config",
                str(adapter_config_path),
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    result = cast(dict[str, object], payload["result"])
    execution_metadata = cast(dict[str, object], result["execution_metadata"])
    assert not (loop_root / "RAN_HERE.marker").exists()
    assert result["status"] == "valid"
    assert execution_metadata["isolation_mode"] == "copy"
    workspace_root = cast(str, execution_metadata["workspace_root"])
    assert workspace_root != str(loop_root)
    assert "autoclanker-copy-" in workspace_root


@covers("M4-008")
def test_goalloop_adapter_records_isolation_none_without_context(
    tmp_path: Path,
) -> None:
    """Direct library calls record isolation_mode 'none', never a fake copy."""
    _scaffold_goalloop_loop(tmp_path)
    adapter = load_adapter(_goalloop_loop_config(tmp_path))
    result = adapter.evaluate_candidate(
        era_id="era_001",
        candidate_id="cand_no_context",
        genotype=(GeneStateRef(gene_id="tuning.chunk", state_id="chunk_large"),),
    )
    assert result.status == "valid"
    assert result.execution_metadata is not None
    assert result.execution_metadata.isolation_mode == "none"
    assert result.execution_metadata.workspace_root == str(tmp_path)


@covers("M4-008")
def test_goalloop_adapter_maps_gate_timeout_to_timeout_status(
    tmp_path: Path,
) -> None:
    _scaffold_goalloop_loop(
        tmp_path,
        gates=[
            'printf \'GOALLOOP_METRICS={"delta_perf": 0.9, "custom_count": 3}\n\'',
            "sleep 5",
        ],
        gate_timeout_sec=1,
    )
    adapter = load_adapter(_goalloop_loop_config(tmp_path))
    result = adapter.evaluate_candidate(
        era_id="era_001",
        candidate_id="cand_timeout",
        genotype=adapter.build_registry().default_genotype(),
    )
    assert result.status == "timeout"
    assert result.failure_metadata is not None
    assert result.failure_metadata["reason"] == "gate_timeout"
    assert result.failure_metadata["gate"] == "sleep 5"
    assert result.failure_metadata["timeout_sec"] == 1.0
    assert "output_tail" in result.failure_metadata
    # Partial stdout from the timed-out run is untrusted: the metrics line
    # the first gate printed is deliberately not parsed.
    assert result.delta_perf == 0.0
    assert result.utility == 0.0
    assert "custom_count" not in result.raw_metrics
    assert result.raw_metrics["gates_passed"] == 1
    assert result.raw_metrics["gates_total"] == 2
    assert result.runtime_sec > 0.5


def _assert_process_dies(pid: int, *, deadline_sec: float = 5.0) -> None:
    """Poll until ``pid`` is gone (reparenting/reaping may lag the kill)."""
    deadline = time.monotonic() + deadline_sec
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    os.kill(pid, signal.SIGKILL)  # never leak the probe child on failure
    pytest.fail(f"descendant process {pid} survived the gate timeout")


@covers("M4-008")
def test_goalloop_adapter_gate_timeout_kills_descendant_processes(
    tmp_path: Path,
) -> None:
    """A timed-out gate cannot leak descendants into the workspace.

    Regression: killing only the shell left backgrounded children running
    (and mutating files) after the timeout was recorded; the shared runner
    kills the gate's whole process group.
    """
    pid_path = tmp_path / "descendant.pid"
    descendant = f"{shlex.quote(sys.executable)} -c " + shlex.quote(
        "import os, pathlib, time\n"
        f"pathlib.Path({str(pid_path)!r}).write_text(str(os.getpid()), "
        "encoding='utf-8')\n"
        "time.sleep(60)\n"
    )
    _scaffold_goalloop_loop(
        tmp_path, gates=[f"{descendant} & wait"], gate_timeout_sec=1
    )
    adapter = load_adapter(_goalloop_loop_config(tmp_path))
    result = adapter.evaluate_candidate(
        era_id="era_001",
        candidate_id="cand_timeout_tree",
        genotype=adapter.build_registry().default_genotype(),
    )
    assert result.status == "timeout"
    assert result.failure_metadata is not None
    assert result.failure_metadata["reason"] == "gate_timeout"
    _assert_process_dies(int(pid_path.read_text(encoding="utf-8")))


@covers("M4-008")
def test_goalloop_adapter_enforces_config_and_metrics_contracts(
    tmp_path: Path,
) -> None:
    assert "goalloop" in available_adapter_kinds()

    with pytest.raises(ValidationFailure, match="local_repo_path"):
        validate_adapter_config(
            {
                "adapter": {
                    "kind": "goalloop",
                    "mode": "subprocess_cli",
                    "command": ["true"],
                }
            }
        )

    with pytest.raises(AdapterFailure, match="repo_path"):
        load_adapter(
            ValidAdapterConfig(
                kind="goalloop",
                mode="local_repo_path",
                session_root=".autoclanker",
            )
        )

    _scaffold_goalloop_loop(tmp_path)
    bare = ValidAdapterConfig(
        kind="goalloop",
        mode="local_repo_path",
        session_root=".autoclanker",
        repo_path=str(tmp_path),
    )
    with pytest.raises(AdapterFailure, match="metadata.genes"):
        load_adapter(bare).build_registry()

    missing_probe = load_adapter(_goalloop_loop_config(tmp_path / "nowhere")).probe()
    assert missing_probe.available is False

    bad_json_root = tmp_path / "bad-json"
    _scaffold_goalloop_loop(bad_json_root, gates=["echo GOALLOOP_METRICS=notjson"])
    bad_json_adapter = load_adapter(_goalloop_loop_config(bad_json_root))
    with pytest.raises(AdapterFailure, match="Malformed GOALLOOP_METRICS"):
        bad_json_adapter.evaluate_candidate(
            era_id="era_001",
            candidate_id="cand_bad_json",
            genotype=bad_json_adapter.build_registry().default_genotype(),
        )

    bad_type_root = tmp_path / "bad-type"
    _scaffold_goalloop_loop(
        bad_type_root,
        gates=['printf \'GOALLOOP_METRICS={"delta_perf": "high"}\n\''],
    )
    bad_type_adapter = load_adapter(_goalloop_loop_config(bad_type_root))
    with pytest.raises(AdapterFailure, match="must be a number"):
        bad_type_adapter.evaluate_candidate(
            era_id="era_001",
            candidate_id="cand_bad_type",
            genotype=bad_type_adapter.build_registry().default_genotype(),
        )


@covers("M4-008")
def test_goalloop_adapter_output_joining_env_collisions_and_nonfinite_metrics(
    tmp_path: Path,
) -> None:
    # A gate that omits its trailing newline must not merge its metrics line
    # into the next gate's output.
    no_newline_root = tmp_path / "no-newline"
    _scaffold_goalloop_loop(
        no_newline_root,
        gates=[
            "printf 'GOALLOOP_METRICS={\"delta_perf\": 0.5}'",
            "echo trailing-gate",
        ],
    )
    adapter = load_adapter(_goalloop_loop_config(no_newline_root))
    result = adapter.evaluate_candidate(
        era_id="era_001",
        candidate_id="cand_join",
        genotype=adapter.build_registry().default_genotype(),
    )
    assert result.status == "valid"
    assert result.delta_perf == 0.5

    # Distinct gene ids that mangle to the same env var are rejected.
    collision = ValidAdapterConfig(
        kind="goalloop",
        mode="local_repo_path",
        session_root=".autoclanker",
        repo_path=str(no_newline_root),
        metadata={
            "genes": cast(
                JsonValue,
                {
                    "tuning.chunk": {
                        "states": ["a", "b"],
                        "default_state": "a",
                    },
                    "tuning_chunk": {
                        "states": ["a", "b"],
                        "default_state": "a",
                    },
                },
            )
        },
    )
    with pytest.raises(AdapterFailure, match="distinct name"):
        load_adapter(collision).build_registry()

    # Non-finite metric values are a hard error, never a valid result: the
    # non-RFC tokens NaN/Infinity are refused at parse time — for reserved
    # and nested free-form keys alike — before any observation exists.
    nan_root = tmp_path / "nan"
    _scaffold_goalloop_loop(
        nan_root,
        gates=["printf 'GOALLOOP_METRICS={\"delta_perf\": NaN}\n'"],
    )
    nan_adapter = load_adapter(_goalloop_loop_config(nan_root))
    with pytest.raises(AdapterFailure, match="non-RFC-JSON token NaN"):
        nan_adapter.evaluate_candidate(
            era_id="era_001",
            candidate_id="cand_nan",
            genotype=nan_adapter.build_registry().default_genotype(),
        )

    # A NaN/Infinity buried in a non-reserved nested container used to slip
    # past the reserved-key finiteness checks; the parse hook refuses it.
    nested_root = tmp_path / "nested-nan"
    _scaffold_goalloop_loop(
        nested_root,
        gates=['printf \'GOALLOOP_METRICS={"utility": 1.0, "custom": [Infinity]}\n\''],
    )
    nested_adapter = load_adapter(_goalloop_loop_config(nested_root))
    with pytest.raises(AdapterFailure, match="non-RFC-JSON token Infinity"):
        nested_adapter.evaluate_candidate(
            era_id="era_001",
            candidate_id="cand_nested_nan",
            genotype=nested_adapter.build_registry().default_genotype(),
        )

    # The evidence conduit gets the same parse-time refusal.
    evidence_root = tmp_path / "nan-evidence"
    _scaffold_goalloop_loop(
        evidence_root,
        gates=[
            "printf 'GOALLOOP_METRICS={\"delta_perf\": 0.5}\n'",
            'printf \'GOALLOOP_EVIDENCE={"note": {"score": -Infinity}}\n\'',
        ],
    )
    evidence_adapter = load_adapter(_goalloop_loop_config(evidence_root))
    with pytest.raises(
        AdapterFailure, match="GOALLOOP_EVIDENCE .* non-RFC-JSON token -Infinity"
    ):
        evidence_adapter.evaluate_candidate(
            era_id="era_001",
            candidate_id="cand_nan_evidence",
            genotype=evidence_adapter.build_registry().default_genotype(),
        )


@covers("M4-009")
def test_goalloop_adapter_preserves_gate_evidence_and_metrics_provenance(
    tmp_path: Path,
) -> None:
    """Gate-emitted GOALLOOP_EVIDENCE lands intact in evidence_metadata next
    to the adapter's reserved provenance keys, every observation records
    whether any GOALLOOP_METRICS line was reported, and the evidence conduit
    fails closed on impersonation, malformed JSON, non-objects, and
    duplicate lines."""
    metrics_gate = "printf 'GOALLOOP_METRICS={\"delta_perf\": 0.25}\n'"
    both_root = tmp_path / "both-lines"
    _scaffold_goalloop_loop(
        both_root,
        gates=[
            metrics_gate,
            _evidence_gate({"clankerprof_compare": dict(_COMPARE_EVIDENCE)}),
        ],
    )
    adapter = load_adapter(_goalloop_loop_config(both_root))
    result = adapter.evaluate_candidate(
        era_id="era_001",
        candidate_id="cand_evidence",
        genotype=adapter.build_registry().default_genotype(),
    )
    assert result.status == "valid"
    evidence = dict(result.evidence_metadata or {})
    assert evidence["clankerprof_compare"] == _COMPARE_EVIDENCE
    assert evidence["goalloop_loop_name"] == "adapter-demo"
    assert (
        evidence["goalloop_contract_digest"]
        == result.raw_metrics["goalloop_contract_digest"]
    )
    assert result.raw_metrics["metrics_reported"] is True
    assert result.metric_provenance == "real"

    # A run whose gates never print GOALLOOP_METRICS still records
    # metrics_reported False while carrying the evidence.
    evidence_only_root = tmp_path / "evidence-only"
    _scaffold_goalloop_loop(
        evidence_only_root,
        gates=[_evidence_gate({"clankerprof_compare": dict(_COMPARE_EVIDENCE)})],
    )
    evidence_only_adapter = load_adapter(
        _goalloop_loop_config(evidence_only_root, allow_missing_metrics=True)
    )
    evidence_only = evidence_only_adapter.evaluate_candidate(
        era_id="era_001",
        candidate_id="cand_evidence_only",
        genotype=evidence_only_adapter.build_registry().default_genotype(),
    )
    assert evidence_only.status == "valid"
    assert evidence_only.raw_metrics["metrics_reported"] is False
    assert evidence_only.metric_provenance == "absent"
    assert (
        dict(evidence_only.evidence_metadata or {})["clankerprof_compare"]
        == _COMPARE_EVIDENCE
    )

    # A gate cannot impersonate charter provenance.
    impersonation_root = tmp_path / "impersonation"
    _scaffold_goalloop_loop(
        impersonation_root,
        gates=[
            metrics_gate,
            _evidence_gate({"goalloop_contract_digest": "sha256:forged"}),
        ],
    )
    impersonating = load_adapter(_goalloop_loop_config(impersonation_root))
    with pytest.raises(AdapterFailure, match="reserved provenance keys"):
        impersonating.evaluate_candidate(
            era_id="era_001",
            candidate_id="cand_impersonation",
            genotype=impersonating.build_registry().default_genotype(),
        )

    malformed_root = tmp_path / "malformed-evidence"
    _scaffold_goalloop_loop(
        malformed_root, gates=[metrics_gate, "echo GOALLOOP_EVIDENCE=notjson"]
    )
    malformed = load_adapter(_goalloop_loop_config(malformed_root))
    with pytest.raises(AdapterFailure, match="Malformed GOALLOOP_EVIDENCE"):
        malformed.evaluate_candidate(
            era_id="era_001",
            candidate_id="cand_malformed_evidence",
            genotype=malformed.build_registry().default_genotype(),
        )

    non_object_root = tmp_path / "non-object-evidence"
    _scaffold_goalloop_loop(
        non_object_root,
        gates=[metrics_gate, "printf 'GOALLOOP_EVIDENCE=[1, 2]\\n'"],
    )
    non_object = load_adapter(_goalloop_loop_config(non_object_root))
    with pytest.raises(AdapterFailure, match="JSON object of evidence"):
        non_object.evaluate_candidate(
            era_id="era_001",
            candidate_id="cand_non_object_evidence",
            genotype=non_object.build_registry().default_genotype(),
        )

    two_lines_root = tmp_path / "two-evidence-lines"
    _scaffold_goalloop_loop(
        two_lines_root,
        gates=[
            metrics_gate,
            _evidence_gate({"first": 1}),
            _evidence_gate({"second": 2}),
        ],
    )
    two_lines = load_adapter(_goalloop_loop_config(two_lines_root))
    with pytest.raises(AdapterFailure, match="multiple GOALLOOP_EVIDENCE lines"):
        two_lines.evaluate_candidate(
            era_id="era_001",
            candidate_id="cand_two_evidence_lines",
            genotype=two_lines.build_registry().default_genotype(),
        )


@covers("M4-009")
def test_goalloop_adapter_rejects_schema_invalid_designated_evidence(
    tmp_path: Path,
) -> None:
    """Designated clankerprof_compare evidence is shape-validated at the
    adapter boundary, at parse time: a schema-invalid payload refuses the
    run as a recorded adapter failure instead of returning a \"valid\"
    observation that later reads would silently quarantine."""
    metrics_gate = "printf 'GOALLOOP_METRICS={\"delta_perf\": 0.25}\n'"
    invalid_root = tmp_path / "invalid-designated-evidence"
    _scaffold_goalloop_loop(
        invalid_root,
        gates=[
            metrics_gate,
            _evidence_gate(
                {
                    "clankerprof_compare": {
                        "schema_version": "clankerprof.compare.v1",
                    }
                }
            ),
        ],
    )
    adapter = load_adapter(_goalloop_loop_config(invalid_root))
    with pytest.raises(AdapterFailure, match="designated evidence key"):
        adapter.evaluate_candidate(
            era_id="era_001",
            candidate_id="cand_invalid_designated",
            genotype=adapter.build_registry().default_genotype(),
        )
    # The failure names the schema expectation so the gate author can fix it.
    with pytest.raises(AdapterFailure, match="clankerprof.compare.v2"):
        adapter.evaluate_candidate(
            era_id="era_001",
            candidate_id="cand_invalid_designated",
            genotype=adapter.build_registry().default_genotype(),
        )

    # Free-form evidence keys stay free-form: only designated keys carry a
    # validated shape.
    free_form_root = tmp_path / "free-form-evidence"
    _scaffold_goalloop_loop(
        free_form_root,
        gates=[metrics_gate, _evidence_gate({"notes": {"anything": True}})],
    )
    free_form = load_adapter(_goalloop_loop_config(free_form_root))
    result = free_form.evaluate_candidate(
        era_id="era_001",
        candidate_id="cand_free_form_evidence",
        genotype=free_form.build_registry().default_genotype(),
    )
    assert result.status == "valid"
    assert dict(result.evidence_metadata or {})["notes"] == {"anything": True}


@covers("M4-009")
def test_goalloop_gate_evidence_survives_run_eval_and_round_trips(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The hardened run-eval observation keeps gate evidence next to the
    loop's provenance, revalidates through `autoclanker eval validate`, and
    re-ingests cleanly (deduplicated by run_id) through the
    validate_eval_result path."""
    loop_root = tmp_path / "loop"
    _scaffold_goalloop_loop(
        loop_root,
        gates=[
            "printf 'GOALLOOP_METRICS={\"delta_perf\": 0.5}\n'",
            _evidence_gate({"clankerprof_compare": dict(_COMPARE_EVIDENCE)}),
        ],
    )
    session_root = tmp_path / "sessions"
    adapter_config_path = tmp_path / "adapter.json"
    adapter_config_path.write_text(
        json.dumps(
            {
                "adapter": {
                    "kind": "goalloop",
                    "mode": "local_repo_path",
                    "repo_path": str(loop_root),
                    "session_root": str(session_root),
                    "metadata": {"genes": _goalloop_genes()},
                }
            }
        ),
        encoding="utf-8",
    )
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(
        json.dumps(
            {
                "candidate_id": "cand_evidence_round_trip",
                "genotype": [{"gene_id": "tuning.chunk", "state_id": "chunk_large"}],
            }
        ),
        encoding="utf-8",
    )
    assert (
        autoclanker_main(
            [
                "session",
                "init",
                "--session-id",
                "session_evidence",
                "--era-id",
                "era_evidence_v1",
                "--adapter-config",
                str(adapter_config_path),
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        autoclanker_main(
            [
                "session",
                "run-eval",
                "--session-id",
                "session_evidence",
                "--candidate-input",
                str(candidate_path),
                "--adapter-config",
                str(adapter_config_path),
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    result = cast(dict[str, object], payload["result"])
    evidence = cast(dict[str, object], result["evidence_metadata"])
    raw_metrics = cast(dict[str, object], result["raw_metrics"])
    assert evidence["clankerprof_compare"] == _COMPARE_EVIDENCE
    assert evidence["goalloop_loop_name"] == "adapter-demo"
    assert (
        evidence["goalloop_contract_digest"] == raw_metrics["goalloop_contract_digest"]
    )
    assert raw_metrics["metrics_reported"] is True
    assert result["metric_provenance"] == "real"

    exported = tmp_path / "observation.json"
    exported.write_text(json.dumps(result), encoding="utf-8")
    assert autoclanker_main(["eval", "validate", "--input", str(exported)]) == 0
    revalidated = json.loads(capsys.readouterr().out)
    assert (
        cast(dict[str, object], revalidated["evidence_metadata"])["clankerprof_compare"]
        == _COMPARE_EVIDENCE
    )

    assert (
        autoclanker_main(
            [
                "session",
                "ingest-eval",
                "--session-id",
                "session_evidence",
                "--input",
                str(exported),
                "--adapter-config",
                str(adapter_config_path),
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    ingest_payload = json.loads(capsys.readouterr().out)
    assert ingest_payload["deduplicated"] is True
    assert ingest_payload["observation_count"] == 1


@covers("M4-008")
def test_goalloop_nan_metrics_refused_before_any_session_state_mutation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A gate emitting NaN inside a nested (non-reserved) metric key fails
    the run before any state exists: run-eval records the refusal,
    observations.jsonl never gains a non-RFC line, and session status still
    reports zero observations."""
    loop_root = tmp_path / "loop"
    _scaffold_goalloop_loop(
        loop_root,
        gates=['printf \'GOALLOOP_METRICS={"utility": 1.0, "custom": NaN}\n\''],
    )
    session_root = tmp_path / "sessions"
    adapter_config_path = tmp_path / "adapter.json"
    adapter_config_path.write_text(
        json.dumps(
            {
                "adapter": {
                    "kind": "goalloop",
                    "mode": "local_repo_path",
                    "repo_path": str(loop_root),
                    "session_root": str(session_root),
                    "metadata": {"genes": _goalloop_genes()},
                }
            }
        ),
        encoding="utf-8",
    )
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(
        json.dumps(
            {
                "candidate_id": "cand_nan_gate",
                "genotype": [{"gene_id": "tuning.chunk", "state_id": "chunk_small"}],
            }
        ),
        encoding="utf-8",
    )
    common = [
        "--session-id",
        "session_nan_gate",
        "--adapter-config",
        str(adapter_config_path),
        "--session-root",
        str(session_root),
    ]
    assert autoclanker_main(["session", "init", "--era-id", "era_nan_v1"] + common) == 0
    capsys.readouterr()

    exit_code = autoclanker_main(
        ["session", "run-eval", "--candidate-input", str(candidate_path)] + common
    )
    captured = capsys.readouterr()
    assert exit_code == EXIT_ADAPTER_ERROR
    assert "non-RFC-JSON token NaN" in captured.err

    observations_path = session_root / "session_nan_gate" / "observations.jsonl"
    assert not observations_path.exists()
    assert autoclanker_main(["session", "status"] + common) == 0
    status_payload = json.loads(capsys.readouterr().out)
    assert status_payload["observation_count"] == 0


@covers("M4-009")
def test_eval_result_designated_compare_evidence_shape_fails_closed() -> None:
    """Free-form evidence keys stay free-form; the designated
    clankerprof_compare key is shape-validated and fails closed."""
    payload: dict[str, object] = {
        "era_id": "era_001",
        "candidate_id": "cand_designated",
        "intended_genotype": [{"gene_id": "tuning.chunk", "state_id": "chunk_small"}],
        "realized_genotype": [{"gene_id": "tuning.chunk", "state_id": "chunk_small"}],
        "patch_hash": "sha256:abc",
        "status": "valid",
        "seed": 0,
        "runtime_sec": 1.0,
        "peak_vram_mb": 0.0,
        "raw_metrics": {},
        "delta_perf": 0.1,
        "utility": 0.1,
        "replication_index": 0,
        "evidence_metadata": {"clankerprof_compare": dict(_COMPARE_EVIDENCE)},
    }
    validated = validate_eval_result(payload)
    assert (validated.evidence_metadata or {})["clankerprof_compare"] == (
        _COMPARE_EVIDENCE
    )

    free_form = {
        **payload,
        "evidence_metadata": {"notes": {"anything": True}},
    }
    assert validate_eval_result(free_form).evidence_metadata == {
        "notes": {"anything": True}
    }

    missing_required = {
        **payload,
        "evidence_metadata": {
            "clankerprof_compare": {
                key: value
                for key, value in _COMPARE_EVIDENCE.items()
                if key != "has_regression"
            }
        },
    }
    with pytest.raises(ValidationFailure, match="has_regression"):
        validate_eval_result(missing_required)

    wrong_version = {
        **payload,
        "evidence_metadata": {
            "clankerprof_compare": {
                **_COMPARE_EVIDENCE,
                "schema_version": "clankerprof.compare.v1",
            }
        },
    }
    with pytest.raises(ValidationFailure, match="clankerprof.compare.v2"):
        validate_eval_result(wrong_version)


def test_session_run_eval_refuses_schema_invalid_adapter_result(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The session write path validates strictly before appending: an
    adapter-produced observation whose designated evidence fails the
    eval-result schema is a recorded validation failure (exit 2) and no
    observation line is written — never a \"valid\" append that the next
    read silently quarantines."""
    session_root = tmp_path / "sessions"
    session_id = "session_invalid_evidence"
    adapter_config_path = tmp_path / "adapter.json"
    adapter_config_path.write_text(
        json.dumps(
            {
                "adapter": {
                    "kind": "python_module",
                    "mode": "installed_module",
                    "session_root": str(session_root),
                    "python_module": (
                        "tests.fixtures.python_module_invalid_evidence_adapter"
                    ),
                }
            }
        ),
        encoding="utf-8",
    )
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(
        json.dumps(
            {
                "candidate_id": "cand_invalid_evidence",
                "genotype": [
                    {"gene_id": "parser.matcher", "state_id": "matcher_compiled"}
                ],
            }
        ),
        encoding="utf-8",
    )
    assert (
        autoclanker_main(
            [
                "session",
                "init",
                "--session-id",
                session_id,
                "--era-id",
                "era_001",
                "--adapter-config",
                str(adapter_config_path),
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        autoclanker_main(
            [
                "session",
                "run-eval",
                "--session-id",
                session_id,
                "--candidate-input",
                str(candidate_path),
                "--adapter-config",
                str(adapter_config_path),
                "--session-root",
                str(session_root),
            ]
        )
        == 2
    )
    captured = capsys.readouterr()
    assert "clankerprof" in captured.err
    observations_path = session_root / session_id / "observations.jsonl"
    assert (
        not observations_path.exists()
        or not observations_path.read_text(encoding="utf-8").strip()
    )


def _compare_profile_bytes(app_ns: int, runtime_ns: int) -> bytes:
    """A two-frame cpu/nanoseconds profile (app vs runtime cost)."""
    builder = PprofFixtureBuilder.create()
    app_parse = builder.function("app_parse", "/srv/app/parse.py")
    runtime_loop = builder.function("runtime_eval_loop", "/opt/runtime/eval_loop.c")
    builder.sample((builder.location(app_parse),), app_ns)
    builder.sample((builder.location(runtime_loop),), runtime_ns)
    return builder.encode(gzipped=True)


def _read_observations(session_root: Path, session_id: str) -> list[dict[str, object]]:
    lines = (
        (session_root / session_id / "observations.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    return [cast("dict[str, object]", json.loads(line)) for line in lines]


@covers("M4-010")
def test_profile_compare_evidence_flows_into_session_posterior(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Profile evidence flows through the whole socket with verifiable
    provenance at every hop: profile A/B -> slice reports -> a `clankerprof
    compare --emit-goalloop-metrics --emit-eval-evidence` charter gate -> the
    goalloop adapter -> an observation whose utility derives from
    GOALLOOP_METRICS and whose evidence_metadata carries the schema-validated
    clankerprof_compare envelope next to the loop's contract digest -> session
    next -> fit -> suggest. Uses the shipped example scenario's numbers: the
    fast variant is uniformly faster (10s -> 5s, delta_perf 0.5) while the
    slow variant is a genuine dual-axis regression (app time AND share up)."""
    # (1) Deterministic profiles and in-process slice reports.
    slices_config = tmp_path / "slices.yml"
    slices_config.write_text(
        "slices:\n"
        "  - name: app\n"
        "    paths:\n"
        "      - srv/app/**\n"
        "  - name: default\n"
        "    default: true\n",
        encoding="utf-8",
    )
    scenarios: tuple[tuple[str, int, int], ...] = (
        ("before", 5_000_000_000, 5_000_000_000),
        ("after_variant_fast", 3_000_000_000, 2_000_000_000),
        ("after_variant_slow", 9_000_000_000, 3_000_000_000),
    )
    for name, app_ns, runtime_ns in scenarios:
        profile_path = tmp_path / f"{name}.pb.gz"
        profile_path.write_bytes(_compare_profile_bytes(app_ns, runtime_ns))
        assert (
            clankerprof_main(
                [
                    "slices",
                    "--profile",
                    str(profile_path),
                    "--slices",
                    str(slices_config),
                    "--output",
                    str(tmp_path / f"{name}.json"),
                ]
            )
            == 0
        )

    # (2) A goal loop whose single charter gate compares against the report
    # selected by the candidate's genotype (locked from birth by init).
    loop_root = tmp_path / "loop"
    assert (
        goalloop_main(
            [
                "init",
                "--name",
                "profile-compare-demo",
                "--root",
                str(loop_root),
                "--gate",
                "sh gate.sh",
            ]
        )
        == 0
    )
    (loop_root / "gate.sh").write_text(
        "#!/bin/sh\n"
        f'exec "{sys.executable}" -m clankerprof.cli compare'
        f' --before "{tmp_path / "before.json"}"'
        f' --after "{tmp_path}/after_$GOALLOOP_GENE_TUNING_VARIANT.json"'
        " --emit-goalloop-metrics --emit-eval-evidence\n",
        encoding="utf-8",
    )
    loop_digest = contract_digest(load_charter(LoopPaths(root=loop_root)))

    # (3) + (4) goalloop adapter config and session init.
    session_root = tmp_path / "sessions"
    session_id = "session_profile_e2e"
    adapter_config_path = tmp_path / "adapter.json"
    adapter_config_path.write_text(
        json.dumps(
            {
                "adapter": {
                    "kind": "goalloop",
                    "mode": "local_repo_path",
                    "repo_path": str(loop_root),
                    "session_root": str(session_root),
                    "metadata": {
                        "genes": {
                            "tuning.variant": {
                                "states": ["variant_fast", "variant_slow"],
                                "default_state": "variant_fast",
                            }
                        }
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    assert (
        autoclanker_main(
            [
                "session",
                "init",
                "--session-id",
                session_id,
                "--era-id",
                "era_001",
                "--adapter-config",
                str(adapter_config_path),
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    capsys.readouterr()

    # (5) run-eval of the fast candidate: the compare gate passes (exit 0)
    # and the observation carries real, fully attributed provenance.
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(
        json.dumps(
            {
                "candidate_id": "cand-fast",
                "genotype": [{"gene_id": "tuning.variant", "state_id": "variant_fast"}],
            }
        ),
        encoding="utf-8",
    )
    assert (
        autoclanker_main(
            [
                "session",
                "run-eval",
                "--session-id",
                session_id,
                "--candidate-input",
                str(candidate_path),
                "--adapter-config",
                str(adapter_config_path),
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    capsys.readouterr()
    observations = _read_observations(session_root, session_id)
    assert len(observations) == 1
    fast_observation = observations[0]
    assert fast_observation["candidate_id"] == "cand-fast"
    assert fast_observation["status"] == "valid"
    # utility == delta_perf == (10e9 - 5e9) / 10e9 straight from the gate's
    # GOALLOOP_METRICS line.
    assert fast_observation["utility"] == 0.5
    assert fast_observation["delta_perf"] == 0.5
    assert fast_observation["metric_provenance"] == "real"
    raw_metrics = cast("dict[str, object]", fast_observation["raw_metrics"])
    assert raw_metrics["metrics_reported"] is True
    assert raw_metrics["delta_time_ns:app"] == -2_000_000_000
    evidence = cast("dict[str, object]", fast_observation["evidence_metadata"])
    compare_evidence = cast("dict[str, object]", evidence["clankerprof_compare"])
    assert compare_evidence["has_regression"] is False
    assert compare_evidence["schema_version"] == "clankerprof.compare.v2"
    # Two-digest provenance: the loop's charter contract digest rides the
    # evidence, and the eval contract matches the session's locked digest.
    assert evidence["goalloop_contract_digest"] == loop_digest
    store = FilesystemSessionStore(root=session_root)
    locked_contract = store.load_eval_contract(session_id)
    assert locked_contract is not None
    eval_contract = cast("dict[str, object]", fast_observation["eval_contract"])
    assert eval_contract["contract_digest"] == locked_contract.contract_digest

    # (6) session next over a two-candidate frontier: the unexplored slow
    # variant is selected, its compare gate finds a genuine dual-axis
    # regression and exits with the distinct code 5, and the appended
    # observation records the failure with a truthful NEGATIVE delta_perf.
    frontier_path = tmp_path / "frontier.json"
    frontier_path.write_text(
        json.dumps(
            {
                "candidates": [
                    {
                        "candidate_id": "cand-fast",
                        "genotype": [
                            {"gene_id": "tuning.variant", "state_id": "variant_fast"}
                        ],
                    },
                    {
                        "candidate_id": "cand-slow",
                        "genotype": [
                            {"gene_id": "tuning.variant", "state_id": "variant_slow"}
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    assert (
        autoclanker_main(
            [
                "session",
                "next",
                "--session-id",
                session_id,
                "--candidates-input",
                str(frontier_path),
                "--seed",
                "1",
                "--adapter-config",
                str(adapter_config_path),
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    next_payload = cast("dict[str, object]", json.loads(capsys.readouterr().out))
    assert next_payload["evaluated"] is True
    assert next_payload["observation_count"] == 2
    selected = cast("dict[str, object]", next_payload["selected_candidate"])
    ranked = cast("list[dict[str, object]]", next_payload["ranked_candidates"])
    assert selected["candidate_id"] == ranked[0]["candidate_id"]
    assert selected["candidate_id"] == "cand-slow"
    observations = _read_observations(session_root, session_id)
    assert len(observations) == 2
    slow_observation = observations[1]
    assert slow_observation["candidate_id"] == "cand-slow"
    assert slow_observation["status"] == "runtime_fail"
    failure_metadata = cast("dict[str, object]", slow_observation["failure_metadata"])
    assert failure_metadata["reason"] == "gate_failed"
    assert failure_metadata["exit_code"] == 5
    # (10e9 - 12e9) / 10e9: the crashed gate's stdout is still parsed, so
    # the recorded slowdown is truthful, not a fabricated zero.
    assert slow_observation["delta_perf"] == -0.2
    slow_evidence = cast("dict[str, object]", slow_observation["evidence_metadata"])
    assert (
        cast("dict[str, object]", slow_evidence["clankerprof_compare"])[
            "has_regression"
        ]
        is True
    )

    # (7) The observations feed the posterior: fit succeeds and suggest
    # still ranks the frontier.
    assert (
        autoclanker_main(
            [
                "session",
                "fit",
                "--session-id",
                session_id,
                "--adapter-config",
                str(adapter_config_path),
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (session_root / session_id / "posterior_summary.json").exists()
    assert (
        autoclanker_main(
            [
                "session",
                "suggest",
                "--session-id",
                session_id,
                "--candidates-input",
                str(frontier_path),
                "--adapter-config",
                str(adapter_config_path),
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    suggest_payload = cast("dict[str, object]", json.loads(capsys.readouterr().out))
    assert cast("list[object]", suggest_payload["ranked_candidates"])


def test_json_subprocess_adapter_maps_timeout_to_timeout_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(SUBPROCESS_TIMEOUT_ENV, "1")
    adapter = load_adapter(
        ValidAdapterConfig(
            kind="subprocess",
            mode="subprocess_cli",
            session_root=".autoclanker",
            command=(sys.executable, "-c", "import time; time.sleep(5)"),
        )
    )
    genotype = (GeneStateRef(gene_id="tuning.chunk", state_id="chunk_large"),)

    result = adapter.evaluate_candidate(
        era_id="era_timeout_001",
        candidate_id="cand_timeout",
        genotype=genotype,
        seed=3,
    )

    expected_basis = "|".join(sorted(ref.canonical_key for ref in genotype))
    assert result.status == "timeout"
    assert result.failure_metadata == {
        "reason": "subprocess_timeout",
        "timeout_sec": 1.0,
    }
    assert result.raw_metrics == {
        "adapter_kind": "subprocess",
        "metric_source": "none",
    }
    assert result.delta_perf == 0.0
    assert result.utility == 0.0
    assert result.peak_vram_mb == 0.0
    assert result.runtime_sec == 1.0
    assert result.patch_hash == (
        "sha256:" + hashlib.sha256(expected_basis.encode("utf-8")).hexdigest()
    )

    # Non-eval operations surface the timeout as a typed adapter failure
    # (exit-4 path) instead of synthesizing results.
    with pytest.raises(AdapterTimeout, match="timed out"):
        adapter.probe()


def _spawn_probe_argv(
    pid_path: Path, *, escape_session: bool = False
) -> tuple[str, ...]:
    """An argv command that spawns a grandchild, records its pid, then hangs."""
    grandchild = "import time; time.sleep(60)"
    if escape_session:
        grandchild = "import os, time; os.setsid(); time.sleep(60)"
    body = (
        "import subprocess, sys, time\n"
        f"child = subprocess.Popen([sys.executable, '-c', {grandchild!r}])\n"
        "with open(sys.argv[1], 'w', encoding='utf-8') as handle:\n"
        "    handle.write(str(child.pid))\n"
        "sys.stdout.write('spawned\\n')\n"
        "sys.stdout.flush()\n"
        "time.sleep(60)\n"
    )
    return (sys.executable, "-c", body, str(pid_path))


def test_json_subprocess_adapter_timeout_kills_descendant_processes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AdapterTimeout terminates the adapter command's whole process tree.

    Regression: ``subprocess.run(timeout=...)`` killed only the direct child
    on expiry, so a grandchild the command spawned kept running (and mutating
    state) after the timeout was reported; the shared bounded runner kills
    the command's whole process group.
    """
    pid_path = tmp_path / "descendant.pid"
    monkeypatch.setenv(SUBPROCESS_TIMEOUT_ENV, "1")
    adapter = load_adapter(
        ValidAdapterConfig(
            kind="subprocess",
            mode="subprocess_cli",
            session_root=".autoclanker",
            command=_spawn_probe_argv(pid_path),
        )
    )
    with pytest.raises(AdapterTimeout, match="timed out"):
        adapter.probe()
    _assert_process_dies(int(pid_path.read_text(encoding="utf-8")))


def test_run_bounded_argv_drain_stays_bounded_with_escaped_descendant(
    tmp_path: Path,
) -> None:
    """Even a descendant that setsid()s out of the command's process group
    (and so survives the group kill while holding the output pipes open)
    cannot turn the enforced timeout back into a hang: the post-kill drain
    is bounded and the partial output gathered before expiry is preserved
    on the raised TimeoutExpired."""
    pid_path = tmp_path / "escaped.pid"
    started = time.monotonic()
    try:
        with pytest.raises(subprocess.TimeoutExpired) as excinfo:
            run_bounded_argv(
                _spawn_probe_argv(pid_path, escape_session=True),
                timeout_sec=1.0,
                drain_timeout_sec=0.5,
            )
        elapsed = time.monotonic() - started
        assert elapsed < 10.0
        assert "spawned" in str(excinfo.value.output)
    finally:
        # The escaped probe deliberately survives the group kill; reap it.
        if pid_path.exists():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(pid_path.read_text(encoding="utf-8")), signal.SIGKILL)


def test_bayes_layer_kill_process_group_falls_back_when_group_is_gone() -> None:
    """killpg on an exited, reaped child (never a session leader) raises; the
    fallback child kill must be a harmless no-op, not an error."""
    with subprocess.Popen(
        [sys.executable, "-c", "pass"],
        stdout=subprocess.PIPE,
        text=True,
    ) as process:
        process.communicate(timeout=30)
    assert process.returncode == 0
    kill_process_group(process)  # must not raise
    assert process.returncode == 0


def test_timeout_env_knobs_fall_back_to_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(SUBPROCESS_TIMEOUT_ENV, raising=False)
    monkeypatch.delenv(GIT_TIMEOUT_ENV, raising=False)
    assert subprocess_timeout_sec() == DEFAULT_SUBPROCESS_TIMEOUT_SEC
    assert git_timeout_sec() == DEFAULT_GIT_TIMEOUT_SEC

    monkeypatch.setenv(SUBPROCESS_TIMEOUT_ENV, "not_a_number")
    monkeypatch.setenv(GIT_TIMEOUT_ENV, "-5")
    assert subprocess_timeout_sec() == DEFAULT_SUBPROCESS_TIMEOUT_SEC
    assert git_timeout_sec() == DEFAULT_GIT_TIMEOUT_SEC

    monkeypatch.setenv(SUBPROCESS_TIMEOUT_ENV, "")
    monkeypatch.setenv(GIT_TIMEOUT_ENV, "0")
    assert subprocess_timeout_sec() == DEFAULT_SUBPROCESS_TIMEOUT_SEC
    assert git_timeout_sec() == DEFAULT_GIT_TIMEOUT_SEC

    # Non-finite values parse as floats but would silently disable the bound:
    # a NaN or infinite deadline never fires, so they must fall back too.
    for non_finite in ("nan", "inf", "-inf", "+inf", "Infinity"):
        monkeypatch.setenv(SUBPROCESS_TIMEOUT_ENV, non_finite)
        monkeypatch.setenv(GIT_TIMEOUT_ENV, non_finite)
        assert subprocess_timeout_sec() == DEFAULT_SUBPROCESS_TIMEOUT_SEC
        assert git_timeout_sec() == DEFAULT_GIT_TIMEOUT_SEC

    monkeypatch.setenv(SUBPROCESS_TIMEOUT_ENV, "12.5")
    monkeypatch.setenv(GIT_TIMEOUT_ENV, "7.5")
    assert subprocess_timeout_sec() == 12.5
    assert git_timeout_sec() == 7.5
