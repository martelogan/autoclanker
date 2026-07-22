"""Adapter that treats a goal loop's charter gates as the eval surface.

A goal loop (see ``docs/GOALLOOP.md``) already carries autoclanker's core
invariant in file form: a locked, deterministic definition of green. This
adapter closes the circle — a Bayesian session can guide parameterized
iterations of a long-running effort by evaluating candidate genotypes against
the loop's own gates. Genotypes reach the gates as ``GOALLOOP_GENE_*``
environment variables; gates report measurements by printing exactly one
``GOALLOOP_METRICS={...}`` JSON line on stdout (stderr feeds only digests and
output tails, never metrics). A run whose gates all pass without printing the
line is recorded as a failure with ``metric_provenance: absent`` — never a
silently fabricated zero — unless the adapter config opts out with
``metadata.allow_missing_metrics: true`` (a digested contract choice).
Gates may additionally print at most one ``GOALLOOP_EVIDENCE={...}`` JSON
line (stdout only, same exactly-one fail-closed posture as metrics): its
object's keys are merged into the observation's ``evidence_metadata`` next
to the adapter's reserved provenance keys ``goalloop_loop_name`` and
``goalloop_contract_digest``, which the evidence may never override — a gate
cannot impersonate charter provenance.
Evaluation is refused outright when the loop's charter contract has drifted
from its lock, mirroring the session rule that eval results with a mismatched
contract are rejected. When the session pipeline provides an isolated
workspace, gates run inside it; otherwise the adapter runs in place and
records ``isolation_mode: none`` honestly.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import cast

from autoclanker.bayes_layer.adapters.protocols import (
    AdapterProbeResult,
    require_single_state_per_gene,
)
from autoclanker.bayes_layer.belief_io import validate_evidence_metadata_shape
from autoclanker.bayes_layer.eval_contract import capture_eval_contract
from autoclanker.bayes_layer.registry import GeneRegistry
from autoclanker.bayes_layer.timeouts import git_timeout_sec
from autoclanker.bayes_layer.types import (
    AdapterFailure,
    EvalContractSnapshot,
    EvalExecutionContext,
    EvalExecutionMetadata,
    EvalStatus,
    GeneStateRef,
    IsolationMode,
    JsonValue,
    ValidAdapterConfig,
    ValidationFailure,
    ValidEvalResult,
)
from goalloop.model import (
    Charter,
    LoopPaths,
    contract_digest,
    effective_gate_timeout_sec,
    load_charter,
    load_requirements,
    locked_contract_digest,
    pin_drift,
)
from goalloop.proc import run_bounded_shell

GOALLOOP_METRICS_PREFIX = "GOALLOOP_METRICS="
GOALLOOP_EVIDENCE_PREFIX = "GOALLOOP_EVIDENCE="
_RESERVED_METRIC_KEYS = ("delta_perf", "utility", "peak_vram_mb")
# Provenance the adapter stamps onto every observation's evidence_metadata;
# a gate's GOALLOOP_EVIDENCE object may never override these.
_RESERVED_EVIDENCE_KEYS = ("goalloop_loop_name", "goalloop_contract_digest")


def gene_environment_name(gene_id: str) -> str:
    cleaned = "".join(char if char.isalnum() else "_" for char in gene_id.upper())
    return f"GOALLOOP_GENE_{cleaned}"


def _sha256(text: str) -> str:
    return f"sha256:{hashlib.sha256(text.encode('utf-8')).hexdigest()}"


def _metric_float(metrics: Mapping[str, JsonValue], key: str, default: float) -> float:
    value = metrics.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AdapterFailure(
            f"GOALLOOP_METRICS field {key!r} must be a number, got {value!r}."
        )
    result = float(value)
    if not math.isfinite(result):
        raise AdapterFailure(
            f"GOALLOOP_METRICS field {key!r} must be finite, got {result!r}."
        )
    return result


def _reject_non_rfc_constant(label: str) -> Callable[[str], JsonValue]:
    """A ``json.loads`` ``parse_constant`` hook that fails closed.

    ``json.loads`` accepts the non-RFC tokens NaN/Infinity/-Infinity by
    default. A gate emitting one would otherwise flow into nested
    ``raw_metrics``/``evidence_metadata`` values and only fail once the
    observation is serialized — after session state exists. Refusing at
    parse time makes it an AdapterFailure before any observation exists.
    """

    def _reject(token: str) -> JsonValue:
        raise AdapterFailure(
            f"{label} from a gate contains the non-RFC-JSON token {token}; "
            "NaN and Infinity are refused before any observation is recorded."
        )

    return _reject


def _join_outputs(parts: Sequence[str]) -> str:
    joined: list[str] = []
    for part in parts:
        if not part:
            continue
        joined.append(part if part.endswith("\n") else part + "\n")
    return "".join(joined)


def _parse_metrics_line(stdout: str) -> tuple[dict[str, JsonValue], int]:
    """Parse the gates' metrics output as ``(payload, metrics_line_count)``.

    Exactly one ``GOALLOOP_METRICS=`` line is allowed across all gates:
    multiple lines are a hard adapter failure (fail-closed) rather than a
    silent last-line-wins that would discard earlier gates' measurements.
    """
    raw_lines: list[str] = []
    for line in stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith(GOALLOOP_METRICS_PREFIX):
            raw_lines.append(stripped[len(GOALLOOP_METRICS_PREFIX) :])
    if len(raw_lines) > 1:
        raise AdapterFailure(
            f"Gates printed multiple GOALLOOP_METRICS lines ({len(raw_lines)}); "
            "emit exactly one so no measurement is silently discarded."
        )
    if not raw_lines:
        return {}, 0
    raw = raw_lines[0]
    try:
        parsed = json.loads(
            raw, parse_constant=_reject_non_rfc_constant("GOALLOOP_METRICS")
        )
    except json.JSONDecodeError as exc:
        raise AdapterFailure(
            f"Malformed GOALLOOP_METRICS JSON from a gate: {raw!r}"
        ) from exc
    if not isinstance(parsed, dict):
        raise AdapterFailure(
            "GOALLOOP_METRICS output must be a JSON object of metrics."
        )
    payload = {
        str(key): cast(JsonValue, value)
        for key, value in cast(dict[str, object], parsed).items()
    }
    return payload, 1


def _parse_evidence_line(stdout: str) -> dict[str, JsonValue]:
    """Parse the gates' optional structured-evidence output.

    Mirrors ``_parse_metrics_line``: stdout-only scan, and at most one
    ``GOALLOOP_EVIDENCE=`` line is allowed across all gates — multiple lines
    are a hard adapter failure (fail-closed) rather than a silent
    last-line-wins that would discard earlier gates' evidence. Malformed
    JSON or a non-object payload also fails closed, and designated evidence
    keys (currently ``clankerprof_compare``) are shape-validated against
    ``schemas/eval_result.schema.json`` right here at parse time: a
    schema-invalid designated payload refuses the run outright instead of
    producing a "valid" observation that would only be quarantined on the
    next read.
    """
    raw_lines: list[str] = []
    for line in stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith(GOALLOOP_EVIDENCE_PREFIX):
            raw_lines.append(stripped[len(GOALLOOP_EVIDENCE_PREFIX) :])
    if len(raw_lines) > 1:
        raise AdapterFailure(
            f"Gates printed multiple GOALLOOP_EVIDENCE lines ({len(raw_lines)}); "
            "emit exactly one so no evidence is silently discarded."
        )
    if not raw_lines:
        return {}
    raw = raw_lines[0]
    try:
        parsed = json.loads(
            raw, parse_constant=_reject_non_rfc_constant("GOALLOOP_EVIDENCE")
        )
    except json.JSONDecodeError as exc:
        raise AdapterFailure(
            f"Malformed GOALLOOP_EVIDENCE JSON from a gate: {raw!r}"
        ) from exc
    if not isinstance(parsed, dict):
        raise AdapterFailure(
            "GOALLOOP_EVIDENCE output must be a JSON object of evidence."
        )
    evidence = {
        str(key): cast(JsonValue, value)
        for key, value in cast(dict[str, object], parsed).items()
    }
    try:
        validate_evidence_metadata_shape(evidence)
    except ValidationFailure as exc:
        raise AdapterFailure(
            "GOALLOOP_EVIDENCE from a gate carried a designated evidence key "
            f"that fails its schema shape ({exc}); refusing the run instead "
            f"of recording quarantine-bound evidence: {raw!r}"
        ) from exc
    return evidence


def _git_toplevel(path: Path) -> Path | None:
    """The git worktree toplevel containing ``path``, or None outside git."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--show-toplevel"],
            check=False,
            capture_output=True,
            text=True,
            timeout=git_timeout_sec(),
        )
    except subprocess.TimeoutExpired:
        return None
    if completed.returncode != 0:
        return None
    resolved = completed.stdout.strip()
    return Path(resolved) if resolved else None


class GoalloopAdapter:
    kind = "goalloop"

    def __init__(self, config: ValidAdapterConfig) -> None:
        self.config = config
        if config.repo_path is None:
            raise AdapterFailure(
                "goalloop adapters require repo_path: the goal loop root."
            )
        base = Path(config.base_dir) if config.base_dir else Path.cwd()
        root = Path(config.repo_path)
        self._loop_root = root if root.is_absolute() else (base / root).resolve()
        self._paths = LoopPaths(root=self._loop_root)
        self._registry: GeneRegistry | None = None

    def _charter(self, paths: LoopPaths | None = None) -> Charter:
        try:
            return load_charter(paths if paths is not None else self._paths)
        except ValueError as exc:
            raise AdapterFailure(str(exc)) from exc

    def _resolve_run_root(
        self,
        execution_context: EvalExecutionContext | None,
    ) -> tuple[Path, IsolationMode]:
        """Where gates actually run, plus the honestly recorded isolation.

        When the session pipeline provides an isolated workspace, gates run
        inside it: for a ``copy`` snapshot the temp path is the copied loop
        root itself; for a ``git_worktree`` snapshot the temp path is the git
        toplevel, so the loop root's relative location is re-rooted inside
        it. Without a usable isolated workspace (direct library calls, or a
        mapping failure) gates run in the live loop root and the result
        records ``isolation_mode: "none"`` instead of claiming an isolation
        that never happened.
        """
        if execution_context is None or not execution_context.workspace_root:
            return self._loop_root, "none"
        workspace = Path(execution_context.workspace_root)
        if execution_context.isolation_mode == "git_worktree":
            toplevel = _git_toplevel(self._loop_root)
            if toplevel is None:
                return self._loop_root, "none"
            try:
                relative = self._loop_root.resolve().relative_to(toplevel.resolve())
            except ValueError:
                return self._loop_root, "none"
            run_root = workspace / relative
        else:
            run_root = workspace
        if not run_root.is_dir():
            return self._loop_root, "none"
        return run_root, execution_context.isolation_mode

    def probe(self) -> AdapterProbeResult:
        try:
            charter = load_charter(self._paths)
            rows = load_requirements(self._paths)
        except ValueError as exc:
            return AdapterProbeResult(
                kind=self.kind,
                mode=self.config.mode,
                available=False,
                detail=str(exc),
                session_root=self.config.session_root,
                metadata={"loop_root": str(self._loop_root)},
            )
        digest = contract_digest(charter)
        locked = locked_contract_digest(self._paths)
        return AdapterProbeResult(
            kind=self.kind,
            mode=self.config.mode,
            available=True,
            detail=(
                f"goal loop {charter.name!r} at {self._loop_root} "
                f"with {len(charter.gates)} gate(s)"
            ),
            session_root=self.config.session_root,
            metadata={
                "loop_root": str(self._loop_root),
                "loop_name": charter.name,
                "gates": len(charter.gates),
                "rows_total": len(rows),
                "rows_finished": sum(1 for row in rows if row.finished),
                "contract_digest": digest,
                "contract_locked": locked is not None,
                "contract_drifted": locked is not None and locked != digest,
            },
        )

    def build_registry(self) -> GeneRegistry:
        if self._registry is not None:
            return self._registry
        metadata = self.config.metadata or {}
        genes = metadata.get("genes")
        if not isinstance(genes, dict) or not genes:
            raise AdapterFailure(
                "goalloop adapters require metadata.genes: a serialized gene "
                "registry mapping gene ids to {states, default_state} objects "
                "describing the knobs the loop's gates read from "
                "GOALLOOP_GENE_* environment variables."
            )
        registry = GeneRegistry.from_serialized_dict(cast(Mapping[str, object], genes))
        names: dict[str, str] = {}
        for gene_id in registry.known_gene_ids():
            name = gene_environment_name(gene_id)
            if name in names:
                raise AdapterFailure(
                    f"Gene ids {names[name]!r} and {gene_id!r} both map to the "
                    f"environment variable {name}; rename one so every gene "
                    "reaches the gates under a distinct name."
                )
            names[name] = gene_id
        self._registry = registry
        return self._registry

    def capture_eval_contract(self) -> EvalContractSnapshot:
        return capture_eval_contract(self.config, kind=self.kind)

    def materialize_candidate(
        self,
        genotype: Sequence[GeneStateRef],
    ) -> Mapping[str, JsonValue]:
        ordered = self.build_registry().canonicalize_members(genotype)
        # Each gene reaches the gates as exactly one GOALLOOP_GENE_* variable,
        # so a genotype with two states of one gene would silently drop all
        # but one state while the recorded genotype listed both; refuse it
        # before the environment is built (mirroring build_registry's
        # env-var collision check across distinct genes).
        require_single_state_per_gene(ordered, adapter_kind=self.kind)
        environment = {
            gene_environment_name(ref.gene_id): ref.state_id for ref in ordered
        }
        return {
            "adapter_kind": self.kind,
            "loop_root": str(self._loop_root),
            "genotype": [
                {"gene_id": ref.gene_id, "state_id": ref.state_id} for ref in ordered
            ],
            "environment": cast(JsonValue, environment),
        }

    def evaluate_candidate(
        self,
        *,
        era_id: str,
        candidate_id: str,
        genotype: Sequence[GeneStateRef],
        seed: int = 0,
        replication_index: int = 0,
        execution_context: EvalExecutionContext | None = None,
    ) -> ValidEvalResult:
        registry = self.build_registry()
        ordered = registry.canonicalize_members(genotype)
        # Defense in depth ahead of the gene-keyed environment build below:
        # a duplicate-gene genotype must fail closed here, never run gates
        # with one of its states silently dropped.
        require_single_state_per_gene(ordered, adapter_kind=self.kind)
        run_root, isolation_mode = self._resolve_run_root(execution_context)
        run_paths = LoopPaths(root=run_root)
        charter = self._charter(run_paths)
        digest = contract_digest(charter)
        locked = locked_contract_digest(run_paths)
        if locked is not None and locked != digest:
            raise AdapterFailure(
                "The goal loop's charter contract drifted from its lock; "
                "refusing to evaluate against a moved definition of green. "
                "Re-lock intentionally with `goalloop lock`."
            )
        drifted_pins = pin_drift(charter, run_paths)
        if drifted_pins:
            names = ", ".join(str(entry["path"]) for entry in drifted_pins)
            raise AdapterFailure(
                f"Pinned file(s) drifted from the goal loop's lock: {names}. "
                "Refusing to evaluate against modified referents; restore "
                "the files or re-lock intentionally with "
                "`goalloop lock --pin-files ...`."
            )
        contract = self.capture_eval_contract()

        environment = dict(os.environ)
        for ref in ordered:
            environment[gene_environment_name(ref.gene_id)] = ref.state_id
        environment["GOALLOOP_CANDIDATE_ID"] = candidate_id
        environment["GOALLOOP_ERA_ID"] = era_id
        environment["GOALLOOP_SEED"] = str(seed)

        timeout_sec = effective_gate_timeout_sec(charter)
        stdout_parts: list[str] = []
        stderr_parts: list[str] = []
        gates_passed = 0
        failed_gate: str | None = None
        failed_exit_code = 0
        timed_out_gate: str | None = None
        started = time.monotonic()
        for gate in charter.gates:
            # The shared runner kills the gate's whole process group on
            # expiry, so a timed-out gate cannot leak descendants that keep
            # mutating the workspace after the run is recorded.
            run = run_bounded_shell(
                gate,
                cwd=run_root,
                env=environment,
                timeout_sec=timeout_sec,
            )
            stdout_parts.append(run.stdout)
            stderr_parts.append(run.stderr)
            if run.timed_out:
                timed_out_gate = gate
                break
            if run.exit_code != 0:
                failed_gate = gate
                failed_exit_code = run.exit_code
                break
            gates_passed += 1
        runtime_sec = time.monotonic() - started

        stdout_text = _join_outputs(stdout_parts)
        stderr_text = _join_outputs(stderr_parts)
        # Partial stdout from a killed gate is untrusted: never parse a
        # metrics or evidence line out of a timed-out run. A crashed gate's
        # metrics are kept for forensics (the runtime_fail record already
        # excludes them from the objective).
        metrics: dict[str, JsonValue] = {}
        metrics_reported = False
        evidence: dict[str, JsonValue] = {}
        if timed_out_gate is None:
            metrics, metrics_line_count = _parse_metrics_line(stdout_text)
            metrics_reported = metrics_line_count > 0
            evidence = _parse_evidence_line(stdout_text)
        overridden_evidence_keys = sorted(
            key for key in evidence if key in _RESERVED_EVIDENCE_KEYS
        )
        if overridden_evidence_keys:
            raise AdapterFailure(
                "GOALLOOP_EVIDENCE may not override reserved provenance keys: "
                + ", ".join(overridden_evidence_keys)
            )
        delta_perf = _metric_float(metrics, "delta_perf", 0.0)
        utility = _metric_float(metrics, "utility", delta_perf)
        peak_vram_mb = _metric_float(metrics, "peak_vram_mb", 0.0)

        allow_missing_metrics = (self.config.metadata or {}).get(
            "allow_missing_metrics"
        ) is True
        metrics_absent_failure = (
            timed_out_gate is None
            and failed_gate is None
            and not metrics_reported
            and not allow_missing_metrics
        )

        rows = load_requirements(run_paths)
        status: EvalStatus
        if timed_out_gate is not None:
            status = "timeout"
        elif failed_gate is not None or metrics_absent_failure:
            status = "runtime_fail"
        else:
            status = "valid"
        failure_metadata: dict[str, JsonValue] | None = None
        if timed_out_gate is not None:
            failure_metadata = {
                "reason": "gate_timeout",
                "gate": timed_out_gate,
                "timeout_sec": timeout_sec,
                "output_tail": (stdout_text + stderr_text)[-2000:],
            }
        elif failed_gate is not None:
            failure_metadata = {
                "reason": "gate_failed",
                "gate": failed_gate,
                "exit_code": failed_exit_code,
                "output_tail": (stdout_text + stderr_text)[-2000:],
            }
        elif metrics_absent_failure:
            failure_metadata = {
                "reason": "metrics_absent",
                "detail": ("gates passed but no GOALLOOP_METRICS line was printed"),
            }

        raw_metrics: dict[str, JsonValue] = {
            key: value
            for key, value in metrics.items()
            if key not in _RESERVED_METRIC_KEYS
        }
        raw_metrics.update(
            {
                "gates_total": len(charter.gates),
                "gates_passed": gates_passed,
                "metrics_reported": metrics_reported,
                "rows_total": len(rows),
                "rows_finished": sum(1 for row in rows if row.finished),
                "goalloop_contract_digest": digest,
                "goalloop_contract_locked": locked is not None,
            }
        )

        patch_basis = "|".join(sorted(ref.canonical_key for ref in ordered))
        return ValidEvalResult(
            era_id=era_id,
            candidate_id=candidate_id,
            intended_genotype=tuple(ordered),
            realized_genotype=tuple(ordered),
            patch_hash=_sha256(patch_basis),
            status=status,
            seed=seed,
            runtime_sec=runtime_sec,
            peak_vram_mb=peak_vram_mb,
            raw_metrics=raw_metrics,
            delta_perf=delta_perf,
            utility=utility,
            replication_index=replication_index,
            stdout_digest=_sha256(stdout_text),
            stderr_digest=_sha256(stderr_text),
            failure_metadata=failure_metadata,
            eval_contract=contract,
            execution_metadata=EvalExecutionMetadata(
                isolation_mode=isolation_mode,
                workspace_root=str(run_root),
                workspace_snapshot_id=contract.workspace_snapshot_id,
                contract_digest=contract.contract_digest,
            ),
            evidence_metadata={
                **evidence,
                "goalloop_loop_name": charter.name,
                "goalloop_contract_digest": digest,
            },
            metric_provenance="real" if metrics_reported else "absent",
        )

    def commit_candidate(self, candidate_id: str) -> Mapping[str, JsonValue]:
        return {
            "adapter_kind": self.kind,
            "candidate_id": candidate_id,
            "applied": False,
            "detail": "goalloop candidates are committed through the loop "
            "itself: apply the winning configuration, flip the tracker rows, "
            "and commit them together.",
        }
