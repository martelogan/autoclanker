from __future__ import annotations

import hashlib
import json

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Literal, Protocol, cast

import yaml

from autoclanker.bayes_layer.atomic_io import (
    atomic_write_text,
    locked_append_line,
    locked_file,
)
from autoclanker.bayes_layer.belief_io import (
    ingest_human_beliefs,
    load_serialized_payload,
    validate_eval_result,
)
from autoclanker.bayes_layer.config import (
    BayesLayerConfig,
    SessionArtifactConfig,
    load_bayes_layer_config,
)
from autoclanker.bayes_layer.registry import GeneRegistry
from autoclanker.bayes_layer.types import (
    BeliefDeltaEntry,
    BeliefDeltaSummary,
    BeliefsStatus,
    CanonicalizationMode,
    CommitDecision,
    EvalContractSnapshot,
    EvalMeasurementMode,
    EvalStabilizationMode,
    FrontierFamilyRepresentative,
    FrontierSummary,
    JsonValue,
    MergeSuggestion,
    PosteriorSummary,
    ProposalLedger,
    ProposalLedgerEntry,
    ProposalReadinessState,
    QuerySuggestion,
    QueryType,
    SessionFailure,
    SessionManifest,
    SessionStatus,
    ValidatedBeliefBatch,
    ValidationFailure,
    ValidEvalResult,
    to_json_value,
)


def _require_object_mapping(value: object, *, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise SessionFailure(f"{label} must be a JSON object.")
    return cast(Mapping[str, object], value)


def _require_object_list(
    value: object, *, label: str
) -> tuple[Mapping[str, object], ...]:
    if not isinstance(value, list):
        raise SessionFailure(f"{label} must be a list.")
    result: list[Mapping[str, object]] = []
    for index, item in enumerate(cast(list[object], value)):
        result.append(_require_object_mapping(item, label=f"{label}[{index}]"))
    return tuple(result)


def _require_string_list(value: object, *, label: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise SessionFailure(f"{label} must be a list of strings.")
    raw_items = cast(list[object], value)
    if any(not isinstance(item, str) for item in raw_items):
        raise SessionFailure(f"{label} must be a list of strings.")
    return tuple(cast(list[str], raw_items))


def _require_number(value: object, *, label: str) -> float:
    if not isinstance(value, (int, float)):
        raise SessionFailure(f"{label} must be numeric.")
    return float(value)


def _require_int(value: object, *, label: str) -> int:
    if not isinstance(value, int):
        raise SessionFailure(f"{label} must be an integer.")
    return value


def _require_query_type(value: object, *, label: str) -> QueryType:
    if value not in {
        "effect_sign",
        "risk_triage",
        "relation_check",
        "pairwise_preference",
    }:
        raise SessionFailure(
            f"{label} must be one of effect_sign, risk_triage, relation_check, pairwise_preference."
        )
    return cast(QueryType, value)


def _optional_string(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    trimmed = value.strip()
    return trimmed or None


def require_safe_session_id(session_id: str) -> str:
    """Require a session id that is a single safe path component.

    Session ids name the on-disk session directory under the configured
    session root, so a traversal (``..``), separator-bearing, or
    absolute-path id could steer artifacts outside the root. Mirrors the
    candidate_id sanitization guarding ``eval_runs/`` records; enforced
    fail-closed in ``session_path`` so every store operation is covered
    regardless of caller.
    """
    if (
        not session_id.strip()
        or session_id in {".", ".."}
        or "/" in session_id
        or "\\" in session_id
        or Path(session_id).is_absolute()
        or Path(session_id).name != session_id
    ):
        raise ValidationFailure(
            f"session_id {session_id!r} must be a single path component "
            "(no separators, '.', '..', or absolute paths); refusing to "
            "place session artifacts outside the session root."
        )
    return session_id


def _comparison_focus_from_query_mapping(
    query_mapping: Mapping[str, object],
) -> str | None:
    raw_candidate_ids = query_mapping.get("candidate_ids")
    if isinstance(raw_candidate_ids, list):
        candidate_ids = [
            item
            for item in cast(list[object], raw_candidate_ids)
            if isinstance(item, str)
        ]
        if len(candidate_ids) >= 2:
            return f"{candidate_ids[0]} vs {candidate_ids[1]}"
    raw_family_ids = query_mapping.get("family_ids")
    if isinstance(raw_family_ids, list):
        family_ids = [
            item for item in cast(list[object], raw_family_ids) if isinstance(item, str)
        ]
        if len(family_ids) >= 2:
            return f"{family_ids[0]} vs {family_ids[1]}"
    return None


@dataclass(frozen=True, slots=True)
class ArchivedSessionEvidence:
    """What a forced re-init renamed aside, for the provenance event.

    ``observation_count`` counts the archived observation lines;
    ``archived_artifacts`` lists the new ``.pre-reinit-<stamp>`` names so the
    ``force_reinit`` event records exactly which stale files were moved.
    """

    observation_count: int
    archived_artifacts: tuple[str, ...]


class SessionStore(Protocol):
    @property
    def artifact_filenames(self) -> SessionArtifactConfig: ...

    def session_path(self, session_id: str) -> Path: ...

    def artifact_path(self, session_id: str, filename: str) -> Path: ...

    def init_session(self, manifest: SessionManifest) -> Path: ...

    def manifest_exists(self, session_id: str) -> bool: ...

    def archive_session_evidence(self, session_id: str) -> ArchivedSessionEvidence: ...

    def reinitialize_session(
        self, manifest: SessionManifest
    ) -> ArchivedSessionEvidence: ...

    def append_contract_event(
        self, session_id: str, event: Mapping[str, JsonValue]
    ) -> Path: ...

    def write_manifest(self, manifest: SessionManifest) -> Path: ...

    def load_manifest(self, session_id: str) -> SessionManifest: ...

    def write_beliefs(self, session_id: str, beliefs: ValidatedBeliefBatch) -> Path: ...

    def load_beliefs(self, session_id: str) -> ValidatedBeliefBatch: ...

    def write_surface_snapshot(
        self, session_id: str, payload: Mapping[str, JsonValue]
    ) -> Path: ...

    def write_eval_contract(
        self, session_id: str, contract: EvalContractSnapshot
    ) -> Path: ...

    def load_eval_contract(self, session_id: str) -> EvalContractSnapshot | None: ...

    def write_surface_overlay(
        self, session_id: str, payload: Mapping[str, JsonValue]
    ) -> Path: ...

    def load_surface_overlay(self, session_id: str) -> GeneRegistry | None: ...

    def write_canonicalization_summary(
        self, session_id: str, payload: Mapping[str, JsonValue]
    ) -> Path: ...

    def write_preview(
        self, session_id: str, payload: Mapping[str, JsonValue]
    ) -> Path: ...

    def write_compiled_priors(
        self, session_id: str, payload: Mapping[str, JsonValue]
    ) -> Path: ...

    def install_compiled_priors(
        self,
        session_id: str,
        payload: Mapping[str, JsonValue],
        *,
        expected_era_id: str,
        expected_preview_digest: str,
    ) -> SessionManifest: ...

    def install_relocked_contract(
        self,
        session_id: str,
        contract: EvalContractSnapshot,
        *,
        expected_era_id: str,
    ) -> SessionManifest: ...

    def append_observation(
        self, session_id: str, observation: ValidEvalResult
    ) -> Path: ...

    def append_observation_if_absent(
        self, session_id: str, observation: ValidEvalResult
    ) -> tuple[ValidEvalResult, bool]: ...

    def read_observations(self, session_id: str) -> tuple[ValidEvalResult, ...]: ...

    def read_observations_with_quarantine(
        self, session_id: str
    ) -> tuple[tuple[ValidEvalResult, ...], int]: ...

    def write_posterior_summary(
        self, session_id: str, summary: PosteriorSummary
    ) -> Path: ...

    def write_belief_delta_summary(
        self, session_id: str, summary: BeliefDeltaSummary
    ) -> Path: ...

    def load_belief_delta_summary(
        self, session_id: str
    ) -> BeliefDeltaSummary | None: ...

    def write_query_artifact(
        self,
        session_id: str,
        *,
        ranked_candidates: tuple[Mapping[str, JsonValue], ...],
        queries: tuple[QuerySuggestion, ...],
        frontier_summary: FrontierSummary | None = None,
    ) -> Path: ...

    def write_frontier_status(
        self, session_id: str, frontier_summary: FrontierSummary
    ) -> Path: ...

    def load_frontier_status(self, session_id: str) -> FrontierSummary | None: ...

    def write_commit_decision(
        self, session_id: str, decision: CommitDecision
    ) -> Path: ...

    def load_commit_decision(self, session_id: str) -> CommitDecision | None: ...

    def write_proposal_ledger(
        self, session_id: str, ledger: ProposalLedger
    ) -> Path: ...

    def load_proposal_ledger(self, session_id: str) -> ProposalLedger | None: ...

    def write_influence_summary(
        self,
        session_id: str,
        *,
        payload: Mapping[str, JsonValue],
    ) -> Path: ...

    def write_eval_run_record(
        self,
        session_id: str,
        *,
        candidate_id: str,
        payload: Mapping[str, JsonValue],
        run_id: str | None = None,
    ) -> Path: ...

    def load_eval_run_records(
        self, session_id: str
    ) -> tuple[dict[str, JsonValue], ...]: ...

    def status(self, session_id: str) -> SessionStatus: ...


def _json_dump(path: Path, payload: Mapping[str, JsonValue]) -> Path:
    # allow_nan=False: no session artifact (frontier status, query, commit)
    # may ever be emitted as non-RFC JSON. A non-finite value that escaped
    # intake validation is a raised ValueError here, never a bare NaN token
    # that the store's own reader would later reject on reload.
    return atomic_write_text(
        path,
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )


def _yaml_dump(path: Path, payload: Mapping[str, JsonValue]) -> Path:
    return atomic_write_text(path, yaml.safe_dump(dict(payload), sort_keys=False))


class FilesystemSessionStore:
    def __init__(
        self,
        *,
        root: str | Path | None = None,
        config: BayesLayerConfig | None = None,
    ) -> None:
        self._config = config or load_bayes_layer_config()
        configured_root = root or self._config.session_store.default_root
        self._root = Path(configured_root).expanduser()
        self._artifacts = self._config.session_store.artifact_filenames

    @property
    def root(self) -> Path:
        return self._root

    @property
    def artifact_filenames(self) -> SessionArtifactConfig:
        return self._artifacts

    def session_path(self, session_id: str) -> Path:
        # Fail-closed choke point: every store operation derives its paths
        # from here, so an unsafe id can never place artifacts outside root.
        return self.root / require_safe_session_id(session_id)

    def artifact_path(self, session_id: str, filename: str) -> Path:
        return self._artifact_path(session_id, filename)

    def _artifact_path(self, session_id: str, filename: str) -> Path:
        session_path = self.session_path(session_id)
        session_path.mkdir(parents=True, exist_ok=True)
        return session_path / filename

    def _manifest_path(self, session_id: str) -> Path:
        return self._artifact_path(session_id, self._artifacts.manifest)

    def _eval_runs_path(self, session_id: str, *, create: bool = True) -> Path:
        path = self.session_path(session_id) / self._artifacts.eval_runs_dir
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path

    def _observations_write_lock_path(self, session_id: str) -> Path:
        return self._artifact_path(session_id, f"{self._artifacts.observations}.lock")

    @contextmanager
    def observations_write_lock(self, session_id: str) -> Generator[None]:
        """Hold the session's observation-append / forced-reinit lock.

        A stable sidecar (``observations.jsonl.lock``, never renamed by
        archival) rather than the observations file itself: forced re-init
        renames ``observations.jsonl`` aside, so a lock on that inode could
        not serialize appenders against the rename — a fresh appender would
        lock the *new* file while an in-flight writer still held the old
        one. Every observation append and the archival + fresh-manifest
        install of ``reinitialize_session`` run under this one lock, so an
        eval in flight across ``session init --force`` can never interleave
        with the era flip.
        """
        with locked_file(self._observations_write_lock_path(session_id), mode="a"):
            yield

    def _require_observation_matches_manifest_era(
        self, session_id: str, observation: ValidEvalResult
    ) -> None:
        """Era gate at the append boundary, under the held write lock.

        The manifest is re-loaded *inside* the critical section shared with
        ``reinitialize_session``, so an eval that started before a forced
        re-init observes the fresh era and is refused instead of appending
        a previous era's observation into the re-initialized session.
        Sessions without a readable manifest pass unchanged (direct store
        use in tests); every supported CLI path writes one at init.
        """
        try:
            manifest_era_id = self.load_manifest(session_id).era_id
        except (SessionFailure, ValidationFailure):
            return
        if observation.era_id != manifest_era_id:
            raise SessionFailure(
                f"Eval result era {observation.era_id!r} did not match "
                f"session era {manifest_era_id!r}. The manifest is re-read "
                "under the observations write lock, so an eval in flight "
                "across a forced re-init is refused rather than appended "
                "into the fresh era."
            )

    def init_session(self, manifest: SessionManifest) -> Path:
        session_path = self.session_path(manifest.session_id)
        session_path.mkdir(parents=True, exist_ok=True)
        self.write_manifest(manifest)
        return session_path

    def manifest_exists(self, session_id: str) -> bool:
        """Report manifest existence without the mkdir side effect of _artifact_path."""
        return (self.session_path(session_id) / self._artifacts.manifest).exists()

    def archive_session_evidence(self, session_id: str) -> ArchivedSessionEvidence:
        """Archive stale session evidence ahead of a forced re-init.

        The stale evidence is renamed — never deleted — so a fresh locked
        contract can never silently coexist with old-digest observations,
        and a fresh manifest (beliefs absent, overlay inactive) can never
        silently coexist with the previous belief epoch's artifacts. Beyond
        observations and eval runs, the belief-epoch artifacts (beliefs,
        surface overlay, compiled preview, compiled priors, canonicalization
        summary) are archived under the same ``.pre-reinit-<stamp>`` suffix:
        a surviving ``surface_overlay.json`` would otherwise contradict a
        manifest whose ``surface_overlay_active`` flag says ``false``.

        The run-derived artifacts (posterior summary, belief delta summary,
        query, frontier status, commit decision, proposal ledger, influence
        summary, RESULTS markdown, the four plots, and the observation
        quarantine) are archived under the same stamp too: a surviving
        ``frontier_status.json`` or ``proposal_ledger.json`` would otherwise
        present the previous era's frontier and recommendations as current
        state to ``status``, ``frontier-status``, and ``review-bundle``.
        ``contract_events.jsonl`` is deliberately never archived — it is the
        append-only cross-reinit provenance log.

        The renames run under the observations write lock, shared with the
        append paths, so an in-flight append can never interleave with the
        archival; ``reinitialize_session`` additionally installs the fresh
        manifest inside the same critical section.
        """
        with self.observations_write_lock(session_id):
            return self._archive_session_evidence_locked(session_id)

    def reinitialize_session(
        self, manifest: SessionManifest
    ) -> ArchivedSessionEvidence:
        """Archive stale evidence and install the fresh manifest atomically.

        Both steps happen under one hold of the observations write lock, so
        an eval in flight from the previous era can neither append into the
        stream mid-rename nor slip an old-era observation between the
        archival and the new manifest becoming visible: its append re-reads
        the manifest under the same lock and is refused
        (``_require_observation_matches_manifest_era``).
        """
        with self.observations_write_lock(manifest.session_id):
            archived = self._archive_session_evidence_locked(manifest.session_id)
            self.write_manifest(manifest)
            return archived

    def _archive_session_evidence_locked(
        self, session_id: str
    ) -> ArchivedSessionEvidence:
        session_path = self.session_path(session_id)
        stamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%S%fZ")

        def _pre_reinit_name(filename: str) -> str:
            name = Path(filename)
            return f"{name.stem}.pre-reinit-{stamp}{name.suffix}"

        archived_artifacts: list[str] = []
        observations_path = session_path / self._artifacts.observations
        archived_count = 0
        if observations_path.exists():
            archived_count = sum(
                1
                for line in observations_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
            if archived_count:
                archived_name = _pre_reinit_name(self._artifacts.observations)
                observations_path.rename(session_path / archived_name)
                archived_artifacts.append(archived_name)
        eval_runs_path = session_path / self._artifacts.eval_runs_dir
        if eval_runs_path.is_dir() and any(eval_runs_path.iterdir()):
            archived_name = f"{self._artifacts.eval_runs_dir}.pre-reinit-{stamp}"
            eval_runs_path.rename(session_path / archived_name)
            archived_artifacts.append(archived_name)
        for filename in (
            self._artifacts.beliefs,
            self._artifacts.surface_overlay,
            self._artifacts.compiled_preview,
            self._artifacts.compiled_priors,
            self._artifacts.canonicalization_summary,
            self._artifacts.observations_quarantine,
            self._artifacts.posterior_summary,
            self._artifacts.belief_delta_summary,
            self._artifacts.query,
            self._artifacts.frontier_status,
            self._artifacts.commit_decision,
            self._artifacts.proposal_ledger,
            self._artifacts.influence_summary,
            self._artifacts.results_markdown,
            self._artifacts.convergence_plot,
            self._artifacts.candidate_rankings_plot,
            self._artifacts.prior_graph_plot,
            self._artifacts.posterior_graph_plot,
        ):
            artifact_path = session_path / filename
            if artifact_path.exists():
                archived_name = _pre_reinit_name(filename)
                artifact_path.rename(session_path / archived_name)
                archived_artifacts.append(archived_name)
        return ArchivedSessionEvidence(
            observation_count=archived_count,
            archived_artifacts=tuple(archived_artifacts),
        )

    def append_contract_event(
        self, session_id: str, event: Mapping[str, JsonValue]
    ) -> Path:
        path = self._artifact_path(session_id, self._artifacts.contract_events)
        return locked_append_line(path, json.dumps(dict(event), sort_keys=True))

    def write_manifest(self, manifest: SessionManifest) -> Path:
        return _yaml_dump(
            self._manifest_path(manifest.session_id),
            cast(Mapping[str, JsonValue], to_json_value(manifest)),
        )

    def load_manifest(self, session_id: str) -> SessionManifest:
        path = self._manifest_path(session_id)
        if not path.exists():
            raise SessionFailure(
                f"Session manifest not found for session {session_id!r}."
            )
        raw = load_serialized_payload(path)
        return SessionManifest(
            session_id=str(raw["session_id"]),
            era_id=str(raw["era_id"]),
            adapter_kind=str(raw["adapter_kind"]),
            adapter_execution_mode=str(
                raw.get("adapter_execution_mode", raw["adapter_kind"])
            ),
            session_root=str(raw["session_root"]),
            created_at=str(raw["created_at"]),
            preview_required=bool(raw["preview_required"]),
            beliefs_status=cast(BeliefsStatus, raw.get("beliefs_status", "absent")),
            preview_digest=cast(str | None, raw.get("preview_digest")),
            compiled_priors_active=bool(raw.get("compiled_priors_active", False)),
            user_profile=cast(str | None, raw.get("user_profile")),
            canonicalization_mode=cast(
                CanonicalizationMode | None, raw.get("canonicalization_mode")
            ),
            surface_overlay_active=bool(raw.get("surface_overlay_active", False)),
            eval_contract_digest=cast(str | None, raw.get("eval_contract_digest")),
            eval_contract_required=bool(raw.get("eval_contract_required", False)),
            workspace_snapshot_mode=cast(
                str | None, raw.get("workspace_snapshot_mode")
            ),
        )

    def _era_gate_passes(self, session_id: str, artifact_era_id: object) -> bool:
        """Defense-in-depth for era-carrying run artifacts read back from disk.

        The primary staleness closure is ``archive_session_evidence`` renaming
        every run-derived artifact aside on forced re-init; this gate catches
        anything that still slips through (a hand-restored archive, a crash
        between archival and manifest write): an artifact whose recorded
        ``era_id`` contradicts the manifest's is dropped at read instead of
        being presented as current state. Artifacts without an ``era_id``
        field and sessions without a readable manifest pass unchanged.
        """
        if not isinstance(artifact_era_id, str):
            return True
        try:
            manifest_era_id = self.load_manifest(session_id).era_id
        except (SessionFailure, ValidationFailure):
            return True
        return artifact_era_id == manifest_era_id

    def write_beliefs(self, session_id: str, beliefs: ValidatedBeliefBatch) -> Path:
        path = self._artifact_path(session_id, self._artifacts.beliefs)
        return _yaml_dump(path, beliefs.canonical_payload)

    def load_beliefs(self, session_id: str) -> ValidatedBeliefBatch:
        path = self._artifact_path(session_id, self._artifacts.beliefs)
        if not path.exists():
            raise SessionFailure(
                f"Belief artifact not found for session {session_id!r}."
            )
        return ingest_human_beliefs(load_serialized_payload(path))

    def write_surface_snapshot(
        self, session_id: str, payload: Mapping[str, JsonValue]
    ) -> Path:
        return _json_dump(
            self._artifact_path(session_id, self._artifacts.surface_snapshot),
            payload,
        )

    def write_eval_contract(
        self, session_id: str, contract: EvalContractSnapshot
    ) -> Path:
        return _json_dump(
            self._artifact_path(session_id, self._artifacts.eval_contract),
            cast(Mapping[str, JsonValue], to_json_value(contract)),
        )

    def load_eval_contract(self, session_id: str) -> EvalContractSnapshot | None:
        path = self._artifact_path(session_id, self._artifacts.eval_contract)
        if not path.exists():
            return None
        raw = load_serialized_payload(path)
        return EvalContractSnapshot(
            contract_digest=str(raw["contract_digest"]),
            benchmark_tree_digest=str(raw["benchmark_tree_digest"]),
            eval_harness_digest=str(raw["eval_harness_digest"]),
            adapter_config_digest=str(raw["adapter_config_digest"]),
            environment_digest=str(raw["environment_digest"]),
            measurement_mode=cast(
                EvalMeasurementMode | None, raw.get("measurement_mode")
            ),
            stabilization_mode=cast(
                EvalStabilizationMode | None, raw.get("stabilization_mode")
            ),
            lease_scope=cast(str | None, raw.get("lease_scope")),
            workspace_snapshot_id=cast(str | None, raw.get("workspace_snapshot_id")),
            workspace_snapshot_mode=cast(
                str | None, raw.get("workspace_snapshot_mode")
            ),
            captured_paths=cast(dict[str, JsonValue] | None, raw.get("captured_paths")),
            captured_at=cast(str | None, raw.get("captured_at")),
        )

    def write_surface_overlay(
        self, session_id: str, payload: Mapping[str, JsonValue]
    ) -> Path:
        return _json_dump(
            self._artifact_path(session_id, self._artifacts.surface_overlay),
            payload,
        )

    def load_surface_overlay(self, session_id: str) -> GeneRegistry | None:
        path = self._artifact_path(session_id, self._artifacts.surface_overlay)
        if not path.exists():
            return None
        raw = load_serialized_payload(path)
        registry_payload = raw.get("registry")
        if not isinstance(registry_payload, Mapping):
            raise SessionFailure(
                f"Surface overlay artifact for session {session_id!r} was invalid."
            )
        return GeneRegistry.from_serialized_dict(
            cast(Mapping[str, object], registry_payload)
        )

    def write_canonicalization_summary(
        self, session_id: str, payload: Mapping[str, JsonValue]
    ) -> Path:
        return _json_dump(
            self._artifact_path(session_id, self._artifacts.canonicalization_summary),
            payload,
        )

    def write_preview(self, session_id: str, payload: Mapping[str, JsonValue]) -> Path:
        return _json_dump(
            self._artifact_path(session_id, self._artifacts.compiled_preview),
            payload,
        )

    def write_compiled_priors(
        self, session_id: str, payload: Mapping[str, JsonValue]
    ) -> Path:
        return _json_dump(
            self._artifact_path(session_id, self._artifacts.compiled_priors),
            payload,
        )

    def install_compiled_priors(
        self,
        session_id: str,
        payload: Mapping[str, JsonValue],
        *,
        expected_era_id: str,
        expected_preview_digest: str,
    ) -> SessionManifest:
        """Install compiled priors + the applied manifest as one guarded step.

        The compiled-priors write and the manifest flip share one hold of
        the observations write lock with ``reinitialize_session``, and the
        manifest is re-read inside the critical section: an apply in flight
        across a forced re-init observes the fresh era or preview digest
        and is refused fail-closed BEFORE anything is written, instead of
        round-tripping the caller's stale manifest snapshot back over the
        fresh session (silently undoing the re-init). The flip is applied
        to the freshly re-read manifest — never the caller's snapshot — so
        fields updated concurrently under the same lock (for example a
        relocked contract digest) survive the apply.
        """
        with self.observations_write_lock(session_id):
            manifest = self.load_manifest(session_id)
            if (
                manifest.era_id != expected_era_id
                or manifest.preview_digest != expected_preview_digest
            ):
                raise SessionFailure(
                    f"Session {session_id!r} was re-initialized while beliefs "
                    f"were being applied: manifest era {manifest.era_id!r} / "
                    f"preview digest {manifest.preview_digest!r} no longer "
                    f"match era {expected_era_id!r} / preview digest "
                    f"{expected_preview_digest!r} that the apply was compiled "
                    "against. Nothing was installed; re-run `session status` "
                    "and start again from the fresh session state."
                )
            self.write_compiled_priors(session_id, payload)
            updated = replace(
                manifest,
                beliefs_status="applied",
                compiled_priors_active=True,
            )
            self.write_manifest(updated)
            return updated

    def install_relocked_contract(
        self,
        session_id: str,
        contract: EvalContractSnapshot,
        *,
        expected_era_id: str,
    ) -> SessionManifest:
        """Install a re-captured contract + manifest digest flip atomically.

        Same critical-section rule as ``install_compiled_priors``: the
        eval-contract write and the manifest's digest flip re-read the
        manifest under the observations write lock shared with
        ``reinitialize_session`` and fail closed when the session was
        re-initialized mid-relock, instead of writing the pre-relock
        manifest snapshot back over the fresh era. The digest flip is
        applied to the freshly re-read manifest, never the stale snapshot.
        """
        with self.observations_write_lock(session_id):
            manifest = self.load_manifest(session_id)
            if manifest.era_id != expected_era_id:
                raise SessionFailure(
                    f"Session {session_id!r} was re-initialized while the "
                    f"contract was being relocked: manifest era "
                    f"{manifest.era_id!r} no longer matches era "
                    f"{expected_era_id!r} that the relock started from. "
                    "Nothing was installed; the forced re-init already "
                    "captured a fresh contract."
                )
            self.write_eval_contract(session_id, contract)
            updated = replace(
                manifest,
                eval_contract_digest=contract.contract_digest,
                workspace_snapshot_mode=contract.workspace_snapshot_mode,
            )
            self.write_manifest(updated)
            return updated

    def append_observation(self, session_id: str, observation: ValidEvalResult) -> Path:
        path = self._artifact_path(session_id, self._artifacts.observations)
        # allow_nan=False: a non-finite value that somehow escaped validation
        # fails serialization here, before the file is touched — the log can
        # never gain a line that strict RFC 8259 readers cannot parse.
        serialized = json.dumps(
            to_json_value(observation), sort_keys=True, allow_nan=False
        )
        with self.observations_write_lock(session_id):
            # Era gate under the held lock: refuses an old-era append racing
            # a forced re-init (the manifest re-read and the append share the
            # lock with reinitialize_session's archival + manifest install).
            self._require_observation_matches_manifest_era(session_id, observation)
            return locked_append_line(path, serialized)

    def append_observation_if_absent(
        self, session_id: str, observation: ValidEvalResult
    ) -> tuple[ValidEvalResult, bool]:
        """Append ``observation`` unless its ``run_id`` is already logged.

        The membership check and the append happen under one exclusive
        advisory lock on the observations file, so two writers racing the
        same content-derived ``run_id`` can never both append: the loser
        observes the winner's line while holding the lock and reports a
        dedup instead. Returns ``(stored, deduplicated)`` where ``stored``
        is the pre-existing observation when dedup fires, else
        ``observation`` itself after a single-write append. The whole
        operation additionally holds the observations write lock shared
        with forced re-init, and the era gate re-reads the manifest inside
        it, so an old-era append racing ``session init --force`` is refused.
        """
        if observation.run_id is None:
            # No content-derived identity to dedup on; plain locked append
            # (append_observation takes the write lock + era gate itself).
            self.append_observation(session_id, observation)
            return observation, False
        path = self._artifact_path(session_id, self._artifacts.observations)
        # allow_nan=False mirrors append_observation: serialization of a
        # non-finite escapee fails before the locked append can mutate state.
        serialized = json.dumps(
            to_json_value(observation), sort_keys=True, allow_nan=False
        )
        with self.observations_write_lock(session_id):
            self._require_observation_matches_manifest_era(session_id, observation)
            with locked_file(path, mode="a+") as handle:
                handle.seek(0)
                for line in handle.read().splitlines():
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        payload = json.loads(stripped)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(payload, dict):
                        continue
                    record = cast(dict[str, object], payload)
                    if record.get("run_id") != observation.run_id:
                        continue
                    try:
                        stored = validate_eval_result(record)
                    except ValidationFailure:
                        # A same-run_id line that fails validation is
                        # quarantined on the read path; it must not mask a
                        # valid append.
                        continue
                    return stored, True
                # "a+" mode keeps every write at end-of-file, so this stays a
                # single-write append under the same lock as the check above.
                handle.write(serialized + "\n")
        return observation, False

    @staticmethod
    def _parse_quarantined_digests(handle: IO[str]) -> set[str]:
        digests: set[str] = set()
        for line in handle.read().splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                # A torn sidecar line must never brick the read path.
                continue
            if not isinstance(record, dict):
                continue
            digest = cast(dict[str, object], record).get("line_sha256")
            if isinstance(digest, str):
                digests.add(digest)
        return digests

    def _quarantine_observation_line(
        self,
        quarantine_path: Path,
        *,
        line_number: int,
        raw_line: str,
        error: str,
        reason: str | None = None,
    ) -> None:
        digest = hashlib.sha256(raw_line.encode("utf-8")).hexdigest()
        record: dict[str, JsonValue] = {
            "quarantined_at": datetime.now(tz=UTC).isoformat(),
            "source_line": line_number,
            "error": error,
            "raw_line": raw_line,
            "line_sha256": digest,
        }
        if reason is not None:
            record["reason"] = reason
        # Load the existing digests, test membership, and append all under one
        # held sidecar lock (mirroring append_observation_if_absent): two
        # concurrent readers observing the same corrupt line can never both
        # append it, so the content-hashed idempotence promised in the reader's
        # docstring holds cross-thread and cross-process, not just per-reader.
        with locked_file(quarantine_path, mode="a+") as handle:
            handle.seek(0)
            if digest in self._parse_quarantined_digests(handle):
                return
            # "a+" keeps writes at end-of-file, so this stays a single-write
            # append under the same lock as the membership check above.
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    def read_observations_with_quarantine(
        self, session_id: str
    ) -> tuple[tuple[ValidEvalResult, ...], int]:
        """Read valid observations, quarantining corrupt lines to a sidecar.

        ``observations.jsonl`` itself is never rewritten (the append-only
        contract holds); each corrupt line is copied once — keyed by its
        content hash, so repeated reads stay idempotent — into
        ``observations.quarantine.jsonl`` and skipped, keeping status and
        fit readable. Write paths still validate strictly before appending;
        quarantine only shields reads from historical corruption.

        Era defense-in-depth: a syntactically valid observation whose
        ``era_id`` contradicts the manifest's current era (a hand-restored
        archive, or a row written before the append-time era gate existed)
        is quarantined with reason ``era_mismatch`` instead of being
        presented as current-era evidence.
        """
        path = self._artifact_path(session_id, self._artifacts.observations)
        if not path.exists():
            return (), 0
        quarantine_path = self._artifact_path(
            session_id, self._artifacts.observations_quarantine
        )
        try:
            manifest_era_id: str | None = self.load_manifest(session_id).era_id
        except (SessionFailure, ValidationFailure):
            # No readable manifest to gate against (direct store use).
            manifest_era_id = None
        observations: list[ValidEvalResult] = []
        quarantined_count = 0
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            stripped = line.strip()
            if not stripped:
                continue
            error: str | None = None
            reason: str | None = None
            payload: object = None
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                error = f"Invalid JSON line in {path} at line {line_number}: {exc}"
            if error is None and not isinstance(payload, dict):
                error = f"Observation line {line_number} in {path} was not an object."
            if error is None:
                try:
                    observation = validate_eval_result(cast(dict[str, object], payload))
                except ValidationFailure as exc:
                    error = (
                        f"Invalid observation in {path} at line {line_number}: {exc}"
                    )
                else:
                    if manifest_era_id is None or observation.era_id == manifest_era_id:
                        observations.append(observation)
                        continue
                    reason = "era_mismatch"
                    error = (
                        f"Era-mismatched observation in {path} at line "
                        f"{line_number}: observation era "
                        f"{observation.era_id!r} did not match session era "
                        f"{manifest_era_id!r}."
                    )
            quarantined_count += 1
            self._quarantine_observation_line(
                quarantine_path,
                line_number=line_number,
                raw_line=line,
                error=error,
                reason=reason,
            )
        return tuple(observations), quarantined_count

    def read_observations(self, session_id: str) -> tuple[ValidEvalResult, ...]:
        return self.read_observations_with_quarantine(session_id)[0]

    def write_posterior_summary(
        self, session_id: str, summary: PosteriorSummary
    ) -> Path:
        return _json_dump(
            self._artifact_path(session_id, self._artifacts.posterior_summary),
            cast(Mapping[str, JsonValue], to_json_value(summary)),
        )

    def write_belief_delta_summary(
        self, session_id: str, summary: BeliefDeltaSummary
    ) -> Path:
        return _json_dump(
            self._artifact_path(session_id, self._artifacts.belief_delta_summary),
            cast(Mapping[str, JsonValue], to_json_value(summary)),
        )

    def load_belief_delta_summary(self, session_id: str) -> BeliefDeltaSummary | None:
        path = self._artifact_path(session_id, self._artifacts.belief_delta_summary)
        if not path.exists():
            return None
        raw = load_serialized_payload(path)
        if not self._era_gate_passes(session_id, raw.get("era_id")):
            return None

        def _entry(item: Mapping[str, object]) -> BeliefDeltaEntry:
            return BeliefDeltaEntry(
                source_belief_id=str(item["source_belief_id"]),
                target_ref=str(item["target_ref"]),
                target_kind=str(item["target_kind"]),
                change_kind=cast(
                    Literal["strengthened", "weakened", "uncertain"],
                    item["change_kind"],
                ),
                prior_mean=_require_number(item["prior_mean"], label="prior_mean"),
                posterior_mean=_require_number(
                    item["posterior_mean"], label="posterior_mean"
                ),
                posterior_variance=_require_number(
                    item["posterior_variance"], label="posterior_variance"
                ),
                support=_require_int(item["support"], label="support"),
                summary=str(item["summary"]),
            )

        return BeliefDeltaSummary(
            era_id=str(raw["era_id"]),
            strengthened=tuple(
                _entry(item)
                for item in _require_object_list(
                    raw.get("strengthened", []),
                    label="strengthened",
                )
            ),
            weakened=tuple(
                _entry(item)
                for item in _require_object_list(
                    raw.get("weakened", []),
                    label="weakened",
                )
            ),
            uncertain=tuple(
                _entry(item)
                for item in _require_object_list(
                    raw.get("uncertain", []),
                    label="uncertain",
                )
            ),
            promoted_candidate_ids=_require_string_list(
                raw.get("promoted_candidate_ids", []),
                label="promoted_candidate_ids",
            ),
            dropped_family_ids=_require_string_list(
                raw.get("dropped_family_ids", []),
                label="dropped_family_ids",
            ),
            notes=_require_string_list(raw.get("notes", []), label="notes"),
        )

    def write_query_artifact(
        self,
        session_id: str,
        *,
        ranked_candidates: tuple[Mapping[str, JsonValue], ...],
        queries: tuple[QuerySuggestion, ...],
        frontier_summary: FrontierSummary | None = None,
    ) -> Path:
        first_ranked = ranked_candidates[0] if ranked_candidates else None
        first_query = queries[0] if queries else None
        payload: dict[str, JsonValue] = {
            "ranked_candidates": cast(JsonValue, list(ranked_candidates)),
            "queries": to_json_value(queries),
        }
        if first_ranked is not None:
            objective_backend = _optional_string(first_ranked.get("objective_backend"))
            acquisition_backend = _optional_string(
                first_ranked.get("acquisition_backend")
            )
            if objective_backend is not None:
                payload["objective_backend"] = objective_backend
            if acquisition_backend is not None:
                payload["acquisition_backend"] = acquisition_backend
        if first_query is not None:
            payload["follow_up_query_type"] = first_query.query_type
            comparison_focus = _comparison_focus_from_query_mapping(
                cast(Mapping[str, object], to_json_value(first_query))
            )
            if comparison_focus is not None:
                payload["follow_up_comparison"] = comparison_focus
        if frontier_summary is not None:
            payload["frontier_summary"] = to_json_value(frontier_summary)
        return _json_dump(
            self._artifact_path(session_id, self._artifacts.query),
            payload,
        )

    def write_frontier_status(
        self, session_id: str, frontier_summary: FrontierSummary
    ) -> Path:
        return _json_dump(
            self._artifact_path(session_id, self._artifacts.frontier_status),
            cast(Mapping[str, JsonValue], to_json_value(frontier_summary)),
        )

    def load_frontier_status(self, session_id: str) -> FrontierSummary | None:
        path = self._artifact_path(session_id, self._artifacts.frontier_status)
        if not path.exists():
            return None
        raw = load_serialized_payload(path)
        family_representatives = tuple(
            FrontierFamilyRepresentative(
                family_id=str(item["family_id"]),
                representative_candidate_id=str(item["representative_candidate_id"]),
                representative_acquisition_score=_require_number(
                    item["representative_acquisition_score"],
                    label="family_representatives[].representative_acquisition_score",
                ),
                candidate_count=_require_int(
                    item["candidate_count"],
                    label="family_representatives[].candidate_count",
                ),
                compared_candidate_ids=_require_string_list(
                    item["compared_candidate_ids"],
                    label="family_representatives[].compared_candidate_ids",
                ),
                budget_weight=_require_number(
                    item["budget_weight"],
                    label="family_representatives[].budget_weight",
                ),
            )
            for item in _require_object_list(
                raw.get("family_representatives", []),
                label="family_representatives",
            )
        )
        pending_queries = tuple(
            QuerySuggestion(
                query_id=str(item["query_id"]),
                query_type=_require_query_type(
                    item["query_type"],
                    label="pending_queries[].query_type",
                ),
                prompt=str(item["prompt"]),
                target_refs=_require_string_list(
                    item["target_refs"],
                    label="pending_queries[].target_refs",
                ),
                expected_value=_require_number(
                    item["expected_value"],
                    label="pending_queries[].expected_value",
                ),
                confidence_gap=_require_number(
                    item["confidence_gap"],
                    label="pending_queries[].confidence_gap",
                ),
                candidate_ids=_require_string_list(
                    item.get("candidate_ids", []),
                    label="pending_queries[].candidate_ids",
                ),
                family_ids=_require_string_list(
                    item.get("family_ids", []),
                    label="pending_queries[].family_ids",
                ),
                comparison_scope=cast(str | None, item.get("comparison_scope")),
            )
            for item in _require_object_list(
                raw.get("pending_queries", []),
                label="pending_queries",
            )
        )
        pending_merge_suggestions = tuple(
            MergeSuggestion(
                merge_id=str(item["merge_id"]),
                family_ids=_require_string_list(
                    item["family_ids"],
                    label="pending_merge_suggestions[].family_ids",
                ),
                candidate_ids=_require_string_list(
                    item["candidate_ids"],
                    label="pending_merge_suggestions[].candidate_ids",
                ),
                rationale=str(item["rationale"]),
            )
            for item in _require_object_list(
                raw.get("pending_merge_suggestions", []),
                label="pending_merge_suggestions",
            )
        )
        dropped_family_reasons_raw = raw.get("dropped_family_reasons")
        if dropped_family_reasons_raw is not None:
            dropped_family_reasons_raw = _require_object_mapping(
                dropped_family_reasons_raw,
                label="dropped_family_reasons",
            )
        budget_allocations_raw = raw.get("budget_allocations")
        if budget_allocations_raw is not None:
            budget_allocations_raw = _require_object_mapping(
                budget_allocations_raw,
                label="budget_allocations",
            )
        return FrontierSummary(
            frontier_id=str(raw.get("frontier_id", "frontier_default")),
            candidate_count=_require_int(
                raw.get("candidate_count", 0),
                label="candidate_count",
            ),
            family_count=_require_int(
                raw.get("family_count", len(family_representatives)),
                label="family_count",
            ),
            family_representatives=family_representatives,
            dropped_family_reasons=(
                {}
                if dropped_family_reasons_raw is None
                else {
                    str(key): str(value)
                    for key, value in dropped_family_reasons_raw.items()
                }
            ),
            pending_queries=pending_queries,
            pending_merge_suggestions=pending_merge_suggestions,
            budget_allocations=(
                {}
                if budget_allocations_raw is None
                else {
                    str(key): _require_number(
                        value,
                        label=f"budget_allocations[{key}]",
                    )
                    for key, value in budget_allocations_raw.items()
                }
            ),
        )

    def _load_query_payload(self, session_id: str) -> Mapping[str, object]:
        path = self._artifact_path(session_id, self._artifacts.query)
        if not path.exists():
            return {}
        return load_serialized_payload(path)

    def write_commit_decision(self, session_id: str, decision: CommitDecision) -> Path:
        return _json_dump(
            self._artifact_path(session_id, self._artifacts.commit_decision),
            cast(Mapping[str, JsonValue], to_json_value(decision)),
        )

    def load_commit_decision(self, session_id: str) -> CommitDecision | None:
        path = self._artifact_path(session_id, self._artifacts.commit_decision)
        if not path.exists():
            return None
        raw = load_serialized_payload(path)
        if not self._era_gate_passes(session_id, raw.get("era_id")):
            return None
        thresholds_raw = raw.get("thresholds")
        thresholds = (
            {}
            if not isinstance(thresholds_raw, Mapping)
            else {
                str(key): _require_number(value, label=f"thresholds[{key}]")
                for key, value in cast(Mapping[object, object], thresholds_raw).items()
            }
        )
        return CommitDecision(
            era_id=str(raw["era_id"]),
            session_id=str(raw["session_id"]),
            recommended=bool(raw["recommended"]),
            candidate_id=cast(str | None, raw.get("candidate_id")),
            predicted_gain=_require_number(
                raw["predicted_gain"], label="predicted_gain"
            ),
            gain_probability=_require_number(
                raw["gain_probability"], label="gain_probability"
            ),
            valid_probability=_require_number(
                raw["valid_probability"], label="valid_probability"
            ),
            reason=str(raw["reason"]),
            thresholds=thresholds,
            influence_summary=(),
            # Additive contrast fields: pre-existing artifacts predate them,
            # so absent keys load as the dataclass defaults.
            incumbent_candidate_id=cast(str | None, raw.get("incumbent_candidate_id")),
            incumbent_utility=_require_number(
                raw.get("incumbent_utility", 0.0), label="incumbent_utility"
            ),
            contrast_std=_require_number(
                raw.get("contrast_std", 0.0), label="contrast_std"
            ),
            epsilon_effective=_require_number(
                raw.get("epsilon_effective", 0.0), label="epsilon_effective"
            ),
            gain_probability_backend=str(
                raw.get("gain_probability_backend", "joint_contrast")
            ),
        )

    def write_proposal_ledger(self, session_id: str, ledger: ProposalLedger) -> Path:
        return _json_dump(
            self._artifact_path(session_id, self._artifacts.proposal_ledger),
            cast(Mapping[str, JsonValue], to_json_value(ledger)),
        )

    def load_proposal_ledger(self, session_id: str) -> ProposalLedger | None:
        path = self._artifact_path(session_id, self._artifacts.proposal_ledger)
        if not path.exists():
            return None
        raw = load_serialized_payload(path)
        if not self._era_gate_passes(session_id, raw.get("era_id")):
            return None
        entries = tuple(
            ProposalLedgerEntry(
                proposal_id=str(item["proposal_id"]),
                session_id=str(item["session_id"]),
                era_id=str(item["era_id"]),
                candidate_id=str(item["candidate_id"]),
                family_id=cast(str | None, item.get("family_id")),
                readiness_state=cast(ProposalReadinessState, item["readiness_state"]),
                evidence_summary=str(item["evidence_summary"]),
                unresolved_risks=_require_string_list(
                    item.get("unresolved_risks", []),
                    label="unresolved_risks",
                ),
                approval_required=bool(item.get("approval_required", False)),
                updated_at=cast(str | None, item.get("updated_at")),
                artifact_refs=(
                    None
                    if item.get("artifact_refs") is None
                    else {
                        str(key): str(value)
                        for key, value in _require_object_mapping(
                            item["artifact_refs"],
                            label="artifact_refs",
                        ).items()
                    }
                ),
                resume_token=cast(str | None, item.get("resume_token")),
                source_candidate_ids=_require_string_list(
                    item.get("source_candidate_ids", []),
                    label="source_candidate_ids",
                ),
                supersedes=_require_string_list(
                    item.get("supersedes", []),
                    label="supersedes",
                ),
                recommendation_reason=cast(
                    str | None, item.get("recommendation_reason")
                ),
            )
            for item in _require_object_list(raw.get("entries", []), label="entries")
        )
        return ProposalLedger(
            session_id=str(raw["session_id"]),
            era_id=str(raw["era_id"]),
            current_proposal_id=cast(str | None, raw.get("current_proposal_id")),
            entries=entries,
            updated_at=cast(str | None, raw.get("updated_at")),
        )

    def write_influence_summary(
        self,
        session_id: str,
        *,
        payload: Mapping[str, JsonValue],
    ) -> Path:
        return _json_dump(
            self._artifact_path(session_id, self._artifacts.influence_summary),
            payload,
        )

    def write_eval_run_record(
        self,
        session_id: str,
        *,
        candidate_id: str,
        payload: Mapping[str, JsonValue],
        run_id: str | None = None,
    ) -> Path:
        """Persist one eval-run record under ``eval_runs/``.

        Keyless records (``run-eval`` / ``run-frontier``) are per-candidate
        artifacts at ``<candidate_id>.json``. Replay-keyed records
        (``next --run-id``) are stored at ``run-<sha256(run_id)>.json`` so
        distinct replay keys for the same candidate coexist instead of a
        newer key evicting an older one. Replay lookup matches on the
        embedded ``run_id`` field across every ``eval_runs/*.json`` file,
        so legacy sessions whose keyed record still lives at
        ``<candidate_id>.json`` keep replaying without migration.
        """
        if (
            not candidate_id
            or candidate_id in {".", ".."}
            or Path(candidate_id).name != candidate_id
        ):
            raise SessionFailure(
                f"candidate_id {candidate_id!r} must be a single path component; "
                "refusing to write an eval-run record outside eval_runs/."
            )
        filename = (
            f"{candidate_id}.json"
            if run_id is None
            else f"run-{hashlib.sha256(run_id.encode('utf-8')).hexdigest()}.json"
        )
        return _json_dump(
            self._eval_runs_path(session_id) / filename,
            payload,
        )

    def load_eval_run_records(
        self, session_id: str
    ) -> tuple[dict[str, JsonValue], ...]:
        """Read all persisted eval-run records (per-candidate and
        replay-keyed), sorted by filename.

        Malformed record files are skipped rather than failing the read, the
        same quarantine-over-brick posture as observation reads; the records
        are advisory artifacts, never the observation log itself.
        """
        eval_runs_path = self._eval_runs_path(session_id, create=False)
        if not eval_runs_path.is_dir():
            return ()
        records: list[dict[str, JsonValue]] = []
        for record_path in sorted(eval_runs_path.glob("*.json")):
            try:
                raw = json.loads(record_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(raw, dict):
                records.append(cast(dict[str, JsonValue], raw))
        return tuple(records)

    def status(self, session_id: str) -> SessionStatus:
        session_path = self.session_path(session_id)
        manifest = self.load_manifest(session_id)
        observations, quarantined_count = self.read_observations_with_quarantine(
            session_id
        )
        frontier_status = self.load_frontier_status(session_id)
        proposal_ledger = self.load_proposal_ledger(session_id)
        last_execution = (
            None
            if not observations or observations[-1].execution_metadata is None
            else observations[-1].execution_metadata
        )
        observation_contract_digest_counts: dict[str, int] = {}
        for observation in observations:
            digest: str | None = None
            if observation.execution_metadata is not None:
                digest = observation.execution_metadata.contract_digest
            if digest is None and observation.eval_contract is not None:
                digest = observation.eval_contract.contract_digest
            key = digest or "absent"
            observation_contract_digest_counts[key] = (
                observation_contract_digest_counts.get(key, 0) + 1
            )
        artifact_paths = {
            "manifest": str(self._manifest_path(session_id)),
            "beliefs": str(self._artifact_path(session_id, self._artifacts.beliefs)),
            "surface_snapshot": str(
                self._artifact_path(session_id, self._artifacts.surface_snapshot)
            ),
            "eval_contract": str(
                self._artifact_path(session_id, self._artifacts.eval_contract)
            ),
            "surface_overlay": str(
                self._artifact_path(session_id, self._artifacts.surface_overlay)
            ),
            "canonicalization_summary": str(
                self._artifact_path(
                    session_id, self._artifacts.canonicalization_summary
                )
            ),
            "compiled_preview": str(
                self._artifact_path(session_id, self._artifacts.compiled_preview)
            ),
            "compiled_priors": str(
                self._artifact_path(session_id, self._artifacts.compiled_priors)
            ),
            "observations": str(
                self._artifact_path(session_id, self._artifacts.observations)
            ),
            "observations_quarantine": str(
                self._artifact_path(session_id, self._artifacts.observations_quarantine)
            ),
            "contract_events": str(
                self._artifact_path(session_id, self._artifacts.contract_events)
            ),
            "posterior_summary": str(
                self._artifact_path(session_id, self._artifacts.posterior_summary)
            ),
            "belief_delta_summary": str(
                self._artifact_path(session_id, self._artifacts.belief_delta_summary)
            ),
            "query": str(self._artifact_path(session_id, self._artifacts.query)),
            "frontier_status": str(
                self._artifact_path(session_id, self._artifacts.frontier_status)
            ),
            "commit_decision": str(
                self._artifact_path(session_id, self._artifacts.commit_decision)
            ),
            "proposal_ledger": str(
                self._artifact_path(session_id, self._artifacts.proposal_ledger)
            ),
            "influence_summary": str(
                self._artifact_path(session_id, self._artifacts.influence_summary)
            ),
            "results_markdown": str(
                self._artifact_path(session_id, self._artifacts.results_markdown)
            ),
            "convergence_plot": str(
                self._artifact_path(session_id, self._artifacts.convergence_plot)
            ),
            "candidate_rankings_plot": str(
                self._artifact_path(session_id, self._artifacts.candidate_rankings_plot)
            ),
            "prior_graph_plot": str(
                self._artifact_path(session_id, self._artifacts.prior_graph_plot)
            ),
            "posterior_graph_plot": str(
                self._artifact_path(session_id, self._artifacts.posterior_graph_plot)
            ),
            "eval_runs": str(self._eval_runs_path(session_id, create=False)),
        }
        posterior_summary_path = self._artifact_path(
            session_id, self._artifacts.posterior_summary
        )
        posterior_summary = (
            {}
            if not posterior_summary_path.exists()
            else load_serialized_payload(posterior_summary_path)
        )
        posterior_era_id = posterior_summary.get("era_id")
        if isinstance(posterior_era_id, str) and posterior_era_id != manifest.era_id:
            # Same defense-in-depth as _era_gate_passes: never present a
            # stale-era posterior's backends as this session's current state.
            posterior_summary = {}
        query_payload = self._load_query_payload(session_id)
        ranked_candidates_raw = query_payload.get("ranked_candidates", [])
        first_ranked_candidate = (
            None
            if not isinstance(ranked_candidates_raw, list) or not ranked_candidates_raw
            else (
                cast(dict[str, object], ranked_candidates_raw[0])
                if isinstance(ranked_candidates_raw[0], dict)
                else None
            )
        )
        queries_raw = query_payload.get("queries", [])
        first_query = (
            None
            if not isinstance(queries_raw, list) or not queries_raw
            else (
                cast(dict[str, object], queries_raw[0])
                if isinstance(queries_raw[0], dict)
                else None
            )
        )
        latest_proposal = (
            None
            if proposal_ledger is None or proposal_ledger.current_proposal_id is None
            else next(
                (
                    entry
                    for entry in proposal_ledger.entries
                    if entry.proposal_id == proposal_ledger.current_proposal_id
                ),
                None,
            )
        )
        return SessionStatus(
            session_id=session_id,
            era_id=manifest.era_id,
            session_path=str(session_path),
            observation_count=len(observations),
            quarantined_observation_count=quarantined_count,
            artifact_paths=artifact_paths,
            beliefs_status=manifest.beliefs_status,
            preview_digest=manifest.preview_digest,
            compiled_priors_active=manifest.compiled_priors_active,
            adapter_execution_mode=manifest.adapter_execution_mode,
            ready_for_fit=manifest.beliefs_status != "preview_pending",
            ready_for_commit_recommendation=(
                manifest.beliefs_status != "preview_pending" and len(observations) > 0
            ),
            canonicalization_mode=manifest.canonicalization_mode,
            surface_overlay_active=manifest.surface_overlay_active,
            eval_contract_digest=manifest.eval_contract_digest,
            eval_contract_required=manifest.eval_contract_required,
            last_eval_measurement_mode=(
                None if last_execution is None else last_execution.measurement_mode
            ),
            last_eval_stabilization_mode=(
                None if last_execution is None else last_execution.stabilization_mode
            ),
            last_eval_used_lease=(
                None if last_execution is None else last_execution.lease_acquired
            ),
            last_eval_noisy_system=(
                None if last_execution is None else last_execution.noisy_system
            ),
            frontier_family_count=(
                0 if frontier_status is None else frontier_status.family_count
            ),
            frontier_candidate_count=(
                0 if frontier_status is None else frontier_status.candidate_count
            ),
            pending_query_count=(
                0 if frontier_status is None else len(frontier_status.pending_queries)
            ),
            pending_merge_suggestion_count=(
                0
                if frontier_status is None
                else len(frontier_status.pending_merge_suggestions)
            ),
            last_objective_backend=(
                _optional_string(query_payload.get("objective_backend"))
                or (
                    None
                    if first_ranked_candidate is None
                    else _optional_string(
                        first_ranked_candidate.get("objective_backend")
                    )
                )
                or _optional_string(posterior_summary.get("objective_backend"))
            ),
            last_acquisition_backend=(
                _optional_string(query_payload.get("acquisition_backend"))
                or (
                    None
                    if first_ranked_candidate is None
                    else _optional_string(
                        first_ranked_candidate.get("acquisition_backend")
                    )
                )
                or _optional_string(posterior_summary.get("acquisition_backend"))
            ),
            last_follow_up_query_type=(
                _optional_string(query_payload.get("follow_up_query_type"))
                or (
                    None
                    if first_query is None
                    else _optional_string(first_query.get("query_type"))
                )
            ),
            last_follow_up_comparison=(
                _optional_string(query_payload.get("follow_up_comparison"))
                or (
                    None
                    if first_query is None
                    else _comparison_focus_from_query_mapping(first_query)
                )
            ),
            proposal_entry_count=(
                0 if proposal_ledger is None else len(proposal_ledger.entries)
            ),
            latest_proposal_id=(
                None if latest_proposal is None else latest_proposal.proposal_id
            ),
            latest_proposal_state=(
                None if latest_proposal is None else latest_proposal.readiness_state
            ),
            observation_contract_digest_counts=observation_contract_digest_counts,
        )
