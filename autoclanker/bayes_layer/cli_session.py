from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from autoclanker.bayes_layer import (
    EraState,
    compile_beliefs,
    effective_metric_provenance,
    load_inline_ideas_payload,
    load_serialized_payload,
    load_serialized_payload_from_text,
    preview_compiled_beliefs,
    validate_adapter_config,
    validate_eval_result,
)
from autoclanker.bayes_layer.acquisition import (
    generate_candidate_pool,
    masked_candidate_ids,
    rank_candidates,
)
from autoclanker.bayes_layer.adapters import EvalLoopAdapter, load_adapter
from autoclanker.bayes_layer.canonicalization import (
    CanonicalizationMode,
    canonicalize_belief_input,
    default_canonicalization_mode,
    load_canonicalization_model,
)
from autoclanker.bayes_layer.commit_policy import recommend_commit
from autoclanker.bayes_layer.config import (
    DEFAULT_ADAPTER_CONFIG_PATH,
    load_bayes_layer_config,
)
from autoclanker.bayes_layer.eval_contract import (
    compare_eval_contracts,
    compute_run_id,
    hardened_eval_result,
    isolated_execution_workspace,
    measured_execution_window,
)
from autoclanker.bayes_layer.feature_encoder import objective_eligible
from autoclanker.bayes_layer.frontier import (
    FrontierDocument,
    frontier_candidates_payload,
    frontier_from_candidate_pairs,
    parse_frontier_payload,
    require_safe_candidate_id,
    summarize_frontier,
)
from autoclanker.bayes_layer.posterior_graph import build_posterior_graph
from autoclanker.bayes_layer.query_policy import suggest_queries
from autoclanker.bayes_layer.registry import GeneRegistry
from autoclanker.bayes_layer.reporting import render_session_report_bundle
from autoclanker.bayes_layer.review_bundle import (
    build_review_bundle,
    normalized_session_status,
)
from autoclanker.bayes_layer.session_store import (
    ArchivedSessionEvidence,
    FilesystemSessionStore,
    require_safe_session_id,
)
from autoclanker.bayes_layer.surrogate_feasibility import fit_feasibility_surrogate
from autoclanker.bayes_layer.surrogate_objective import fit_objective_surrogate
from autoclanker.bayes_layer.types import (
    CompiledPriorBundle,
    EvalContractSnapshot,
    EvalExecutionContext,
    FrontierCandidate,
    FrontierSummary,
    GeneStateRef,
    InfluenceSummary,
    JsonValue,
    PosteriorSummary,
    QuerySuggestion,
    RankedCandidate,
    SessionContext,
    SessionFailure,
    SessionManifest,
    ValidAdapterConfig,
    ValidatedBeliefBatch,
    ValidationFailure,
    ValidEvalResult,
    to_json_value,
)
from autoclanker.bayes_layer.ux_artifacts import (
    build_belief_delta_summary,
    build_proposal_ledger,
)


def _load_payload(input_path: str | None) -> dict[str, object]:
    if input_path and input_path != "-":
        return load_serialized_payload(Path(input_path))
    return load_serialized_payload_from_text(sys.stdin.read())


def _load_init_belief_payload(args: argparse.Namespace) -> dict[str, object] | None:
    if args.ideas_json is not None:
        if args.beliefs_input is not None:
            raise ValidationFailure(
                "Use either --beliefs-input or --ideas-json, not both."
            )
        return load_inline_ideas_payload(args.ideas_json)
    if args.beliefs_input is not None:
        return _load_payload(args.beliefs_input)
    return None


def _load_adapter_config(config_path: str | None) -> ValidAdapterConfig:
    path = Path(config_path) if config_path else DEFAULT_ADAPTER_CONFIG_PATH
    return validate_adapter_config(load_serialized_payload(path), base_dir=path.parent)


def _registry_from_config(config: ValidAdapterConfig) -> GeneRegistry:
    return load_adapter(config).build_registry()


def _canonicalization_mode(args: argparse.Namespace) -> CanonicalizationMode | None:
    raw_mode = cast(str | None, getattr(args, "canonicalization_mode", None))
    return cast(CanonicalizationMode | None, raw_mode)


def _store(
    session_root: str | None, adapter_config: ValidAdapterConfig
) -> FilesystemSessionStore:
    return FilesystemSessionStore(root=session_root or adapter_config.session_root)


def _empty_beliefs(session_id: str, era_id: str) -> ValidatedBeliefBatch:
    context = SessionContext(session_id=session_id, era_id=era_id, user_profile="basic")
    return ValidatedBeliefBatch(
        session_context=context,
        beliefs=(),
        canonical_payload=cast(
            dict[str, JsonValue],
            to_json_value({"session_context": context, "beliefs": []}),
        ),
    )


def _empty_bundle(era_id: str) -> CompiledPriorBundle:
    return CompiledPriorBundle(
        era_id=era_id,
        main_effect_priors=(),
        pair_priors=(),
        feasibility_priors=(),
        vram_priors=(),
        hard_masks=(),
        preference_observations=(),
        candidate_generation_hints=(),
        linkage_hints=(),
        belief_previews=(),
    )


def _belief_fallback_context(args: argparse.Namespace) -> SessionContext | None:
    if args.era_id is None and args.session_id is None:
        return None
    if args.era_id is None:
        raise ValidationFailure(
            "--era-id is required when beginner ideas omit session_context."
        )
    return SessionContext(
        era_id=args.era_id,
        session_id=args.session_id,
        user_profile="basic",
    )


def _payload_digest(payload: dict[str, JsonValue]) -> str:
    rendered = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def _json_object(value: object) -> dict[str, JsonValue]:
    return cast(dict[str, JsonValue], to_json_value(value))


def _candidate_input_to_refs(
    payload: dict[str, object],
) -> tuple[tuple[str, tuple[GeneStateRef, ...]], ...]:
    raw_candidates = payload.get("candidates")
    if not isinstance(raw_candidates, list):
        raise ValidationFailure("Candidate payload must contain a 'candidates' list.")
    raw_candidate_items = cast(list[object], raw_candidates)
    parsed: list[tuple[str, tuple[GeneStateRef, ...]]] = []
    for index, raw_candidate in enumerate(raw_candidate_items, start=1):
        if not isinstance(raw_candidate, dict):
            raise ValidationFailure("Each candidate must be an object.")
        candidate_mapping = cast(dict[str, object], raw_candidate)
        candidate_id = require_safe_candidate_id(
            str(candidate_mapping.get("candidate_id", f"cand_input_{index:03d}"))
        )
        raw_genotype = candidate_mapping.get("genotype")
        if not isinstance(raw_genotype, list):
            raise ValidationFailure("Each candidate must provide a genotype list.")
        raw_genotype_items = cast(list[object], raw_genotype)
        genotype: list[GeneStateRef] = []
        for genotype_index, raw_ref in enumerate(raw_genotype_items, start=1):
            if not isinstance(raw_ref, dict):
                raise ValidationFailure("Genotype entries must be objects.")
            raw_ref_mapping = cast(dict[str, object], raw_ref)
            gene_id = raw_ref_mapping.get("gene_id")
            state_id = raw_ref_mapping.get("state_id")
            if not isinstance(gene_id, str) or not gene_id.strip():
                raise ValidationFailure(
                    f"Genotype entry {genotype_index} is missing a non-empty gene_id."
                )
            if not isinstance(state_id, str) or not state_id.strip():
                raise ValidationFailure(
                    f"Genotype entry {genotype_index} is missing a non-empty state_id."
                )
            genotype.append(
                GeneStateRef(
                    gene_id=gene_id.strip(),
                    state_id=state_id.strip(),
                )
            )
        parsed.append((candidate_id, tuple(genotype)))
    return tuple(parsed)


def _frontier_from_payload(payload: dict[str, object]) -> FrontierDocument:
    if "frontier_id" in payload or "default_family_id" in payload:
        return parse_frontier_payload(payload)
    raw_candidates = payload.get("candidates")
    if not isinstance(raw_candidates, list):
        raise ValidationFailure("Candidate payload must contain a 'candidates' list.")
    metadata_keys = {
        "family_id",
        "origin_kind",
        "parent_candidate_ids",
        "parent_belief_ids",
        "origin_query_ids",
        "notes",
        "budget_weight",
    }
    if any(
        isinstance(item, dict) and any(key in item for key in metadata_keys)
        for item in cast(list[object], raw_candidates)
    ):
        return parse_frontier_payload(payload)
    return frontier_from_candidate_pairs(_candidate_input_to_refs(payload))


def _load_frontier(
    candidates_input: str | None,
    *,
    registry: GeneRegistry,
    compiled: CompiledPriorBundle,
) -> FrontierDocument:
    if candidates_input is None:
        active_config = load_bayes_layer_config()
        pool = generate_candidate_pool(
            registry,
            compiled_priors=compiled,
            limit=active_config.candidate_pool.limit,
        )
        return frontier_from_candidate_pairs(pool.candidates)
    return _frontier_from_payload(_load_payload(candidates_input))


def _frontier_lookup(
    frontier: FrontierDocument,
) -> dict[str, FrontierCandidate]:
    return {candidate.candidate_id: candidate for candidate in frontier.candidates}


def _overlay_gated_registry(
    *,
    store: FilesystemSessionStore,
    manifest: SessionManifest,
    registry: GeneRegistry,
) -> GeneRegistry:
    """Apply the session surface overlay only when the manifest marks it active.

    Fail-closed read gate: the manifest's ``surface_overlay_active`` flag and
    the overlay artifact must agree. A stale overlay file surviving from a
    previous belief epoch is never silently applied, and a recorded overlay
    whose artifact is missing is never silently skipped — either mismatch is
    a session-state contradiction and refuses instead of reshaping the gene
    surface behind the manifest's back.
    """
    overlay = store.load_surface_overlay(manifest.session_id)
    if manifest.surface_overlay_active:
        if overlay is None:
            raise SessionFailure(
                f"Session {manifest.session_id!r} records an active surface "
                "overlay but the overlay artifact is missing; refusing to "
                "continue on a partial gene surface. Re-run `session init "
                "--force` with the original beliefs to rebuild it."
            )
        return registry.with_overlay(overlay)
    if overlay is not None:
        raise SessionFailure(
            f"Session {manifest.session_id!r} has a surface overlay artifact "
            "but the manifest does not mark one active; refusing to apply a "
            "stale overlay from a previous belief epoch. Re-run `session init "
            "--force` (which archives the stale artifact) or remove it."
        )
    return registry


def _load_active_beliefs_and_bundle(
    *,
    store: FilesystemSessionStore,
    manifest: SessionManifest,
    registry: GeneRegistry,
) -> tuple[ValidatedBeliefBatch, CompiledPriorBundle]:
    """Load stored beliefs and compile them against the caller's registry.

    ``registry`` must already be overlay-gated via ``_overlay_gated_registry``
    — this helper deliberately does not reload the overlay artifact, so there
    is exactly one place where overlay honesty is enforced.
    """
    if manifest.beliefs_status == "preview_pending":
        raise SessionFailure(
            "Beliefs were previewed but not applied. Run `autoclanker session apply-beliefs` with the preview digest."
        )
    if manifest.beliefs_status == "absent":
        return (
            _empty_beliefs(manifest.session_id, manifest.era_id),
            _empty_bundle(manifest.era_id),
        )
    beliefs = store.load_beliefs(manifest.session_id)
    compiled = compile_beliefs(
        beliefs,
        registry,
        EraState(era_id=manifest.era_id),
    )
    return beliefs, compiled


def _compute_summary(
    *,
    era_state: EraState,
    registry: GeneRegistry,
    observations: tuple[ValidEvalResult, ...],
    compiled: CompiledPriorBundle,
) -> PosteriorSummary:
    active_config = load_bayes_layer_config()
    started = time.perf_counter()
    objective = fit_objective_surrogate(
        observations,
        registry=registry,
        compiled_priors=compiled,
        era_state=era_state,
        config=active_config,
    )
    feasibility = fit_feasibility_surrogate(
        observations,
        registry=registry,
        compiled_priors=compiled,
        era_state=era_state,
        config=active_config,
    )
    pool = generate_candidate_pool(
        registry,
        compiled_priors=compiled,
        limit=active_config.candidate_pool.limit,
    )
    summary_masked_ids = masked_candidate_ids(
        pool.candidates,
        registry=registry,
        compiled_priors=compiled,
    )
    ranked = rank_candidates(
        pool.candidates,
        registry=registry,
        objective_posterior=objective,
        feasibility_posterior=feasibility,
        compiled_priors=compiled,
        config=active_config,
    )
    fit_runtime_ms = (time.perf_counter() - started) * 1000.0
    graph = build_posterior_graph(objective, compiled)
    acquisition_backend = (
        ranked[0].acquisition_backend
        if ranked
        else (
            "constrained_thompson_sampling"
            if (
                active_config.acquisition.kind == "constrained_thompson_sampling"
                and objective.backend == "exact_joint_linear"
                and objective.sampleable
            )
            else "optimistic_upper_confidence"
        )
    )
    main_feature_count = sum(
        1 for feature in objective.features if feature.target_kind == "main_effect"
    )
    pair_feature_count = sum(
        1 for feature in objective.features if feature.target_kind == "pair_effect"
    )
    acquisition_fallback_reason = (
        ranked[0].acquisition_fallback_reason if ranked else None
    )
    objective_excluded_observation_count = sum(
        1 for observation in observations if not objective_eligible(observation)
    )
    return PosteriorSummary(
        era_id=era_state.era_id,
        observation_count=objective.observation_count,
        aggregate_count=len({item.patch_hash for item in observations}),
        objective_baseline=objective.baseline_utility,
        valid_baseline=feasibility.baseline_valid_probability,
        top_features=objective.features[:8],
        top_candidates=ranked[:5],
        graph=graph,
        objective_backend=objective.backend,
        acquisition_backend=acquisition_backend,
        acquisition_fallback_reason=acquisition_fallback_reason,
        objective_sampleable=objective.sampleable,
        objective_effective_observation_count=objective.effective_observation_count,
        objective_feature_count=len(objective.features),
        objective_main_feature_count=main_feature_count,
        objective_pair_feature_count=pair_feature_count,
        objective_condition_number=objective.condition_number,
        objective_used_jitter=objective.used_jitter,
        objective_observation_noise=objective.observation_noise,
        objective_fallback_reason=objective.fallback_reason,
        objective_excluded_observation_count=objective_excluded_observation_count,
        objective_preference_row_count=objective.preference_row_count,
        pool_coverage=pool.coverage,
        pool_enumerated=pool.enumerated_count,
        pool_reachable=pool.reachable_count,
        masked_candidate_ids=summary_masked_ids,
        fit_runtime_ms=fit_runtime_ms,
        influence_summary=tuple(
            InfluenceSummary(
                source_belief_id=spec.source_belief_id,
                target_ref=spec.item.target_ref,
                summary=f"{spec.source_belief_id} contributes prior mass to {spec.item.target_ref}.",
            )
            for spec in compiled.all_items[:8]
        ),
    )


def _status_payload(
    *,
    store: FilesystemSessionStore,
    manifest: SessionManifest,
    adapter_config: ValidAdapterConfig,
) -> dict[str, JsonValue]:
    status, expected_contract, current_contract = normalized_session_status(
        store=store,
        session_id=manifest.session_id,
        adapter_config=adapter_config,
    )
    payload = cast(dict[str, JsonValue], to_json_value(status))
    if expected_contract is not None:
        payload["eval_contract"] = cast(
            dict[str, JsonValue], to_json_value(expected_contract)
        )
    if current_contract is not None:
        payload["current_eval_contract"] = cast(
            dict[str, JsonValue], to_json_value(current_contract)
        )
        payload["current_eval_contract_digest"] = current_contract.contract_digest
    return payload


def _actor() -> str:
    return os.environ.get("AUTOCLANKER_ACTOR") or os.environ.get("USER") or "unknown"


def _require_unchanged_eval_surface(
    *,
    adapter: EvalLoopAdapter,
    expected_contract: EvalContractSnapshot,
) -> None:
    current_contract = adapter.capture_eval_contract()
    current_mismatches = compare_eval_contracts(expected_contract, current_contract)
    if current_mismatches:
        raise SessionFailure(
            "Current evaluation surface drifted from the locked session contract: "
            + ", ".join(current_mismatches)
            + ". Re-lock intentionally with `session relock-contract`."
        )


def _genotype_identity(genotype: Sequence[GeneStateRef]) -> tuple[str, ...]:
    """Order-independent canonical key for a genotype.

    Candidate identity for the surrogate is the *set* of gene/state pairs;
    two orderings of the same pairs are the same candidate.
    """
    return tuple(sorted(ref.canonical_key for ref in genotype))


def _require_dedup_genotype_match(
    *,
    candidate_id: str,
    run_id: str,
    stored_genotype: Sequence[GeneStateRef],
    requested_genotype: Sequence[GeneStateRef],
) -> None:
    """Fail closed when a dedup hit reuses a candidate_id for new content.

    ``compute_run_id`` hashes ``candidate_id`` but not the genotype (its
    formula is sanctioned; changing it would invalidate every existing
    observation identity), so a caller that reuses an id under a different
    genotype — a caller mistake or positional-pool regeneration drift — would
    otherwise silently return the stored candidate's measurement as if it were
    the new one and skip the real evaluation. Observations already record
    ``intended_genotype``, so the aliasing is detectable at dedup time: refuse
    it with a recorded SessionFailure rather than certify wrong data, mirroring
    the fail-closed run_id posture (SPEC invariant 4).
    """
    stored_key = _genotype_identity(stored_genotype)
    requested_key = _genotype_identity(requested_genotype)
    if stored_key != requested_key:
        raise SessionFailure(
            f"candidate_id {candidate_id!r} was reused for a different genotype: "
            f"the observation stored under content-derived run_id {run_id} has "
            f"intended_genotype {list(stored_key)}, but this request supplies "
            f"{list(requested_key)}. Observation identity is content-derived from "
            "(session, candidate, seed, replication index, contract digest); a "
            "changed candidate must use a distinct candidate_id so its "
            "measurement is not aliased onto the reused id."
        )


def _require_response_echoes_request(
    *,
    result: ValidEvalResult,
    era_id: str,
    candidate: FrontierCandidate,
    seed: int,
    replication_index: int,
) -> None:
    """Fail closed when an adapter response lies about which run it measured.

    The execution path stamps the *request*-derived ``run_id`` onto whatever
    the adapter returns, so a response carrying a different era, candidate,
    seed, replication index, or intended genotype would persist an
    observation whose stored fields cannot recompute its own ``run_id`` and
    whose measurement is attributed to the wrong candidate — exactly the
    shape ``ingest-eval`` already refuses (SPEC invariant 4). Mirror that
    posture here: every identity field must echo the request, a mismatch is
    a recorded refusal naming each lying field, and nothing is appended.
    Genotype comparison is order-independent (``_genotype_identity``):
    candidate identity is the *set* of gene/state pairs.
    """
    mismatches: list[str] = []
    if result.era_id != era_id:
        mismatches.append(f"era_id (requested {era_id!r}, returned {result.era_id!r})")
    if result.candidate_id != candidate.candidate_id:
        mismatches.append(
            f"candidate_id (requested {candidate.candidate_id!r}, "
            f"returned {result.candidate_id!r})"
        )
    if result.seed != seed:
        mismatches.append(f"seed (requested {seed}, returned {result.seed})")
    if result.replication_index != replication_index:
        mismatches.append(
            f"replication_index (requested {replication_index}, "
            f"returned {result.replication_index})"
        )
    requested_genotype = _genotype_identity(candidate.genotype)
    returned_genotype = _genotype_identity(result.intended_genotype)
    if requested_genotype != returned_genotype:
        mismatches.append(
            f"intended_genotype (requested {list(requested_genotype)}, "
            f"returned {list(returned_genotype)})"
        )
    if mismatches:
        raise SessionFailure(
            "Adapter response did not echo the requested run identity: "
            + "; ".join(mismatches)
            + ". Observation identity is content-derived from (session, "
            "candidate, seed, replication index, contract digest) — SPEC "
            "invariant 4 — so a response measured for a different identity "
            "is refused rather than appended under the request's run_id."
        )


def _append_hardened_eval_result(
    *,
    store: FilesystemSessionStore,
    manifest: SessionManifest,
    adapter_config: ValidAdapterConfig,
    candidate: FrontierCandidate,
    seed: int,
    replication_index: int,
    verify_current_surface: bool = True,
    record_run_id: str | None = None,
) -> tuple[ValidEvalResult, bool]:
    """Execute one candidate and append its hardened observation.

    Returns ``(observation, deduplicated)``: when an observation with the
    same content-derived ``run_id`` already exists, the existing observation
    is returned unchanged, nothing is executed, and nothing is appended.
    The dedup membership check and the append are one atomic operation
    under the observations-file advisory lock
    (``append_observation_if_absent``), so concurrent executors racing the
    same ``run_id`` can never both append.

    ``record_run_id`` is an optional caller-supplied idempotency key stamped
    onto the persisted eval-run record; it never participates in observation
    identity, which stays content-derived via ``compute_run_id``. It is
    persisted even when observation dedup fires, so a retry after a crash
    between the observation append and the record write still takes the
    replay path.

    ``verify_current_surface`` governs only the pre-execution drift check
    (``run-frontier`` hoists one preflight for the whole batch). The
    post-execution recheck below is unconditional: every executed candidate
    re-verifies the surface before its observation is appended, so a surface
    mutated *during* evaluation is refused rather than stamped as locked.
    """
    adapter = load_adapter(adapter_config)
    expected_contract = store.load_eval_contract(manifest.session_id)
    if expected_contract is None:
        # A fresh capture cannot drift from itself.
        expected_contract = adapter.capture_eval_contract()
    elif verify_current_surface:
        _require_unchanged_eval_surface(
            adapter=adapter,
            expected_contract=expected_contract,
        )
    run_id = compute_run_id(
        session_id=manifest.session_id,
        candidate_id=candidate.candidate_id,
        seed=seed,
        replication_index=replication_index,
        contract_digest=expected_contract.contract_digest,
    )
    for observation in store.read_observations(manifest.session_id):
        if observation.run_id == run_id:
            # Fail closed if the reused id names a different candidate: the
            # run_id hashes candidate_id but not the genotype, so a changed
            # candidate under a reused id would otherwise be silently skipped
            # and the stored candidate's measurement returned in its place.
            _require_dedup_genotype_match(
                candidate_id=candidate.candidate_id,
                run_id=run_id,
                stored_genotype=observation.intended_genotype,
                requested_genotype=candidate.genotype,
            )
            # Dedup still persists the caller's replay key: without this a
            # retry after a crash between the observation append and the
            # eval-run record write could never take the replay path.
            _write_eval_run_record(
                store=store,
                session_id=manifest.session_id,
                candidate=candidate,
                result=observation,
                record_run_id=record_run_id,
            )
            return observation, True
    with (
        isolated_execution_workspace(expected_contract) as (
            isolation_mode,
            workspace_root,
        ),
        measured_execution_window(expected_contract) as measurement,
    ):
        result = adapter.evaluate_candidate(
            era_id=manifest.era_id,
            candidate_id=candidate.candidate_id,
            genotype=candidate.genotype,
            seed=seed,
            replication_index=replication_index,
            execution_context=EvalExecutionContext(
                session_id=manifest.session_id,
                era_id=manifest.era_id,
                contract=expected_contract,
                isolation_mode=isolation_mode,
                workspace_root=workspace_root,
                seed=seed,
                replication_index=replication_index,
                measurement_mode=measurement.measurement_mode,
                stabilization_mode=measurement.stabilization_mode,
                lease_scope=measurement.lease_scope,
            ),
        )
        # Refuse a lying response before hardening stamps the request-derived
        # run_id onto it: a mismatched echo must never become an observation.
        _require_response_echoes_request(
            result=result,
            era_id=manifest.era_id,
            candidate=candidate,
            seed=seed,
            replication_index=replication_index,
        )
        hardened = replace(
            hardened_eval_result(
                result,
                contract=expected_contract,
                isolation_mode=isolation_mode,
                workspace_root=workspace_root,
                measurement=measurement,
            ),
            run_id=run_id,
            metric_provenance=effective_metric_provenance(result),
        )
    # The pre-execution check cannot see a surface mutated *while* the
    # adapter ran (candidate/adapter-controlled code executes arbitrary
    # gates), so re-verify before the append: a mid-evaluation mutation is
    # a recorded refusal here, never an observation stamped with the stale
    # locked contract. This runs even when the caller skipped the preflight
    # (run-frontier's batch loop), so each candidate's post-check also
    # shields the next candidate's execution.
    _require_unchanged_eval_surface(
        adapter=adapter,
        expected_contract=expected_contract,
    )
    # Write paths validate strictly before appending (the session-store
    # quarantine only shields reads from historical corruption): an
    # adapter-produced result that cannot round-trip through the eval-result
    # schema is a recorded validation failure here, never a "valid" line
    # that silently vanishes into quarantine on the next read.
    validate_eval_result(cast("dict[str, object]", to_json_value(hardened)))
    stored, deduplicated = store.append_observation_if_absent(
        manifest.session_id, hardened
    )
    if deduplicated:
        # A concurrent executor won the append race: append_observation_if_absent
        # dedups on run_id alone (never genotype), so a different-genotype writer
        # that also cleared the pre-read gate would otherwise be silently aliased
        # onto the winner's measurement. The sequential dedup branch above and the
        # ingest path both recheck genotype here; mirror it so the fail-closed
        # guarantee (SPEC invariant 4) holds under concurrency too.
        _require_dedup_genotype_match(
            candidate_id=candidate.candidate_id,
            run_id=run_id,
            stored_genotype=stored.intended_genotype,
            requested_genotype=candidate.genotype,
        )
    _write_eval_run_record(
        store=store,
        session_id=manifest.session_id,
        candidate=candidate,
        result=stored,
        record_run_id=record_run_id,
        # A concurrent executor won the append race: keep its observation
        # authoritative and only persist a record to carry the replay key.
        skip_without_run_id=deduplicated,
    )
    return stored, deduplicated


def _write_eval_run_record(
    *,
    store: FilesystemSessionStore,
    session_id: str,
    candidate: FrontierCandidate,
    result: ValidEvalResult,
    record_run_id: str | None,
    skip_without_run_id: bool = True,
) -> None:
    """Persist the eval-run record consumed by ``next --run-id`` replay.

    Replay-keyed records are stored under a filename derived from the
    caller's ``run_id`` (see ``write_eval_run_record``), so distinct replay
    keys for the same candidate coexist — a newer key never evicts an older
    one, keeping every previously recorded key replayable as documented.
    When ``skip_without_run_id`` is true and there is no caller-supplied
    replay key, nothing is written — a deduplicated keyless re-run must not
    clobber the candidate's existing record.
    """
    if record_run_id is None and skip_without_run_id:
        return
    record_payload: dict[str, JsonValue] = {
        "candidate": cast(dict[str, JsonValue], to_json_value(candidate)),
        "result": cast(dict[str, JsonValue], to_json_value(result)),
    }
    if record_run_id is not None:
        record_payload["run_id"] = record_run_id
    store.write_eval_run_record(
        session_id,
        candidate_id=candidate.candidate_id,
        payload=record_payload,
        run_id=record_run_id,
    )


def _suggest_from_frontier(
    *,
    store: FilesystemSessionStore,
    manifest: SessionManifest,
    registry: GeneRegistry,
    beliefs: ValidatedBeliefBatch,
    compiled: CompiledPriorBundle,
    frontier: FrontierDocument,
    observations: tuple[ValidEvalResult, ...],
) -> tuple[tuple[RankedCandidate, ...], tuple[QuerySuggestion, ...], FrontierSummary]:
    active_config = load_bayes_layer_config()
    era_state = EraState(
        era_id=manifest.era_id,
        observation_count=len(observations),
    )
    objective = fit_objective_surrogate(
        observations,
        registry=registry,
        compiled_priors=compiled,
        era_state=era_state,
        config=active_config,
    )
    feasibility = fit_feasibility_surrogate(
        observations,
        registry=registry,
        compiled_priors=compiled,
        era_state=era_state,
        config=active_config,
    )
    ranked = rank_candidates(
        frontier_candidates_payload(frontier),
        registry=registry,
        objective_posterior=objective,
        feasibility_posterior=feasibility,
        compiled_priors=compiled,
        frontier_candidates=_frontier_lookup(frontier),
        config=active_config,
    )
    queries = suggest_queries(
        objective,
        beliefs=beliefs,
        ranked_candidates=ranked,
        config=active_config,
    )
    frontier_summary = summarize_frontier(
        frontier,
        ranked_candidates=ranked[:8],
        queries=queries,
    )
    ranked_payload = tuple(_json_object(item) for item in ranked[:8])
    store.write_query_artifact(
        manifest.session_id,
        ranked_candidates=ranked_payload,
        queries=queries,
        frontier_summary=frontier_summary,
    )
    store.write_frontier_status(manifest.session_id, frontier_summary)
    return ranked[:8], queries, frontier_summary


def _proposal_artifact_refs(
    store: FilesystemSessionStore,
    session_id: str,
) -> dict[str, str]:
    artifact_paths = store.status(session_id).artifact_paths
    return {
        key: artifact_paths[key]
        for key in (
            "posterior_summary",
            "belief_delta_summary",
            "query",
            "frontier_status",
            "commit_decision",
            "results_markdown",
        )
    }


def handle_init(args: argparse.Namespace) -> dict[str, JsonValue]:
    adapter_config = _load_adapter_config(args.adapter_config)
    adapter = load_adapter(adapter_config)
    probe = adapter.probe()
    if not probe.available:
        raise SessionFailure(probe.detail)
    registry = adapter.build_registry()
    store = _store(args.session_root, adapter_config)
    beliefs: ValidatedBeliefBatch | None = None
    preview_payload: dict[str, JsonValue] | None = None
    preview_digest: str | None = None
    belief_payload = _load_init_belief_payload(args)
    canonicalization_summary_payload: dict[str, JsonValue] | None = None
    surface_overlay_payload: dict[str, JsonValue] | None = None
    canonicalization_model = load_canonicalization_model(
        cast(str | None, getattr(args, "canonicalization_model", None))
    )
    effective_canonicalization_mode = default_canonicalization_mode(
        requested_mode=_canonicalization_mode(args),
        model=canonicalization_model,
    )
    if belief_payload is not None:
        outcome = canonicalize_belief_input(
            belief_payload,
            fallback_session_context=_belief_fallback_context(args),
            registry=registry,
            mode=effective_canonicalization_mode,
            model=canonicalization_model,
        )
        beliefs = outcome.beliefs
        registry = outcome.registry
        if outcome.summary is not None:
            canonicalization_summary_payload = cast(
                dict[str, JsonValue], to_json_value(outcome.summary)
            )
        surface_overlay_payload = outcome.surface_overlay_payload
    session_id = args.session_id or (
        beliefs.session_context.session_id if beliefs else None
    )
    era_id = args.era_id or (beliefs.session_context.era_id if beliefs else None)
    if session_id is None or era_id is None:
        raise ValidationFailure(
            "session init requires a session id and era id, directly or via beliefs."
        )
    # Intake validation: the store's session_path re-checks defensively, but
    # rejecting here fails a traversal/absolute id before any store call.
    require_safe_session_id(session_id)
    reinitializing = store.manifest_exists(session_id)
    if reinitializing and not bool(getattr(args, "force", False)):
        raise SessionFailure(
            f"Session {session_id!r} already exists at "
            f"{store.session_path(session_id)}; re-run with --force to "
            "re-initialize (existing observations are archived), or use "
            "`session relock-contract` to refresh the locked contract in place."
        )
    previous_contract_digest: str | None = None
    if reinitializing:
        try:
            previous_contract_digest = store.load_manifest(
                session_id
            ).eval_contract_digest
        except (SessionFailure, ValidationFailure):
            previous_contract_digest = None
    eval_contract = adapter.capture_eval_contract()
    if beliefs is not None:
        preview = preview_compiled_beliefs(beliefs, registry, EraState(era_id=era_id))
        preview_payload = cast(dict[str, JsonValue], to_json_value(preview))
        preview_digest = _payload_digest(preview_payload)
    manifest = SessionManifest(
        session_id=session_id,
        era_id=era_id,
        adapter_kind=adapter_config.kind,
        adapter_execution_mode=str(
            (probe.metadata or {}).get("execution_mode", adapter_config.mode)
        ),
        session_root=str(store.root),
        created_at=datetime.now(tz=UTC).isoformat(),
        preview_required=load_bayes_layer_config().interface_preview_required,
        beliefs_status="preview_pending" if beliefs is not None else "absent",
        preview_digest=preview_digest,
        compiled_priors_active=False,
        user_profile=beliefs.session_context.user_profile if beliefs else None,
        canonicalization_mode=(
            effective_canonicalization_mode
            if beliefs is not None
            and belief_payload is not None
            and "ideas" in belief_payload
            else None
        ),
        surface_overlay_active=surface_overlay_payload is not None,
        eval_contract_digest=eval_contract.contract_digest,
        eval_contract_required=True,
        workspace_snapshot_mode=eval_contract.workspace_snapshot_mode,
    )
    archived: ArchivedSessionEvidence | None = None
    if reinitializing:
        # Evidence archival and the fresh-manifest install are one atomic
        # step under the store's observations write lock: an eval in flight
        # from the previous era can never append between the rename and the
        # era flip — its append re-reads the manifest under the same lock
        # and is refused (R7-04).
        archived = store.reinitialize_session(manifest)
        store.append_contract_event(
            session_id,
            {
                "event": "force_reinit",
                "archived_observations": archived.observation_count,
                "archived_artifacts": list(archived.archived_artifacts),
                "previous_contract_digest": previous_contract_digest,
                "new_contract_digest": eval_contract.contract_digest,
                "at": datetime.now(tz=UTC).isoformat(),
                "actor": _actor(),
            },
        )
    else:
        store.init_session(manifest)
    store.write_eval_contract(session_id, eval_contract)
    store.write_surface_snapshot(
        session_id,
        {
            "registry": cast(dict[str, JsonValue], to_json_value(registry.to_dict())),
            "surface_summary": cast(
                dict[str, JsonValue], to_json_value(registry.surface_summary())
            ),
            "eval_contract": cast(dict[str, JsonValue], to_json_value(eval_contract)),
        },
    )
    if beliefs is not None and preview_payload is not None:
        store.write_beliefs(session_id, beliefs)
        store.write_preview(session_id, preview_payload)
        if surface_overlay_payload is not None:
            store.write_surface_overlay(session_id, surface_overlay_payload)
        if canonicalization_summary_payload is not None:
            store.write_canonicalization_summary(
                session_id,
                canonicalization_summary_payload,
            )
    payload = _status_payload(
        store=store,
        manifest=manifest,
        adapter_config=adapter_config,
    )
    if canonicalization_summary_payload is not None:
        payload["canonicalization_summary"] = canonicalization_summary_payload
    if surface_overlay_payload is not None:
        payload["surface_overlay"] = surface_overlay_payload
    if archived is not None:
        # Mirror of the force_reinit provenance event: the caller sees exactly
        # which stale artifacts were renamed aside, without reading the log.
        payload["force_reinit"] = {
            "archived_observations": archived.observation_count,
            "archived_artifacts": list(archived.archived_artifacts),
            "previous_contract_digest": previous_contract_digest,
        }
    return payload


def handle_apply_beliefs(args: argparse.Namespace) -> dict[str, JsonValue]:
    adapter_config = _load_adapter_config(args.adapter_config)
    store = _store(args.session_root, adapter_config)
    manifest = store.load_manifest(args.session_id)
    if manifest.beliefs_status == "absent":
        raise SessionFailure(
            f"Session {args.session_id!r} does not have stored beliefs."
        )
    preview_digest = manifest.preview_digest
    if preview_digest is None:
        raise SessionFailure(
            f"Session {args.session_id!r} did not record a preview digest."
        )
    if args.preview_digest != preview_digest:
        raise SessionFailure(
            "Preview digest mismatch. Re-run `autoclanker session status` and apply the recorded digest."
        )
    registry = _overlay_gated_registry(
        store=store,
        manifest=manifest,
        registry=_registry_from_config(adapter_config),
    )
    beliefs = store.load_beliefs(args.session_id)
    compiled = compile_beliefs(
        beliefs,
        registry,
        EraState(era_id=manifest.era_id),
    )
    # The compiled-priors install and the manifest flip are one critical
    # section under the session's observations write lock — the same lock
    # forced re-init holds for its archival + fresh-manifest install. The
    # store re-reads the manifest inside it and refuses fail-closed when the
    # era or preview digest changed (a `session init --force` completed
    # mid-apply), so this handler can never round-trip its stale manifest
    # snapshot back over the fresh session (R8-01).
    updated_manifest = store.install_compiled_priors(
        args.session_id,
        cast(dict[str, JsonValue], to_json_value(compiled)),
        expected_era_id=manifest.era_id,
        expected_preview_digest=preview_digest,
    )
    return _status_payload(
        store=store,
        manifest=updated_manifest,
        adapter_config=adapter_config,
    )


def handle_ingest_eval(args: argparse.Namespace) -> dict[str, JsonValue]:
    adapter_config = _load_adapter_config(args.adapter_config)
    store = _store(args.session_root, adapter_config)
    manifest = store.load_manifest(args.session_id)
    result = validate_eval_result(_load_payload(args.input))
    if result.era_id != manifest.era_id:
        raise SessionFailure(
            f"Eval result era {result.era_id!r} did not match session era {manifest.era_id!r}."
        )
    if manifest.eval_contract_required:
        expected_contract = store.load_eval_contract(args.session_id)
        if expected_contract is None:
            raise SessionFailure(
                f"Session {args.session_id!r} requires an eval contract, but none was stored."
            )
        if result.eval_contract is None:
            raise SessionFailure(
                "Eval result did not include eval_contract for this hardened session."
            )
        mismatches = compare_eval_contracts(expected_contract, result.eval_contract)
        if mismatches:
            raise SessionFailure(
                "Eval result contract did not match the locked session contract: "
                + ", ".join(mismatches)
            )
        _require_unchanged_eval_surface(
            adapter=load_adapter(adapter_config),
            expected_contract=expected_contract,
        )
    # Observation identity is always content-derived (SPEC invariant 4): a
    # caller-supplied run_id is only accepted when it matches the identity
    # recomputed from the result's own fields, so a spoofed key can never
    # split one measurement into two observations or collide two distinct
    # measurements into one.
    run_id = compute_run_id(
        session_id=manifest.session_id,
        candidate_id=result.candidate_id,
        seed=result.seed,
        replication_index=result.replication_index,
        contract_digest=(
            "none"
            if result.eval_contract is None
            else result.eval_contract.contract_digest
        ),
    )
    if result.run_id is not None and result.run_id != run_id:
        raise SessionFailure(
            f"Eval result run_id {result.run_id!r} did not match the "
            f"content-derived identity {run_id!r} for this session. "
            "Observation identity is always derived from (session, candidate, "
            "seed, replication index, contract digest); omit run_id to let "
            "ingest derive it."
        )
    result = replace(result, run_id=run_id)
    # Every newly appended observation carries its metric provenance
    # explicitly; the derived value preserves legacy payload semantics.
    result = replace(result, metric_provenance=effective_metric_provenance(result))
    # Membership check and append are one atomic operation under the
    # observations-file lock, so concurrent ingests of the same run_id can
    # never both append.
    stored, deduplicated = store.append_observation_if_absent(args.session_id, result)
    if deduplicated:
        # The run_id hashes candidate_id but not the genotype, so an ingest
        # that reuses (candidate, seed, replication, contract) with a changed
        # genotype would otherwise be silently absorbed as a dedup and the
        # stored candidate's measurement kept. Fail closed on that aliasing,
        # mirroring the run-eval dedup path.
        _require_dedup_genotype_match(
            candidate_id=result.candidate_id,
            run_id=run_id,
            stored_genotype=stored.intended_genotype,
            requested_genotype=result.intended_genotype,
        )
    return {
        "session_id": args.session_id,
        "observation_count": len(store.read_observations(args.session_id)),
        "patch_hash": result.patch_hash,
        "run_id": run_id,
        "deduplicated": deduplicated,
    }


def handle_relock_contract(args: argparse.Namespace) -> dict[str, JsonValue]:
    adapter_config = _load_adapter_config(args.adapter_config)
    store = _store(args.session_root, adapter_config)
    manifest = store.load_manifest(args.session_id)
    stored_contract = store.load_eval_contract(args.session_id)
    previous_digest = manifest.eval_contract_digest or (
        None if stored_contract is None else stored_contract.contract_digest
    )
    current_contract = load_adapter(adapter_config).capture_eval_contract()
    # Same critical-section rule as apply-beliefs (R8-01): the eval-contract
    # install + manifest digest flip re-read the manifest under the
    # observations write lock and fail closed when the session was
    # re-initialized mid-relock, instead of writing this handler's stale
    # manifest snapshot back over the fresh era. The relock provenance event
    # is appended only after the install succeeds, so a refused relock never
    # records a relock that did not happen.
    updated_manifest = store.install_relocked_contract(
        args.session_id,
        current_contract,
        expected_era_id=manifest.era_id,
    )
    store.append_contract_event(
        args.session_id,
        {
            "event": "relock",
            "previous_digest": previous_digest,
            "new_digest": current_contract.contract_digest,
            "reason": args.reason,
            "at": datetime.now(tz=UTC).isoformat(),
            "actor": _actor(),
        },
    )
    payload = _status_payload(
        store=store,
        manifest=updated_manifest,
        adapter_config=adapter_config,
    )
    payload["previous_digest"] = previous_digest
    payload["new_digest"] = current_contract.contract_digest
    payload["changed"] = previous_digest != current_contract.contract_digest
    return payload


def handle_fit(args: argparse.Namespace) -> dict[str, JsonValue]:
    adapter_config = _load_adapter_config(args.adapter_config)
    store = _store(args.session_root, adapter_config)
    manifest = store.load_manifest(args.session_id)
    registry = _overlay_gated_registry(
        store=store,
        manifest=manifest,
        registry=_registry_from_config(adapter_config),
    )
    observations = store.read_observations(args.session_id)
    beliefs, compiled = _load_active_beliefs_and_bundle(
        store=store,
        manifest=manifest,
        registry=registry,
    )
    del beliefs
    era_state = EraState(
        era_id=manifest.era_id,
        observation_count=len(observations),
    )
    summary = _compute_summary(
        era_state=era_state,
        registry=registry,
        observations=observations,
        compiled=compiled,
    )
    store.write_posterior_summary(args.session_id, summary)
    store.write_belief_delta_summary(
        args.session_id,
        build_belief_delta_summary(
            compiled=compiled,
            summary=summary,
        ),
    )
    store.write_influence_summary(
        args.session_id,
        payload={
            "influence_summary": cast(
                list[JsonValue], to_json_value(summary.influence_summary)
            )
        },
    )
    report_artifacts = render_session_report_bundle(
        store=store,
        session_id=args.session_id,
        manifest=manifest,
        adapter_config=adapter_config,
        compiled=compiled,
        observations=observations,
        summary=summary,
    )
    payload = cast(dict[str, JsonValue], to_json_value(summary))
    payload["report_artifacts"] = cast(
        dict[str, JsonValue], to_json_value(report_artifacts)
    )
    return payload


def handle_suggest(args: argparse.Namespace) -> dict[str, JsonValue]:
    adapter_config = _load_adapter_config(args.adapter_config)
    store = _store(args.session_root, adapter_config)
    manifest = store.load_manifest(args.session_id)
    registry = _overlay_gated_registry(
        store=store,
        manifest=manifest,
        registry=_registry_from_config(adapter_config),
    )
    observations = store.read_observations(args.session_id)
    beliefs, compiled = _load_active_beliefs_and_bundle(
        store=store,
        manifest=manifest,
        registry=registry,
    )
    frontier = _load_frontier(
        args.candidates_input,
        registry=registry,
        compiled=compiled,
    )
    ranked, queries, frontier_summary = _suggest_from_frontier(
        store=store,
        manifest=manifest,
        registry=registry,
        beliefs=beliefs,
        compiled=compiled,
        frontier=frontier,
        observations=observations,
    )
    summary = _compute_summary(
        era_state=EraState(
            era_id=manifest.era_id,
            observation_count=len(observations),
        ),
        registry=registry,
        observations=observations,
        compiled=compiled,
    )
    store.write_posterior_summary(args.session_id, summary)
    store.write_belief_delta_summary(
        args.session_id,
        build_belief_delta_summary(
            compiled=compiled,
            summary=summary,
            frontier_summary=frontier_summary,
            ranked_candidates=ranked,
        ),
    )
    store.write_proposal_ledger(
        args.session_id,
        build_proposal_ledger(
            session_id=args.session_id,
            era_id=manifest.era_id,
            ranked_candidates=ranked,
            frontier_summary=frontier_summary,
            decision=None,
            previous=store.load_proposal_ledger(args.session_id),
            artifact_refs=_proposal_artifact_refs(store, args.session_id),
        ),
    )
    report_artifacts = render_session_report_bundle(
        store=store,
        session_id=args.session_id,
        manifest=manifest,
        adapter_config=adapter_config,
        compiled=compiled,
        observations=observations,
        summary=summary,
        ranked_candidates=ranked[:8],
        queries=queries,
    )
    return {
        "session_id": args.session_id,
        "ranked_candidates": cast(list[JsonValue], to_json_value(ranked)),
        "queries": cast(list[JsonValue], to_json_value(queries)),
        "frontier_summary": cast(dict[str, JsonValue], to_json_value(frontier_summary)),
        "influence_summary": cast(
            list[JsonValue],
            to_json_value(
                tuple(
                    {
                        "candidate_id": item.candidate_id,
                        "influence_summary": item.influence_summary,
                    }
                    for item in ranked[:8]
                )
            ),
        ),
        "report_artifacts": cast(dict[str, JsonValue], to_json_value(report_artifacts)),
    }


def handle_run_eval(args: argparse.Namespace) -> dict[str, JsonValue]:
    adapter_config = _load_adapter_config(args.adapter_config)
    store = _store(args.session_root, adapter_config)
    manifest = store.load_manifest(args.session_id)
    raw_payload = _load_payload(args.candidate_input)
    frontier = _frontier_from_payload(
        raw_payload if "candidates" in raw_payload else {"candidates": [raw_payload]}
    )
    if len(frontier.candidates) != 1:
        raise ValidationFailure("run-eval requires exactly one candidate.")
    candidate = frontier.candidates[0]
    result, deduplicated = _append_hardened_eval_result(
        store=store,
        manifest=manifest,
        adapter_config=adapter_config,
        candidate=candidate,
        seed=args.seed,
        replication_index=args.replication_index,
    )
    return {
        "session_id": args.session_id,
        "result": cast(dict[str, JsonValue], to_json_value(result)),
        "observation_count": len(store.read_observations(args.session_id)),
        "run_id": result.run_id,
        "deduplicated": deduplicated,
    }


def handle_run_frontier(args: argparse.Namespace) -> dict[str, JsonValue]:
    adapter_config = _load_adapter_config(args.adapter_config)
    store = _store(args.session_root, adapter_config)
    manifest = store.load_manifest(args.session_id)
    registry = _overlay_gated_registry(
        store=store,
        manifest=manifest,
        registry=_registry_from_config(adapter_config),
    )
    beliefs, compiled = _load_active_beliefs_and_bundle(
        store=store,
        manifest=manifest,
        registry=registry,
    )
    frontier = _frontier_from_payload(_load_payload(args.frontier_input))
    # Batch preflight: refuse up front when the surface has already drifted,
    # before any candidate executes. It is not the only check — every
    # executed candidate re-verifies the surface *after* its adapter run and
    # before its append (see _append_hardened_eval_result), so a benchmark
    # mutated mid-batch is refused instead of being stamped as locked. Only
    # the redundant per-candidate *pre*-execution check is skipped below:
    # each candidate's post-check already shields the next one's execution.
    expected_contract = store.load_eval_contract(args.session_id)
    if expected_contract is not None:
        _require_unchanged_eval_surface(
            adapter=load_adapter(adapter_config),
            expected_contract=expected_contract,
        )
    results: list[ValidEvalResult] = []
    for index, candidate in enumerate(frontier.candidates):
        result, _deduplicated = _append_hardened_eval_result(
            store=store,
            manifest=manifest,
            adapter_config=adapter_config,
            candidate=candidate,
            seed=args.seed_base + index,
            replication_index=0,
            verify_current_surface=False,
        )
        results.append(result)
    observations = store.read_observations(args.session_id)
    ranked, queries, frontier_summary = _suggest_from_frontier(
        store=store,
        manifest=manifest,
        registry=registry,
        beliefs=beliefs,
        compiled=compiled,
        frontier=frontier,
        observations=observations,
    )
    return {
        "session_id": args.session_id,
        "results": cast(list[JsonValue], to_json_value(tuple(results))),
        "ranked_candidates": cast(list[JsonValue], to_json_value(ranked)),
        "queries": cast(list[JsonValue], to_json_value(queries)),
        "frontier_summary": cast(dict[str, JsonValue], to_json_value(frontier_summary)),
    }


def _replayable_eval_run_record(
    store: FilesystemSessionStore,
    session_id: str,
    run_id: str,
) -> dict[str, JsonValue] | None:
    for record in store.load_eval_run_records(session_id):
        if record.get("run_id") == run_id:
            return record
    return None


def handle_next(args: argparse.Namespace) -> dict[str, JsonValue]:
    adapter_config = _load_adapter_config(args.adapter_config)
    store = _store(args.session_root, adapter_config)
    manifest = store.load_manifest(args.session_id)
    registry = _overlay_gated_registry(
        store=store,
        manifest=manifest,
        registry=_registry_from_config(adapter_config),
    )
    # Preview-then-apply is enforced before anything else happens: a
    # preview_pending session fails here exactly like fit/suggest would.
    beliefs, compiled = _load_active_beliefs_and_bundle(
        store=store,
        manifest=manifest,
        registry=registry,
    )
    step_run_id = cast(str | None, args.run_id) or None
    if step_run_id is not None:
        replayed_record = _replayable_eval_run_record(
            store, args.session_id, step_run_id
        )
        if replayed_record is not None:
            return {
                "session_id": args.session_id,
                "run_id": step_run_id,
                "selected_candidate": replayed_record.get("candidate"),
                "result": replayed_record.get("result"),
                "observation_count": len(store.read_observations(args.session_id)),
                "evaluated": False,
                "replayed": True,
            }
    observations = store.read_observations(args.session_id)
    frontier = _load_frontier(
        args.candidates_input,
        registry=registry,
        compiled=compiled,
    )
    ranked, queries, frontier_summary = _suggest_from_frontier(
        store=store,
        manifest=manifest,
        registry=registry,
        beliefs=beliefs,
        compiled=compiled,
        frontier=frontier,
        observations=observations,
    )
    if not ranked:
        raise SessionFailure("Frontier produced no ranked candidates.")
    selected = ranked[0]
    candidate = _frontier_lookup(frontier)[selected.candidate_id]
    payload: dict[str, JsonValue] = {
        "session_id": args.session_id,
        "selected_candidate": cast(dict[str, JsonValue], to_json_value(selected)),
        "ranked_candidates": cast(list[JsonValue], to_json_value(ranked)),
        "queries": cast(list[JsonValue], to_json_value(queries)),
        "frontier_summary": cast(dict[str, JsonValue], to_json_value(frontier_summary)),
        "replayed": False,
    }
    if args.dry_run:
        payload["evaluated"] = False
        payload["observation_count"] = len(observations)
        return payload
    result, deduplicated = _append_hardened_eval_result(
        store=store,
        manifest=manifest,
        adapter_config=adapter_config,
        candidate=candidate,
        seed=args.seed,
        replication_index=args.replication_index,
        record_run_id=step_run_id,
    )
    observations = store.read_observations(args.session_id)
    era_state = EraState(
        era_id=manifest.era_id,
        observation_count=len(observations),
    )
    summary = _compute_summary(
        era_state=era_state,
        registry=registry,
        observations=observations,
        compiled=compiled,
    )
    store.write_posterior_summary(args.session_id, summary)
    store.write_belief_delta_summary(
        args.session_id,
        build_belief_delta_summary(
            compiled=compiled,
            summary=summary,
        ),
    )
    store.write_influence_summary(
        args.session_id,
        payload={
            "influence_summary": cast(
                list[JsonValue], to_json_value(summary.influence_summary)
            )
        },
    )
    report_artifacts = render_session_report_bundle(
        store=store,
        session_id=args.session_id,
        manifest=manifest,
        adapter_config=adapter_config,
        compiled=compiled,
        observations=observations,
        summary=summary,
    )
    payload["result"] = cast(dict[str, JsonValue], to_json_value(result))
    payload["run_id"] = result.run_id
    payload["deduplicated"] = deduplicated
    payload["observation_count"] = len(observations)
    payload["evaluated"] = True
    payload["report_artifacts"] = cast(
        dict[str, JsonValue], to_json_value(report_artifacts)
    )
    return payload


def handle_frontier_status(args: argparse.Namespace) -> dict[str, JsonValue]:
    adapter_config = _load_adapter_config(args.adapter_config)
    store = _store(args.session_root, adapter_config)
    manifest = store.load_manifest(args.session_id)
    frontier_summary = store.load_frontier_status(args.session_id)
    payload = _status_payload(
        store=store,
        manifest=manifest,
        adapter_config=adapter_config,
    )
    payload["frontier_summary"] = to_json_value(
        frontier_summary
        or FrontierSummary(
            frontier_id="frontier_default",
            candidate_count=0,
            family_count=0,
            family_representatives=(),
            dropped_family_reasons={},
            pending_queries=(),
            pending_merge_suggestions=(),
            budget_allocations={},
        )
    )
    return payload


def handle_recommend_commit(args: argparse.Namespace) -> dict[str, JsonValue]:
    adapter_config = _load_adapter_config(args.adapter_config)
    store = _store(args.session_root, adapter_config)
    manifest = store.load_manifest(args.session_id)
    registry = _overlay_gated_registry(
        store=store,
        manifest=manifest,
        registry=_registry_from_config(adapter_config),
    )
    observations = store.read_observations(args.session_id)
    _beliefs, compiled = _load_active_beliefs_and_bundle(
        store=store,
        manifest=manifest,
        registry=registry,
    )
    era_state = EraState(
        era_id=manifest.era_id,
        observation_count=len(observations),
    )
    objective = fit_objective_surrogate(
        observations,
        registry=registry,
        compiled_priors=compiled,
        era_state=era_state,
    )
    feasibility = fit_feasibility_surrogate(
        observations,
        registry=registry,
        compiled_priors=compiled,
        era_state=era_state,
    )
    active_config = load_bayes_layer_config()
    pool = generate_candidate_pool(
        registry,
        compiled_priors=compiled,
        limit=active_config.candidate_pool.limit,
    )
    ranked = rank_candidates(
        pool.candidates,
        registry=registry,
        objective_posterior=objective,
        feasibility_posterior=feasibility,
        compiled_priors=compiled,
        config=active_config,
    )
    decision = recommend_commit(
        session_id=args.session_id,
        era_id=manifest.era_id,
        ranked_candidates=ranked,
        observations=observations,
        registry=registry,
        objective_posterior=objective,
        config=active_config,
    )
    store.write_commit_decision(args.session_id, decision)
    frontier_summary = store.load_frontier_status(args.session_id)
    store.write_influence_summary(
        args.session_id,
        payload={
            "influence_summary": cast(
                list[JsonValue], to_json_value(decision.influence_summary)
            )
        },
    )
    summary = _compute_summary(
        era_state=era_state,
        registry=registry,
        observations=observations,
        compiled=compiled,
    )
    store.write_posterior_summary(args.session_id, summary)
    store.write_belief_delta_summary(
        args.session_id,
        build_belief_delta_summary(
            compiled=compiled,
            summary=summary,
            frontier_summary=frontier_summary,
            ranked_candidates=ranked,
        ),
    )
    store.write_proposal_ledger(
        args.session_id,
        build_proposal_ledger(
            session_id=args.session_id,
            era_id=manifest.era_id,
            ranked_candidates=ranked,
            frontier_summary=frontier_summary,
            decision=decision,
            previous=store.load_proposal_ledger(args.session_id),
            artifact_refs=_proposal_artifact_refs(store, args.session_id),
        ),
    )
    report_artifacts = render_session_report_bundle(
        store=store,
        session_id=args.session_id,
        manifest=manifest,
        adapter_config=adapter_config,
        compiled=compiled,
        observations=observations,
        summary=summary,
        ranked_candidates=ranked[:8],
        decision=decision,
    )
    payload = cast(dict[str, JsonValue], to_json_value(decision))
    payload["report_artifacts"] = cast(
        dict[str, JsonValue], to_json_value(report_artifacts)
    )
    return payload


def handle_render_report(args: argparse.Namespace) -> dict[str, JsonValue]:
    adapter_config = _load_adapter_config(args.adapter_config)
    store = _store(args.session_root, adapter_config)
    manifest = store.load_manifest(args.session_id)
    registry = _overlay_gated_registry(
        store=store,
        manifest=manifest,
        registry=_registry_from_config(adapter_config),
    )
    observations = store.read_observations(args.session_id)
    _beliefs, compiled = _load_active_beliefs_and_bundle(
        store=store,
        manifest=manifest,
        registry=registry,
    )
    summary = _compute_summary(
        era_state=EraState(
            era_id=manifest.era_id,
            observation_count=len(observations),
        ),
        registry=registry,
        observations=observations,
        compiled=compiled,
    )
    report_artifacts = render_session_report_bundle(
        store=store,
        session_id=args.session_id,
        manifest=manifest,
        adapter_config=adapter_config,
        compiled=compiled,
        observations=observations,
        summary=summary,
    )
    return {
        "session_id": args.session_id,
        "report_artifacts": cast(dict[str, JsonValue], to_json_value(report_artifacts)),
    }


def handle_review_bundle(args: argparse.Namespace) -> dict[str, JsonValue]:
    adapter_config = _load_adapter_config(args.adapter_config)
    store = _store(args.session_root, adapter_config)
    manifest = store.load_manifest(args.session_id)
    return build_review_bundle(
        store=store,
        session_id=args.session_id,
        manifest=manifest,
        adapter_config=adapter_config,
    )


def handle_status(args: argparse.Namespace) -> dict[str, JsonValue]:
    adapter_config = _load_adapter_config(args.adapter_config)
    store = _store(args.session_root, adapter_config)
    manifest = store.load_manifest(args.session_id)
    return _status_payload(
        store=store,
        manifest=manifest,
        adapter_config=adapter_config,
    )


def register_session_commands(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "session",
        help="Manage autoclanker filesystem sessions.",
    )
    session_subparsers = parser.add_subparsers(dest="session_command", required=True)

    init_parser = session_subparsers.add_parser(
        "init",
        help="Create a new session manifest.",
    )
    init_parser.add_argument("--session-id", help="Session identifier.")
    init_parser.add_argument("--era-id", help="Era identifier.")
    init_parser.add_argument(
        "--beliefs-input",
        help="Optional beliefs or beginner ideas file. Use '-' to read from stdin.",
    )
    init_parser.add_argument(
        "--ideas-json",
        help="Inline beginner ideas as JSON. Accepts one string idea, one idea object, a list of idea strings or objects, or an object with top-level 'ideas'. String ideas and omitted confidence values default to confidence 2.",
    )
    init_parser.add_argument(
        "--canonicalization-mode",
        choices=("deterministic", "hybrid", "llm"),
        help="Override the beginner canonicalization pipeline mode. deterministic uses only registry semantics, hybrid uses deterministic resolution first and then the model for unresolved ideas, and llm uses the model first with deterministic fallback when the model returns no typed belief. Defaults to hybrid only when a canonicalization model is configured, otherwise deterministic.",
    )
    init_parser.add_argument(
        "--canonicalization-model",
        help="Optional provider-agnostic canonicalization model identifier. Use 'stub' for the built-in test model, 'anthropic' for the bundled Anthropic provider, 'openai-compatible' for a generic OpenAI-compatible chat endpoint, or an import path exposing build_autoclanker_canonicalization_model().",
    )
    init_parser.add_argument("--adapter-config", help="Optional adapter config path.")
    init_parser.add_argument("--session-root", help="Override session root.")
    init_parser.add_argument(
        "--force",
        action="store_true",
        help="Re-initialize an existing session; prior observations and eval runs are archived and a force_reinit provenance event is recorded.",
    )
    init_parser.set_defaults(handler=handle_init)

    apply_parser = session_subparsers.add_parser(
        "apply-beliefs",
        help="Activate stored beliefs after verifying the preview digest.",
    )
    apply_parser.add_argument("--session-id", required=True, help="Target session id.")
    apply_parser.add_argument(
        "--preview-digest",
        required=True,
        help="Preview digest returned by session init/status.",
    )
    apply_parser.add_argument("--adapter-config", help="Optional adapter config path.")
    apply_parser.add_argument("--session-root", help="Override session root.")
    apply_parser.set_defaults(handler=handle_apply_beliefs)

    ingest_parser = session_subparsers.add_parser(
        "ingest-eval",
        help="Append one eval result.",
    )
    ingest_parser.add_argument("--session-id", required=True, help="Target session id.")
    ingest_parser.add_argument("--input", help="Path to a JSON eval result file.")
    ingest_parser.add_argument("--adapter-config", help="Optional adapter config path.")
    ingest_parser.add_argument("--session-root", help="Override session root.")
    ingest_parser.set_defaults(handler=handle_ingest_eval)

    relock_parser = session_subparsers.add_parser(
        "relock-contract",
        help="Re-capture and lock the current eval contract, recording provenance.",
    )
    relock_parser.add_argument("--session-id", required=True, help="Target session id.")
    relock_parser.add_argument(
        "--reason",
        required=True,
        help="Why the evaluation surface intentionally changed; recorded in the contract_events provenance log.",
    )
    relock_parser.add_argument("--adapter-config", help="Optional adapter config path.")
    relock_parser.add_argument("--session-root", help="Override session root.")
    relock_parser.set_defaults(handler=handle_relock_contract)

    run_eval_parser = session_subparsers.add_parser(
        "run-eval",
        help="Execute one candidate under the locked eval contract and append the result.",
    )
    run_eval_parser.add_argument(
        "--session-id", required=True, help="Target session id."
    )
    run_eval_parser.add_argument(
        "--candidate-input",
        required=True,
        help="Path to one candidate object or one-candidate frontier payload.",
    )
    run_eval_parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed to pass through to the adapter.",
    )
    run_eval_parser.add_argument(
        "--replication-index",
        type=int,
        default=0,
        help="Replication index to pass through to the adapter.",
    )
    run_eval_parser.add_argument(
        "--adapter-config", help="Optional adapter config path."
    )
    run_eval_parser.add_argument("--session-root", help="Override session root.")
    run_eval_parser.set_defaults(handler=handle_run_eval)

    run_frontier_parser = session_subparsers.add_parser(
        "run-frontier",
        help="Execute a frontier batch under the locked eval contract.",
    )
    run_frontier_parser.add_argument(
        "--session-id", required=True, help="Target session id."
    )
    run_frontier_parser.add_argument(
        "--frontier-input",
        required=True,
        help="Path to a frontier payload.",
    )
    run_frontier_parser.add_argument(
        "--seed-base",
        type=int,
        default=0,
        help="Base seed; candidates increment from this value.",
    )
    run_frontier_parser.add_argument(
        "--adapter-config", help="Optional adapter config path."
    )
    run_frontier_parser.add_argument("--session-root", help="Override session root.")
    run_frontier_parser.set_defaults(handler=handle_run_frontier)

    next_parser = session_subparsers.add_parser(
        "next",
        help=(
            "Advance one loop step: rank candidates, evaluate the top candidate "
            "under the locked eval contract, and refresh posterior artifacts."
        ),
    )
    next_parser.add_argument("--session-id", required=True, help="Target session id.")
    next_parser.add_argument(
        "--candidates-input",
        help="Optional candidate pool or frontier payload. Use '-' to read from stdin.",
    )
    next_parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed to pass through to the adapter.",
    )
    next_parser.add_argument(
        "--replication-index",
        type=int,
        default=0,
        help="Replication index to pass through to the adapter.",
    )
    next_parser.add_argument(
        "--run-id",
        help=(
            "Optional caller-supplied idempotency key. When a stored eval-run "
            "record already carries the same key, the recorded result is "
            "replayed without re-evaluating or refitting; observation identity "
            "itself stays content-derived and deduplicated either way."
        ),
    )
    next_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Rank and report the selected candidate without evaluating it.",
    )
    next_parser.add_argument("--adapter-config", help="Optional adapter config path.")
    next_parser.add_argument("--session-root", help="Override session root.")
    next_parser.set_defaults(handler=handle_next)

    fit_parser = session_subparsers.add_parser(
        "fit", help="Refresh posterior summaries."
    )
    fit_parser.add_argument("--session-id", required=True, help="Target session id.")
    fit_parser.add_argument("--adapter-config", help="Optional adapter config path.")
    fit_parser.add_argument("--session-root", help="Override session root.")
    fit_parser.set_defaults(handler=handle_fit)

    suggest_parser = session_subparsers.add_parser(
        "suggest",
        help="Rank candidates and emit bounded query suggestions.",
    )
    suggest_parser.add_argument(
        "--session-id", required=True, help="Target session id."
    )
    suggest_parser.add_argument(
        "--candidates-input",
        help="Optional candidate pool or frontier payload.",
    )
    suggest_parser.add_argument(
        "--adapter-config", help="Optional adapter config path."
    )
    suggest_parser.add_argument("--session-root", help="Override session root.")
    suggest_parser.set_defaults(handler=handle_suggest)

    commit_parser = session_subparsers.add_parser(
        "recommend-commit",
        help="Emit a commit or no-commit recommendation.",
    )
    commit_parser.add_argument("--session-id", required=True, help="Target session id.")
    commit_parser.add_argument("--adapter-config", help="Optional adapter config path.")
    commit_parser.add_argument("--session-root", help="Override session root.")
    commit_parser.set_defaults(handler=handle_recommend_commit)

    status_parser = session_subparsers.add_parser(
        "status",
        help="Read session artifact status.",
    )
    status_parser.add_argument("--session-id", required=True, help="Target session id.")
    status_parser.add_argument("--adapter-config", help="Optional adapter config path.")
    status_parser.add_argument("--session-root", help="Override session root.")
    status_parser.set_defaults(handler=handle_status)

    frontier_status_parser = session_subparsers.add_parser(
        "frontier-status",
        help="Read the persisted frontier summary and current trust state.",
    )
    frontier_status_parser.add_argument(
        "--session-id", required=True, help="Target session id."
    )
    frontier_status_parser.add_argument(
        "--adapter-config", help="Optional adapter config path."
    )
    frontier_status_parser.add_argument("--session-root", help="Override session root.")
    frontier_status_parser.set_defaults(handler=handle_frontier_status)

    review_bundle_parser = session_subparsers.add_parser(
        "review-bundle",
        help="Derive a normalized review bundle from the current session artifacts.",
    )
    review_bundle_parser.add_argument(
        "--session-id", required=True, help="Target session id."
    )
    review_bundle_parser.add_argument(
        "--format",
        choices=("json",),
        default="json",
        help="Output format for the derived bundle.",
    )
    review_bundle_parser.add_argument(
        "--adapter-config", help="Optional adapter config path."
    )
    review_bundle_parser.add_argument("--session-root", help="Override session root.")
    review_bundle_parser.set_defaults(handler=handle_review_bundle)

    render_parser = session_subparsers.add_parser(
        "render-report",
        help="Write a human-readable session summary and visual report artifacts.",
    )
    render_parser.add_argument("--session-id", required=True, help="Target session id.")
    render_parser.add_argument("--adapter-config", help="Optional adapter config path.")
    render_parser.add_argument("--session-root", help="Override session root.")
    render_parser.set_defaults(handler=handle_render_report)
