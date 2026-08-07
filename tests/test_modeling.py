from __future__ import annotations

import math

from dataclasses import replace
from pathlib import Path

import pytest

from pytest import MonkeyPatch

from autoclanker.bayes_layer import (
    EraState,
    acquisition as acquisition_module,
    compile_beliefs,
    ingest_human_beliefs,
    load_serialized_payload,
    surrogate_objective as objective_module,
)
from autoclanker.bayes_layer.acquisition import (
    generate_candidate_pool,
    genotype_matches_pattern_ref,
    rank_candidates,
)
from autoclanker.bayes_layer.adapters.fixture import FixtureAdapter
from autoclanker.bayes_layer.commit_policy import recommend_commit
from autoclanker.bayes_layer.config import load_bayes_layer_config
from autoclanker.bayes_layer.feature_encoder import aggregate_eval_results
from autoclanker.bayes_layer.posterior_graph import build_posterior_graph
from autoclanker.bayes_layer.query_policy import suggest_queries
from autoclanker.bayes_layer.registry import GeneRegistry
from autoclanker.bayes_layer.surrogate_feasibility import fit_feasibility_surrogate
from autoclanker.bayes_layer.surrogate_objective import (
    encode_and_score_candidate,
    fit_objective_surrogate,
)
from autoclanker.bayes_layer.types import (
    CandidatePattern,
    CompiledPriorBundle,
    CompiledPriorItem,
    EncodedCandidate,
    FeasibilityPosterior,
    GeneStateRef,
    ObjectivePosterior,
    PosteriorFeature,
    PreferenceBelief,
    PreferenceDirection,
    PriorSpec,
    RankedCandidate,
    RelationBelief,
    SessionContext,
    SessionFailure,
    ValidAdapterConfig,
    ValidatedBeliefBatch,
)
from tests.compliance import covers

ROOT = Path(__file__).resolve().parents[1]


def _make_fixture_adapter() -> FixtureAdapter:
    return FixtureAdapter(
        ValidAdapterConfig(
            kind="fixture",
            mode="fixture",
            session_root=".autoclanker",
        )
    )


def _candidate_with_overrides(
    adapter: FixtureAdapter,
    *,
    optim_lr: str | None = None,
    model_depth: str | None = None,
    model_width: str | None = None,
    batch_size: str | None = None,
) -> tuple[GeneStateRef, ...]:
    registry = adapter.build_registry()
    genotype = {ref.gene_id: ref for ref in registry.default_genotype()}
    if optim_lr is not None:
        genotype["parser.matcher"] = GeneStateRef(
            gene_id="parser.matcher", state_id=optim_lr
        )
    if model_depth is not None:
        genotype["parser.plan"] = GeneStateRef(
            gene_id="parser.plan",
            state_id=model_depth,
        )
    if model_width is not None:
        genotype["capture.window"] = GeneStateRef(
            gene_id="capture.window",
            state_id=model_width,
        )
    if batch_size is not None:
        genotype["io.chunk"] = GeneStateRef(
            gene_id="io.chunk",
            state_id=batch_size,
        )
    return tuple(genotype.values())


def _empty_bundle(*, era_id: str = "era_003") -> CompiledPriorBundle:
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


@covers("M2-001", "M4-001")
def test_modeling_stack_scores_candidates_and_recommends_commit() -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    beliefs = ingest_human_beliefs(
        load_serialized_payload(ROOT / "examples/human_beliefs/expert_session.json")
    )
    compiled = compile_beliefs(
        beliefs,
        registry,
        EraState(era_id=beliefs.session_context.era_id),
    )
    observations = (
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id="baseline",
            genotype=registry.default_genotype(),
            seed=1,
        ),
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id="lr_depth_a",
            genotype=_candidate_with_overrides(
                adapter,
                optim_lr="matcher_compiled",
                model_depth="plan_context_pair",
            ),
            seed=2,
        ),
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id="lr_depth_b",
            genotype=_candidate_with_overrides(
                adapter,
                optim_lr="matcher_compiled",
                model_depth="plan_context_pair",
            ),
            seed=3,
        ),
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id="wide_batch",
            genotype=_candidate_with_overrides(
                adapter,
                model_width="window_wide",
                batch_size="chunk_large",
            ),
            seed=4,
        ),
    )

    aggregates = aggregate_eval_results(observations, registry=registry)
    objective = fit_objective_surrogate(
        observations,
        registry=registry,
        compiled_priors=compiled,
        era_state=EraState(
            era_id=beliefs.session_context.era_id,
            observation_count=len(observations),
        ),
    )
    feasibility = fit_feasibility_surrogate(
        observations,
        registry=registry,
        compiled_priors=compiled,
        era_state=EraState(
            era_id=beliefs.session_context.era_id,
            observation_count=len(observations),
        ),
    )
    ranked = rank_candidates(
        generate_candidate_pool(registry, compiled_priors=compiled).candidates,
        registry=registry,
        objective_posterior=objective,
        feasibility_posterior=feasibility,
    )
    queries = suggest_queries(
        objective,
        beliefs=beliefs,
        ranked_candidates=ranked,
    )
    decision = recommend_commit(
        session_id="session_demo",
        era_id="era_003",
        ranked_candidates=ranked,
        observations=observations,
        registry=registry,
        objective_posterior=objective,
    )
    graph = build_posterior_graph(objective, compiled)

    assert any(aggregate.count > 1 for aggregate in aggregates)
    assert objective.backend == "exact_joint_linear"
    assert objective.sampleable is True
    assert ranked
    assert ranked[0].candidate_id.startswith("cand_auto_")
    assert ranked[0].acquisition_backend == "constrained_thompson_sampling"
    assert queries
    assert queries[0].query_type == "pairwise_preference"
    assert queries[0].candidate_ids
    assert decision.session_id == "session_demo"
    assert graph.edges


@covers("M2-002")
def test_exact_objective_falls_back_to_heuristic_when_no_explicit_features_exist() -> (
    None
):
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()

    objective = fit_objective_surrogate(
        (),
        registry=registry,
        compiled_priors=_empty_bundle(),
        era_state=EraState(era_id="era_zero_features"),
    )

    assert objective.backend == "heuristic_independent_normal"
    assert objective.sampleable is False
    assert objective.feature_order == ()
    assert objective.features == ()
    assert objective.fallback_reason == "exact_joint_linear_no_features"


def test_observation_noise_tracks_replicate_variance() -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    genotype = _candidate_with_overrides(adapter, optim_lr="matcher_compiled")
    observations = tuple(
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id=f"replicate_{seed}",
            genotype=genotype,
            seed=seed,
        )
        for seed in (1, 2, 3)
    )

    objective = fit_objective_surrogate(
        observations,
        registry=registry,
        compiled_priors=_empty_bundle(),
        era_state=EraState(era_id="era_003", observation_count=len(observations)),
    )

    assert objective.backend == "exact_joint_linear"
    assert objective.observation_noise is not None
    assert objective.observation_noise < 0.01
    assert objective.observation_noise >= 1.0e-4


def test_observation_noise_floor_is_configurable() -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    genotype = _candidate_with_overrides(adapter, optim_lr="matcher_compiled")
    observations = tuple(
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id=f"replicate_{seed}",
            genotype=genotype,
            seed=seed,
        )
        for seed in (1, 2, 3)
    )
    config = load_bayes_layer_config()
    floored_config = replace(
        config,
        objective_surrogate=replace(
            config.objective_surrogate,
            observation_noise_floor=0.5,
        ),
    )

    objective = fit_objective_surrogate(
        observations,
        registry=registry,
        compiled_priors=_empty_bundle(),
        era_state=EraState(era_id="era_003", observation_count=len(observations)),
        config=floored_config,
    )

    assert objective.backend == "exact_joint_linear"
    assert objective.observation_noise == 0.5


def test_single_observation_aggregates_get_finite_precision() -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    observations = (
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id="solo",
            genotype=registry.default_genotype(),
            seed=1,
        ),
    )

    objective = fit_objective_surrogate(
        observations,
        registry=registry,
        compiled_priors=_empty_bundle(),
        era_state=EraState(era_id="era_003", observation_count=1),
    )

    assert math.isfinite(objective.effective_observation_count)
    assert objective.effective_observation_count > 0.0


def test_prediction_uncertainty_shrinks_with_replication() -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    pair_genotype = _candidate_with_overrides(
        adapter,
        optim_lr="matcher_compiled",
        model_depth="plan_context_pair",
    )
    observations = tuple(
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id=f"pair_replicate_{seed}",
            genotype=pair_genotype,
            seed=seed,
        )
        for seed in (1, 2, 3, 4, 5, 6)
    )

    objective = fit_objective_surrogate(
        observations,
        registry=registry,
        compiled_priors=_empty_bundle(),
        era_state=EraState(era_id="era_003", observation_count=len(observations)),
    )
    assert objective.backend == "exact_joint_linear"

    _encoded, _mean, replicated_uncertainty = encode_and_score_candidate(
        "pair_candidate",
        pair_genotype,
        registry=registry,
        posterior=objective,
    )
    # Impossible pre-fix: the constant prediction-variance floor pinned
    # uncertainty at >= sqrt(0.05) ~= 0.2236 regardless of replication.
    assert replicated_uncertainty < 0.2

    streaming_genotype = {ref.gene_id: ref for ref in registry.default_genotype()}
    streaming_genotype["emit.summary"] = GeneStateRef(
        gene_id="emit.summary",
        state_id="summary_streaming",
    )
    _encoded, _mean, unobserved_uncertainty = encode_and_score_candidate(
        "streaming_candidate",
        tuple(streaming_genotype.values()),
        registry=registry,
        posterior=objective,
    )
    # Flipping a never-observed gene with no priors carries the unmodeled
    # main-effect prior variance, so uncertainty stays honestly large.
    assert unobserved_uncertainty >= 1.0


@covers("M3-003")
def test_generate_candidate_pool_skips_invalid_strategy_materialization_refs(
    monkeypatch: MonkeyPatch,
) -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()

    def _strategy_groups(
        _registry: object,
    ) -> tuple[tuple[str, ...], ...]:
        return (
            ("main:parser.matcher=matcher_compiled", "main:broken"),
            ("main:missing_state",),
            ("main:parser.matcher=matcher_compiled",),
        )

    monkeypatch.setattr(
        acquisition_module,
        "strategy_materialization_groups",
        _strategy_groups,
    )

    pool = generate_candidate_pool(registry, compiled_priors=_empty_bundle())
    candidate_ids = {
        tuple(ref.canonical_key for ref in genotype)
        for _candidate_id, genotype in pool.candidates
    }

    assert candidate_ids
    assert len(candidate_ids) == len(pool.candidates)


def _two_gene_registry() -> GeneRegistry:
    return GeneRegistry.from_mapping(
        {"gene_a": ("a0", "a1"), "gene_b": ("b0", "b1")},
        defaults={"gene_a": "a0", "gene_b": "b0"},
    )


def _mask_bundle(target_ref: str, *, era_id: str = "era_003") -> CompiledPriorBundle:
    return replace(
        _empty_bundle(era_id=era_id),
        hard_masks=(
            PriorSpec(
                source_belief_id="belief_mask",
                item=CompiledPriorItem(
                    target_kind="mask",
                    target_ref=target_ref,
                    prior_family="hard_mask",
                    mean=1.0,
                    scale=0.01,
                ),
            ),
        ),
    )


def _genotype_members(genotype: tuple[GeneStateRef, ...]) -> set[tuple[str, str]]:
    return {(ref.gene_id, ref.state_id) for ref in genotype}


@covers("M2-004")
def test_generate_candidate_pool_enumerates_full_factorial_within_limit() -> None:
    registry = _two_gene_registry()

    pool = generate_candidate_pool(
        registry,
        compiled_priors=_empty_bundle(),
        limit=24,
    )
    signatures = {
        frozenset(_genotype_members(genotype))
        for _candidate_id, genotype in pool.candidates
    }

    # Pre-fix the automatic pool enumerated only defaults, single flips, pair
    # priors, and strategy groups: the joint (a1, b1) combination was
    # structurally unreachable and the pool held 3 of 4 reachable genotypes.
    assert len(pool.candidates) == 4
    assert frozenset({("gene_a", "a1"), ("gene_b", "b1")}) in signatures
    assert pool.reachable_count == 4
    assert pool.coverage == 1.0
    assert pool.enumerated_count == 4
    assert pool.mask_filtered_count == 0


@covers("M2-004")
def test_pool_coverage_reported_when_limit_binds() -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()

    pool = generate_candidate_pool(
        registry,
        compiled_priors=_empty_bundle(),
        limit=24,
    )

    assert pool.enumerated_count == 24
    assert len(pool.candidates) == 24
    assert pool.reachable_count == 72
    assert abs(pool.coverage - (24.0 / 72.0)) < 1.0e-12
    joint_optimum = {
        ("parser.matcher", "matcher_compiled"),
        ("parser.plan", "plan_context_pair"),
    }
    assert any(
        joint_optimum <= _genotype_members(genotype)
        for _candidate_id, genotype in pool.candidates
    )


@covers("M2-004")
def test_hard_exclude_mask_removes_candidates_from_pool() -> None:
    registry = _two_gene_registry()
    bundle = _mask_bundle("pattern:gene_a=a1,gene_b=b1")

    pool = generate_candidate_pool(registry, compiled_priors=bundle, limit=24)

    masked_pair = {("gene_a", "a1"), ("gene_b", "b1")}
    assert all(
        not masked_pair <= _genotype_members(genotype)
        for _candidate_id, genotype in pool.candidates
    )
    assert len(pool.candidates) == 3
    assert pool.mask_filtered_count == 1
    assert pool.reachable_count == 4


@covers("M2-004")
def test_hard_exclude_mask_filters_explicit_frontier_ranking() -> None:
    registry = _two_gene_registry()
    bundle = _mask_bundle("pattern:gene_a=a1,gene_b=b1")
    objective = ObjectivePosterior(
        era_id="era_003",
        baseline_utility=0.0,
        features=(),
        observation_count=0,
    )
    feasibility = FeasibilityPosterior(
        era_id="era_003",
        baseline_valid_probability=1.0,
        features=(),
        failure_mode_biases={},
        observation_count=0,
    )

    def _ref(gene_id: str, state_id: str) -> GeneStateRef:
        return GeneStateRef(gene_id=gene_id, state_id=state_id)

    ranked = rank_candidates(
        (
            ("cand_default", (_ref("gene_a", "a0"), _ref("gene_b", "b0"))),
            ("cand_a1", (_ref("gene_a", "a1"), _ref("gene_b", "b0"))),
            ("cand_b1", (_ref("gene_a", "a0"), _ref("gene_b", "b1"))),
            ("cand_masked", (_ref("gene_a", "a1"), _ref("gene_b", "b1"))),
        ),
        registry=registry,
        objective_posterior=objective,
        feasibility_posterior=feasibility,
        compiled_priors=bundle,
    )
    ranked_ids = {candidate.candidate_id for candidate in ranked}

    assert "cand_masked" not in ranked_ids
    assert ranked_ids == {"cand_default", "cand_a1", "cand_b1"}


def _sampleable_fixture_posteriors() -> tuple[
    GeneRegistry,
    tuple[GeneStateRef, ...],
    ObjectivePosterior,
    FeasibilityPosterior,
]:
    """Fit a sampleable exact-joint-linear posterior from fixture evals."""

    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    genotype = tuple(registry.default_genotype())
    observations = tuple(
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id=f"obs_{index}",
            genotype=genotype,
            seed=index + 1,
        )
        for index in range(2)
    )
    era_state = EraState(era_id="era_003", observation_count=len(observations))
    objective = fit_objective_surrogate(
        observations,
        registry=registry,
        compiled_priors=_empty_bundle(),
        era_state=era_state,
    )
    feasibility = fit_feasibility_surrogate(
        observations,
        registry=registry,
        compiled_priors=_empty_bundle(),
        era_state=era_state,
    )
    assert objective.backend == "exact_joint_linear"
    assert objective.sampleable is True
    return registry, genotype, objective, feasibility


@covers("M2-004")
def test_all_masked_frontier_raises_recorded_session_failure() -> None:
    """Regression: with a sampleable exact posterior, a frontier whose every
    candidate was hard-masked crashed inside numpy.vstack instead of failing
    as a clean domain error naming the masks."""

    registry, genotype, objective, feasibility = _sampleable_fixture_posteriors()
    mask_ref = f"pattern:{genotype[0].gene_id}={genotype[0].state_id}"

    with pytest.raises(SessionFailure) as failure:
        rank_candidates(
            (("sole_candidate", genotype),),
            registry=registry,
            objective_posterior=objective,
            feasibility_posterior=feasibility,
            compiled_priors=_mask_bundle(mask_ref),
        )

    assert mask_ref in str(failure.value)


@covers("M2-004")
def test_rank_candidates_empty_pool_returns_empty_ranking() -> None:
    """An empty candidate pool (e.g. an automatic pool whose genotypes were
    all mask-filtered before ID assignment) ranks to an empty tuple instead
    of crashing in the sampled acquisition path."""

    registry, genotype, objective, feasibility = _sampleable_fixture_posteriors()
    mask_ref = f"pattern:{genotype[0].gene_id}={genotype[0].state_id}"

    ranked = rank_candidates(
        (),
        registry=registry,
        objective_posterior=objective,
        feasibility_posterior=feasibility,
        compiled_priors=_mask_bundle(mask_ref),
    )

    assert ranked == ()


@covers("M2-004")
def test_exclusion_relation_does_not_reinject_masked_combo() -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    batch = ValidatedBeliefBatch(
        session_context=SessionContext(era_id="era_003", session_id="session_mask"),
        beliefs=(
            RelationBelief(
                id="belief_exclusion",
                confidence_level=3,
                members=(
                    GeneStateRef(gene_id="parser.matcher", state_id="matcher_jit"),
                    GeneStateRef(gene_id="parser.plan", state_id="plan_full_scan"),
                ),
                relation="exclusion",
                strength=2,
            ),
        ),
        canonical_payload={},
    )
    compiled = compile_beliefs(batch, registry, EraState(era_id="era_003"))

    # The exclusion relation co-compiles a pair prior; pre-fix that pair prior
    # manufactured the excluded combo straight into the automatic pool.
    assert compiled.hard_masks
    assert compiled.pair_priors

    pool = generate_candidate_pool(registry, compiled_priors=compiled)
    excluded_pair = {
        ("parser.matcher", "matcher_jit"),
        ("parser.plan", "plan_full_scan"),
    }
    assert all(
        not excluded_pair <= _genotype_members(genotype)
        for _candidate_id, genotype in pool.candidates
    )
    assert pool.mask_filtered_count >= 1


@covers("M2-004")
def test_mask_subset_matching_appears_in_influence_summary() -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    mask_ref = "pattern:parser.matcher=matcher_jit,parser.plan=plan_full_scan"
    hint_ref = "pattern:parser.matcher=matcher_compiled,parser.plan=plan_context_pair"
    bundle = replace(
        _mask_bundle(mask_ref),
        candidate_generation_hints=(
            PriorSpec(
                source_belief_id="belief_hint",
                item=CompiledPriorItem(
                    target_kind="screening_hint",
                    target_ref=hint_ref,
                    prior_family="screening_hint",
                    mean=2.0,
                    scale=0.6,
                ),
            ),
        ),
    )
    objective = ObjectivePosterior(
        era_id="era_003",
        baseline_utility=0.0,
        features=(),
        observation_count=0,
    )
    feasibility = FeasibilityPosterior(
        era_id="era_003",
        baseline_valid_probability=1.0,
        features=(),
        failure_mode_biases={},
        observation_count=0,
    )

    # Subset masks match candidates containing every mask member even when the
    # registry has more genes than the mask scope (pre-fix only a full-genotype
    # pattern_ref string match was attempted).
    masked_genotype = _candidate_with_overrides(
        adapter,
        optim_lr="matcher_jit",
        model_depth="plan_full_scan",
    )
    assert genotype_matches_pattern_ref(masked_genotype, mask_ref, registry=registry)
    assert not genotype_matches_pattern_ref(
        registry.default_genotype(),
        mask_ref,
        registry=registry,
    )

    # Pattern-scoped specs surface in ranked influence strings by the same
    # subset semantics. Mask-matching candidates are enforced out of rankings,
    # so the ranked-path assertion uses the co-located screening-hint spec.
    ranked = rank_candidates(
        (
            (
                "cand_pair",
                _candidate_with_overrides(
                    adapter,
                    optim_lr="matcher_compiled",
                    model_depth="plan_context_pair",
                ),
            ),
        ),
        registry=registry,
        objective_posterior=objective,
        feasibility_posterior=feasibility,
        compiled_priors=bundle,
    )

    assert ranked[0].candidate_id == "cand_pair"
    assert f"belief_hint -> {hint_ref}" in ranked[0].influence_summary
    assert all(
        not item.startswith("belief_mask ->") for item in ranked[0].influence_summary
    )


def _preference_batch(
    *,
    preference: PreferenceDirection,
    strength: int,
) -> ValidatedBeliefBatch:
    return ValidatedBeliefBatch(
        session_context=SessionContext(era_id="era_003", session_id="session_pref"),
        beliefs=(
            PreferenceBelief(
                id="belief_pref",
                confidence_level=3,
                left_pattern=CandidatePattern(
                    members=(
                        GeneStateRef(
                            gene_id="parser.matcher",
                            state_id="matcher_compiled",
                        ),
                    )
                ),
                right_pattern=CandidatePattern(
                    members=(
                        GeneStateRef(
                            gene_id="parser.plan",
                            state_id="plan_full_scan",
                        ),
                    )
                ),
                preference=preference,
                strength=strength,
            ),
        ),
        canonical_payload={},
    )


def _predicted_pairwise_difference(
    posterior: ObjectivePosterior,
    *,
    registry: GeneRegistry,
    left_genotype: tuple[GeneStateRef, ...],
    right_genotype: tuple[GeneStateRef, ...],
) -> float:
    _encoded, left_mean, _uncertainty = encode_and_score_candidate(
        "pref_left",
        left_genotype,
        registry=registry,
        posterior=posterior,
    )
    _encoded, right_mean, _uncertainty = encode_and_score_candidate(
        "pref_right",
        right_genotype,
        registry=registry,
        posterior=posterior,
    )
    return left_mean - right_mean


@covers("M2-005")
def test_preference_belief_shifts_objective_posterior() -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    compiled = compile_beliefs(
        _preference_batch(preference="left", strength=3),
        registry,
        EraState(era_id="era_003"),
    )
    assert compiled.preference_observations
    observations = (
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id="baseline",
            genotype=registry.default_genotype(),
            seed=1,
        ),
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id="wide_batch",
            genotype=_candidate_with_overrides(
                adapter,
                model_width="window_wide",
                batch_size="chunk_large",
            ),
            seed=2,
        ),
    )
    era_state = EraState(era_id="era_003", observation_count=len(observations))

    with_preference = fit_objective_surrogate(
        observations,
        registry=registry,
        compiled_priors=compiled,
        era_state=era_state,
    )
    without_preference = fit_objective_surrogate(
        observations,
        registry=registry,
        compiled_priors=replace(compiled, preference_observations=()),
        era_state=era_state,
    )

    assert with_preference.backend == "exact_joint_linear"
    assert with_preference.preference_row_count == 1
    assert without_preference.preference_row_count == 0

    left_genotype = _candidate_with_overrides(adapter, optim_lr="matcher_compiled")
    right_genotype = _candidate_with_overrides(adapter, model_depth="plan_full_scan")
    # Direct negation of the CL-04b verification probe: pre-fix, posteriors
    # were bit-identical with the preference bucket stripped.
    assert _predicted_pairwise_difference(
        with_preference,
        registry=registry,
        left_genotype=left_genotype,
        right_genotype=right_genotype,
    ) > _predicted_pairwise_difference(
        without_preference,
        registry=registry,
        left_genotype=left_genotype,
        right_genotype=right_genotype,
    )


def test_tie_preference_pulls_predictions_together() -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    compiled = compile_beliefs(
        _preference_batch(preference="tie", strength=1),
        registry,
        EraState(era_id="era_003"),
    )
    left_genotype = _candidate_with_overrides(adapter, optim_lr="matcher_compiled")
    right_genotype = _candidate_with_overrides(adapter, model_depth="plan_full_scan")
    observations = (
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id="baseline",
            genotype=registry.default_genotype(),
            seed=1,
        ),
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id="compiled_matcher_a",
            genotype=left_genotype,
            seed=2,
        ),
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id="compiled_matcher_b",
            genotype=left_genotype,
            seed=3,
        ),
    )
    era_state = EraState(era_id="era_003", observation_count=len(observations))

    with_preference = fit_objective_surrogate(
        observations,
        registry=registry,
        compiled_priors=compiled,
        era_state=era_state,
    )
    without_preference = fit_objective_surrogate(
        observations,
        registry=registry,
        compiled_priors=replace(compiled, preference_observations=()),
        era_state=era_state,
    )

    assert with_preference.backend == "exact_joint_linear"
    assert with_preference.preference_row_count == 1
    # Ties are informative equality evidence: the predicted gap between the
    # two sides shrinks relative to the fit without the preference.
    assert abs(
        _predicted_pairwise_difference(
            with_preference,
            registry=registry,
            left_genotype=left_genotype,
            right_genotype=right_genotype,
        )
    ) < abs(
        _predicted_pairwise_difference(
            without_preference,
            registry=registry,
            left_genotype=left_genotype,
            right_genotype=right_genotype,
        )
    )


def test_preference_only_cold_start_uses_exact_backend() -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    compiled = compile_beliefs(
        _preference_batch(preference="left", strength=3),
        registry,
        EraState(era_id="era_003"),
    )

    objective = fit_objective_surrogate(
        (),
        registry=registry,
        compiled_priors=compiled,
        era_state=EraState(era_id="era_003"),
    )

    # A preference-only bundle carries real features, so the cold start fits
    # exactly instead of falling back to the heuristic backend.
    assert objective.backend == "exact_joint_linear"
    assert objective.sampleable is True
    assert objective.preference_row_count == 1
    assert objective.observation_count == 0
    assert objective.fallback_reason is None
    assert objective.effective_observation_count > 0.0


@covers("M4-001")
def test_query_policy_handles_disabled_and_non_pairwise_paths() -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    beliefs = ingest_human_beliefs(
        load_serialized_payload(ROOT / "examples/human_beliefs/expert_session.json")
    )
    objective = fit_objective_surrogate(
        (),
        registry=registry,
        compiled_priors=_empty_bundle(era_id=beliefs.session_context.era_id),
        era_state=EraState(era_id=beliefs.session_context.era_id),
    )
    config = load_bayes_layer_config()
    disabled_config = replace(
        config,
        query_policy=replace(config.query_policy, enabled=False),
    )

    assert suggest_queries(objective, beliefs=beliefs, config=disabled_config) == ()
    assert suggest_queries(objective, beliefs=beliefs, ranked_candidates=()) == ()


def _expert_prior_batch(
    *,
    mean: float,
    scale: float,
    observation_weight: float,
    failure_mean: float,
    per_eval_multiplier: float,
    cross_era_transfer: float,
) -> dict[str, object]:
    return {
        "session_context": {
            "era_id": "era_003",
            "session_id": "session_decay",
            "user_profile": "expert",
        },
        "beliefs": [
            {
                "id": "prior_objective",
                "kind": "expert_prior",
                "confidence_level": 4,
                "target": {
                    "target_kind": "main_effect",
                    "gene": {
                        "gene_id": "parser.matcher",
                        "state_id": "matcher_compiled",
                    },
                },
                "prior_family": "normal",
                "mean": mean,
                "scale": scale,
                "observation_weight": observation_weight,
                "decay_override": {
                    "per_eval_multiplier": per_eval_multiplier,
                    "cross_era_transfer": cross_era_transfer,
                },
            },
            {
                "id": "prior_feasibility",
                "kind": "expert_prior",
                "confidence_level": 4,
                "target": {
                    "target_kind": "feasibility_logit",
                    "gene": {"gene_id": "capture.window", "state_id": "window_wide"},
                    "failure_mode": "oom",
                },
                "prior_family": "logit_normal",
                "mean": failure_mean,
                "scale": scale,
                "observation_weight": observation_weight,
                "decay_override": {
                    "per_eval_multiplier": per_eval_multiplier,
                    "cross_era_transfer": cross_era_transfer,
                },
            },
        ],
    }


def _feature_mean(features: tuple[PosteriorFeature, ...], feature_name: str) -> float:
    for feature in features:
        if feature.feature_name == feature_name:
            return float(feature.posterior_mean)
    raise AssertionError(f"Missing feature {feature_name!r}")


def _always_missing_cholesky(*args: object, **kwargs: object) -> None:
    del args, kwargs
    return None


def _always_missing_sample_factor(*args: object, **kwargs: object) -> None:
    del args, kwargs
    return None


def _sampled_draw_best_scores(
    encoded_candidates: object,
    *,
    objective_posterior: object,
    valid_probabilities: object,
    failure_utility: object,
) -> acquisition_module.ThompsonDraws:
    del encoded_candidates, objective_posterior, valid_probabilities, failure_utility
    return acquisition_module.ThompsonDraws(
        folded_scores=((0.25, 0.4), (0.9, 0.2)),
        sampled_utilities=((0.3, 0.5), (1.0, 0.25)),
        sampled_score_mean=(0.95, 0.1),
        sampled_score_std=(0.05, 0.05),
        posterior_win_rate=(0.05, 0.95),
    )


@covers("M2-002")
def test_runtime_prior_decay_and_observation_weight_shape_posteriors() -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    observations = (
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id="lr",
            genotype=_candidate_with_overrides(adapter, optim_lr="matcher_compiled"),
            seed=1,
        ),
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id="width",
            genotype=_candidate_with_overrides(adapter, model_width="window_wide"),
            seed=2,
        ),
    )

    weighted_batch = ingest_human_beliefs(
        _expert_prior_batch(
            mean=2.4,
            scale=0.45,
            observation_weight=4.0,
            failure_mean=2.0,
            per_eval_multiplier=0.5,
            cross_era_transfer=0.25,
        )
    )
    light_batch = ingest_human_beliefs(
        _expert_prior_batch(
            mean=2.4,
            scale=0.45,
            observation_weight=1.0,
            failure_mean=2.0,
            per_eval_multiplier=0.5,
            cross_era_transfer=0.25,
        )
    )
    weighted_compiled = compile_beliefs(
        weighted_batch,
        registry,
        EraState(era_id="era_003"),
    )
    light_compiled = compile_beliefs(
        light_batch,
        registry,
        EraState(era_id="era_003"),
    )

    weighted_same_era = fit_objective_surrogate(
        observations,
        registry=registry,
        compiled_priors=weighted_compiled,
        era_state=EraState(era_id="era_003", observation_count=0),
    )
    light_same_era = fit_objective_surrogate(
        observations,
        registry=registry,
        compiled_priors=light_compiled,
        era_state=EraState(era_id="era_003", observation_count=0),
    )
    decayed_same_era = fit_objective_surrogate(
        observations,
        registry=registry,
        compiled_priors=weighted_compiled,
        era_state=EraState(era_id="era_003", observation_count=6),
    )
    cross_era = fit_objective_surrogate(
        observations,
        registry=registry,
        compiled_priors=weighted_compiled,
        era_state=EraState(era_id="era_004", observation_count=0),
    )
    weighted_feasibility = fit_feasibility_surrogate(
        observations,
        registry=registry,
        compiled_priors=weighted_compiled,
        era_state=EraState(era_id="era_003", observation_count=0),
    )
    decayed_feasibility = fit_feasibility_surrogate(
        observations,
        registry=registry,
        compiled_priors=weighted_compiled,
        era_state=EraState(era_id="era_004", observation_count=6),
    )

    feature_name = "main:parser.matcher=matcher_compiled"
    assert _feature_mean(
        weighted_same_era.features,
        feature_name,
    ) > _feature_mean(light_same_era.features, feature_name)
    assert _feature_mean(
        decayed_same_era.features,
        feature_name,
    ) < _feature_mean(weighted_same_era.features, feature_name)
    assert _feature_mean(
        cross_era.features,
        feature_name,
    ) < _feature_mean(weighted_same_era.features, feature_name)
    assert (
        weighted_feasibility.failure_mode_biases["oom"]
        > decayed_feasibility.failure_mode_biases["oom"]
    )


@covers("M2-002")
def test_cold_start_priors_shape_showcase_candidate_ranking() -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    beliefs = ingest_human_beliefs(
        load_serialized_payload(
            ROOT / "examples" / "live_exercises" / "bayes_complex" / "beliefs.yaml"
        )
    )
    compiled = compile_beliefs(
        beliefs,
        registry,
        EraState(era_id=beliefs.session_context.era_id),
    )

    objective = fit_objective_surrogate(
        (),
        registry=registry,
        compiled_priors=compiled,
        era_state=EraState(era_id=beliefs.session_context.era_id),
    )
    feasibility = fit_feasibility_surrogate(
        (),
        registry=registry,
        compiled_priors=compiled,
        era_state=EraState(era_id=beliefs.session_context.era_id),
    )
    ranked = rank_candidates(
        (
            ("cand_a_default", registry.default_genotype()),
            (
                "cand_b_compiled_matcher",
                _candidate_with_overrides(adapter, optim_lr="matcher_compiled"),
            ),
            (
                "cand_c_compiled_context_pair",
                _candidate_with_overrides(
                    adapter,
                    optim_lr="matcher_compiled",
                    model_depth="plan_context_pair",
                ),
            ),
            (
                "cand_d_wide_window_large_chunk",
                _candidate_with_overrides(
                    adapter,
                    model_width="window_wide",
                    batch_size="chunk_large",
                ),
            ),
            (
                "cand_e_jit_full_scan",
                _candidate_with_overrides(
                    adapter,
                    optim_lr="matcher_jit",
                    model_depth="plan_full_scan",
                ),
            ),
        ),
        registry=registry,
        objective_posterior=objective,
        feasibility_posterior=feasibility,
    )
    ranked_by_id = {candidate.candidate_id: candidate for candidate in ranked}

    assert objective.backend == "exact_joint_linear"
    assert ranked[0].acquisition_backend == "optimistic_upper_confidence"
    assert ranked[0].acquisition_fallback_reason == (
        "insufficient_observations_for_sampled_acquisition"
    )
    assert ranked[0].candidate_id == "cand_c_compiled_context_pair"
    assert (
        ranked_by_id["cand_c_compiled_context_pair"].predicted_utility
        > ranked_by_id["cand_b_compiled_matcher"].predicted_utility
    )
    assert (
        ranked_by_id["cand_d_wide_window_large_chunk"].valid_probability
        < ranked_by_id["cand_a_default"].valid_probability
    )


def test_objective_surrogate_falls_back_to_heuristic_when_exact_fit_is_unsafe(
    monkeypatch: MonkeyPatch,
) -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    beliefs = ingest_human_beliefs(
        load_serialized_payload(ROOT / "examples/human_beliefs/expert_session.json")
    )
    compiled = compile_beliefs(
        beliefs,
        registry,
        EraState(era_id=beliefs.session_context.era_id),
    )
    observations = (
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id="baseline",
            genotype=registry.default_genotype(),
            seed=1,
        ),
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id="lr_depth_a",
            genotype=_candidate_with_overrides(
                adapter,
                optim_lr="matcher_compiled",
                model_depth="plan_context_pair",
            ),
            seed=2,
        ),
    )

    monkeypatch.setattr(
        objective_module,
        "_cholesky_factor",
        _always_missing_cholesky,
    )
    objective = fit_objective_surrogate(
        observations,
        registry=registry,
        compiled_priors=compiled,
        era_state=EraState(
            era_id=beliefs.session_context.era_id,
            observation_count=len(observations),
        ),
    )

    assert objective.backend == "heuristic_independent_normal"
    assert objective.fallback_reason is not None


def test_rank_candidates_uses_sampled_draw_order_for_thompson_selection(
    monkeypatch: MonkeyPatch,
) -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    beliefs = ingest_human_beliefs(
        load_serialized_payload(ROOT / "examples/human_beliefs/expert_session.json")
    )
    compiled = compile_beliefs(
        beliefs,
        registry,
        EraState(era_id=beliefs.session_context.era_id),
    )
    observations = (
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id="baseline",
            genotype=registry.default_genotype(),
            seed=1,
        ),
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id="pair",
            genotype=_candidate_with_overrides(
                adapter,
                optim_lr="matcher_compiled",
                model_depth="plan_context_pair",
            ),
            seed=2,
        ),
    )
    objective = fit_objective_surrogate(
        observations,
        registry=registry,
        compiled_priors=compiled,
        era_state=EraState(era_id=beliefs.session_context.era_id),
    )
    feasibility = fit_feasibility_surrogate(
        observations,
        registry=registry,
        compiled_priors=compiled,
        era_state=EraState(era_id=beliefs.session_context.era_id),
    )
    candidate_pool = (
        ("cand_mean_best", registry.default_genotype()),
        (
            "cand_draw_best",
            _candidate_with_overrides(
                adapter,
                optim_lr="matcher_compiled",
                model_depth="plan_context_pair",
            ),
        ),
    )
    assert objective.backend == "exact_joint_linear"
    assert objective.sampleable is True

    monkeypatch.setattr(
        acquisition_module,
        "_thompson_scores",
        _sampled_draw_best_scores,
    )

    ranked = rank_candidates(
        candidate_pool,
        registry=registry,
        objective_posterior=objective,
        feasibility_posterior=feasibility,
        compiled_priors=compiled,
    )

    assert ranked[0].candidate_id == "cand_draw_best"
    assert ranked[0].acquisition_score == 0.9
    assert ranked[0].sampled_score_mean == 0.1
    # sampled_utility is the winner's own selection column, unfolded.
    assert ranked[0].sampled_utility == 1.0
    # Slot 1 is decided by draw column 1 over the remaining candidates.
    assert ranked[1].candidate_id == "cand_mean_best"
    assert ranked[1].acquisition_score == 0.4


def test_acquisition_falls_back_when_sampling_is_unavailable(
    monkeypatch: MonkeyPatch,
) -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    beliefs = ingest_human_beliefs(
        load_serialized_payload(ROOT / "examples/human_beliefs/expert_session.json")
    )
    compiled = compile_beliefs(
        beliefs,
        registry,
        EraState(era_id=beliefs.session_context.era_id),
    )
    observations = (
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id="baseline",
            genotype=registry.default_genotype(),
            seed=1,
        ),
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id="lr_depth_a",
            genotype=_candidate_with_overrides(
                adapter,
                optim_lr="matcher_compiled",
                model_depth="plan_context_pair",
            ),
            seed=2,
        ),
    )
    objective = fit_objective_surrogate(
        observations,
        registry=registry,
        compiled_priors=compiled,
        era_state=EraState(
            era_id=beliefs.session_context.era_id,
            observation_count=len(observations),
        ),
    )
    feasibility = fit_feasibility_surrogate(
        observations,
        registry=registry,
        compiled_priors=compiled,
        era_state=EraState(
            era_id=beliefs.session_context.era_id,
            observation_count=len(observations),
        ),
    )

    monkeypatch.setattr(
        acquisition_module,
        "_sample_factor",
        _always_missing_sample_factor,
    )
    ranked = rank_candidates(
        generate_candidate_pool(registry, compiled_priors=compiled).candidates,
        registry=registry,
        objective_posterior=objective,
        feasibility_posterior=feasibility,
        compiled_priors=compiled,
    )

    assert objective.backend == "exact_joint_linear"
    assert objective.sampleable is True
    assert ranked[0].acquisition_backend == "optimistic_upper_confidence"
    assert ranked[0].acquisition_fallback_reason == "sampling_factorization_failed"
    assert ranked[0].sampled_utility is None


def test_thompson_seed_rerolls_when_posterior_changes() -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    compiled = _empty_bundle()
    pool = generate_candidate_pool(registry, compiled_priors=compiled)
    observations = tuple(
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id=candidate_id,
            genotype=genotype,
            seed=index + 1,
        )
        for index, (candidate_id, genotype) in enumerate(pool.candidates[:3])
    )

    def _ranking(count: int) -> tuple[tuple[str, float], ...]:
        subset = observations[:count]
        era_state = EraState(era_id="era_003", observation_count=count)
        objective = fit_objective_surrogate(
            subset,
            registry=registry,
            compiled_priors=compiled,
            era_state=era_state,
        )
        feasibility = fit_feasibility_surrogate(
            subset,
            registry=registry,
            compiled_priors=compiled,
            era_state=era_state,
        )
        ranked = rank_candidates(
            pool.candidates,
            registry=registry,
            objective_posterior=objective,
            feasibility_posterior=feasibility,
            compiled_priors=compiled,
        )
        assert ranked[0].acquisition_backend == "constrained_thompson_sampling"
        return tuple((item.candidate_id, item.acquisition_score) for item in ranked)

    two_observation_ranking = _ranking(2)
    three_observation_ranking = _ranking(3)
    # A new observation re-rolls the draws: the frozen-exploration-pick
    # pathology is gone.
    assert two_observation_ranking != three_observation_ranking
    # Determinism contract: identical observations, byte-identical ranking.
    assert two_observation_ranking == _ranking(2)

    # Isolate the seed salt itself: an observation-count bump with an
    # unchanged mean/covariance must already re-roll the draws.
    era_state = EraState(era_id="era_003", observation_count=2)
    objective = fit_objective_surrogate(
        observations[:2],
        registry=registry,
        compiled_priors=compiled,
        era_state=era_state,
    )
    feasibility = fit_feasibility_surrogate(
        observations[:2],
        registry=registry,
        compiled_priors=compiled,
        era_state=era_state,
    )

    def _scores(posterior: ObjectivePosterior) -> tuple[float, ...]:
        return tuple(
            item.acquisition_score
            for item in rank_candidates(
                pool.candidates,
                registry=registry,
                objective_posterior=posterior,
                feasibility_posterior=feasibility,
                compiled_priors=compiled,
            )
        )

    assert _scores(objective) != _scores(
        replace(objective, observation_count=objective.observation_count + 1)
    )


def test_batch_slots_use_independent_draws(monkeypatch: MonkeyPatch) -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    genotype = registry.default_genotype()
    candidate_pool = (
        ("cand_a", genotype),
        ("cand_b", genotype),
        ("cand_c", genotype),
    )
    objective = ObjectivePosterior(
        era_id="era_slots",
        baseline_utility=0.0,
        features=(),
        observation_count=3,
        backend="exact_joint_linear",
        sampleable=True,
        feature_order=("main:capture.window=window_default",),
        posterior_mean_vector=(0.0,),
        posterior_covariance=((1.0,),),
    )
    feasibility = FeasibilityPosterior(
        era_id="era_slots",
        baseline_valid_probability=1.0,
        features=(),
        failure_mode_biases={},
        observation_count=3,
    )

    def _two_column_matrix(
        encoded_candidates: object,
        *,
        objective_posterior: object,
        valid_probabilities: object,
        failure_utility: object,
    ) -> acquisition_module.ThompsonDraws:
        del (
            encoded_candidates,
            objective_posterior,
            valid_probabilities,
            failure_utility,
        )
        # Column 0 argmax = cand_a; column 1 argmax excluding cand_a = cand_c.
        return acquisition_module.ThompsonDraws(
            folded_scores=((0.9, 0.8), (0.5, 0.3), (0.7, 0.85)),
            sampled_utilities=((0.9, 0.8), (0.5, 0.3), (0.7, 0.85)),
            sampled_score_mean=(0.85, 0.4, 0.775),
            sampled_score_std=(0.05, 0.1, 0.075),
            posterior_win_rate=(0.5, 0.0, 0.5),
        )

    monkeypatch.setattr(acquisition_module, "_thompson_scores", _two_column_matrix)

    ranked = rank_candidates(
        candidate_pool,
        registry=registry,
        objective_posterior=objective,
        feasibility_posterior=feasibility,
    )

    assert [item.candidate_id for item in ranked] == ["cand_a", "cand_c", "cand_b"]
    # Each slot's score comes from its own draw column.
    assert ranked[0].acquisition_score == 0.9
    assert ranked[1].acquisition_score == 0.85
    # Slot 2 wraps back to column 0 (2 mod 2 draws).
    assert ranked[2].acquisition_score == 0.5


def test_feasibility_folding_penalizes_costly_failures(
    monkeypatch: MonkeyPatch,
) -> None:
    registry = _two_gene_registry()
    default_genotype = registry.default_genotype()
    risky_genotype = (
        GeneStateRef(gene_id="gene_a", state_id="a1"),
        GeneStateRef(gene_id="gene_b", state_id="b0"),
    )
    candidate_pool = (
        ("cand_safe", default_genotype),
        ("cand_risky", risky_genotype),
    )
    # Neither candidate carries the modeled feature, so every posterior draw
    # prices both at exactly the baseline utility: only the feasibility fold
    # can separate them.
    objective = ObjectivePosterior(
        era_id="era_fold",
        baseline_utility=0.5,
        features=(),
        observation_count=2,
        backend="exact_joint_linear",
        sampleable=True,
        feature_order=("main:gene_b=b1",),
        posterior_mean_vector=(0.0,),
        posterior_covariance=((1.0e-6,),),
        failure_utility=-1.0,
    )
    feasibility = FeasibilityPosterior(
        era_id="era_fold",
        baseline_valid_probability=1.0,
        features=(),
        failure_mode_biases={},
        observation_count=2,
    )
    probabilities = {"cand_safe": 0.9, "cand_risky": 0.5}

    def _probability_by_candidate(
        candidate: EncodedCandidate,
        *,
        posterior: FeasibilityPosterior,
    ) -> float:
        del posterior
        return probabilities[candidate.candidate_id]

    monkeypatch.setattr(
        acquisition_module,
        "predict_valid_probability",
        _probability_by_candidate,
    )

    ranked = rank_candidates(
        candidate_pool,
        registry=registry,
        objective_posterior=objective,
        feasibility_posterior=feasibility,
    )

    assert ranked[0].acquisition_backend == "constrained_thompson_sampling"
    assert ranked[0].candidate_id == "cand_safe"
    # Equal sampled utility (both candidates encode to the zero vector), so
    # the score is exactly p * u + (1 - p) * u_fail with u = baseline.
    assert abs(ranked[0].acquisition_score - ((0.9 * 0.5) + (0.1 * -1.0))) < 1.0e-12
    assert abs(ranked[1].acquisition_score - ((0.5 * 0.5) + (0.5 * -1.0))) < 1.0e-12

    # Without an observed failure utility the fold prices failure at the
    # configured pessimistic default: baseline + failure_utility_delta.
    config = load_bayes_layer_config()
    default_fail = 0.5 + config.acquisition.failure_utility_delta
    ranked_default = rank_candidates(
        candidate_pool,
        registry=registry,
        objective_posterior=replace(objective, failure_utility=None),
        feasibility_posterior=feasibility,
    )
    assert (
        abs(ranked_default[0].acquisition_score - ((0.9 * 0.5) + (0.1 * default_fail)))
        < 1.0e-12
    )

    # An inflated failed-row utility is capped at the pessimistic default: a
    # crashed gate printing utility 10.0 can never make failure attractive.
    ranked_inflated = rank_candidates(
        candidate_pool,
        registry=registry,
        objective_posterior=replace(objective, failure_utility=10.0),
        feasibility_posterior=feasibility,
    )
    assert ranked_inflated[0].candidate_id == "cand_safe"
    assert (
        abs(ranked_inflated[0].acquisition_score - ((0.9 * 0.5) + (0.1 * default_fail)))
        < 1.0e-12
    )


def test_predict_valid_probability_is_stable_for_strongly_negative_logits() -> None:
    """A candidate whose every gene contributes the all-failing feature floor
    accumulates a large-magnitude negative logit. The old ``1/(1+exp(-x))``
    sigmoid overflowed ``math.exp`` past ~709 magnitude and raised
    ``OverflowError`` inside ``predict_valid_probability``/``rank_candidates``;
    the sign-split stable form must instead saturate smoothly toward 0.0. The
    per-feature mean here (``_logit(1e-3) - _logit(0.5)``) is exactly the floor
    the real fit path produces for an all-failing feature vs a 0.5 baseline, so
    these posteriors are genuinely reachable."""
    from autoclanker.bayes_layer.surrogate_feasibility import (
        _logit,  # pyright: ignore[reportPrivateUsage]
        _sigmoid,  # pyright: ignore[reportPrivateUsage]
        predict_valid_probability,
    )

    floor_mean = _logit(1e-3) - _logit(0.5)
    # 120 all-failing genes drive the accumulated logit well past the ~-709.78
    # exp-overflow boundary (crossover is ~102 features against a 0.0 baseline).
    n_features = 120
    feature_names = tuple(f"main:gene_{i}=fail" for i in range(n_features))
    posterior = FeasibilityPosterior(
        era_id="era_0",
        baseline_valid_probability=0.0,
        features=tuple(
            PosteriorFeature(
                feature_name=name,
                target_kind="feasibility_logit",
                posterior_mean=floor_mean,
                posterior_variance=0.01,
                support=1000,
                prior_mean=0.0,
            )
            for name in feature_names
        ),
        failure_mode_biases={},
        observation_count=1000,
    )
    candidate = EncodedCandidate(
        candidate_id="all_fail",
        genotype=tuple(
            GeneStateRef(gene_id=f"gene_{i}", state_id="fail")
            for i in range(n_features)
        ),
        main_effects=feature_names,
        pair_effects=(),
        global_features={"active_gene_count": float(n_features)},
    )

    probability = predict_valid_probability(candidate, posterior=posterior)
    assert math.isfinite(probability)
    assert 0.0 <= probability <= 1.0
    # Deeply infeasible: the probability collapses to (rounds to) exactly 0.0.
    assert probability == 0.0

    # The stable sigmoid stays in [0, 1] and never overflows across the full
    # signed range, including the magnitudes that crashed the naive form.
    for logit in (-1000.0, -710.0, -709.0, 0.0, 709.0, 710.0, 1000.0):
        value = _sigmoid(logit)
        assert 0.0 <= value <= 1.0
    assert _sigmoid(0.0) == 0.5
    assert _sigmoid(-1000.0) == 0.0
    assert _sigmoid(1000.0) == 1.0


@covers("M2-006")
def test_commit_gate_fires_on_solved_fixture_within_30_evals() -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    compiled = _empty_bundle(era_id="era_001")
    pool = generate_candidate_pool(registry, compiled_priors=compiled, limit=24)
    observations = [
        adapter.evaluate_candidate(
            era_id="era_001",
            candidate_id=candidate_id,
            genotype=genotype,
            seed=index + 1,
        )
        for index, (candidate_id, genotype) in enumerate(pool.candidates)
    ]
    best_observed = max(observations, key=lambda observation: observation.utility)
    for replicate_seed in (25, 26, 27):
        observations.append(
            adapter.evaluate_candidate(
                era_id="era_001",
                candidate_id=best_observed.candidate_id,
                genotype=best_observed.realized_genotype,
                seed=replicate_seed,
            )
        )
    assert len(observations) <= 30

    era_state = EraState(era_id="era_001", observation_count=len(observations))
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
    ranked = rank_candidates(
        pool.candidates,
        registry=registry,
        objective_posterior=objective,
        feasibility_posterior=feasibility,
        compiled_priors=compiled,
    )
    decision = recommend_commit(
        session_id="s",
        era_id="era_001",
        ranked_candidates=ranked,
        observations=tuple(observations),
        registry=registry,
        objective_posterior=objective,
    )

    # The first in-repo assertion of recommended=True: evidence alone (no
    # beliefs) arms and fires the gate on a solved surface within 30 evals.
    assert decision.recommended is True
    judged = next(
        candidate
        for candidate in ranked
        if candidate.candidate_id == decision.candidate_id
    )
    judged_members = _genotype_members(judged.genotype)
    assert ("parser.matcher", "matcher_compiled") in judged_members
    assert ("parser.plan", "plan_context_pair") in judged_members
    assert decision.gain_probability >= 0.9
    assert decision.predicted_gain >= decision.epsilon_effective
    assert decision.incumbent_candidate_id == "registry_default"
    assert decision.gain_probability_backend == "joint_contrast"


def test_commit_gate_judges_posterior_best_not_thompson_pick(
    monkeypatch: MonkeyPatch,
) -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    compiled = _empty_bundle()
    pair_genotype = _candidate_with_overrides(
        adapter,
        optim_lr="matcher_compiled",
        model_depth="plan_context_pair",
    )
    single_flip_genotype = _candidate_with_overrides(
        adapter,
        optim_lr="matcher_compiled",
    )
    observations = (
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id="single_flip",
            genotype=single_flip_genotype,
            seed=1,
        ),
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id="pair_a",
            genotype=pair_genotype,
            seed=2,
        ),
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id="pair_b",
            genotype=pair_genotype,
            seed=3,
        ),
    )
    era_state = EraState(era_id="era_003", observation_count=len(observations))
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
    assert objective.backend == "exact_joint_linear"

    def _single_flip_draw_wins(
        encoded_candidates: object,
        *,
        objective_posterior: object,
        valid_probabilities: object,
        failure_utility: object,
    ) -> acquisition_module.ThompsonDraws:
        del (
            encoded_candidates,
            objective_posterior,
            valid_probabilities,
            failure_utility,
        )
        return acquisition_module.ThompsonDraws(
            folded_scores=((0.1,), (0.9,)),
            sampled_utilities=((0.1,), (0.9,)),
            sampled_score_mean=(0.1, 0.9),
            sampled_score_std=(0.05, 0.05),
            posterior_win_rate=(0.0, 1.0),
        )

    monkeypatch.setattr(acquisition_module, "_thompson_scores", _single_flip_draw_wins)
    ranked = rank_candidates(
        (
            ("cand_pair", pair_genotype),
            ("cand_single_flip", single_flip_genotype),
        ),
        registry=registry,
        objective_posterior=objective,
        feasibility_posterior=feasibility,
        compiled_priors=compiled,
    )
    # The Thompson exploration pick and the posterior-best diverge here.
    assert ranked[0].candidate_id == "cand_single_flip"

    decision = recommend_commit(
        session_id="s",
        era_id="era_003",
        ranked_candidates=ranked,
        observations=observations,
        registry=registry,
        objective_posterior=objective,
    )

    # The gate judges the posterior-mean argmax, never ranked[0].
    assert decision.candidate_id == "cand_pair"
    assert decision.candidate_id != ranked[0].candidate_id


def test_commit_gate_declines_when_posterior_best_is_incumbent() -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    compiled = _empty_bundle()
    observations = tuple(
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id=f"baseline_{seed}",
            genotype=registry.default_genotype(),
            seed=seed,
        )
        for seed in (1, 2, 3)
    )
    era_state = EraState(era_id="era_003", observation_count=len(observations))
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
    ranked = rank_candidates(
        (("cand_default", registry.default_genotype()),),
        registry=registry,
        objective_posterior=objective,
        feasibility_posterior=feasibility,
        compiled_priors=compiled,
    )

    decision = recommend_commit(
        session_id="s",
        era_id="era_003",
        ranked_candidates=ranked,
        observations=observations,
        registry=registry,
        objective_posterior=objective,
    )

    assert decision.recommended is False
    assert decision.predicted_gain == 0.0
    assert decision.gain_probability == 0.5
    assert "equals the incumbent policy" in decision.reason
    assert decision.incumbent_candidate_id == "registry_default"


def test_commit_gate_contrast_falls_back_to_independent_marginals() -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()

    # Empty ranked candidates: the decision declines with the new thresholds.
    empty_decision = recommend_commit(
        session_id="s",
        era_id="era_003",
        ranked_candidates=(),
        observations=(),
        registry=registry,
        objective_posterior=ObjectivePosterior(
            era_id="era_003",
            baseline_utility=0.0,
            features=(),
            observation_count=0,
        ),
    )
    assert empty_decision.recommended is False
    assert empty_decision.candidate_id is None
    assert "epsilon_commit_floor_min" in empty_decision.thresholds

    heuristic_posterior = ObjectivePosterior(
        era_id="era_003",
        baseline_utility=0.2,
        features=(
            PosteriorFeature(
                feature_name="main:parser.matcher=matcher_compiled",
                target_kind="main_effect",
                posterior_mean=0.4,
                posterior_variance=0.01,
                support=3,
                prior_mean=0.0,
                prior_variance=2.25,
            ),
        ),
        observation_count=3,
        backend="heuristic_independent_normal",
        sampleable=False,
    )
    ranked = (
        RankedCandidate(
            candidate_id="cand_compiled",
            genotype=_candidate_with_overrides(adapter, optim_lr="matcher_compiled"),
            predicted_utility=0.6,
            uncertainty=0.1,
            valid_probability=0.95,
            acquisition_score=0.6,
        ),
    )

    decision = recommend_commit(
        session_id="s",
        era_id="era_003",
        ranked_candidates=ranked,
        observations=(),
        registry=registry,
        objective_posterior=heuristic_posterior,
    )

    # Without a joint covariance the contrast conservatively sums the two
    # marginal variances and records the fallback, never silently.
    assert decision.gain_probability_backend == "independent_marginals"
    assert decision.contrast_std > 0.0
    assert decision.candidate_id == "cand_compiled"
    # No observations: the spread is zero, so the epsilon floor applies.
    assert decision.epsilon_effective == 0.02


def test_query_policy_prefers_candidate_scope_when_uncertainty_is_local_within_family() -> (
    None
):
    beliefs = ingest_human_beliefs(
        load_serialized_payload(ROOT / "examples/human_beliefs/expert_session.json")
    )
    objective = ObjectivePosterior(
        era_id=beliefs.session_context.era_id,
        baseline_utility=0.0,
        features=(),
        observation_count=0,
    )
    ranked = (
        RankedCandidate(
            candidate_id="cand_a",
            genotype=(),
            predicted_utility=1.0,
            uncertainty=0.7,
            valid_probability=0.95,
            acquisition_score=1.0,
            family_id="family_alpha",
        ),
        RankedCandidate(
            candidate_id="cand_b",
            genotype=(),
            predicted_utility=0.98,
            uncertainty=0.6,
            valid_probability=0.95,
            acquisition_score=0.96,
            family_id="family_alpha",
        ),
        RankedCandidate(
            candidate_id="cand_c",
            genotype=(),
            predicted_utility=0.5,
            uncertainty=0.1,
            valid_probability=0.95,
            acquisition_score=0.35,
            family_id="family_beta",
        ),
    )

    queries = suggest_queries(objective, beliefs=beliefs, ranked_candidates=ranked)

    assert queries[0].comparison_scope == "candidate"
    assert queries[0].candidate_ids == ("cand_a", "cand_b")


def test_query_policy_prefers_family_scope_when_cross_family_uncertainty_is_localized() -> (
    None
):
    beliefs = ingest_human_beliefs(
        load_serialized_payload(ROOT / "examples/human_beliefs/expert_session.json")
    )
    objective = ObjectivePosterior(
        era_id=beliefs.session_context.era_id,
        baseline_utility=0.0,
        features=(),
        observation_count=0,
    )
    ranked = (
        RankedCandidate(
            candidate_id="cand_a",
            genotype=(),
            predicted_utility=1.0,
            uncertainty=0.55,
            valid_probability=0.95,
            acquisition_score=1.0,
            family_id="family_alpha",
        ),
        RankedCandidate(
            candidate_id="cand_same_family",
            genotype=(),
            predicted_utility=0.8,
            uncertainty=0.1,
            valid_probability=0.95,
            acquisition_score=0.4,
            family_id="family_alpha",
        ),
        RankedCandidate(
            candidate_id="cand_family_beta",
            genotype=(),
            predicted_utility=0.95,
            uncertainty=0.6,
            valid_probability=0.95,
            acquisition_score=0.96,
            family_id="family_beta",
        ),
    )

    queries = suggest_queries(objective, beliefs=beliefs, ranked_candidates=ranked)

    assert queries[0].comparison_scope == "family"
    assert queries[0].candidate_ids == ("cand_a", "cand_family_beta")
    assert queries[0].family_ids == ("family_alpha", "family_beta")


def test_thompson_fallback_reason_variants() -> None:
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    candidate_pool = (("cand_reason", registry.default_genotype()),)
    feasibility = FeasibilityPosterior(
        era_id="era_reason",
        baseline_valid_probability=1.0,
        features=(),
        failure_mode_biases={},
        observation_count=0,
    )

    def _fallback_reason_for(objective: ObjectivePosterior) -> str | None:
        ranked = rank_candidates(
            candidate_pool,
            registry=registry,
            objective_posterior=objective,
            feasibility_posterior=feasibility,
        )
        return ranked[0].acquisition_fallback_reason

    assert (
        _fallback_reason_for(
            ObjectivePosterior(
                era_id="era_reason",
                baseline_utility=0.0,
                features=(),
                observation_count=1,
                backend="heuristic_independent_normal",
            )
        )
        == "objective_backend_not_exact_joint_linear"
    )
    assert (
        _fallback_reason_for(
            ObjectivePosterior(
                era_id="era_reason",
                baseline_utility=0.0,
                features=(),
                observation_count=1,
                backend="exact_joint_linear",
                sampleable=False,
                fallback_reason="exact_fit_abandoned",
            )
        )
        == "exact_fit_abandoned"
    )
    assert (
        _fallback_reason_for(
            ObjectivePosterior(
                era_id="era_reason",
                baseline_utility=0.0,
                features=(),
                observation_count=1,
                backend="exact_joint_linear",
                sampleable=True,
                feature_order=(),
                posterior_mean_vector=(0.0,),
                posterior_covariance=((1.0,),),
            )
        )
        == "objective_sampling_metadata_missing"
    )


@covers("M2-002")
def test_fit_objective_surrogate_records_fallback_for_non_finite_utilities() -> None:
    """A NaN utility handed directly to the fit (bypassing intake
    validation, e.g. a historical artifact or a direct library caller)
    must never silently turn the whole posterior into NaN: the fit routes
    to the heuristic backend with the corrupt rows excluded and an
    explicit fallback_reason recorded — fallbacks are recorded, never
    silent."""
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    clean = adapter.evaluate_candidate(
        era_id="era_003",
        candidate_id="cand_clean",
        genotype=_candidate_with_overrides(
            adapter,
            optim_lr="matcher_compiled",
            model_depth="plan_context_pair",
        ),
        seed=1,
    )
    poisoned = replace(
        adapter.evaluate_candidate(
            era_id="era_003",
            candidate_id="cand_poisoned",
            genotype=registry.default_genotype(),
            seed=2,
        ),
        utility=float("nan"),
    )

    posterior = fit_objective_surrogate(
        (clean, poisoned),
        registry=registry,
        compiled_priors=_empty_bundle(),
        era_state=EraState(era_id="era_003", observation_count=2),
    )

    assert posterior.fallback_reason is not None
    assert "non_finite_observation_metrics_excluded" in posterior.fallback_reason
    assert "1 observation(s)" in posterior.fallback_reason
    assert math.isfinite(posterior.baseline_utility)
    for feature in posterior.features:
        assert math.isfinite(feature.posterior_mean)
        assert math.isfinite(feature.posterior_variance)

    # An infinite delta_perf is caught by the same guard.
    infinite = replace(clean, delta_perf=float("inf"))
    infinite_posterior = fit_objective_surrogate(
        (infinite,),
        registry=registry,
        compiled_priors=_empty_bundle(),
        era_state=EraState(era_id="era_003", observation_count=1),
    )
    assert infinite_posterior.fallback_reason is not None
    assert (
        "non_finite_observation_metrics_excluded" in infinite_posterior.fallback_reason
    )


def test_fit_objective_surrogate_records_fallback_for_non_finite_noise_floor() -> None:
    """A NaN observation-noise floor (a direct library caller building its own
    config that bypassed load-time validation) must not crash the exact
    posterior: numpy.linalg.cond runs an SVD that raises LinAlgError on a
    non-finite precision matrix *before* the condition-number check can route
    to a fallback. The pre-cond finiteness screen routes to the recorded
    heuristic backend instead, keeping fallbacks recorded, never a crash."""
    adapter = _make_fixture_adapter()
    registry = adapter.build_registry()
    finite = adapter.evaluate_candidate(
        era_id="era_003",
        candidate_id="cand_finite",
        genotype=_candidate_with_overrides(
            adapter,
            optim_lr="matcher_compiled",
            model_depth="plan_context_pair",
        ),
        seed=1,
    )
    assert math.isfinite(finite.utility) and math.isfinite(finite.delta_perf)

    base_config = load_bayes_layer_config()
    nan_floor_surrogate = replace(
        base_config.objective_surrogate,
        observation_noise_floor=float("nan"),
    )
    nan_floor_config = replace(
        base_config,
        objective_surrogate=nan_floor_surrogate,
    )

    posterior = fit_objective_surrogate(
        (finite,),
        registry=registry,
        compiled_priors=_empty_bundle(),
        era_state=EraState(era_id="era_003", observation_count=1),
        config=nan_floor_config,
    )

    assert posterior.fallback_reason == "exact_joint_linear_non_finite_precision"
    assert math.isfinite(posterior.baseline_utility)
    for feature in posterior.features:
        assert math.isfinite(feature.posterior_mean)
        assert math.isfinite(feature.posterior_variance)


def test_load_bayes_layer_config_rejects_non_finite_noise_floor(tmp_path: Path) -> None:
    """A non-finite numeric in the bayes-layer config (a YAML ``.nan`` noise
    floor) is refused at load: _require_float enforces finiteness, so a NaN
    floor can never be stored on the config and later crash the exact posterior
    in numpy.linalg.cond before its recorded fallback runs."""
    from autoclanker.bayes_layer.config import DEFAULT_BAYES_LAYER_CONFIG_PATH
    from autoclanker.bayes_layer.types import ValidationFailure as _ValidationFailure

    base_text = DEFAULT_BAYES_LAYER_CONFIG_PATH.read_text(encoding="utf-8")
    for bad_token in (".nan", ".inf", "-.inf"):
        poisoned = base_text.replace("floor: 1.0e-4", f"floor: {bad_token}")
        assert poisoned != base_text
        bad_path = tmp_path / f"config_{bad_token.strip('.-')}.yaml"
        bad_path.write_text(poisoned, encoding="utf-8")
        with pytest.raises(_ValidationFailure, match="finite"):
            load_bayes_layer_config(bad_path)


def test_load_bayes_layer_config_rejects_non_positive_noise(tmp_path: Path) -> None:
    """A zero or negative observation-noise floor/default is refused at load:
    both are divisors in the exact and heuristic objective posteriors
    (``_observation_precision`` divides by ``max(floor, ...)``; the heuristic
    backend divides by ``max(floor, sigma2_pool, ...)``), so a ``0.0`` value
    passes the finiteness check yet drives those divisions to a
    ZeroDivisionError at fit time. ``_require_positive_float`` enforces the
    finite-precision contract at intake, before any division site — the value
    can never reach the fitting loop and crash it loudly."""
    from autoclanker.bayes_layer.config import DEFAULT_BAYES_LAYER_CONFIG_PATH
    from autoclanker.bayes_layer.types import ValidationFailure as _ValidationFailure

    base_text = DEFAULT_BAYES_LAYER_CONFIG_PATH.read_text(encoding="utf-8")
    # Both noise divisors and both non-positive tokens: a 0.0 floor, a 0.0
    # default, and a negative floor must each be rejected at load.
    cases = (
        ("floor: 1.0e-4", "floor: 0.0", "positive"),
        ("default: 0.25", "default: 0.0", "positive"),
        ("floor: 1.0e-4", "floor: -1.0e-4", "positive"),
    )
    for old, new, match in cases:
        poisoned = base_text.replace(old, new)
        assert poisoned != base_text
        bad_path = tmp_path / f"config_{new.replace(' ', '').replace(':', '_')}.yaml"
        bad_path.write_text(poisoned, encoding="utf-8")
        with pytest.raises(_ValidationFailure, match=match):
            load_bayes_layer_config(bad_path)


def test_load_bayes_layer_config_rejects_non_positive_min_contrast_std(
    tmp_path: Path,
) -> None:
    """A zero or negative ``commit.min_contrast_std`` is refused at load,
    mirroring the observation-noise fix: it is the floor of the commit
    gain-probability divisor (``predicted_gain / max(contrast_std,
    min_contrast_std)`` in ``commit_policy``), so a ``0.0`` floor divides by
    zero on a zero-contrast incumbent/candidate pair, and a negative floor
    yields a non-physical divisor. ``_require_positive_float`` enforces
    positivity at intake, before the divisor is ever reached."""
    from autoclanker.bayes_layer.config import DEFAULT_BAYES_LAYER_CONFIG_PATH
    from autoclanker.bayes_layer.types import ValidationFailure as _ValidationFailure

    base_text = DEFAULT_BAYES_LAYER_CONFIG_PATH.read_text(encoding="utf-8")
    for replacement in ("min_contrast_std: 0.0", "min_contrast_std: -1.0e-6"):
        poisoned = base_text.replace("min_contrast_std: 1.0e-6", replacement)
        assert poisoned != base_text
        bad_path = (
            tmp_path / f"config_{replacement.replace(' ', '').replace(':', '_')}.yaml"
        )
        bad_path.write_text(poisoned, encoding="utf-8")
        with pytest.raises(_ValidationFailure, match="positive"):
            load_bayes_layer_config(bad_path)
