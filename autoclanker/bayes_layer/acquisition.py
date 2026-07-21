from __future__ import annotations

import hashlib
import itertools

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy

from autoclanker.bayes_layer.config import BayesLayerConfig, load_bayes_layer_config
from autoclanker.bayes_layer.feature_encoder import strategy_materialization_groups
from autoclanker.bayes_layer.registry import GeneRegistry
from autoclanker.bayes_layer.surrogate_feasibility import predict_valid_probability
from autoclanker.bayes_layer.surrogate_objective import encode_and_score_candidate
from autoclanker.bayes_layer.types import (
    CandidatePool,
    CompiledPriorBundle,
    EncodedCandidate,
    FeasibilityPosterior,
    FrontierCandidate,
    GeneStateRef,
    ObjectivePosterior,
    RankedCandidate,
    SessionFailure,
    ValidationFailure,
)

_THOMPSON_DRAW_COUNT = 32
_OPTIMISM_WEIGHT = 0.5
_SAMPLE_JITTER_STEPS = (0.0, 1.0e-10, 1.0e-8, 1.0e-6)


def genotype_matches_pattern_ref(
    genotype: Sequence[GeneStateRef],
    target_ref: str,
    *,
    registry: GeneRegistry,
) -> bool:
    """Return True when the pattern's members are a subset of the genotype.

    Pattern refs use the ``pattern:g1=s1,g2=s2,...`` format emitted by
    ``GeneRegistry.pattern_ref``. Matching uses subset semantics — a candidate
    is matched when it contains every listed gene-state member — never
    full-string equality. Malformed refs return False; operator-authored data
    must never crash matching.
    """

    if not target_ref.startswith("pattern:"):
        return False
    body = target_ref.removeprefix("pattern:")
    if not body:
        return False
    members: set[tuple[str, str]] = set()
    for chunk in body.split(","):
        if "=" not in chunk:
            return False
        gene_id, state_id = chunk.split("=", maxsplit=1)
        if not gene_id or not state_id:
            return False
        members.add((gene_id, state_id))
    try:
        canonical = registry.canonicalize_members(genotype)
    except ValidationFailure:
        canonical = tuple(genotype)
    genotype_members = {(ref.gene_id, ref.state_id) for ref in canonical}
    return members.issubset(genotype_members)


def masked_candidate_ids(
    candidates: Sequence[tuple[str, Sequence[GeneStateRef]]],
    *,
    registry: GeneRegistry,
    compiled_priors: CompiledPriorBundle | None,
) -> tuple[str, ...]:
    """Return the candidate IDs excluded by compiled hard masks."""

    if compiled_priors is None or not compiled_priors.hard_masks:
        return ()
    mask_refs = tuple(spec.item.target_ref for spec in compiled_priors.hard_masks)
    return tuple(
        candidate_id
        for candidate_id, genotype in candidates
        if any(
            genotype_matches_pattern_ref(genotype, mask_ref, registry=registry)
            for mask_ref in mask_refs
        )
    )


def generate_candidate_pool(
    registry: GeneRegistry,
    *,
    compiled_priors: CompiledPriorBundle,
    limit: int = 24,
) -> CandidatePool:
    default_genotype = list(registry.default_genotype(materializable_only=True))
    default_by_gene = {ref.gene_id: ref for ref in default_genotype}
    candidates: list[tuple[str, tuple[GeneStateRef, ...]]] = []
    seen: set[tuple[str, ...]] = set()
    mask_refs = tuple(spec.item.target_ref for spec in compiled_priors.hard_masks)
    mask_filtered_count = 0

    def add_candidate(genotype: Sequence[GeneStateRef]) -> None:
        nonlocal mask_filtered_count
        ordered = tuple(sorted(genotype, key=registry.sort_key))
        signature = tuple(ref.canonical_key for ref in ordered)
        if signature in seen or len(candidates) >= limit:
            return
        if any(
            genotype_matches_pattern_ref(ordered, mask_ref, registry=registry)
            for mask_ref in mask_refs
        ):
            # Filter before ID assignment so cand_auto IDs stay contiguous
            # and deterministic; count each distinct masked genotype once.
            seen.add(signature)
            mask_filtered_count += 1
            return
        seen.add(signature)
        candidates.append((f"cand_auto_{len(candidates) + 1:03d}", ordered))

    add_candidate(default_genotype)
    for gene_id in registry.materializable_gene_ids():
        definition = registry.genes[gene_id]
        for state_id in definition.states:
            if state_id == definition.default_state:
                continue
            genotype = dict(default_by_gene)
            genotype[gene_id] = GeneStateRef(gene_id=gene_id, state_id=state_id)
            add_candidate(tuple(genotype.values()))
    for spec in compiled_priors.pair_priors:
        pair_body = spec.item.target_ref.removeprefix("pair:")
        first, second = pair_body.split("+", maxsplit=1)
        first_gene, first_state = first.split("=", maxsplit=1)
        second_gene, second_state = second.split("=", maxsplit=1)
        if (
            first_gene not in default_by_gene
            or second_gene not in default_by_gene
            or not registry.genes[first_gene].materializable
            or not registry.genes[second_gene].materializable
        ):
            continue
        genotype = dict(default_by_gene)
        genotype[first_gene] = GeneStateRef(gene_id=first_gene, state_id=first_state)
        genotype[second_gene] = GeneStateRef(gene_id=second_gene, state_id=second_state)
        add_candidate(tuple(genotype.values()))
    for required_main_refs in strategy_materialization_groups(registry):
        genotype = dict(default_by_gene)
        valid_group = True
        for target_ref in required_main_refs:
            ref_body = target_ref.removeprefix("main:")
            if "=" not in ref_body:
                valid_group = False
                break
            gene_id, state_id = ref_body.split("=", maxsplit=1)
            definition = registry.genes.get(gene_id)
            if definition is None or not definition.materializable:
                valid_group = False
                break
            genotype[gene_id] = GeneStateRef(gene_id=gene_id, state_id=state_id)
        if valid_group:
            add_candidate(tuple(genotype.values()))

    # Full-factorial completion: fill remaining capacity deterministically so
    # joint non-default combinations are reachable by the automatic pool.
    # Genes iterate in sorted order with states in declaration order; the
    # rightmost gene varies fastest. add_candidate dedupes by canonical
    # signature and respects the limit, so existing positional IDs stay stable.
    gene_ids = sorted(registry.materializable_gene_ids())
    state_axes = [
        tuple(
            GeneStateRef(gene_id=gene_id, state_id=state_id)
            for state_id in registry.genes[gene_id].states
        )
        for gene_id in gene_ids
    ]
    reachable_count = 1
    for axis in state_axes:
        reachable_count *= len(axis)
    for combination in itertools.product(*state_axes):
        if len(candidates) >= limit:
            break
        add_candidate(combination)

    enumerated = tuple(candidates[:limit])
    return CandidatePool(
        candidates=enumerated,
        enumerated_count=len(enumerated),
        reachable_count=reachable_count,
        coverage=min(1.0, len(enumerated) / float(reachable_count)),
        mask_filtered_count=mask_filtered_count,
    )


def _candidate_influence_summary(
    encoded: EncodedCandidate,
    *,
    registry: GeneRegistry,
    feasibility_posterior: FeasibilityPosterior,
    compiled_priors: CompiledPriorBundle | None,
) -> tuple[str, ...]:
    if compiled_priors is None:
        return ()
    active_refs = set(encoded.main_effects) | set(encoded.pair_effects)
    active_refs.add(registry.pattern_ref(encoded.genotype))
    active_refs.update(registry.vram_ref(ref) for ref in encoded.genotype)
    active_refs.update(
        registry.feasibility_ref(ref, failure_mode)
        for ref in encoded.genotype
        for failure_mode in feasibility_posterior.failure_mode_biases
    )
    summaries: list[str] = []
    for spec in compiled_priors.all_items:
        matched = spec.item.target_ref in active_refs
        if not matched and spec.item.target_kind in ("mask", "screening_hint"):
            # Pattern-scoped specs match by subset semantics: in registries
            # with more genes than the pattern scope, the full-genotype
            # pattern_ref never string-equals the spec's target_ref.
            matched = genotype_matches_pattern_ref(
                encoded.genotype,
                spec.item.target_ref,
                registry=registry,
            )
        if not matched:
            continue
        summaries.append(f"{spec.source_belief_id} -> {spec.item.target_ref}")
        if len(summaries) >= 4:
            break
    return tuple(summaries)


def _objective_feature_index(posterior: ObjectivePosterior) -> dict[str, int]:
    return {
        feature_name: index
        for index, feature_name in enumerate(posterior.feature_order)
    }


def _objective_pair_whitelist(posterior: ObjectivePosterior) -> set[str]:
    return {
        feature_name
        for feature_name in posterior.feature_order
        if feature_name.startswith("pair:")
    }


def _encoded_feature_vector(
    encoded: EncodedCandidate,
    *,
    posterior: ObjectivePosterior,
) -> numpy.ndarray:
    vector = numpy.zeros(len(posterior.feature_order), dtype=float)
    feature_index = _objective_feature_index(posterior)
    for feature_name in encoded.main_effects:
        index = feature_index.get(feature_name)
        if index is not None:
            vector[index] = 1.0
    for feature_name in encoded.pair_effects:
        index = feature_index.get(feature_name)
        if index is not None:
            vector[index] = 1.0
    for global_name, value in encoded.global_features.items():
        feature_name = f"global:{global_name}"
        index = feature_index.get(feature_name)
        if index is not None:
            vector[index] = float(value)
    return vector


def _sample_factor(covariance: numpy.ndarray) -> numpy.ndarray | None:
    identity = numpy.eye(covariance.shape[0], dtype=float)
    for jitter in _SAMPLE_JITTER_STEPS:
        try:
            return numpy.linalg.cholesky(covariance + (jitter * identity))
        except numpy.linalg.LinAlgError:
            continue
    return None


def _thompson_seed(
    objective_posterior: ObjectivePosterior,
    candidate_ids: Sequence[str],
) -> int:
    """Deterministic sampling seed salted with the posterior state.

    Hashes the era, backend, observation count, the rounded posterior mean
    vector and covariance rows, and the candidate ids in order. The same
    (posterior, pool) therefore always produces the same ranking — the
    required-gate determinism contract — while any new observation changes the
    posterior and re-rolls the draws, so the exploration pick can never freeze
    for the lifetime of a fixed pool.
    """

    digest = hashlib.sha256()
    digest.update(objective_posterior.era_id.encode("utf-8"))
    digest.update(objective_posterior.backend.encode("utf-8"))
    digest.update(str(objective_posterior.observation_count).encode("utf-8"))
    digest.update(
        repr(
            tuple(
                round(value, 12) for value in objective_posterior.posterior_mean_vector
            )
        ).encode("utf-8")
    )
    for row in objective_posterior.posterior_covariance:
        digest.update(repr(tuple(round(value, 12) for value in row)).encode("utf-8"))
    for candidate_id in candidate_ids:
        digest.update(candidate_id.encode("utf-8"))
    return int.from_bytes(digest.digest()[:8], byteorder="big", signed=False)


@dataclass(frozen=True, slots=True)
class ThompsonDraws:
    """Full folded Thompson score matrix plus per-candidate diagnostics.

    ``folded_scores[c][k]`` is the expected-utility fold of draw ``k`` for
    candidate ``c``: ``p_c * u_{c,k} + (1 - p_c) * u_fail``.
    ``sampled_utilities`` holds the unfolded ``u_{c,k}`` draws. The mean/std
    diagnostics and ``posterior_win_rate`` are computed over folded scores.
    """

    folded_scores: tuple[tuple[float, ...], ...]
    sampled_utilities: tuple[tuple[float, ...], ...]
    sampled_score_mean: tuple[float, ...]
    sampled_score_std: tuple[float, ...]
    posterior_win_rate: tuple[float, ...]


def _thompson_scores(
    encoded_candidates: Sequence[EncodedCandidate],
    *,
    objective_posterior: ObjectivePosterior,
    valid_probabilities: Sequence[float],
    failure_utility: float,
) -> ThompsonDraws | None:
    if (
        objective_posterior.backend != "exact_joint_linear"
        or not objective_posterior.sampleable
        or not objective_posterior.posterior_covariance
        or not objective_posterior.posterior_mean_vector
        or not objective_posterior.feature_order
    ):
        return None

    covariance = numpy.asarray(objective_posterior.posterior_covariance, dtype=float)
    mean_vector = numpy.asarray(objective_posterior.posterior_mean_vector, dtype=float)
    factor = _sample_factor(covariance)
    if factor is None:
        return None

    candidate_matrix = numpy.vstack(
        [
            _encoded_feature_vector(candidate, posterior=objective_posterior)
            for candidate in encoded_candidates
        ]
    )
    rng = numpy.random.default_rng(
        _thompson_seed(
            objective_posterior,
            [candidate.candidate_id for candidate in encoded_candidates],
        )
    )
    draws = rng.standard_normal(
        (mean_vector.shape[0], _THOMPSON_DRAW_COUNT),
        dtype=float,
    )
    sampled_coefficients = mean_vector[:, None] + (factor @ draws)
    sampled_utilities = objective_posterior.baseline_utility + (
        candidate_matrix @ sampled_coefficients
    )
    valid_probability_vector = numpy.asarray(valid_probabilities, dtype=float)[:, None]
    # Expected-utility fold: failure is priced at its actual cost, not at an
    # implicit utility of zero.
    folded_scores = (valid_probability_vector * sampled_utilities) + (
        (1.0 - valid_probability_vector) * failure_utility
    )
    sampled_score_mean = folded_scores.mean(axis=1)
    sampled_score_std = folded_scores.std(axis=1)
    winner_indices = folded_scores.argmax(axis=0)
    posterior_win_rate = numpy.array(
        [
            float((winner_indices == index).sum()) / float(folded_scores.shape[1])
            for index in range(folded_scores.shape[0])
        ],
        dtype=float,
    )
    return ThompsonDraws(
        folded_scores=tuple(
            tuple(float(value) for value in row) for row in folded_scores
        ),
        sampled_utilities=tuple(
            tuple(float(value) for value in row) for row in sampled_utilities
        ),
        sampled_score_mean=tuple(float(item) for item in sampled_score_mean),
        sampled_score_std=tuple(float(item) for item in sampled_score_std),
        posterior_win_rate=tuple(float(item) for item in posterior_win_rate),
    )


def _thompson_slot_selection(
    folded_scores: Sequence[Sequence[float]],
    candidate_ids: Sequence[str],
) -> tuple[tuple[int, int], ...]:
    """Assign each ranking slot one independent posterior draw.

    Slot ``j`` consumes draw column ``j mod K`` and takes the argmax of that
    column over the still-unranked candidates (ties break on ascending
    candidate id), so a batch consumer reading the top N gets N independent
    draws instead of a single draw's total order. Returns
    ``((candidate_index, draw_column), ...)`` in slot order.
    """

    if not folded_scores:
        return ()
    draw_count = len(folded_scores[0])
    remaining = list(range(len(candidate_ids)))
    selection: list[tuple[int, int]] = []
    for slot in range(len(candidate_ids)):
        column = slot % draw_count
        best_index = remaining[0]
        best_key = (-folded_scores[best_index][column], candidate_ids[best_index])
        for index in remaining[1:]:
            key = (-folded_scores[index][column], candidate_ids[index])
            if key < best_key:
                best_index = index
                best_key = key
        remaining.remove(best_index)
        selection.append((best_index, column))
    return tuple(selection)


def _thompson_fallback_reason(
    objective_posterior: ObjectivePosterior,
) -> str:
    if objective_posterior.observation_count <= 0:
        return "insufficient_observations_for_sampled_acquisition"
    if objective_posterior.backend != "exact_joint_linear":
        return "objective_backend_not_exact_joint_linear"
    if not objective_posterior.sampleable:
        return (
            objective_posterior.fallback_reason or "objective_posterior_not_sampleable"
        )
    if (
        not objective_posterior.posterior_covariance
        or not objective_posterior.posterior_mean_vector
        or not objective_posterior.feature_order
    ):
        return "objective_sampling_metadata_missing"
    return "sampling_factorization_failed"


def _optimistic_scores(
    predicted_utilities: Sequence[float],
    uncertainties: Sequence[float],
    valid_probabilities: Sequence[float],
    *,
    failure_utility: float,
) -> tuple[float, ...]:
    return tuple(
        float(
            (valid_probability * (predicted + (_OPTIMISM_WEIGHT * uncertainty)))
            + ((1.0 - valid_probability) * failure_utility)
        )
        for predicted, uncertainty, valid_probability in zip(
            predicted_utilities,
            uncertainties,
            valid_probabilities,
            strict=True,
        )
    )


def _effective_failure_utility(
    objective_posterior: ObjectivePosterior,
    *,
    failure_utility_delta: float,
) -> float:
    """Utility assigned to the failure branch of the expected-utility fold.

    Uses the mean recorded utility of observed failures when one exists,
    capped at the configured pessimistic default
    (``baseline_utility + failure_utility_delta``): observed evidence can only
    deepen the failure penalty, never lift it, so a failed gate that printed
    an inflated utility cannot make failing look attractive.
    """

    default = objective_posterior.baseline_utility + failure_utility_delta
    if objective_posterior.failure_utility is None:
        return default
    return min(objective_posterior.failure_utility, default)


def rank_candidates(
    candidates: Sequence[tuple[str, Sequence[GeneStateRef]]],
    *,
    registry: GeneRegistry,
    objective_posterior: ObjectivePosterior,
    feasibility_posterior: FeasibilityPosterior,
    compiled_priors: CompiledPriorBundle | None = None,
    frontier_candidates: Mapping[str, FrontierCandidate] | None = None,
    config: BayesLayerConfig | None = None,
) -> tuple[RankedCandidate, ...]:
    active_config = config or load_bayes_layer_config()
    # Hard masks are enforced as filters, never soft penalties: masked
    # candidates are excluded from the returned ranking entirely (surfaced
    # additively via posterior-summary masked_candidate_ids).
    masked_ids = set(
        masked_candidate_ids(
            candidates,
            registry=registry,
            compiled_priors=compiled_priors,
        )
    )
    if masked_ids and compiled_priors is not None:
        unmasked = [
            (candidate_id, genotype)
            for candidate_id, genotype in candidates
            if candidate_id not in masked_ids
        ]
        if not unmasked:
            # A frontier whose every candidate is hard-masked is a recorded
            # domain failure naming the masks, never a raw numeric crash:
            # the operator supplied candidates their own applied beliefs bar.
            matched_mask_refs = sorted(
                {
                    spec.item.target_ref
                    for spec in compiled_priors.hard_masks
                    if any(
                        genotype_matches_pattern_ref(
                            genotype,
                            spec.item.target_ref,
                            registry=registry,
                        )
                        for _candidate_id, genotype in candidates
                    )
                }
            )
            raise SessionFailure(
                f"All {len(masked_ids)} frontier candidate(s) are excluded by "
                f"compiled hard masks ({', '.join(matched_mask_refs)}). "
                "Supply at least one unmasked candidate or revise the mask "
                "beliefs."
            )
        candidates = unmasked
    if not candidates:
        # Empty pools rank to an empty tuple (automatic pools filter masked
        # genotypes before IDs are assigned, so a fully masked registry lands
        # here); reaching Thompson sampling with zero candidates would crash
        # in numpy.vstack.
        return ()
    pair_whitelist = _objective_pair_whitelist(objective_posterior) or {
        feature.feature_name
        for feature in objective_posterior.features
        if feature.target_kind == "pair_effect"
    }

    encoded_candidates: list[EncodedCandidate] = []
    predicted_utilities: list[float] = []
    uncertainties: list[float] = []
    valid_probabilities: list[float] = []
    for candidate_id, genotype in candidates:
        encoded, predicted_utility, uncertainty = encode_and_score_candidate(
            candidate_id,
            genotype,
            registry=registry,
            posterior=objective_posterior,
            pair_whitelist=pair_whitelist or None,
        )
        encoded_candidates.append(encoded)
        predicted_utilities.append(predicted_utility)
        uncertainties.append(uncertainty)
        valid_probabilities.append(
            predict_valid_probability(encoded, posterior=feasibility_posterior)
        )

    failure_utility = _effective_failure_utility(
        objective_posterior,
        failure_utility_delta=active_config.acquisition.failure_utility_delta,
    )
    draws = _thompson_scores(
        encoded_candidates,
        objective_posterior=objective_posterior,
        valid_probabilities=valid_probabilities,
        failure_utility=failure_utility,
    )
    optimistic_scores = _optimistic_scores(
        predicted_utilities,
        uncertainties,
        valid_probabilities,
        failure_utility=failure_utility,
    )
    requested_thompson = (
        active_config.acquisition.kind == "constrained_thompson_sampling"
    )
    use_thompson = (
        requested_thompson
        and objective_posterior.observation_count > 0
        and draws is not None
    )
    acquisition_fallback_reason = (
        None
        if use_thompson or not requested_thompson
        else _thompson_fallback_reason(objective_posterior)
    )
    # One independent posterior draw per ranking slot: slot j is decided by
    # draw column j mod K over the not-yet-ranked candidates.
    slot_selection: tuple[tuple[int, int], ...] = ()
    column_by_index: dict[int, int] = {}
    if use_thompson and draws is not None:
        slot_selection = _thompson_slot_selection(
            draws.folded_scores,
            [encoded.candidate_id for encoded in encoded_candidates],
        )
        column_by_index = {index: column for index, column in slot_selection}

    ranked: list[RankedCandidate] = []
    for index, encoded in enumerate(encoded_candidates):
        frontier_candidate = (
            None
            if frontier_candidates is None
            else frontier_candidates.get(encoded.candidate_id)
        )
        predicted_utility = predicted_utilities[index]
        uncertainty = uncertainties[index]
        valid_probability = valid_probabilities[index]
        acquisition_score = (
            draws.folded_scores[index][column_by_index[index]]
            if use_thompson and draws is not None
            else optimistic_scores[index]
        )
        rationale: list[str] = []
        if valid_probability >= 0.8:
            rationale.append("high feasibility")
        # Uncertainties are honest now (epistemic covariance + unmodeled-main
        # prior variance, no constant floor): fully modeled candidates fall
        # well below this threshold while never-modeled ones exceed it.
        if uncertainty >= 0.6:
            rationale.append("informative uncertainty")
        if predicted_utility >= objective_posterior.baseline_utility:
            rationale.append("above incumbent baseline")
        if use_thompson:
            rationale.append("ranked by sampled finite-pool posterior draw")
        elif acquisition_fallback_reason is not None:
            rationale.append(
                f"sampled acquisition unavailable: {acquisition_fallback_reason}"
            )
        ranked.append(
            RankedCandidate(
                candidate_id=encoded.candidate_id,
                genotype=encoded.genotype,
                predicted_utility=predicted_utility,
                uncertainty=uncertainty,
                valid_probability=valid_probability,
                acquisition_score=acquisition_score,
                objective_backend=objective_posterior.backend,
                acquisition_backend=(
                    "constrained_thompson_sampling"
                    if use_thompson
                    else "optimistic_upper_confidence"
                ),
                acquisition_fallback_reason=acquisition_fallback_reason,
                sampled_utility=(
                    None
                    if draws is None or not use_thompson
                    else draws.sampled_utilities[index][column_by_index[index]]
                ),
                sampled_score_mean=(
                    None
                    if draws is None or not use_thompson
                    else draws.sampled_score_mean[index]
                ),
                sampled_score_std=(
                    None
                    if draws is None or not use_thompson
                    else draws.sampled_score_std[index]
                ),
                posterior_win_rate=(
                    None
                    if draws is None or not use_thompson
                    else draws.posterior_win_rate[index]
                ),
                rationale=tuple(rationale),
                influence_summary=_candidate_influence_summary(
                    encoded,
                    registry=registry,
                    feasibility_posterior=feasibility_posterior,
                    compiled_priors=compiled_priors,
                ),
                family_id=(
                    None if frontier_candidate is None else frontier_candidate.family_id
                ),
                origin_kind=(
                    None
                    if frontier_candidate is None
                    else frontier_candidate.origin_kind
                ),
                parent_candidate_ids=(
                    ()
                    if frontier_candidate is None
                    else frontier_candidate.parent_candidate_ids
                ),
                parent_belief_ids=(
                    ()
                    if frontier_candidate is None
                    else frontier_candidate.parent_belief_ids
                ),
                origin_query_ids=(
                    ()
                    if frontier_candidate is None
                    else frontier_candidate.origin_query_ids
                ),
                notes=None if frontier_candidate is None else frontier_candidate.notes,
                budget_weight=(
                    None
                    if frontier_candidate is None
                    else frontier_candidate.budget_weight
                ),
            )
        )

    if use_thompson and slot_selection:
        # Slot order IS the ranking under Thompson selection: each position
        # was already decided by its own independent draw.
        return tuple(ranked[index] for index, _column in slot_selection)
    return tuple(
        sorted(
            ranked,
            key=lambda candidate: (
                -candidate.acquisition_score,
                -candidate.valid_probability,
                -candidate.predicted_utility,
                candidate.candidate_id,
            ),
        )
    )
