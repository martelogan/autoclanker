from __future__ import annotations

import math
import re

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from statistics import fmean

import numpy

from autoclanker.bayes_layer.config import (
    BayesLayerConfig,
    ObjectiveSurrogateConfig,
    load_bayes_layer_config,
)
from autoclanker.bayes_layer.feature_encoder import (
    aggregate_eval_results,
    encode_candidate,
    iter_feature_memberships,
)
from autoclanker.bayes_layer.registry import GeneRegistry
from autoclanker.bayes_layer.types import (
    AggregatedObservation,
    CompiledPriorBundle,
    EncodedCandidate,
    EraState,
    GeneStateRef,
    ObjectivePosterior,
    PosteriorFeature,
    ValidationFailure,
    ValidEvalResult,
)

_DEFAULT_PRIOR_VARIANCE = 1.5**2
_MIN_PRIOR_VARIANCE = 0.05
_FIT_JITTER_STEPS = (0.0, 1.0e-8, 1.0e-6, 1.0e-4)
_SAMPLE_JITTER_STEPS = (0.0, 1.0e-10, 1.0e-8, 1.0e-6)
_MAX_CONDITION_NUMBER = 1.0e9


def _config_with_finite_noise_floor(config: BayesLayerConfig) -> BayesLayerConfig:
    """Return ``config`` with a guaranteed-finite observation noise floor.

    ``load_bayes_layer_config`` rejects a non-finite floor at intake, but a
    direct library caller can hand-build a ``BayesLayerConfig`` dataclass whose
    floor is NaN/inf. Both fit backends read that floor when flooring
    observation variance, so falling back with the same poisoned config would
    still emit NaN features. Substituting the finite ``observation_noise_default``
    lets the recorded fallback produce a usable posterior instead of a silent
    all-NaN fit.
    """
    surrogate = config.objective_surrogate
    if math.isfinite(surrogate.observation_noise_floor):
        return config
    safe_floor = (
        surrogate.observation_noise_default
        if math.isfinite(surrogate.observation_noise_default)
        else _MIN_PRIOR_VARIANCE
    )
    return replace(
        config,
        objective_surrogate=replace(surrogate, observation_noise_floor=safe_floor),
    )


def _era_distance(source_era_id: str, target_era_id: str) -> int:
    if source_era_id == target_era_id:
        return 0
    pattern = re.compile(r"era_(\d+)$")
    source_match = pattern.fullmatch(source_era_id)
    target_match = pattern.fullmatch(target_era_id)
    if source_match is None or target_match is None:
        return 1
    return abs(int(source_match.group(1)) - int(target_match.group(1)))


def _prior_lookup(
    bundle: CompiledPriorBundle,
    *,
    era_state: EraState,
) -> dict[str, tuple[float, float, float]]:
    weighted_means: dict[str, float] = {}
    precision_totals: dict[str, float] = {}
    prior_variances: dict[str, float] = {}
    for spec in bundle.main_effect_priors + bundle.pair_priors:
        variance = max(spec.item.scale**2, _MIN_PRIOR_VARIANCE)
        base_precision = (spec.item.observation_weight or 1.0) / variance
        decay_factor = 1.0
        if spec.item.decay is not None:
            decay_factor *= (
                spec.item.decay.per_eval_multiplier**era_state.observation_count
            )
            if bundle.era_id != era_state.era_id:
                decay_factor *= spec.item.decay.cross_era_transfer ** _era_distance(
                    bundle.era_id,
                    era_state.era_id,
                )
        effective_precision = base_precision * decay_factor
        weighted_means.setdefault(spec.item.target_ref, 0.0)
        precision_totals.setdefault(spec.item.target_ref, 0.0)
        prior_variances.setdefault(spec.item.target_ref, variance)
        weighted_means[spec.item.target_ref] += spec.item.mean * effective_precision
        precision_totals[spec.item.target_ref] += effective_precision
    return {
        target_ref: (
            weighted_means[target_ref] / precision_totals[target_ref],
            precision_totals[target_ref],
            prior_variances[target_ref],
        )
        for target_ref in weighted_means
        if precision_totals[target_ref] > 0.0
    }


def _objective_aggregates(
    observations: Sequence[ValidEvalResult],
    *,
    registry: GeneRegistry,
) -> tuple[AggregatedObservation, ...]:
    """Aggregates that may inform the objective posterior.

    Aggregates whose every row failed or carried non-real metrics
    (``objective_count == 0``) contribute nothing to the objective fit;
    feasibility keeps seeing them through ``aggregate_eval_results`` directly.
    """

    return tuple(
        aggregate
        for aggregate in aggregate_eval_results(observations, registry=registry)
        if aggregate.objective_count > 0
    )


def _target_kind_for_feature(feature_name: str) -> str:
    if feature_name.startswith("pair:"):
        return "pair_effect"
    if feature_name.startswith("global:"):
        return "global_feature"
    return "main_effect"


def _pair_whitelist(
    observations: Sequence[ValidEvalResult],
    *,
    registry: GeneRegistry,
    compiled_priors: CompiledPriorBundle,
    config: BayesLayerConfig,
) -> set[str]:
    aggregates = _objective_aggregates(observations, registry=registry)
    pair_support = Counter[str]()
    for _aggregate, encoded in iter_feature_memberships(aggregates, registry=registry):
        pair_support.update(encoded.pair_effects)
    whitelist = {
        name
        for name, _count in pair_support.most_common(
            config.objective_surrogate.max_pair_features,
        )
    }
    for spec in compiled_priors.pair_priors + compiled_priors.linkage_hints:
        whitelist.add(spec.item.target_ref)
    return whitelist


def _feature_prior(
    prior_lookup: dict[str, tuple[float, float, float]],
    feature_name: str,
) -> tuple[float, float, float]:
    prior_mean, prior_precision, prior_variance = prior_lookup.get(
        feature_name,
        (
            0.0,
            1.0 / max(_DEFAULT_PRIOR_VARIANCE, _MIN_PRIOR_VARIANCE),
            _DEFAULT_PRIOR_VARIANCE,
        ),
    )
    return prior_mean, prior_precision, prior_variance


def _build_feature_vector(
    encoded: EncodedCandidate,
    *,
    feature_index: dict[str, int],
) -> numpy.ndarray:
    vector = numpy.zeros(len(feature_index), dtype=float)
    for feature_name in encoded.main_effects:
        index = feature_index.get(feature_name)
        if index is not None:
            vector[index] = 1.0
    for feature_name in encoded.pair_effects:
        index = feature_index.get(feature_name)
        if index is not None:
            vector[index] = 1.0
    for name, value in encoded.global_features.items():
        feature_name = f"global:{name}"
        index = feature_index.get(feature_name)
        if index is not None:
            vector[index] = float(value)
    return vector


@dataclass(frozen=True, slots=True)
class _PreferencePseudoRow:
    """One compiled preference, ready to enter the exact fit.

    ``target`` is the observed utility difference ``u(left) - u(right)`` in
    utility units; ``precision`` is the row precision derived from the
    belief's confidence-mapped scale and optional observation weight.
    """

    left: EncodedCandidate
    right: EncodedCandidate
    target: float
    precision: float


def _parse_pattern_ref(target_ref: str) -> tuple[GeneStateRef, ...] | None:
    """Parse a ``pattern:g1=s1,g2=s2,...`` ref into members; None if malformed.

    Operator-authored data must never crash the fit, so malformed refs are
    reported as unparseable rather than raising.
    """

    if not target_ref.startswith("pattern:"):
        return None
    body = target_ref.removeprefix("pattern:")
    if not body:
        return None
    members: list[GeneStateRef] = []
    for chunk in body.split(","):
        if "=" not in chunk:
            return None
        gene_id, state_id = chunk.split("=", maxsplit=1)
        if not gene_id or not state_id:
            return None
        members.append(GeneStateRef(gene_id=gene_id, state_id=state_id))
    return tuple(members)


def _preference_pseudo_rows(
    compiled_priors: CompiledPriorBundle,
    *,
    registry: GeneRegistry,
    pair_whitelist: set[str],
    config: BayesLayerConfig,
) -> tuple[_PreferencePseudoRow, ...]:
    """Compile preference specs into pairwise-difference pseudo-observations.

    A preference "left over right with signed strength m" is a noisy
    observation of the utility DIFFERENCE ``u(x_L) - u(x_R) = (x_L - x_R)^T
    beta``: the intercept cancels exactly, so preference rows need no baseline
    centering. Strength maps to utility units via the configured
    ``beliefs.preference_delta_per_strength_unit``; ties (mean 0) are
    informative equality evidence. Each side's pattern is completed into a
    full genotype over the materializable default surface so the encoded
    feature difference is well defined. Malformed or registry-unknown refs are
    skipped; the applied row count is surfaced as
    ``ObjectivePosterior.preference_row_count`` so dropped rows stay visible.
    """

    if not compiled_priors.preference_observations:
        return ()
    default_by_gene = {
        ref.gene_id: ref for ref in registry.default_genotype(materializable_only=True)
    }
    delta_unit = config.beliefs.preference_delta_per_strength_unit
    rows: list[_PreferencePseudoRow] = []
    for spec in compiled_priors.preference_observations:
        left_ref, separator, right_ref = spec.item.target_ref.partition(">")
        if not separator:
            continue
        left_members = _parse_pattern_ref(left_ref)
        right_members = _parse_pattern_ref(right_ref)
        if left_members is None or right_members is None:
            continue
        encoded_sides: list[EncodedCandidate] = []
        try:
            for side, members in (("left", left_members), ("right", right_members)):
                genotype = dict(default_by_gene)
                for member in members:
                    genotype[member.gene_id] = member
                encoded_sides.append(
                    encode_candidate(
                        f"preference_{side}:{spec.item.target_ref}",
                        tuple(genotype.values()),
                        registry=registry,
                        pair_whitelist=pair_whitelist or None,
                    )
                )
        except ValidationFailure:
            continue
        variance = max(spec.item.scale**2, _MIN_PRIOR_VARIANCE)
        rows.append(
            _PreferencePseudoRow(
                left=encoded_sides[0],
                right=encoded_sides[1],
                target=spec.item.mean * delta_unit,
                precision=(spec.item.observation_weight or 1.0) / variance,
            )
        )
    return tuple(rows)


def _sorted_feature_names(
    observations: Sequence[ValidEvalResult],
    *,
    registry: GeneRegistry,
    prior_lookup: dict[str, tuple[float, float, float]],
    pair_whitelist: set[str],
    config: BayesLayerConfig,
    preference_rows: Sequence[_PreferencePseudoRow] = (),
) -> tuple[str, ...]:
    feature_names = set(prior_lookup)
    for row in preference_rows:
        # Both sides of every preference must be representable, otherwise a
        # preference over unobserved states would produce an all-zero
        # difference row and silently carry no information.
        for encoded in (row.left, row.right):
            feature_names.update(encoded.main_effects)
            feature_names.update(encoded.pair_effects)
    aggregates = _objective_aggregates(observations, registry=registry)
    include_active_gene_count = False
    for aggregate, encoded in iter_feature_memberships(
        aggregates,
        registry=registry,
        pair_whitelist=pair_whitelist or None,
    ):
        del aggregate
        feature_names.update(encoded.main_effects)
        feature_names.update(encoded.pair_effects)
        active_gene_count = encoded.global_features.get("active_gene_count")
        if (
            config.objective_surrogate.include_active_gene_count
            and active_gene_count is not None
        ):
            include_active_gene_count = True
    if include_active_gene_count:
        feature_names.add("global:active_gene_count")
    return tuple(sorted(feature_names))


def _pooled_observation_noise(
    aggregates: Sequence[AggregatedObservation],
    *,
    config: ObjectiveSurrogateConfig,
) -> float:
    """Pooled replicate variance across aggregates with two or more rows.

    ``sigma2_pool = SUM (n_a - 1) * s2_a / SUM (n_a - 1)`` over aggregates
    carrying replicate evidence (``objective_count >= 2``, matching the rows
    that produced ``utility_variance``). When no aggregate has replicates the
    configured cold-start default keeps the estimate conservative.
    """

    weighted_sum = 0.0
    dof_sum = 0.0
    for aggregate in aggregates:
        dof = float(aggregate.objective_count - 1)
        if dof <= 0.0:
            continue
        weighted_sum += dof * float(aggregate.utility_variance)
        dof_sum += dof
    if dof_sum <= 0.0:
        return config.observation_noise_default
    return weighted_sum / dof_sum


def _observation_precision(
    utility_variance: float,
    count: int,
    *,
    sigma2_pool: float,
    config: ObjectiveSurrogateConfig,
) -> float:
    """Precision of an aggregate's mean utility under replicate-informed noise.

    The per-aggregate noise shrinks the observed replicate variance toward the
    pooled estimate with ``observation_noise_prior_count`` pseudo-replicates
    and applies the configurable floor. Single-observation aggregates land on
    ``max(floor, sigma2_pool)``, so precision is always finite.
    """

    effective_count = max(float(count), 1.0)
    degrees_of_freedom = effective_count - 1.0
    prior_count = config.observation_noise_prior_count
    denominator = degrees_of_freedom + prior_count
    if denominator <= 0.0:
        shrunk_variance = sigma2_pool
    else:
        shrunk_variance = (
            (degrees_of_freedom * float(utility_variance)) + (prior_count * sigma2_pool)
        ) / denominator
    variance = max(config.observation_noise_floor, shrunk_variance)
    return effective_count / variance


def _failure_utility(observations: Sequence[ValidEvalResult]) -> float | None:
    """Mean recorded utility across failed evaluations; None when all passed.

    Failed rows never inform the objective posterior (their metrics are
    candidate-controllable, see ``objective_eligible``), but the utilities the
    harness recorded for them honestly price what a failure costs on this
    surface. Acquisition folds this into expected utility as
    ``p * u + (1 - p) * u_fail``, capping the value there so an inflated
    failed-row utility can never make failure attractive.
    """

    failed = [
        float(observation.utility)
        for observation in observations
        if observation.status != "valid"
    ]
    if not failed:
        return None
    return fmean(failed)


def _heuristic_fit_objective_surrogate(
    observations: Sequence[ValidEvalResult],
    *,
    registry: GeneRegistry,
    compiled_priors: CompiledPriorBundle,
    era_state: EraState,
    config: BayesLayerConfig,
    fallback_reason: str | None = None,
) -> ObjectivePosterior:
    if fallback_reason is not None and compiled_priors.preference_observations:
        # The heuristic backend cannot consume difference rows; record the
        # inert preferences alongside the fallback so nothing goes silent.
        fallback_reason = (
            f"{fallback_reason} (preferences not applied on heuristic backend)"
        )
    aggregates = _objective_aggregates(observations, registry=registry)
    pair_whitelist = _pair_whitelist(
        observations,
        registry=registry,
        compiled_priors=compiled_priors,
        config=config,
    )
    baseline = fmean(item.utility_mean for item in aggregates) if aggregates else 0.0
    prior_lookup = _prior_lookup(compiled_priors, era_state=era_state)
    sigma2_pool = _pooled_observation_noise(
        aggregates,
        config=config.objective_surrogate,
    )
    noise_floor = config.objective_surrogate.observation_noise_floor
    feature_samples: dict[str, list[float]] = {}
    feature_support: Counter[str] = Counter()
    for aggregate, encoded in iter_feature_memberships(
        aggregates,
        registry=registry,
        pair_whitelist=pair_whitelist or None,
    ):
        for feature_name in encoded.main_effects + encoded.pair_effects:
            feature_samples.setdefault(feature_name, []).append(aggregate.utility_mean)
            feature_support[feature_name] += aggregate.count

    if aggregates and config.objective_surrogate.include_active_gene_count:
        counts = [float(len(item.realized_genotype)) for item in aggregates]
        if len(set(counts)) > 1:
            mean_count = fmean(counts)
            numerator = sum(
                (count - mean_count) * (aggregate.utility_mean - baseline)
                for count, aggregate in zip(counts, aggregates, strict=True)
            )
            denominator = sum((count - mean_count) ** 2 for count in counts)
            slope = numerator / denominator if denominator else 0.0
        else:
            slope = 0.0
        feature_samples["global:active_gene_count"] = [slope + baseline]

    features: list[PosteriorFeature] = []
    feature_names = set(feature_samples) | set(prior_lookup)
    for feature_name in sorted(feature_names):
        samples = feature_samples.get(feature_name, [])
        support = feature_support.get(feature_name, len(samples))
        observed_delta = (fmean(samples) - baseline) if samples else 0.0
        prior_mean, prior_precision, prior_variance = _feature_prior(
            prior_lookup,
            feature_name,
        )
        if support == 0:
            posterior_precision = prior_precision
            posterior_mean = prior_mean
        else:
            # Parity with the exact backend: the pooled replicate estimate is
            # a lower bound alongside the shared configurable floor, so the
            # two backends cannot diverge below it.
            observation_noise = max(
                noise_floor,
                sigma2_pool,
                fmean((sample - baseline) ** 2 for sample in samples),
            )
            posterior_precision = prior_precision + (support / observation_noise)
            posterior_mean = (
                (prior_mean * prior_precision)
                + (observed_delta * support / observation_noise)
            ) / posterior_precision
        posterior_variance = 1.0 / posterior_precision
        features.append(
            PosteriorFeature(
                feature_name=feature_name,
                target_kind=_target_kind_for_feature(feature_name),
                posterior_mean=posterior_mean,
                posterior_variance=posterior_variance,
                support=int(support),
                prior_mean=prior_mean,
                prior_variance=prior_variance,
            )
        )

    return ObjectivePosterior(
        era_id=era_state.era_id,
        baseline_utility=baseline,
        features=tuple(
            sorted(
                features,
                key=lambda feature: (
                    -abs(feature.posterior_mean),
                    -feature.support,
                    feature.feature_name,
                ),
            )
        ),
        observation_count=sum(item.count for item in aggregates),
        backend="heuristic_independent_normal",
        sampleable=False,
        feature_order=tuple(sorted(feature_names)),
        aggregate_count=len(aggregates),
        effective_observation_count=float(sum(item.count for item in aggregates)),
        fallback_reason=fallback_reason,
        failure_utility=_failure_utility(observations),
    )


def _cholesky_factor(
    matrix: numpy.ndarray,
    *,
    jitter_steps: Sequence[float],
) -> tuple[numpy.ndarray, float] | None:
    identity = numpy.eye(matrix.shape[0], dtype=float)
    for jitter in jitter_steps:
        try:
            return numpy.linalg.cholesky(matrix + (jitter * identity)), float(jitter)
        except numpy.linalg.LinAlgError:
            continue
    return None


def fit_objective_surrogate(
    observations: Sequence[ValidEvalResult],
    *,
    registry: GeneRegistry,
    compiled_priors: CompiledPriorBundle,
    era_state: EraState,
    config: BayesLayerConfig | None = None,
) -> ObjectivePosterior:
    active_config = config or load_bayes_layer_config()
    # Defensive finiteness guard: intake validation rejects non-finite
    # metrics, but a direct library caller (or a historical artifact) could
    # still hand us a NaN/inf utility, and one such row would silently turn
    # the whole exact posterior into NaN with no recorded fallback. Route to
    # the heuristic backend with the corrupt rows excluded and the reason
    # recorded, never a silent all-NaN fit.
    non_finite_count = sum(
        1
        for observation in observations
        if not (
            math.isfinite(observation.utility) and math.isfinite(observation.delta_perf)
        )
    )
    if non_finite_count:
        finite_observations = tuple(
            observation
            for observation in observations
            if math.isfinite(observation.utility)
            and math.isfinite(observation.delta_perf)
        )
        return _heuristic_fit_objective_surrogate(
            finite_observations,
            registry=registry,
            compiled_priors=compiled_priors,
            era_state=era_state,
            config=active_config,
            fallback_reason=(
                "non_finite_observation_metrics_excluded "
                f"({non_finite_count} observation(s))"
            ),
        )
    pair_whitelist = _pair_whitelist(
        observations,
        registry=registry,
        compiled_priors=compiled_priors,
        config=active_config,
    )
    aggregates = _objective_aggregates(observations, registry=registry)
    baseline = fmean(item.utility_mean for item in aggregates) if aggregates else 0.0
    prior_lookup = _prior_lookup(compiled_priors, era_state=era_state)
    preference_rows = _preference_pseudo_rows(
        compiled_priors,
        registry=registry,
        pair_whitelist=pair_whitelist,
        config=active_config,
    )
    feature_order = _sorted_feature_names(
        observations,
        registry=registry,
        prior_lookup=prior_lookup,
        pair_whitelist=pair_whitelist,
        config=active_config,
        preference_rows=preference_rows,
    )
    if not feature_order:
        return _heuristic_fit_objective_surrogate(
            observations,
            registry=registry,
            compiled_priors=compiled_priors,
            era_state=era_state,
            config=active_config,
            fallback_reason="exact_joint_linear_no_features",
        )

    feature_index = {
        feature_name: index for index, feature_name in enumerate(feature_order)
    }
    prior_mean_vector = numpy.zeros(len(feature_order), dtype=float)
    prior_precision_vector = numpy.zeros(len(feature_order), dtype=float)
    prior_variances: dict[str, float] = {}
    for feature_name in feature_order:
        prior_mean, prior_precision, prior_variance = _feature_prior(
            prior_lookup,
            feature_name,
        )
        index = feature_index[feature_name]
        prior_mean_vector[index] = prior_mean
        prior_precision_vector[index] = prior_precision
        prior_variances[feature_name] = prior_variance

    sigma2_pool = _pooled_observation_noise(
        aggregates,
        config=active_config.objective_surrogate,
    )
    design_rows: list[numpy.ndarray] = []
    centered_utilities: list[float] = []
    observation_precisions: list[float] = []
    support_counter: Counter[str] = Counter()
    for aggregate, encoded in iter_feature_memberships(
        aggregates,
        registry=registry,
        pair_whitelist=pair_whitelist or None,
    ):
        vector = _build_feature_vector(encoded, feature_index=feature_index)
        if not vector.any() and not feature_order:
            continue
        design_rows.append(vector)
        centered_utilities.append(float(aggregate.utility_mean - baseline))
        precision = _observation_precision(
            aggregate.utility_variance,
            aggregate.objective_count,
            sigma2_pool=sigma2_pool,
            config=active_config.objective_surrogate,
        )
        observation_precisions.append(precision)
        for feature_name, index in feature_index.items():
            if vector[index] != 0.0:
                support_counter[feature_name] += aggregate.count

    # Preference pseudo-observations enter as difference rows. They are not
    # eval observations: support_counter and observation_count stay untouched,
    # while their precisions honestly join effective_observation_count.
    preference_row_count = 0
    for row in preference_rows:
        difference = _build_feature_vector(
            row.left,
            feature_index=feature_index,
        ) - _build_feature_vector(row.right, feature_index=feature_index)
        if not difference.any():
            # Degenerate preference: both sides encode identically, so the
            # row constrains nothing. Skipping keeps the applied count honest
            # (preference_row_count < len(preference_observations)).
            continue
        design_rows.append(difference)
        centered_utilities.append(row.target)
        observation_precisions.append(row.precision)
        preference_row_count += 1

    if not design_rows and not prior_lookup:
        return _heuristic_fit_objective_surrogate(
            observations,
            registry=registry,
            compiled_priors=compiled_priors,
            era_state=era_state,
            config=active_config,
            fallback_reason="exact_joint_linear_no_features",
        )

    design = (
        numpy.vstack(design_rows)
        if design_rows
        else numpy.zeros((0, len(feature_order)), dtype=float)
    )
    centered = numpy.asarray(centered_utilities, dtype=float)
    observation_precision_vector = numpy.asarray(observation_precisions, dtype=float)
    diagonal_prior = numpy.diag(prior_precision_vector)
    if design_rows:
        weighted_design = observation_precision_vector[:, None] * design
        precision_matrix = diagonal_prior + (design.T @ weighted_design)
        rhs = (prior_precision_vector * prior_mean_vector) + (
            design.T @ (observation_precision_vector * centered)
        )
    else:
        precision_matrix = diagonal_prior
        rhs = prior_precision_vector * prior_mean_vector

    # numpy.linalg.cond runs an SVD that raises LinAlgError (not a NaN result)
    # when the precision matrix already contains a non-finite entry — e.g. a
    # NaN observation-noise floor supplied by a direct library caller building
    # its own config. Screen for non-finite entries first so that path routes
    # to the recorded ill-conditioned fallback instead of an uncaught crash,
    # keeping "fallbacks are recorded, never silent" honest even when config
    # intake validation was bypassed.
    if not bool(numpy.all(numpy.isfinite(precision_matrix))) or not bool(
        numpy.all(numpy.isfinite(rhs))
    ):
        return _heuristic_fit_objective_surrogate(
            observations,
            registry=registry,
            compiled_priors=compiled_priors,
            era_state=era_state,
            # Sanitize a non-finite config floor before the fallback so the
            # heuristic backend, which reads the same floor, cannot re-emit the
            # NaN it is being invoked to escape.
            config=_config_with_finite_noise_floor(active_config),
            fallback_reason="exact_joint_linear_non_finite_precision",
        )
    condition_number = float(numpy.linalg.cond(precision_matrix))
    if not math.isfinite(condition_number) or condition_number > _MAX_CONDITION_NUMBER:
        return _heuristic_fit_objective_surrogate(
            observations,
            registry=registry,
            compiled_priors=compiled_priors,
            era_state=era_state,
            config=active_config,
            fallback_reason="exact_joint_linear_ill_conditioned",
        )

    precision_factor = _cholesky_factor(
        precision_matrix,
        jitter_steps=_FIT_JITTER_STEPS,
    )
    if precision_factor is None:
        return _heuristic_fit_objective_surrogate(
            observations,
            registry=registry,
            compiled_priors=compiled_priors,
            era_state=era_state,
            config=active_config,
            fallback_reason="exact_joint_linear_cholesky_failed",
        )
    precision_cholesky, used_jitter = precision_factor

    posterior_mean_vector = numpy.linalg.solve(precision_matrix, rhs)
    covariance = numpy.linalg.solve(
        precision_matrix,
        numpy.eye(len(feature_order), dtype=float),
    )
    sampleable = (
        _cholesky_factor(covariance, jitter_steps=_SAMPLE_JITTER_STEPS) is not None
    )
    if not sampleable:
        return _heuristic_fit_objective_surrogate(
            observations,
            registry=registry,
            compiled_priors=compiled_priors,
            era_state=era_state,
            config=active_config,
            fallback_reason="exact_joint_linear_sampling_unsafe",
        )
    del precision_cholesky

    posterior_variances = numpy.diag(covariance)
    features: list[PosteriorFeature] = []
    for feature_name in feature_order:
        index = feature_index[feature_name]
        features.append(
            PosteriorFeature(
                feature_name=feature_name,
                target_kind=_target_kind_for_feature(feature_name),
                posterior_mean=float(posterior_mean_vector[index]),
                posterior_variance=float(max(posterior_variances[index], 0.0)),
                support=int(support_counter.get(feature_name, 0)),
                prior_mean=float(prior_mean_vector[index]),
                prior_variance=prior_variances[feature_name],
            )
        )

    return ObjectivePosterior(
        era_id=era_state.era_id,
        baseline_utility=baseline,
        features=tuple(
            sorted(
                features,
                key=lambda feature: (
                    -abs(feature.posterior_mean),
                    -feature.support,
                    feature.feature_name,
                ),
            )
        ),
        observation_count=sum(item.count for item in aggregates),
        backend="exact_joint_linear",
        sampleable=True,
        feature_order=feature_order,
        posterior_mean_vector=tuple(float(item) for item in posterior_mean_vector),
        posterior_covariance=tuple(
            tuple(float(value) for value in row) for row in covariance.tolist()
        ),
        aggregate_count=len(aggregates),
        # Sum of per-aggregate precisions; with replicate-informed noise this
        # scales with 1/noise, so replicated sessions report values orders of
        # magnitude above the raw observation count (diagnostic only).
        effective_observation_count=float(sum(observation_precision_vector))
        if observation_precisions
        else 0.0,
        condition_number=condition_number,
        used_jitter=used_jitter,
        # The honest pooled replicate-noise estimate (floored), not a mean of
        # per-row noises.
        observation_noise=max(
            active_config.objective_surrogate.observation_noise_floor,
            sigma2_pool,
        ),
        preference_row_count=preference_row_count,
        failure_utility=_failure_utility(observations),
    )


def _posterior_feature_lookup(
    posterior: ObjectivePosterior,
) -> dict[str, PosteriorFeature]:
    return {feature.feature_name: feature for feature in posterior.features}


def _posterior_pair_whitelist(
    posterior: ObjectivePosterior,
) -> set[str]:
    if posterior.feature_order:
        return {
            feature_name
            for feature_name in posterior.feature_order
            if feature_name.startswith("pair:")
        }
    return {
        feature.feature_name
        for feature in posterior.features
        if feature.target_kind == "pair_effect"
    }


def _unmodeled_main_effect_variance(
    candidate: EncodedCandidate,
    known_features: set[str],
) -> float:
    """A-priori variance from main effects the posterior has never modeled.

    Every concrete gene-state main effect in the candidate's genotype that is
    absent from the posterior's feature set is an unmodeled,
    a-priori-independent coefficient with the default prior variance. Two
    deliberate exclusions: pair effects screened out by the pair whitelist
    contribute nothing (excluded by design, not out of ignorance of the
    mains), and inferred family-overlay features contribute nothing (they are
    deterministic functions of the concrete genotype, so their effect is
    aliased with the implying mains and counting them would double-count the
    same ignorance). The term is exactly zero for candidates whose every gene
    state is modeled, so predictive uncertainty honestly collapses to the
    epistemic ``x^T Sigma x`` and shrinks as data accrues.
    """

    unmodeled_count = sum(
        1
        for ref in candidate.genotype
        if f"main:{ref.gene_id}={ref.state_id}" not in known_features
    )
    return _DEFAULT_PRIOR_VARIANCE * float(unmodeled_count)


def predict_utility(
    candidate: EncodedCandidate,
    *,
    posterior: ObjectivePosterior,
) -> tuple[float, float]:
    if (
        posterior.backend == "exact_joint_linear"
        and posterior.sampleable
        and posterior.feature_order
        and posterior.posterior_covariance
    ):
        feature_index = {
            feature_name: index
            for index, feature_name in enumerate(posterior.feature_order)
        }
        vector = _build_feature_vector(candidate, feature_index=feature_index)
        mean_vector = numpy.asarray(posterior.posterior_mean_vector, dtype=float)
        covariance = numpy.asarray(posterior.posterior_covariance, dtype=float)
        predicted_delta = float(vector @ mean_vector)
        predictive_variance = float(vector @ covariance @ vector)
        predictive_variance += _unmodeled_main_effect_variance(
            candidate,
            set(posterior.feature_order),
        )
        return (
            posterior.baseline_utility + predicted_delta,
            math.sqrt(max(predictive_variance, 0.0)),
        )

    feature_lookup = _posterior_feature_lookup(posterior)
    mean = posterior.baseline_utility
    variance = _unmodeled_main_effect_variance(candidate, set(feature_lookup))
    for feature_name in candidate.main_effects + candidate.pair_effects:
        feature = feature_lookup.get(feature_name)
        if feature is None:
            continue
        mean += feature.posterior_mean
        variance += feature.posterior_variance
    count_feature = feature_lookup.get("global:active_gene_count")
    if count_feature is not None:
        active_gene_count = candidate.global_features["active_gene_count"]
        mean += count_feature.posterior_mean * active_gene_count
        variance += count_feature.posterior_variance * (active_gene_count**2)
    return mean, math.sqrt(max(variance, 0.0))


def _unmodeled_contrast_variance(
    left: EncodedCandidate,
    right: EncodedCandidate,
    known_features: set[str],
) -> float:
    """A-priori variance of ``u(left) - u(right)`` from unmodeled mains.

    Only concrete gene-state mains present in exactly one of the two genotypes
    contribute: a main shared by both sides is the SAME coefficient on both,
    so it cancels exactly in the difference and carries no contrast variance
    (summing per-candidate unmodeled variances would double-count shared
    ignorance that the contrast never sees). Each differing unmodeled main is
    an a-priori-independent coefficient with the default prior variance.
    """

    left_refs = {f"main:{ref.gene_id}={ref.state_id}" for ref in left.genotype}
    right_refs = {f"main:{ref.gene_id}={ref.state_id}" for ref in right.genotype}
    differing = left_refs.symmetric_difference(right_refs)
    unmodeled_count = sum(1 for name in differing if name not in known_features)
    return _DEFAULT_PRIOR_VARIANCE * float(unmodeled_count)


def predict_utility_contrast(
    left: EncodedCandidate,
    right: EncodedCandidate,
    *,
    posterior: ObjectivePosterior,
) -> tuple[float, float, str]:
    """Predict ``u(left) - u(right)`` with its honest posterior std.

    Returns ``(gain, contrast_std, backend)``. On the exact backend the
    contrast is evaluated under the JOINT posterior: ``gain = d^T mu`` and
    ``variance = d^T Sigma d`` with ``d = x_left - x_right`` (the baseline
    cancels exactly), plus the unmodeled-main contrast variance. When only
    marginal predictions exist (heuristic backend), the fallback treats the
    two predictions as independent — conservative, since it ignores their
    positive correlation — and the returned backend string records that the
    joint contrast was unavailable, never silently.
    """

    if (
        posterior.backend == "exact_joint_linear"
        and posterior.sampleable
        and posterior.feature_order
        and posterior.posterior_covariance
    ):
        feature_index = {
            feature_name: index
            for index, feature_name in enumerate(posterior.feature_order)
        }
        difference = _build_feature_vector(
            left,
            feature_index=feature_index,
        ) - _build_feature_vector(right, feature_index=feature_index)
        mean_vector = numpy.asarray(posterior.posterior_mean_vector, dtype=float)
        covariance = numpy.asarray(posterior.posterior_covariance, dtype=float)
        gain = float(difference @ mean_vector)
        variance = float(difference @ covariance @ difference)
        variance += _unmodeled_contrast_variance(
            left,
            right,
            set(posterior.feature_order),
        )
        return gain, math.sqrt(max(variance, 0.0)), "joint_contrast"

    left_mean, left_std = predict_utility(left, posterior=posterior)
    right_mean, right_std = predict_utility(right, posterior=posterior)
    variance = (left_std**2) + (right_std**2)
    return (
        left_mean - right_mean,
        math.sqrt(max(variance, 0.0)),
        "independent_marginals",
    )


def score_encoded_candidate(
    candidate: EncodedCandidate,
    *,
    posterior: ObjectivePosterior,
) -> tuple[float, float]:
    return predict_utility(candidate, posterior=posterior)


def encode_and_score_candidate(
    candidate_id: str,
    genotype: Sequence[GeneStateRef],
    *,
    registry: GeneRegistry,
    posterior: ObjectivePosterior,
    pair_whitelist: set[str] | None = None,
) -> tuple[EncodedCandidate, float, float]:
    active_pair_whitelist = (
        pair_whitelist
        if pair_whitelist is not None
        else (_posterior_pair_whitelist(posterior) or None)
    )
    encoded = encode_candidate(
        candidate_id,
        genotype,
        registry=registry,
        pair_whitelist=active_pair_whitelist,
    )
    mean, uncertainty = predict_utility(encoded, posterior=posterior)
    return encoded, mean, uncertainty
