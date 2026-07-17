from __future__ import annotations

import math

from collections.abc import Sequence

from autoclanker.bayes_layer.config import BayesLayerConfig, load_bayes_layer_config
from autoclanker.bayes_layer.feature_encoder import aggregate_eval_results
from autoclanker.bayes_layer.registry import GeneRegistry
from autoclanker.bayes_layer.surrogate_objective import (
    encode_and_score_candidate,
    predict_utility_contrast,
)
from autoclanker.bayes_layer.types import (
    CommitDecision,
    InfluenceSummary,
    ObjectivePosterior,
    RankedCandidate,
    ValidEvalResult,
)

_INCUMBENT_CANDIDATE_ID = "registry_default"


def _gaussian_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def _thresholds(config: BayesLayerConfig) -> dict[str, float]:
    return {
        "posterior_gain_probability_threshold": (
            config.commit.posterior_gain_probability_threshold
        ),
        "min_valid_probability": config.commit.min_valid_probability,
        "epsilon_commit_floor_min": config.commit.epsilon_commit_floor_min,
        "epsilon_commit_spread_fraction": (
            config.commit.epsilon_commit_spread_fraction
        ),
    }


def _observed_valid_utility_spread(
    observations: Sequence[ValidEvalResult],
    *,
    registry: GeneRegistry,
) -> float:
    """Max minus min aggregate utility mean over aggregates with valid rows.

    The spread calibrates the effective commit epsilon to the surface's
    observed utility scale; with fewer than two valid aggregates there is no
    observed scale yet and the spread is 0.0 (the floor takes over).
    """

    utilities = [
        aggregate.utility_mean
        for aggregate in aggregate_eval_results(observations, registry=registry)
        if aggregate.status_counts.get("valid", 0) > 0
    ]
    if len(utilities) < 2:
        return 0.0
    return max(utilities) - min(utilities)


def _select_judged_candidate(
    ranked_candidates: Sequence[RankedCandidate],
    *,
    min_valid_probability: float,
) -> tuple[RankedCandidate, bool]:
    """Pick the posterior-best candidate the gate judges.

    The judged candidate is the argmax of posterior-mean predicted utility
    (never the Thompson exploration pick) among candidates meeting the
    feasibility threshold; ties break on ascending candidate id. When no
    candidate qualifies, the global posterior-best is judged so the decision
    stays informative — the gate then fails on the feasibility conjunct.
    """

    qualifying = [
        candidate
        for candidate in ranked_candidates
        if candidate.valid_probability >= min_valid_probability
    ]
    pool = qualifying or list(ranked_candidates)
    best = min(pool, key=lambda item: (-item.predicted_utility, item.candidate_id))
    return best, bool(qualifying)


def recommend_commit(
    *,
    session_id: str,
    era_id: str,
    ranked_candidates: Sequence[RankedCandidate],
    observations: Sequence[ValidEvalResult],
    registry: GeneRegistry,
    objective_posterior: ObjectivePosterior,
    config: BayesLayerConfig | None = None,
) -> CommitDecision:
    """Judge the posterior-best candidate against the incumbent policy.

    The incumbent is the CURRENT policy — the registry default genotype, i.e.
    the deployed configuration the adapter surfaced — never the best-observed
    utility, so accumulating evidence about a winner arms the gate instead of
    erasing its own gain. The gain probability is the Gaussian CDF of the
    joint-posterior contrast `u(best) - u(incumbent)`, and the minimum-gain
    epsilon recalibrates to the observed utility spread.
    """

    active_config = config or load_bayes_layer_config()
    thresholds = _thresholds(active_config)
    if not ranked_candidates:
        return CommitDecision(
            era_id=era_id,
            session_id=session_id,
            recommended=False,
            candidate_id=None,
            predicted_gain=0.0,
            gain_probability=0.0,
            valid_probability=0.0,
            reason="No ranked candidates were available.",
            thresholds=thresholds,
            influence_summary=(),
        )

    best, any_feasible = _select_judged_candidate(
        ranked_candidates,
        min_valid_probability=active_config.commit.min_valid_probability,
    )
    incumbent_genotype = registry.default_genotype(materializable_only=True)
    best_encoded, _best_mean, _best_std = encode_and_score_candidate(
        best.candidate_id,
        best.genotype,
        registry=registry,
        posterior=objective_posterior,
    )
    incumbent_encoded, incumbent_utility, _incumbent_std = encode_and_score_candidate(
        _INCUMBENT_CANDIDATE_ID,
        incumbent_genotype,
        registry=registry,
        posterior=objective_posterior,
    )
    spread = _observed_valid_utility_spread(observations, registry=registry)
    epsilon_effective = max(
        active_config.commit.epsilon_commit_floor_min,
        active_config.commit.epsilon_commit_spread_fraction * spread,
    )
    influence_summary = tuple(
        InfluenceSummary(
            source_belief_id=item.split(" -> ", maxsplit=1)[0],
            target_ref=item.split(" -> ", maxsplit=1)[1],
            summary=f"Commit recommendation considered {item}.",
        )
        for item in best.influence_summary
        if " -> " in item
    )

    best_members = {ref.canonical_key for ref in best_encoded.genotype}
    incumbent_members = {ref.canonical_key for ref in incumbent_encoded.genotype}
    if best_members == incumbent_members:
        return CommitDecision(
            era_id=era_id,
            session_id=session_id,
            recommended=False,
            candidate_id=best.candidate_id,
            predicted_gain=0.0,
            gain_probability=0.5,
            valid_probability=best.valid_probability,
            reason=(
                f"Candidate {best.candidate_id} equals the incumbent policy; "
                "nothing to commit."
            ),
            thresholds=thresholds,
            influence_summary=influence_summary,
            incumbent_candidate_id=_INCUMBENT_CANDIDATE_ID,
            incumbent_utility=incumbent_utility,
            contrast_std=0.0,
            epsilon_effective=epsilon_effective,
        )

    predicted_gain, contrast_std, contrast_backend = predict_utility_contrast(
        best_encoded,
        incumbent_encoded,
        posterior=objective_posterior,
    )
    gain_probability = _gaussian_cdf(
        predicted_gain / max(contrast_std, active_config.commit.min_contrast_std),
    )
    recommended = (
        predicted_gain >= epsilon_effective
        and gain_probability
        >= active_config.commit.posterior_gain_probability_threshold
        and best.valid_probability >= active_config.commit.min_valid_probability
    )
    if recommended:
        reason = (
            f"Candidate {best.candidate_id} cleared commit thresholds "
            "against the incumbent policy."
        )
    else:
        failed_conjuncts: list[str] = []
        if predicted_gain < epsilon_effective:
            failed_conjuncts.append("predicted gain below the effective epsilon")
        if gain_probability < active_config.commit.posterior_gain_probability_threshold:
            failed_conjuncts.append("gain probability below threshold")
        if best.valid_probability < active_config.commit.min_valid_probability:
            failed_conjuncts.append(
                "valid probability below threshold"
                if any_feasible
                else "valid probability below threshold "
                "(no candidate met the feasibility threshold)"
            )
        reason = (
            f"Candidate {best.candidate_id} did not clear commit thresholds: "
            f"{'; '.join(failed_conjuncts)}."
        )
    return CommitDecision(
        era_id=era_id,
        session_id=session_id,
        recommended=recommended,
        candidate_id=best.candidate_id,
        predicted_gain=predicted_gain,
        gain_probability=gain_probability,
        valid_probability=best.valid_probability,
        reason=reason,
        thresholds=thresholds,
        influence_summary=influence_summary,
        incumbent_candidate_id=_INCUMBENT_CANDIDATE_ID,
        incumbent_utility=incumbent_utility,
        contrast_std=contrast_std,
        epsilon_effective=epsilon_effective,
        gain_probability_backend=contrast_backend,
    )
