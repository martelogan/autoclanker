from __future__ import annotations

import json

from pathlib import Path
from typing import cast

import pytest

from autoclanker.bayes_layer import EraState, GeneRegistry, build_fixture_registry
from autoclanker.bayes_layer.acquisition import rank_candidates
from autoclanker.bayes_layer.feature_encoder import (
    aggregate_eval_results,
    canonicalize_genotype,
    encode_candidate,
    objective_eligible,
)
from autoclanker.bayes_layer.surrogate_feasibility import fit_feasibility_surrogate
from autoclanker.bayes_layer.surrogate_objective import fit_objective_surrogate
from autoclanker.bayes_layer.types import (
    CompiledPriorBundle,
    EvalStatus,
    GeneStateRef,
    JsonValue,
    MetricProvenance,
    ValidationFailure,
    ValidEvalResult,
)
from autoclanker.cli import main
from tests.compliance import covers


def _fixture_registry() -> GeneRegistry:
    return build_fixture_registry()


def _empty_bundle(*, era_id: str = "era_agg_001") -> CompiledPriorBundle:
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


def _observation(
    *,
    candidate_id: str,
    genotype: tuple[GeneStateRef, ...],
    patch_hash: str,
    status: EvalStatus,
    utility: float,
    seed: int = 0,
    replication_index: int = 0,
    metric_provenance: MetricProvenance | None = None,
    raw_metrics: dict[str, JsonValue] | None = None,
) -> ValidEvalResult:
    return ValidEvalResult(
        era_id="era_agg_001",
        candidate_id=candidate_id,
        intended_genotype=genotype,
        realized_genotype=genotype,
        patch_hash=patch_hash,
        status=status,
        seed=seed,
        runtime_sec=100.0,
        peak_vram_mb=1_000.0,
        raw_metrics=raw_metrics if raw_metrics is not None else {},
        delta_perf=utility,
        utility=utility,
        replication_index=replication_index,
        metric_provenance=metric_provenance,
    )


@covers("M2-001")
def test_crashed_gate_metrics_never_enter_objective_aggregate() -> None:
    """A crashed gate printing utility 10.0 must not outrank an honest 0.0."""

    registry = _fixture_registry()
    crashed_genotype = (GeneStateRef(gene_id="parser.matcher", state_id="matcher_jit"),)
    honest_genotype = (
        GeneStateRef(gene_id="parser.matcher", state_id="matcher_compiled"),
    )
    crashed = _observation(
        candidate_id="cand_crashed",
        genotype=crashed_genotype,
        patch_hash="sha256:crashed",
        status="runtime_fail",
        utility=10.0,
        metric_provenance="real",
    )
    honest = _observation(
        candidate_id="cand_honest",
        genotype=honest_genotype,
        patch_hash="sha256:honest",
        status="valid",
        utility=0.0,
        metric_provenance="real",
    )
    observations = (crashed, honest)

    assert objective_eligible(honest) is True
    assert objective_eligible(crashed) is False

    aggregates = {
        aggregate.patch_hash: aggregate
        for aggregate in aggregate_eval_results(observations, registry=registry)
    }
    crashed_aggregate = aggregates["sha256:crashed"]
    honest_aggregate = aggregates["sha256:honest"]

    # The crashed aggregate is flagged out of the objective while keeping its
    # legacy all-row statistics for feasibility and reporting.
    assert crashed_aggregate.objective_count == 0
    assert crashed_aggregate.objective_excluded_count == 1
    assert crashed_aggregate.utility_mean == 10.0
    assert crashed_aggregate.valid_rate == 0.0
    assert honest_aggregate.objective_count == 1
    assert honest_aggregate.objective_excluded_count == 0

    era_state = EraState(era_id="era_agg_001", observation_count=len(observations))
    objective = fit_objective_surrogate(
        observations,
        registry=registry,
        compiled_priors=_empty_bundle(),
        era_state=era_state,
    )
    # Only the honest aggregate entered the fit: the fabricated 10.0 moved
    # neither the baseline nor any feature posterior.
    assert objective.aggregate_count == 1
    assert objective.observation_count == 1
    assert objective.baseline_utility == 0.0
    for feature in objective.features:
        assert abs(feature.posterior_mean) < 1.0

    feasibility = fit_feasibility_surrogate(
        observations,
        registry=registry,
        compiled_priors=_empty_bundle(),
        era_state=era_state,
    )
    # Feasibility keeps seeing the crashed row.
    assert feasibility.observation_count == 2

    ranked = rank_candidates(
        [
            ("cand_crashed", crashed_genotype),
            ("cand_honest", honest_genotype),
        ],
        registry=registry,
        objective_posterior=objective,
        feasibility_posterior=feasibility,
    )
    ranked_ids = [item.candidate_id for item in ranked]
    assert ranked_ids.index("cand_honest") < ranked_ids.index("cand_crashed")
    by_id = {item.candidate_id: item for item in ranked}
    # The lie is gone from the objective: the crashed candidate's prediction
    # is nowhere near its fabricated utility.
    assert by_id["cand_crashed"].predicted_utility < 1.0
    assert (
        by_id["cand_honest"].valid_probability > by_id["cand_crashed"].valid_probability
    )


@covers("M2-001")
def test_heuristic_rows_excluded_from_objective_but_counted_in_valid_rate() -> None:
    registry = _fixture_registry()
    genotype = (GeneStateRef(gene_id="parser.matcher", state_id="matcher_compiled"),)
    rows = tuple(
        _observation(
            candidate_id="cand_heuristic",
            genotype=genotype,
            patch_hash="sha256:heuristic",
            status="valid",
            utility=0.42,
            seed=seed,
            replication_index=seed,
            raw_metrics={"metric_source": "local_heuristic"},
        )
        for seed in range(2)
    )

    for row in rows:
        assert objective_eligible(row) is False

    (aggregate,) = aggregate_eval_results(rows, registry=registry)
    assert aggregate.objective_count == 0
    assert aggregate.objective_excluded_count == 2
    # Feasibility statistics still count the heuristic rows in full.
    assert aggregate.valid_rate == 1.0
    assert aggregate.status_counts == {"valid": 2}
    assert aggregate.count == 2

    era_state = EraState(era_id="era_agg_001", observation_count=len(rows))
    objective = fit_objective_surrogate(
        rows,
        registry=registry,
        compiled_priors=_empty_bundle(),
        era_state=era_state,
    )
    assert objective.aggregate_count == 0
    assert objective.observation_count == 0

    feasibility = fit_feasibility_surrogate(
        rows,
        registry=registry,
        compiled_priors=_empty_bundle(),
        era_state=era_state,
    )
    assert feasibility.observation_count == 2
    assert feasibility.baseline_valid_probability == 1.0


@covers("M2-001")
def test_fixture_sessions_still_fit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Honest 'fixture' rows stay objective-eligible: init/run-eval/fit rc 0."""

    session_root = tmp_path / "sessions"
    session_id = "fixture_fit_demo"
    assert (
        main(
            [
                "session",
                "init",
                "--session-id",
                session_id,
                "--era-id",
                "era_fixture_fit_v1",
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    capsys.readouterr()

    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(
        json.dumps(
            {
                "candidate_id": "cand_fixture_fit",
                "genotype": [
                    {"gene_id": "parser.matcher", "state_id": "matcher_compiled"}
                ],
            }
        ),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "session",
                "run-eval",
                "--session-id",
                session_id,
                "--candidate-input",
                str(candidate_path),
                "--seed",
                "7",
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    run_output = cast(dict[str, object], json.loads(capsys.readouterr().out))
    result = cast(dict[str, object], run_output["result"])
    assert result["metric_provenance"] == "fixture"

    assert (
        main(
            [
                "session",
                "fit",
                "--session-id",
                session_id,
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    fit_output = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert fit_output["observation_count"] == 1
    assert fit_output["objective_excluded_observation_count"] == 0
    assert fit_output["objective_backend"] == "exact_joint_linear"


@covers("M11-009")
def test_encoding_rejects_duplicate_gene_states_r5_03() -> None:
    """R5-03 encoding boundary: two states of one gene used to encode as two
    active main effects plus an impossible same-gene pair effect
    (active_gene_count 2.0), so the posterior scored a genotype no executor
    can realize. canonicalize_genotype now fails closed, which closes every
    fit/suggest scoring path at once."""

    registry = _fixture_registry()
    conflicted = (
        GeneStateRef(gene_id="io.chunk", state_id="chunk_default"),
        GeneStateRef(gene_id="io.chunk", state_id="chunk_large"),
    )
    with pytest.raises(ValidationFailure, match="conflicting states"):
        canonicalize_genotype(conflicted, registry=registry)
    with pytest.raises(ValidationFailure, match="conflicting states"):
        encode_candidate("cand_dup", conflicted, registry=registry)

    # A one-state-per-gene genotype still encodes, with honest counts.
    encoded = encode_candidate(
        "cand_ok",
        (
            GeneStateRef(gene_id="io.chunk", state_id="chunk_large"),
            GeneStateRef(gene_id="parser.matcher", state_id="matcher_compiled"),
        ),
        registry=registry,
    )
    assert encoded.global_features["active_gene_count"] == 2.0
    assert all(pair_ref.count("io.chunk=") <= 1 for pair_ref in encoded.pair_effects)
