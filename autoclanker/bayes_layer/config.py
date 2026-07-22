from __future__ import annotations

import math
import sys

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import yaml

from autoclanker.bayes_layer.types import JsonValue, ValidationFailure


def _repo_root() -> Path:
    source_root = Path(__file__).resolve().parents[2]
    if (source_root / "configs").is_dir() and (source_root / "schemas").is_dir():
        return source_root

    # Wheels install shared config/schema data under the environment prefix.
    # uv tool installs do not preserve the source repo layout beside the package.
    prefix_root = Path(sys.prefix)
    if (prefix_root / "configs").is_dir() and (prefix_root / "schemas").is_dir():
        return prefix_root

    return source_root


def _require_mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValidationFailure(f"{label} must be a mapping.")
    return cast(Mapping[str, object], value)


def _require_bool(mapping: Mapping[str, object], key: str) -> bool:
    value = mapping.get(key)
    if not isinstance(value, bool):
        raise ValidationFailure(f"Expected {key!r} to be a boolean.")
    return value


def _require_float(mapping: Mapping[str, object], key: str) -> float:
    value = mapping.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValidationFailure(f"Expected {key!r} to be numeric.")
    numeric = float(value)
    if not math.isfinite(numeric):
        # A non-finite config value (e.g. a NaN noise floor) would crash the
        # exact posterior in numpy.linalg.cond before its recorded fallback can
        # run; reject it at load so precision stays finite by construction.
        raise ValidationFailure(f"Expected {key!r} to be finite; got {numeric}.")
    return numeric


def _require_positive_float(mapping: Mapping[str, object], key: str) -> float:
    """Numeric config value that must be finite and strictly positive.

    The observation-noise floor and default are divisors in the exact and
    heuristic objective posteriors (``_observation_precision`` floors variance
    at ``max(floor, ...)`` before dividing, and the heuristic backend divides
    by ``max(floor, sigma2_pool, ...)``). The commit ``min_contrast_std`` is
    likewise the floor of the gain-probability divisor
    (``predicted_gain / max(contrast_std, min_contrast_std)`` in
    ``commit_policy``), so a zero-contrast incumbent/candidate pair divides by
    ``0.0`` when the floor is not positive. A ``0.0`` or negative value passes
    the plain :func:`_require_float` finiteness check yet drives those divisions
    to ``ZeroDivisionError`` (or a negative, non-physical precision) at fit or
    commit time — a loud crash after the config already loaded. Enforcing
    positivity here keeps the finite-precision contract at intake, before any
    division site.
    """

    numeric = _require_float(mapping, key)
    if numeric <= 0.0:
        raise ValidationFailure(
            f"Expected {key!r} to be a positive number; got {numeric}."
        )
    return numeric


def _require_int(mapping: Mapping[str, object], key: str) -> int:
    value = mapping.get(key)
    if not isinstance(value, int):
        raise ValidationFailure(f"Expected {key!r} to be an integer.")
    return value


def _require_str(mapping: Mapping[str, object], key: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValidationFailure(f"Expected {key!r} to be a non-empty string.")
    return value.strip()


def _mapping_to_int_float(
    mapping: Mapping[str, object],
    *,
    label: str,
) -> dict[int, float]:
    result: dict[int, float] = {}
    for key, value in mapping.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValidationFailure(f"{label} values must be numeric.")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValidationFailure(f"{label} values must be finite; got {numeric}.")
        result[int(key)] = numeric
    return result


def _string_list(mapping: Mapping[str, object], key: str) -> tuple[str, ...]:
    value = mapping.get(key)
    if not isinstance(value, list):
        raise ValidationFailure(f"Expected {key!r} to be a list of strings.")
    raw_items = cast(list[object], value)
    if any(not isinstance(item, str) for item in raw_items):
        raise ValidationFailure(f"Expected {key!r} to be a list of strings.")
    items = cast(list[str], raw_items)
    return tuple(item.strip() for item in items)


@dataclass(frozen=True, slots=True)
class PriorDecayConfig:
    per_eval_multiplier: float
    cross_era_main_effect_transfer: float
    cross_era_pair_effect_transfer: float


@dataclass(frozen=True, slots=True)
class BeliefCompilerConfig:
    effect_strength_to_prior_mean: dict[int, float]
    confidence_level_to_variance_scale: dict[int, float]
    relation_strength_to_pair_mean: dict[int, float]
    prior_decay: PriorDecayConfig
    preference_delta_per_strength_unit: float
    preview_required: bool


@dataclass(frozen=True, slots=True)
class UtilityConfig:
    lambda_sparsity: float
    lambda_vram: float
    soft_vram_limit_mb: float


@dataclass(frozen=True, slots=True)
class ObjectiveSurrogateConfig:
    include_active_gene_count: bool
    include_metadata_features: bool
    max_pair_features: int
    observation_noise_floor: float
    observation_noise_default: float
    observation_noise_prior_count: float


@dataclass(frozen=True, slots=True)
class FeasibilitySurrogateConfig:
    enable_failure_modes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CandidatePoolConfig:
    limit: int


@dataclass(frozen=True, slots=True)
class AcquisitionConfig:
    kind: str
    score_formula: str
    # Fallback failure utility offset: when no failed observation has been
    # recorded, the expected-utility fold prices a failure at
    # ``baseline_utility + failure_utility_delta``.
    failure_utility_delta: float


@dataclass(frozen=True, slots=True)
class QueryPolicyConfig:
    enabled: bool
    max_queries_per_era: int
    min_expected_value_of_information: float
    allowed_query_types: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CommitPolicyConfig:
    posterior_gain_probability_threshold: float
    min_valid_probability: float
    # Effective epsilon = max(epsilon_commit_floor_min,
    # epsilon_commit_spread_fraction * observed valid utility spread): the
    # minimum-gain threshold recalibrates to the surface instead of demanding
    # a fixed absolute gain.
    epsilon_commit_floor_min: float
    epsilon_commit_spread_fraction: float
    # Numerical guard on the contrast std divisor inside the Phi gain
    # probability; never a modeling floor.
    min_contrast_std: float


@dataclass(frozen=True, slots=True)
class SessionArtifactConfig:
    manifest: str
    beliefs: str
    surface_snapshot: str
    eval_contract: str
    surface_overlay: str
    canonicalization_summary: str
    compiled_preview: str
    compiled_priors: str
    observations: str
    observations_quarantine: str
    contract_events: str
    posterior_summary: str
    belief_delta_summary: str
    query: str
    frontier_status: str
    commit_decision: str
    proposal_ledger: str
    influence_summary: str
    eval_runs_dir: str
    results_markdown: str
    convergence_plot: str
    candidate_rankings_plot: str
    prior_graph_plot: str
    posterior_graph_plot: str


@dataclass(frozen=True, slots=True)
class SessionStoreConfig:
    default_root: str
    allow_external_session_roots: bool
    artifact_filenames: SessionArtifactConfig


@dataclass(frozen=True, slots=True)
class BayesLayerConfig:
    beliefs: BeliefCompilerConfig
    utility: UtilityConfig
    objective_surrogate: ObjectiveSurrogateConfig
    feasibility_surrogate: FeasibilitySurrogateConfig
    candidate_pool: CandidatePoolConfig
    acquisition: AcquisitionConfig
    query_policy: QueryPolicyConfig
    commit: CommitPolicyConfig
    session_store: SessionStoreConfig
    integration_emit_schema_validated_eval_results: bool
    integration_preserve_genotypes: bool
    integration_aggregate_by_patch_hash: bool
    builtin_adapters: tuple[str, ...]
    interface_primary_surface: str
    default_belief_file_format: str
    default_user_profile: str
    interface_preview_required: bool
    stdout_format: str
    quiet_machine_readable_commands: bool
    graph_user_visible_by_default: bool
    graph_auto_derive_from_data: bool
    graph_allow_graph_directives: bool
    graph_default_screening_mode: str


DEFAULT_BAYES_LAYER_CONFIG_PATH = _repo_root() / "configs" / "default_bayes_layer.yaml"
DEFAULT_ADAPTER_CONFIG_PATH = _repo_root() / "configs" / "default_adapter.yaml"


def repo_relative_path(*parts: str) -> Path:
    return _repo_root().joinpath(*parts)


def load_yaml_document(path: Path) -> dict[str, JsonValue]:
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise ValidationFailure(f"Expected YAML document at {path} to be a mapping.")
    return cast(dict[str, JsonValue], content)


def load_bayes_layer_config(path: Path | None = None) -> BayesLayerConfig:
    document = load_yaml_document(path or DEFAULT_BAYES_LAYER_CONFIG_PATH)

    beliefs_mapping = _require_mapping(document.get("beliefs"), "beliefs")
    prior_decay_mapping = _require_mapping(
        beliefs_mapping.get("prior_decay"), "prior_decay"
    )
    objective_mapping = _require_mapping(document.get("objective"), "objective")
    utility_mapping = _require_mapping(
        objective_mapping.get("utility"), "objective.utility"
    )
    objective_surrogate_mapping = _require_mapping(
        objective_mapping.get("surrogate"),
        "objective.surrogate",
    )
    observation_noise_mapping = _require_mapping(
        objective_surrogate_mapping.get("observation_noise"),
        "objective.surrogate.observation_noise",
    )
    feasibility_mapping = _require_mapping(document.get("feasibility"), "feasibility")
    feasibility_surrogate_mapping = _require_mapping(
        feasibility_mapping.get("surrogate"),
        "feasibility.surrogate",
    )
    candidate_pool_mapping = _require_mapping(
        document.get("candidate_pool"), "candidate_pool"
    )
    acquisition_mapping = _require_mapping(document.get("acquisition"), "acquisition")
    query_policy_mapping = _require_mapping(
        document.get("query_policy"), "query_policy"
    )
    commit_mapping = _require_mapping(document.get("commit"), "commit")
    integration_mapping = _require_mapping(document.get("integration"), "integration")
    interface_mapping = _require_mapping(document.get("interface"), "interface")
    session_store_mapping = _require_mapping(
        document.get("session_store"), "session_store"
    )
    artifact_mapping = _require_mapping(
        session_store_mapping.get("artifact_filenames"),
        "session_store.artifact_filenames",
    )
    graph_mapping = _require_mapping(document.get("graph"), "graph")

    return BayesLayerConfig(
        beliefs=BeliefCompilerConfig(
            effect_strength_to_prior_mean=_mapping_to_int_float(
                _require_mapping(
                    beliefs_mapping.get("effect_strength_to_prior_mean"),
                    "beliefs.effect_strength_to_prior_mean",
                ),
                label="effect_strength_to_prior_mean",
            ),
            confidence_level_to_variance_scale=_mapping_to_int_float(
                _require_mapping(
                    beliefs_mapping.get("confidence_level_to_variance_scale"),
                    "beliefs.confidence_level_to_variance_scale",
                ),
                label="confidence_level_to_variance_scale",
            ),
            relation_strength_to_pair_mean=_mapping_to_int_float(
                _require_mapping(
                    beliefs_mapping.get("relation_strength_to_pair_mean"),
                    "beliefs.relation_strength_to_pair_mean",
                ),
                label="relation_strength_to_pair_mean",
            ),
            prior_decay=PriorDecayConfig(
                per_eval_multiplier=_require_float(
                    prior_decay_mapping,
                    "per_eval_multiplier",
                ),
                cross_era_main_effect_transfer=_require_float(
                    prior_decay_mapping,
                    "cross_era_main_effect_transfer",
                ),
                cross_era_pair_effect_transfer=_require_float(
                    prior_decay_mapping,
                    "cross_era_pair_effect_transfer",
                ),
            ),
            preference_delta_per_strength_unit=_require_float(
                beliefs_mapping,
                "preference_delta_per_strength_unit",
            ),
            preview_required=_require_bool(beliefs_mapping, "preview_required"),
        ),
        utility=UtilityConfig(
            lambda_sparsity=_require_float(utility_mapping, "lambda_sparsity"),
            lambda_vram=_require_float(utility_mapping, "lambda_vram"),
            soft_vram_limit_mb=_require_float(utility_mapping, "soft_vram_limit_mb"),
        ),
        objective_surrogate=ObjectiveSurrogateConfig(
            include_active_gene_count=_require_bool(
                objective_surrogate_mapping,
                "include_active_gene_count",
            ),
            include_metadata_features=_require_bool(
                objective_surrogate_mapping,
                "include_metadata_features",
            ),
            max_pair_features=_require_int(
                objective_surrogate_mapping, "max_pair_features"
            ),
            observation_noise_floor=_require_positive_float(
                observation_noise_mapping, "floor"
            ),
            observation_noise_default=_require_positive_float(
                observation_noise_mapping, "default"
            ),
            observation_noise_prior_count=_require_float(
                observation_noise_mapping, "prior_count"
            ),
        ),
        feasibility_surrogate=FeasibilitySurrogateConfig(
            enable_failure_modes=_string_list(
                feasibility_surrogate_mapping,
                "enable_failure_modes",
            ),
        ),
        candidate_pool=CandidatePoolConfig(
            limit=_require_int(candidate_pool_mapping, "limit"),
        ),
        acquisition=AcquisitionConfig(
            kind=_require_str(acquisition_mapping, "kind"),
            score_formula=_require_str(acquisition_mapping, "score_formula"),
            failure_utility_delta=_require_float(
                acquisition_mapping,
                "failure_utility_delta",
            ),
        ),
        query_policy=QueryPolicyConfig(
            enabled=_require_bool(query_policy_mapping, "enabled"),
            max_queries_per_era=_require_int(
                query_policy_mapping, "max_queries_per_era"
            ),
            min_expected_value_of_information=_require_float(
                query_policy_mapping,
                "min_expected_value_of_information",
            ),
            allowed_query_types=_string_list(
                query_policy_mapping, "allowed_query_types"
            ),
        ),
        commit=CommitPolicyConfig(
            posterior_gain_probability_threshold=_require_float(
                commit_mapping,
                "posterior_gain_probability_threshold",
            ),
            min_valid_probability=_require_float(
                commit_mapping, "min_valid_probability"
            ),
            epsilon_commit_floor_min=_require_float(
                commit_mapping, "epsilon_commit_floor_min"
            ),
            epsilon_commit_spread_fraction=_require_float(
                commit_mapping, "epsilon_commit_spread_fraction"
            ),
            min_contrast_std=_require_positive_float(
                commit_mapping, "min_contrast_std"
            ),
        ),
        session_store=SessionStoreConfig(
            default_root=_require_str(session_store_mapping, "default_root"),
            allow_external_session_roots=_require_bool(
                session_store_mapping,
                "allow_external_session_roots",
            ),
            artifact_filenames=SessionArtifactConfig(
                manifest=_require_str(artifact_mapping, "manifest"),
                beliefs=_require_str(artifact_mapping, "beliefs"),
                surface_snapshot=_require_str(artifact_mapping, "surface_snapshot"),
                eval_contract=_require_str(artifact_mapping, "eval_contract"),
                surface_overlay=_require_str(artifact_mapping, "surface_overlay"),
                canonicalization_summary=_require_str(
                    artifact_mapping, "canonicalization_summary"
                ),
                compiled_preview=_require_str(artifact_mapping, "compiled_preview"),
                compiled_priors=_require_str(artifact_mapping, "compiled_priors"),
                observations=_require_str(artifact_mapping, "observations"),
                observations_quarantine=_require_str(
                    artifact_mapping, "observations_quarantine"
                ),
                contract_events=_require_str(artifact_mapping, "contract_events"),
                posterior_summary=_require_str(artifact_mapping, "posterior_summary"),
                belief_delta_summary=_require_str(
                    artifact_mapping, "belief_delta_summary"
                ),
                query=_require_str(artifact_mapping, "query"),
                frontier_status=_require_str(artifact_mapping, "frontier_status"),
                commit_decision=_require_str(artifact_mapping, "commit_decision"),
                proposal_ledger=_require_str(artifact_mapping, "proposal_ledger"),
                influence_summary=_require_str(artifact_mapping, "influence_summary"),
                eval_runs_dir=_require_str(artifact_mapping, "eval_runs_dir"),
                results_markdown=_require_str(artifact_mapping, "results_markdown"),
                convergence_plot=_require_str(artifact_mapping, "convergence_plot"),
                candidate_rankings_plot=_require_str(
                    artifact_mapping, "candidate_rankings_plot"
                ),
                prior_graph_plot=_require_str(artifact_mapping, "prior_graph_plot"),
                posterior_graph_plot=_require_str(
                    artifact_mapping, "posterior_graph_plot"
                ),
            ),
        ),
        integration_emit_schema_validated_eval_results=_require_bool(
            integration_mapping,
            "emit_schema_validated_eval_results",
        ),
        integration_preserve_genotypes=_require_bool(
            integration_mapping,
            "preserve_intended_and_realized_genotypes",
        ),
        integration_aggregate_by_patch_hash=_require_bool(
            integration_mapping,
            "aggregate_by_patch_hash",
        ),
        builtin_adapters=_string_list(integration_mapping, "builtin_adapters"),
        interface_primary_surface=_require_str(interface_mapping, "primary_surface"),
        default_belief_file_format=_require_str(
            interface_mapping,
            "default_belief_file_format",
        ),
        default_user_profile=_require_str(interface_mapping, "default_user_profile"),
        interface_preview_required=_require_bool(interface_mapping, "preview_required"),
        stdout_format=_require_str(interface_mapping, "stdout_format"),
        quiet_machine_readable_commands=_require_bool(
            interface_mapping,
            "quiet_machine_readable_commands",
        ),
        graph_user_visible_by_default=_require_bool(
            graph_mapping,
            "user_visible_by_default",
        ),
        graph_auto_derive_from_data=_require_bool(
            graph_mapping, "auto_derive_from_data"
        ),
        graph_allow_graph_directives=_require_bool(
            graph_mapping,
            "allow_graph_directives",
        ),
        graph_default_screening_mode=_require_str(
            graph_mapping,
            "default_screening_mode",
        ),
    )
