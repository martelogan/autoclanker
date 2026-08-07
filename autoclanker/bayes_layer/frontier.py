from __future__ import annotations

import math
import re

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import cast

from autoclanker.bayes_layer.belief_io import (
    parse_gene_state_refs,
    validate_payload_against_schema,
)
from autoclanker.bayes_layer.types import (
    FrontierCandidate,
    FrontierDocument,
    FrontierFamilyRepresentative,
    FrontierOriginKind,
    FrontierSummary,
    GeneStateRef,
    MergeSuggestion,
    QuerySuggestion,
    RankedCandidate,
    ValidationFailure,
)

_SAFE_CANDIDATE_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def _effective_budget_weight(candidate: FrontierCandidate) -> float:
    """A candidate's budget weight with the default applied.

    Only a *missing* weight falls back to the default of 1.0. An explicit
    zero means "no budget for this family" and must stay zero — ``or 1.0``
    would silently coerce it to the default.
    """
    if candidate.budget_weight is None:
        return 1.0
    weight = candidate.budget_weight
    if weight < 0:
        raise ValidationFailure(
            f"budget_weight must be nonnegative; got {weight} for family "
            f"{candidate.family_id!r}."
        )
    return weight


def require_safe_candidate_id(value: str) -> str:
    """Require a candidate id that is a single safe path component.

    Candidate ids name on-disk eval-run artifacts, so they must never contain
    path separators or resolve to ``.``/``..``.
    """
    if value in {".", ".."} or _SAFE_CANDIDATE_ID_PATTERN.fullmatch(value) is None:
        raise ValidationFailure(
            f"candidate_id {value!r} must be a single path component matching "
            "[A-Za-z0-9][A-Za-z0-9._-]*."
        )
    return value


def _require_mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValidationFailure(f"{label} must be a mapping.")
    return cast(Mapping[str, object], value)


def _optional_string(mapping: Mapping[str, object], key: str) -> str | None:
    value = mapping.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValidationFailure(f"{key} must be a string.")
    normalized = value.strip()
    return normalized or None


def _require_float(mapping: Mapping[str, object], key: str) -> float:
    value = mapping.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValidationFailure(f"{key} must be numeric.")
    numeric = float(value)
    if not math.isfinite(numeric):
        # A non-finite budget weight would serialize as the non-RFC-JSON token
        # NaN/Infinity and could not be re-read by the store; reject it at
        # intake so no frontier artifact can ever carry one.
        raise ValidationFailure(f"{key} must be finite; got {numeric}.")
    return numeric


def _optional_string_list(mapping: Mapping[str, object], key: str) -> tuple[str, ...]:
    value = mapping.get(key)
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValidationFailure(f"{key} must be a list of strings.")
    raw_items = cast(list[object], value)
    if any(not isinstance(item, str) for item in raw_items):
        raise ValidationFailure(f"{key} must be a list of strings.")
    items = cast(list[str], raw_items)
    return tuple(item.strip() for item in items if item.strip())


def parse_frontier_payload(payload: Mapping[str, object]) -> FrontierDocument:
    validate_payload_against_schema(payload, "frontier_input.schema.json")
    raw_candidates = payload.get("candidates")
    if not isinstance(raw_candidates, list):
        raise ValidationFailure("Frontier payload must contain a 'candidates' list.")
    default_family_id = (
        _optional_string(payload, "default_family_id") or "family_default"
    )
    frontier_id = _optional_string(payload, "frontier_id") or "frontier_default"
    candidates: list[FrontierCandidate] = []
    for index, raw_candidate in enumerate(cast(list[object], raw_candidates), start=1):
        mapping = _require_mapping(raw_candidate, f"candidates[{index - 1}]")
        candidate_id = require_safe_candidate_id(
            _optional_string(mapping, "candidate_id") or f"cand_input_{index:03d}"
        )
        origin_kind = cast(
            FrontierOriginKind,
            (_optional_string(mapping, "origin_kind") or "legacy_pool"),
        )
        if origin_kind not in {
            "legacy_pool",
            "manual",
            "belief",
            "query",
            "merge",
            "seed",
        }:
            raise ValidationFailure(
                f"candidates[{index - 1}].origin_kind must be one of legacy_pool, manual, belief, query, merge, seed."
            )
        family_id = _optional_string(mapping, "family_id") or default_family_id
        budget_weight: float | None = None
        if mapping.get("budget_weight") is not None:
            # Nonnegativity is enforced by the schema (``minimum: 0``)
            # validated above; ``summarize_frontier`` re-checks it at the
            # consumption point for documents built without this parser.
            budget_weight = _require_float(mapping, "budget_weight")
        candidates.append(
            FrontierCandidate(
                candidate_id=candidate_id,
                genotype=parse_gene_state_refs(
                    mapping.get("genotype"),
                    f"candidates[{index - 1}].genotype",
                    preserve_order=True,
                    unique_genes=True,
                ),
                family_id=family_id,
                origin_kind=origin_kind,
                parent_candidate_ids=_optional_string_list(
                    mapping, "parent_candidate_ids"
                ),
                parent_belief_ids=_optional_string_list(mapping, "parent_belief_ids"),
                origin_query_ids=_optional_string_list(mapping, "origin_query_ids"),
                notes=_optional_string(mapping, "notes"),
                budget_weight=budget_weight,
            )
        )
    family_totals: dict[str, float] = defaultdict(float)
    for candidate in candidates:
        family_totals[candidate.family_id] += _effective_budget_weight(candidate)
    if candidates and sum(family_totals.values()) == 0.0:
        # Weights are schema-guaranteed nonnegative, so a zero grand total
        # means every candidate carried an explicit zero: allocations could
        # not be normalized (they would sum to 0, not 1). Reject at intake
        # naming each family and its total.
        summary = ", ".join(
            f"{family_id}={family_totals[family_id]}"
            for family_id in sorted(family_totals)
        )
        raise ValidationFailure(
            f"Frontier budget weights must not all be zero (got {summary}); "
            "at least one candidate needs a positive budget_weight so "
            "allocations can be normalized."
        )
    return FrontierDocument(
        candidates=tuple(candidates),
        frontier_id=frontier_id,
        default_family_id=default_family_id,
    )


def frontier_from_candidate_pairs(
    candidates: Sequence[tuple[str, Sequence[GeneStateRef]]],
) -> FrontierDocument:
    normalized: list[FrontierCandidate] = []
    for candidate_id, genotype in candidates:
        normalized.append(
            FrontierCandidate(
                candidate_id=candidate_id,
                genotype=tuple(genotype),
            )
        )
    return FrontierDocument(candidates=tuple(normalized))


def frontier_candidates_payload(
    frontier: FrontierDocument,
) -> tuple[tuple[str, tuple[GeneStateRef, ...]], ...]:
    return tuple(
        (candidate.candidate_id, tuple(candidate.genotype))
        for candidate in frontier.candidates
    )


def summarize_frontier(
    frontier: FrontierDocument,
    *,
    ranked_candidates: Sequence[RankedCandidate],
    queries: Sequence[QuerySuggestion],
) -> FrontierSummary:
    ranked_by_family: dict[str, list[RankedCandidate]] = defaultdict(list)
    family_budget_weights: dict[str, float] = defaultdict(float)
    for candidate in frontier.candidates:
        family_budget_weights[candidate.family_id] += _effective_budget_weight(
            candidate
        )
    for ranked in ranked_candidates:
        family_id = ranked.family_id or frontier.default_family_id
        ranked_by_family[family_id].append(ranked)

    representatives: list[FrontierFamilyRepresentative] = []
    for family_id in sorted(ranked_by_family):
        candidates = ranked_by_family[family_id]
        representative = candidates[0]
        representatives.append(
            FrontierFamilyRepresentative(
                family_id=family_id,
                representative_candidate_id=representative.candidate_id,
                representative_acquisition_score=representative.acquisition_score,
                candidate_count=len(candidates),
                compared_candidate_ids=tuple(item.candidate_id for item in candidates),
                budget_weight=family_budget_weights.get(
                    family_id, float(len(candidates))
                ),
            )
        )

    total_budget = sum(
        representative.budget_weight for representative in representatives
    )
    if representatives and total_budget <= 0.0:
        # Per-family weights are validated nonnegative above, so a zero
        # total means every ranked family carries an explicit zero budget:
        # normalization is undefined (allocations would sum to 0, not 1).
        family_ids = ", ".join(
            representative.family_id for representative in representatives
        )
        raise ValidationFailure(
            f"Frontier budget weights total zero across ranked families "
            f"({family_ids}); allocations cannot be normalized — give at "
            "least one of these families a positive budget_weight."
        )
    budget_allocations = {
        representative.family_id: round(representative.budget_weight / total_budget, 3)
        for representative in representatives
    }

    dropped_family_reasons: dict[str, str] = {}
    if representatives:
        best_score = max(
            item.representative_acquisition_score for item in representatives
        )
        for representative in representatives:
            if len(
                representatives
            ) > 2 and representative.representative_acquisition_score < (
                best_score - 0.2
            ):
                dropped_family_reasons[representative.family_id] = (
                    "below frontier budget threshold after representative comparison"
                )

    pending_merge_suggestions: list[MergeSuggestion] = []
    if len(representatives) >= 2:
        ranked_reps = sorted(
            representatives,
            key=lambda item: (-item.representative_acquisition_score, item.family_id),
        )
        left = ranked_reps[0]
        right = ranked_reps[1]
        pending_merge_suggestions.append(
            MergeSuggestion(
                merge_id=f"merge_{left.family_id}_{right.family_id}",
                family_ids=(left.family_id, right.family_id),
                candidate_ids=(
                    left.representative_candidate_id,
                    right.representative_candidate_id,
                ),
                rationale=(
                    "Top frontier families remain distinct; compare or synthesize them before dropping either lane."
                ),
            )
        )

    return FrontierSummary(
        frontier_id=frontier.frontier_id,
        candidate_count=len(frontier.candidates),
        family_count=len({candidate.family_id for candidate in frontier.candidates}),
        family_representatives=tuple(representatives),
        dropped_family_reasons=dropped_family_reasons,
        pending_queries=tuple(queries),
        pending_merge_suggestions=tuple(pending_merge_suggestions),
        budget_allocations=budget_allocations,
    )
