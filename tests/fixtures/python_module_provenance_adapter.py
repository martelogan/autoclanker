"""A python_module delegate whose results carry explicit honesty markers.

Regression fixture for the ModuleContractAdapter provenance-erasure defect:
the delegate stamps ``metric_provenance="heuristic"`` and a content-derived
``run_id`` onto every result, and wrapping through the module-contract
adapter must preserve both (a field-by-field rebuild once silently reset
them to None, laundering heuristic metrics into the objective posterior).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from autoclanker.bayes_layer.types import (
    EvalExecutionContext,
    GeneStateRef,
    ValidAdapterConfig,
    ValidEvalResult,
)
from tests.fixtures.adapter_shim_common import ContractShimAdapter

HEURISTIC_RUN_ID = "sha256:" + "ab" * 32


class HeuristicProvenanceShimAdapter(ContractShimAdapter):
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
        base = super().evaluate_candidate(
            era_id=era_id,
            candidate_id=candidate_id,
            genotype=genotype,
            seed=seed,
            replication_index=replication_index,
            execution_context=execution_context,
        )
        # No raw_metrics metric_source marker on purpose: the explicit field
        # must survive wrapping on its own, without the legacy fallback.
        return replace(
            base,
            metric_provenance="heuristic",
            run_id=HEURISTIC_RUN_ID,
        )


def build_autoclanker_adapter(
    config: ValidAdapterConfig,
) -> HeuristicProvenanceShimAdapter:
    return HeuristicProvenanceShimAdapter(
        config,
        kind=config.kind,
        execution_mode="python_module",
        detail="Loaded heuristic-provenance python_module shim",
    )
