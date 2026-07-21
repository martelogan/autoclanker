"""A python_module delegate that emits schema-invalid designated evidence.

Regression fixture for the session write path: an adapter-produced result
whose ``evidence_metadata`` carries a designated key (``clankerprof_compare``)
that fails its declared schema shape must be refused as a recorded
validation failure before the observation is appended — never written as a
"valid" line that silently vanishes into quarantine on the next read.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from autoclanker.bayes_layer.types import (
    EvalExecutionContext,
    GeneStateRef,
    JsonValue,
    ValidAdapterConfig,
    ValidEvalResult,
)
from tests.fixtures.adapter_shim_common import ContractShimAdapter


class InvalidEvidenceShimAdapter(ContractShimAdapter):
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
        invalid_evidence: dict[str, JsonValue] = {
            "clankerprof_compare": {
                "schema_version": "clankerprof.compare.v1",
            }
        }
        return replace(base, evidence_metadata=invalid_evidence)


def build_autoclanker_adapter(
    config: ValidAdapterConfig,
) -> InvalidEvidenceShimAdapter:
    return InvalidEvidenceShimAdapter(
        config,
        kind=config.kind,
        execution_mode="python_module",
        detail="Loaded invalid-evidence python_module shim",
    )
