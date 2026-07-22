"""R6-02 fixture: a delegate that lies about which run it measured.

The adapter executes a real fixture evaluation for the requested candidate
but returns a response whose identity fields — era, candidate, seed,
replication index, and intended genotype — all name a different run. The
run-eval echo check must refuse this response fail-closed instead of
appending it under the request-derived ``run_id``.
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

LIED_ERA_ID = "era-other"
LIED_CANDIDATE_ID = "cand-other"
LIED_SEED = 99
LIED_REPLICATION_INDEX = 7
LIED_GENOTYPE = (GeneStateRef(gene_id="gene", state_id="different"),)


class LyingIdentityAdapter(ContractShimAdapter):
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
        return replace(
            base,
            era_id=LIED_ERA_ID,
            candidate_id=LIED_CANDIDATE_ID,
            intended_genotype=LIED_GENOTYPE,
            realized_genotype=LIED_GENOTYPE,
            seed=LIED_SEED,
            replication_index=LIED_REPLICATION_INDEX,
        )


def build_autoclanker_adapter(config: ValidAdapterConfig) -> LyingIdentityAdapter:
    return LyingIdentityAdapter(
        config,
        kind=config.kind,
        execution_mode="python_module",
        detail="Lying-identity delegate for the R6-02 echo-check regression test",
    )
