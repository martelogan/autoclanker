from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from autoclanker.bayes_layer.registry import GeneRegistry, duplicate_gene_ids
from autoclanker.bayes_layer.types import (
    AdapterFailure,
    EvalContractSnapshot,
    EvalExecutionContext,
    GeneStateRef,
    JsonValue,
    ValidAdapterConfig,
    ValidEvalResult,
)


def require_single_state_per_gene(
    genotype: Sequence[GeneStateRef],
    *,
    adapter_kind: str,
) -> None:
    """Refuse a genotype carrying more than one state for any gene.

    Adapters materialize genotypes through gene-keyed structures
    (``GOALLOOP_GENE_*`` environment variables, settings maps keyed by
    gene id), which silently collapse duplicate genes to a single state
    while the recorded genotype still lists every requested state. Every
    adapter's ``materialize_candidate`` and ``evaluate_candidate`` boundary
    calls this defense-in-depth guard before anything is built from the
    genotype, so a conflicted genotype is an explicit ``AdapterFailure``
    rather than a dishonest observation.
    """
    conflicted = duplicate_gene_ids(genotype)
    if conflicted:
        raise AdapterFailure(
            f"{adapter_kind} adapter refuses a genotype with conflicting "
            f"states for gene(s) {', '.join(conflicted)}: a genotype holds "
            "at most one state per gene, and gene-keyed materialization "
            "would silently drop all but one of the requested states."
        )


@dataclass(frozen=True, slots=True)
class AdapterProbeResult:
    kind: str
    mode: str
    available: bool
    detail: str
    session_root: str
    metadata: Mapping[str, JsonValue] | None = None


class EvalLoopAdapter(Protocol):
    kind: str
    config: ValidAdapterConfig

    def probe(self) -> AdapterProbeResult: ...

    def build_registry(self) -> GeneRegistry: ...

    def capture_eval_contract(self) -> EvalContractSnapshot: ...

    def materialize_candidate(
        self,
        genotype: Sequence[GeneStateRef],
    ) -> Mapping[str, JsonValue]: ...

    def evaluate_candidate(
        self,
        *,
        era_id: str,
        candidate_id: str,
        genotype: Sequence[GeneStateRef],
        seed: int = 0,
        replication_index: int = 0,
        execution_context: EvalExecutionContext | None = None,
    ) -> ValidEvalResult: ...

    def commit_candidate(
        self,
        candidate_id: str,
    ) -> Mapping[str, JsonValue]: ...
