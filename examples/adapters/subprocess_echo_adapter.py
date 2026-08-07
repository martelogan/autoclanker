#!/usr/bin/env python3
"""Runnable reference implementation of the autoclanker subprocess wire protocol.

Deliberately stdlib-only: any ``python3`` on PATH can serve it, with no
autoclanker import. Every adapter operation arrives as one JSON request object
on stdin (``{"operation": <op>, "config": <adapter config>, ...extras}``) and
must answer with exactly one JSON object on stdout. A nonzero exit status or
non-JSON stdout is surfaced to the caller as a typed adapter failure (CLI exit
surface 4). The full wire protocol is documented in ``docs/INTEGRATIONS.md``
under "External adapter wire protocol"; the matching config file is
``examples/adapters/subprocess_echo.yaml``.
"""

from __future__ import annotations

import hashlib
import json
import sys

GENE_ID = "echo.delay"
STATES = ("delay_off", "delay_small")
DEFAULT_STATE = "delay_off"
STATE_UTILITY = {"delay_off": 0.9, "delay_small": 0.4}


def _sha256(label: str, payload: object) -> str:
    basis = json.dumps({"label": label, "payload": payload}, sort_keys=True)
    return "sha256:" + hashlib.sha256(basis.encode("utf-8")).hexdigest()


def _int(value: object, default: int = 0) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else default


def _genotype(request: dict[str, object]) -> list[dict[str, str]]:
    raw = request.get("genotype")
    if not isinstance(raw, list):
        raise SystemExit("request.genotype must be a list of gene/state objects")
    refs: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise SystemExit("request.genotype items must be objects")
        refs.append(
            {"gene_id": str(item["gene_id"]), "state_id": str(item["state_id"])}
        )
    return refs


def _evaluate_candidate(request: dict[str, object]) -> dict[str, object]:
    genotype = _genotype(request)
    states = {ref["gene_id"]: ref["state_id"] for ref in genotype}
    utility = STATE_UTILITY.get(states.get(GENE_ID, ""), 0.1)
    patch_basis = "|".join(
        sorted(f"{ref['gene_id']}:{ref['state_id']}" for ref in genotype)
    )
    return {
        "era_id": str(request.get("era_id")),
        "candidate_id": str(request.get("candidate_id")),
        "intended_genotype": genotype,
        "realized_genotype": genotype,
        "patch_hash": (
            "sha256:" + hashlib.sha256(patch_basis.encode("utf-8")).hexdigest()
        ),
        "status": "valid",
        "seed": _int(request.get("seed")),
        "runtime_sec": 0.01,
        "peak_vram_mb": 0.0,
        "raw_metrics": {"echo_utility": utility, "metric_source": "subprocess_echo"},
        "delta_perf": utility,
        "utility": utility,
        "replication_index": _int(request.get("replication_index")),
        "failure_metadata": {},
    }


def _respond(request: dict[str, object]) -> dict[str, object]:
    operation = request.get("operation")
    config = request.get("config")
    if operation == "probe":
        return {
            "available": True,
            "detail": "subprocess echo adapter ready",
            "metadata": {"adapter": "subprocess_echo", "protocol": "json-over-stdio"},
        }
    if operation == "build_registry":
        return {
            GENE_ID: {
                "states": list(STATES),
                "default_state": DEFAULT_STATE,
                "description": "Demo lever: how long the echo adapter pretends to wait.",
                "surface_kind": "runtime_option",
                "semantic_level": "concrete",
            }
        }
    if operation == "capture_eval_contract":
        return {
            "contract_digest": _sha256("contract", config),
            "benchmark_tree_digest": _sha256("benchmark_tree", config),
            "eval_harness_digest": _sha256("eval_harness", config),
            "adapter_config_digest": _sha256("adapter_config", config),
            "environment_digest": _sha256("environment", config),
        }
    if operation == "materialize_candidate":
        return {
            "materialized": True,
            "genotype": _genotype(request),
            "note": "echo adapter performs no code changes",
        }
    if operation == "evaluate_candidate":
        return _evaluate_candidate(request)
    if operation == "commit_candidate":
        return {"committed": True, "candidate_id": str(request.get("candidate_id"))}
    raise SystemExit(f"Unsupported operation {operation!r}")


def main() -> int:
    request = json.loads(sys.stdin.read())
    if not isinstance(request, dict):
        raise SystemExit("expected a JSON request object on stdin")
    print(json.dumps(_respond(request), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
