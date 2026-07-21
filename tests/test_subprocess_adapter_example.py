"""The shipped subprocess reference adapter and its documented wire protocol.

`examples/adapters/subprocess_echo_adapter.py` + `subprocess_echo.yaml` are the
runnable reference implementation of the external adapter wire protocol
documented in docs/INTEGRATIONS.md ("External adapter wire protocol"). These
tests pin: the shipped config validates and probes available through the CLI,
the adapter serves the full operation surface with a schema-valid eval result,
the documented failure messages are the real ones, and the doc section names
every operation the wire actually speaks.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import subprocess
import sys

from pathlib import Path
from typing import cast

import pytest

from autoclanker.bayes_layer import load_serialized_payload, validate_adapter_config
from autoclanker.bayes_layer.adapters import (
    EvalLoopAdapter,
    external as external_module,
    load_adapter,
)
from autoclanker.bayes_layer.types import (
    AdapterFailure,
    GeneStateRef,
    JsonValue,
    ValidAdapterConfig,
    ValidEvalResult,
    to_json_value,
)
from autoclanker.cli import main
from tests.compliance import covers

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_CONFIG = ROOT / "examples" / "adapters" / "subprocess_echo.yaml"
EXAMPLE_SCRIPT = ROOT / "examples" / "adapters" / "subprocess_echo_adapter.py"

_WIRE_OPERATIONS = {
    "probe",
    "build_registry",
    "capture_eval_contract",
    "materialize_candidate",
    "evaluate_candidate",
    "commit_candidate",
}


def _example_adapter_config() -> ValidAdapterConfig:
    return ValidAdapterConfig(
        kind="subprocess",
        mode="subprocess_cli",
        session_root=".autoclanker",
        command=(sys.executable, str(EXAMPLE_SCRIPT)),
        base_dir=str(EXAMPLE_CONFIG.parent),
    )


@covers("M1-004")
def test_subprocess_echo_example_validates_and_probes_available_via_cli(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The shipped command uses a repo-root-relative script path, so run the
    # CLI handlers from the repository root exactly as the config documents.
    monkeypatch.chdir(ROOT)

    assert (
        main(
            [
                "adapter",
                "validate-config",
                "--input",
                "examples/adapters/subprocess_echo.yaml",
            ]
        )
        == 0
    )
    validated = cast("dict[str, object]", json.loads(capsys.readouterr().out))
    assert validated["kind"] == "subprocess"
    assert validated["mode"] == "subprocess_cli"

    assert (
        main(
            [
                "adapter",
                "probe",
                "--input",
                "examples/adapters/subprocess_echo.yaml",
            ]
        )
        == 0
    )
    probe_payload = cast("dict[str, object]", json.loads(capsys.readouterr().out))
    assert probe_payload["available"] is True
    assert probe_payload["detail"] == "subprocess echo adapter ready"


@covers("M1-004")
def test_subprocess_echo_adapter_serves_registry_contract_and_valid_eval() -> None:
    config = _example_adapter_config()
    adapter = load_adapter(config)

    registry = adapter.build_registry()
    assert registry.known_gene_ids() == ("echo.delay",)
    registry_entry = registry.to_dict()["echo.delay"]
    assert registry_entry["states"] == ["delay_off", "delay_small"]
    assert registry_entry["default_state"] == "delay_off"
    genotype = registry.default_genotype()
    assert genotype == (GeneStateRef(gene_id="echo.delay", state_id="delay_off"),)

    # capture_eval_contract is answered by the subprocess itself, not the
    # local fallback: the digests follow the echo adapter's documented recipe.
    contract = adapter.capture_eval_contract()
    config_json = to_json_value(config)
    expected_basis = json.dumps(
        {"label": "contract", "payload": config_json}, sort_keys=True
    )
    assert contract.contract_digest == (
        "sha256:" + hashlib.sha256(expected_basis.encode("utf-8")).hexdigest()
    )

    materialized = adapter.materialize_candidate(genotype)
    assert materialized["materialized"] is True

    evaluation = adapter.evaluate_candidate(
        era_id="era_demo_v1",
        candidate_id="cand_echo_demo",
        genotype=genotype,
        seed=7,
    )
    assert isinstance(evaluation, ValidEvalResult)
    assert evaluation.status == "valid"
    assert evaluation.utility == 0.9
    assert evaluation.raw_metrics["metric_source"] == "subprocess_echo"

    replayed = adapter.evaluate_candidate(
        era_id="era_demo_v1",
        candidate_id="cand_echo_demo",
        genotype=genotype,
        seed=7,
    )
    assert replayed == evaluation

    committed = adapter.commit_candidate("cand_echo_demo")
    assert committed["committed"] is True


@covers("M1-004")
def test_subprocess_echo_yaml_resolves_to_the_shipped_script(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(ROOT)
    config = validate_adapter_config(
        load_serialized_payload(EXAMPLE_CONFIG),
        base_dir=EXAMPLE_CONFIG.parent,
    )
    assert config.kind == "subprocess"
    assert config.command == ("python3", "examples/adapters/subprocess_echo_adapter.py")
    assert (ROOT / config.command[1]).is_file()


@covers("M1-004")
def test_subprocess_adapter_failures_carry_the_documented_message_shapes() -> None:
    def _adapter_for(*command: str) -> EvalLoopAdapter:
        return load_adapter(
            ValidAdapterConfig(
                kind="subprocess",
                mode="subprocess_cli",
                session_root=".autoclanker",
                command=command,
            )
        )

    garbage = _adapter_for(sys.executable, "-c", "print('not json')")
    with pytest.raises(AdapterFailure, match="Subprocess adapter emitted invalid JSON"):
        garbage.probe()

    failing = _adapter_for(
        sys.executable,
        "-c",
        "import sys; sys.stderr.write('boom'); sys.exit(3)",
    )
    with pytest.raises(
        AdapterFailure,
        match=r"Subprocess adapter command failed with rc=3: boom",
    ):
        failing.probe()

    missing_states = _adapter_for(
        sys.executable,
        "-c",
        'print(\'{"echo.delay": {"default_state": "delay_off"}}\')',
    )
    with pytest.raises(
        AdapterFailure, match=r"Registry response requires a states list\."
    ):
        missing_states.build_registry()


@covers("M1-004")
def test_wire_protocol_doc_names_every_request_operation_literally() -> None:
    source = inspect.getsource(external_module)
    call_site_operations = set(re.findall(r'_request\(\s*"([a-z_]+)"', source))
    assert call_site_operations == _WIRE_OPERATIONS

    integrations = (ROOT / "docs" / "INTEGRATIONS.md").read_text(encoding="utf-8")
    assert "External adapter wire protocol" in integrations
    for operation in sorted(_WIRE_OPERATIONS):
        assert f"`{operation}`" in integrations

    for token in (
        "examples/adapters/subprocess_echo_adapter.py",
        "examples/adapters/subprocess_echo.yaml",
        "AUTOCLANKER_SUBPROCESS_TIMEOUT_SEC",
        "Subprocess adapter command failed with rc=",
        "Subprocess adapter emitted invalid JSON",
        "build_autoclanker_adapter",
        "AUTOCLANKER_ADAPTER",
        "schemas/eval_result.schema.json",
    ):
        assert token in integrations


def _echo_response(request: dict[str, JsonValue]) -> dict[str, object]:
    completed = subprocess.run(
        [sys.executable, str(EXAMPLE_SCRIPT)],
        input=json.dumps(request),
        capture_output=True,
        check=True,
        text=True,
        timeout=60,
    )
    return cast("dict[str, object]", json.loads(completed.stdout))


@covers("M1-004")
def test_reference_adapter_rejects_unknown_operations_with_nonzero_exit() -> None:
    completed = subprocess.run(
        [sys.executable, str(EXAMPLE_SCRIPT)],
        input=json.dumps({"operation": "definitely_not_an_operation"}),
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )
    assert completed.returncode != 0
    assert "Unsupported operation" in completed.stderr

    probe = _echo_response({"operation": "probe", "config": {}})
    assert probe["available"] is True
