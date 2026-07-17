from __future__ import annotations

import json
import threading

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from autoclanker.cli import main as autoclanker_main
from goalloop.cli import main as goalloop_main
from goalloop.model import (
    AUDIT_FILENAME,
    DEFAULT_GATE_TIMEOUT_SEC,
    GATE_TIMEOUT_ENV,
    HISTORY_FILENAME,
    TRACKER_FILENAME,
    LoopPaths,
    Requirement,
    audit_converged,
    decoded_stream,
    effective_gate_timeout_sec,
    load_audit_rounds,
    load_charter,
    load_requirements,
    render_tracker_row,
    waves_summary,
)
from tests.compliance import covers

TRACKER_HEADER = (
    "# demo — requirements tracker\n\n"
    "## Wave A — test\n\n"
    "| ID | Requirement | Verify | Status | Notes |\n"
    "| --- | --- | --- | --- | --- |\n"
)

# Frozen digest vector: the contract digest of an init-scaffolded charter
# (name "demo", gates ("true",), no audit) exactly as computed BEFORE
# gate_timeout_sec existed. Charters that do not set the key must keep this
# digest bit-for-bit — upgrading goalloop must never drift a locked loop.
PRE_GATE_TIMEOUT_DIGEST = (
    "85af29f638b5f1985282b067f690dd55cea5a1b9157898ca46aef68593d1ad55"
)


def _init_loop(
    root: Path,
    *,
    gates: tuple[str, ...] = ("true",),
    auditor: str | None = None,
    max_rounds: int = 3,
    convergence: str | None = None,
    gate_timeout_sec: int | None = None,
) -> None:
    argv = ["init", "--name", "demo", "--root", str(root)]
    for gate in gates:
        argv.extend(["--gate", gate])
    if auditor is not None:
        argv.extend(["--auditor", auditor, "--max-audit-rounds", str(max_rounds)])
    if convergence is not None:
        argv.extend(["--audit-convergence", convergence])
    if gate_timeout_sec is not None:
        argv.extend(["--gate-timeout-sec", str(gate_timeout_sec)])
    assert goalloop_main(argv) == 0


def _write_tracker(root: Path, rows: list[str]) -> None:
    (root / TRACKER_FILENAME).write_text(
        TRACKER_HEADER + "\n".join(rows) + "\n", encoding="utf-8"
    )


def _last_json(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    return json.loads(capsys.readouterr().out)


@covers("M10-001")
def test_init_scaffolds_charter_tracker_and_history(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path, gates=("true", "echo second"))
    payload = _last_json(capsys)
    assert payload["ok"] is True
    paths = LoopPaths(root=tmp_path)
    assert paths.exists()
    charter = load_charter(paths)
    assert charter.name == "demo"
    assert charter.gates == ("true", "echo second")
    assert charter.audit_enabled is False
    assert "## Outcome" in charter.body
    assert "## Stop conditions" in charter.body
    rows = load_requirements(paths)
    assert [row.requirement_id for row in rows] == ["A-01"]
    events = [
        json.loads(line)
        for line in (tmp_path / HISTORY_FILENAME).read_text().splitlines()
    ]
    assert events[0]["event"] == "init"


@covers("M10-001")
def test_init_refuses_to_overwrite_an_existing_loop(tmp_path: Path) -> None:
    _init_loop(tmp_path)
    assert goalloop_main(["init", "--name", "again", "--root", str(tmp_path)]) == 2


@covers("M10-001")
def test_init_defaults_to_a_trivially_green_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert goalloop_main(["init", "--name", "demo", "--root", str(tmp_path)]) == 0
    capsys.readouterr()
    assert load_charter(LoopPaths(root=tmp_path)).gates == ("true",)


@covers("M10-001")
def test_status_reports_waves_gates_and_audit_state(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path, auditor="codex exec")
    _write_tracker(
        tmp_path,
        [
            "| A-01 | first | pytest -k one | done | |",
            "| A-02 | second | pytest -k two | todo | |",
            "| B-01 | third | pytest -k three | dropped | superseded |",
        ],
    )
    capsys.readouterr()
    assert goalloop_main(["status", "--root", str(tmp_path)]) == 0
    payload = _last_json(capsys)
    assert payload["done"] == 2
    assert payload["total"] == 3
    waves = {wave["wave"]: wave for wave in payload["waves"]}
    assert waves["A"]["pending"] == [
        {"id": "A-02", "status": "todo", "requirement": "second"}
    ]
    assert waves["B"]["pending"] == []
    audit = payload["audit"]
    assert audit == {
        "enabled": True,
        "rounds": 0,
        "max_rounds": 3,
        "convergence": "zero",
        "converged": False,
    }


@covers("M10-001")
def test_assert_fails_on_unfinished_ids_and_waves(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path)
    _write_tracker(
        tmp_path,
        [
            "| A-01 | first | check | done | |",
            "| A-02 | second | check | doing | |",
            "| B-01 | third | check | done | |",
        ],
    )
    capsys.readouterr()
    assert goalloop_main(["assert", "A-01", "B", "--root", str(tmp_path)]) == 0
    assert _last_json(capsys) == {"ok": True, "not_done": [], "unknown": []}
    assert goalloop_main(["assert", "A", "--root", str(tmp_path)]) == 1
    assert _last_json(capsys)["not_done"] == [{"id": "A-02", "status": "doing"}]


@covers("M10-001")
def test_gate_propagates_the_real_exit_code_and_stops_at_first_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path, gates=("echo pre", "exit 7", "echo never"))
    capsys.readouterr()
    assert goalloop_main(["gate", "--root", str(tmp_path)]) == 7
    payload = _last_json(capsys)
    assert payload["ok"] is False
    results = payload["results"]
    assert [result["gate"] for result in results] == ["echo pre", "exit 7"]
    assert results[0]["exit_code"] == 0
    assert "pre" in results[0]["output_tail"]
    assert results[1]["exit_code"] == 7


@covers("M10-001")
def test_goal_blocks_while_requirements_are_pending(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path)
    capsys.readouterr()
    assert goalloop_main(["goal", "--root", str(tmp_path)]) == 3
    payload = _last_json(capsys)
    assert payload["reason"] == "requirements pending"
    assert payload["pending"] == ["A-01"]


@covers("M10-001")
def test_goal_passes_only_when_rows_finish_and_gates_succeed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path, gates=("exit 3",))
    _write_tracker(tmp_path, ["| A-01 | first | check | done | |"])
    capsys.readouterr()
    # A gate exiting 3 propagates verbatim — deliberately the same number as
    # EXIT_GOAL_BLOCKED, demonstrating why the JSON reason is authoritative.
    assert goalloop_main(["goal", "--root", str(tmp_path)]) == 3
    assert _last_json(capsys)["reason"] == "gate failed"

    charter_path = tmp_path / "goalloop.charter.md"
    charter_path.write_text(
        charter_path.read_text(encoding="utf-8").replace("exit 3", "echo done"),
        encoding="utf-8",
    )
    # Changing the gates changes the contract: goal refuses until re-locked.
    assert goalloop_main(["goal", "--root", str(tmp_path)]) == 3
    assert _last_json(capsys)["reason"] == "contract drifted"
    assert goalloop_main(["lock", "--root", str(tmp_path)]) == 0
    assert _last_json(capsys)["changed"] is True

    assert goalloop_main(["goal", "--root", str(tmp_path)]) == 0
    assert _last_json(capsys)["reason"] == "goal met"
    events = [
        json.loads(line)
        for line in (tmp_path / HISTORY_FILENAME).read_text().splitlines()
    ]
    assert events[-1]["event"] == "goal"
    assert events[-1]["ok"] is True
    assert events[-1]["contract_digest"] == events[-2]["contract_digest"]


@covers("M10-003")
def test_handoff_emits_the_protocol_pending_rows_and_charter_body(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path, gates=("./bin/dev check",))
    _write_tracker(
        tmp_path,
        [
            "| A-01 | first | check | done | |",
            "| A-02 | wire the adapter | check | todo | |",
        ],
    )
    capsys.readouterr()
    assert goalloop_main(["handoff", "--root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "You are continuing a goal loop" in out
    assert "never pipe a gate into tail/head" in out
    assert "A-02 [todo] wire the adapter" in out
    assert "./bin/dev check" in out
    assert "## Stop conditions" in out

    assert goalloop_main(["handoff", "--json", "--root", str(tmp_path)]) == 0
    payload = _last_json(capsys)
    assert "protocol" in payload
    assert payload["status"]["done"] == 1


@covers("M10-002")
def test_audit_prompt_requires_an_auditor_and_embeds_loop_state(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path)
    capsys.readouterr()
    assert goalloop_main(["audit", "prompt", "--root", str(tmp_path)]) == 2

    audit_root = tmp_path / "audited"
    _init_loop(audit_root, auditor="codex exec")
    _write_tracker(audit_root, ["| A-01 | first | check | done | |"])
    capsys.readouterr()
    assert goalloop_main(["audit", "prompt", "--root", str(audit_root)]) == 0
    out = capsys.readouterr().out
    assert "MUST attempt reproduction" in out
    assert "STRICT JSON" in out
    assert "| A-01 | first | check | done | |" in out
    assert "(none yet)" in out


@covers("M10-002")
def test_audit_ingest_appends_confirmed_waves_and_refutation_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path, auditor="codex exec")
    _write_tracker(tmp_path, ["| A-01 | first | check | done | |"])
    findings = tmp_path / "findings.json"
    findings.write_text(
        json.dumps(
            [
                {
                    "title": "boundary math off by one",
                    "verdict": "confirmed",
                    "evidence": "pytest -k boundary fails",
                },
                {
                    "title": "alleged race",
                    "verdict": "refuted",
                    "evidence": "single-threaded by construction",
                },
            ]
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(tmp_path)]) == 0
    )
    payload = _last_json(capsys)
    assert payload == {
        "ok": True,
        "round": 1,
        "confirmed": 1,
        "refuted": 1,
        "converged": False,
        "rounds_remaining": 2,
    }
    paths = LoopPaths(root=tmp_path)
    rows = {row.requirement_id: row for row in load_requirements(paths)}
    assert rows["R1-01"].requirement == "boundary math off by one"
    assert rows["R1-01"].status == "todo"
    audit_log = (tmp_path / AUDIT_FILENAME).read_text(encoding="utf-8")
    assert "## Round 1" in audit_log
    assert "- CONFIRMED [R1-01] boundary math off by one" in audit_log
    assert "- REFUTED alleged race: single-threaded by construction" in audit_log
    rounds = load_audit_rounds(paths)
    assert rounds[0].confirmed_ids == ["R1-01"]
    assert rounds[0].refuted_titles == ["alleged race"]

    # Goal stays blocked: the confirmed finding is now a pending requirement.
    assert goalloop_main(["goal", "--root", str(tmp_path)]) == 3
    assert _last_json(capsys)["pending"] == ["R1-01"]


@covers("M10-002")
def test_audit_converges_on_an_empty_round_and_unblocks_goal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path, auditor="codex exec")
    _write_tracker(tmp_path, ["| A-01 | first | check | done | |"])
    capsys.readouterr()

    # Audit enabled but no rounds yet: goal must block on convergence.
    assert goalloop_main(["goal", "--root", str(tmp_path)]) == 3
    assert _last_json(capsys)["reason"] == "audit not converged"

    findings = tmp_path / "findings.json"
    findings.write_text("[]", encoding="utf-8")
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(tmp_path)]) == 0
    )
    assert _last_json(capsys)["converged"] is True
    assert goalloop_main(["goal", "--root", str(tmp_path)]) == 0
    assert _last_json(capsys)["reason"] == "goal met"

    assert goalloop_main(["audit", "status", "--root", str(tmp_path)]) == 0
    payload = _last_json(capsys)
    assert payload["converged"] is True
    assert payload["rounds"] == [{"round": 1, "confirmed": 0, "refuted": 0}]


@covers("M10-002")
def test_audit_ingest_enforces_the_round_budget_and_finding_shape(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path, auditor="codex exec", max_rounds=1)
    _write_tracker(tmp_path, ["| A-01 | first | check | done | |"])
    findings = tmp_path / "findings.json"

    findings.write_text(json.dumps({"not": "a list"}), encoding="utf-8")
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(tmp_path)]) == 2
    )

    findings.write_text(
        json.dumps([{"title": "no verdict", "evidence": "x"}]), encoding="utf-8"
    )
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(tmp_path)]) == 2
    )

    findings.write_text("[]", encoding="utf-8")
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(tmp_path)]) == 0
    )
    capsys.readouterr()
    # Re-ingesting the SAME findings file is idempotent (it is still round 1);
    # the round budget applies only to genuinely new findings.
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(tmp_path)]) == 0
    )
    assert _last_json(capsys)["already_ingested"] is True
    findings.write_text(
        json.dumps([{"title": "late find", "verdict": "refuted", "evidence": "proof"}]),
        encoding="utf-8",
    )
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(tmp_path)]) == 2
    )
    error = capsys.readouterr().err
    assert "escalate to a human" in error


@covers("M10-001")
def test_tracker_validation_rejects_malformed_rows(tmp_path: Path) -> None:
    _init_loop(tmp_path)
    paths = LoopPaths(root=tmp_path)

    _write_tracker(tmp_path, ["| A-01 | first | check | shipped | |"])
    with pytest.raises(ValueError, match="Invalid status"):
        load_requirements(paths)

    _write_tracker(tmp_path, ["| A-01 | first | check | dropped | |"])
    with pytest.raises(ValueError, match="dropped without a reason"):
        load_requirements(paths)

    _write_tracker(
        tmp_path,
        ["| A-01 | first | check | todo | |", "| A-01 | dup | check | todo | |"],
    )
    with pytest.raises(ValueError, match="Duplicate requirement IDs"):
        load_requirements(paths)

    _write_tracker(tmp_path, ["| A-01 | missing cells | todo |"])
    with pytest.raises(ValueError, match="5 cells"):
        load_requirements(paths)


@covers("M10-001")
def test_charter_validation_rejects_malformed_frontmatter(tmp_path: Path) -> None:
    paths = LoopPaths(root=tmp_path)
    with pytest.raises(ValueError, match="run goalloop init first"):
        load_charter(paths)
    with pytest.raises(ValueError, match="run goalloop init first"):
        load_requirements(paths)

    charter = tmp_path / "goalloop.charter.md"
    charter.write_text("# no frontmatter\n", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML frontmatter"):
        load_charter(paths)

    charter.write_text("---\n- just\n- a list\n---\nbody\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a mapping"):
        load_charter(paths)

    charter.write_text("---\ngates: ['true']\n---\nbody\n", encoding="utf-8")
    with pytest.raises(ValueError, match="requires a name"):
        load_charter(paths)

    charter.write_text("---\nname: demo\ngates: []\n---\nbody\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty gates"):
        load_charter(paths)

    charter.write_text(
        "---\nname: demo\ngates: ['true']\naudit: nope\n---\nbody\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="audit block must be a mapping"):
        load_charter(paths)

    charter.write_text(
        "---\nname: demo\ngates: ['true']\naudit:\n  auditor: codex\n"
        "  max_rounds: soon\n---\nbody\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="max_rounds must be an integer"):
        load_charter(paths)


@covers("M10-001")
def test_model_helpers_round_trip_rows_and_convergence(tmp_path: Path) -> None:
    row = Requirement(
        requirement_id="A2-03",
        requirement="do the thing",
        verify="pytest -k thing",
        status="todo",
        notes="",
    )
    assert row.wave == "A2"
    assert render_tracker_row(row) == (
        "| A2-03 | do the thing | pytest -k thing | todo |  |"
    )
    assert waves_summary([row])[0]["wave"] == "A2"

    _init_loop(tmp_path)
    charter = load_charter(LoopPaths(root=tmp_path))
    assert audit_converged(charter, []) is True  # audit disabled -> converged


@covers("M10-004")
def test_contract_lock_tracks_semantic_charter_changes_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path, auditor="codex exec")
    capsys.readouterr()
    assert goalloop_main(["status", "--root", str(tmp_path)]) == 0
    contract = _last_json(capsys)["contract"]
    assert contract["locked"] is True
    assert contract["drifted"] is False
    assert contract["digest"] == contract["locked_digest"]

    # Editing the prose body does not move the contract.
    charter_path = tmp_path / "goalloop.charter.md"
    charter_path.write_text(
        charter_path.read_text(encoding="utf-8").replace(
            "<what will exist when this loop is done>", "A shipped adapter."
        ),
        encoding="utf-8",
    )
    assert goalloop_main(["status", "--root", str(tmp_path)]) == 0
    assert _last_json(capsys)["contract"]["drifted"] is False

    # Editing the audit policy does.
    charter_path.write_text(
        charter_path.read_text(encoding="utf-8").replace(
            "max_rounds: 3", "max_rounds: 9"
        ),
        encoding="utf-8",
    )
    assert goalloop_main(["status", "--root", str(tmp_path)]) == 0
    assert _last_json(capsys)["contract"]["drifted"] is True
    assert goalloop_main(["gate", "--root", str(tmp_path)]) == 0
    assert _last_json(capsys)["contract"]["drifted"] is True

    assert goalloop_main(["lock", "--root", str(tmp_path)]) == 0
    payload = _last_json(capsys)
    assert payload["changed"] is True
    assert goalloop_main(["status", "--root", str(tmp_path)]) == 0
    assert _last_json(capsys)["contract"]["drifted"] is False


@covers("M10-004")
def test_loops_without_a_recorded_lock_are_never_drifted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path)
    (tmp_path / HISTORY_FILENAME).unlink()
    _write_tracker(tmp_path, ["| A-01 | first | check | done | |"])
    capsys.readouterr()
    assert goalloop_main(["status", "--root", str(tmp_path)]) == 0
    contract = _last_json(capsys)["contract"]
    assert contract["locked"] is False
    assert contract["drifted"] is False
    assert goalloop_main(["goal", "--root", str(tmp_path)]) == 0


@covers("M10-003")
def test_umbrella_alias_dispatches_goalloop_with_the_real_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path)
    capsys.readouterr()
    with pytest.raises(SystemExit) as excinfo:
        autoclanker_main(["goalloop", "status", "--root", str(tmp_path)])
    assert excinfo.value.code == 0
    assert json.loads(capsys.readouterr().out)["name"] == "demo"

    with pytest.raises(SystemExit) as excinfo:
        autoclanker_main(["goalloop", "goal", "--root", str(tmp_path)])
    assert excinfo.value.code == 3


@covers("M10-003")
def test_goal_loop_skill_documents_the_portable_workflow() -> None:
    root = Path(__file__).resolve().parents[1]
    skill_dir = root / "skills" / "goal-loop"
    skill = skill_dir / "SKILL.md"
    agent = skill_dir / "agents" / "openai.yaml"

    assert skill.exists()
    assert agent.exists()
    rendered = skill.read_text(encoding="utf-8")
    for phrase in [
        "goalloop init",
        "goalloop handoff",
        "goalloop goal",
        "goalloop lock",
        "goalloop audit prompt",
        "goalloop audit ingest",
        "docs/GOALLOOP.md",
        "goalloop.tracker.md",
        "Claude Code",
        "Codex",
        "pi",
    ]:
        assert phrase in rendered


@covers("M10-001")
def test_tracker_rows_with_malformed_ids_error_instead_of_vanishing(
    tmp_path: Path,
) -> None:
    _init_loop(tmp_path)
    paths = LoopPaths(root=tmp_path)

    _write_tracker(
        tmp_path,
        [
            "| A-01 | first | check | done | |",
            "| A-CORE-01 | unfinished work | check | todo | |",
        ],
    )
    with pytest.raises(ValueError, match="Invalid requirement ID 'A-CORE-01'"):
        load_requirements(paths)

    _write_tracker(tmp_path, ["| a-01 | lowercase | check | todo | |"])
    with pytest.raises(ValueError, match="Invalid requirement ID"):
        load_requirements(paths)

    # Header and separator rows are still recognized, not treated as data.
    _write_tracker(tmp_path, ["| A-01 | first | check | done | |"])
    assert [row.requirement_id for row in load_requirements(paths)] == ["A-01"]


@covers("M10-001")
def test_assert_fails_on_unknown_selectors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path)
    _write_tracker(tmp_path, ["| A-01 | first | check | done | |"])
    capsys.readouterr()
    assert goalloop_main(["assert", "NOPE-99", "--root", str(tmp_path)]) == 1
    payload = _last_json(capsys)
    assert payload["ok"] is False
    assert payload["unknown"] == ["NOPE-99"]
    assert goalloop_main(["assert", "A-01", "--root", str(tmp_path)]) == 0
    assert _last_json(capsys)["unknown"] == []


@covers("M10-001")
def test_charter_rejects_non_string_gates_from_yaml_typing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # An unquoted YAML `true` parses as a boolean; silently coercing it to
    # the shell command "True" is platform-dependent (case-insensitive macOS
    # finds /bin/true, Linux exits 127). It must be a validation error.
    _init_loop(tmp_path)
    charter_path = tmp_path / "goalloop.charter.md"
    charter_path.write_text(
        charter_path.read_text(encoding="utf-8").replace("- 'true'", "- true"),
        encoding="utf-8",
    )
    capsys.readouterr()
    assert goalloop_main(["status", "--root", str(tmp_path)]) == 2
    error = capsys.readouterr().err
    assert "gates must be non-empty strings" in error
    assert "Quote YAML scalars" in error


@covers("M10-001")
def test_malformed_charter_yaml_and_missing_findings_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path, auditor="codex exec")
    charter_path = tmp_path / "goalloop.charter.md"
    original = charter_path.read_text(encoding="utf-8")

    charter_path.write_text(
        "---\nname: demo\ngates: [true\n---\nbody\n", encoding="utf-8"
    )
    capsys.readouterr()
    assert goalloop_main(["status", "--root", str(tmp_path)]) == 2
    assert "not valid YAML" in capsys.readouterr().err

    charter_path.write_text(original, encoding="utf-8")
    assert (
        goalloop_main(
            ["audit", "ingest", str(tmp_path / "nope.json"), "--root", str(tmp_path)]
        )
        == 2
    )
    assert "does not exist" in capsys.readouterr().err


@covers("M10-002")
def test_audit_ingest_rejects_tracker_corruption_and_wave_collisions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path, auditor="codex exec")
    _write_tracker(tmp_path, ["| A-01 | first | check | done | |"])
    findings = tmp_path / "findings.json"
    tracker_before = (tmp_path / TRACKER_FILENAME).read_text(encoding="utf-8")

    findings.write_text(
        json.dumps(
            [{"title": "pipe | injection", "verdict": "confirmed", "evidence": "x"}]
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(tmp_path)]) == 2
    )
    assert "corrupt the tracker" in capsys.readouterr().err
    assert (tmp_path / TRACKER_FILENAME).read_text(encoding="utf-8") == tracker_before

    findings.write_text(
        json.dumps(
            [{"title": "multi\nline", "verdict": "refuted", "evidence": "proof"}]
        ),
        encoding="utf-8",
    )
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(tmp_path)]) == 2
    )
    capsys.readouterr()

    # A pre-existing R1 wave blocks round-1 confirmed ingestion outright.
    _write_tracker(
        tmp_path,
        [
            "| A-01 | first | check | done | |",
            "| R1-01 | manually created | check | done | |",
        ],
    )
    findings.write_text(
        json.dumps(
            [{"title": "real bug", "verdict": "confirmed", "evidence": "repro"}]
        ),
        encoding="utf-8",
    )
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(tmp_path)]) == 2
    )
    assert "reserved for audit ingestion" in capsys.readouterr().err


@covers("M10-003")
def test_umbrella_rejects_global_output_flag_for_goalloop(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path)
    capsys.readouterr()
    assert (
        autoclanker_main(
            [
                "--output",
                str(tmp_path / "copy.json"),
                "goalloop",
                "status",
                "--root",
                str(tmp_path),
            ]
        )
        == 2
    )
    assert "shell redirection" in capsys.readouterr().err
    assert not (tmp_path / "copy.json").exists()


def test_goalloop_init_defaults_to_ten_audit_rounds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # No --max-audit-rounds: audits run as long as needed for convergence,
    # with the cap as a runaway backstop (default 10, not 3).
    assert (
        goalloop_main(
            [
                "init",
                "--name",
                "demo",
                "--root",
                str(tmp_path),
                "--gate",
                "true",
                "--auditor",
                "codex exec",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert goalloop_main(["audit", "status", "--root", str(tmp_path)]) == 0
    assert _last_json(capsys)["max_rounds"] == 10


@covers("M10-002")
def test_audit_no_major_policy_converges_on_minor_only_rounds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    findings = tmp_path / "findings.json"
    findings.write_text(
        json.dumps(
            [
                {
                    "title": "cosmetic spacing",
                    "verdict": "confirmed",
                    "evidence": "diff shows a stray space",
                    "severity": "minor",
                }
            ]
        ),
        encoding="utf-8",
    )

    # Under the default zero policy the same round does NOT converge.
    zero_root = tmp_path / "zero"
    _init_loop(zero_root, auditor="codex exec")
    _write_tracker(zero_root, ["| A-01 | first | check | done | |"])
    capsys.readouterr()
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(zero_root)]) == 0
    )
    assert _last_json(capsys)["converged"] is False

    # Under no_major a minor-only round converges; the pending R1 row still
    # blocks goal on requirements, not on the audit.
    root = tmp_path / "no_major"
    _init_loop(root, auditor="codex exec", convergence="no_major")
    _write_tracker(root, ["| A-01 | first | check | done | |"])
    capsys.readouterr()
    assert goalloop_main(["audit", "ingest", str(findings), "--root", str(root)]) == 0
    payload = _last_json(capsys)
    assert payload["confirmed"] == 1
    assert payload["converged"] is True
    assert goalloop_main(["goal", "--root", str(root)]) == 3
    assert _last_json(capsys)["reason"] == "requirements pending"

    # The severity travels to the audit log and the tracker Notes.
    audit_log = (root / AUDIT_FILENAME).read_text(encoding="utf-8")
    assert "- CONFIRMED [R1-01] (minor) cosmetic spacing" in audit_log
    rows = {row.requirement_id: row for row in load_requirements(LoopPaths(root=root))}
    assert "(minor)" in rows["R1-01"].notes

    # A major finding blocks convergence under no_major too.
    major_root = tmp_path / "major"
    _init_loop(major_root, auditor="codex exec", convergence="no_major")
    _write_tracker(major_root, ["| A-01 | first | check | done | |"])
    findings.write_text(
        json.dumps(
            [
                {
                    "title": "gate bypass",
                    "verdict": "confirmed",
                    "evidence": "compare exits 0 on a regression",
                    "severity": "major",
                }
            ]
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(major_root)])
        == 0
    )
    assert _last_json(capsys)["converged"] is False


@covers("M10-002")
def test_audit_severity_vocabulary_and_fail_closed_default(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path, auditor="codex exec", convergence="no_major")
    _write_tracker(tmp_path, ["| A-01 | first | check | done | |"])
    findings = tmp_path / "findings.json"

    findings.write_text(
        json.dumps(
            [
                {
                    "title": "x",
                    "verdict": "confirmed",
                    "evidence": "e",
                    "severity": "huge",
                }
            ]
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(tmp_path)]) == 2
    )
    assert "severity must be one of" in capsys.readouterr().err

    # Absent severity counts as major: the round must NOT converge even
    # under no_major (fail-closed — unlabeled findings never converge a loop).
    findings.write_text(
        json.dumps([{"title": "unlabeled", "verdict": "confirmed", "evidence": "e"}]),
        encoding="utf-8",
    )
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(tmp_path)]) == 0
    )
    assert _last_json(capsys)["converged"] is False
    rounds = load_audit_rounds(LoopPaths(root=tmp_path))
    assert rounds[-1].confirmed_severities == ["major"]


@covers("M10-002")
def test_audit_ingest_rejects_severity_impersonating_titles(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path, auditor="codex exec", convergence="no_major")
    _write_tracker(tmp_path, ["| A-01 | first | check | done | |"])
    paths = LoopPaths(root=tmp_path)
    findings = tmp_path / "findings.json"

    # A confirmed title starting with a severity parenthetical and NO
    # structured severity would read back from the audit log as minor
    # instead of the fail-closed major, flipping no_major convergence.
    # Ingest rejects it before any write.
    findings.write_text(
        json.dumps(
            [
                {
                    "title": "(minor) whatever",
                    "verdict": "confirmed",
                    "evidence": "fake repro",
                }
            ]
        ),
        encoding="utf-8",
    )
    tracker_before = paths.tracker.read_bytes()
    capsys.readouterr()
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(tmp_path)]) == 2
    )
    assert "impersonate the severity notation" in capsys.readouterr().err
    assert paths.tracker.read_bytes() == tracker_before
    assert not paths.audit.exists()

    # With the structured field present the paren-prefixed title is accepted:
    # the parser consumes the structured token as the severity, so the round
    # reads back minor-only and converges under no_major. Refuted titles are
    # untouched (REFUTED lines carry no severity).
    findings.write_text(
        json.dumps(
            [
                {
                    "title": "(minor) whatever",
                    "verdict": "confirmed",
                    "evidence": "fake repro",
                    "severity": "minor",
                },
                {
                    "title": "(minor) alleged",
                    "verdict": "refuted",
                    "evidence": "proof",
                },
            ]
        ),
        encoding="utf-8",
    )
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(tmp_path)]) == 0
    )
    assert _last_json(capsys)["converged"] is True
    rounds = load_audit_rounds(paths)
    assert rounds[-1].confirmed_severities == ["minor"]
    assert rounds[-1].refuted_titles == ["(minor) alleged"]

    # A structured major with a minor-impersonating title stays major:
    # the structured token wins and the round does NOT converge.
    major_root = tmp_path / "major"
    _init_loop(major_root, auditor="codex exec", convergence="no_major")
    _write_tracker(major_root, ["| A-01 | first | check | done | |"])
    findings.write_text(
        json.dumps(
            [
                {
                    "title": "(minor) whatever",
                    "verdict": "confirmed",
                    "evidence": "fake repro",
                    "severity": "major",
                }
            ]
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(major_root)])
        == 0
    )
    assert _last_json(capsys)["converged"] is False
    major_rounds = load_audit_rounds(LoopPaths(root=major_root))
    assert major_rounds[-1].confirmed_severities == ["major"]


@covers("M10-002")
def test_audit_notes_append_an_operator_section_to_the_prompt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path, auditor="codex exec")
    _write_tracker(tmp_path, ["| A-01 | first | check | done | |"])
    capsys.readouterr()
    assert goalloop_main(["audit", "prompt", "--root", str(tmp_path)]) == 0
    assert "--- OPERATOR NOTES ---" not in capsys.readouterr().out

    charter_path = tmp_path / "goalloop.charter.md"
    charter_path.write_text(
        charter_path.read_text(encoding="utf-8").replace(
            "  max_rounds: 3\n",
            "  max_rounds: 3\n  notes: |\n"
            "    Build single-hypothesis fixtures by hand; no fuzzing sweeps.\n",
        ),
        encoding="utf-8",
    )
    assert goalloop_main(["lock", "--root", str(tmp_path)]) == 0
    capsys.readouterr()
    assert goalloop_main(["audit", "prompt", "--root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "--- OPERATOR NOTES ---" in out
    assert "no fuzzing sweeps" in out


@covers("M10-004")
def test_convergence_policy_and_notes_join_the_contract_digest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path, auditor="codex exec")
    charter_path = tmp_path / "goalloop.charter.md"

    # Switching the convergence policy drifts the contract until re-locked.
    charter_path.write_text(
        charter_path.read_text(encoding="utf-8").replace(
            "  max_rounds: 3\n", "  max_rounds: 3\n  convergence: no_major\n"
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    assert goalloop_main(["status", "--root", str(tmp_path)]) == 0
    assert _last_json(capsys)["contract"]["drifted"] is True
    assert goalloop_main(["lock", "--root", str(tmp_path)]) == 0
    capsys.readouterr()

    # So does editing operator notes.
    charter_path.write_text(
        charter_path.read_text(encoding="utf-8").replace(
            "  convergence: no_major\n",
            "  convergence: no_major\n  notes: probe by hand\n",
        ),
        encoding="utf-8",
    )
    assert goalloop_main(["status", "--root", str(tmp_path)]) == 0
    assert _last_json(capsys)["contract"]["drifted"] is True

    # Unknown audit keys fail closed instead of silently weakening policy.
    charter_path.write_text(
        charter_path.read_text(encoding="utf-8").replace(
            "  notes: probe by hand\n", "  convergance: zero\n"
        ),
        encoding="utf-8",
    )
    assert goalloop_main(["status", "--root", str(tmp_path)]) == 2
    assert "unknown key: convergance" in capsys.readouterr().err

    # And a bad policy value is a parse error, not a silent default.
    charter_path.write_text(
        charter_path.read_text(encoding="utf-8")
        .replace("  convergance: zero\n", "")
        .replace("  convergence: no_major\n", "  convergence: mostly\n"),
        encoding="utf-8",
    )
    assert goalloop_main(["status", "--root", str(tmp_path)]) == 2
    assert "audit.convergence must be one of" in capsys.readouterr().err


@covers("M10-002")
def test_init_audit_convergence_flag_round_trips(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path, auditor="codex exec", convergence="no_major")
    assert "convergence: no_major" in (tmp_path / "goalloop.charter.md").read_text(
        encoding="utf-8"
    )
    capsys.readouterr()
    assert goalloop_main(["audit", "status", "--root", str(tmp_path)]) == 0
    payload = _last_json(capsys)
    assert payload["convergence"] == "no_major"
    assert payload["converged"] is False


@covers("M10-002")
def test_init_rejects_audit_flags_without_auditor(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Without --auditor there is no audit block to carry the flags; silently
    # dropping them would leave the audit vacuously converged — a weaker
    # definition of done than the operator asked for. Refuse, write nothing.
    rounds_root = tmp_path / "rounds_only"
    assert (
        goalloop_main(
            [
                "init",
                "--name",
                "demo",
                "--root",
                str(rounds_root),
                "--max-audit-rounds",
                "2",
            ]
        )
        == 2
    )
    error = capsys.readouterr().err
    assert "--max-audit-rounds" in error
    assert "require --auditor" in error
    assert not rounds_root.exists()

    convergence_root = tmp_path / "convergence_only"
    assert (
        goalloop_main(
            [
                "init",
                "--name",
                "demo",
                "--root",
                str(convergence_root),
                "--audit-convergence",
                "no_major",
            ]
        )
        == 2
    )
    assert "require --auditor" in capsys.readouterr().err
    assert not convergence_root.exists()

    # Both offending flags are named together.
    both_root = tmp_path / "both_orphaned"
    assert (
        goalloop_main(
            [
                "init",
                "--name",
                "demo",
                "--root",
                str(both_root),
                "--max-audit-rounds",
                "2",
                "--audit-convergence",
                "no_major",
            ]
        )
        == 2
    )
    error = capsys.readouterr().err
    assert "--max-audit-rounds" in error
    assert "--audit-convergence" in error
    assert not both_root.exists()

    # With --auditor the same flags round-trip through the charter.
    audited_root = tmp_path / "with_auditor"
    assert (
        goalloop_main(
            [
                "init",
                "--name",
                "demo",
                "--root",
                str(audited_root),
                "--auditor",
                "codex exec",
                "--max-audit-rounds",
                "2",
                "--audit-convergence",
                "no_major",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert goalloop_main(["audit", "status", "--root", str(audited_root)]) == 0
    payload = _last_json(capsys)
    assert payload["max_rounds"] == 2
    assert payload["convergence"] == "no_major"


@covers("M10-001")
def test_gate_timeout_maps_to_exit_124_and_timed_out_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(
        tmp_path,
        gates=("echo pre", "sleep 5", "echo never"),
        gate_timeout_sec=1,
    )
    assert "gate_timeout_sec: 1" in (tmp_path / "goalloop.charter.md").read_text(
        encoding="utf-8"
    )
    assert load_charter(LoopPaths(root=tmp_path)).gate_timeout_sec == 1
    capsys.readouterr()
    # The hung gate is killed at the budget and reported as exit 124 (the
    # coreutils timeout convention — a killed gate has no exit code of its
    # own); later gates never run.
    assert goalloop_main(["gate", "--root", str(tmp_path)]) == 124
    payload = _last_json(capsys)
    assert payload["ok"] is False
    results = payload["results"]
    assert [result["gate"] for result in results] == ["echo pre", "sleep 5"]
    assert results[0]["exit_code"] == 0
    assert "timed_out" not in results[0]
    assert results[1]["exit_code"] == 124
    assert results[1]["timed_out"] is True
    assert results[1]["output_tail"] == ""


@covers("M10-004")
def test_gate_timeout_sec_joins_contract_digest_only_when_set(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path)
    _write_tracker(tmp_path, ["| A-01 | first | check | done | |"])
    capsys.readouterr()
    assert goalloop_main(["status", "--root", str(tmp_path)]) == 0
    contract = _last_json(capsys)["contract"]
    # Digest vector: without the key, the digest is bit-identical to what
    # goalloop computed before gate_timeout_sec existed.
    assert contract["digest"] == PRE_GATE_TIMEOUT_DIGEST
    assert contract["drifted"] is False

    charter_path = tmp_path / "goalloop.charter.md"
    original = charter_path.read_text(encoding="utf-8")
    charter_path.write_text(
        original.replace("name: demo\n", "name: demo\ngate_timeout_sec: 30\n"),
        encoding="utf-8",
    )
    assert goalloop_main(["status", "--root", str(tmp_path)]) == 0
    contract = _last_json(capsys)["contract"]
    assert contract["digest"] != PRE_GATE_TIMEOUT_DIGEST
    assert contract["drifted"] is True

    # Adopting a timeout on a locked charter is a recorded contract change:
    # goal refuses until an explicit re-lock.
    assert goalloop_main(["goal", "--root", str(tmp_path)]) == 3
    assert _last_json(capsys)["reason"] == "contract drifted"
    assert goalloop_main(["lock", "--root", str(tmp_path)]) == 0
    assert _last_json(capsys)["changed"] is True
    assert goalloop_main(["goal", "--root", str(tmp_path)]) == 0
    assert _last_json(capsys)["reason"] == "goal met"

    # Removing the key restores the pre-feature digest bit-for-bit.
    charter_path.write_text(original, encoding="utf-8")
    assert goalloop_main(["status", "--root", str(tmp_path)]) == 0
    assert _last_json(capsys)["contract"]["digest"] == PRE_GATE_TIMEOUT_DIGEST


@covers("M10-001")
def test_gate_timeout_sec_validation_and_env_fallback(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _init_loop(tmp_path)
    charter_path = tmp_path / "goalloop.charter.md"
    original = charter_path.read_text(encoding="utf-8")
    # Bool (unquoted YAML true), non-positive, and non-int values are all
    # validation errors — never a silent default or coercion.
    for bad in ("true", "0", "-5", "fast"):
        charter_path.write_text(
            original.replace("name: demo\n", f"name: demo\ngate_timeout_sec: {bad}\n"),
            encoding="utf-8",
        )
        capsys.readouterr()
        assert goalloop_main(["status", "--root", str(tmp_path)]) == 2
        error = capsys.readouterr().err
        assert "gate_timeout_sec must be a positive integer" in error

    # init refuses a non-positive flag before scaffolding anything.
    fresh = tmp_path / "fresh"
    assert (
        goalloop_main(
            [
                "init",
                "--name",
                "demo",
                "--root",
                str(fresh),
                "--gate-timeout-sec",
                "0",
            ]
        )
        == 2
    )
    assert not fresh.exists()

    charter_path.write_text(original, encoding="utf-8")
    charter = load_charter(LoopPaths(root=tmp_path))
    assert charter.gate_timeout_sec is None
    # Unset in the charter: the environment applies (digest-neutral), with
    # invalid values falling back to the default so a bad environment can
    # never disable the bound.
    monkeypatch.delenv(GATE_TIMEOUT_ENV, raising=False)
    assert effective_gate_timeout_sec(charter) == DEFAULT_GATE_TIMEOUT_SEC
    for bad_env in ("", "not_a_number", "-3", "0"):
        monkeypatch.setenv(GATE_TIMEOUT_ENV, bad_env)
        assert effective_gate_timeout_sec(charter) == DEFAULT_GATE_TIMEOUT_SEC
    monkeypatch.setenv(GATE_TIMEOUT_ENV, "12.5")
    assert effective_gate_timeout_sec(charter) == 12.5

    # The charter-carried value is part of the locked contract and wins
    # over the environment.
    timed = tmp_path / "timed"
    _init_loop(timed, gate_timeout_sec=7)
    timed_charter = load_charter(LoopPaths(root=timed))
    assert timed_charter.gate_timeout_sec == 7
    assert effective_gate_timeout_sec(timed_charter) == 7.0

    # TimeoutExpired carries partial output as bytes or None even for
    # text-mode runs; the decoder tolerates all three shapes.
    assert decoded_stream(b"partial \xff bytes") == "partial � bytes"
    assert decoded_stream("already text") == "already text"
    assert decoded_stream(None) == ""


def _history_events(root: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (root / HISTORY_FILENAME).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@covers("M10-002")
def test_audit_ingest_same_findings_file_twice_is_idempotent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path, auditor="codex exec")
    _write_tracker(tmp_path, ["| A-01 | first | check | done | |"])
    findings = tmp_path / "findings.json"
    findings.write_text(
        json.dumps(
            [
                {
                    "title": "boundary math off by one",
                    "verdict": "confirmed",
                    "evidence": "pytest -k boundary fails",
                },
                {
                    "title": "alleged race",
                    "verdict": "refuted",
                    "evidence": "single-threaded by construction",
                },
            ]
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(tmp_path)]) == 0
    )
    first = _last_json(capsys)
    assert "already_ingested" not in first
    assert first["rounds_remaining"] == 2

    # The round header now carries the findings digest (provenance + the
    # idempotency key); legacy plain '## Round N' headers still parse.
    audit_log = (tmp_path / AUDIT_FILENAME).read_text(encoding="utf-8")
    assert "## Round 1 — findings sha256:" in audit_log

    # Re-running the exact same ingest is a verified no-op, not a new round.
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(tmp_path)]) == 0
    )
    second = _last_json(capsys)
    assert second["already_ingested"] is True
    assert second["round"] == 1
    assert second["rounds_remaining"] == 2

    paths = LoopPaths(root=tmp_path)
    rows = load_requirements(paths)
    assert [row.requirement_id for row in rows if row.wave == "R1"] == ["R1-01"]
    assert not [row for row in rows if row.wave == "R2"]
    assert [item.number for item in load_audit_rounds(paths)] == [1]
    assert goalloop_main(["audit", "status", "--root", str(tmp_path)]) == 0
    assert [item["round"] for item in _last_json(capsys)["rounds"]] == [1]
    events = _history_events(tmp_path)
    assert sum(1 for event in events if event["event"] == "audit_ingest") == 1


@covers("M10-002")
def test_audit_ingest_resumes_after_crash_between_tracker_and_audit_writes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path, auditor="codex exec")
    _write_tracker(tmp_path, ["| A-01 | first | check | done | |"])
    findings = tmp_path / "findings.json"
    findings.write_text(
        json.dumps(
            [
                {
                    "title": "boundary bug",
                    "verdict": "confirmed",
                    "evidence": "pytest -k boundary",
                    "severity": "minor",
                }
            ]
        ),
        encoding="utf-8",
    )
    # Simulate the torn state: the tracker wave landed, the audit-log round
    # and the history event did not (a crash between the appends).
    with (tmp_path / TRACKER_FILENAME).open("a", encoding="utf-8") as handle:
        handle.write(
            "\n## Wave R1 — audit round 1 findings\n\n"
            "| ID | Requirement | Verify | Status | Notes |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| R1-01 | boundary bug | pytest -k boundary | todo "
            "| audit round 1 (minor) |\n"
        )
    capsys.readouterr()
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(tmp_path)]) == 0
    )
    payload = _last_json(capsys)
    assert payload["resumed"] is True
    assert payload["round"] == 1

    paths = LoopPaths(root=tmp_path)
    rows = load_requirements(paths)  # duplicate IDs would raise here
    assert [row.requirement_id for row in rows if row.wave == "R1"] == ["R1-01"]
    rounds = load_audit_rounds(paths)
    assert [item.number for item in rounds] == [1]
    assert rounds[0].confirmed_ids == ["R1-01"]
    assert rounds[0].confirmed_severities == ["minor"]
    events = _history_events(tmp_path)
    assert any(
        event["event"] == "audit_ingest" and event["round"] == 1 for event in events
    )
    # The loop is functional again: the same file re-ingested is now a no-op.
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(tmp_path)]) == 0
    )
    assert _last_json(capsys)["already_ingested"] is True


@covers("M10-002")
def test_refuted_only_reingest_does_not_advance_convergence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path, auditor="codex exec")
    _write_tracker(tmp_path, ["| A-01 | first | check | done | |"])
    round_one = tmp_path / "round1.json"
    round_one.write_text(
        json.dumps(
            [{"title": "real bug", "verdict": "confirmed", "evidence": "repro"}]
        ),
        encoding="utf-8",
    )
    refuted_only = tmp_path / "round2.json"
    refuted_only.write_text(
        json.dumps(
            [
                {
                    "title": "false alarm",
                    "verdict": "refuted",
                    "evidence": "cannot reproduce",
                }
            ]
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    assert (
        goalloop_main(["audit", "ingest", str(round_one), "--root", str(tmp_path)]) == 0
    )
    assert _last_json(capsys)["converged"] is False
    assert (
        goalloop_main(["audit", "ingest", str(refuted_only), "--root", str(tmp_path)])
        == 0
    )
    payload = _last_json(capsys)
    assert payload["round"] == 2
    assert payload["converged"] is True

    # Re-running the refuted-only file must NOT mint a fresh converging round
    # (fabricating convergence and burning budget): it is still round 2.
    assert (
        goalloop_main(["audit", "ingest", str(refuted_only), "--root", str(tmp_path)])
        == 0
    )
    payload = _last_json(capsys)
    assert payload["already_ingested"] is True
    assert payload["round"] == 2
    assert payload["rounds_remaining"] == 1
    assert len(load_audit_rounds(LoopPaths(root=tmp_path))) == 2

    # And re-ingesting round 1's file is an error, never a new round.
    assert (
        goalloop_main(["audit", "ingest", str(round_one), "--root", str(tmp_path)]) == 2
    )
    assert "already ingested as round 1" in capsys.readouterr().err


@covers("M10-002")
def test_concurrent_audit_ingest_serializes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path, auditor="codex exec")
    _write_tracker(tmp_path, ["| A-01 | first | check | done | |"])
    findings = tmp_path / "findings.json"
    findings.write_text(
        json.dumps(
            [{"title": "racy bug", "verdict": "confirmed", "evidence": "repro"}]
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    barrier = threading.Barrier(2)
    codes: list[int] = []

    def ingest() -> None:
        barrier.wait()
        codes.append(
            goalloop_main(["audit", "ingest", str(findings), "--root", str(tmp_path)])
        )

    threads = [threading.Thread(target=ingest) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    capsys.readouterr()  # interleaved stdout; the state files are the oracle
    assert sorted(codes) == [0, 0]
    tracker = (tmp_path / TRACKER_FILENAME).read_text(encoding="utf-8")
    assert tracker.count("## Wave R1") == 1
    rows = load_requirements(LoopPaths(root=tmp_path))  # duplicates would raise
    assert [row.requirement_id for row in rows if row.wave == "R1"] == ["R1-01"]
    assert [item.number for item in load_audit_rounds(LoopPaths(root=tmp_path))] == [1]
    events = _history_events(tmp_path)
    assert sum(1 for event in events if event["event"] == "audit_ingest") == 1


@covers("M10-002")
def test_repair_reconstructs_missing_audit_round(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path, auditor="codex exec")
    _write_tracker(tmp_path, ["| A-01 | first | check | done | |"])
    findings = tmp_path / "findings.json"
    findings.write_text(
        json.dumps(
            [
                {
                    "title": "boundary bug",
                    "verdict": "confirmed",
                    "evidence": "pytest -k boundary",
                    "severity": "major",
                }
            ]
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(tmp_path)]) == 0
    )
    # Simulate a crash that lost the audit log and the history event.
    (tmp_path / AUDIT_FILENAME).unlink()
    history_path = tmp_path / HISTORY_FILENAME
    history_path.write_text(
        "".join(
            line + "\n"
            for line in history_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and json.loads(line)["event"] != "audit_ingest"
        ),
        encoding="utf-8",
    )
    capsys.readouterr()

    # Dry-run: diagnosis only, nothing changes.
    assert goalloop_main(["repair", "--root", str(tmp_path)]) == 0
    payload = _last_json(capsys)
    assert payload["applied"] is False
    kinds = {issue["kind"] for issue in payload["issues"]}
    assert "missing_audit_round" in kinds
    assert "missing_history_event" in kinds
    assert not (tmp_path / AUDIT_FILENAME).exists()

    # Apply: the round is rebuilt from the tracker wave (severity included).
    assert goalloop_main(["repair", "--apply", "--root", str(tmp_path)]) == 0
    payload = _last_json(capsys)
    assert payload["applied"] is True
    assert payload["unrepairable"] == 0
    rounds = load_audit_rounds(LoopPaths(root=tmp_path))
    assert [item.number for item in rounds] == [1]
    assert rounds[0].confirmed_ids == ["R1-01"]
    assert rounds[0].confirmed_severities == ["major"]
    repaired = [
        event for event in _history_events(tmp_path) if event["event"] == "audit_ingest"
    ]
    assert repaired[-1]["round"] == 1
    assert repaired[-1]["repaired"] is True

    # A clean loop diagnoses clean.
    assert goalloop_main(["repair", "--root", str(tmp_path)]) == 0
    assert _last_json(capsys)["issues"] == []


@covers("M10-002")
def test_duplicate_audit_rounds_are_rejected_and_repair_merges(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path, auditor="codex exec")
    _write_tracker(tmp_path, ["| A-01 | first | check | done | |"])
    findings = tmp_path / "findings.json"
    findings.write_text(
        json.dumps([{"title": "bug", "verdict": "confirmed", "evidence": "repro"}]),
        encoding="utf-8",
    )
    capsys.readouterr()
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(tmp_path)]) == 0
    )
    with (tmp_path / AUDIT_FILENAME).open("a", encoding="utf-8") as handle:
        handle.write("\n## Round 1\n\n- REFUTED stray duplicate: manual paste\n")
    capsys.readouterr()

    # A duplicate round would double-count convergence: hard error, not silence.
    assert goalloop_main(["audit", "status", "--root", str(tmp_path)]) == 2
    assert "duplicate round sections" in capsys.readouterr().err

    assert goalloop_main(["repair", "--apply", "--root", str(tmp_path)]) == 0
    capsys.readouterr()
    rounds = load_audit_rounds(LoopPaths(root=tmp_path))
    assert [item.number for item in rounds] == [1]
    assert rounds[0].confirmed_ids == ["R1-01"]
    assert rounds[0].refuted_titles == ["stray duplicate"]


@covers("M10-002")
def test_repair_reports_duplicate_wave_sections_as_manual(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path, auditor="codex exec")
    _write_tracker(tmp_path, ["| A-01 | first | check | done | |"])
    findings = tmp_path / "findings.json"
    findings.write_text(
        json.dumps([{"title": "bug", "verdict": "confirmed", "evidence": "repro"}]),
        encoding="utf-8",
    )
    capsys.readouterr()
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(tmp_path)]) == 0
    )
    # A hand-pasted second '## Wave R1' section (distinct IDs, so the tracker
    # still parses) cannot be merged mechanically.
    with (tmp_path / TRACKER_FILENAME).open("a", encoding="utf-8") as handle:
        handle.write(
            "\n## Wave R1 — pasted twice\n\n"
            "| ID | Requirement | Verify | Status | Notes |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| R1-02 | stray | check | todo | audit round 1 |\n"
        )
    capsys.readouterr()
    assert goalloop_main(["repair", "--apply", "--root", str(tmp_path)]) == 1
    payload = _last_json(capsys)
    assert payload["ok"] is False
    assert payload["applied"] is False
    issues = payload["issues"]
    assert [issue["kind"] for issue in issues] == ["duplicate_wave_sections"]
    assert issues[0]["repairable"] is False
    assert "merge the rows" in issues[0]["manual_fix"]


@covers("M10-001")
def test_history_events_carry_ts_and_actor(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOALLOOP_ACTOR", "probe")
    _init_loop(tmp_path)
    _write_tracker(tmp_path, ["| A-01 | first | check | done | |"])
    capsys.readouterr()
    assert goalloop_main(["lock", "--root", str(tmp_path)]) == 0
    assert goalloop_main(["gate", "--root", str(tmp_path)]) == 0
    assert goalloop_main(["goal", "--root", str(tmp_path)]) == 0
    capsys.readouterr()
    events = _history_events(tmp_path)
    assert [event["event"] for event in events] == ["init", "lock", "gate", "goal"]
    for event in events:
        stamp = datetime.fromisoformat(event["ts"])
        assert stamp.tzinfo is not None
        assert stamp.utcoffset() == timedelta(0)
        assert event["actor"] == "probe"
    assert events[2]["exit_code"] == 0
    assert events[3]["reason"] == "goal met"


@covers("M10-001")
def test_goal_early_exits_are_recorded_in_history(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path)
    capsys.readouterr()
    # Pending requirements: recorded, not just printed.
    assert goalloop_main(["goal", "--root", str(tmp_path)]) == 3
    assert _last_json(capsys)["reason"] == "requirements pending"
    events = _history_events(tmp_path)
    assert events[-1]["event"] == "goal"
    assert events[-1]["ok"] is False
    assert events[-1]["reason"] == "requirements pending"
    assert events[-1]["pending"] == 1

    # A drifted contract is recorded too.
    charter_path = tmp_path / "goalloop.charter.md"
    charter_path.write_text(
        charter_path.read_text(encoding="utf-8").replace("- 'true'", "- 'echo drift'"),
        encoding="utf-8",
    )
    assert goalloop_main(["goal", "--root", str(tmp_path)]) == 3
    assert _last_json(capsys)["reason"] == "contract drifted"
    events = _history_events(tmp_path)
    assert events[-1]["event"] == "goal"
    assert events[-1]["reason"] == "contract drifted"

    # And so is an unconverged audit.
    audit_root = tmp_path / "audited"
    _init_loop(audit_root, auditor="codex exec")
    _write_tracker(audit_root, ["| A-01 | first | check | done | |"])
    capsys.readouterr()
    assert goalloop_main(["goal", "--root", str(audit_root)]) == 3
    events = _history_events(audit_root)
    assert events[-1]["event"] == "goal"
    assert events[-1]["reason"] == "audit not converged"
    assert events[-1]["rounds"] == 0


@covers("M10-001")
def test_goal_blocks_on_an_empty_tracker(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Vacuous-pass floor: a tracker emptied of all rows must never read as
    # "goal met" (zero rows -> zero pending -> exit 0 would let a deleted
    # tracker pass any loop).
    _init_loop(tmp_path)
    (tmp_path / TRACKER_FILENAME).write_text(
        "# demo — requirements tracker\n\nAll rows were removed by hand.\n",
        encoding="utf-8",
    )
    capsys.readouterr()
    assert goalloop_main(["goal", "--root", str(tmp_path)]) == 3
    payload = _last_json(capsys)
    assert payload["ok"] is False
    assert payload["reason"] == "tracker has no requirements"
    assert "at least one tracker row" in payload["next"]
    events = _history_events(tmp_path)
    assert events[-1]["event"] == "goal"
    assert events[-1]["reason"] == "tracker has no requirements"

    # status still works, truthfully reporting 0/0.
    assert goalloop_main(["status", "--root", str(tmp_path)]) == 0
    status = _last_json(capsys)
    assert status["done"] == 0
    assert status["total"] == 0


@covers("M10-001")
def test_goal_exit_codes_separate_blocks_from_gate_failures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Gate failures propagate the gate's exit code verbatim (here 1);
    # structural blocks use EXIT_GOAL_BLOCKED=3. The JSON reason field is
    # the authoritative discriminator in either case.
    _init_loop(tmp_path, gates=("exit 1",))
    _write_tracker(tmp_path, ["| A-01 | first | check | done | |"])
    capsys.readouterr()
    assert goalloop_main(["goal", "--root", str(tmp_path)]) == 1
    assert _last_json(capsys)["reason"] == "gate failed"

    _write_tracker(tmp_path, ["| A-01 | first | check | todo | |"])
    assert goalloop_main(["goal", "--root", str(tmp_path)]) == 3
    assert _last_json(capsys)["reason"] == "requirements pending"


@covers("M10-004")
def test_corrupt_history_lines_quarantine_instead_of_bricking(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path)
    _write_tracker(tmp_path, ["| A-01 | first | check | done | |"])
    capsys.readouterr()

    # A fully-valid history reports an empty quarantine.
    assert goalloop_main(["status", "--root", str(tmp_path)]) == 0
    assert _last_json(capsys)["contract"]["history_quarantined"] == []

    # One garbage line and one valid-JSON-non-dict line (int 5): both are
    # quarantined by 1-indexed line number instead of bricking every command
    # that reads contract state.
    with (tmp_path / HISTORY_FILENAME).open("a", encoding="utf-8") as handle:
        handle.write("not json {\n5\n")
    assert goalloop_main(["status", "--root", str(tmp_path)]) == 0
    contract = _last_json(capsys)["contract"]
    assert contract["history_quarantined"] == [2, 3]
    assert contract["locked"] is True  # the init event survived
    assert contract["drifted"] is False

    # The loop stays drivable: lock works, and goal passes with the
    # quarantine count recorded in the verdict payload.
    assert goalloop_main(["lock", "--root", str(tmp_path)]) == 0
    capsys.readouterr()
    assert goalloop_main(["goal", "--root", str(tmp_path)]) == 0
    payload = _last_json(capsys)
    assert payload["reason"] == "goal met"
    assert payload["history_quarantined"] == 2


@covers("M10-002")
def test_audit_log_rejects_noncontiguous_or_duplicate_rounds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_loop(tmp_path, auditor="codex exec")
    _write_tracker(tmp_path, ["| A-01 | first | check | done | |"])
    findings = tmp_path / "findings.json"
    findings.write_text(
        json.dumps([{"title": "bug", "verdict": "confirmed", "evidence": "repro"}]),
        encoding="utf-8",
    )
    capsys.readouterr()
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(tmp_path)]) == 0
    )
    audit_path = tmp_path / AUDIT_FILENAME
    legitimate_log = audit_path.read_text(encoding="utf-8")
    capsys.readouterr()

    # The forgery: an empty out-of-sequence section. Convergence reads only
    # the last round, so before this check "## Round 99" converged ANY
    # policy; now every reader hard-errors instead.
    with audit_path.open("a", encoding="utf-8") as handle:
        handle.write("\n## Round 99\n")
    assert goalloop_main(["audit", "status", "--root", str(tmp_path)]) == 2
    assert "must be contiguous" in capsys.readouterr().err
    assert goalloop_main(["goal", "--root", str(tmp_path)]) == 2
    assert "must be contiguous" in capsys.readouterr().err
    empty = tmp_path / "empty.json"
    empty.write_text("[]", encoding="utf-8")
    assert goalloop_main(["audit", "ingest", str(empty), "--root", str(tmp_path)]) == 2
    assert "must be contiguous" in capsys.readouterr().err

    # A hand-pasted duplicate "## Round 1" is rejected too (duplicate check).
    audit_path.write_text(legitimate_log + "\n## Round 1\n", encoding="utf-8")
    assert goalloop_main(["audit", "status", "--root", str(tmp_path)]) == 2
    assert "duplicate round sections" in capsys.readouterr().err

    # A normal two-round log still parses and converges.
    clean_root = tmp_path / "clean"
    _init_loop(clean_root, auditor="codex exec")
    _write_tracker(clean_root, ["| A-01 | first | check | done | |"])
    capsys.readouterr()
    assert (
        goalloop_main(["audit", "ingest", str(findings), "--root", str(clean_root)])
        == 0
    )
    capsys.readouterr()
    _write_tracker(
        clean_root,
        [
            "| A-01 | first | check | done | |",
            "| R1-01 | bug | repro | done | audit round 1 |",
        ],
    )
    assert (
        goalloop_main(["audit", "ingest", str(empty), "--root", str(clean_root)]) == 0
    )
    assert _last_json(capsys)["converged"] is True
    assert goalloop_main(["goal", "--root", str(clean_root)]) == 0
    assert _last_json(capsys)["reason"] == "goal met"
