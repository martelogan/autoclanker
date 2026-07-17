"""Host-neutral goal-loop CLI: deterministic convergence for agent loops.

Every command is non-interactive and prints JSON to stdout (except `handoff`
and `audit prompt`, whose text output IS the artifact). Exit codes: 0 success,
1 assert not met or gate failure (gate exit codes propagate verbatim),
2 validation error, 3 `goal` blocked by loop state before any gate ran
(contract drift, a drifted pinned file, an empty tracker, pending rows, an
unconverged audit). A
timed-out gate reports 124 (the coreutils timeout convention): a killed gate
has no exit code of its own, the single exception to verbatim propagation.
Because gates may themselves exit 2 or 3, the exit code is a best-effort
classification — the JSON payload is authoritative: validation errors emit
{"ok": false, "error": ...} on stderr; structural blocks emit {"ok": false,
"reason": ...} on stdout with a reason other than "gate failed"; gate
failures emit reason "gate failed" with a `results` array.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final, cast

from goalloop.model import (
    AUDIT_PROMPT_TEMPLATE,
    COUNTERSIGN_PROMPT_TEMPLATE,
    DEFAULT_FINDING_SEVERITY,
    FINDING_SEVERITIES,
    GATE_TIMEOUT_EXIT_CODE,
    HANDOFF_PROTOCOL,
    WAVE_HEADER_RE,
    AuditRound,
    Charter,
    LoopPaths,
    Requirement,
    append_history,
    atomic_write_text,
    audit_converged,
    audit_findings_digest,
    audit_round_header,
    audit_round_section,
    charter_template,
    contract_digest,
    countersign_pending,
    decoded_stream,
    effective_gate_timeout_sec,
    findings_digest_matches,
    last_audit_round_section,
    load_audit_rounds,
    load_charter,
    load_history_events,
    load_requirements,
    locked_contract_digest,
    locked_digest_from_events,
    loop_lock,
    parse_audit_rounds,
    pin_drift,
    rebuild_audit_log,
    round_satisfies_policy,
    tracker_template,
    waves_summary,
    write_charter_pins,
)

_R_WAVE_RE: Final = re.compile(r"^R(\d+)$")
# A confirmed title beginning with a lowercase-exact severity parenthetical —
# precisely the token set the audit-log parser can misconsume as the severity
# when no structured field was written. Rejected at ingest (fail-closed): the
# log-line format itself is pinned byte-exact and never changes.
_SEVERITY_TITLE_RE: Final = re.compile(r"^\((critical|major|minor)\)")

EXIT_VALIDATION_ERROR = 2
# `goal` blocked by loop state BEFORE any gate ran (contract drift, empty
# tracker, pending rows, unconverged audit): mirrors the repo-wide
# "3 = session/state" convention. Gate failures keep propagating the gate's
# own exit code verbatim, so a gate exiting 3 collides with this — the JSON
# `reason` field is the authoritative discriminator, never the exit code.
EXIT_GOAL_BLOCKED = 3


def _paths(args: argparse.Namespace) -> LoopPaths:
    return LoopPaths(root=Path(str(args.root)).resolve())


def _emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))


def run_init(args: argparse.Namespace) -> int:
    paths = _paths(args)
    if paths.charter.exists() or paths.tracker.exists():
        raise ValueError(
            f"A goal loop already exists at {paths.root}; refusing to overwrite."
        )
    gate_timeout_sec = cast("int | None", args.gate_timeout_sec)
    if gate_timeout_sec is not None and gate_timeout_sec <= 0:
        raise ValueError("--gate-timeout-sec must be a positive integer (seconds).")
    max_audit_rounds = cast("int | None", args.max_audit_rounds)
    audit_convergence = cast("str | None", args.audit_convergence)
    audit_countersign = cast("bool | None", args.audit_countersign)
    if args.auditor is None:
        orphaned = [
            flag
            for flag, value in (
                ("--max-audit-rounds", max_audit_rounds),
                ("--audit-convergence", audit_convergence),
                ("--audit-countersign", audit_countersign),
            )
            if value is not None
        ]
        if orphaned:
            # The charter's audit block exists only when an auditor is
            # configured; silently dropping these flags would leave the
            # audit vacuously converged — a weaker definition of done than
            # the operator asked for. Recorded, never silent: refuse.
            raise ValueError(
                f"{' and '.join(orphaned)} require --auditor: without one "
                "there is no audit block to carry them, and the audit would "
                "be vacuously converged. Add --auditor or drop the flag(s)."
            )
    gates = list(args.gate) if args.gate else ["true"]
    paths.root.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        paths.charter,
        charter_template(
            args.name,
            gates,
            args.auditor,
            max_audit_rounds if max_audit_rounds is not None else 10,
            audit_convergence=(
                audit_convergence if audit_convergence is not None else "zero"
            ),
            gate_timeout_sec=gate_timeout_sec,
            audit_countersign=bool(audit_countersign),
        ),
    )
    atomic_write_text(paths.tracker, tracker_template(args.name))
    digest = contract_digest(load_charter(paths))
    append_history(
        paths,
        {
            "event": "init",
            "name": args.name,
            "gates": gates,
            "contract_digest": digest,
        },
    )
    _emit(
        {
            "ok": True,
            "charter": str(paths.charter),
            "tracker": str(paths.tracker),
            "contract_digest": digest,
            "next": "Edit the charter and tracker, re-lock the contract with "
            "goalloop lock, then drive the loop with goalloop handoff / "
            "status / goal.",
        }
    )
    return 0


def _contract_state(charter: Charter, paths: LoopPaths) -> dict[str, Any]:
    digest = contract_digest(charter)
    events, quarantined = load_history_events(paths)
    locked = locked_digest_from_events(events)
    return {
        "digest": digest,
        "locked_digest": locked,
        "locked": locked is not None,
        "drifted": locked is not None and locked != digest,
        # Corrupt history lines: recorded in every status/gate/goal payload,
        # never fatal — the tracker, not history, is the execution source of
        # truth, so a damaged history must not brick the loop.
        "history_quarantined": [entry["line"] for entry in quarantined],
        # Pin state is reported everywhere but blocks only `goal` — the same
        # reported-not-blocking treatment `gate` gives contract drift.
        "pins": {
            "declared": len(charter.pins),
            "drifted": [entry["path"] for entry in pin_drift(charter, paths)],
        },
    }


def _hashed_pins(paths: LoopPaths, pin_files: list[str]) -> dict[str, str]:
    """Hash `--pin-files` arguments into a {root-relative path: sha256} map.

    Paths resolve against the loop root and must stay inside it: absolute
    paths, escapes (`..` or symlinks out of the root), and missing files are
    validation errors naming the offending path — a pin the loop root does
    not contain could never be checked at goal time.
    """
    root = paths.root.resolve()
    pins: dict[str, str] = {}
    for raw in pin_files:
        if Path(raw).is_absolute():
            raise ValueError(
                f"Pin path {raw!r} must be loop-root-relative, not absolute."
            )
        resolved = (root / raw).resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"Pin path {raw!r} escapes the loop root {root}.")
        if not resolved.is_file():
            raise ValueError(
                f"Pin path {raw!r} does not exist under the loop root "
                "(or is not a regular file)."
            )
        relative = resolved.relative_to(root).as_posix()
        pins[relative] = hashlib.sha256(resolved.read_bytes()).hexdigest()
    return pins


def run_lock(args: argparse.Namespace) -> int:
    paths = _paths(args)
    pin_files = cast("list[str] | None", args.pin_files)
    clear_pins = bool(args.clear_pins)
    if pin_files is not None or clear_pins:
        pins = _hashed_pins(paths, pin_files) if pin_files is not None else None
        load_charter(paths)  # never rewrite a charter that does not parse
        # Rewriting the charter and recording the lock is one transaction
        # under the loop lock; the lock event carries the pins as provenance
        # (locked_contract_digest still reads only event/contract_digest).
        with loop_lock(paths):
            write_charter_pins(paths, pins)
            digest = contract_digest(load_charter(paths))
            previous = locked_contract_digest(paths)
            append_history(
                paths,
                {"event": "lock", "contract_digest": digest, "pins": pins or {}},
                lock=False,
            )
        _emit(
            {
                "ok": True,
                "contract_digest": digest,
                "previous": previous,
                "changed": previous != digest,
                "pins": pins or {},
            }
        )
        return 0
    digest = contract_digest(load_charter(paths))
    previous = locked_contract_digest(paths)
    append_history(paths, {"event": "lock", "contract_digest": digest})
    _emit(
        {
            "ok": True,
            "contract_digest": digest,
            "previous": previous,
            "changed": previous != digest,
        }
    )
    return 0


def _status_payload(
    charter: Charter,
    rows: list[Requirement],
    paths: LoopPaths,
) -> dict[str, Any]:
    rounds = load_audit_rounds(paths)
    return {
        "name": charter.name,
        "waves": waves_summary(rows),
        "done": sum(1 for row in rows if row.finished),
        "total": len(rows),
        "gates": list(charter.gates),
        "contract": _contract_state(charter, paths),
        "audit": {
            "enabled": charter.audit_enabled,
            "rounds": len(rounds),
            "max_rounds": charter.max_audit_rounds,
            "convergence": charter.audit_convergence,
            "countersign_required": charter.audit_countersign,
            "converged": audit_converged(charter, rounds),
        },
    }


def run_status(args: argparse.Namespace) -> int:
    paths = _paths(args)
    _emit(_status_payload(load_charter(paths), load_requirements(paths), paths))
    return 0


def run_assert(args: argparse.Namespace) -> int:
    paths = _paths(args)
    rows = load_requirements(paths)
    selectors = set(cast(list[str], args.selectors))
    known = {row.requirement_id for row in rows} | {row.wave for row in rows}
    unknown = sorted(selectors - known)
    failing = [
        row
        for row in rows
        if (row.requirement_id in selectors or row.wave in selectors)
        and not row.finished
    ]
    _emit(
        {
            "ok": not failing and not unknown,
            "not_done": [
                {"id": row.requirement_id, "status": row.status} for row in failing
            ],
            "unknown": unknown,
        }
    )
    return 1 if failing or unknown else 0


def _run_gates(charter: Charter, paths: LoopPaths) -> tuple[int, list[dict[str, Any]]]:
    results: list[dict[str, Any]] = []
    timeout_sec = effective_gate_timeout_sec(charter)
    for gate in charter.gates:
        try:
            completed = subprocess.run(
                gate,
                shell=True,
                cwd=paths.root,
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired as exc:
            # A killed gate has no exit code of its own; 124 (the coreutils
            # timeout convention) is the single exception to verbatim
            # gate exit-code propagation.
            results.append(
                {
                    "gate": gate,
                    "exit_code": GATE_TIMEOUT_EXIT_CODE,
                    "timed_out": True,
                    "output_tail": (
                        decoded_stream(exc.stdout) + decoded_stream(exc.stderr)
                    )[-2000:],
                }
            )
            return GATE_TIMEOUT_EXIT_CODE, results
        results.append(
            {
                "gate": gate,
                "exit_code": completed.returncode,
                "output_tail": (completed.stdout + completed.stderr)[-2000:],
            }
        )
        if completed.returncode != 0:
            return completed.returncode, results
    return 0, results


def run_gate(args: argparse.Namespace) -> int:
    paths = _paths(args)
    charter = load_charter(paths)
    exit_code, results = _run_gates(charter, paths)
    append_history(
        paths, {"event": "gate", "ok": exit_code == 0, "exit_code": exit_code}
    )
    _emit(
        {
            "ok": exit_code == 0,
            "results": results,
            "contract": _contract_state(charter, paths),
        }
    )
    return exit_code


def run_goal(args: argparse.Namespace) -> int:
    paths = _paths(args)
    charter = load_charter(paths)
    contract = _contract_state(charter, paths)
    digest = cast(str, contract["digest"])
    # Every exit path is recorded in history BEFORE printing, so a crash
    # after the verdict is emitted can never lose the record.
    if contract["drifted"]:
        append_history(
            paths,
            {
                "event": "goal",
                "ok": False,
                "reason": "contract drifted",
                "contract_digest": digest,
            },
        )
        _emit(
            {
                "ok": False,
                "reason": "contract drifted",
                "contract": contract,
                "next": "The charter's name/gates/audit policy changed after the "
                "last lock. Re-lock intentionally with goalloop lock.",
            }
        )
        return EXIT_GOAL_BLOCKED
    drifted_pins = pin_drift(charter, paths)
    if drifted_pins:
        # The named-drift failure mode of referent pinning: a pinned file's
        # bytes moved after the lock (e.g. a gutted gate script), which the
        # command-string digest alone cannot see.
        append_history(
            paths,
            {
                "event": "goal",
                "ok": False,
                "reason": "pinned file drifted",
                "pins": [entry["path"] for entry in drifted_pins],
                "contract_digest": digest,
            },
        )
        _emit(
            {
                "ok": False,
                "reason": "pinned file drifted",
                "pins": drifted_pins,
                "next": "A pinned file changed after lock. If intentional, "
                "re-lock with goalloop lock --pin-files ...; otherwise "
                "restore the file's original bytes.",
            }
        )
        return EXIT_GOAL_BLOCKED
    rows = load_requirements(paths)
    if not rows:
        # Vacuous-pass floor: a tracker emptied of all rows must never read
        # as "goal met" (zero rows -> zero pending -> exit 0). The tracker
        # cannot join the contract digest (audit ingest legitimately appends
        # R-waves post-lock), so this is a structural block, not drift.
        append_history(
            paths,
            {
                "event": "goal",
                "ok": False,
                "reason": "tracker has no requirements",
                "contract_digest": digest,
            },
        )
        _emit(
            {
                "ok": False,
                "reason": "tracker has no requirements",
                "next": "A goal loop needs at least one tracker row; restore "
                "the tracker or re-enumerate requirements.",
            }
        )
        return EXIT_GOAL_BLOCKED
    pending = [row.requirement_id for row in rows if not row.finished]
    rounds = load_audit_rounds(paths)
    converged = audit_converged(charter, rounds)
    if pending:
        append_history(
            paths,
            {
                "event": "goal",
                "ok": False,
                "reason": "requirements pending",
                "pending": len(pending),
                "contract_digest": digest,
            },
        )
        _emit({"ok": False, "reason": "requirements pending", "pending": pending})
        return EXIT_GOAL_BLOCKED
    if charter.audit_enabled and not converged:
        event: dict[str, Any] = {
            "event": "goal",
            "ok": False,
            "reason": "audit not converged",
            "rounds": len(rounds),
            "contract_digest": digest,
        }
        unconverged_payload: dict[str, Any] = {
            "ok": False,
            "reason": "audit not converged",
            "audit_rounds": len(rounds),
        }
        if countersign_pending(charter, rounds):
            # The only remaining blocker is the auditor's countersign: the
            # last round would converge under the policy but is unsigned.
            event["countersign_pending"] = True
            unconverged_payload["countersign_pending"] = True
        append_history(paths, event)
        _emit(unconverged_payload)
        return EXIT_GOAL_BLOCKED
    exit_code, results = _run_gates(charter, paths)
    reason = "goal met" if exit_code == 0 else "gate failed"
    append_history(
        paths,
        {
            "event": "goal",
            "ok": exit_code == 0,
            "reason": reason,
            "pending": 0,
            "rounds": len(rounds),
            "contract_digest": digest,
        },
    )
    payload: dict[str, Any] = {
        "ok": exit_code == 0,
        "reason": reason,
        "results": results,
    }
    quarantined = cast("list[int]", contract["history_quarantined"])
    if quarantined:
        # Recorded, never silent: the verdict stands (history is not the
        # execution source of truth), but the damage is visible in it.
        payload["history_quarantined"] = len(quarantined)
    _emit(payload)
    return exit_code


def run_handoff(args: argparse.Namespace) -> int:
    paths = _paths(args)
    charter = load_charter(paths)
    rows = load_requirements(paths)
    status = _status_payload(charter, rows, paths)
    if args.json:
        _emit({"protocol": HANDOFF_PROTOCOL, "status": status})
        return 0
    pending_lines = [
        f"  {item['id']} [{item['status']}] {item['requirement']}"
        for wave in cast(list[dict[str, Any]], status["waves"])
        for item in cast(list[dict[str, Any]], wave["pending"])
    ]
    pending_text = "\n".join(pending_lines) if pending_lines else "  (none)"
    print(
        f"{HANDOFF_PROTOCOL}\n"
        f"Loop: {charter.name} — {status['done']}/{status['total']} done. "
        f"Tracker: {paths.tracker}\n"
        f"Charter gates: {', '.join(charter.gates)}\n"
        f"Pending rows:\n{pending_text}\n\n"
        f"Charter body follows.\n{charter.body}"
    )
    return 0


def _require_countersign_enabled(charter: Charter) -> None:
    if not charter.audit_countersign:
        raise ValueError(
            "countersign is not enabled in the audit policy; set "
            "audit.countersign: true in the charter (and re-lock) to require "
            "countersigned convergence."
        )


def _countersignable_round(charter: Charter, rounds: list[AuditRound]) -> AuditRound:
    """The round awaiting a countersign, or a named validation error.

    Only a would-converge round can be countersigned: the last round must
    satisfy the convergence policy and not already carry a verdict.
    """
    if not rounds:
        raise ValueError(
            "No audit rounds to countersign; run the audit "
            "(goalloop audit prompt / goalloop audit ingest) first."
        )
    last = rounds[-1]
    if not round_satisfies_policy(charter, last):
        raise ValueError(
            f"Round {last.number} does not satisfy the "
            f"{charter.audit_convergence!r} convergence policy; only a "
            "would-converge round can be countersigned. Fix the confirmed "
            "findings and run the next round."
        )
    if last.countersigned or last.contested:
        state = "countersigned" if last.countersigned else "contested"
        raise ValueError(
            f"Round {last.number} is already {state}; each round accepts "
            "exactly one countersign verdict."
        )
    return last


def run_audit_prompt(args: argparse.Namespace) -> int:
    paths = _paths(args)
    charter = load_charter(paths)
    if not charter.audit_enabled:
        raise ValueError("No auditor configured in the charter's audit block.")
    if bool(args.countersign):
        _require_countersign_enabled(charter)
        last = _countersignable_round(charter, load_audit_rounds(paths))
        print(
            COUNTERSIGN_PROMPT_TEMPLATE.format(
                name=charter.name,
                round=last.number,
                round_section=last_audit_round_section(
                    paths.audit.read_text(encoding="utf-8")
                ),
            )
        )
        return 0
    refutations = (
        paths.audit.read_text(encoding="utf-8")
        if paths.audit.exists()
        else "(none yet)"
    )
    prompt = AUDIT_PROMPT_TEMPLATE.format(
        name=charter.name,
        charter=paths.charter.read_text(encoding="utf-8"),
        tracker=paths.tracker.read_text(encoding="utf-8"),
        refutations=refutations,
    )
    if charter.audit_notes is not None:
        # Charter-carried operator guidance (scope carve-outs, tooling
        # constraints of the auditor's platform); part of the locked policy.
        prompt += f"\n--- OPERATOR NOTES ---\n{charter.audit_notes}\n"
    print(prompt)
    return 0


def _parse_triaged_findings(
    findings_path: Path,
) -> tuple[list[dict[str, str | None]], list[dict[str, str | None]]]:
    raw = json.loads(findings_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Triaged findings must be a JSON array.")
    confirmed: list[dict[str, str | None]] = []
    refuted: list[dict[str, str | None]] = []
    for item in cast(list[object], raw):
        if not isinstance(item, dict):
            raise ValueError("Each triaged finding must be an object.")
        finding = cast(dict[str, Any], item)
        verdict = str(finding.get("verdict", ""))
        title = str(finding.get("title", "")).strip()
        evidence = str(finding.get("evidence", "")).strip()
        if not title or verdict not in {"confirmed", "refuted"} or not evidence:
            raise ValueError(
                "Each finding needs title, verdict (confirmed|refuted), and "
                "evidence (the reproduction, or the refutation proof)."
            )
        raw_severity = finding.get("severity")
        severity: str | None = None
        if raw_severity is not None:
            if raw_severity not in FINDING_SEVERITIES:
                raise ValueError(
                    f"Finding severity must be one of {sorted(FINDING_SEVERITIES)}; "
                    f"got {raw_severity!r}. Omit it to count as "
                    f"{DEFAULT_FINDING_SEVERITY} for convergence."
                )
            severity = str(raw_severity)
        for label, value in (("title", title), ("evidence", evidence)):
            if "|" in value or "\n" in value or "\r" in value:
                raise ValueError(
                    f"Finding {label} must not contain '|' or newlines (they "
                    f"would corrupt the tracker table): {value!r}"
                )
        if (
            verdict == "confirmed"
            and severity is None
            and _SEVERITY_TITLE_RE.match(title)
        ):
            # Without a structured severity, the parenthesized prefix would
            # round-trip through the audit log as the finding's severity —
            # e.g. "(minor) whatever" reads back as minor instead of the
            # fail-closed default, flipping no_major convergence.
            raise ValueError(
                f"Confirmed finding title {title!r} would impersonate the "
                "severity notation in the audit log. Provide the structured "
                '"severity" field, or rename the title so it does not start '
                "with a parenthesized severity token."
            )
        (confirmed if verdict == "confirmed" else refuted).append(
            {"title": title, "evidence": evidence, "severity": severity}
        )
    return confirmed, refuted


def _history_has_audit_round(paths: LoopPaths, round_number: int) -> bool:
    if not paths.history.exists():
        return False
    for line in paths.history.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            parsed: object = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, dict):
            continue
        event = cast(dict[str, Any], parsed)
        if event.get("event") == "audit_ingest" and event.get("round") == round_number:
            return True
    return False


def _wave_rows_match_findings(
    rows: list[Requirement],
    confirmed: list[dict[str, str | None]],
    round_number: int,
) -> bool:
    """True when wave R<N>'s rows are exactly what this findings set generates
    (crash between the tracker append and the audit-log append)."""
    expected: list[tuple[str, str, str, str]] = []
    for index, finding in enumerate(confirmed, start=1):
        severity = finding["severity"]
        severity_note = f" ({severity})" if severity else ""
        expected.append(
            (
                f"R{round_number}-{index:02d}",
                cast(str, finding["title"]),
                cast(str, finding["evidence"]),
                f"audit round {round_number}{severity_note}",
            )
        )
    actual = [
        (row.requirement_id, row.requirement, row.verify, row.notes) for row in rows
    ]
    return actual == expected


def run_audit_ingest(args: argparse.Namespace) -> int:
    paths = _paths(args)
    charter = load_charter(paths)
    if not charter.audit_enabled:
        raise ValueError("No auditor configured in the charter's audit block.")
    findings_path = Path(str(args.findings))
    if not findings_path.exists():
        raise ValueError(f"Triaged findings file does not exist: {findings_path}")
    confirmed, refuted = _parse_triaged_findings(findings_path)
    digest = audit_findings_digest(confirmed, refuted)

    # The whole read-check-append sequence holds the loop lock, so two
    # concurrent ingests serialize: the second re-reads state under the lock
    # and lands on the idempotent path instead of writing a duplicate round.
    with loop_lock(paths):
        rounds = load_audit_rounds(paths)
        already_ingested = False
        if rounds and findings_digest_matches(digest, rounds[-1].findings_digest):
            # Re-ingest of the last round — a complete re-run, or a crash
            # after the audit-log write: verify-and-complete the transaction
            # (tracker wave iff missing, history event iff missing), never a
            # fresh round. This applies to refuted-only and empty findings
            # too, so a re-run can never fabricate a new converging round.
            round_number = rounds[-1].number
            already_ingested = True
        else:
            for prior in rounds:
                if findings_digest_matches(digest, prior.findings_digest):
                    raise ValueError(
                        f"These findings were already ingested as round "
                        f"{prior.number}; each round may only be ingested once."
                    )
            round_number = len(rounds) + 1
            if round_number > charter.max_audit_rounds:
                raise ValueError(
                    f"Audit round {round_number} exceeds max_rounds "
                    f"{charter.max_audit_rounds}; escalate to a human."
                )
        wave = f"R{round_number}"
        wave_rows = [row for row in load_requirements(paths) if row.wave == wave]
        resumed = False
        if wave_rows and not already_ingested:
            if _wave_rows_match_findings(wave_rows, confirmed, round_number):
                # Crash between the tracker append and the audit-log append:
                # the wave landed, the round did not. Resume the transaction.
                resumed = True
            else:
                raise ValueError(
                    f"Tracker already contains wave {wave}; R<N> waves are "
                    "reserved for audit ingestion and each round may only be "
                    "ingested once."
                )
        new_rows: list[str] = []
        audit_lines: list[str] = [f"\n{audit_round_header(round_number, digest)}\n"]
        for index, finding in enumerate(confirmed, start=1):
            requirement_id = f"{wave}-{index:02d}"
            severity = finding["severity"]
            severity_note = f" ({severity})" if severity else ""
            new_rows.append(
                f"| {requirement_id} | {finding['title']} "
                f"| {finding['evidence']} | todo "
                f"| audit round {round_number}{severity_note} |"
            )
            audit_lines.append(
                f"- CONFIRMED [{requirement_id}]{severity_note} "
                f"{finding['title']}: {finding['evidence']}"
            )
        for finding in refuted:
            audit_lines.append(f"- REFUTED {finding['title']}: {finding['evidence']}")

        # Each append is a single write() so a crash can never interleave
        # partial blocks; the idempotency matrix above makes any torn state
        # completable by simply re-running the same ingest.
        if new_rows and not wave_rows:
            tracker_block = (
                f"\n## Wave {wave} — audit round {round_number} findings\n\n"
                "| ID | Requirement | Verify | Status | Notes |\n"
                "| --- | --- | --- | --- | --- |\n" + "\n".join(new_rows) + "\n"
            )
            with paths.tracker.open("a", encoding="utf-8") as handle:
                handle.write(tracker_block)
        if not already_ingested:
            with paths.audit.open("a", encoding="utf-8") as handle:
                handle.write("\n".join(audit_lines) + "\n")
        if not _history_has_audit_round(paths, round_number):
            append_history(
                paths,
                {
                    "event": "audit_ingest",
                    "round": round_number,
                    "confirmed": len(confirmed),
                    "refuted": len(refuted),
                },
                lock=False,
            )
    # Recompute from the files so the reported convergence is exactly what
    # goal will see (policy-aware, and proof the writer/parser agree).
    final_rounds = load_audit_rounds(paths)
    converged = audit_converged(charter, final_rounds)
    payload: dict[str, Any] = {
        "ok": True,
        "round": round_number,
        "confirmed": len(confirmed),
        "refuted": len(refuted),
        "converged": converged,
        "rounds_remaining": charter.max_audit_rounds - round_number,
    }
    if countersign_pending(charter, final_rounds):
        # Only when the charter requires countersign and this round would
        # otherwise converge — non-countersign loops keep exact payloads.
        payload["countersign_pending"] = True
    if already_ingested:
        payload["already_ingested"] = True
    if resumed:
        payload["resumed"] = True
    _emit(payload)
    return 0


def _parse_countersign_verdict(raw: bytes) -> tuple[str, str]:
    """Parse the auditor's strict-JSON countersign verdict file."""
    try:
        parsed: object = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Countersign verdict must be valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(
            "Countersign verdict must be a JSON object like "
            '{"verdict": "countersign", "statement": "..."}.'
        )
    payload = cast(dict[str, Any], parsed)
    verdict = str(payload.get("verdict", ""))
    if verdict not in {"countersign", "contest"}:
        raise ValueError(
            f'Countersign verdict must be "countersign" or "contest"; got {verdict!r}.'
        )
    statement = str(payload.get("statement", "")).strip()
    if not statement:
        raise ValueError(
            "Countersign statement must be a non-empty string (the auditor's "
            "acceptance of the refutations, or the grounds for the contest)."
        )
    if "|" in statement or "\n" in statement or "\r" in statement:
        raise ValueError(
            "Countersign statement must not contain '|' or newlines "
            f"(the audit-log line is single-line): {statement!r}"
        )
    return verdict, statement


def run_audit_countersign(args: argparse.Namespace) -> int:
    paths = _paths(args)
    charter = load_charter(paths)
    if not charter.audit_enabled:
        raise ValueError("No auditor configured in the charter's audit block.")
    _require_countersign_enabled(charter)
    verdict_path = Path(str(args.verdict))
    if not verdict_path.exists():
        raise ValueError(f"Countersign verdict file does not exist: {verdict_path}")
    raw = verdict_path.read_bytes()
    verdict, statement = _parse_countersign_verdict(raw)
    # The file hash gives the record provenance without goalloop ever
    # executing the auditor (preserving the never-spawns-auditor design).
    verdict_sha256 = hashlib.sha256(raw).hexdigest()

    # Read-check-append under the loop lock, like ingest: a racing second
    # countersign re-reads under the lock and hits the already-signed error.
    with loop_lock(paths):
        rounds = load_audit_rounds(paths)
        last = _countersignable_round(charter, rounds)
        line = "COUNTERSIGNED" if verdict == "countersign" else "CONTESTED"
        with paths.audit.open("a", encoding="utf-8") as handle:
            handle.write(f"- {line} {statement}\n")
        append_history(
            paths,
            {
                "event": "audit_countersign",
                "round": last.number,
                "verdict": verdict,
                "verdict_sha256": verdict_sha256,
            },
            lock=False,
        )
    # Recompute from the files: countersign flips converged; a contest kills
    # the round for convergence (the loop proceeds via a new audit round).
    converged = audit_converged(charter, load_audit_rounds(paths))
    _emit(
        {
            "ok": True,
            "round": last.number,
            "verdict": verdict,
            "verdict_sha256": verdict_sha256,
            "converged": converged,
        }
    )
    return 0


def run_repair(args: argparse.Namespace) -> int:
    """Diagnose (and with --apply, fix) tracker/audit/history inconsistencies
    left by a crash mid-ingest. Exit 0 clean/repaired, 1 when un-repairable
    issues remain, 2 validation."""
    paths = _paths(args)
    load_charter(paths)  # a repair target must at least be a valid loop
    issues: list[dict[str, Any]] = []

    rows: list[Requirement] | None
    try:
        rows = load_requirements(paths)
    except ValueError as exc:
        rows = None
        issues.append(
            {
                "kind": "tracker_invalid",
                "repairable": False,
                "detail": str(exc),
                "manual_fix": "Fix goalloop.tracker.md by hand until goalloop "
                "status parses it; repair never rewrites tracker content.",
            }
        )

    tracker_text = (
        paths.tracker.read_text(encoding="utf-8") if paths.tracker.exists() else ""
    )
    wave_tokens = [
        match.group(1)
        for line in tracker_text.splitlines()
        if (match := WAVE_HEADER_RE.match(line))
    ]
    for wave in sorted({w for w in wave_tokens if wave_tokens.count(w) > 1}):
        issues.append(
            {
                "kind": "duplicate_wave_sections",
                "wave": wave,
                "repairable": False,
                "manual_fix": f"goalloop.tracker.md contains more than one "
                f"'## Wave {wave}' section; merge the rows under a single "
                "section by hand (IDs must stay unique).",
            }
        )

    audit_text = paths.audit.read_text(encoding="utf-8") if paths.audit.exists() else ""
    parsed_rounds = parse_audit_rounds(audit_text)
    round_numbers = [item.number for item in parsed_rounds]
    duplicate_rounds = sorted({n for n in round_numbers if round_numbers.count(n) > 1})
    for number in duplicate_rounds:
        issues.append(
            {
                "kind": "duplicate_round_headers",
                "round": number,
                "repairable": True,
                "fix": f"merge the duplicate '## Round {number}' sections into one",
            }
        )

    reconstructed: dict[int, list[str]] = {}
    if rows is not None:
        rows_by_round: dict[int, list[Requirement]] = {}
        for row in rows:
            match = _R_WAVE_RE.match(row.wave)
            if match:
                rows_by_round.setdefault(int(match.group(1)), []).append(row)
        known_rounds = set(round_numbers)
        for number in sorted(rows_by_round):
            if number not in known_rounds:
                reconstructed[number] = audit_round_section(
                    number, rows_by_round[number]
                )
                issues.append(
                    {
                        "kind": "missing_audit_round",
                        "round": number,
                        "repairable": True,
                        "fix": f"reconstruct '## Round {number}' from the "
                        f"{len(rows_by_round[number])} wave R{number} tracker "
                        "rows (refuted lines are not recoverable)",
                    }
                )

    missing_history = [
        number
        for number in sorted(set(round_numbers) | set(reconstructed))
        if not _history_has_audit_round(paths, number)
    ]
    for number in missing_history:
        issues.append(
            {
                "kind": "missing_history_event",
                "round": number,
                "repairable": True,
                "fix": f"append a reconstructed audit_ingest event for round "
                f"{number} marked repaired: true",
            }
        )

    unrepairable = sum(1 for issue in issues if not issue["repairable"])
    repairable = len(issues) - unrepairable
    applied = False
    if args.apply and repairable:
        with loop_lock(paths):
            if duplicate_rounds or reconstructed:
                atomic_write_text(
                    paths.audit, rebuild_audit_log(audit_text, reconstructed)
                )
            repaired_rounds = {item.number: item for item in load_audit_rounds(paths)}
            for number in missing_history:
                item = repaired_rounds[number]
                append_history(
                    paths,
                    {
                        "event": "audit_ingest",
                        "round": number,
                        "confirmed": len(item.confirmed_ids),
                        "refuted": len(item.refuted_titles),
                        "repaired": True,
                    },
                    lock=False,
                )
        applied = True
    _emit(
        {
            "ok": unrepairable == 0,
            "applied": applied,
            "issues": issues,
            "repairable": repairable,
            "unrepairable": unrepairable,
        }
    )
    return 1 if unrepairable else 0


def run_audit_status(args: argparse.Namespace) -> int:
    paths = _paths(args)
    charter = load_charter(paths)
    rounds = load_audit_rounds(paths)
    _emit(
        {
            "enabled": charter.audit_enabled,
            "auditor": charter.auditor,
            "countersign_required": charter.audit_countersign,
            "rounds": [
                {
                    "round": item.number,
                    "confirmed": len(item.confirmed_ids),
                    "refuted": len(item.refuted_titles),
                    "countersigned": item.countersigned,
                    "contested": item.contested,
                }
                for item in rounds
            ],
            "max_rounds": charter.max_audit_rounds,
            "convergence": charter.audit_convergence,
            "converged": audit_converged(charter, rounds),
        }
    )
    return 0


def _add_root(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", default=".", help="Loop root directory.")


def register_goalloop_commands(
    subparsers: Any,
    *,
    wrap: Any = None,
) -> None:
    """Register the goalloop family; hosts that expect dict-returning handlers
    (like the umbrella CLI) pass ``wrap`` to adapt the int-returning handlers.
    """

    def _set(parser: argparse.ArgumentParser, handler: Any) -> None:
        parser.set_defaults(handler=wrap(handler) if wrap else handler)

    init = subparsers.add_parser("init", help="Scaffold a goal loop.")
    init.add_argument("--name", required=True)
    init.add_argument(
        "--gate",
        action="append",
        help="Gate command (repeatable); the deterministic definition of green.",
    )
    init.add_argument(
        "--gate-timeout-sec",
        type=int,
        default=None,
        help="Charter-carried per-gate wall-clock budget in seconds; a "
        "timed-out gate is killed and reported as exit 124 with "
        "timed_out: true. Joins the contract digest only when set, so "
        "existing locked charters keep their digests. Unset: the "
        "GOALLOOP_GATE_TIMEOUT_SEC environment variable applies "
        "(default 3600).",
    )
    init.add_argument(
        "--auditor",
        help="Command that runs an independent read-only audit (e.g. codex exec).",
    )
    init.add_argument(
        "--max-audit-rounds",
        type=int,
        default=None,
        help="Adversarial audit round cap (default 10); requires --auditor "
        "— passing it without one is a validation error, never a "
        "silently dropped flag.",
    )
    init.add_argument(
        "--audit-convergence",
        choices=("zero", "no_major"),
        default=None,
        help="Convergence policy: zero (default) = a round confirming "
        "nothing new; no_major = a round confirming nothing "
        "critical/major (large surfaces where esoteric minor findings "
        "never dry up). Requires --auditor — passing it without one is "
        "a validation error, never a silently dropped flag.",
    )
    init.add_argument(
        "--audit-countersign",
        action="store_true",
        default=None,
        help="Require countersigned convergence (charter audit.countersign: "
        "true): a policy-satisfying round flips converged only after the "
        "auditor countersigns its refutations via goalloop audit "
        "countersign; a contested round forces a new round. Joins the "
        "contract digest only when set. Requires --auditor — passing it "
        "without one is a validation error, never a silently dropped flag.",
    )
    _add_root(init)
    _set(init, run_init)

    status = subparsers.add_parser("status", help="JSON progress summary.")
    _add_root(status)
    _set(status, run_status)

    assert_parser = subparsers.add_parser(
        "assert", help="Exit 1 unless the named rows or waves are finished."
    )
    assert_parser.add_argument("selectors", nargs="+", metavar="ID_OR_WAVE")
    _add_root(assert_parser)
    _set(assert_parser, run_assert)

    gate = subparsers.add_parser("gate", help="Run the charter gates.")
    _add_root(gate)
    _set(gate, run_gate)

    lock = subparsers.add_parser(
        "lock",
        help="Record the current charter contract (name/gates/audit policy/"
        "pinned file hashes) digest as the locked definition of done.",
    )
    pin_group = lock.add_mutually_exclusive_group()
    pin_group.add_argument(
        "--pin-files",
        nargs="+",
        metavar="PATH",
        default=None,
        help="Replace the charter's pinned-file manifest with these "
        "loop-root-relative files: their sha256 content hashes join the "
        "contract digest (only when set — existing charters keep their "
        "digests), and goal blocks with named drift when a pinned file "
        "changes after the lock.",
    )
    pin_group.add_argument(
        "--clear-pins",
        action="store_true",
        help="Remove the charter's pinned-file manifest before locking.",
    )
    _add_root(lock)
    _set(lock, run_lock)

    goal = subparsers.add_parser(
        "goal",
        help="Exit 0 only when all rows are finished, gates pass, and any "
        "configured audit has converged.",
    )
    _add_root(goal)
    _set(goal, run_goal)

    handoff = subparsers.add_parser(
        "handoff", help="Emit the next-iteration prompt for any agent harness."
    )
    handoff.add_argument("--json", action="store_true")
    _add_root(handoff)
    _set(handoff, run_handoff)

    repair = subparsers.add_parser(
        "repair",
        help="Diagnose tracker/audit/history inconsistencies left by a crash "
        "mid-ingest; --apply fixes what is mechanically reconstructable.",
    )
    repair.add_argument(
        "--apply",
        action="store_true",
        help="Execute the repairs atomically under the loop lock "
        "(default: dry-run diagnosis).",
    )
    _add_root(repair)
    _set(repair, run_repair)

    audit = subparsers.add_parser("audit", help="Adversarial audit phase.")
    audit_sub = audit.add_subparsers(dest="audit_command", required=True)
    prompt = audit_sub.add_parser(
        "prompt", help="Emit the auditor charter prompt (feed to the auditor)."
    )
    prompt.add_argument(
        "--countersign",
        action="store_true",
        help="Emit the countersign prompt for the would-converge round "
        "instead: the auditor reviews the round's refutations and answers "
        'strict JSON {"verdict": "countersign"|"contest", "statement": ...}.',
    )
    _add_root(prompt)
    _set(prompt, run_audit_prompt)
    ingest = audit_sub.add_parser(
        "ingest",
        help="Ingest triaged findings JSON: confirmed -> new tracker rows; "
        "refuted -> the refutation log.",
    )
    ingest.add_argument("findings", help="Path to triaged findings JSON array.")
    _add_root(ingest)
    _set(ingest, run_audit_ingest)
    countersign = audit_sub.add_parser(
        "countersign",
        help="Record the auditor's countersign/contest verdict on the "
        "would-converge round; countersign flips converged, contest forces "
        "a new round.",
    )
    countersign.add_argument(
        "verdict", help="Path to the auditor's strict-JSON verdict file."
    )
    _add_root(countersign)
    _set(countersign, run_audit_countersign)
    audit_status = audit_sub.add_parser("status", help="Audit convergence state.")
    _add_root(audit_status)
    _set(audit_status, run_audit_status)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="goalloop",
        description=(
            "Deterministic goal loops for agent harnesses: charter + tracker "
            "+ gates + handoff prompts + adversarial audit convergence."
        ),
    )
    register_goalloop_commands(parser.add_subparsers(dest="command", required=True))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        handler = cast("Callable[[argparse.Namespace], int]", args.handler)
        return handler(args)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return EXIT_VALIDATION_ERROR


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
