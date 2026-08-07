"""Host-neutral goal-loop CLI: deterministic convergence for agent loops.

Every command is non-interactive and prints JSON to stdout (except `handoff`
and `audit prompt`, whose text output IS the artifact). Exit codes: 0 success,
1 assert not met or gate failure (gate exit codes propagate verbatim),
2 validation error, 3 `goal` blocked by loop state — either before any gate
ran (contract drift, a drifted pinned file, a locked tracker changed outside
the CLI, an empty tracker, pending rows, an unconverged audit) or by the
post-gate recheck (the same inputs re-read under the loop lock after all
gates pass, so a mid-gate state change can never yield "goal met"). A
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
import sys

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path, PurePosixPath
from typing import Any, Final, cast

from goalloop.model import (
    AUDIT_PROMPT_TEMPLATE,
    COUNTERSIGN_PROMPT_TEMPLATE,
    DEFAULT_FINDING_SEVERITY,
    FINDING_SEVERITIES,
    GATE_TIMEOUT_EXIT_CODE,
    HANDOFF_PROTOCOL,
    REQUIREMENT_ID_RE,
    VALID_STATUSES,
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
    effective_gate_timeout_sec,
    findings_digest_matches,
    last_audit_round_section,
    last_tracker_digest,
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
    reject_line_boundary_chars,
    render_tracker_row,
    round_satisfies_policy,
    tracker_file_digest,
    tracker_template,
    waves_summary,
    write_charter_pins,
)
from goalloop.proc import run_bounded_shell

_R_WAVE_RE: Final = re.compile(r"^R(\d+)$")
# A confirmed title beginning with a lowercase-exact severity parenthetical —
# precisely the token set the audit-log parser can misconsume as the severity
# when no structured field was written. Rejected at ingest (fail-closed): the
# log-line format itself is pinned byte-exact and never changes.
_SEVERITY_TITLE_RE: Final = re.compile(r"^\((critical|major|minor)\)")

EXIT_VALIDATION_ERROR = 2
# `goal` blocked by loop state (contract drift, empty tracker, pending rows,
# unconverged audit) — checked BEFORE any gate runs AND re-checked from fresh
# disk state under the loop lock after all gates pass, so a mid-gate change
# blocks instead of reading "goal met". Mirrors the repo-wide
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
            # The scaffolded tracker's digest: the first tracker-lock
            # baseline, advanced by every later CLI tracker mutation.
            "tracker_digest": tracker_file_digest(paths),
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

    Pins are keyed on the operator-supplied name, lexically normalized —
    NEVER on its filesystem resolution: keying on a resolved target would
    record a pin the operator never named, so retargeting the named symlink
    afterwards swapped the guarded referent without any pin drift. Absolute
    paths and ``..`` segments are rejected outright, missing files are
    validation errors, and a pin path that is (or traverses) a symlink fails
    closed at lock time naming the symlink: a byte pin certifies a concrete
    file, so the operator must pin the symlink's target instead. For plain
    concrete-file pins the lexical key is identical to the old resolved key,
    keeping existing charters' pins and digests bit-for-bit unchanged.
    """
    root = paths.root.resolve()
    pins: dict[str, str] = {}
    for raw in pin_files:
        if Path(raw).is_absolute():
            raise ValueError(
                f"Pin path {raw!r} must be loop-root-relative, not absolute."
            )
        # Lexical normalization only: PurePosixPath drops `.` segments and
        # duplicate slashes; `..` is rejected, never collapsed.
        parts = PurePosixPath(raw).parts
        if not parts or ".." in parts:
            raise ValueError(
                f"Pin path {raw!r} escapes the loop root {root}: '..' "
                "segments (and empty paths) are rejected."
            )
        probe = root
        for part in parts:
            probe = probe / part
            if probe.is_symlink():
                raise ValueError(
                    f"Pin path {raw!r} is (or traverses) the symlink "
                    f"{probe.relative_to(root).as_posix()!r} -> "
                    f"{probe.readlink()}; goalloop refuses symlinked pins — "
                    "pin the concrete target file instead."
                )
        candidate = root / PurePosixPath(*parts)
        if not candidate.is_file():
            raise ValueError(
                f"Pin path {raw!r} does not exist under the loop root "
                "(or is not a regular file)."
            )
        pins[PurePosixPath(*parts).as_posix()] = hashlib.sha256(
            candidate.read_bytes()
        ).hexdigest()
    return pins


def _accept_tracker_event(paths: LoopPaths) -> str:
    """Record the current tracker digest as the accepted tracker-lock baseline.

    Appends the stamped ``tracker_accept`` history event — the explicit,
    recorded act of accepting a hand edit. The tracker must parse first: a
    baseline that ``load_requirements`` rejects could never be driven green.
    Callers hold the loop lock.
    """
    load_requirements(paths)
    digest = tracker_file_digest(paths)
    append_history(
        paths, {"event": "tracker_accept", "tracker_digest": digest}, lock=False
    )
    return digest


def run_lock(args: argparse.Namespace) -> int:
    paths = _paths(args)
    pin_files = cast("list[str] | None", args.pin_files)
    clear_pins = bool(args.clear_pins)
    accept_tracker = bool(args.accept_tracker)
    if pin_files is not None or clear_pins:
        pins = _hashed_pins(paths, pin_files) if pin_files is not None else None
        load_charter(paths)  # never rewrite a charter that does not parse
        # Rewriting the charter and recording the lock is one transaction
        # under the loop lock; the lock event carries the pins as provenance
        # (locked_contract_digest still reads only event/contract_digest).
        with loop_lock(paths):
            if accept_tracker:
                load_requirements(paths)  # fail before the charter rewrite
            write_charter_pins(paths, pins)
            digest = contract_digest(load_charter(paths))
            previous = locked_contract_digest(paths)
            accepted = _accept_tracker_event(paths) if accept_tracker else None
            append_history(
                paths,
                {"event": "lock", "contract_digest": digest, "pins": pins or {}},
                lock=False,
            )
        payload: dict[str, Any] = {
            "ok": True,
            "contract_digest": digest,
            "previous": previous,
            "changed": previous != digest,
            "pins": pins or {},
        }
        if accepted is not None:
            payload["tracker_digest"] = accepted
        _emit(payload)
        return 0
    if accept_tracker:
        # tracker_accept lands before the lock event, one transaction under
        # the loop lock, so the baseline and the re-lock are inseparable.
        with loop_lock(paths):
            digest = contract_digest(load_charter(paths))
            previous = locked_contract_digest(paths)
            accepted_digest = _accept_tracker_event(paths)
            append_history(
                paths, {"event": "lock", "contract_digest": digest}, lock=False
            )
        _emit(
            {
                "ok": True,
                "contract_digest": digest,
                "previous": previous,
                "changed": previous != digest,
                "tracker_digest": accepted_digest,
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


def _tracker_lock_state(charter: Charter, paths: LoopPaths) -> dict[str, Any]:
    """Tracker-lock report for status payloads (reported, never blocking).

    ``clean`` is ``None`` when the lock is off — or on with no recorded
    baseline yet (a legacy history without tracker digests): unknown is
    reported as unknown, never as clean.
    """
    if not charter.tracker_locked:
        return {"enabled": False, "clean": None}
    events, _ = load_history_events(paths)
    baseline = last_tracker_digest(events)
    if baseline is None:
        return {"enabled": True, "clean": None}
    return {"enabled": True, "clean": baseline == tracker_file_digest(paths)}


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
        "tracker_lock": _tracker_lock_state(charter, paths),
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
        run = run_bounded_shell(gate, cwd=paths.root, timeout_sec=timeout_sec)
        if run.timed_out:
            # A killed gate has no exit code of its own; 124 (the coreutils
            # timeout convention) is the single exception to verbatim
            # gate exit-code propagation. The runner killed the gate's whole
            # process group, so nothing it spawned outlives this report.
            results.append(
                {
                    "gate": gate,
                    "exit_code": GATE_TIMEOUT_EXIT_CODE,
                    "timed_out": True,
                    "output_tail": (run.stdout + run.stderr)[-2000:],
                }
            )
            return GATE_TIMEOUT_EXIT_CODE, results
        results.append(
            {
                "gate": gate,
                "exit_code": run.exit_code,
                "output_tail": (run.stdout + run.stderr)[-2000:],
            }
        )
        if run.exit_code != 0:
            return run.exit_code, results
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


def _post_gate_recheck(paths: LoopPaths) -> str | None:
    """Name the loop-state regression that appeared while the gates ran, if any.

    ``run_goal`` checks its verdict inputs BEFORE running gates, but gates are
    arbitrary shell commands running OUTSIDE the loop lock (they may
    legitimately invoke goalloop verbs, which take it): a gate or a concurrent
    writer can rewrite or corrupt the charter, drift a pinned file, add a
    pending row, empty or corrupt the tracker, hand-edit a locked tracker, or
    un-converge the audit while they run. Called under the loop lock after all
    gates pass, this re-reads every verdict input — the charter itself
    included, so the tracker-lock and audit rechecks run against the FRESH
    contract, never the pre-gate snapshot — from fresh disk state and returns
    the blocking reason — or ``None`` when the pre-gate verdict inputs still
    hold and "goal met" may be recorded.
    """
    try:
        charter = load_charter(paths)
    except ValueError:
        return "charter unparseable after gates ran"
    events, quarantined = load_history_events(paths)
    locked = locked_digest_from_events(events)
    if locked is None and quarantined:
        # Lock-evidence honesty (R8-02): a gate or concurrent writer corrupted
        # history to the point that no init/lock event survives. The
        # quarantined line may BE the lock record, so "not drifted" is
        # unverifiable — treating the missing digest as undrifted would
        # certify a charter nobody can prove was ever locked. Never-locked
        # loops (no quarantine) still pass through unchanged.
        return "contract lock evidence unverifiable (history corrupted)"
    if locked is not None and locked != contract_digest(charter):
        return "contract drifted while gates ran"
    if pin_drift(charter, paths):
        return "pinned file drifted while gates ran"
    if charter.tracker_locked and (
        last_tracker_digest(events) != tracker_file_digest(paths)
    ):
        return "tracker hand-edited while gates ran"
    try:
        rows = load_requirements(paths)
    except ValueError:
        return "tracker unparseable after gates ran"
    if not rows:
        return "tracker emptied while gates ran"
    if any(not row.finished for row in rows):
        return "requirements pending after gates ran"
    if charter.audit_enabled and not audit_converged(charter, load_audit_rounds(paths)):
        return "audit unconverged after gates ran"
    return None


def run_goal(args: argparse.Namespace) -> int:
    paths = _paths(args)
    charter = load_charter(paths)
    contract = _contract_state(charter, paths)
    digest = cast(str, contract["digest"])
    quarantined = cast("list[int]", contract["history_quarantined"])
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
    if contract["locked_digest"] is None and quarantined:
        # Lock-evidence honesty (R8-02): quarantined history lines with no
        # surviving init/lock event mean "not drifted" is unverifiable — the
        # corrupt line may BE the lock record, so proceeding would let one
        # corrupt byte launder a weakened charter as never-locked and run its
        # gates. Blocks only when quarantine is non-empty: genuinely
        # never-locked loops (no quarantine) are unaffected.
        append_history(
            paths,
            {
                "event": "goal",
                "ok": False,
                "reason": "contract lock evidence unverifiable (history corrupted)",
                "history_quarantined": len(quarantined),
                "contract_digest": digest,
            },
        )
        _emit(
            {
                "ok": False,
                "reason": "contract lock evidence unverifiable (history corrupted)",
                "history_quarantined": len(quarantined),
                "next": "Corrupt history lines hide whether this loop was ever "
                "locked. Inspect goalloop.history.jsonl (quarantined line "
                "numbers are in contract.history_quarantined), restore the "
                "damaged lines, or re-lock intentionally with goalloop lock.",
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
    if charter.tracker_locked:
        # Opt-in tracker lock: the tracker's bytes must match the baseline
        # digest of the last tracker_digest-carrying history event. CLI
        # mutations (init, audit ingest, row verbs, an explicit accept)
        # advance the baseline automatically, so only out-of-band edits — the
        # emptied/rewritten-to-fake-done class — trip this block.
        events, _ = load_history_events(paths)
        baseline = last_tracker_digest(events)
        actual = tracker_file_digest(paths)
        if baseline != actual:
            append_history(
                paths,
                {
                    "event": "goal",
                    "ok": False,
                    "reason": "tracker hand-edited while locked",
                    "contract_digest": digest,
                },
            )
            next_step = (
                "run goalloop lock --accept-tracker to record the current "
                "tracker as the baseline."
                if baseline is None
                else "Use goalloop row verbs, or accept the hand edit "
                "explicitly with goalloop lock --accept-tracker."
            )
            _emit(
                {
                    "ok": False,
                    "reason": "tracker hand-edited while locked",
                    "expected": baseline,
                    "actual": actual,
                    "next": next_step,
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
    if exit_code != 0:
        append_history(
            paths,
            {
                "event": "goal",
                "ok": False,
                "reason": "gate failed",
                "pending": 0,
                "rounds": len(rounds),
                "contract_digest": digest,
            },
        )
        payload: dict[str, Any] = {
            "ok": False,
            "reason": "gate failed",
            "results": results,
        }
        if quarantined:
            # Recorded, never silent: the verdict stands (history is not the
            # execution source of truth), but the damage is visible in it.
            payload["history_quarantined"] = len(quarantined)
        _emit(payload)
        return exit_code
    # Gates passed — but they passed against a pre-gate snapshot. Re-validate
    # fresh disk state under the loop lock (gates themselves stay OUTSIDE it)
    # before the success verdict is recorded: without this, a gate that adds a
    # pending row would still read "goal met" (TOCTOU). The recheck-or-record
    # step holds the lock so no concurrent writer can slip between them.
    with loop_lock(paths):
        block_reason = _post_gate_recheck(paths)
        if block_reason is None:
            append_history(
                paths,
                {
                    "event": "goal",
                    "ok": True,
                    "reason": "goal met",
                    "pending": 0,
                    "rounds": len(load_audit_rounds(paths)),
                    "contract_digest": digest,
                },
                lock=False,
            )
        else:
            append_history(
                paths,
                {
                    "event": "goal",
                    "ok": False,
                    "reason": block_reason,
                    "contract_digest": digest,
                },
                lock=False,
            )
    if block_reason is not None:
        _emit(
            {
                "ok": False,
                "reason": block_reason,
                "results": results,
                "next": "The loop state changed while the gates ran (a gate "
                "side effect or a concurrent writer). Inspect the tracker "
                "and audit log, settle the new state, then re-run "
                "goalloop goal.",
            }
        )
        return EXIT_GOAL_BLOCKED
    success: dict[str, Any] = {"ok": True, "reason": "goal met", "results": results}
    if quarantined:
        # Recorded, never silent: the verdict stands (history is not the
        # execution source of truth), but the damage is visible in it.
        success["history_quarantined"] = len(quarantined)
    _emit(success)
    return 0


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


def _row_cell(label: str, value: str, *, allow_empty: bool = False) -> str:
    """Validate one tracker cell value: single-line, pipe-free, stripped."""
    text = value.strip()
    if "|" in text or "\n" in text or "\r" in text:
        raise ValueError(
            f"Row {label} must not contain '|' or newlines (they would "
            f"corrupt the tracker table): {value!r}"
        )
    # The tracker is parsed with str.splitlines(), which honors far more
    # boundaries than \n/\r (U+000B/000C, U+001C-001E, NEL, U+2028/2029). Any
    # of those embedded in a cell splits the rendered row into a malformed
    # physical line only AFTER the atomic write — persisting a corrupt (or
    # silently truncated) tracker. Reject the whole boundary set before
    # anything touches disk, exactly like finding titles/evidence.
    reject_line_boundary_chars(f"Row {label}", text)
    if not text and not allow_empty:
        raise ValueError(f"Row {label} must be a non-empty string.")
    return text


def _row_payload(row: Requirement) -> dict[str, str]:
    return {
        "id": row.requirement_id,
        "requirement": row.requirement,
        "verify": row.verify,
        "status": row.status,
        "notes": row.notes,
    }


def _tracker_row_cells(line: str) -> list[str] | None:
    """The cells of a tracker table line, or None for non-table lines."""
    if not line.lstrip().startswith("|"):
        return None
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _row_line_index(lines: list[str], requirement_id: str) -> int | None:
    """Index of the unique tracker line whose first cell is the ID."""
    for index, line in enumerate(lines):
        cells = _tracker_row_cells(line)
        if cells and cells[0] == requirement_id:
            return index
    return None


def _last_wave_row_index(lines: list[str], wave: str) -> int | None:
    """Index of the wave's last requirement row line, or None for a new wave."""
    last: int | None = None
    for index, line in enumerate(lines):
        cells = _tracker_row_cells(line)
        if (
            cells
            and REQUIREMENT_ID_RE.match(cells[0])
            and cells[0].rsplit("-", 1)[0] == wave
        ):
            last = index
    return last


def run_row_add(args: argparse.Namespace) -> int:
    paths = _paths(args)
    load_charter(paths)  # a row target must at least be a valid loop
    requirement_id = str(args.id)
    if not REQUIREMENT_ID_RE.match(requirement_id):
        raise ValueError(
            f"Invalid requirement ID {requirement_id!r}: IDs must match "
            "<WAVE>-<NUMBER> like A-01 or B2-03 (uppercase wave token with "
            "optional trailing digits, a dash, then digits)."
        )
    wave = requirement_id.rsplit("-", 1)[0]
    if _R_WAVE_RE.match(wave):
        raise ValueError(
            f"Wave {wave} is reserved for audit ingestion; R<N> rows are "
            "written only by goalloop audit ingest."
        )
    row = Requirement(
        requirement_id=requirement_id,
        requirement=_row_cell("requirement", str(args.requirement)),
        verify=_row_cell("verify", str(args.verify)),
        status=str(args.status),
        notes=_row_cell("notes", str(args.notes), allow_empty=True),
    )
    if row.status == "dropped" and not row.notes:
        raise ValueError(
            f"{requirement_id} is dropped without a reason in Notes; "
            "pass --notes with the reason."
        )
    with loop_lock(paths):
        rows = load_requirements(paths)
        if any(existing.requirement_id == requirement_id for existing in rows):
            raise ValueError(
                f"Requirement ID {requirement_id} already exists in the tracker."
            )
        # Surgical text edit, never a full-file rewrite: the tracker holds
        # operator prose that load_requirements does not model, and every
        # byte outside the inserted row must survive verbatim.
        text = paths.tracker.read_text(encoding="utf-8")
        rendered = render_tracker_row(row)
        lines = text.split("\n")
        anchor = _last_wave_row_index(lines, wave)
        if anchor is not None:
            lines.insert(anchor + 1, rendered)
            new_text = "\n".join(lines)
        else:
            block = (
                f"\n## Wave {wave} — added via goalloop row\n\n"
                "| ID | Requirement | Verify | Status | Notes |\n"
                "| --- | --- | --- | --- | --- |\n" + rendered + "\n"
            )
            new_text = text + ("" if text.endswith("\n") else "\n") + block
        atomic_write_text(paths.tracker, new_text)
        load_requirements(paths)  # prove the tracker still parses
        digest = tracker_file_digest(paths)
        append_history(
            paths,
            {
                "event": "row_add",
                "id": requirement_id,
                "changes": {
                    "requirement": row.requirement,
                    "verify": row.verify,
                    "status": row.status,
                    "notes": row.notes,
                },
                "tracker_digest": digest,
            },
            lock=False,
        )
    _emit(
        {
            "ok": True,
            "id": requirement_id,
            "row": _row_payload(row),
            "tracker_digest": digest,
        }
    )
    return 0


def _edit_row(
    paths: LoopPaths,
    requirement_id: str,
    changes: dict[str, str],
    event_name: str,
) -> tuple[Requirement, str]:
    """Apply validated field changes to one tracker row under the loop lock.

    Locates the unique line whose first cell is the ID, replaces exactly that
    line with the re-rendered row (all other bytes preserved), re-runs
    ``load_requirements`` to prove the file still parses, and appends the
    stamped history event with the post-mutation tracker digest.
    """
    with loop_lock(paths):
        rows = load_requirements(paths)
        current = next(
            (row for row in rows if row.requirement_id == requirement_id), None
        )
        if current is None:
            raise ValueError(
                f"Unknown requirement ID {requirement_id!r}; row edit/drop "
                "only mutate existing tracker rows (use row add for new ones)."
            )
        updated = Requirement(
            requirement_id=requirement_id,
            requirement=changes.get("requirement", current.requirement),
            verify=changes.get("verify", current.verify),
            status=changes.get("status", current.status),
            notes=changes.get("notes", current.notes),
        )
        if updated.status == "dropped" and not updated.notes:
            raise ValueError(
                f"{requirement_id} is dropped without a reason in Notes; "
                "pass --notes (or use row drop --reason) with the reason."
            )
        text = paths.tracker.read_text(encoding="utf-8")
        lines = text.split("\n")
        index = _row_line_index(lines, requirement_id)
        if index is None:  # pragma: no cover - load_requirements found it above
            raise ValueError(f"Tracker row {requirement_id} not found.")
        lines[index] = render_tracker_row(updated)
        atomic_write_text(paths.tracker, "\n".join(lines))
        load_requirements(paths)  # prove the tracker still parses
        digest = tracker_file_digest(paths)
        append_history(
            paths,
            {
                "event": event_name,
                "id": requirement_id,
                "changes": changes,
                "tracker_digest": digest,
            },
            lock=False,
        )
    return updated, digest


def run_row_edit(args: argparse.Namespace) -> int:
    paths = _paths(args)
    load_charter(paths)  # a row target must at least be a valid loop
    requirement_id = str(args.id)
    changes: dict[str, str] = {}
    for field_name in ("requirement", "verify", "status", "notes"):
        value = cast("str | None", getattr(args, field_name))
        if value is None:
            continue
        if field_name == "status":
            changes[field_name] = value  # argparse choices validated it
        else:
            changes[field_name] = _row_cell(
                field_name, value, allow_empty=field_name == "notes"
            )
    if not changes:
        raise ValueError(
            "row edit requires at least one field flag "
            "(--status, --requirement, --verify, --notes)."
        )
    updated, digest = _edit_row(paths, requirement_id, changes, "row_edit")
    _emit(
        {
            "ok": True,
            "id": requirement_id,
            "row": _row_payload(updated),
            "tracker_digest": digest,
        }
    )
    return 0


def run_row_drop(args: argparse.Namespace) -> int:
    paths = _paths(args)
    load_charter(paths)  # a row target must at least be a valid loop
    requirement_id = str(args.id)
    reason = _row_cell("drop reason", str(args.reason))
    updated, digest = _edit_row(
        paths, requirement_id, {"status": "dropped", "notes": reason}, "row_drop"
    )
    _emit(
        {
            "ok": True,
            "id": requirement_id,
            "row": _row_payload(updated),
            "tracker_digest": digest,
        }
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
            # The str check must come first: a list/dict severity is
            # unhashable and would turn the frozenset membership test into a
            # TypeError traceback instead of the stable exit-2 validation
            # JSON naming the field.
            if (
                not isinstance(raw_severity, str)
                or raw_severity not in FINDING_SEVERITIES
            ):
                raise ValueError(
                    f"Finding severity must be one of {sorted(FINDING_SEVERITIES)}; "
                    f"got {raw_severity!r}. Omit it to count as "
                    f"{DEFAULT_FINDING_SEVERITY} for convergence."
                )
            severity = raw_severity
        for label, value in (("title", title), ("evidence", evidence)):
            if "|" in value:
                raise ValueError(
                    f"Finding {label} must not contain '|' (it would corrupt "
                    f"the tracker table): {value!r}"
                )
            # Reject the FULL line-boundary set, not just \n/\r: the audit log
            # is parsed with splitlines(), so a U+2028/U+2029/NEL/etc. in a
            # title or evidence would inject a forged '## Round N' or
            # '- COUNTERSIGNED' line and flip convergence with no verdict file.
            reject_line_boundary_chars(f"Finding {label}", value)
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
                    # Post-ingest tracker digest: a legitimately appended
                    # R-wave advances the tracker-lock baseline, so audit
                    # ingestion never trips the opt-in tracker lock.
                    "tracker_digest": tracker_file_digest(paths),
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
    if "|" in statement:
        raise ValueError(
            "Countersign statement must not contain '|' "
            f"(the audit-log line is single-line): {statement!r}"
        )
    # Same line-boundary hardening as finding titles/evidence: a statement is
    # written to the audit log as one line, so any splitlines() boundary would
    # let a countersign statement inject a further forged log line.
    reject_line_boundary_chars("Countersign statement", statement)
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
    issues remain, 2 validation.

    With ``--apply``, diagnosis and fix are ONE lock-guarded transaction: the
    loop lock is taken BEFORE the first file read and held through the atomic
    writes, so a round ingested by a concurrent goalloop process can never be
    clobbered by a reconstruction derived from a stale pre-lock snapshot
    (TOCTOU). Diagnosis-only stays lock-free — it writes nothing.
    """
    paths = _paths(args)
    load_charter(paths)  # a repair target must at least be a valid loop
    lock_or_null: AbstractContextManager[None] = (
        loop_lock(paths) if args.apply else nullcontext()
    )
    with lock_or_null:
        return _diagnose_and_repair(paths, apply=bool(args.apply))


def _diagnose_and_repair(paths: LoopPaths, *, apply: bool) -> int:
    """The body of ``run_repair``; with ``apply`` the caller MUST already hold
    the loop lock (every read below informs the writes, so they must all land
    under the same acquisition — ``append_history`` uses ``lock=False``)."""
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
    if apply and repairable:
        # The caller took the loop lock before the diagnosis reads above, so
        # these writes fix exactly the state that was diagnosed — no ingest
        # can have committed a newer round in between.
        if duplicate_rounds or reconstructed:
            atomic_write_text(paths.audit, rebuild_audit_log(audit_text, reconstructed))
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
    lock.add_argument(
        "--accept-tracker",
        action="store_true",
        help="Record the current tracker digest as the accepted tracker-lock "
        "baseline (a tracker_accept history event) before the lock event — "
        "the explicit act that accepts a hand edit under "
        "tracker_locked: true. Combinable with --pin-files/--clear-pins.",
    )
    _add_root(lock)
    _set(lock, run_lock)

    row = subparsers.add_parser(
        "row",
        help="Tracker row mutation verbs: validated, history-recorded row "
        "changes so the tracker file is not the only mutation surface.",
    )
    row_sub = row.add_subparsers(dest="row_command", required=True)
    row_add = row_sub.add_parser(
        "add",
        help="Insert a new requirement row (explicit full ID; R<N> waves are "
        "reserved for audit ingestion).",
    )
    row_add.add_argument("id", help="Full requirement ID, e.g. A-02.")
    row_add.add_argument("--requirement", required=True)
    row_add.add_argument("--verify", required=True)
    row_add.add_argument("--status", choices=sorted(VALID_STATUSES), default="todo")
    row_add.add_argument("--notes", default="")
    _add_root(row_add)
    _set(row_add, run_row_add)
    row_edit = row_sub.add_parser(
        "edit",
        help="Rewrite one existing row's fields (at least one field flag "
        "required); all other tracker bytes are preserved.",
    )
    row_edit.add_argument("id", help="Requirement ID of the row to edit.")
    row_edit.add_argument("--status", choices=sorted(VALID_STATUSES), default=None)
    row_edit.add_argument("--requirement", default=None)
    row_edit.add_argument("--verify", default=None)
    row_edit.add_argument("--notes", default=None)
    _add_root(row_edit)
    _set(row_edit, run_row_edit)
    row_drop = row_sub.add_parser(
        "drop",
        help="Drop a row with a recorded reason (sugar for row edit "
        "--status dropped --notes REASON).",
    )
    row_drop.add_argument("id", help="Requirement ID of the row to drop.")
    row_drop.add_argument(
        "--reason", required=True, help="Non-empty drop reason for Notes."
    )
    _add_root(row_drop)
    _set(row_drop, run_row_drop)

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
