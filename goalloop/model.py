"""File-backed state for goal loops: charter, tracker, audit log, history.

The loop contract is deliberately host-neutral: every artifact is a plain
file at the loop root, so any agent harness (Claude Code, Codex, pi) or a
human can read and continue a loop. The tracker is the single source of
execution state; the charter defines the goal, gates, and audit policy; the
audit log records adversarial rounds with confirmed findings and refutations;
the history is an append-only JSONL event stream.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import time

from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Final, cast

import yaml

try:  # Mirrors autoclanker.bayes_layer.atomic_io; goalloop never imports
    # autoclanker (one-way dependency rule), so the primitives are duplicated
    # here minimally — the same precedent as _era_distance in bayes_layer.
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms have no fcntl
    _fcntl = None

CHARTER_FILENAME: Final = "goalloop.charter.md"
TRACKER_FILENAME: Final = "goalloop.tracker.md"
AUDIT_FILENAME: Final = "goalloop.audit.md"
HISTORY_FILENAME: Final = "goalloop.history.jsonl"
LOCK_FILENAME: Final = "goalloop.lock"

VALID_STATUSES: Final = frozenset({"todo", "doing", "done", "blocked", "dropped"})
FINISHED_STATUSES: Final = frozenset({"done", "dropped"})
CONVERGENCE_POLICIES: Final = frozenset({"zero", "no_major"})
FINDING_SEVERITIES: Final = frozenset({"critical", "major", "minor"})
# Findings ingested without a severity count as major for convergence:
# an unlabeled finding must never be what lets the audit converge.
DEFAULT_FINDING_SEVERITY: Final = "major"
BLOCKING_SEVERITIES: Final = frozenset({"critical", "major"})
_AUDIT_KEYS: Final = frozenset(
    {"auditor", "max_rounds", "convergence", "countersign", "notes"}
)
# Per-gate wall-clock budget. The charter-carried gate_timeout_sec wins when
# set (part of the locked contract); otherwise the environment applies,
# digest-neutral. Exit 124 mirrors the coreutils timeout convention — a killed
# gate has no exit code of its own, so this is the single documented exception
# to verbatim gate exit-code propagation.
GATE_TIMEOUT_ENV: Final = "GOALLOOP_GATE_TIMEOUT_SEC"
DEFAULT_GATE_TIMEOUT_SEC: Final = 3600.0
GATE_TIMEOUT_EXIT_CODE: Final = 124
# Actor attribution on history/audit events: GOALLOOP_ACTOR names the driving
# harness or agent explicitly; USER is the ambient fallback.
ACTOR_ENV: Final = "GOALLOOP_ACTOR"
# Every character `str.splitlines()` treats as a line boundary BEYOND the "\n"
# and "\r" already screened by the CLI validators. Any of these embedded in a
# value that reaches the single-line audit log — a finding title/evidence, or
# the actor interpolated into a round header — would be re-read as a distinct
# log line by `parse_audit_rounds`/`last_audit_round_section` (both split on
# `splitlines()`), letting an unprivileged string forge a `## Round N` header
# or a `- COUNTERSIGNED` line and flip convergence with no verdict file. So we
# fail closed on the whole set: U+000B VT, U+000C FF, U+001C-U+001E FS/GS/RS,
# U+0085 NEL, U+2028 LINE SEPARATOR, U+2029 PARAGRAPH SEPARATOR.
LINE_BOUNDARY_CHARS: Final = (
    "\x0b",  # U+000B LINE TABULATION (vertical tab)
    "\x0c",  # U+000C FORM FEED
    "\x1c",  # U+001C FILE SEPARATOR
    "\x1d",  # U+001D GROUP SEPARATOR
    "\x1e",  # U+001E RECORD SEPARATOR
    "\x85",  # U+0085 NEXT LINE (NEL)
    " ",  # U+2028 LINE SEPARATOR
    " ",  # U+2029 PARAGRAPH SEPARATOR
)
REQUIREMENT_ID_RE: Final = re.compile(r"^[A-Z]+\d*-\d+$")
# Charter pin values: full lowercase sha256 hex of the pinned file's bytes.
_PIN_SHA256_RE: Final = re.compile(r"^[0-9a-f]{64}$")
_TRACKER_HEADER_CELLS: Final = ("ID", "Requirement", "Verify", "Status", "Notes")
WAVE_HEADER_RE: Final = re.compile(r"^##\s+Wave\s+(\S+)")
_FRONTMATTER_RE: Final = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
# Round headers written since the ingest transaction landed carry a truncated
# findings digest ("## Round 3 — findings sha256:0123456789ab — <ts> by
# <actor>"); legacy plain "## Round 3" headers parse with digest None.
_AUDIT_ROUND_RE: Final = re.compile(
    r"^##\s+Round\s+(\d+)\b(?:\s+—\s+findings\s+(sha256:[0-9a-f]+)\b)?"
)
# 'sha256:' plus 12 hex chars — enough to distinguish rounds, short enough
# to keep audit-log headers readable.
_FINDINGS_DIGEST_HEADER_LEN: Final = 19
_NOTES_SEVERITY_RE: Final = re.compile(r"audit round \d+ \((critical|major|minor)\)")


def _string_list() -> list[str]:
    return []


@dataclass(frozen=True, slots=True)
class Charter:
    name: str
    gates: tuple[str, ...]
    gate_timeout_sec: int | None
    auditor: str | None
    max_audit_rounds: int
    audit_convergence: str
    audit_notes: str | None
    body: str
    # Opt-in referent pins: (loop-root-relative POSIX path, sha256 hex) pairs
    # sorted by path. Empty means no pins declared — and only-when-set digest
    # semantics keep pin-less charters at their pre-pinning digests.
    pins: tuple[tuple[str, str], ...] = ()
    # Opt-in countersigned convergence (audit.countersign: true): a
    # policy-satisfying round flips converged only after the auditor
    # countersigns its refutations via `goalloop audit countersign`. False —
    # the default, and every pre-countersign charter — keeps convergence
    # self-certified by the ingesting party (see "Trust boundary" in
    # docs/GOALLOOP.md), with only-when-set digest semantics preserving
    # existing locked digests.
    audit_countersign: bool = False
    # Opt-in tracker lock (top-level tracker_locked: true): `goal` blocks
    # when the tracker's bytes no longer match the baseline digest recorded
    # on the most recent tracker_digest-carrying history event, so a tracker
    # changed outside the CLI is named drift instead of a silent rewrite.
    # False — the default, and every pre-lock charter — keeps hand edits
    # legal, with only-when-set digest semantics preserving locked digests.
    tracker_locked: bool = False

    @property
    def audit_enabled(self) -> bool:
        return self.auditor is not None


@dataclass(slots=True)
class Requirement:
    requirement_id: str
    requirement: str
    verify: str
    status: str
    notes: str

    @property
    def wave(self) -> str:
        return self.requirement_id.rsplit("-", 1)[0]

    @property
    def finished(self) -> bool:
        return self.status in FINISHED_STATUSES


@dataclass(slots=True)
class AuditRound:
    number: int
    confirmed_ids: list[str] = field(default_factory=_string_list)
    # Parallel to confirmed_ids; unlabeled findings read as the fail-closed
    # DEFAULT_FINDING_SEVERITY so legacy logs keep their exact semantics.
    confirmed_severities: list[str] = field(default_factory=_string_list)
    refuted_titles: list[str] = field(default_factory=_string_list)
    # Truncated findings digest from the round header; None on legacy rounds
    # ingested before headers carried one. Idempotent re-ingest keys on this.
    findings_digest: str | None = None
    # Countersign state, parsed from `- COUNTERSIGNED <statement>` /
    # `- CONTESTED <statement>` lines in the round's section. Legacy logs
    # never contain them, so both default False — and since a countersign is
    # only REQUIRED when the charter says so, every existing loop's
    # convergence semantics are unchanged by construction.
    countersigned: bool = False
    contested: bool = False


@dataclass(frozen=True, slots=True)
class LoopPaths:
    root: Path

    @property
    def charter(self) -> Path:
        return self.root / CHARTER_FILENAME

    @property
    def tracker(self) -> Path:
        return self.root / TRACKER_FILENAME

    @property
    def audit(self) -> Path:
        return self.root / AUDIT_FILENAME

    @property
    def history(self) -> Path:
        return self.root / HISTORY_FILENAME

    @property
    def lock(self) -> Path:
        return self.root / LOCK_FILENAME

    def exists(self) -> bool:
        return self.charter.exists() and self.tracker.exists()


_LOCK_TIMEOUT_SEC: Final = 10.0
_LOCK_RETRY_INTERVAL_SEC: Final = 0.05


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> Path:
    """Write text atomically (temp file in the same directory + os.replace)."""
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return path


@contextmanager
def loop_lock(
    paths: LoopPaths, *, timeout_sec: float = _LOCK_TIMEOUT_SEC
) -> Generator[None]:
    """Bounded exclusive advisory lock on the loop root (``goalloop.lock``).

    Serializes concurrent loop writers (e.g. two audit ingests racing) so
    appends can never interleave. The wait is bounded: after ``timeout_sec``
    a ValueError surfaces as a clean exit-2 validation error, never a hang.
    Without ``fcntl`` (non-POSIX) the write proceeds unlocked.
    """
    with paths.lock.open("a", encoding="utf-8") as handle:
        if _fcntl is not None:
            deadline = time.monotonic() + timeout_sec
            while True:
                try:
                    _fcntl.flock(handle.fileno(), _fcntl.LOCK_EX | _fcntl.LOCK_NB)
                    break
                except OSError as exc:
                    if time.monotonic() >= deadline:
                        raise ValueError(
                            f"Timed out after {timeout_sec:g}s waiting for "
                            f"{paths.lock}; another goalloop process may be "
                            "writing this loop."
                        ) from exc
                    time.sleep(_LOCK_RETRY_INTERVAL_SEC)
        try:
            yield
        finally:
            if _fcntl is not None:
                _fcntl.flock(handle.fileno(), _fcntl.LOCK_UN)


def load_charter(paths: LoopPaths) -> Charter:
    if not paths.charter.exists():
        raise ValueError(
            f"No goal loop found at {paths.root} (missing {CHARTER_FILENAME}); "
            "run goalloop init first."
        )
    text = paths.charter.read_text(encoding="utf-8")
    match = _FRONTMATTER_RE.match(text)
    if match is None:
        raise ValueError(f"{CHARTER_FILENAME} must start with YAML frontmatter.")
    try:
        raw = yaml.safe_load(match.group(1))
    except yaml.YAMLError as exc:
        raise ValueError(
            f"{CHARTER_FILENAME} frontmatter is not valid YAML: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{CHARTER_FILENAME} frontmatter must be a mapping.")
    payload = cast(dict[str, object], raw)
    name = str(payload.get("name", "")).strip()
    if not name:
        raise ValueError(f"{CHARTER_FILENAME} frontmatter requires a name.")
    raw_gates = payload.get("gates", [])
    if not isinstance(raw_gates, list) or not raw_gates:
        raise ValueError(
            f"{CHARTER_FILENAME} frontmatter requires a non-empty gates list."
        )
    for gate in cast(list[object], raw_gates):
        if not isinstance(gate, str) or not gate.strip():
            raise ValueError(
                f"{CHARTER_FILENAME} gates must be non-empty strings, got "
                f"{gate!r}. Quote YAML scalars that would parse as other "
                "types (e.g. 'true', 'no', '1')."
            )
    gates = tuple(cast(list[str], raw_gates))
    raw_timeout = payload.get("gate_timeout_sec")
    gate_timeout_sec: int | None = None
    if raw_timeout is not None:
        if (
            isinstance(raw_timeout, bool)
            or not isinstance(raw_timeout, int)
            or raw_timeout <= 0
        ):
            raise ValueError(
                f"{CHARTER_FILENAME} gate_timeout_sec must be a positive "
                f"integer (seconds), got {raw_timeout!r}."
            )
        try:
            # A locked contract must never carry a budget that cannot become
            # a finite float deadline (OverflowError at gate time otherwise).
            float(raw_timeout)
        except OverflowError:
            raise ValueError(
                f"{CHARTER_FILENAME} gate_timeout_sec must be a positive "
                f"integer (seconds) small enough for a finite float budget, "
                f"got {raw_timeout!r}."
            ) from None
        gate_timeout_sec = raw_timeout
    pins = _parse_charter_pins(payload.get("pins"))
    raw_tracker_locked = payload.get("tracker_locked", False)
    if not isinstance(raw_tracker_locked, bool):
        raise ValueError(
            f"{CHARTER_FILENAME} tracker_locked must be a boolean, "
            f"got {raw_tracker_locked!r}."
        )
    raw_audit = payload.get("audit")
    auditor: str | None = None
    max_rounds = 10
    convergence = "zero"
    countersign = False
    notes: str | None = None
    if raw_audit is not None:
        if not isinstance(raw_audit, dict):
            raise ValueError(f"{CHARTER_FILENAME} audit block must be a mapping.")
        audit_payload = cast(dict[str, object], raw_audit)
        unknown = sorted(set(audit_payload) - _AUDIT_KEYS)
        if unknown:
            # A typo here would silently weaken the audit policy; fail closed.
            raise ValueError(
                f"{CHARTER_FILENAME} audit block has unknown key: {unknown[0]}. "
                f"Known keys: {', '.join(sorted(_AUDIT_KEYS))}."
            )
        raw_auditor = audit_payload.get("auditor")
        if raw_auditor is not None and not isinstance(raw_auditor, str):
            raise ValueError(
                f"{CHARTER_FILENAME} audit.auditor must be a string command."
            )
        auditor = raw_auditor if raw_auditor else None
        raw_rounds = audit_payload.get("max_rounds", 10)
        if isinstance(raw_rounds, bool) or not isinstance(raw_rounds, int):
            raise ValueError(f"{CHARTER_FILENAME} audit.max_rounds must be an integer.")
        max_rounds = raw_rounds
        raw_convergence = audit_payload.get("convergence", "zero")
        if raw_convergence not in CONVERGENCE_POLICIES:
            raise ValueError(
                f"{CHARTER_FILENAME} audit.convergence must be one of "
                f"{sorted(CONVERGENCE_POLICIES)}."
            )
        convergence = str(raw_convergence)
        raw_countersign = audit_payload.get("countersign", False)
        if not isinstance(raw_countersign, bool):
            raise ValueError(
                f"{CHARTER_FILENAME} audit.countersign must be a boolean, "
                f"got {raw_countersign!r}."
            )
        countersign = raw_countersign
        raw_notes = audit_payload.get("notes")
        if raw_notes is not None:
            if not isinstance(raw_notes, str) or not raw_notes.strip():
                raise ValueError(
                    f"{CHARTER_FILENAME} audit.notes must be a non-empty string."
                )
            notes = raw_notes
    return Charter(
        name=name,
        gates=gates,
        gate_timeout_sec=gate_timeout_sec,
        auditor=auditor,
        max_audit_rounds=max_rounds,
        audit_convergence=convergence,
        audit_notes=notes,
        body=text[match.end() :],
        pins=pins,
        audit_countersign=countersign,
        tracker_locked=raw_tracker_locked,
    )


def _parse_charter_pins(raw_pins: object) -> tuple[tuple[str, str], ...]:
    """Parse the charter's optional top-level ``pins`` mapping, fail-closed.

    Keys must be non-empty loop-root-relative POSIX paths (absolute paths and
    ``..`` segments are rejected here; symlink escapes are caught at use time
    by :func:`pin_drift`, since parsing has no filesystem context). Values
    must be full 64-character lowercase sha256 hex digests of the file bytes.
    An empty mapping is rejected rather than read as "no pins" — a pins key
    that does not pin anything is ambiguous, never silently ignored.
    """
    if raw_pins is None:
        return ()
    if not isinstance(raw_pins, dict) or not raw_pins:
        raise ValueError(
            f"{CHARTER_FILENAME} pins must be a non-empty mapping of "
            "loop-root-relative path -> sha256 hex; remove the key to unpin."
        )
    entries: list[tuple[str, str]] = []
    for raw_path, raw_sha in cast(dict[object, object], raw_pins).items():
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError(
                f"{CHARTER_FILENAME} pin paths must be non-empty strings, "
                f"got {raw_path!r}."
            )
        parts = PurePosixPath(raw_path).parts
        if PurePosixPath(raw_path).is_absolute() or ".." in parts:
            raise ValueError(
                f"{CHARTER_FILENAME} pin path {raw_path!r} must be "
                "loop-root-relative without '..' segments."
            )
        if not isinstance(raw_sha, str) or not _PIN_SHA256_RE.match(raw_sha):
            raise ValueError(
                f"{CHARTER_FILENAME} pin for {raw_path!r} must be a "
                "64-character lowercase sha256 hex digest of the file "
                f"bytes, got {raw_sha!r}."
            )
        entries.append((raw_path, raw_sha))
    return tuple(sorted(entries))


def write_charter_pins(paths: LoopPaths, pins: Mapping[str, str] | None) -> None:
    """Replace (or with ``None``, remove) the charter's pins mapping.

    Only the YAML frontmatter is rewritten — the prose body is preserved
    byte-exact. YAML comments inside the frontmatter are not preserved by
    this rewrite (the mapping round-trips through ``yaml.safe_load`` /
    ``safe_dump``); goalloop-written frontmatter never carries any. The write
    itself is atomic; callers mutating loop state hold the loop lock.
    """
    text = paths.charter.read_text(encoding="utf-8")
    match = _FRONTMATTER_RE.match(text)
    if match is None:
        raise ValueError(f"{CHARTER_FILENAME} must start with YAML frontmatter.")
    raw = yaml.safe_load(match.group(1))
    if not isinstance(raw, dict):
        raise ValueError(f"{CHARTER_FILENAME} frontmatter must be a mapping.")
    frontmatter = cast(dict[str, Any], raw)
    if pins is None:
        frontmatter.pop("pins", None)
    else:
        frontmatter["pins"] = {path: pins[path] for path in sorted(pins)}
    rendered = yaml.safe_dump(frontmatter, sort_keys=False).strip()
    atomic_write_text(paths.charter, f"---\n{rendered}\n---\n{text[match.end() :]}")


def pin_drift(charter: Charter, paths: LoopPaths) -> list[dict[str, str | None]]:
    """Pinned files whose bytes no longer match the charter's recorded hashes.

    Pins are checked at the operator-named path, never at a resolved alias.
    Each entry is ``{"path", "expected", "actual"}`` where ``actual`` is
    ``None`` when the named file is missing — or when the named path is (or
    traverses) a symlink: a pin certifies a concrete file (lock refuses to
    create symlinked pins), so a pinned name that has become an indirection
    is drift even if the current target bytes match — the referent changed,
    fail-closed. Escaping symlinks are only the special case of that rule.
    """
    drifted: list[dict[str, str | None]] = []
    root = paths.root.resolve()
    for path, expected in charter.pins:
        candidate = root / PurePosixPath(path)
        actual: str | None = None
        if (
            candidate.is_file()
            and not candidate.is_symlink()
            and candidate.resolve() == candidate
        ):
            actual = hashlib.sha256(candidate.read_bytes()).hexdigest()
        if actual != expected:
            drifted.append({"path": path, "expected": expected, "actual": actual})
    return drifted


def load_requirements(paths: LoopPaths) -> list[Requirement]:
    if not paths.tracker.exists():
        raise ValueError(
            f"No goal loop tracker at {paths.tracker}; run goalloop init first."
        )
    rows: list[Requirement] = []
    for line in paths.tracker.read_text(encoding="utf-8").splitlines():
        if not line.lstrip().startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if tuple(cells) == _TRACKER_HEADER_CELLS:
            continue
        if all(cell and not set(cell) - {"-", ":"} for cell in cells):
            continue  # markdown alignment separator row
        if len(cells) != 5:
            raise ValueError(f"Tracker row must have 5 cells: {line!r}")
        if not REQUIREMENT_ID_RE.match(cells[0]):
            raise ValueError(
                f"Invalid requirement ID {cells[0]!r}: IDs must match "
                "<WAVE>-<NUMBER> like A-01 or R1-02 (uppercase wave token with "
                "optional trailing digits, a dash, then digits). Rows are never "
                "skipped silently — fix the ID or remove the row."
            )
        row = Requirement(
            requirement_id=cells[0],
            requirement=cells[1],
            verify=cells[2],
            status=cells[3],
            notes=cells[4],
        )
        if row.status not in VALID_STATUSES:
            raise ValueError(
                f"Invalid status {row.status!r} on {row.requirement_id}; "
                f"expected one of {sorted(VALID_STATUSES)}."
            )
        if row.status == "dropped" and not row.notes:
            raise ValueError(
                f"{row.requirement_id} is dropped without a reason in Notes."
            )
        rows.append(row)
    identifiers = [row.requirement_id for row in rows]
    duplicates = sorted({rid for rid in identifiers if identifiers.count(rid) > 1})
    if duplicates:
        raise ValueError(f"Duplicate requirement IDs: {', '.join(duplicates)}.")
    return rows


def waves_summary(rows: Iterable[Requirement]) -> list[dict[str, Any]]:
    waves: dict[str, list[Requirement]] = {}
    for row in rows:
        waves.setdefault(row.wave, []).append(row)
    return [
        {
            "wave": wave,
            "done": sum(1 for row in wave_rows if row.finished),
            "total": len(wave_rows),
            "pending": [
                {
                    "id": row.requirement_id,
                    "status": row.status,
                    "requirement": row.requirement,
                }
                for row in wave_rows
                if not row.finished
            ],
        }
        for wave, wave_rows in waves.items()
    ]


def parse_audit_rounds(text: str) -> list[AuditRound]:
    """Tolerant audit-log parse: rounds in file order, duplicates included.

    ``goalloop repair`` uses this to diagnose corrupted logs; every other
    reader goes through :func:`load_audit_rounds`, which rejects duplicate
    round numbers (a duplicate would silently double-count convergence).
    """
    rounds: list[AuditRound] = []
    current: AuditRound | None = None
    for line in text.splitlines():
        round_match = _AUDIT_ROUND_RE.match(line)
        if round_match:
            current = AuditRound(
                number=int(round_match.group(1)),
                findings_digest=round_match.group(2),
            )
            rounds.append(current)
            continue
        if current is None:
            continue
        confirmed = re.match(
            r"^- CONFIRMED \[([A-Z]+\d*-\d+)\](?:\s+\((critical|major|minor)\))?",
            line,
        )
        if confirmed:
            current.confirmed_ids.append(confirmed.group(1))
            current.confirmed_severities.append(
                confirmed.group(2) or DEFAULT_FINDING_SEVERITY
            )
            continue
        refuted = re.match(r"^- REFUTED (.+?):", line)
        if refuted:
            current.refuted_titles.append(refuted.group(1))
            continue
        if re.match(r"^- COUNTERSIGNED (.+)", line):
            current.countersigned = True
            continue
        if re.match(r"^- CONTESTED (.+)", line):
            current.contested = True
    return rounds


def load_audit_rounds(paths: LoopPaths) -> list[AuditRound]:
    if not paths.audit.exists():
        return []
    rounds = parse_audit_rounds(paths.audit.read_text(encoding="utf-8"))
    numbers = [item.number for item in rounds]
    duplicates = sorted({n for n in numbers if numbers.count(n) > 1})
    if duplicates:
        raise ValueError(
            f"{AUDIT_FILENAME} contains duplicate round sections: "
            f"{', '.join(str(n) for n in duplicates)}. A duplicate round "
            "would silently double-count convergence; run "
            "goalloop repair --apply to merge them."
        )
    # Round numbers must be exactly 1, 2, 3, ... in file order. The CLI
    # writer derives each round number as len(rounds)+1, so every log it
    # ever wrote is contiguous-from-1; only hand-mangled or race-corrupted
    # logs fail here. Convergence reads only the LAST round, so a forged
    # out-of-sequence header (e.g. an empty "## Round 99") would otherwise
    # silently converge any policy.
    previous = 0
    for item in rounds:
        if item.number != previous + 1:
            raise ValueError(
                f"{AUDIT_FILENAME} rounds must be contiguous starting at "
                f"Round 1; found Round {item.number} after Round {previous}. "
                "The audit log is append-only and written only by goalloop "
                "audit ingest — repair the file by hand and re-run."
            )
        previous = item.number
    return rounds


def event_timestamp() -> str:
    """ISO-8601 UTC timestamp stamped on history and audit provenance."""
    return datetime.now(tz=UTC).isoformat()


def reject_line_boundary_chars(label: str, value: str) -> None:
    """Fail closed if ``value`` carries any character the audit log treats as a
    line boundary.

    The audit log is a single-line-per-record grammar parsed with
    ``str.splitlines()``, which honors far more than ``\\n``/``\\r`` (see
    :data:`LINE_BOUNDARY_CHARS`). Any of those embedded in a value that reaches
    a log line — a finding title/evidence, or the actor in a round header —
    would inject a synthetic ``## Round N`` or ``- COUNTERSIGNED`` line and
    forge convergence. Callers screen ``\\n``/``\\r`` (and ``|``) separately;
    this closes the residual boundary set with a validation error.
    """
    for boundary in ("\n", "\r", *LINE_BOUNDARY_CHARS):
        if boundary in value:
            raise ValueError(
                f"{label} must not contain line/paragraph separators or other "
                "control characters that split lines (U+000A/000B/000C/000D/"
                "001C-001E/0085/2028/2029); they would inject audit-log lines: "
                f"{value!r}"
            )


def event_actor() -> str:
    """Who is driving the loop: GOALLOOP_ACTOR, else USER, else 'unknown'.

    The value is interpolated verbatim into the audit-log round header
    (``… by <actor>``) and stamped on history events, so an attacker-controlled
    ``GOALLOOP_ACTOR`` carrying a line boundary could forge a ``## Round N`` or
    ``- COUNTERSIGNED`` line. We fail closed on the whole boundary set — an
    actor is a short identifier and never legitimately contains one.
    """
    actor = os.environ.get(ACTOR_ENV) or os.environ.get("USER") or "unknown"
    reject_line_boundary_chars("actor", actor)
    return actor


def audit_findings_digest(
    confirmed: Sequence[Mapping[str, str | None]],
    refuted: Sequence[Mapping[str, str | None]],
) -> str:
    """Canonical digest of a triaged findings set (order-sensitive).

    Ingesting the same findings file twice yields the same digest, which is
    how a complete re-run (or a crash-interrupted one) is recognized instead
    of being duplicated as a fresh round.
    """
    canonical = json.dumps(
        {
            "confirmed": [dict(item) for item in confirmed],
            "refuted": [dict(item) for item in refuted],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def findings_digest_matches(digest: str, recorded: str | None) -> bool:
    """Whether a full findings digest matches a recorded round-header digest.

    Headers carry a truncated digest; legacy rounds carry none and never
    match (their re-ingest semantics are unchanged).
    """
    if recorded is None or len(recorded) < _FINDINGS_DIGEST_HEADER_LEN:
        return False
    return digest.startswith(recorded)


def audit_round_header(round_number: int, findings_digest: str) -> str:
    """The audit-log round header: number, findings digest, ts, actor."""
    return (
        f"## Round {round_number} — findings "
        f"{findings_digest[:_FINDINGS_DIGEST_HEADER_LEN]} — "
        f"{event_timestamp()} by {event_actor()}"
    )


def audit_round_section(round_number: int, rows: Iterable[Requirement]) -> list[str]:
    """Reconstruct an audit-log round section from its tracker wave rows.

    Used by ``goalloop repair`` when a crash left a tracker wave without its
    audit round: titles/evidence live on the rows, severity in their Notes.
    Refuted lines are not recoverable (they never reach the tracker), and no
    findings digest is synthesized — a wrong digest is worse than none.
    """
    lines = [f"## Round {round_number}", ""]
    for row in rows:
        severity_match = _NOTES_SEVERITY_RE.search(row.notes)
        severity_note = f" ({severity_match.group(1)})" if severity_match else ""
        lines.append(
            f"- CONFIRMED [{row.requirement_id}]{severity_note} "
            f"{row.requirement}: {row.verify}"
        )
    return lines


def rebuild_audit_log(text: str, reconstructed: Mapping[int, list[str]]) -> str:
    """Rebuild an audit log: merge duplicate round sections, insert missing ones.

    Duplicate ``## Round N`` sections keep the first header and concatenate
    their bodies; ``reconstructed`` sections (round number -> lines) replace or
    add whole rounds. Sections are emitted in round order.
    """
    preamble: list[str] = []
    sections: dict[int, list[str]] = {}
    current: list[str] | None = None
    for line in text.splitlines():
        round_match = _AUDIT_ROUND_RE.match(line)
        if round_match:
            number = int(round_match.group(1))
            if number in sections:
                current = sections[number]  # merge: drop the duplicate header
            else:
                current = [line]
                sections[number] = current
            continue
        (preamble if current is None else current).append(line)
    for number, lines in reconstructed.items():
        sections[number] = list(lines)
    pieces = list(preamble)
    for number in sorted(sections):
        if pieces and pieces[-1].strip():
            pieces.append("")
        pieces.extend(sections[number])
    return "\n".join(pieces) + "\n"


def contract_digest(charter: Charter) -> str:
    """Digest of the charter's semantic contract (name, gates, audit policy).

    The prose body is deliberately excluded: it may evolve freely, but changing
    the definition of green mid-loop must be an explicit, recorded act.
    """
    audit_payload: dict[str, Any] | None = None
    if charter.audit_enabled:
        audit_payload = {
            "auditor": charter.auditor,
            "max_rounds": charter.max_audit_rounds,
        }
        # Non-default policy fields join the digest only when set, so loops
        # locked before these keys existed keep their digests; changing a
        # policy is still always a recorded drift + re-lock.
        if charter.audit_convergence != "zero":
            audit_payload["convergence"] = charter.audit_convergence
        if charter.audit_countersign:
            audit_payload["countersign"] = True
        if charter.audit_notes is not None:
            audit_payload["notes"] = charter.audit_notes
    payload: dict[str, Any] = {
        "audit": audit_payload,
        "gates": list(charter.gates),
        "name": charter.name,
    }
    # Same only-when-set rule: charters locked before gate_timeout_sec existed
    # keep bit-identical digests, and adding the key to a locked charter is a
    # recorded drift + re-lock, never a silent change.
    if charter.gate_timeout_sec is not None:
        payload["gate_timeout_sec"] = charter.gate_timeout_sec
    # Same only-when-set rule again: pins join the digest only when declared,
    # so charters locked before referent pinning existed keep bit-identical
    # digests; adding, editing, or removing pins on a locked charter is a
    # recorded drift + re-lock, never a silent change.
    if charter.pins:
        payload["pins"] = {path: sha for path, sha in charter.pins}
    # Same only-when-set rule: the tracker-lock FLAG joins the digest only
    # when enabled (toggling it is recorded drift + re-lock). The tracker
    # CONTENT never enters the digest — the baseline lives in history — so
    # legitimate CLI row flips and audit R-waves never drift the contract.
    if charter.tracker_locked:
        payload["tracker_locked"] = True
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def effective_gate_timeout_sec(charter: Charter) -> float:
    """The wall-clock budget each charter gate runs under.

    A charter-carried ``gate_timeout_sec`` wins — it is part of the locked
    contract. When unset, the environmental ``GOALLOOP_GATE_TIMEOUT_SEC``
    applies (digest-neutral), falling back to ``DEFAULT_GATE_TIMEOUT_SEC``.
    Invalid env values (unparseable, non-positive, non-finite, empty) fall
    back to the default so a bad environment can never disable the bound —
    ``nan`` and ``inf`` are rejected explicitly because a NaN or infinite
    deadline never fires.
    """
    if charter.gate_timeout_sec is not None:
        return float(charter.gate_timeout_sec)
    raw = os.environ.get(GATE_TIMEOUT_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_GATE_TIMEOUT_SEC
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_GATE_TIMEOUT_SEC
    if not math.isfinite(value) or value <= 0.0:
        return DEFAULT_GATE_TIMEOUT_SEC
    return value


def decoded_stream(raw: object) -> str:
    """Decode a subprocess stream that may be str, bytes, or None.

    The shared gate runner (``goalloop.proc``) captures raw bytes and
    ``subprocess.TimeoutExpired`` carries partial output as bytes (or None);
    replace-decoding keeps a usable output tail even when a killed gate was
    cut mid UTF-8 sequence.
    """
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    if isinstance(raw, str):
        return raw
    return ""


def load_history_events(
    paths: LoopPaths,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse the history JSONL, quarantining corrupt lines instead of raising.

    Returns ``(events, quarantined)`` where each quarantined entry is
    ``{"line": <1-indexed line number>, "error": <str>}``. A line is
    quarantined when ``json.loads`` fails or when the parsed value is not a
    mapping; blank lines are skipped silently (they carry no event). One
    corrupt byte must never brick every command that reads contract state —
    the loop stays drivable while the damage is recorded, never silent.
    """
    events: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    if not paths.history.exists():
        return events, quarantined
    lines = paths.history.read_text(encoding="utf-8").splitlines()
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            parsed: object = json.loads(line)
        except json.JSONDecodeError as exc:
            quarantined.append({"line": line_number, "error": str(exc)})
            continue
        if not isinstance(parsed, dict):
            quarantined.append(
                {
                    "line": line_number,
                    "error": "history event must be a JSON object, got "
                    f"{type(parsed).__name__}",
                }
            )
            continue
        events.append(cast(dict[str, Any], parsed))
    return events, quarantined


def locked_digest_from_events(events: Iterable[Mapping[str, Any]]) -> str | None:
    """The most recently locked contract digest among parsed history events."""
    locked: str | None = None
    for event in events:
        if event.get("event") in {"init", "lock"} and "contract_digest" in event:
            locked = str(event["contract_digest"])
    return locked


def locked_contract_digest(paths: LoopPaths) -> str | None:
    """The most recently locked contract digest (init or explicit lock event).

    Corrupt history lines are quarantined by :func:`load_history_events`, so
    the surviving init/lock events still enforce drift.
    """
    events, _ = load_history_events(paths)
    return locked_digest_from_events(events)


def tracker_file_digest(paths: LoopPaths) -> str:
    """sha256 hex of the tracker file bytes — the tracker-lock baseline unit."""
    return hashlib.sha256(paths.tracker.read_bytes()).hexdigest()


def last_tracker_digest(events: Iterable[Mapping[str, Any]]) -> str | None:
    """The most recent ``tracker_digest`` recorded among history events.

    Every CLI tracker mutation (init scaffold, audit ingest, the row verbs)
    and the explicit ``tracker_accept`` act record one, so under the opt-in
    tracker lock only out-of-band edits diverge from this baseline. ``None``
    on legacy loops whose history predates tracker digests.
    """
    digest: str | None = None
    for event in events:
        if "tracker_digest" in event:
            digest = str(event["tracker_digest"])
    return digest


def round_satisfies_policy(charter: Charter, audit_round: AuditRound) -> bool:
    """Whether one completed round satisfies the convergence policy.

    Policy "zero" (default): the round confirmed nothing new. Policy
    "no_major": the round confirmed nothing of blocking severity — a
    minor-only round converges (the lesson of large surfaces, where a
    max-effort auditor can surface esoteric minor findings indefinitely).
    Unlabeled findings count as DEFAULT_FINDING_SEVERITY (major).
    """
    if charter.audit_convergence == "no_major":
        return not any(
            severity in BLOCKING_SEVERITIES
            for severity in audit_round.confirmed_severities
        )
    return not audit_round.confirmed_ids


def audit_converged(charter: Charter, rounds: list[AuditRound]) -> bool:
    """Whether the audit has converged: the last completed round satisfies
    the convergence policy — and, when the charter requires countersigned
    convergence, the auditor has countersigned that round's refutations
    (a contested round can never converge; the auditor's new evidence
    enters the normal next-round cycle instead).
    """
    if not charter.audit_enabled:
        return True
    if not rounds:
        return False
    last = rounds[-1]
    if not round_satisfies_policy(charter, last):
        return False
    if charter.audit_countersign:
        return last.countersigned and not last.contested
    return True


def countersign_pending(charter: Charter, rounds: list[AuditRound]) -> bool:
    """Whether the loop is waiting on the auditor's countersign: countersign
    is required, the last round would converge under the policy, and the
    auditor has neither countersigned nor contested it yet.
    """
    if not (charter.audit_enabled and charter.audit_countersign) or not rounds:
        return False
    last = rounds[-1]
    return (
        round_satisfies_policy(charter, last)
        and not last.countersigned
        and not last.contested
    )


def last_audit_round_section(text: str) -> str:
    """The last ``## Round N`` section of an audit log, header included.

    Used by the countersign prompt to embed the would-converge round —
    its refutations and any minor-only confirmations — for the auditor's
    review. Empty when the log contains no round headers.
    """
    lines = text.splitlines()
    start: int | None = None
    for index, line in enumerate(lines):
        if _AUDIT_ROUND_RE.match(line):
            start = index
    if start is None:
        return ""
    return "\n".join(lines[start:]).strip()


def append_history(
    paths: LoopPaths, event: Mapping[str, Any], *, lock: bool = True
) -> None:
    """Append one JSONL history event, stamping ``ts`` and ``actor``.

    The stamps use setdefault semantics — a caller that already supplied them
    wins. ``lock=False`` is for callers already holding the loop lock: flock
    on a second descriptor for the same file conflicts even within one
    process, so re-acquiring would deadlock until the bounded timeout.
    """
    payload = dict(event)
    payload.setdefault("ts", event_timestamp())
    payload.setdefault("actor", event_actor())
    line = json.dumps(payload, sort_keys=True) + "\n"
    if lock:
        with loop_lock(paths), paths.history.open("a", encoding="utf-8") as handle:
            handle.write(line)
        return
    with paths.history.open("a", encoding="utf-8") as handle:
        handle.write(line)


def render_tracker_row(row: Requirement) -> str:
    return (
        f"| {row.requirement_id} | {row.requirement} | {row.verify} "
        f"| {row.status} | {row.notes} |"
    )


def charter_template(
    name: str,
    gates: Iterable[str],
    auditor: str | None,
    max_audit_rounds: int,
    audit_convergence: str = "zero",
    gate_timeout_sec: int | None = None,
    audit_countersign: bool = False,
) -> str:
    frontmatter: dict[str, Any] = {
        "name": name,
        "gates": list(gates),
    }
    if gate_timeout_sec is not None:
        frontmatter["gate_timeout_sec"] = gate_timeout_sec
    if auditor:
        audit_block: dict[str, Any] = {
            "auditor": auditor,
            "max_rounds": max_audit_rounds,
        }
        if audit_convergence != "zero":
            audit_block["convergence"] = audit_convergence
        if audit_countersign:
            audit_block["countersign"] = True
        frontmatter["audit"] = audit_block
    rendered = yaml.safe_dump(frontmatter, sort_keys=False).strip()
    return f"""---
{rendered}
---

# Charter: {name}

State the goal to the bar of a good goal definition: a concrete outcome, the
evidence that proves it, measurable thresholds, explicit scope bounds, and
stop conditions that end the loop early.

## Outcome

<what will exist when this loop is done>

## Evidence

<which artifacts/tests/checks prove it — the tracker's Verify column cites these>

## Scope bounds

<what is explicitly out of scope>

## Stop conditions

<hard blockers that end the loop and escalate to a human instead of iterating>
"""


def tracker_template(name: str) -> str:
    return f"""# {name} — requirements tracker

Single source of execution state for this goal loop. Every row is a checkable
requirement. `goalloop goal` exits 0 only when every row is `done` (or
`dropped` with a reason in Notes), every charter gate passes, and — when an
auditor is configured — the adversarial audit has converged.

Status vocabulary: `todo` | `doing` | `done` | `blocked` | `dropped`.

Checkpoint protocol: work lands in small clusters; each cluster is committed
only when its verification is green, flipping its rows to `done` in the same
commit. On interruption, resume from this file.

## Wave A — <title>

| ID | Requirement | Verify | Status | Notes |
| --- | --- | --- | --- | --- |
| A-01 | <first requirement> | <deterministic verification> | todo | |
"""


HANDOFF_PROTOCOL: Final = """\
You are continuing a goal loop. Protocol:
1. Read the tracker below — it is the single source of execution state.
2. Pick the next small cluster of pending rows (prefer one wave at a time).
3. Implement, then run each row's verification, then run the charter gates
   capturing REAL exit codes (never pipe a gate into tail/head — that masks
   the exit code).
4. Commit the cluster with the tracker rows flipped to done in the SAME
   commit. Small clusters: an interruption should never lose more than one.
5. When all rows are done, run `goalloop goal`. If an auditor is configured,
   run the audit phase (`goalloop audit prompt`, triage findings by attempting
   reproduction, `goalloop audit ingest`) until it converges.
6. Stop conditions from the charter override everything: on a hard blocker,
   record it in the tracker Notes and escalate instead of iterating.
"""


AUDIT_PROMPT_TEMPLATE: Final = """\
You are an independent auditor for the goal loop "{name}". The implementing
agent believes the work is complete. Your job is to refute that.

Audit the repository at the current working directory, read-only. The charter
and requirement tracker follow. For every problem you believe you found, you
MUST attempt reproduction (run the failing case, cite exact file:line, show
the wrong output) — unreproduced suspicions must be labeled as such.

Do not re-raise previously refuted findings (the refutation log follows); if
you disagree with a refutation, present NEW evidence.

Output STRICT JSON only, matching:
{{"findings": [{{"title": str, "severity": "critical|major|minor",
"claim": str, "reproduction": str, "files": [str]}}], "summary": str}}

An empty findings list is a valid and welcome answer if the work holds up.

--- CHARTER ---
{charter}

--- TRACKER ---
{tracker}

--- PRIOR REFUTATIONS ---
{refutations}
"""


COUNTERSIGN_PROMPT_TEMPLATE: Final = """\
You are the independent auditor for the goal loop "{name}". Round {round}
of the adversarial audit satisfies the convergence policy, but this loop's
charter requires your countersign before the audit converges.

Review the round below — every REFUTED line is the implementor's triage
verdict on a finding you raised, and any CONFIRMED lines are non-blocking
under the policy — then answer STRICT JSON only, matching:
{{"verdict": "countersign"|"contest", "statement": str}}

- "countersign" means you accept the refutations and have nothing new to
  raise: the audit converges.
- "contest" means you reject at least one refutation or hold NEW evidence.
  State why here; the evidence itself then enters the normal next audit
  round (goalloop audit prompt / goalloop audit ingest). A contested round
  can never converge.

The statement must be a non-empty single line without '|' characters.

--- ROUND {round} ---
{round_section}
"""
