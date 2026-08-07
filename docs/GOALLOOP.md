# goalloop: deterministic goal loops for agent harnesses

`goalloop` turns a long implementation effort into a resumable, auditable
loop that any agent harness — Claude Code, Codex, pi — or a human can drive.
It generalizes the loop architecture that shipped clankerprof v2 (71
requirements, 21 gate-verified commits across 9 interrupted sessions) into a
host-neutral subpackage.

The design bet: the loop state must live in **plain files**, not in any
harness. A harness contributes only two things — a way to re-invoke the agent
(scheduler, stop-hook, supervisor turn) and a prompt for each iteration. Both
are commodity; the contract below is the durable part. For how this posture
compares with the harness-native goal modes (Codex `/goal`, Claude Code
`/goal`), see [`docs/GOAL_WITH_RECEIPTS.md`](GOAL_WITH_RECEIPTS.md).

Install: inside the monorepo, `goalloop` ships with the `autoclanker` dev
environment (`./bin/dev setup`). It also builds as a standalone distribution
whose only third-party dependency is PyYAML — `./bin/dev build-goalloop`
emits `dist/goalloop-<version>-py3-none-any.whl`, installable anywhere with
`pip install dist/goalloop-*.whl`. Versions are lockstep with the monorepo;
the release checklist (including the PyPI name-availability caveat) is in
[`docs/RELEASING.md`](RELEASING.md).

## Files at the loop root

| File | Role |
| --- | --- |
| `goalloop.charter.md` | The goal definition: YAML frontmatter (`name`, `gates`, optional top-level `gate_timeout_sec` — a positive integer per-gate wall-clock budget in seconds — optional top-level `pins` — a mapping of loop-root-relative POSIX path → 64-char lowercase sha256 hex of the file bytes, normally written by `goalloop lock --pin-files` — optional top-level `tracker_locked: true` enabling the opt-in tracker lock (below), and optional `audit: {auditor, max_rounds, convergence, countersign, notes}`) plus an Outcome / Evidence / Scope bounds / Stop conditions body. Unknown audit keys are a validation error — a typo must never silently weaken the audit policy — malformed pins (non-mapping, empty mapping, absolute or `..` paths, non-hex values) fail closed the same way, and a non-boolean `tracker_locked` is rejected too. |
| `goalloop.tracker.md` | Single source of execution state: wave-grouped requirement rows `| ID | Requirement | Verify | Status | Notes |`. IDs must match `<WAVE>-<NUMBER>` (uppercase wave token with optional trailing digits, dash, digits — e.g. `A-01`, `B2-03`, `R1-02`); malformed IDs are a hard error, never silently skipped, and `R<N>` waves are reserved for audit ingestion. Status vocabulary: `todo`, `doing`, `done`, `blocked`, `dropped` (dropped requires a reason in Notes). Duplicate IDs are rejected. Mutate rows either by hand or through the `goalloop row` verbs (which validate cells and record stamped provenance events); under the opt-in tracker lock, the verbs are the only mutation surface that keeps `goal` green. |
| `goalloop.audit.md` | Append-only adversarial audit log: `## Round N` sections with `- CONFIRMED [R<N>-XX] …` and `- REFUTED <title>: <proof>` lines. Headers written by `audit ingest` carry provenance — `## Round N — findings sha256:<12 hex> — <ts> by <actor>` — where the truncated findings digest is the idempotency key; legacy plain `## Round N` headers still parse. Duplicate round numbers are a hard error (they would double-count convergence); `goalloop repair --apply` merges them. Round sections must be contiguous from 1 (`1, 2, 3, …` in file order); violations are validation errors — convergence reads only the last round, so a hand-appended out-of-sequence section (e.g. an empty `## Round 99`) would otherwise silently converge any policy. Every log the CLI ever wrote is contiguous by construction, so no legitimate legacy log can fail this check. Residual, stated honestly: a *contiguous* forged round written directly into the file by a local actor with `\n` newlines (a hand-typed `## Round N+1`) is not detectable by parsing alone — the trust boundary is the filesystem (see below). What is *not* a residual, and is defended: no untrusted string a role hands the CLI can auto-inject such a line. Finding titles/evidence, the countersign statement, and the `GOALLOOP_ACTOR` interpolated into a round header are all rejected (exit 2) when they carry `|` or *any* character `str.splitlines()` treats as a line boundary — `\n`, `\r`, U+000B/000C, U+001C–U+001E, U+0085 (NEL), U+2028, U+2029 — because the parsers split on `splitlines()`, so an embedded separator in a title or actor would otherwise fabricate a `## Round N` or `- COUNTERSIGNED` line and forge convergence with no verdict file. When the charter sets `audit.countersign: true`, a would-converge round's section additionally carries the auditor's verdict as a `- COUNTERSIGNED <statement>` or `- CONTESTED <statement>` line (written by `goalloop audit countersign`, and recorded as a hash-provenanced `audit_countersign` history event); legacy logs never contain these lines and parse unchanged — and since a countersign is only required when the charter says so, every existing loop's convergence semantics are untouched. |
| `goalloop.history.jsonl` | Append-only JSONL event stream: `init`, `lock`, `gate`, `goal`, `audit_ingest`, `audit_countersign`, `row_add`, `row_edit`, `row_drop`, `tracker_accept`. Every event is stamped with `ts` (ISO-8601 UTC) and `actor` (the `GOALLOOP_ACTOR` environment variable, else `USER`, else `unknown`); `goal` events record every exit path with a `reason` (`contract drifted` \| `contract lock evidence unverifiable (history corrupted)` \| `pinned file drifted` \| `tracker hand-edited while locked` \| `tracker has no requirements` \| `requirements pending` \| `audit not converged` \| `goal met` \| `gate failed` \| the post-gate recheck blocks `charter unparseable after gates ran`, `contract lock evidence unverifiable (history corrupted)`, `contract drifted while gates ran`, `pinned file drifted while gates ran`, `requirements pending after gates ran`, `tracker emptied while gates ran`, `tracker unparseable after gates ran`, `tracker hand-edited while gates ran`, and `audit unconverged after gates ran`), written before the verdict is printed so a crash cannot lose the record; events reconstructed by `repair` carry `repaired: true`. Events that mutate the tracker (`init`, `audit_ingest`, the `row_*` verbs) and the explicit `tracker_accept` act additionally record `tracker_digest` — the sha256 of the tracker file bytes after the write — the most recent of which is the tracker-lock baseline; `row_*` events also carry the `changes` mapping of edited fields. Malformed lines (unparseable JSON, or valid JSON that is not an object) are quarantined and reported in every status/gate/goal payload (`contract.history_quarantined`, 1-indexed line numbers), never fatal — the tracker, not history, is the execution source of truth, and the surviving init/lock events still enforce contract drift. When quarantined lines exist and NO init/lock event survives, "not drifted" is unverifiable (the quarantined line may be the lock record itself), so `goal` — pre-gate and in the post-gate recheck — blocks with exit 3, reason `contract lock evidence unverifiable (history corrupted)`, instead of certifying a charter nobody can prove was ever locked; `status` and `gate` keep reporting without blocking, and genuinely never-locked loops (no quarantined lines) are unaffected. |
| `goalloop.lock` | Advisory lock file (`flock`, bounded 10s wait) serializing concurrent loop writers — e.g. two audit ingests racing. Created on demand; add it to `.gitignore`; safe to delete when no goalloop process is running. |

## Commands

All commands are non-interactive, take `--root` (default `.`), print JSON to
stdout (except `handoff` and `audit prompt`, whose text output is the
artifact), and use exit codes: 0 success; 1 `assert` not met; 2 validation
error; 3 `goal` blocked by loop state — before any gate ran (contract
drifted, pinned file drifted, tracker hand-edited while locked, tracker has
no requirements, requirements pending, audit not converged) or by the
post-gate recheck of the same inputs from fresh disk state after all gates
pass (see `goalloop goal` below); gate
exit codes propagate verbatim through both `gate` and `goal`. Because a gate
may itself exit 2 or 3, the exit code is a best-effort classification and the
JSON payload is authoritative: validation errors emit `{"ok": false, "error":
…}` on stderr; structural blocks emit `{"ok": false, "reason": …}` on stdout
with a reason other than `gate failed`; gate failures emit reason
`gate failed` with a `results` array. Exit 0 = done remains the only contract
harness drivers rely on. For example, a `clankerprof compare` gate that finds
a regression fails the gate with code 5 (propagated verbatim), distinguishable
from a malformed-report validation failure (2). Also available as
`autoclanker goalloop …`.

- `goalloop init --name N [--gate CMD]... [--gate-timeout-sec S] [--auditor CMD]
  [--max-audit-rounds K] [--audit-convergence zero|no_major]
  [--audit-countersign]`
  — scaffold the charter and tracker; refuses to overwrite an existing loop.
  `K` defaults to 10: audits should run as long as needed for convergence,
  with the cap as a runaway backstop rather than an expected stop.
  `--max-audit-rounds`, `--audit-convergence`, and `--audit-countersign`
  require `--auditor`: passing
  any without one is a validation error (exit 2, nothing written) — the
  audit block exists only when an auditor is configured, so the flags would
  otherwise be silently dropped and the audit left vacuously converged.
  `--audit-countersign` writes `audit.countersign: true`, enabling
  countersigned convergence (below).
- `goalloop status` — progress summary: per-wave done/total with pending rows,
  gates, audit state.
- `goalloop assert ID_OR_WAVE...` — exit 1 unless the named rows/waves are
  finished; selectors matching no row or wave also fail (reported under
  `unknown`), so typos never pass vacuously. For wiring partial milestones
  into scripts.
- `goalloop row add ID --requirement TEXT --verify TEXT [--status S]
  [--notes TEXT]` / `goalloop row edit ID [--status S] [--requirement TEXT]
  [--verify TEXT] [--notes TEXT]` / `goalloop row drop ID --reason TEXT` —
  tracker row mutation verbs, so the tracker file is not the only mutation
  surface. `add` takes an explicit full ID (no auto-numbering; deterministic),
  rejects IDs in reserved `R<N>` waves (those are written only by audit
  ingest) and duplicates, and inserts the rendered row after its wave's last
  row — or appends a new `## Wave <W> — added via goalloop row` section in
  the audit-ingest style. `edit` requires at least one field flag and
  rewrites exactly the row's line; every other tracker byte (operator prose
  included) is preserved verbatim. `drop` is sugar for
  `edit --status dropped --notes REASON` with a required non-empty reason.
  All three validate cells fail-closed **before anything touches disk** (no
  `|`, and none of the characters `str.splitlines()` treats as a line
  boundary — `\n`/`\r` plus U+000B/000C, U+001C–001E, NEL, U+2028/2029,
  any of which would split the rendered row into a corrupt physical line; a
  row set to `dropped` needs a reason), re-parse the tracker after the write
  as proof it is still valid, run under the loop lock, and append a stamped
  `row_add` / `row_edit` / `row_drop` history event carrying the field
  `changes` and the
  post-mutation `tracker_digest`. The verbs mutate the tracker, which is
  deliberately outside the contract digest — row mutations never drift the
  locked contract.
- `goalloop gate` — run the charter gates in order, capturing each real exit
  code and output tail; stops at the first failure and propagates its code.
  Every gate runs under a wall-clock budget: the charter's `gate_timeout_sec`
  when set, else the `GOALLOOP_GATE_TIMEOUT_SEC` environment variable (invalid
  or non-finite values fall back to the default — a `nan`/`inf` deadline would
  never fire), else 3600 seconds. A gate that exceeds the budget is killed —
  each gate runs as the leader of its own process group (POSIX session), so
  the kill takes every descendant the gate spawned with it, not just the
  shell, except a descendant that itself escaped into a new session via
  `setsid()`: such escapees are the known residual, bounded only by the
  runner's post-kill pipe drain — and reported with
  `"timed_out": true` and exit code 124 (the coreutils `timeout` convention) —
  the single exception to verbatim exit-code propagation, since a killed gate
  has no exit code of its own. The same budget and convention apply wherever
  gates run, including `goalloop goal`. Every run appends a `gate` history
  event (`ok`, `exit_code`, plus the ts/actor stamps).
- `goalloop lock [--pin-files PATH ... | --clear-pins] [--accept-tracker]` —
  record the current
  charter contract digest (sha256 over name, gates, gate timeout, audit
  policy, the tracker-lock flag, and any pinned file hashes — the prose body
  is excluded) as the
  locked definition of done. `init` locks automatically; after any
  intentional contract edit, re-lock. This mirrors the bayes-layer eval
  contract: eval results with a mismatched contract are rejected, and here a
  drifted contract blocks `goal` until re-locked — moving the goalposts
  mid-loop is always an explicit, history-recorded act. `--pin-files`
  replaces the charter's entire `pins` manifest with the named
  loop-root-relative files (hashed at lock time; the lock history event
  records the pins as provenance); `--clear-pins` removes it. Pins are
  keyed on the operator-supplied name (lexically normalized), never on its
  filesystem resolution. Absolute paths, `..` segments, and missing files
  are validation errors, and a pin path that is (or traverses) a symlink
  fails closed too — the error names the symlink and its target: a byte pin
  certifies a concrete file, so pin the symlink's target instead (exit 2,
  nothing written, in every case). Rewriting the pins re-renders the
  charter frontmatter (YAML comments there are not preserved; the prose body
  is byte-exact). `--accept-tracker` (combinable with the pin flags)
  additionally records the current tracker digest as the accepted
  tracker-lock baseline: a stamped `tracker_accept` history event appended
  before the lock event, in the same lock transaction — the explicit,
  recorded act for accepting a hand edit under `tracker_locked: true`. The
  tracker must parse before it can be accepted.
- `goalloop goal` — the completion check. Exit 0 only when: the charter
  contract has not drifted from its lock, AND no pinned file has drifted
  from its recorded hash, AND — when the charter sets `tracker_locked:
  true` — the tracker's bytes match the last recorded baseline digest,
  AND the tracker has at least one
  row with every row `done` or `dropped`-with-reason, AND (if an auditor is
  configured) the audit has converged, AND every gate passes. Structural
  blocks (drift, pin drift, a hand-edited locked tracker, empty tracker,
  pending rows, unconverged audit)
  exit 3;
  a failing gate propagates its own exit code verbatim, with the JSON
  `reason` field as the authoritative discriminator. An empty tracker is a
  block, never a vacuous pass — zero rows must not read as "goal met".
  Contract-drift honesty extends to destroyed evidence: when the history
  carries quarantined (corrupt) lines and no init/lock event survives them,
  `goal` blocks with exit 3, reason `contract lock evidence unverifiable
  (history corrupted)` — a missing locked digest is only treated as
  "never locked" when the history is fully readable (no quarantine), so one
  corrupt byte can never launder a weakened charter past the drift check.
  Because gates are arbitrary shell commands running outside the loop lock
  (a gate may legitimately invoke goalloop verbs, which take it), a passing
  gate run is followed by a **post-gate recheck**: the verdict inputs — the
  charter itself (re-read fresh; an unparseable charter blocks), contract
  drift against the locked digest, pin drift, the tracker-lock baseline,
  tracker parseability and non-emptiness, pending rows, and audit
  convergence — are re-read from fresh disk state under the loop lock
  before "goal met" is recorded, with the tracker-lock and audit rechecks
  driven by the fresh charter, never the pre-gate snapshot. A mid-gate
  change (a gate side effect or a concurrent writer) blocks with exit 3 and
  a reason naming it (`charter unparseable after gates ran`, `contract
  lock evidence unverifiable (history corrupted)`, `contract
  drifted while gates ran`, `pinned file drifted while gates ran`,
  `requirements pending after gates ran`, `tracker emptied while gates
  ran`, `tracker unparseable after gates ran`, `tracker hand-edited while
  gates ran`, `audit unconverged after gates ran`) instead of emitting a
  stale success verdict.
  Every exit path — early blocks included — is recorded as a `goal` history
  event with its `reason`, appended before the verdict is printed.
- `goalloop handoff [--json]` — the next-iteration prompt: the loop protocol
  (small clusters, real exit codes, tracker-flip-in-same-commit, stop
  conditions), current progress, pending rows, and the charter body. Feed this
  to whatever continues the loop.
- `goalloop audit prompt [--countersign]` — the auditor charter: an
  independent, read-only
  auditor is told to refute completion, must attempt reproduction for every
  finding, must not re-raise refuted findings without new evidence, and must
  answer in strict JSON. When the charter carries `audit.notes`, the prompt
  ends with an `--- OPERATOR NOTES ---` section — the place for scope
  carve-outs and auditor-platform constraints (see "at scale" below); notes
  are part of the locked audit policy. With `--countersign` it instead emits
  the countersign prompt for the would-converge round: the auditor reviews
  the round's refutations and any non-blocking confirmations (embedded) and
  must answer strict JSON `{"verdict": "countersign"|"contest",
  "statement": str}`. Valid only when countersign is enabled and the last
  round satisfies the policy and carries no verdict yet — every other state
  is a validation error.
- `goalloop audit ingest FINDINGS.json` — ingest **triaged** findings (the
  implementor attempts reproduction first): a JSON array of
  `{"title", "verdict": "confirmed"|"refuted", "evidence"}` with an optional
  `"severity": "critical"|"major"|"minor"` per finding. Confirmed findings
  are appended to the tracker as a new `R<N>` wave (so the ordinary loop
  machinery drives the fixes), with the severity recorded on the tracker row
  and the audit-log line; refutations go to the audit log. Rounds past
  `max_rounds` are rejected with instructions to escalate to a human.
  A confirmed title must not begin with a parenthesized severity token
  (`(critical)`/`(major)`/`(minor)`) when the structured `severity` field is
  absent — ingest rejects it fail-closed, because the bare parenthetical
  would read back from the audit log as that severity instead of the
  fail-closed default; provide the structured field or rename the title.
  Ingestion is a **lock-guarded, findings-digest-idempotent transaction**:
  the whole read-check-append sequence holds the loop lock (concurrent
  ingests serialize instead of writing duplicate rounds), and the findings
  set's digest — recorded in the round header — drives an idempotency
  matrix: re-ingesting the file of the **last** round verify-and-completes
  it (`already_ingested: true`, the tracker wave and history event are
  appended only if missing, no new round is minted — so a re-run can never
  fabricate a converging round or burn budget, refuted-only and empty files
  included); a file matching an **earlier** round is an error ("already
  ingested as round K"); a crash between the tracker append and the
  audit-log append is resumed on re-run (`resumed: true`); and a pre-existing
  `R<N>` wave with **different** content stays a hard error.
- `goalloop audit countersign VERDICT.json` — record the auditor's verdict
  on the would-converge round. The verdict file is strict JSON
  `{"verdict": "countersign"|"contest", "statement": str}` with a non-empty
  single-line statement (no `|` or newlines). Validation is fail-closed:
  countersign must be enabled in the audit policy, at least one round must
  exist, the last round must satisfy the convergence policy (only a
  would-converge round can be countersigned), and a round already
  countersigned or contested rejects any further verdict (exit 2, nothing
  written). The verdict appends a `- COUNTERSIGNED <statement>` or
  `- CONTESTED <statement>` line to the round's audit-log section — under
  the loop lock, so racing countersigns serialize — followed by an
  `audit_countersign` history event carrying the round number, the verdict,
  and `verdict_sha256` (the sha256 of the raw verdict file bytes) as
  provenance: goalloop still never executes the auditor. A countersign flips
  `converged`; a contest kills the round for convergence permanently — the
  auditor's new evidence enters the normal next-round `audit prompt` /
  `audit ingest` cycle (the countersign step never consumes `max_rounds`;
  only ingest advances the round counter).
- `goalloop audit status` — per-round confirmed/refuted counts (plus each
  round's `countersigned`/`contested` state and a top-level
  `countersign_required`), the convergence policy, and convergence state.
- `goalloop repair [--apply]` — diagnose tracker/audit/history
  inconsistencies left by a crash mid-ingest, as JSON. Repairable
  mechanically: an `R<N>` tracker wave without its audit round (the round is
  reconstructed from the rows — titles/evidence from the cells, severity
  from the Notes; refuted lines are not recoverable and no findings digest
  is synthesized), duplicate `## Round N` headers (merged), and missing
  `audit_ingest` history events (reconstructed with `repaired: true`). Not
  repairable mechanically (reported with manual instructions): duplicate
  `## Wave` sections and a tracker that no longer parses. Dry-run by
  default (diagnosis-only reads lock-free and writes nothing); with
  `--apply`, diagnosis and fix are **one lock-guarded transaction** — the
  loop lock is taken *before the first file read* and held through the
  atomic writes, so a round ingested by a concurrent goalloop process can
  never be clobbered by a reconstruction derived from a stale pre-lock
  snapshot. Exit 0 clean/repaired, 1 when un-repairable issues remain,
  2 validation.

**Convergence:** under the default policy (`zero`) the audit converges when a
completed round confirms nothing new. Under `audit.convergence: no_major` it
converges when a round confirms nothing of critical or major severity — a
minor-only round converges. A finding ingested without a severity counts as
major (fail-closed: an unlabeled finding must never be what lets the audit
converge), and confirmed titles that would impersonate the severity notation
— a leading `(critical)`/`(major)`/`(minor)` with no structured field — are
rejected at ingest rather than reinterpreted. With no auditor configured,
the audit phase is vacuously converged (which is why `init` refuses audit
flags without `--auditor`). When the charter sets `audit.countersign: true`,
a policy-satisfying round is necessary but no longer sufficient: `converged`
flips only after the auditor countersigns the round's refutations via
`goalloop audit countersign`, and a contested round can never converge — the
contest forces a new round through the normal prompt/ingest cycle. While the
countersign is the only remaining blocker, `audit ingest` and `goal` payloads
carry `countersign_pending: true` (the flag appears only in countersign
loops, so existing payloads are byte-stable). The convergence policy, notes,
and countersign key join the
contract digest, so
changing any mid-loop is goalpost-moving: `goal` blocks until an explicit
re-lock. `countersign` follows the same only-when-set digest rule as the
other policy fields — charters without it (or with an explicit `false`) keep
their pre-countersign digests bit-for-bit, and version skew is fail-closed:
an old goalloop binary reading a countersign charter rejects the unknown
audit key with a validation error, never a silently weaker audit.

**Digest migration (`gate_timeout_sec`):** the gate timeout joins the
contract digest **only when set** — the same only-when-set rule as
`audit.convergence` and `audit.notes`. Charters locked before the key existed
keep bit-identical digests, so upgrading goalloop never drifts an existing
loop. Adding, changing, or removing `gate_timeout_sec` on a locked charter
changes the digest: `goal` and the autoclanker `goalloop` adapter refuse with
"contract drifted" until an explicit `goalloop lock` — adopting a timeout is
always a recorded contract change, never a silent one. When the charter does
not set it, the environmental `GOALLOOP_GATE_TIMEOUT_SEC` default is
digest-neutral: tuning it never moves the contract.

**Referent pinning (`pins` / `lock --pin-files`):** the contract digest
hashes gate command *strings*, so gutting a locked gate script
(`./check.sh: exit 1` → `exit 0`) is invisible to the lock — digest
identical, `drifted: false`, `goal` passes. Referent pinning closes that
hole, opt-in: `goalloop lock --pin-files check.sh …` records each file's
sha256 content hash in the charter's `pins` mapping, and the pins join the
contract digest **only when set** — the same only-when-set rule as
`gate_timeout_sec`, so every charter without pins keeps its pre-pinning
digest bit-for-bit (frozen digest-vector tests enforce this mechanically).
At goal time every pinned file is re-hashed at its operator-named path:
any mismatch blocks with exit 3, reason `pinned file drifted`, naming each
drifted path with its expected and actual hash (`actual: null` for a
missing file, or a pinned name that has become — or now traverses — a
symlink: a symlink swap is drift even when the target bytes match, the
referent changed). `status` and `gate` report pin state without blocking
(`contract.pins.declared` / `contract.pins.drifted`), consistent with how
they report contract drift. Editing or removing `pins` by hand is ordinary
recorded drift: `goal` blocks until an explicit re-lock. Version skew is
explicit, never silent: an **old** goalloop binary reading a pinned charter
ignores the unknown top-level key, computes the pin-less digest, sees it
differ from the locked pin-inclusive digest, and blocks `goal` with the
existing "contract drifted … re-lock intentionally" message — fail-closed
and recorded. Residual, stated honestly: pinning covers only the files you
name; a gate's transitive dependencies (interpreters, imported modules)
remain unpinned unless listed.

**Tracker lock (`tracker_locked` / `lock --accept-tracker`):** the tracker
deliberately never joins the contract digest — audit ingest legitimately
appends `R<N>` waves post-lock, and hashing the tracker would make every
status flip a drift. The residual: nothing distinguished a legitimate flip
from a tracker emptied or rewritten to fake done. The tracker lock closes
that class, opt-in: set `tracker_locked: true` top-level in the charter and
the flag joins the contract digest **only when set** (the same rule as
`gate_timeout_sec` and `pins` — charters without it keep their digests
bit-for-bit, and toggling it is recorded drift + re-lock). The expected
tracker hash is the `tracker_digest` of the most recent history event that
carries one (`init`, `audit_ingest`, the `row_*` verbs, `tracker_accept`):
CLI mutations advance the baseline automatically, so only out-of-band edits
trip the lock. At goal time a mismatch — or a lock enabled on a legacy loop
with no recorded baseline at all — blocks with exit 3, reason
`tracker hand-edited while locked`, naming the expected and actual digests;
`status` reports without blocking via `tracker_lock: {enabled, clean}`
(`clean: null` when there is no baseline — unknown is never reported as
clean). Accept an intentional hand edit with `goalloop lock
--accept-tracker`: it appends a stamped `tracker_accept` event recording the
current digest before the lock event. The workflow change applies only to
loops that opt in: flip rows via `goalloop row edit ID --status done`
instead of hand edits (hand edits stay fully legal everywhere else).
Version skew shares the pins story: an old binary ignores the unknown key,
computes a different digest, and blocks `goal` with "contract drifted" —
fail-closed and recorded. Residual, stated honestly: the baseline lives in
the same local history file, so a local actor who can rewrite history can
also rewrite the baseline — the lock upgrades a silent rewrite into one
requiring active forgery of a second artifact, the same trust posture as the
countersign.

## The loop protocol (what makes it deterministic)

1. The tracker is the single source of execution state; harness memory is a
   cache, never the truth.
2. Work lands in small clusters; each cluster's rows flip to `done` in the
   same commit as the code, behind that cluster's verification. An
   interruption never loses more than one cluster.
3. Gates run with real exit codes — never piped into `tail`/`head`, which
   masks failures.
4. `goalloop goal` exit 0 is the only definition of done.
5. Charter stop conditions override everything: hard blockers are recorded in
   tracker Notes and escalated, not iterated on.

## Driving the loop per harness

Shipped, paste-ready glue lives in
[`examples/goalloop/`](../examples/goalloop/README.md), exercised end-to-end
by `tests/test_goalloop_recipes.py`. Every recipe is the same two halves:
`goalloop goal` as the exit oracle (exit 0 = done; structural blocks exit 3;
gate exit codes propagate verbatim) and `goalloop handoff` as the iteration
prompt, regenerated from the loop files each time.

- **Claude Code** — the stop-hook loop: register
  `examples/goalloop/claude-code/goalloop-stop-hook.sh` as a `Stop` hook by
  merging `examples/goalloop/claude-code/settings.snippet.json` into your
  settings:

  ```json
  {
    "hooks": {
      "Stop": [
        {
          "hooks": [
            {
              "type": "command",
              "command": "bash examples/goalloop/claude-code/goalloop-stop-hook.sh"
            }
          ]
        }
      ]
    }
  }
  ```

  On every stop the hook runs `goalloop goal`; exit 0 allows the stop (goal
  met, counter reset), anything else blocks it with the `goalloop handoff`
  output as the next-iteration prompt. A counter file
  (`.goalloop-hook-iterations`, gitignore it) caps runaway loops at
  `GOALLOOP_MAX_ITERATIONS` (default 25) and then allows the stop with an
  escalation notice — the cap lives in the hook because the harness meters
  spend, not the loop. The cap fails closed: a counter that cannot be read
  or written allows the stop with an explanatory stderr message instead of
  blocking forever on a guard it can no longer enforce, and a malformed
  `GOALLOOP_MAX_ITERATIONS` (anything but a positive integer) likewise
  allows the stop with a message naming the bad value instead of silently
  disabling the cap. Alternative without hooks: self-schedule a wakeup
  whose prompt is the `goalloop handoff` output.
- **Codex** — the driver script:

  ```bash
  bash examples/goalloop/codex/goalloop-codex-driver.sh
  ```

  runs `codex exec --sandbox workspace-write` rounds seeded from
  `goalloop handoff` until `goalloop goal` exits 0 or `GOALLOOP_MAX_ROUNDS`
  (default 25) is exhausted; the final `goalloop goal` run sets the driver's
  exit code (0 done, 3 structural block, else the failing gate's own code).
  Optionally pin the effort with a native Codex goal whose completion
  criterion is `goalloop goal` exiting 0.
- **pi / pi-autoclanker** — the supervisor pattern: each turn's handoff prompt
  is `goalloop handoff`; the extension's loop continues until `goalloop goal`
  exits 0. pi-autoclanker ships a `goalloop_*` tool family (init/status/gate/
  goal/handoff/audit) wrapping these commands exactly as it wraps the
  `autoclanker` CLI.
- **Human** — read the tracker, do a cluster, flip rows, commit.

Caveats that keep any driver honest: never weaken gates or audit policy to
make `goal` pass — that is contract drift, caught by the digest and blocked
until a deliberate re-lock; the hook/driver caps are harness-side spend
guards, distinct from the audit's `max_rounds`; and interruptions cost at
most one cluster by design — all state is files, so the next handoff resumes
from the tracker.

## Adversarial audit in practice

The audit phase pits two independent agents against each other:

1. Implementor believes the work is done (`goalloop goal` blocks, reason
   "audit not converged").
2. `goalloop audit prompt | codex exec --sandbox read-only …` (or any other
   auditor command) produces strict-JSON findings with reproductions.
3. The implementor triages each finding by attempting the reproduction,
   assigning `confirmed` or `refuted` with evidence.
4. `goalloop audit ingest` turns confirmed findings into a new tracker wave;
   the ordinary loop fixes them; the next round's auditor sees the refutation
   log and cannot re-raise dead findings without new evidence.
5. A round satisfying the convergence policy converges the audit — after the
   auditor countersigns it, when the charter requires countersigned
   convergence (`goalloop audit prompt --countersign` →
   `goalloop audit countersign verdict.json`); `goalloop goal` can now pass.
   Past `max_rounds`, the loop refuses to continue and escalates.

## Trust boundary

Stated plainly: **goalloop never executes the auditor.** `audit.auditor` is a
command string the operator runs; `goalloop audit prompt` only prints text,
and the only subprocess goalloop ever spawns is a charter gate. The
confirmed/refuted verdicts that `goalloop audit ingest` consumes are authored
by the implementor — that is the documented triage design, chosen because
reproduction-first triage catches real auditor false alarms. The consequence
is equally plain: in non-countersign mode, convergence is **self-certified**
by whoever runs the CLI — nothing prevents an implementor from ingesting an
empty findings array and converging round 1 with no auditor process ever
having existed. The trust boundary is the filesystem: every artifact
(tracker rows, audit rounds, history events) is a plain local file, and any
local actor can forge any of them.

`audit.countersign: true` raises the bar from one recorded role-assertion to
two: the auditor role must explicitly accept the round's refutations before
`converged` flips, and the `audit_countersign` history event records the
sha256 of the raw verdict file as provenance. This is an audit-trail
strengthening, not a cryptographic guarantee — the countersign is written by
the same local CLI and remains forgeable by the same local actor with direct
write access to `goalloop.audit.md`. What it buys: an honest-but-hasty
implementor can no longer converge a loop unilaterally by omission, and a
dishonest convergence now requires actively forging a second, hash-recorded
role artifact instead of merely skipping a step.

That guarantee only holds because the CLI refuses to *auto-forge* the second
artifact from an untrusted input. The audit log is a single-line-per-record
grammar parsed with `str.splitlines()`, which honors far more line boundaries
than `\n`/`\r` (U+000B, U+000C, U+001C–U+001E, U+0085, U+2028, U+2029). A
finding title/evidence, a countersign statement, or the `GOALLOOP_ACTOR`
string interpolated into a round header is *attacker-influenced text* — so
each is validated and rejected (exit 2) if it contains `|` or any of those
boundary characters. Without that check, a single refuted finding whose title
embedded a U+2028 followed by `## Round N+1 …` and `- COUNTERSIGNED …` would
inject a whole forged, countersigned round — flipping `converged` to `True`
with no verdict file and no `audit_countersign` event ever recorded. The
residual is therefore narrowed to a local actor writing forged real-newline
lines *directly into the file*, which the filesystem trust boundary already
admits — not to any value passed through the CLI's role interfaces.

### Future convergence policies

Two charter-selectable candidates recorded for `CONVERGENCE_POLICIES`
(design sketches only — not implemented):

- `ks_stability` — KS-stability stopping (arXiv 2510.12697): track the
  per-round distribution of finding counts and severities and converge when
  a Kolmogorov–Smirnov-style stability test over a sliding window of rounds
  shows the finding stream has gone stationary — replacing the single-round
  zero/no_major predicate with a sequence-level stopping rule.
- `cross_vendor_panel` (arXiv 2606.19826): the charter carries
  `audit.panel: [{auditor, …}]` — independent auditors from different
  vendors — and convergence requires K-of-N panel members to each produce a
  policy-satisfying round.

Both would slot into the `audit_converged` dispatch and join the contract
digest only when set, like every policy field before them.

## Adversarial audits at scale

The clankerprof v2 review (10 rounds, 101 confirmed findings; see
`docs/CLANKERPROF_ADVERSARIAL_AUDIT.md`) is the reference run for large
surfaces. What it taught:

- **Batch the triage.** Reproduction triage is mechanical; a few batched
  verifier agents at moderate effort re-reproduce a whole round for a
  fraction of the cost of one high-effort agent per finding, with no loss —
  judgment lives in the fix clusters, not the triage.
- **Expect auditor-platform interference.** External auditor platforms may
  content-filter fuzzing-style probing (byte-mutation sweeps over binary
  inputs pattern-match to security tooling) and kill the session mid-audit,
  losing its findings. Use `audit.notes` to steer the auditor toward
  hand-built single-hypothesis fixtures, and keep the audit prompt compact —
  a tracker full of malformed-input language is itself trigger surface.
- **Choose the convergence policy by surface size.** `zero` suits small,
  bounded surfaces. On a large surface a max-effort frontier auditor keeps
  finding progressively more esoteric true positives indefinitely — the
  signal that matters is severity migration, which `no_major` encodes.
- **Interruptions are cheap by design.** All state is files, so network
  drops, credit exhaustion, and killed auditor sessions cost only the
  in-flight step; resume from the tracker.

Deferred candidates (judged not yet worth building; recorded so future
sessions don't re-derive them): direct ingestion of raw auditor JSON without
implementor triage (removes the reproduction discipline that caught real
auditor false alarms), per-round token budgets (the harness driving the loop
meters spend better than the loop can), and severity-weighted round caps
(max_rounds plus `no_major` covers the observed need).

## Bayesian guidance over a goal loop (autoclanker adapter)

The synthesis with autoclanker's core engine runs through the `goalloop`
adapter kind (`docs/INTEGRATIONS.md` §2): an autoclanker session can treat a
goal loop's charter gates as its locked eval surface. Configure
`kind: goalloop, mode: local_repo_path` with `repo_path` at the loop root and
`metadata.genes` declaring the tunable knobs; suggested candidates reach the
gates as `GOALLOOP_GENE_*` environment variables, gates report measurements
with a `GOALLOOP_METRICS={...}` JSON line, and results carry the loop's
contract digest. The metrics contract is strict: exactly one
`GOALLOOP_METRICS` line, on stdout only (stderr feeds digests and output
tails, never metrics). Multiple metrics lines are a hard adapter failure —
never a silent last-line-wins — and a run whose gates all pass without
printing the line is recorded as `runtime_fail` with failure reason
`metrics_absent` and `metric_provenance: absent`, never a fabricated utility
of zero. Loops whose gates are intentionally binary opt out with
`metadata.allow_missing_metrics: true` in the adapter config: such runs stay
`valid` (the pass/fail signal still flows through feasibility) while
truthfully carrying `metrics_reported: false` and `metric_provenance:
absent`, so the fabricated-zero utility stays out of the objective. The flag
joins the adapter-config digest, making the opt-out a session-creation-time
contract choice; flipping it mid-session is contract drift handled by
`session relock-contract`. Beyond scalar metrics, gates may print at most one
`GOALLOOP_EVIDENCE={...}` JSON line (stdout only, same exactly-one hard-failure
posture as metrics): its object's keys are merged into the observation's
`evidence_metadata` next to the adapter's reserved provenance keys
`goalloop_loop_name` and `goalloop_contract_digest`, which gate evidence may
never override — the adapter refuses the run outright, so a gate cannot
impersonate charter provenance. The designated `clankerprof_compare` evidence
key is shape-validated by `schemas/eval_result.schema.json`; all other
evidence keys stay free-form. The adapter applies that designated-key shape
check at parse time: a gate printing schema-invalid `clankerprof_compare`
evidence refuses the run outright as a recorded adapter failure, instead of
appending a "valid" observation that later reads would silently quarantine. Gates run under the same per-gate wall-clock
budget as the CLI (and through the same shared runner, so a timed-out gate's
whole process group is killed — no descendant that stayed in the gate's
session can keep mutating the workspace after the run is recorded, while a
descendant that `setsid()`-escaped into its own session is the known
residual, bounded only by the runner's post-kill drain); a timed-out gate
maps to eval status
`timeout` with failure reason `gate_timeout`, and the partial stdout of the
killed run is never parsed for metrics or evidence. Isolation is honest: when the session pipeline
provides an isolated workspace snapshot, gates run inside it — side effects
never land in the live loop — and the recorded `workspace_root` is the
directory the gates actually ran in; without one (direct library calls, or a
snapshot the loop root cannot be located in) the adapter runs in place and
records `isolation_mode: none` instead of claiming an isolation it did not
have. Caveat: workspace copies exclude `.git`, so gates that shell out to
git behave differently under isolation than in place. The two lock systems
compose: the session's eval contract
rejects results from a changed adapter surface, and the adapter refuses to
evaluate at all while the loop's own charter contract is drifted from its
lock — or while any pinned file has drifted from its recorded hash (the
refusal names the drifted paths). Beliefs about which approaches are risky or promising flow through the
ordinary belief → posterior → suggest pipeline; the loop supplies the durable
definition of green. See `examples/adapters/goalloop.local.yaml`.

Profile evidence plugs straight into this conduit: a charter gate of the form
`clankerprof compare --before A --after B --emit-goalloop-metrics
--emit-eval-evidence` emits the `GOALLOOP_METRICS=` line natively (no
hand-rolled printf), with `delta_perf`/`utility` =
`(before_total - after_total) / before_total` — positive = faster, so a real
speedup reaches the posterior as positive utility — plus totals, row status
counts, and flattened scalar `delta_time_ns:<row-id>` deltas. WARNING: the
adapter accepts exactly ONE `GOALLOOP_METRICS` line across all gates (more is
a hard adapter failure), so the compare gate must be the loop's only
metrics-emitting gate. A regressing compare exits 5, the gate fails, and the
adapter still parses the failed gate's stdout — the observation records
status `runtime_fail` with a truthful negative `delta_perf`. The companion
`GOALLOOP_EVIDENCE=` line lands the row-level compare envelope in the
observation's `evidence_metadata` as the schema-validated
`clankerprof_compare` key, preserved verbatim through run-eval hardening
beside the loop's recorded provenance. The reference recipe for the whole
composition — profile A/B → slice reports → compare-as-charter-gate →
adapter observation with two-digest provenance → `session next` → `fit` →
`suggest` — is the end-to-end acceptance test
`tests/test_adapter_protocols.py::test_profile_compare_evidence_flows_into_session_posterior`
(compliance ID `M4-010`); the shipped deterministic profile pair under
`examples/clankerprof/profiles/` walks the same scenario by hand.

## Operator skill

`skills/goal-loop/SKILL.md` packages this workflow for agent harnesses
(agentskills.io format, consumable by Claude Code, Codex, and pi).
