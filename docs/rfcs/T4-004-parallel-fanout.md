# RFC T4-004: Posterior-governed parallel fan-out — batch suggest, executor claim/report protocol, crash semantics

- Status: proposed (design RFC; implementation is a multi-item tier of its
  own)
- Scope: `autoclanker/bayes_layer/acquisition.py`,
  `autoclanker/bayes_layer/cli_session.py`,
  `autoclanker/bayes_layer/session_store.py`,
  `autoclanker/bayes_layer/types.py`, a new `dispatch/` ledger under the
  session root, new `session claim` / `session report` subcommands, plus a
  new `skills/fanout-executor` pack and executor drivers in pi-autoclanker
  (external repo)
- Code citations are anchored on stable symbols (function, class, and constant
  names) rather than volatile line numbers, following the T4-006/T4-007
  precedent. Written against the tree after waves T0–T3 landed and re-verified
  by symbol against the current tree after audit waves R1–R4 landed — the R1–R3
  fixes shifted this file's original line numbers onto unrelated code (and
  moved the goalloop gate execution from a bare `subprocess.run` to the bounded
  runner), so the citations were re-anchored on symbols to end that drift
  class. Every cited symbol was confirmed present in the current tree.

Asynchronous parallel Thompson sampling is near-lossless in regret
(Kandasamy et al., arXiv:1705.09236), and since T1-006 the repo does not
merely *compute* a 32-column posterior draw matrix per ranking
(`_THOMPSON_DRAW_COUNT = 32`, `acquisition.py`; `_thompson_scores`,
`acquisition.py`) — it already consumes one independent draw column
per ranking slot (`_thompson_slot_selection`, `acquisition.py`), and
slot order IS the returned ranking (`acquisition.py`, pinned by
`test_rank_candidates_uses_sampled_draw_order_for_thompson_selection`,
`tests/test_modeling.py`). Batch fan-out is therefore no longer latent
math: the top N of every ranking already IS a valid size-N asynchronous
Thompson batch. What is missing is the surface around it — a batch verb that
turns ranked slots into dispatchable work units, a ledger giving each unit a
durable identity, and a claim/report protocol that lets parallel executors
(pi sessions, Claude Code tasks, git worktrees) evaluate and ingest without
colliding.

The plan-era blockers for this RFC have all landed; this document records
them as current reality rather than future work:

- `run_id` exists and is content-derived: `compute_run_id`
  (`eval_contract.py`) hashes
  `(session_id, candidate_id, seed, replication_index, contract_digest)`;
  execution dedups on it before running (`cli_session.py`) and
  ingest dedups on it before appending (`cli_session.py`).
  `eval_result.schema.json` already carries the optional `run_id` field
  (the `"run_id"` property) with legacy payloads staying valid.
- Observation appends are locked: `append_observation`
  (`session_store.py`) goes through `locked_append_line`
  (`atomic_io.py`), a single `write()` under a bounded exclusive
  `flock`, so parallel reporters cannot interleave JSONL lines.
- The goalloop adapter honors isolation: gates run with
  `cwd=run_root` resolved from the execution context's workspace
  (`_resolve_run_root`, `goalloop_loop.py`, whose result feeds the
  `run_bounded_shell(..., cwd=run_root, ...)` call in `evaluate_candidate`;
  the R3-01 bounded-runner change replaced the earlier bare `subprocess.run`
  gate execution), or the observation honestly records `isolation_mode:
  "none"` when no isolated workspace was available.

## Batch draw semantics

`autoclanker session suggest --batch N` proposes N candidates for parallel
evaluation. `N` must satisfy `1 <= N <= _THOMPSON_DRAW_COUNT` (32,
`acquisition.py`); larger N raises `ValidationFailure` (exit 2) in v1 —
capping is the resolution adopted for the plan's open question about N > 32,
because raising the draw count changes every `sampled_*` value in pinned
artifacts and 32 exceeds realistic executor counts.

Selection semantics are exactly the landed T1-006 machinery, exposed rather
than reinvented:

- Slot `i` is decided by draw column `i` of the folded score matrix: the
  argmax over still-unclaimed candidates of `folded_scores[:, i]`
  (`_thompson_slot_selection`, `acquisition.py`). This is
  finite-pool asynchronous Thompson sampling over the existing matrix.
- Dedupe without replacement is already built in: each slot's winner is
  removed from the remaining set (`acquisition.py`), so a batch never
  proposes the same candidate twice — which also guarantees distinct
  `run_id`s within a batch under a shared seed.
- `rank_candidates` (`acquisition.py`) grows an optional
  `batch_slots: int | None = None` keyword. When set, the return gains a
  parallel `tuple[BatchSlot, ...]` projecting the first `batch_slots` ranked
  entries plus their draw columns (the internal
  `slot_selection`/`column_by_index` mapping at `acquisition.py`,
  currently discarded after ranking). The existing `RankedCandidate`
  ordering does not change — under Thompson selection it already IS slot
  order, and the pinned test above keeps it that way.

`BatchSlot` is a frozen slotted dataclass in `types.py`:

```python
@dataclass(frozen=True, slots=True)
class BatchSlot:
    slot: int
    draw_column: int
    candidate_id: str
    genotype: tuple[GeneStateRef, ...]
    sampled_score: float
```

Batch determinism (resolving the plan's open question about a batch nonce):
NO nonce is added. The Thompson seed is already posterior-salted — it hashes
the era, backend, observation count, rounded posterior mean vector,
covariance rows, and candidate ids (`_thompson_seed`,
`acquisition.py`) — so any ingested observation re-rolls the draws,
while a re-suggest with an unchanged posterior and pool reproposes the
identical batch. For a dispatch ledger this idempotence is a feature, not a
bug: re-running `suggest --batch` after a crash regenerates the same slots
with the same `run_id`s, converging on the same ledger files instead of
spraying fresh work units. The plan-era worry ("every re-suggest of an
unchanged pool re-proposes identical slots") is answered by the protocol,
not the seed: proposals are consumed by claims, and new proposals require
new evidence — exactly the loop discipline `session next` already follows.

## run_id and idempotency (T0 tie-in)

The plan drafted this RFC before T0 landed and framed `run_id` as "T0
defines it, this RFC consumes it". T0-006 has since landed, so this RFC
consumes the shipped identity as-is. The exact formula
(`compute_run_id`, `eval_contract.py`):

```python
rendered = json.dumps(
    {
        "candidate_id": candidate_id,
        "contract_digest": contract_digest,
        "replication_index": replication_index,
        "seed": seed,
        "session_id": session_id,
    },
    sort_keys=True,
    separators=(",", ":"),
)
run_id = "sha256:" + hashlib.sha256(rendered.encode("utf-8")).hexdigest()
```

(The plan document sketched `"run:" + sha256(session_id|era_id|sorted
genotype keys|seed|replication_index)[:16]`; the landed identity supersedes
that sketch. It keys on `candidate_id` rather than genotype — T0-007 sanitizes
that id to a single safe path component, but sanitization alone does not make
an id pool-stable, and the auto pool's positional ids (`cand_auto_{n:03d}`)
shift when the compiled pool changes while `contract_digest` stays fixed. So a
reused id could otherwise alias a changed candidate onto a stored measurement.
The dedup path closes that gap by enforcing an id↔genotype consistency check:
when a computed `run_id` hits a stored observation, the requested genotype is
compared against that observation's recorded `intended_genotype`
(`_require_dedup_genotype_match` in `cli_session.py`) and a reuse-with-changed-
genotype is refused fail-closed (exit 3) rather than silently deduplicated.
The identity also keys on `contract_digest`, so an intentional relock yields
fresh identities.)

Idempotency consequences the protocol inherits for free:

- A crashed executor's retry cannot double-count: execution-side dedup
  returns the stored observation without re-running
  (`cli_session.py`), and ingest-side dedup returns
  `deduplicated: true` without appending. Both paths route the membership
  check and the append through one atomic operation under the
  observations-file advisory lock
  (`append_observation_if_absent`, `session_store.py`), so two
  executors racing the same `run_id` can never both append.
- Ingest always recomputes the identity from the result's own fields, with
  the sentinel digest `"none"` when no contract is attached
  (`cli_session.py`). Results arriving without a `run_id` (legacy
  executors) have it stamped from that recomputation; a caller-supplied
  `run_id` that disagrees with it is rejected fail-closed — a caller key is
  never adopted as observation identity.
- `session next --run-id` already demonstrates the replay posture the
  dispatch protocol generalizes: a caller-supplied idempotency key replays
  the stored eval-run record instead of re-evaluating
  (`_replayable_eval_run_record`, `cli_session.py`; records via
  `write_eval_run_record` / `load_eval_run_records`, `session_store.py`).
  The key is persisted even when observation dedup fires on a retry, so a
  crash between the observation append and the record write cannot orphan
  it; records are stored one file per replay key (`run-<sha256(run_id)>`,
  the same digest-derived-filename posture as the dispatch ledger below),
  so distinct keys for the same candidate coexist.

## Claim/report protocol and crash semantics

`suggest --batch N` writes one dispatch-ledger entry per slot at
`.autoclanker/<session_id>/dispatch/<era_id>/<digest>.json`, where
`<digest>` is the hex portion of the slot's `run_id` (already a safe single
path component; the `sha256:` prefix is stripped for the filename). Ledger
entries are written with `atomic_write_text` (`atomic_io.py`) and are
create-only for `status: "proposed"`: an entry that has progressed past
`proposed` is never overwritten by a re-suggest.

```json
{
  "run_id": "sha256:4be1cc4d…",
  "slot": 0,
  "draw_column": 0,
  "candidate_id": "cand_auto_007",
  "genotype": [{"gene_id": "opt.cache", "state_id": "on"}],
  "seed": 0,
  "replication_index": 0,
  "contract_digest": "sha256:9f21ab…",
  "status": "proposed",
  "claimed_by": null,
  "claimed_at": null,
  "stale_after_sec": 3600,
  "events": []
}
```

State machine: `proposed -> claimed -> done`, with every transition appended
to `events` as `{"event", "at", "actor"}` — recorded, never silent (the
provenance discipline T0-016 established for history and audit events).

New subcommands, registered in `register_session_commands`
(`cli_session.py`):

- `session claim --session-id S --run-id R --executor-id E
  [--stale-after SEC] [--steal]` — atomic claim via
  `os.open(path, O_CREAT | O_EXCL)` on `dispatch/<era>/<digest>.claim`; the
  claim file records `{run_id, executor_id, claimed_at, stale_after_sec}`.
  A second claimant gets `SessionFailure` (exit 3). Claims are leases:
  `--stale-after` (default 3600 s) is recorded at claim time, and
  `--steal` may re-claim only when `now > claimed_at + stale_after_sec`,
  rewriting the claim atomically and appending a `steal` event to the
  ledger entry — a stolen run is visible forever, never silently
  reassigned. Stealing a fresh lease is refused (exit 3).
- `session report --session-id S --run-id R --input result.json` — the
  result payload must carry `run_id == R` (mismatch is `ValidationFailure`,
  exit 2), then the FULL `handle_ingest_eval` path runs unchanged: era
  check, stored-contract comparison, live-surface re-verification, and
  run_id dedup (`cli_session.py`). On success the ledger entry
  flips to `done` with a `report` event naming the executor.

Crash semantics:

- Executor dies before claiming: entry stays `proposed`; any executor may
  claim it.
- Executor dies after claiming: the lease expires; another executor
  `--steal`s it. If the dead executor's evaluation actually completed and
  its retry (or the thief's evaluation) reports the same measurement
  identity, run_id dedup makes the duplicate a no-op.
- Duplicate reports for one run_id: first-write-wins, inherited from the
  landed ingest dedup (`cli_session.py`) — the second report
  returns `deduplicated: true` rather than failing, matching the shipped
  idempotent posture (the plan drafted this as a hard `SessionFailure`; the
  landed semantics are gentler and correct for at-least-once executors).
  Because `run_id` is identity-derived rather than content-derived over the
  measurement, two byte-different results CAN share a run_id (e.g. after a
  steal race on a nondeterministic surface): `report` therefore compares
  the incoming payload's `status`/`utility`/`delta_perf` against the stored
  observation and, on divergence, appends a `conflict` event carrying both
  digests to the ledger entry — the stored observation stands, the
  discrepancy is permanent public record, and the response says
  `{"deduplicated": true, "conflict": true}`.

## Concurrency hardening

The plan listed two mandatory prerequisites here; both have landed and are
recorded as reality, not obligations:

- JSONL append safety: `append_observation` (`session_store.py`)
  performs a single-`write()` append under a bounded exclusive advisory
  lock (`locked_append_line`, `atomic_io.py`), so parallel
  `session report` processes serialize cleanly. The plan's cited gap (a
  bare `open('a')`) was closed by T0-001.
- `eval_result.schema.json` already declares optional `run_id` (the
  `"run_id"` property) under top-level `additionalProperties: false`; legacy
  results without it remain valid and have identities derived at ingest.

What remains for the implementation:

- Claim atomicity uses `O_CREAT | O_EXCL`, which is atomic on local POSIX
  filesystems (the repo's advisory-locking precedent is `fcntl.flock`, in
  `atomic_io.py` and the measurement lease at
  `eval_contract.py`; `O_EXCL` extends that toolbox for
  create-once semantics). NFS caveats are documented in the skill pack, not
  papered over.
- Ledger mutations (status flips, event appends) read-modify-write the
  entry under a `locked_file` sidecar lock (`atomic_io.py`) and
  write via `atomic_write_text`, so concurrent claim/report/steal on one
  entry serialize.
- Parallel executors evaluating goalloop candidates MUST run under a
  snapshot mode that yields an isolated workspace (`git_worktree` or
  `copy`, `isolated_execution_workspace`, `eval_contract.py`);
  otherwise the adapter runs in the live loop root and records
  `isolation_mode: "none"` (`goalloop_loop.py`). The observation's
  `execution_metadata` makes an unsafe parallel run detectable after the
  fact; the executor skill instructs drivers to treat `isolation_mode:
  "none"` under fan-out as a hard error.

## Safety under parallelism

Ingest-time contract comparison remains the single trust gate:
`handle_ingest_eval` rejects results whose attached contract mismatches the
locked contract on any of the five compared fields and re-verifies the LIVE
surface before accepting (`cli_session.py`;
`compare_eval_contracts`, `eval_contract.py`;
`_require_unchanged_eval_surface`, `cli_session.py`). `session
report` goes through that path unchanged — a drifted executor workspace
produces a mismatched contract and is refused, no matter what the ledger
says. Execution-side verbs hold the same line: `run-eval`/`next` re-verify
before executing (`cli_session.py`), and `run-frontier` performs
one batch-level check (`cli_session.py`).

## Landing zones (autoclanker vs goalloop vs pi-autoclanker)

- autoclanker: `batch_slots` in `rank_candidates` + `BatchSlot` in
  `types.py`, the `--batch` flag on `session suggest`, the dispatch ledger,
  `session claim` / `session report`, and ledger event plumbing. No schema
  change remains (run_id landed with T0-006). Neither new subcommand takes
  a local `--output` flag, so `_LOCAL_OUTPUT_COMMAND_PREFIXES`
  (`autoclanker/cli.py`) is unaffected — noted because any future
  local `--output` on them must be listed there.
- goalloop: NOTHING. The plan's hard blocker (adapter running gates in the
  live loop root) was fixed by T0-014 (`goalloop_loop.py`); the
  goalloop package needs no fan-out changes.
- pi-autoclanker (external repo): the executor drivers — a loop that
  `claim`s a run, evaluates in its own workspace (its `goalloop_*` tool
  family is the paved path), and `report`s the result. The driver never
  touches `observations.jsonl` directly; `session report` is its only
  write surface.
- Claude Code executors: a new `skills/fanout-executor/SKILL.md` pack
  documenting the claim -> evaluate -> report loop, lease discipline, and
  the `isolation_mode` hard-error rule. Git-worktree executors reuse
  `isolated_execution_workspace` (`eval_contract.py`) rather than
  inventing their own snapshotting.

`session run-frontier` (`handle_run_frontier`, `cli_session.py`)
stays what it is: a serial local convenience that executes candidates
in-process. Batch suggest PROPOSES and ledgers; run-frontier EXECUTES
locally; they do not merge (the plan's open question 8, resolved as
recommended there).

## Compliance obligations

Implementation (not this RFC) must land together:

- New matrix ID `M4-012` — "Batch suggest is deterministic and
  ledger-idempotent: `suggest --batch N` returns the first N ranked slots
  as independent posterior draws, re-suggest under an unchanged posterior
  reproposes byte-identical ledger entries, and entries past `proposed` are
  never clobbered." (Deviation from the plan document: it proposed M4-010,
  since taken by T3-008; M4-011 is reserved by RFC T4-001. The M4 family
  currently ends at M4-010.)
- New matrix ID `M4-013` — "The claim/report protocol is safe under
  parallel executors: claims are exclusive and lease-bounded, steals and
  conflicts are recorded ledger events, duplicate reports deduplicate via
  run_id, and every report passes the full ingest contract gate."
- `tests/compliance_matrix.json` + `docs/COMPLIANCE_MATRIX.md` mirror +
  `@covers` tests in a new flat `tests/test_dispatch_protocol.py`
  (filename-mapped; concurrency tests drive two claimants
  in-process — deterministic, no sleeps against wall-clock races).
- `docs/SPEC.md` section 3 gains the claim/report interface as a new
  subsection (after `3.8 Generic adapter protocol`, `docs/SPEC.md`);
  SPEC is normative, so the state machine above lands there verbatim.
- `docs/INTEGRATIONS.md` section 10 ("Headless supervisors and wrappers",
  `docs/INTEGRATIONS.md`) and `docs/HOST_ADAPTERS.md` gain the executor
  protocol; both files are doc-sync-pinned, so prose is EXTENDED, never
  reworded.
- New `skills/fanout-executor` pack (skill/CLI sync rule: it documents the
  claim/report surface, so it lands in the same change as the
  subcommands).
- `session suggest --batch` changes the suggest payload shape
  (`batch_slots` key) — pinned expectations
  (`tests/test_bayes_showcase.py`,
  `examples/live_exercises/*/expected_outcome.json`) only change if they
  pin the key set; batch mode is opt-in, so default-path artifacts stay
  byte-identical.

## Dependencies (current status)

| Plan-time dependency | Status on this tree |
| --- | --- |
| T0 run_id idempotency ("claim/report identity and duplicate-report rejection are defined there") | RESOLVED by T0-006: `compute_run_id` (`eval_contract.py`), dual-sided dedup (`cli_session.py`, `cli_session.py`), schema field landed (`eval_result.schema.json`). |
| T0/T1 goalloop adapter isolation fix ("gates run in the live loop root — parallel evals collide") | RESOLVED by T0-014: `_resolve_run_root` (`goalloop_loop.py`) runs gates in the provided workspace or records `isolation_mode: "none"` honestly. |
| Unlocked observation appends ("bare open('a')") | RESOLVED by T0-001: `locked_append_line` (`atomic_io.py`) under `append_observation` (`session_store.py`). |
| T4-003 (soft: replicate slots occupy `floor(replication.fraction * N)` of each batch once racing exists) | Still soft and still the plan: RFC T4-003's open question 3 defers the reservation rule to this RFC's implementation; adopt it once both land. |

## Open questions

1. Conflict arbitration detail: the `conflict` ledger event records both
   result digests, but should a session-level `dispatch_conflicts.json`
   artifact aggregate them for `session status` visibility? Recommended:
   yes, cheap and matches the never-silent idiom — decided at
   implementation time with the T0 dedup semantics owner.
2. Ledger retention: dispatch entries accumulate per era. Recommended:
   keep forever (they are small provenance records, like eval-run
   records); revisit only if a real session shows pressure.
3. Executor identity: `--executor-id` is free-form in v1. A registry of
   known executors (with capabilities, e.g. "can run goalloop gates")
   is deferred until pi-autoclanker's drivers exist and show what
   metadata they actually need.
4. Whether `suggest --batch` should also emit `replication_suggestions`
   slots (RFC T4-003) as reserved batch positions — decided when both
   implementations land (see Dependencies).
