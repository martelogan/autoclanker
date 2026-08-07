---
name: goal-loop
description: Use when running a long, multi-hour implementation effort as a deterministic goal loop — enumerating requirements into a tracker, iterating in small verified clusters across sessions or harnesses, and optionally converging through adversarial audit rounds by a second agent.
---

# Goal Loop Operator

Use this skill when a task is too large for one sitting and must survive
interruptions, harness switches, or model handoffs: a charter defines done,
a tracker holds execution state, gates define green, and `goalloop goal`
is the single deterministic completion check. The full file and CLI contract
lives in `docs/GOALLOOP.md`.

The `goalloop` CLI is host-neutral: every artifact is a plain file at the
loop root, so Claude Code, Codex, pi, or a human can continue the same loop.
Run it standalone (`goalloop …`) or via the umbrella (`autoclanker goalloop …`).
Outside the monorepo, install the standalone wheel (only third-party
dependency: PyYAML): `./bin/dev build-goalloop` then
`pip install dist/goalloop-*.whl` — release path in `docs/RELEASING.md`.

## Workflow

1. **Charter the goal.** Run `goalloop init --name <loop> --gate '<command>'`
   (repeat `--gate` for each required check; add `--auditor '<command>'` to
   enable adversarial audit — it is the switch that enables the audit flags,
   so `--max-audit-rounds` and `--audit-convergence` are rejected without it
   rather than silently dropped — and `--gate-timeout-sec <seconds>` to bound
   each gate's wall-clock — a hung gate is killed and reported as exit 124
   with `timed_out: true` instead of blocking the loop forever). Then edit
   `goalloop.charter.md` to a real goal
   definition: concrete Outcome, the Evidence that proves it, explicit Scope
   bounds, and Stop conditions that escalate instead of iterating. If you
   changed the gates, gate timeout, or audit policy while editing, run
   `goalloop lock` — the
   contract digest is locked at init, and a drifted contract blocks
   `goalloop goal` until re-locked. The `gate_timeout_sec` charter key joins
   the digest only when set, so loops locked before it existed never drift
   from an upgrade alone; without it, the `GOALLOOP_GATE_TIMEOUT_SEC`
   environment variable (default 3600) applies digest-neutrally. Pin gate
   scripts with `goalloop lock --pin-files check.sh …` so gutting a script
   is named drift, not silent green: the files' content hashes join the
   digest (only when set, same rule), `goalloop goal` blocks with exit 3 and
   reason `pinned file drifted` when a pinned file changes, and
   `--clear-pins` removes the manifest — both are recorded contract changes.
2. **Enumerate requirements.** Replace the skeleton in `goalloop.tracker.md`
   with wave-grouped rows (`A-01`, `A-02`, … `B-01`): one checkable
   requirement per row, each with a deterministic Verify command. IDs must
   match `<WAVE>-<NUMBER>` (uppercase wave token, dash, digits); `R<N>` waves
   are reserved for audit rounds; cell text must not contain `|`. The tracker
   is the single source of execution state — never track progress anywhere else.
3. **Iterate in small clusters.** Each iteration: run `goalloop handoff` to
   get the next-iteration prompt (protocol + pending rows + charter), pick one
   small cluster, implement, run each row's Verify plus the charter gates with
   REAL exit codes, and commit with the rows flipped to `done` in the same
   commit. Prefer the row verbs for tracker mutations — `goalloop row add`,
   `goalloop row edit ID --status done`, `goalloop row drop ID --reason …` —
   each validates the cells and records a stamped history event with the
   post-mutation tracker digest; hand edits remain legal unless the charter
   sets `tracker_locked: true`. An interruption should never lose more than
   one cluster.
4. **Drive the loop from your harness.** Shipped, paste-ready glue lives in
   `examples/goalloop/` (see its README). Claude Code: register the stop-hook
   script `examples/goalloop/claude-code/goalloop-stop-hook.sh` via the
   settings snippet `examples/goalloop/claude-code/settings.snippet.json` —
   it blocks every stop with the `goalloop handoff` output until
   `goalloop goal` exits 0, with a `GOALLOOP_MAX_ITERATIONS` runaway cap
   (default 25); or schedule a wakeup whose prompt is the `goalloop handoff`
   output. Codex: run `bash examples/goalloop/codex/goalloop-codex-driver.sh`
   — `codex exec` rounds seeded from `goalloop handoff`, final `goalloop
   goal` check as the exit code — optionally pinned by a native goal. pi:
   feed `goalloop handoff` as the supervisor handoff prompt each turn.
   Humans: just read the tracker.
5. **Check completion.** `goalloop goal` exits 0 only when every row is
   `done` (or `dropped` with a reason), every gate passes, and any configured
   audit has converged. Use `goalloop status` / `goalloop assert <wave-or-id>`
   for partial checks.
6. **Converge through audit (if configured).** On completion run
   `goalloop audit prompt` and feed it to the independent auditor (a different
   model/agent, read-only). Triage its findings by attempting reproduction,
   write the triaged JSON (`title` / `verdict: confirmed|refuted` /
   `evidence`, plus optional `severity: critical|major|minor` — omitted
   counts as major; a confirmed title must not begin with a parenthesized
   severity token like `(minor)` when the structured field is absent —
   ingest rejects it fail-closed), and run `goalloop audit ingest
   findings.json` —
   confirmed findings become a new `R<N>` tracker wave to implement;
   refutations enter the log so the auditor cannot re-raise them without new
   evidence. Loop until a round satisfies the convergence policy: the default
   (`zero`) needs a round confirming nothing new; on large surfaces init with
   `--audit-convergence no_major` so a minor-only round converges. Use
   `audit.notes` in the charter for scope carve-outs and auditor-platform
   constraints (e.g. steering away from fuzzing-style sweeps that content
   filters kill) — notes and policy are part of the locked contract. Past
   `max_rounds`, escalate to a human. Without countersign, convergence is
   self-certified by whoever runs the CLI (the trust boundary is the
   filesystem — see docs/GOALLOOP.md "Trust boundary"); init with
   `--audit-countersign` (charter `audit.countersign: true`, digest-joined
   only when set) to require the auditor's sign-off: a policy-satisfying
   round then leaves `countersign_pending: true` instead of converging — run
   `goalloop audit prompt --countersign`, feed it to the auditor, and record
   its strict-JSON verdict with `goalloop audit countersign verdict.json`.
   A countersign converges the audit (the history event carries the verdict
   file's sha256 as provenance); a contest kills the round for convergence
   and its new evidence enters the next normal audit round — the countersign
   step never consumes `max_rounds`. Ingestion is idempotent and
   crash-recoverable: re-running `goalloop audit ingest` with the same
   findings file completes a torn ingest or no-ops (`already_ingested:
   true`) instead of duplicating the round or burning budget, and
   `goalloop repair --apply` reconstructs a missing audit round from its
   tracker wave after a crash.

## Bayesian guidance (optional)

When iterations are parameterized (tuning knobs, competing approaches), wire
the loop into an autoclanker session via the `goalloop` adapter kind: the
loop's gates become the session's locked eval surface, candidates arrive as
`GOALLOOP_GENE_*` environment variables, and gates report measurements with a
`GOALLOOP_METRICS={...}` JSON line — exactly one, on stdout. A run whose
gates never print it is recorded as a failure with `metric_provenance:
absent`, not a silent zero; binary-gate loops opt out with
`metadata.allow_missing_metrics: true` in the adapter config (a digested
contract choice). For profile-based loops, don't hand-roll the line: a gate
of `clankerprof compare --before A --after B --emit-goalloop-metrics
--emit-eval-evidence` emits it natively (`delta_perf` positive = faster; a
regressing compare exits 5 and the failed gate's stdout still carries a
truthful negative `delta_perf`). Because the adapter accepts exactly one
`GOALLOOP_METRICS` line across all gates, keep the compare gate the loop's
only metrics-emitting gate. Structured evidence rides the same conduit: at
most one `GOALLOOP_EVIDENCE={...}` JSON line (stdout only; two lines or
malformed JSON fail the run, same as metrics) whose keys are preserved into
the observation's `evidence_metadata` — the reserved provenance keys
`goalloop_loop_name` and `goalloop_contract_digest` can never be overridden
by gate evidence, and `--emit-eval-evidence` emits the line natively as the
schema-validated `clankerprof_compare` envelope. See docs/GOALLOOP.md and
`examples/adapters/goalloop.local.yaml`; the runnable reference recipe for
the full profile-A/B → compare-gate → observation → fit → suggest
composition is
`tests/test_adapter_protocols.py::test_profile_compare_evidence_flows_into_session_posterior`,
with a hand-runnable twin documented in
`examples/clankerprof/profiles/README.md`.

## Rules

- Never pipe a gate into `tail`/`head` — that masks the exit code. Capture it.
- `goalloop goal` exit 3 means a structural block (contract drift, empty
  tracker, pending rows, unconverged audit); gate failures propagate the
  gate's own exit code verbatim — branch on the JSON `reason` field, not the
  exit code, and treat any nonzero as not-done. A `clankerprof compare` gate
  that finds a regression fails the gate with code 5 (propagated verbatim),
  distinct from its validation-error code 2.
- Set `GOALLOOP_ACTOR` to name the driving harness/agent: every history and
  audit event is stamped with a UTC timestamp and that actor.
- Never weaken gates or audit policy to make `goal` pass — that is contract
  drift; if a change is genuinely warranted, make it and `goalloop lock` it
  as a visible, deliberate act. The same goes for pinned files: restore the
  bytes or re-lock with `--pin-files`, never delete the pin to get green.
- Under `tracker_locked: true`, mutate rows only via `goalloop row`; accept
  intentional hand edits with `goalloop lock --accept-tracker` — any other
  tracker change blocks `goal` as `tracker hand-edited while locked`. Never
  disable the lock to get green: toggling the key is recorded contract drift.
- Flip tracker rows and land the code in the SAME commit.
- `dropped` requires a reason in Notes; duplicate IDs are rejected.
- Stop conditions from the charter override everything else.
