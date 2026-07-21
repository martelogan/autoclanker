# /goal, with receipts

A completion claim is only as good as its receipts. When an agent says
"done", the question that matters is: **what would it take for that claim to
be false, and would anything catch it?** goalloop's answer is three
mechanisms that live outside the agent's head: real exit codes from a locked
set of gates (`goalloop goal` is the only oracle), a hash-locked definition
of done (moving the goalposts blocks the loop until a deliberate,
history-recorded re-lock), and an adversarial audit trail (an independent
auditor tries to refute completion, and convergence — not assertion — ends
the loop).

Harness-native goal modes answer the same question differently. This page
compares the three postures honestly, including what the harness-native
modes have that goalloop deliberately lacks.

**Scope of the competitor claims:** the Codex `/goal` and Claude Code
`/goal` descriptions below are as of **2026-07**, from the SOTA positioning
audits of that period. Harness behavior ships weekly; **re-verify every
competitor cell before citing this page externally.** The goalloop column is
tested repo behavior (`tests/test_goalloop.py`,
`tests/test_goalloop_recipes.py`), not aspiration.

## The comparison

| | goalloop | Codex `/goal` (as of 2026-07) | Claude Code `/goal` (as of 2026-07) |
| --- | --- | --- | --- |
| **Completion oracle** | `goalloop goal`: exit 0 only when every tracker row is finished, every charter gate passes (gate exit codes propagate verbatim — a regressing `clankerprof compare` gate exits 5), and any configured audit has converged; structural blocks exit 3 (`goalloop/cli.py`, `run_goal`) | self-declared completion by the agent, bounded by a SQL-tracked budget | transcript-only evaluation by a Haiku-class model judging whether the goal reads as met |
| **Definition-of-done drift** | sha256 contract digest over name, gates, gate timeout, audit policy, tracker-lock flag, and any pinned-file hashes; drift blocks `goal` (exit 3) until a deliberate `goalloop lock`; opt-in `--pin-files` extends the digest to gate-file *contents*, opt-in `tracker_locked` catches out-of-band tracker rewrites | none — the goal text is restatable mid-run | none — the goal text is restatable mid-run |
| **Adversarial verification** | convergent audit rounds: an independent auditor must attempt reproduction, confirmed findings become `R<N>` tracker waves the ordinary loop must fix, a refutation log blocks re-raising dead findings, and opt-in countersigned convergence requires the auditor's sign-off | none | none |
| **Execution state** | plain files at the loop root: charter, tracker, append-only audit log and history JSONL — resumable by any harness or a human | internal to the harness (SQL-backed) | the session transcript |
| **Portability** | host-neutral: Claude Code, Codex, pi, cron, a human with an editor | harness-locked | harness-locked |
| **Budget & stop** | harness-owned caps (the shipped stop-hook/driver recipes meter iterations) + charter stop conditions + audit `max_rounds` escalation | SQL budget enforced by the harness | the evaluator's judgment |

## What the harness-native modes have that goalloop lacks

Honesty cuts both ways. As of 2026-07:

- **Zero setup.** `/goal` in either harness is one command; goalloop needs a
  charter, a tracker, and gates worth locking. If the goal is not worth five
  minutes of contract-writing, the native modes are the right tool.
- **Fuzzy goals.** Claude Code's transcript evaluator can judge goals that
  have no checkable command ("make this doc clearer"). goalloop is useless
  until done is expressible as commands with exit codes.
- **Native budget metering.** Codex meters spend in the harness itself;
  goalloop deliberately owns no budget (the harness meters spend, the loop
  meters convergence) — so a bare goalloop loop has no cost ceiling unless
  the driver adds one (the shipped recipes do).
- **No re-invocation machinery.** The native modes schedule their own
  continuation. goalloop ships glue (stop-hook, driver script), but the
  harness still has to run it.
- **Integrated UX.** Progress, interruptions, and resumption are first-class
  in the harness UI; goalloop's UX is JSON and Markdown files.

## Honest limitations (the receipts have edges)

The audits that motivated this page found real trust holes; several have
since been closed (severity-impersonating finding titles are now rejected at
ingest, fail-closed; referent pinning and the tracker lock exist), but the
remaining boundary must be stated plainly:

- **The trust boundary is the local filesystem.** Every receipt — tracker
  rows, audit rounds, history events, the lock itself — is a plain local
  file, forgeable by any local actor. goalloop upgrades silent drift into
  acts that require active forgery of hash-recorded artifacts; it does not
  make forgery impossible. There is no cryptographic attestation.
- **Triage is implementor-performed.** The confirmed/refuted verdicts that
  `audit ingest` consumes are authored by the implementor, so in
  non-countersign loops convergence is self-certified by whoever runs the
  CLI. Opt-in `audit.countersign: true` raises the bar to two recorded
  roles, but the countersign is written by the same local CLI and remains
  locally forgeable.
- **The base lock pins gate *strings*, not the files they execute.** Gutting
  a locked gate script is invisible to the digest unless the file is pinned
  with `goalloop lock --pin-files` — and pinning covers only the files you
  name; transitive dependencies (interpreters, imported modules) stay
  unpinned unless listed.
- **A contiguous forged audit round is not detectable by parsing alone.**
  Out-of-sequence and duplicate rounds are rejected, but a hand-written,
  well-formed `## Round N+1` passes.

Fix status for these classes is tracked in the trust tier of the roadmap;
the mechanisms and their residuals are specified in
[`docs/GOALLOOP.md`](GOALLOOP.md) ("Trust boundary", "Referent pinning",
"Tracker lock").

## Try it

The fastest path from zero to a running loop is the shipped harness glue in
[`examples/goalloop/`](../examples/goalloop/README.md): a Claude Code
stop-hook recipe (block every stop with the `goalloop handoff` prompt until
`goalloop goal` exits 0) and a Codex driver script (`codex exec` rounds
seeded from the handoff, final `goalloop goal` as the exit code). The full
file and CLI contract is [`docs/GOALLOOP.md`](GOALLOOP.md); the operator
workflow ships as `skills/goal-loop`.
