# Publication plan B: When is an adversarial audit done? (goalloop audit-convergence design note)

- Status: publication plan for a 6–8 page design note / experience report
- Subject: goalloop's adversarial-audit convergence mechanism and the
  preserved clankerprof v2 loop record (10 rounds, 101 confirmed findings)
- All file:line citations verified against the tree at the time of writing
  (branch `sota-followup`, after waves T0–T3 landed). The plan-of-record
  cited pre-T0 line numbers throughout (`model.py:331-349`, `:33-36`,
  `:451-477`, `:38`, `:295-307`); the mechanisms all survived and grew —
  current lines are used below and each shift is a recorded deviation, not
  a missing feature.

## Problem

An adversarial audit loop — an independent auditor tries to refute
completion, confirmed findings become work, the loop repeats — has no
natural termination on a large surface: a maximum-effort frontier auditor
keeps finding progressively more esoteric true positives indefinitely. The
note asks and answers: *when is such an audit "done", and what must the
termination rule be defined over so that it cannot be gamed by the parties
running it?* goalloop's answer, now fully shipped, is a charter-locked
convergence policy defined over confirmed-severity, with fail-closed
defaults, a refutation log that makes the process monotone, findings as
executable tracker state, and (opt-in) a countersign that turns
self-certified convergence into a two-role handshake.

## Mechanism

The audit policy is part of the loop's locked contract: `contract_digest`
(`goalloop/model.py:695-739`) folds the audit block — auditor, max rounds,
and, only-when-set, the convergence policy, countersign flag, and operator
notes (`model.py:701-715`) — into the digest that `goalloop goal` and the
autoclanker adapter verify before trusting anything. Changing the audit
policy mid-loop is therefore itself a recorded drift requiring an explicit
re-lock (deviation: the plan cited this at `model.py:295-307`; the landed
function lives at `:695-739` and gained only-when-set keys for
`gate_timeout_sec`, pins, countersign, and the tracker lock along the way).
Convergence gates the goal: `goalloop goal` exits 0 only when rows are
finished, gates pass, and `audit_converged` holds; structural blocks exit
with the dedicated `EXIT_GOAL_BLOCKED = 3` (`goalloop/cli.py:84-90`).

## Claims

### N1 — Convergence must be defined over confirmed-severity, not finding count

`CONVERGENCE_POLICIES = {"zero", "no_major"}` (`model.py:44`).
`round_satisfies_policy` (`model.py:856-870`) is the whole rule: "zero"
requires a round confirming nothing; "no_major" requires a round confirming
nothing of blocking severity. The thesis sentence is the comment at
`model.py:860-863`: a minor-only round converges — *"the lesson of large
surfaces, where a max-effort auditor can surface esoteric minor findings
indefinitely."* `audit_converged` (`model.py:873-889`) applies the policy to
the last completed round. The empirical basis is the case study below: ten
rounds never produced a zero-confirmation round, while the severity
trajectory (critical gate bypasses in round 1, input-grammar corner cases by
round 10) showed the defect classes that matter were exhausted early.

### N2 — Fail-closed severity defaults prevent convergence laundering

An unlabeled finding must never be what lets the audit converge:
`DEFAULT_FINDING_SEVERITY = "major"` with exactly that rationale in the
comment (`model.py:46-48`), and `BLOCKING_SEVERITIES = {"critical",
"major"}` (`model.py:49`). Ingest enforces the vocabulary — an invalid
severity is a hard error (`goalloop/cli.py:977-986`) — and, landed after
the plan was written (T2-001), rejects *severity-impersonating titles*: a
confirmed finding titled "(minor) …" without a structured severity field
would round-trip through the audit log as minor and flip `no_major`
convergence, so it is refused at the door (`cli.py:993-1007`). Severity
round-trips losslessly: tracker Notes carry "audit round N (severity)"
(`cli.py:1113-1118`), parsed back by `_NOTES_SEVERITY_RE` (`model.py:79`)
when the audit log is reconstructed (`model.py:649-658`).

### N3 — Refutation logs turn adversarial review into a monotone process

The auditor prompt embeds the full refutation history and forbids
re-litigation without new evidence: `AUDIT_PROMPT_TEMPLATE`
(`model.py:1046-1072`), specifically *"Do not re-raise previously refuted
findings … if you disagree with a refutation, present NEW evidence"*
(`model.py:1055-1056`). Landed hardening completes the claim mechanically:
ingest is a lock-guarded, findings-digest-idempotent transaction — the same
findings file can never fabricate a second round, and a differing file that
matches a prior round's digest is rejected (`cli.py:1066-1094`, T0-015) —
and round headers carry the findings digest with contiguity validation
(T2-006), so the monotonicity is enforced by state, not etiquette.

### N4 — Findings-as-tracker-rows make audit output executable state

Confirmed findings are appended as wave `R<N>` tracker rows
(`cli.py:1109-1137`): each becomes `R<N>-##` with the reproduction evidence
as its Verify cell, subject to the same done/dropped discipline as every
other requirement (`FINISHED_STATUSES`, `model.py:43`).
`REQUIREMENT_ID_RE` (`model.py:64`) admits R-wave IDs by construction, and
R-waves are reserved for audit ingestion — a colliding hand-written wave is
an error (`cli.py:1098-1108`). Audit output is thus not a report to read
but state the loop must clear before `goal` can pass.

## Shipped trust extensions (post-plan reality, in scope for the note)

The plan predates wave T2; the note describes these as shipped features,
not future work:

- **Countersigned convergence** (T2-007): with `audit.countersign: true`
  (`Charter.audit_countersign`, `model.py:100-107`; joins the digest
  only-when-set, `model.py:712-713`), a policy-satisfying round flips
  `converged` only after the auditor countersigns its refutations
  (`audit_converged`, `model.py:887-888`; `countersign_pending`,
  `model.py:892-904`; `COUNTERSIGN_PROMPT_TEMPLATE`, `model.py:1075-1096`;
  `run_audit_countersign`, `goalloop/cli.py:1211`). A contested round can
  never converge. This converts self-certified convergence into a recorded
  two-role handshake — the honest scope of that guarantee is documented in
  the "Trust boundary" section of `docs/GOALLOOP.md` (line 345), which the
  note quotes rather than rewords.
- **Referent pinning** (T2-005): `goalloop lock --pin-files` records
  content hashes that join the contract digest only-when-set
  (`Charter.pins`, `model.py:96-99`; digest at `:726-731`); the autoclanker
  adapter refuses to evaluate against drifted pins
  (`autoclanker/bayes_layer/adapters/goalloop_loop.py:360-368`). The audit
  policy can therefore pin the very scripts its gates run.
- **Tracker lock** (T2-009): opt-in `tracker_locked: true`
  (`model.py:108-114`; digest flag at `:732-737`) blocks `goal` when the
  tracker changed outside the CLI, using the baseline digest carried on
  history events (`last_tracker_digest`, `model.py:841-853`) — R-wave
  ingestion legitimately advances the baseline (`cli.py:1149-1152`), so
  audit output never trips the lock it strengthens.
- **Provenance everywhere** (T0-016): every history and audit event carries
  `ts` and `actor`, so the convergence record names who did what, when.

## Case study: the clankerprof v2 hardening loop

The already-collected empirical record (narrative:
`docs/CLANKERPROF_ADVERSARIAL_AUDIT.md`): **10 rounds**, confirmed findings
per round **10, 14, 8, 14, 11, 12, 8, 14, 5, 5** (101 total, all fixed),
1 refuted with recorded proof, 2 auditor false alarms disproven and pinned
as non-divergences. Auditor: GPT-5.6-sol via `codex exec`, read-only, fresh
session each round; implementor: Claude, reproduction-first triage.

The honest wrinkle the note is built around: the loop ran on an *earlier*
goalloop — no severity labels at ingest, no `no_major` policy, no
countersign, no ts/actor provenance (the preserved history events carry
none). A zero-confirmation round never occurred, so no machine-checkable
convergence predicate ever fired; closure was an operator judgment
("accepted as materially converged on 2026-07-17") recorded in prose. The
severity data sharpen it: the auditor's own labels kept majors coming
through round 10 (auditor-labeled mix: round 1 = 1 critical / 9 major …
round 10 = 3 major / 2 minor), while the operator's assessment was that
nothing after round 4 threatened gate semantics or data integrity. The gap
between those two judgments is precisely what the shipped mechanism now
encodes: severity assigned at reproduction-triage (fail-closed when absent,
N2), convergence defined over it (N1), and the auditor's countersign as the
recorded check on the implementor's downgrades. The note presents the
mechanism as the formalization this loop's ending had to improvise.

## Data availability

Everything needed is preserved in this repository under the annotated tag
**`clankerprof-v2-audit-loop`** (the process artifacts are deliberately not
on `main`; `docs/CLANKERPROF_ADVERSARIAL_AUDIT.md` on main is the durable
narrative). Exact artifacts to extract:

| Artifact (at the tag) | Contents used by the note |
| --- | --- |
| `goalloop.charter.md` | charter frontmatter (name + gates era — predates the audit block) and the closeout prose |
| `goalloop.tracker.md` | 112-row tracker incl. all `R1`–`R10` wave rows with reproduction evidence |
| `goalloop.audit.md` | append-only audit log: 101 CONFIRMED lines, refutation entries, legacy plain round headers |
| `goalloop.history.jsonl` | init/lock/goal events + 10 `audit_ingest` events with per-round confirmed/refuted counts |
| `.goalloop-support/round{1..10}.prompt.txt` | the exact auditor prompts (refutation log growth round over round) |
| `.goalloop-support/round{1..10}.findings.json` | raw auditor findings with auditor-assigned severities |
| `.goalloop-support/round{1..10}.triage.json` | per-finding reproduction/refutation evidence |
| `.goalloop-support/round{1..10}.ingest.json` | the exact triaged arrays fed to `goalloop audit ingest` (no severity fields — pre-severity era) |
| `.goalloop-support/findings.schema.json` | the findings contract the auditor was held to |

Figures derivable from the record: confirmed-findings decay curve per
round; severity trajectory (auditor labels); refutation-log length vs
round; rounds-to-convergence under each replayed policy (experiment below).

## The two-policy re-ingest experiment

Cheap, deterministic, offline: replay the ten preserved ingest arrays
through the *current* CLI in a scratch loop root and record `converged`
after every round under each policy. Three arms (a deliberate refinement of
the plan's two-arm sketch, forced by the data: the preserved arrays carry
no severity fields, so a naive `no_major` replay is confounded by the
fail-closed default):

1. **`zero` replay** — expected: never converges within the 10 rounds
   (every round confirmed findings). Establishes that the original policy
   could not have terminated the loop.
2. **`no_major` replay, arrays as preserved** — expected: identical to
   arm 1, because unlabeled findings count as major
   (`DEFAULT_FINDING_SEVERITY`, `model.py:46-48`). This is N2 demonstrated
   mechanically: a severity-blind record cannot converge-launder under the
   severity-aware policy.
3. **`no_major` replay, severities joined from the auditor's
   `findings.json` labels** — measures where severity migration alone would
   have converged the loop, compared against the operator's recorded
   acceptance point. With raw auditor labels (majors through round 10) the
   expected answer is "not within 10 rounds" — evidence that auditor-side
   severity inflation is real and that triage-time severity assignment
   (with countersign as the check) is load-bearing, not cosmetic. A
   disclosed, rubric-based re-triage of the late rounds' severities forms
   the honest sensitivity analysis.

Compliance note: the replay script lives outside the default pytest lane
(under `examples/` or as a standalone script), keeping the required gate
deterministic and self-contained; it reads the tag via `git show`, needs no
network, and mutates only a temp directory.

## Structure of the note (pinned outline)

1. Problem: when is an adversarial audit "done"? (this page's framing)
2. Mechanism: charter-locked audit policy inside the contract digest;
   drift-to-change-the-rules is itself recorded (Mechanism section above)
3. Policies and failure modes: N1–N4 plus the countersign/pin/tracker-lock
   extensions; for each, the failure it forecloses (count-gamed
   convergence, laundering via unlabeled or impersonated severities,
   re-litigation, audit-as-unactionable-report, unilateral convergence,
   moved referents, out-of-band tracker rewrites)
4. Case study: the numbers, the severity trajectory, and the improvised
   ending the mechanism now formalizes
5. Experiment: the three-arm replay
6. Related work: kept minimal — the two future-policy sketches already
   recorded in `docs/GOALLOOP.md:371-388` (KS-stability stopping,
   arXiv:2510.12697; cross-vendor panels, arXiv:2606.19826) position the
   convergence-policy design space
7. Limitations (below), then availability (the tag) and venue-specific
   packaging

## Limitations (named honestly, verbatim candidates for the note)

- Single case study, single repository, single surface class (a
  deterministic profile-analysis tool with byte-parity contracts).
- One auditor model family (GPT-5.6-sol via `codex exec`) and one
  implementor family (Claude); no inter-auditor agreement data.
- Severity labels are assigned by interested parties: the auditor
  (incentive to inflate) and the triaging implementor (incentive to
  deflate). Countersign narrows this to a recorded two-role disagreement
  but does not close it; the preserved record quantifies the auditor side
  only.
- The convergence policies are evaluated post hoc on one trace; the replay
  cannot observe how a live auditor would have adapted to a different
  policy (findings are not policy-independent).
- The preserved record predates severity-at-ingest, ts/actor provenance,
  findings-digest headers, and countersign — arm 3's severities are
  reconstructed, and the era gap is itself reported (it also demonstrates
  the formats parse forward: legacy plain round headers parse with digest
  `None`, `model.py:70-75`).
- The trust boundary is the filesystem: every artifact is a plain local
  file and any local actor can forge any of them
  (`docs/GOALLOOP.md:345-358`, quoted not reworded). The note claims audit
  trails and recorded role-handshakes, never cryptographic guarantees.

## Venue and form

| Venue | Form | Typical deadline window | Fit |
| --- | --- | --- | --- |
| NeurIPS / ICLR workshops on LLM agents | 6–8 pp design note | Aug–Sep (NeurIPS ws) / Jan–Feb (ICLR ws) | primary target; the executor story of RFC T4-004 cites it |
| ICSE SEIP / SE4AI tracks | experience report | ~Oct for spring ICSE | the 10-round / 101-finding record is a genuine industrial-scale experience |
| arXiv (cs.SE) + this repo's docs | preprint; canonical copy | any time | the repo remains the citable identity either way |

Dates must be re-verified against each venue's current call before the
submission plan is committed. The note doubles as goalloop's citable
identity for publication plan A (`docs/rfcs/T4-006-paper-plan-evidence-gated-priors.md`),
which cites rather than absorbs it.

## Compliance and doc obligations

- Planning document only: no compliance-matrix edits, no `@covers` tests.
- The replay experiment, when scripted, follows the outside-the-default-lane
  rule above.
- `docs/GOALLOOP.md` and `docs/CLANKERPROF_ADVERSARIAL_AUDIT.md` are cited
  and quoted, never reworded (doc-sync discipline).

## Open questions

1. Should arm 3's re-triage rubric be authored blind (a rater who has not
   seen the fixes) to make the sensitivity analysis defensible, at the cost
   of a second-model dependency the note otherwise avoids?
2. Does the note include the countersign mechanism as a fifth claim with
   its own (new, small) case study — e.g. running one countersigned loop to
   completion first — or present it as shipped design with the trust-
   boundary caveat only? Recommendation: shipped design only; a live
   countersign trace is a natural camera-ready addition if a loop runs one
   before the deadline.
3. Whether to propose `ks_stability` (sequence-level stopping) in the note
   as future work or leave it entirely to `docs/GOALLOOP.md`'s recorded
   sketch — leaning cite-only, to keep the note's claims fully shipped.
