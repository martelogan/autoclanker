---
name: autoclanker-sota-followup
gates:
- ./bin/dev check
audit:
  auditor: codex exec --sandbox read-only -m gpt-5.6-sol -C . -
  max_rounds: 10
  convergence: no_major
  notes: 'Scope: the T0-T3 + S8 waves of the verified execution plan (T4 rows are
    RFC documents, audit their internal consistency and claim grounding only).
    Verify claims by reading code and running the named acceptance tests; prefer
    single-hypothesis fixtures over fuzzing-style byte-mutation sweeps (external
    auditor platforms content-filter those). Do not re-raise refuted findings
    without new evidence. Contract-digest compatibility is in scope: any change
    that silently alters existing locked-charter digests is a critical finding.'
---

# Charter: autoclanker-sota-followup

## Outcome

The verified 2026-07-17 execution plan is implemented: the Tier-0 robustness
playbook (timeouts, atomicity, idempotency, quarantine, honest provenance)
holds across bayes_layer, adapters, and goalloop; the decision core can
conclude (commit gate fires on a solved fixture within 30 evals); goalloop's
trust core is mechanically sound (structured severity, referent pinning,
countersigned convergence); clankerprof's compare gate is dual-axis and
plugged into the goalloop conduit; the T4 RFCs and both publication plans
exist as documents; and the S8 distribution wave (goalloop dist, stop-hook
recipe, comparison page, pi post-merge items, M11 compliance family) is done.

## Evidence

`./bin/dev check` green at every cluster commit (the charter gate); each
tracker row's Verify column names its acceptance test or command from the
plan-of-record; new compliance IDs (M11 family and per-item @covers) enforced
by tests/test_compliance_matrix.py; the solved-fixture commit-gate test and
the 2x2 pool-completeness regression test pass; Python/Rust parity suite green
for every clankerprof change.

## Scope bounds

No redesign of the architecture — this loop applies the verified plan. No new
subsystems beyond those named in the tracker. pi-autoclanker work is limited
to the S8-004 post-merge checklist (branch from pi main @ 4453ecf). T4 items
deliver RFC documents only; their implementations are follow-on loops. Do not
edit the frozen python-oracle archive or fixture in pi-autoclanker.

## Stop conditions

Escalate instead of iterating when: a fix requires breaking an existing locked
contract digest without a documented migration; a compliance-pinned test or
showcase expectation conflicts with a planned behavior change in a way the
plan did not anticipate; PyPI naming decisions block S8-001; or any open
question in the plan-of-record's decision queue turns out to gate a T0/T1 item.
