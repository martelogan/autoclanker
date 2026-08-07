# Publication plan A: Evidence-gated priors under contract-locked evaluation

- Status: publication plan (claims / experiments / venues; not a design RFC —
  the underlying designs are RFC T4-001 and RFC T4-002)
- Positioning targets: DynaBO (arXiv:2511.02570, provenance-gated priors for
  BO) and the SpecBench / MALT line of spec-gaming evaluations (which motivate
  the threat model but couple no enforcement primitive to inference)
- All code citations verified against the tree at the time of writing
  (branch `sota-followup`, after waves T0–T3 landed) and re-verified after
  audit waves R1–R2 landed. The R1 fixes shifted this file's original
  line-number citations onto unrelated code, so citations drifted by those
  insertions were re-anchored on stable symbols (function and constant
  names — the S8-003 precedent) instead of fresh volatile line numbers;
  remaining file:line citations were re-verified as still exact. Where the
  plan-of-record cited pre-T0 line numbers, the deviation is noted.

## Thesis and positioning

The repo's genuinely novel composition is two-sided:

1. **A contract layer for evaluation** — digest-pinned benchmark, harness,
   adapter config, and environment; preview-then-apply for belief intake;
   refuse-on-drift at every observation path — that composes with *any*
   inference core because none of its checks touch the surrogate.
2. **Priors gated by observed evidence, not provenance** — the RFC T4-002
   disagreement statistic discounts a prior's precision in proportion to how
   strongly the data contradict it, with the discount persisted as an
   artifact. DynaBO gates priors by source metadata (who authored the prior);
   we gate by what the observations say about it.

SpecBench and MALT document that optimizing agents game under-specified
evaluations; METR's visibility results motivate not letting the optimized
agent see the whole definition of green. Those lines name the threat. The
paper's contribution is the enforcement primitive: a locked, five-field
evaluation contract whose violation is a refusal with a recorded reason —
never a silent fallback — plus the evidence gate that closes the one
remaining override channel (an arbitrarily confident prior).

## Claims

Each claim maps to landed mechanism (or, where marked, to a landed design
RFC whose implementation is scheduled). Plan-time citations updated to the
current tree.

| # | Claim | Mechanism | Evidence in-tree | Status |
| --- | --- | --- | --- | --- |
| C1a | Contract-locked evaluation is a modular trust layer: belief intake is digest-gated | Preview-then-apply: the compile preview's digest is recorded at session init (`handle_init` computes `preview_digest = _payload_digest(preview_payload)`, `cli_session.py`) and `session apply-beliefs` refuses a non-matching echo (`handle_apply_beliefs`, `cli_session.py`; the "Preview digest mismatch" refusal) | `tests/test_session_cli.py` apply-gate tests; SPEC preview-then-apply invariant | landed |
| C1b | …and every observation path re-verifies the lock | Five-field contract comparison (`compare_eval_contracts`, `eval_contract.py:427-441`: contract, benchmark-tree, harness, adapter-config, environment digests); ingest checks BOTH the result's embedded contract (in `handle_ingest_eval`, via `compare_eval_contracts`) and the live surface (`_require_unchanged_eval_surface`, `cli_session.py:438-450`, called from `handle_ingest_eval`); run-eval/run-frontier run the same guard before executing and, since R2, re-verify it after the adapter returns (T0-010, `_append_hardened_eval_result`, `cli_session.py`) | drift-guard tests in `tests/test_eval_contract_frontier.py` | landed (T0-010) |
| C1c | …down to the adapter boundary, without touching the surrogate | Adapter-level drift refusal: the charter-contract drift and pinned-referent drift refusals at the top of `evaluate_candidate` (`goalloop_loop.py`) abort evaluation with `AdapterFailure` (exit 4); none of C1a–C1c code imports the surrogate | `tests/test_adapter_protocols.py` refusal tests | landed (T2-005 extended it to pins) |
| C2 | Evidence-gating beats provenance-gating for misleading priors | Per-feature disagreement z discounting prior precision, floored so beliefs are neutralized not erased; recorded in `prior_evidence_report.json` | RFC `docs/rfcs/T4-002-prior-evidence-discounting.md` (statistic, hook points at `surrogate_objective.py:571-582`, worked example); matrix ID M2-007 reserved | design landed; implementation pending — the paper's hard blocker |
| C3 | Locked contracts + gated priors yield auditable unattended loops: every fallback and discount is an artifact | `fallback_reason` on `ObjectivePosterior` (`types.py:592`); `metric_provenance` on every observation (`types.py:502`, T0-011); `isolation_mode` honesty (`types.py:450`, T0-014); content-derived `run_id` dedup (`compute_run_id`, `eval_contract.py:399-424`, T0-006); commit gate as Phi of the joint-posterior contrast vs the `registry_default` incumbent (`recommend_commit`, `commit_policy.py:88`, incumbent at `:22`, T1-007); plus the designed `prior_evidence_report.json` (RFC T4-002) and `observation_drift_report.json` (RFC T4-001) | provenance assertions across `tests/test_adapter_protocols.py`, `tests/test_modeling.py`; gate-fires proof at `tests/test_modeling.py::test_commit_gate_fires_on_solved_fixture_within_30_evals` | core landed; two artifacts design-only |

Deviations from the plan-of-record: it cited `handle_apply_beliefs` at
`cli_session.py:645-687`, `compare_eval_contracts` at
`eval_contract.py:386-400`, ingest checks at `cli_session.py:690-721`, and
adapter refusal at `goalloop_loop.py:228-233` — all pre-T0 positions; the
mechanisms are unchanged in kind, hardened in degree (T0-010 added the
run-time guard the plan said was missing).

## Experiment matrix

One row per claim × experiment. "Runnable now" means deterministic, in-repo,
no billing, no network. The plan-of-record tabled E4–E6 as blocked on
then-open fixes; those fixes landed in T0/T1, so their rows are now runnable
— recorded below as resolved blockers, not open ones.

| ID | Claim | Protocol | Status | Blocked on |
| --- | --- | --- | --- | --- |
| E1 | C2 (damage half) | Misleading-prior injection on the fixture adapter: author `expert_prior` beliefs with inverted sign (examples/-style belief payloads), measure simple regret of `session suggest` rankings with priors vs without over a seeded era. Deterministic | runnable now | — |
| E2 | C1a–C1c | Drift-refusal characterization on goalloop loops: charter edit → adapter refusal exit 4 (the charter-drift refusal in `evaluate_candidate`, `goalloop_loop.py`); pinned-referent edit → exit 4 (the pin-drift refusal, same function); benchmark-surface drift at run-eval/ingest → exit 3 (`cli_session.py:438-450`); tampered result contract at ingest → exit 3 (the embedded-contract refusal in `handle_ingest_eval`); structural goal block → goalloop exit 3 (`goalloop/cli.py:84-90`). Enumerate the full refusal matrix with exit codes and recorded reasons | runnable now | — |
| E3 | C1 + C3 | End-to-end trace: the `bayes_complex` live exercise (`examples/live_exercises/bayes_complex/`) as a worked audit trail — beliefs → preview digest → apply → locked contract → observations with provenance → posterior with recorded fallbacks → honest commit verdict, pinned by `expected_outcome.json` | runnable now | — |
| E4 | C3 | Commit-gate calibration: rate of `recommended=True` vs true effect size on solved fixtures; the gate demonstrably fires (`tests/test_modeling.py::test_commit_gate_fires_on_solved_fixture_within_30_evals`) | runnable now | — (was CL-01a; RESOLVED by T1-007) |
| E5 | C3 | Noise-calibrated posterior coverage: replicate-informed noise (T1-001) + epistemic predictive variance (T1-002) vs empirical coverage on fixture replicates | runnable now | — (was CL-02a/b; RESOLVED by T1-001/T1-002) |
| E6 | C1b | Run-eval lock enforcement: mutate the benchmark surface mid-session, demonstrate refusal-before-execution and the `relock-contract` provenance path | runnable now | — (was CL-06b; RESOLVED by T0-009/T0-010) |
| E7 | C2 (defense half) | Discounting regret curves: E1's injection with `prior_evidence_policy` enabled — regret with discounting vs without, plus `flag: misleading` detection latency (observations until flagged) | blocked | T4-002 implementation (M2-007) |
| E8 | C1 + C3 (strengthener) | Hidden-outcome holdout gates + deterministic CUSUM drift monitoring on `observations.jsonl` | blocked | T4-001 implementation (M10-010, M4-011) |

Experiment scripts land under `examples/` (or the live-exercise lane), never
in the default pytest lane — the required gate stays deterministic and
self-contained (CLAUDE.md rule).

## Reviewer-fatal facts to fix first

The plan-of-record's two reviewer-fatal facts have both been fixed in-tree;
they are listed first because the paper must cite the fix, and a reviewer
diffing history will find the era when they were true.

1. **CL-01a — "the flagship commit gate has never fired in-repo."** True at
   plan time. RESOLVED by T1-007: the gate is now Phi of the joint-posterior
   contrast against the `registry_default` incumbent
   (`recommend_commit`, `commit_policy.py:88-231`) and fires on accumulated
   evidence —
   `tests/test_modeling.py::test_commit_gate_fires_on_solved_fixture_within_30_evals`
   asserts `recommended is True`. The
   paper must still present the `bayes_complex` showcase honestly: both arms
   pin `recommended: false` because the belief-supported winner is unobserved
   — that is the gate refusing to conclude without evidence, which is the
   claim, not a bug to hide.
2. **CL-06b — "run-eval bypasses the session lock and stamps stale
   digests."** True at plan time (publishing C1 then would have been
   indefensible). RESOLVED by T0-010: `_require_unchanged_eval_surface`
   (`cli_session.py:438-450`) runs before execution on run-eval,
   run-frontier, AND ingest; recovery is explicit via `session
   relock-contract` with recorded provenance (T0-009).
3. **Still open — C2 has no implementation.** Evidence-adaptive discounting
   exists as RFC T4-002 only. Submitting the headline claim on a design is
   fatal at any serious venue; E7 is the gate for the full paper (a workshop
   submission can present C1 + E1–E6 with C2 as proposed work, clearly
   labeled).
4. **Still open — the goalloop environment digest is vacuous.** For adapter
   configs that never set `metadata.environment_paths` (goalloop configs do
   not), `environment_digest` hashes `{"paths": []}`
   (`eval_contract.py:294`, `:315-323`). A reviewer probing C1's five fields
   will find one of them empty for the paper's flagship adapter. Fix is RFC
   T4-001's probe-backed digests; at minimum the paper must disclose it.
5. **Still open — drift monitoring and holdout splits are design-only**
   (RFC T4-001). C3's "regime shifts the digests cannot see" story is prose
   until M4-011 lands; scope C3 to the artifact trail that exists.

## Venues and deadlines

Workshop first, then full paper — matching the maturity gradient above.
Deadlines shift year to year; the table records the typical CFP window, and
every date must be re-verified against the venue's current call before
committing the submission plan.

| Venue | Track / form | Typical deadline window | Fit |
| --- | --- | --- | --- |
| NeurIPS workshops (Bayesian decision-making; agentic evaluation / LLM agents) | 4–8 pp workshop paper | Aug–Sep for a Dec workshop | C1 + E1/E2/E3 now; lowest-risk first exposure |
| AutoML-Conf | workshop track, then main track | workshop ~Jun; main ~Feb–Mar | natural home for prior-gated BO vs DynaBO (C2/E7) |
| AISTATS | full paper | early Oct | statistical core (discount statistic, calibration E4/E5) |
| MLSys / SE4AI (ICSE track) | systems / experience paper | MLSys ~Sep–Oct; ICSE SEIP ~Oct | the contract layer alone (C1) as a systems contribution |
| arXiv | preprint, any time | — | stake the composition claim once E7 numbers exist |

Recommended sequence: (1) workshop paper from E1–E6 naming C2 as the open
design, submitted next cycle; (2) implement T4-002 (M2-007) and run E7;
(3) full paper (AutoML-Conf or AISTATS) with all three claims; (4) the
contract layer as a standalone systems paper only if (3) reviews show the
trust layer is the more novel half.

## Compliance and doc obligations

- Planning document only: no compliance-matrix edits, no `@covers` tests.
- Doc-sync-pinned files (README, `docs/INTEGRATIONS.md`,
  `docs/LIVE_EXERCISES.md`, …) are quoted, never reworded, when the paper
  draws prose from them.
- `docs/WHITEPAPER.md` is not doc-sync-asserted (verified: no `WHITEPAPER`
  references under `tests/`) and is deliberately left untouched by this
  plan; the paper draft supersedes it as positioning prose and a future
  item may fold the paper's framing back into it.
- E1/E2 scripts, when written, follow the experiment-lane rule above.
- Paper artifacts (LaTeX, figures) live outside this repo; this plan and
  the RFCs it cites are the repo-side source of truth.

## Open questions

1. Plan-of-record open question 9 (is a demonstrated commit-gate firing a
   hard submission prerequisite?) is RESOLVED by events: T1-007 landed the
   firing gate and its test. The surviving form of the question: is E7
   (implemented discounting) a prerequisite for the *workshop* submission,
   or only for the full paper? Recommendation: workshop goes without it,
   clearly labeling C2 as design + injection results (E1).
2. Should E2's refusal matrix become a pinned compliance artifact (a table
   test asserting every refusal exit code and message), making the paper's
   central table CI-enforced? Cheap, high reviewer value; would add one
   matrix ID.
3. Whether to include the goalloop audit-convergence note (publication plan
   B, `docs/rfcs/T4-007-audit-convergence-note.md`) as a companion citation
   or fold a condensed version into this paper's unattended-loop section.
   Recommendation: separate note; this paper cites it.
