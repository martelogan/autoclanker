# autoclanker-sota-followup — requirements tracker

Single source of execution state for this goal loop. Every row is a checkable
requirement. `goalloop goal` exits 0 only when every row is `done` (or
`dropped` with a reason in Notes), every charter gate passes, and — when an
auditor is configured — the adversarial audit has converged.

Status vocabulary: `todo` | `doing` | `done` | `blocked` | `dropped`.

Checkpoint protocol: work lands in small clusters; each cluster is committed
only when its verification is green, flipping its rows to `done` in the same
commit. On interruption, resume from this file. Full per-item designs live in
the plan-of-record artifact "Autoclanker — Verified Execution Plan
(2026-07-17)"; each row's ID keys into that document.


## Wave T0 — One robustness playbook, everywhere

| ID | Requirement | Verify | Status | Notes |
| --- | --- | --- | --- | --- |
| T0-001 | Shared robustness primitives: atomic write, bounded advisory lock, single-write locked append | New tests/test_atomic_io.py: test_atomic_write_survives_simulated_crash (monkeypatch os.replace to raise after tmp write; original file bytes intact; no orphan tmp after a subsequ… | todo | effort S |
| T0-002 | Bounded timeouts on every bayes_layer subprocess, mapping expiry to status 'timeout' (CL-07a) | New tests (default lane, env-shrunk timeouts): test_json_subprocess_adapter_maps_timeout_to_timeout_status (stub command 'sleep 5' with AUTOCLANKER_SUBPROCESS_TIMEOUT_SEC=1 -> sta… | todo | effort M |
| T0-003 | Charter-carried per-gate timeout for goalloop CLI and adapter, with the only-when-set digest migration rule (CL-09b, CL-12d) | New tests in tests/test_goalloop.py: test_gate_timeout_maps_to_exit_124_and_timed_out_flag (charter gate_timeout_sec: 1, gate 'sleep 5'); test_gate_timeout_sec_joins_contract_dige… | todo | effort M |
| T0-004 | tmp+os.replace for every state write; exhaustive site rollout (CL-12a partial, substrate hygiene) | New tests/test_atomic_state_writes.py: test_manifest_write_is_atomic_under_simulated_crash (monkeypatched os.replace failure leaves prior manifest parseable); test_no_tmp_residue_… | todo | deps: T0-001; effort M |
| T0-005 | Quarantine corrupt observations.jsonl lines to a sidecar so status/fit never brick (CL-06a) | test_corrupt_observation_line_is_quarantined_not_fatal: append '{broken' to a live session's observations.jsonl; `autoclanker session status` rc 0 with quarantined_observation_cou… | todo | deps: T0-001; effort M |
| T0-006 | Observation run_id = hash(session, candidate, seed, replication, contract_digest) with dedup on ingest (CL-05b) | test_run_eval_is_idempotent_per_seed_replication_contract: two identical `session run-eval --seed 7 --replication-index 0` calls -> observation_count stays 1, second payload has d… | todo | deps: T0-004; effort M |
| T0-007 | candidate_id sanitized to a single path component (CL-06c) | test_run_eval_rejects_path_traversal_candidate_id: candidate_id '../../escape' -> rc 2 (ValidationFailure), no file created outside eval_runs/; test_frontier_payload_rejects_separ… | todo | effort S |
| T0-008 | session init clobber guard + --force with observation archival and provenance event (CL-05a) | test_session_init_refuses_existing_session_without_force (second init rc 3; prior manifest, beliefs_status, and observations byte-intact — inverse of the CL-05a probe); test_sessi… | todo | deps: T0-004; effort M |
| T0-009 | New `session relock-contract` verb with recorded provenance | test_relock_contract_records_provenance_and_updates_manifest: init a fixture session with metadata.benchmark_root, mutate a benchmark file (status shows drifted), relock with --re… | todo | deps: T0-008; effort S |
| T0-010 | run-eval/run-frontier drift guard: stop appending observations stamped with a stale locked contract (CL-06b) | test_run_eval_refuses_drifted_surface: init with metadata.benchmark_root fixture, run-eval ok; mutate a benchmark file; run-eval -> rc 3 with the drift message and observations.js… | todo | deps: T0-009; effort S |
| T0-011 | metric_provenance (real/heuristic/fixture/absent) on every observation + honest fixture-fallback stamping (CL-07b, CL-07c) | test_mid_session_fixture_fallback_is_stamped: init autoresearch adapter (allow_missing, valid repo_path), lock contract, break repo_path, run-eval -> either rc 3 via T0-010's drif… | todo | deps: T0-006; effort L |
| T0-012 | Objective aggregation excludes failed-gate and non-real observations; feasibility keeps them (CL-08b, CL-07c) | test_crashed_gate_metrics_never_enter_objective_aggregate: replicate the CL-08b probe (runtime_fail utility 10.0 + honest valid 0.0) -> crashed patch_hash aggregate has objective_… | todo | deps: T0-011; effort M |
| T0-013 | goalloop adapter: absent GOALLOOP_METRICS is a recorded failure, never silent zeros (CL-08a) | Extend the M4-008 block in tests/test_adapter_protocols.py (:348-492, @covers pinned — modify bodies/add tests, never rename): test_goalloop_adapter_flags_absent_metrics_as_failur… | todo | deps: T0-003, T0-011, T0-012; effort S |
| T0-014 | goalloop adapter isolation honesty: run gates in the isolated workspace, or record isolation_mode 'none' (CL-09a) | test_goalloop_adapter_runs_gates_in_isolated_workspace: gate 'touch RAN_HERE.marker' through the full session run-eval flow -> marker absent from the live loop root and execution_… | todo | deps: T0-011; effort M |
| T0-015 | goalloop audit ingest as a lock-guarded, findings-digest-idempotent transaction + `goalloop repair` verb (CL-12a, CL-12e) | test_audit_ingest_same_findings_file_twice_is_idempotent (second run already_ingested:true, audit status still 1 round, NO R2 rows, rounds_remaining unchanged — inverse of the CL-… | todo | deps: T0-001, T0-004; effort L |
| T0-016 | Timestamps + actor attribution on goalloop history and audit events; complete the goal/gate audit trail (CL-12b) | test_history_events_carry_ts_and_actor (GOALLOOP_ACTOR=probe; init/lock/gate/goal each produce a line with ts parseable as ISO-8601 UTC and actor=='probe'); test_goal_early_exits_… | todo | deps: T0-015; effort S |
| T0-017 | Institutionalize the playbook: M11 compliance-matrix family + AST enforcement test | uv run pytest tests/test_robustness_playbook.py tests/test_compliance_matrix.py --no-cov all green; deliberately removing timeout= from one subprocess call makes test_all_subproce… | todo | deps: T0-002, T0-003, T0-004, T0-005, T0-006, T0-008, T0-009, T0-010, T0-011, T0-012, T0-013, T0-014, T0-015, T0-016; effort M |

## Wave T1 — Make the decision core able to conclude

| ID | Requirement | Verify | Status | Notes |
| --- | --- | --- | --- | --- |
| T1-001 | Replicate-informed observation noise with a configurable floor (replace _MIN_OBSERVATION_NOISE) | New tests in tests/test_modeling.py: (1) test_observation_noise_tracks_replicate_variance — fixture adapter, evaluate one candidate with seeds 1,2,3 (replicates share patch_hash),… | todo | effort M |
| T1-002 | Remove _BASE_PREDICTION_VARIANCE; re-derive as unmodeled-feature prior variance | New test in tests/test_modeling.py: test_prediction_uncertainty_shrinks_with_replication — fixture adapter, empty bundle; evaluate the (matcher_compiled, plan_context_pair) candid… | todo | deps: T1-001; effort S |
| T1-003 | Pool completion: full-factorial enumeration up to the (configurable) limit + pool_coverage artifact | REGRESSION TEST reproducing the verified 2x2 omission (required): tests/test_modeling.py::test_generate_candidate_pool_enumerates_full_factorial_within_limit — build GeneRegistry.… | todo | effort M |
| T1-004 | Enforce hard_masks in pool generation AND ranking (subset pattern semantics) | New tests in tests/test_modeling.py, all @covers('M2-004') (shares the pool-integrity ID) or a dedicated M2-00x if preferred at implementation time — pick one and mirror it: (1) t… | todo | deps: T1-003; effort M |
| T1-005 | Wire preference_observations into the exact objective fit as pairwise-difference pseudo-observations | New tests in tests/test_modeling.py: (1) test_preference_belief_shifts_objective_posterior — fixture registry; compile a preference belief 'matcher_compiled pattern over plan_full… | todo | deps: T1-001; effort L |
| T1-006 | Thompson repairs: posterior-salted seed, one independent draw per batch slot, expected-utility feasibility folding | New tests in tests/test_modeling.py: (1) test_thompson_seed_rerolls_when_posterior_changes — fixture, same 8-candidate pool: fit with 2 observations then with 3; assert the two ra… | todo | deps: T1-002, T1-003, T1-004; effort L |
| T1-007 | Rebuild the commit gate: Phi of the joint-posterior contrast on the posterior-best candidate vs a policy incumbent, epsilon recalibrated to observed … | PRIMARY (the concrete solved-fixture spec): new test tests/test_modeling.py::test_commit_gate_fires_on_solved_fixture_within_30_evals, @covers('M2-006') — adapter = _make_fixture_… | todo | deps: T1-001, T1-002, T1-003, T1-006; effort L |

## Wave T2 — Close goalloop's trust core

| ID | Requirement | Verify | Status | Notes |
| --- | --- | --- | --- | --- |
| T2-001 | Reject severity-impersonating finding titles at audit ingest (CL-10 / GL-01) | New test in tests/test_goalloop.py: `test_audit_ingest_rejects_severity_impersonating_titles` (@covers("M10-002")) asserting: (a) init with --auditor and --audit-convergence no_ma… | todo | effort S |
| T2-002 | Error when --audit-convergence / --max-audit-rounds are passed without --auditor (GL-13 / CL-12c) | New test `test_init_rejects_audit_flags_without_auditor` (@covers("M10-002")) asserting: init with only --max-audit-rounds → exit 2, stderr contains "require --auditor", and NO ch… | todo | effort S |
| T2-003 | Exit-code namespace: EXIT_GOAL_BLOCKED=3 for structural goal blocks + empty-tracker floor check (CL-11b) | Updated existing tests (goal structural blocks 1→3): test_goal_blocks_while_requirements_are_pending (:177), test_goal_passes_only_when_rows_finish_and_gates_succeed (:199, drifte… | todo | effort M |
| T2-004 | Quarantine-don't-brick history parsing (corrupt JSONL lines surfaced, not fatal) | New test `test_corrupt_history_lines_quarantine_instead_of_bricking` (@covers("M10-004")): init a loop, append a garbage line (`not json {`) and a valid-JSON-non-dict line (`5`) t… | todo | effort M |
| T2-005 | Opt-in referent pinning: goalloop lock --pin-files with digest-joined content hashes (CL-11a) | New tests: (1) `test_lock_pin_files_records_hashes_and_goal_blocks_on_pin_drift` (@covers("M10-005")): init with gate './check.sh', write check.sh, all rows done, `goalloop lock -… | todo | deps: T2-003; effort L |
| T2-006 | Audit-log round-integrity validation (contiguous, non-duplicate round headers) | New test `test_audit_log_rejects_noncontiguous_or_duplicate_rounds` (@covers("M10-002")): after a legitimate round-1 ingest, (a) hand-append '\n## Round 99\n' → `goalloop audit st… | todo | effort S |
| T2-007 | Convergence countersign: auditor countersigns the converging round before converged flips (CL-11c) | New tests: (1) `test_countersign_gates_convergence_until_the_auditor_signs` (@covers("M10-006")): charter with audit.countersign true (hand-edit + lock, or extend _init_loop with … | todo | deps: T2-003, T2-006; effort L |
| T2-008 | Tracker row-mutation verbs (row add/edit/drop) with stamped provenance on all history events | New tests (@covers("M10-007")): (1) `test_row_verbs_add_edit_and_drop_with_recorded_provenance`: init; `row add A-02 --requirement 'wire it' --verify 'pytest -k wire'` → row appea… | todo | deps: T2-003; effort L |
| T2-009 | Opt-in tracker lock: block goal when the tracker changed outside the CLI (charter tracker_locked: true) | New tests (@covers("M10-008")): (1) `test_tracker_lock_blocks_hand_edits_until_accepted`: init, hand-add `tracker_locked: true` to the charter frontmatter, `goalloop lock --accept… | todo | deps: T2-003, T2-004, T2-005, T2-008; effort M |

## Wave T3 — Plug the evidence layer into its socket

| ID | Requirement | Verify | Status | Notes |
| --- | --- | --- | --- | --- |
| T3-001 | Dual-axis compare gate: regression requires BOTH share and absolute-time increase (Python + Rust, compare.v2) | 1) New Python tests in tests/test_clankerprof.py: test_clankerprof_compare_absolute_speedup_is_not_a_regression (exact verifier probe: before total 10000000000, slices app pct 50/… | todo | effort L |
| T3-002 | Distinct exit code for 'regression found' (5) across standalone, umbrella, and clankerprof-rs | 1) Updated pinned tests assert 5: test_clankerprof_compare_exits_nonzero_for_regression_gate (tests/test_clankerprof.py:4505) and test_clankerprof_compare_output_receipt_preserves… | todo | deps: T3-001; effort S |
| T3-003 | Multi-run compare: repeatable --before/--after pairs with a paired-t significance gate (Python + Rust) | 1) Python tests: test_clankerprof_compare_multi_run_paired_gate (n=3 where a mean share regression is significant → regression; same means with high variance → t_stat below critic… | todo | deps: T3-001, T3-002; effort L |
| T3-004 | compare --emit-goalloop-metrics / --emit-eval-evidence: machine lines for the goalloop conduit (Python + Rust) | 1) test_clankerprof_compare_emits_goalloop_metrics_line: run via clankerprof.cli.main and autoclanker.cli.main; assert stdout = verdict JSON then exactly one GOALLOOP_METRICS= lin… | todo | deps: T3-001, T3-002; effort M |
| T3-005 | goalloop adapter: GOALLOOP_EVIDENCE conduit, metrics-provenance flag, SPEC §3.5 designated-evidence amendment, eval_result schema | 1) New test in tests/test_adapter_protocols.py: test_goalloop_adapter_preserves_gate_evidence_and_metrics_provenance @covers('M4-009') — gate echoes both lines; observation has ev… | todo | deps: T3-004; effort M |
| T3-006 | `autoclanker session next`: one verb chaining suggest → run-eval → refit | 1) tests/test_session_compliance.py: test_session_next_chains_suggest_eval_and_fit @covers('M3-016') — fixture adapter session: `session next` returns selected_candidate == ranked… | todo | effort M |
| T3-007 | Ship deterministic sample pprof profiles under examples/clankerprof/profiles/ | 1) `uv run clankerprof facts --profile examples/clankerprof/profiles/before.pb.gz` exits 0 with schema_version clankerprof.sample_facts.v2. 2) The documented three-command walk in… | todo | deps: T3-001; effort S |
| T3-008 | End-to-end acceptance: profile A/B → compare-as-goalloop-gate → adapter observation with real provenance → fit → suggest | `uv run pytest tests/test_adapter_protocols.py::test_profile_compare_evidence_flows_into_session_posterior --no-cov` green in the default lane (no cargo, no network, no API keys);… | todo | deps: T3-001, T3-002, T3-004, T3-005, T3-006; effort M |

## Wave T4 — SOTA differentiation (design RFCs + publication)

| ID | Requirement | Verify | Status | Notes |
| --- | --- | --- | --- | --- |
| T4-001 | RFC: Eval-surface hardening — held-out gate splits in the locked contract, real environment digests, change-point monitoring on the observation stream | RFC exists and is complete: `test -f docs/rfcs/T4-001-eval-surface-hardening.md` and `grep -c '^## ' docs/rfcs/T4-001-eval-surface-hardening.md` >= 5 with required headings: 'Hold… | todo | effort M |
| T4-002 | RFC: DynaBO-style evidence-adaptive prior discounting with misleading-prior detection, recorded as an artifact | `test -f docs/rfcs/T4-002-prior-evidence-discounting.md`; RFC contains headings 'Discount statistic', 'Hook points', 'Artifact shape', 'Config', 'Interactions with T0/T1', 'Compli… | todo | effort M |
| T4-003 | RFC: TRIPLE-style racing for replicate allocation, sized by paired-noise decomposition | `test -f docs/rfcs/T4-003-replicate-racing.md`; contains headings 'Where replicate decisions live today' (must state: nowhere; dead yaml block lines 71-77), 'Racing rule', 'Paired… | todo | deps: T4-002; effort M |
| T4-004 | RFC: Posterior-governed parallel fan-out — batch suggest, executor claim/report protocol, crash semantics | `test -f docs/rfcs/T4-004-parallel-fanout.md`; headings: 'Batch draw semantics', 'run_id and idempotency (T0 tie-in)', 'Claim/report protocol and crash semantics', 'Concurrency ha… | todo | deps: T4-003; effort L |
| T4-005 | RFC: Diff/patch-backed gene surface — candidate = agent-authored code change as a first-class genotype | `test -f docs/rfcs/T4-005-patch-genes.md`; headings: 'Genotype encoding and patch catalog', 'Shared feature extraction', 'Eval contract pinning', 'Minimal viable slice (patchset a… | todo | deps: T4-001; effort L |
| T4-006 | Publication plan A: 'Evidence-gated priors under contract-locked evaluation' — positioning vs DynaBO and SpecBench/MALT | `test -f docs/rfcs/T4-006-paper-plan-evidence-gated-priors.md`; contains a claims table (>=3 rows citing file:line for each mechanism), an experiment matrix with an explicit 'bloc… | todo | deps: T4-001, T4-002; effort M |
| T4-007 | Publication plan B: goalloop audit-convergence design note | `test -f docs/rfcs/T4-007-audit-convergence-note.md`; contains the four claims with file:line citations into goalloop/model.py, a data-availability section naming the tag clankerp… | todo | effort S |

## Wave S8 — Distribution, adoption, and process institutionalization

| ID | Requirement | Verify | Status | Notes |
| --- | --- | --- | --- | --- |
| S8-001 | Standalone `goalloop` PyPI distribution + release path (staging-based dual-dist, lockstep versions) | 1) `uv run python scripts/release/build_goalloop_dist.py` emits dist/goalloop-0.1.0-py3-none-any.whl + sdist. 2) Fresh venv smoke: pip install the wheel; `goalloop init --name smo… | todo | effort M |
| S8-002 | Claude Code stop-hook recipe + Codex driver: shipped example glue with goalloop goal as exit oracle and goalloop handoff as iteration prompt | tests/test_goalloop_recipes.py (default lane): 1) `bash -n` passes on both scripts; 2) settings.snippet.json parses as JSON and the referenced script path exists; 3) end-to-end si… | todo | deps: S8-001; effort S-M |
| S8-003 | '/goal with receipts' comparison page (goalloop vs Codex /goal vs Claude Code /goal) | Page exists with the table and limitations section; README and docs/GOALLOOP.md link it; `uv run pytest tests/test_compliance_matrix.py --no-cov` green (README edits are additive)… | todo | deps: S8-002; effort S |
| S8-004 | pi-autoclanker post-merge checklist: goalloop_lock tool, behavior-parity decision (scope, don't refresh), and same-push load-bearing enforcement fixe… | In pi-autoclanker with .local/dev/bin on PATH (pnpm requirement, CL-15e): `npx vitest run --config configs/vitest.config.ts` green with coverage >= 90% on branches/functions/lines… | todo | effort L |
| S8-005 | Document the external adapter wire protocol in docs/INTEGRATIONS.md + shipped runnable subprocess reference adapter | tests/test_subprocess_adapter_example.py (default lane): 1) `autoclanker adapter validate-config --input examples/adapters/subprocess_echo.yaml` and `adapter probe` handlers retur… | todo | effort M |
| S8-006 | Bundled deterministic sample pprof profile + 60-second clankerprof quickstart | 1) tests/test_clankerprof_sample_profile.py: build_sample_profile_bytes() == checked-in file bytes (pin); `slices --profile examples/clankerprof/sample.pb.gz` yields JSON with >0 … | todo | effort M |
| S8-007 | README positioning update: measurement thesis (arXiv 2607.01211), goalloop install line, links to comparison page and quickstart | `uv run pytest tests/test_compliance_matrix.py --no-cov` green; README contains the arXiv link (verified-resolving), the install line, and both doc links; ./bin/dev check green. | todo | deps: S8-001, S8-002, S8-003, S8-006; effort S |
| S8-008 | Tier-0 playbook as compliance family M11: AST-enforced subprocess-timeout ratchet + shell=True allowlist + PR-checklist/CLAUDE.md institutionalization | 1) `uv run pytest tests/test_robustness_playbook.py tests/test_compliance_matrix.py --no-cov` green on the current tree (baseline exactly covers the 11 sites). 2) Mutation spot-ch… | todo | effort M |
