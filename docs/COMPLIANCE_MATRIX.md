# COMPLIANCE_MATRIX.md

This document mirrors the machine-readable acceptance matrix at [`tests/compliance_matrix.json`](../tests/compliance_matrix.json). The matrix is enforced by targeted behavioral tests plus focused doc-sync checks; it is not intended to replace those tests with substring matching alone. Live entries additionally require running their corresponding live lane so the live behavioral tests execute inside the real lane rather than relying on mark metadata alone.

| ID | Gate | Description |
| --- | --- | --- |
| `M0-001` | `required` | Project surfaces expose autoclanker identity cleanly and consistently. |
| `M0-002` | `required` | CLI exposes the required command families for beliefs, eval, adapter, and session workflows. |
| `M1-001` | `required` | JSON and YAML belief examples validate into typed belief batches. |
| `M1-002` | `required` | Invalid payloads fail with stable machine-readable validation errors. |
| `M1-003` | `required` | Compiled-prior preview is machine-readable and schema-valid. |
| `M1-004` | `required` | Adapter config examples validate successfully. |
| `M1-005` | `required` | Rough ideas canonicalize through deterministic or hybrid pipelines with inspectable provenance, while unresolved text stays metadata-only. |
| `M2-001` | `required` | Evaluation aggregation is patch-hash-aware and deterministic. |
| `M2-002` | `required` | Objective and feasibility surrogates apply runtime prior decay and observation weight. |
| `M2-003` | `required` | Eval-result validation preserves intended and realized genotype order. |
| `M2-004` | `required` | Automatic candidate pools enumerate the joint factorial space up to the configured limit and record pool coverage in posterior artifacts, and hard-exclude masks are enforced in pool generation and ranking. |
| `M2-005` | `required` | Preference beliefs enter the objective fit as pairwise-difference pseudo-observations; posteriors must respond to them. |
| `M2-006` | `required` | The commit gate evaluates the posterior-best candidate against the incumbent policy under the joint posterior and recommends commit on a solved fixture surface within 30 evaluations. |
| `M3-001` | `required` | Session artifacts live under a configurable filesystem root. |
| `M3-002` | `required` | Session state resumes from files with manifest-backed status metadata. |
| `M3-003` | `required` | Commit decisions are persisted as structured session artifacts. |
| `M3-004` | `required` | Session ingest rejects eval results from the wrong era. |
| `M3-005` | `required` | Session artifacts persist surface snapshots, overlays, canonicalization summaries, and influence summaries for reproducible hybrid runs. |
| `M3-007` | `required` | session init captures and persists a locked eval contract with digests for the benchmark tree, eval harness, adapter config, and environment inputs. |
| `M3-008` | `required` | Session status exposes current-versus-locked eval-contract drift for hardened sessions. |
| `M3-009` | `required` | session run-eval executes one candidate under isolated execution and records execution metadata. |
| `M3-010` | `required` | session ingest-eval, session run-eval, and session run-frontier reject missing or mismatched eval-contract digests for hardened sessions. |
| `M3-011` | `required` | Per-candidate eval run artifacts persist under eval_runs/ with echoed eval-contract metadata. |
| `M3-012` | `required` | session run-frontier executes a frontier batch under the locked eval contract and persists the resulting frontier state. |
| `M3-013` | `required` | session run-eval records contract-scoped lease and soft-stabilization metadata for measured execution when the active eval policy requires it. |
| `M3-014` | `required` | Session artifacts expose belief-delta and proposal-ledger JSON outputs through status artifact paths, and `RESULTS.md` renders matching belief-change and proposal sections. |
| `M3-015` | `required` | session review-bundle derives a normalized prior/run/posterior/proposal review model from existing session artifacts, and `RESULTS.md` renders matching review sections without persisting a default review-bundle JSON artifact. |
| `M3-016` | `required` | session next chains suggest, run-eval, and posterior refresh into one verb: it selects the top acquisition-ranked candidate, evaluates it under the locked eval contract, appends the observation, and refreshes posterior artifacts, without bypassing the preview-then-apply gate. |
| `M4-001` | `required` | The fixture adapter exercises the full loop without external dependencies. |
| `M4-002` | `required` | Generic python_module adapters can probe and execute without fixture fallback. |
| `M4-003` | `required` | Generic subprocess adapters can probe and execute through JSON-over-stdio. |
| `M4-004` | `required` | Adapter CLI commands work non-interactively for list, validate-config, and probe. |
| `M4-005` | `required` | adapter surface exposes semantic metadata plus higher-level strategy and risk families. |
| `M4-006` | `required` | Frontier inputs preserve candidate lineage metadata, normalized family budget allocations, and heuristic merge suggestions across suggest, status, and persisted session artifacts. |
| `M4-007` | `required` | First-party adapters capture eval contracts and preserve isolated execution metadata when delegating through repo, module, or subprocess shims. |
| `M4-008` | `required` | The goalloop adapter kind treats a goal loop's charter gates as the locked benchmark surface: candidate genotypes reach gates as GOALLOOP_GENE_* environment variables, gate exit codes and GOALLOOP_METRICS output (exactly one stdout line; absent metrics are a recorded failure unless the adapter config allows missing metrics) become eval results carrying the loop's contract digest, gates run in the session's isolated workspace when one is provided (recording isolation_mode none otherwise), and evaluation is refused when the loop contract has drifted from its lock. |
| `M4-009` | `required` | goalloop gates may emit a GOALLOOP_EVIDENCE={...} JSON line; its keys are preserved into the observation's evidence_metadata with the adapter's reserved provenance keys protected, and observations record whether any GOALLOOP_METRICS line was reported. |
| `M4-010` | `required` | Profile evidence flows end-to-end: a clankerprof compare gate run by the goalloop adapter yields an eval observation whose utility derives from GOALLOOP_METRICS, whose evidence_metadata carries validated clankerprof_compare evidence next to the loop contract digest, and which feeds session fit and suggest. |
| `M5-001` | `required` | The first-party autoresearch adapter uses a real contract target when present. |
| `M5-002` | `required` | The first-party cevolve adapter uses a real contract target when present. |
| `M1-LIVE-001` | `live` | A billed model-provider canonicalization lane can resolve rough parser ideas into typed beliefs through the public CLI. |
| `M5-LIVE-001` | `live` | The live autoresearch lane binds a real upstream checkout through the first-party adapter without fixture fallback and surfaces whether metrics came from repo subprocess output or the repo-subprocess heuristic fallback. |
| `M5-LIVE-002` | `live` | The live cevolve lane binds a real upstream checkout through the first-party adapter without fixture fallback and surfaces whether evaluation used the repo benchmark subprocess or the private-session fallback. |
| `M6-001` | `required` | Session workflows enforce a preview-then-apply gate before beliefs become active. |
| `M6-002` | `required` | CLI failures return stable JSON errors and nonzero exit codes. |
| `M6-003` | `required` | session apply-beliefs is available as a non-interactive CLI command. |
| `M6-004` | `required` | Machine-readable CLI commands support --output when users place it after the subcommand as well as in the root-global position. |
| `M6-LIVE-001` | `live` | A billed live canonicalization session measurably changes parser candidate ranking relative to unresolved proposal-only ideas. |
| `M7-LIVE-001` | `live` | A billed model-provider path can promote rough advanced-authoring ideas into expert_prior and graph_directive beliefs through the public canonicalize-ideas CLI. |
| `M7-001` | `required` | A human-readable compliance mirror stays synchronized with the machine-readable matrix. |
| `M7-002` | `required` | Example adapter configs and docs stay runtime-consistent while treating checkout paths as optional rather than mandatory. |
| `M7-003` | `required` | The Bayes showcase example stays executable and proves belief-guided CLI sessions outperform control on the documented toy scenario. |
| `M7-004` | `required` | Human-readable code showcase examples stay documented, runnable, and numerically aligned with their intended optimization stories. |
| `M7-005` | `required` | Beginner live-exercise docs expose minimum required files, bounded belief fields, and low-cruft replay commands. |
| `M7-006` | `required` | Comparative zero-eval cold-start lanes show typed canonical Bayes guidance outperforming control and proposal-only baselines on the parser target. |
| `M7-007` | `required` | The advanced belief authoring skill stays aligned with the CLI and a provider-agnostic workflow for promoting rough ideas into expert_prior and graph_directive authoring. |
| `M7-008` | `required` | Public docs clearly distinguish the non-billed upstream-live lane from the billed model-provider live lane. |
| `M7-009` | `required` | The primary repo docs focus on the current library and contributor workflow rather than internal handoff or scaffold artifacts. |
| `M7-010` | `required` | The advanced skill and belief-input docs describe the common LLM-assisted workflow from rough ideas to advanced typed Bayes specs, with JSON preferred for machine-authored outputs. |
| `M7-011` | `required` | A second deterministic frontier-heavy benchmark shows normalized budget allocations and heuristic merge-suggestion artifacts on the parser target rather than only cold-start ranking lift. |
| `M8-001` | `required` | The standalone bigbets package validates one structured versioned portfolio registry and renders schema-versioned JSON, CSV, Markdown, Mermaid, Excalidraw, SVG, static HTML, and editable static-site artifacts, with autoclanker exposing a convenience alias. |
| `M8-002` | `required` | The issue-seed generator turns evidence, benchmark, and rough-lane seed input into a portable issue body, autoclanker ideas, run contract, lane ledger, kickoff prompts, executable headless command, deterministic default canonicalization, and optional host-adapter contract without requiring hosted services or provider secrets. |
| `M9-001` | `required` | The standalone clankerprof package decodes raw and gzipped pprof CPU profiles into a typed, language-neutral call graph model without requiring generated protobuf code at runtime. |
| `M9-002` | `required` | clankerprof preserves target-function attribution semantics by assigning target-contained sample self time to configured categories with complete Other catch-all attribution. |
| `M9-003` | `required` | clankerprof supports Ruby runtime rule packs for core-class/native semantic labeling, simplified versus verbose categories, runtime-internal folding, semantic caller tracking, and proportional CPU attributables without hardcoding Ruby as the core engine. |
| `M9-004` | `required` | As secondary migration coverage, clankerprof covers profile slicing with slice path attribution, generic declarative metadata, filters, collapse rules, attribution overrides, JSON slice output, and structured profile comparison without defining target-attribution semantics. |
| `M9-005` | `required` | clankerprof is usable both as a standalone CLI and through the autoclanker pprof alias, with machine-readable JSON results, file output for report formats, and regression comparison for slice or boundary reports. |
| `M9-006` | `required` | clankerprof exposes a stable versioned sample-facts JSON contract and projection-neutral fact index so target, boundary, slice, semantic-caller, and compare projections can share one decoded profile surface. |
| `M9-007` | `required` | clankerprof supports declarative scope decomposition with cost kinds, scope rollups, owner breakdowns, residual exclusions, calibrated attributables, expression selectors, configured cost-kind selectors, runtime-label selectors, legacy boundary/category/domain aliases, and cached frame-selector matching. |
| `M10-001` | `required` | goalloop provides a deterministic, host-neutral goal-loop contract: file-backed charter, tracker, and history state with wave-grouped requirement rows, a strict status vocabulary, charter-defined gates with real exit-code propagation, and a goal check that passes only when every row is finished and every gate succeeds. |
| `M10-002` | `required` | goalloop supports adversarial audit convergence: an auditor charter prompt requiring reproduction, triaged findings ingestion that appends confirmed findings as new tracker waves and refutations to the audit log as a lock-guarded, findings-digest-idempotent, crash-recoverable transaction (with goalloop repair for torn state), a bounded round budget that escalates to a human, and goal blocking until an audit round confirms nothing new. |
| `M10-003` | `required` | goalloop is usable standalone and through the autoclanker goalloop alias, emits harness-portable handoff prompts so any agent harness or human can continue a loop, and ships an operator skill documenting the Claude, Codex, and pi drivers. |
| `M10-004` | `required` | goalloop locks the charter's semantic contract (name, gates, audit policy) behind a recorded digest: prose edits stay free, but a drifted contract blocks the goal check until it is re-locked as an explicit, history-recorded act, mirroring the bayes-layer rule that eval results with a mismatched contract are rejected. |
| `M10-005` | `required` | goalloop supports opt-in referent pinning: lock --pin-files records content hashes of loop-root-relative files in the charter and contract digest, goal blocks on named pin drift until an explicit re-lock, and pin state is reported in status and gate payloads. |
| `M10-006` | `required` | goalloop supports opt-in countersigned convergence: with audit.countersign enabled, a policy-satisfying round flips converged only after the auditor countersigns the refutations via goalloop audit countersign, contests force a new round, and the self-certification boundary of the default mode is documented. |
| `M10-007` | `required` | goalloop provides tracker row mutation verbs (row add, row edit, row drop) with validated cells, reserved R-wave protection, and stamped provenance history events carrying timestamps, actor attribution, and post-mutation tracker digests. |
| `M10-008` | `required` | goalloop supports an opt-in tracker lock: with tracker_locked in the charter, the goal check blocks with a named reason when the tracker changed outside the CLI, and goalloop lock --accept-tracker re-baselines the tracker digest as an explicit, history-recorded act. |
| `M10-009` | `required` | goalloop is installable as a standalone distribution whose only third-party dependency is PyYAML, with lockstep versioning against the monorepo: the staged dist manifest carries the root project version, the goalloop console script, and no sibling-package files. |
| `M11-001` | `required` | Every subprocess execution in shipped packages runs under a bounded timeout; expiry maps to eval status timeout or goalloop's documented exit-124 convention, never an unbounded hang. |
| `M11-002` | `required` | Whole-file session and goalloop state writes are atomic (temp file + os.replace); shared append-only logs are written as single advisory-locked appends. |
| `M11-003` | `required` | Corrupt observation-log lines are quarantined to a sidecar and surfaced in session status; status and fit never fail because of a corrupt line. |
| `M11-004` | `required` | Executions are idempotent: observations carry a content-derived run_id deduplicated on ingest, and goalloop audit ingestion is findings-digest idempotent and crash-resumable. |
| `M11-005` | `required` | Every new observation records metric_provenance and truthful isolation metadata; failed-gate and non-real rows are excluded from objective aggregation while remaining visible to feasibility. |
| `M11-006` | `required` | Destructive or contract-changing operations (session re-init, relock-contract, goalloop repair) require explicit flags and record timestamped, actor-attributed provenance events. |
| `M11-007` | `required` | Every shell=True subprocess invocation in shipped package code appears in the robustness allowlist (tests/robustness_baseline.json) with a recorded justification; entries that no longer match a call site must be removed, so the allowlist only shrinks. |
| `M11-008` | `required` | Identifiers that name on-disk session artifacts (session_id and candidate_id) are validated as single safe path components; traversal, separator-bearing, or absolute ids are rejected fail-closed with a validation error, so session artifacts can never escape the configured session root. |
| `M11-009` | `required` | A genotype holds at most one state per gene: duplicate gene states are rejected fail-closed at every genotype boundary — frontier candidate intake and eval-result genotype validation raise a validation error, feature encoding refuses to score a conflicted genotype for fit or suggest, and every adapter's materialize/evaluate boundary raises an adapter failure before gene-keyed materialization (GOALLOOP_GENE_* environment variables, settings maps) can silently drop all but one requested state. |
| `M11-010` | `required` | Observation appends are era-gated inside the held observations write lock: both append paths re-read the session manifest under the same lock that serializes forced re-init's evidence archival and fresh-manifest install, so an eval in flight across session init --force is refused fail-closed instead of appending a previous era's observation into the re-initialized session, and era-mismatched rows encountered at read are quarantined with reason era_mismatch rather than surfaced as current-era evidence. |
| `M11-011` | `required` | Manifest-mutating installs (apply-beliefs' compiled-priors install and relock-contract's contract flip) are single critical sections under the session's observations write lock: the manifest is re-read inside the lock shared with forced re-init's archival and fresh-manifest install, the install fails closed when the session was re-initialized mid-flight (a changed era or preview digest), writing nothing, and a permitted install applies its field flips to the freshly re-read manifest — never a stale pre-lock snapshot — so an in-flight apply or relock can never silently undo a forced re-init. |
