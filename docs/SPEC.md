# SPEC.md

This file is normative. Code should match this behavior unless the repository context forces an equivalent implementation.

## 1. Non-negotiable implementation decisions

1. Keep the outer evolutionary / search loop.
2. Add an **era-local** Bayesian guidance layer.
3. Build the system as **library-first, CLI-first, and extension-ready**.
4. Build `autoclanker` as a standalone project, not as a vendored fork of upstream loops.
5. Default users must **not** be required to think about posterior graphs, direct prior scales, or internal acquisition details.
6. Use a **dual-lane typed belief API** with schema validation.
7. Allow natural language only as:
   - optional rationale,
   - optional proposal text before canonicalization,
   - rough ideas that must canonicalize into typed beliefs or remain metadata-only.
8. Free text must never directly influence the posterior.
9. Require a **compiled-prior preview / round-trip** before applying belief batches.
10. Default to an exact joint linear posterior over bounded explicit objective
    features when numerically safe, with a heuristic fallback when it is not.
11. Use a separate feasibility model.
12. Use decayed human priors.
13. Use bounded active querying that prefers concrete lane or family
    comparisons when uncertainty is localized enough to ask them cleanly.
14. Emit structured eval results and structured session artifacts.
15. Separate deterministic tests from noisy benchmark logic.
16. Support a generic adapter contract plus first-party adapters for `autoresearch` and `cevolve`.
17. Keep the repo self-contained with fixture-backed tests when upstream repos are absent.

## 2. Project and package contract

### 2.1 Package placement

Put runtime code under the top-level package directory:

```text
autoclanker/
```

Do not create a second competing package root.

### 2.2 CLI is the primary UX in v1

At minimum, expose commands or functionally equivalent entry points for:

- validating human-belief payloads,
- previewing compiled priors,
- compiling belief batches,
- validating eval-result payloads,
- validating adapter configs,
- listing / probing adapters,
- initializing a Bayesian session,
- ingesting new eval results,
- fitting / refreshing the posterior state,
- suggesting next actions or next candidates,
- advancing one suggest→evaluate→refit step,
- recommending commit / no-commit decisions against the incumbent policy,
- reading session status.

Suggested shape:

```text
autoclanker beliefs validate
autoclanker beliefs canonicalize-ideas
autoclanker beliefs expand-ideas
autoclanker beliefs preview
autoclanker beliefs compile
autoclanker eval validate
autoclanker adapter registry
autoclanker adapter validate-config
autoclanker adapter list
autoclanker adapter probe
autoclanker adapter surface
autoclanker session init
autoclanker session apply-beliefs
autoclanker session relock-contract
autoclanker session ingest-eval
autoclanker session run-eval
autoclanker session run-frontier
autoclanker session next
autoclanker session fit
autoclanker session suggest
autoclanker session frontier-status
autoclanker session review-bundle
autoclanker session recommend-commit
autoclanker session render-report
autoclanker session status
autoclanker issue-seed generate
```

### 2.3 Machine-readable I/O contract

The CLI must be non-interactive.

Required behavior:
- accept `--input` paths where appropriate;
- support stdin where practical for payload-style commands;
- accept JSON and YAML inputs for belief batches and adapter configs;
- accept inline JSON rough-idea input where practical for beginner flows;
- emit JSON to stdout by default for machine-readable commands;
- support `--output` to write artifacts to files;
- return stable nonzero exit codes for validation errors and session errors.

### 2.4 Session-store and adapter boundary

The implementation must define a `SessionStore` protocol and at least one local-filesystem implementation.

Requirements:
- configurable root directory;
- default root `.autoclanker/`;
- support alternate placement under another tool’s session directory;
- `session_id` (like `candidate_id` for `eval_runs/` records) is validated as a single safe path component: traversal (`..`), separator-bearing, or absolute-path ids are rejected fail-closed with a validation error at session init and defensively in the store itself, so session artifacts can never be placed outside the configured root;
- append-only observation logging via `observations.jsonl`, idempotent by a content-derived `run_id` (hash of session, candidate, seed, replication index, and locked contract digest) deduplicated on ingest; `session ingest-eval` always recomputes this identity from the result's own fields and rejects a caller-supplied `run_id` that disagrees (fail closed — a caller key is never adopted as observation identity); because `run_id` hashes the `candidate_id` but not the genotype, a dedup hit that reuses an id for a *different* genotype is refused fail-closed — the requested genotype is compared against the stored observation's `intended_genotype` in both the execution-side and ingest-side dedup paths, so a changed candidate under a reused id can never be silently skipped and aliased onto the stored measurement; the execution paths (`session run-eval`, `session run-frontier`) hold adapter responses to the same invariant before hardening and append: the response must echo the requested identity — `era_id`, `candidate_id`, `seed`, `replication_index`, and `intended_genotype` (compared as the order-independent set of gene/state pairs) — and a response naming a different identity is a recorded refusal listing each mismatched field, never an observation appended under the request-derived `run_id`; the dedup membership check and the append are one atomic operation under the observations-file advisory lock, so concurrent writers can never both append the same `run_id`; every append additionally holds the session's observations write lock and re-reads the manifest inside it, refusing an observation whose `era_id` contradicts the manifest's (the same lock serializes forced re-init's archival and fresh-manifest install, so an eval in flight across `session init --force` can never seed the new era with old-era evidence); corrupt lines are quarantined to `observations.quarantine.jsonl` and surfaced in status, never fatal — and a valid row whose era contradicts the manifest's is likewise quarantined at read with reason `era_mismatch`;
- all session artifacts are written atomically (temp file + rename); observation appends are single-write and advisory-locked;
- structured JSON or YAML artifacts for session manifest, locked eval contract, belief batch, preview, compiled priors, posterior summary, belief-delta summary, query, frontier status, proposal ledger, and commit decision;
- an append-only `contract_events.jsonl` provenance log recording forced re-initializations and contract relocks with both digests, a timestamp, and actor attribution;
- per-eval execution records under `eval_runs/` when the session itself executes candidates; `session next --run-id` replay records are stored one file per replay key (keyless `run-eval`/`run-frontier` records stay per-candidate), so a newer key never evicts an older key for the same candidate, and replay lookup matches the embedded `run_id` so pre-existing per-candidate keyed records keep replaying without migration;
- a human-readable `RESULTS.md` artifact describing the current run state, including belief-change and proposal summaries when that evidence exists;
- a derived `session review-bundle` JSON surface that normalizes Prior / Run / Posterior / Proposal briefs plus lane, proposal, lineage, trust, evidence, and next-action state without creating a default persisted JSON artifact;
- rendered report artifacts for convergence, candidate rankings, and prior-vs-posterior graph views.

The adapter boundary must make it trivial for a future wrapper or companion tool to place session files under:
- `.autoclanker/<session_id>/`, or
- `.cevolve/<session_id>/autoclanker/`.

### 2.5 Validation surface

The implementation must support the repo-native commands:

- `./bin/dev format`
- `./bin/dev lint`
- `./bin/dev typecheck`
- `./bin/dev pylint`
- `./bin/dev test`
- `./bin/dev test-full`
- `./bin/dev test-upstream-live`
- `./bin/dev test-live`
- `./bin/dev test-max-live`
- `./bin/dev check`

Validation-lane rules:
- `./bin/dev check` remains the self-contained required gate;
- `./bin/dev test-upstream-live` is the non-billed real-upstream lane;
- `./bin/dev test-live` is the billed real-model-provider lane;
- `./bin/dev test-max-live` runs both optional live lanes;
- if the relevant upstream checkouts or model credentials are present, those optional live lanes must be run before claiming full live coverage.

## 3. Required external interfaces

### 3.1 Belief ingestion

```python
ingest_human_beliefs(payload: dict) -> ValidatedBeliefBatch
```

Requirements:
- validate against `schemas/human_belief.schema.json`;
- canonicalize registry references;
- reject invalid or ambiguous control fields;
- return a typed internal representation.

Rough ideas must enter through an explicit canonicalization step before they become active priors.

```python
canonicalize_belief_input(payload: dict, ...) -> CanonicalizationOutcome
```

Requirements:
- deterministic canonicalization must work without a model provider;
- optional model assistance must be provider-agnostic and produce inspectable typed artifacts;
- unresolved ideas must remain proposals or metadata-only suggestions;
- session-local surface overlays must be explicit artifacts, not hidden state;
- the manifest's `surface_overlay_active` flag and the overlay artifact must
  agree: session handlers apply the overlay only when the manifest marks it
  active, and fail closed with a session error when flag and artifact disagree
  in either direction — a stale overlay surviving on disk is never silently
  applied, and a recorded overlay whose artifact is missing is never silently
  skipped.
- when a real model provider is configured, the public CLI must support a billed live canonicalization path over at least one shipped example target.

### 3.2 Compiled-prior preview

```python
preview_compiled_beliefs(
    beliefs: ValidatedBeliefBatch,
    registry: GeneRegistry,
    era_state: EraState,
) -> CompiledPriorPreview
```

Requirements:
- compile using the same mapping logic as the real compiler;
- validate against `schemas/compiled_prior_preview.schema.json`;
- expose warnings, metadata-only items, and rejected items;
- expose numeric prior targets in optimizer-relevant units;
- expose graph hints when present.

### 3.3 Belief compilation

```python
compile_beliefs(
    beliefs: ValidatedBeliefBatch,
    registry: GeneRegistry,
    era_state: EraState,
) -> CompiledPriorBundle
```

The result must include:
- main-effect priors,
- pair priors,
- feasibility priors,
- hard masks / exclusions,
- paired preference pseudo-observations,
- optional candidate-generation hints.

### 3.4a Evaluation-contract capture

```python
capture_eval_contract(adapter_config: ValidAdapterConfig, ...) -> EvalContractSnapshot
```

Requirements:
- digest the benchmark tree, eval harness, adapter config, and environment inputs; tree digests are symlink-aware: every symlink contributes an entry derived from its readlink target (retargeting a link drifts the contract even when the new target's content is byte-identical), and resolved directory-symlink targets are recursed into — with cycle protection and the same copy-ignore filtering — so the digest covers exactly the content the copy-mode execution snapshot materializes; tree digests also cover empty-materialized directories: a non-symlink directory with no child surviving the copy-ignore filter contributes a marker entry, because the copy-mode snapshot creates that directory even though nothing is copied into it, so adding or removing such a directory drifts the contract instead of leaving it reported as locked; tree digests are also exec-bit-aware: a regular file (or symlink-to-file target) whose resolved mode carries any executable bit appends an `:exec` marker to its entry, because the copy-mode snapshot's `copy2` preserves file permissions, so flipping the exec bit changes what candidate code can execute and must drift the contract even when the file's bytes are unchanged — the same marker covers a standalone single-file eval-harness path; trees without symlinks, without empty-materialized directories, and without executable files keep their historical byte-identical digests, so existing locked contracts over such surfaces never drift from these rules. Taken together these rules make the tree digest cover exactly and exhaustively the observable properties the copy-mode execution snapshot reproduces — file names, file bytes, symlink targets, empty-materialized directories, and executable bits — closing the digest-coverage class;
- resolve an effective eval policy for measured execution, including whether the
  benchmark should take a contract-scoped lease and whether soft stabilization
  is enabled;
- persist the locked contract at `session init`; refuse to re-initialize an
  existing session without `--force`, which archives — never deletes — prior
  observations, eval-run records, the previous belief epoch's artifacts
  (beliefs, surface overlay, compiled preview, compiled priors, and
  canonicalization summary, as present), and the previous run-derived
  artifacts (posterior summary, belief delta summary, query, frontier status,
  commit decision, proposal ledger, influence summary, RESULTS markdown, the
  rendered plots, and the observation quarantine, as present) under
  `.pre-reinit-<stamp>` names, so `session status`, `session frontier-status`,
  and `session review-bundle` never present the previous era's frontier,
  backends, or proposals as the fresh session's current state; the append-only
  `contract_events.jsonl` provenance log is never archived; the `force_reinit`
  provenance event and the `force_reinit` block of the init output both list
  the archived names; as defense in depth, era-carrying run artifacts
  (posterior summary, belief delta summary, commit decision, proposal ledger)
  whose recorded `era_id` contradicts the manifest's are dropped at read
  rather than surfaced as current state; the forced re-init's evidence
  archival and fresh-manifest install are one atomic step under the
  session's observations write lock — the same lock every observation
  append holds while re-reading the manifest for its era gate — so an eval
  in flight across `session init --force` is refused fail-closed instead of
  appending a previous era's observation into the re-initialized session,
  and an era-mismatched observation row encountered at read (for example a
  hand-restored archive line) is quarantined with reason `era_mismatch`
  rather than surfaced as current-era evidence; the manifest-mutating
  installs hold the same lock: `apply-beliefs`' compiled-priors install and
  `relock-contract`'s contract flip re-read the manifest inside the critical
  section, fail closed (writing nothing) when the session was re-initialized
  mid-flight — a changed era or preview digest — and apply their field flips
  to the freshly re-read manifest rather than round-tripping a stale
  pre-lock snapshot back over the fresh session, so an in-flight apply or
  relock can never silently undo a forced re-init;
- support an explicit `session relock-contract` verb that re-captures the
  contract with recorded provenance (required `--reason`, both digests,
  timestamp, and actor) instead of forcing a full re-init; the provenance
  event is appended only after the guarded install succeeds, so a refused
  relock never records a relock that did not happen;
- expose current-versus-locked drift in session status;
- reject missing or mismatched digests during `session ingest-eval`, `session run-eval`, and `session run-frontier` for newly hardened sessions; the execution paths verify the surface both before and after each candidate's adapter run, so a surface mutated mid-evaluation (including mid-batch during `run-frontier`) is refused before any observation is appended rather than stamped with the stale locked contract.

### 3.5 Eval-result validation

```python
validate_eval_result(payload: dict) -> ValidEvalResult
```

Requirements:
- validate against `schemas/eval_result.schema.json`;
- reject non-finite numbers fail-closed so a posterior can never ingest NaN:
  the non-RFC-JSON tokens `NaN`/`Infinity` are refused when a JSON payload is
  parsed (including gate-emitted `GOALLOOP_METRICS`/`GOALLOOP_EVIDENCE`
  lines), non-finite numeric fields (including YAML `.nan`/`.inf` and values
  nested anywhere inside the `raw_metrics`, `failure_metadata`, or
  `evidence_metadata` containers) are refused at validation time with a
  recorded reason, non-finite numerics in the bayes-layer config and frontier
  payloads (e.g. a `.nan` observation-noise floor or candidate `budget_weight`)
  are refused at load — so a NaN precision can never crash the exact posterior
  before its recorded fallback runs — the objective fit screens its precision
  matrix for non-finite entries and routes to the recorded heuristic fallback
  rather than crashing in `numpy.linalg.cond`, and no session artifact (the
  observation store, frontier status, query, or commit files) is ever emitted
  as non-RFC JSON (`allow_nan=False`);
- preserve intended and realized genotypes;
- preserve `patch_hash`;
- preserve the optional content-derived `run_id` used for idempotent observation ingest;
- preserve the optional `metric_provenance` marker (`real` for genuinely
  measured metrics, `heuristic` for locally scored fallback tables, `fixture`
  for deterministic fixture results — including fixture-fallback substitution,
  which must additionally be stamped as `execution_mode: fixture_fallback` in
  `raw_metrics` — and `absent` when no metrics were produced); every newly
  appended observation carries it explicitly, and legacy rows without the field
  default to `real` so old sessions keep their historical semantics;
- preserve optional eval-contract echoes and execution metadata; the
  execution-metadata `isolation_mode` enum is `git_worktree`, `copy`,
  `fixture`, or `none` — `none` records honestly that an eval ran without an
  isolated workspace (an additive widening: legacy payloads stay valid);
- preserve optional structured `evidence_metadata` for paired-test statistics,
  callsite attribution, confidence notes, profiler summaries, or similar
  non-scalar evidence; free-form evidence keys are never modeled, but
  designated evidence keys declared in `schemas/eval_result.schema.json`
  (currently `clankerprof_compare`) carry a validated shape and MAY inform
  modeling, provided any consuming artifact records the evidence key it
  consumed as provenance;
- support repeated observations of the same realized configuration.

### 3.6 Adapter-config validation

```python
validate_adapter_config(payload: dict) -> ValidAdapterConfig
```

Requirements:
- validate against `schemas/adapter_config.schema.json`;
- support fixture, autoresearch, cevolve, goalloop, and generic external modes;
- support local-path or import-based configuration;
- expose clean errors for missing paths or unsupported modes.

### 3.7 Frontier inputs and family-aware suggestion

`session suggest` must accept either the legacy candidate-pool shape:

```json
{"candidates": [...]}
```

or a richer frontier document with lineage and family metadata.

Requirements:
- preserve candidate `family_id`, `origin_kind`, parent refs, notes, and budget weight;
- reject negative budget weights (schema `minimum: 0` at intake, plus a
  validation failure naming the family and value at the summarization
  boundary) and reject frontiers whose budget weights are all zero, so
  per-family allocations always normalize to a sum of 1; an explicit zero
  weight means "no budget for this family" and is never coerced to the
  default of 1.0 that only a missing weight receives;
- persist a stable `frontier_status.json` artifact;
- expose frontier summaries through `session suggest` and `session frontier-status`;
- keep legacy candidate pools valid by normalizing them into a default frontier family;
- reject any `candidate_id` that is not a single safe path component matching
  `[A-Za-z0-9][A-Za-z0-9._-]*` (candidate ids name on-disk eval-run artifacts);
- reject any candidate genotype carrying more than one state for the same
  gene (a genotype holds at most one state per gene; gene-keyed adapter
  materialization would silently drop all but one state).

### 3.8 Issue-seed generation

`autoclanker` must provide a host-neutral issue-seeding contract for turning
evidence, benchmark snapshots, corpus snapshots, and rough ideas into
ready-to-run optimization issues.

```text
autoclanker issue-seed generate --input seed.json --output-dir out
```

Requirements:
- accept JSON or YAML seed input;
- generate a copyable issue body plus `autoclanker.ideas.json`,
  `artifact-manifest.json`, `run-contract.json`, `lane-ledger.md`, Pi prompt,
  executable headless command, and host-adapter contract artifacts;
- keep the default path static, local-first, and credential-free;
- default generated commands to deterministic canonicalization unless a seed
  explicitly opts into `hybrid` or `llm` with a configured model/provider;
- make setup/execution separation explicit: setup commands prepare or resume
  state, and supervising agents must execute returned handoff prompts;
- treat clankergraph, benchmark, profiler, and prior-run artifacts as
  exploratory search inputs, not promotion proof;
- support optional `bigbets` metadata so portfolio tooling can import the
  generated issue without coupling `autoclanker` to a specific issue tracker;
- keep hosted persistence, artifact upload, issue creation, and model-provider
  canonicalization behind optional adapters with server-side secrets.

### 3.7a Objective posterior and acquisition honesty

The objective backend should be mathematically honest about what it is doing.

Requirements:
- compile typed priors into a diagonal Gaussian prior over explicit objective
  coefficients;
- fit an exact Bayesian linear posterior over bounded explicit features when the
  linear system is numerically safe;
- fall back to the heuristic objective path when the exact feature set is empty,
  ill-conditioned, or otherwise not sampleable enough to support the exact path
  honestly;
- use only explicit main effects, screened pair effects, and compact metadata
  features already present in the design;
- estimate observation noise from replicate variance: pool replicate variance
  across aggregates, shrink each aggregate's noise toward the pooled estimate
  with a configurable prior pseudo-count, and apply a configurable floor
  (`objective.surrogate.observation_noise` in the config) — never a hardcoded
  noise clamp. Single-observation aggregates inherit the floored pooled
  estimate so precision stays finite, and the recorded posterior observation
  noise is the floored pooled estimate itself;
- keep predictive uncertainty epistemic: posterior covariance plus explicit
  unmodeled-feature prior variance (the default prior variance for each
  concrete gene-state main effect absent from the fitted feature set); no
  constant variance floors. Uncertainty must collapse toward zero for fully
  modeled, heavily replicated candidates and stay large for candidates
  touching never-modeled genes;
- record additive diagnostics including backend choice, condition number,
  observation count, effective observation count, observation noise, fallback
  reason when the exact path is abandoned, and candidate-pool coverage
  (`pool_coverage`, `pool_enumerated`, `pool_reachable`, plus any
  `masked_candidate_ids`) in the posterior summary;
- keep unresolved free text metadata-only unless it already canonicalized into
  typed beliefs;
- enforce hard masks as filters over candidate generation and candidate
  ranking; they are never soft penalties. Mask patterns match by subset
  semantics (a candidate is masked when it contains every gene-state member of
  the mask pattern), masked genotypes are filtered from automatic pools before
  candidate IDs are assigned, and masked candidates from explicit frontiers
  are excluded from rankings. A frontier whose candidates are all hard-masked
  is rejected with a recorded session failure naming the matched mask
  patterns — never a raw numeric crash — and an empty candidate pool ranks to
  an empty result. Running an eval on a masked candidate explicitly remains
  allowed as an operator override.

When the objective posterior is sampleable and the session has observed signal,
`constrained_thompson_sampling` must perform real finite-pool sampling over the
explicit candidate pool. Automatic candidate pools must complete the joint
factorial space over materializable genes deterministically up to the
configured limit (`candidate_pool.limit`) — joint non-default combinations are
first-class pool members, not manual escape hatches — and record the achieved
`pool_coverage` (enumerated / reachable) in posterior artifacts. Prior-only
cold starts and numerically unsafe sampling paths must fall back automatically
to the deterministic optimistic scorer and surface that backend choice in
machine-readable outputs.

Thompson sampling itself must honor three requirements:
- sampling seeds are salted with the posterior state (era, backend,
  observation count, and the rounded posterior mean and covariance) in
  addition to the candidate pool, so the same (posterior, pool) always yields
  the same ranking while any new observation re-rolls the draws — the
  exploration pick must never freeze for the lifetime of a fixed pool;
- each suggestion slot is decided by its own independent posterior draw
  (slot `j` takes the argmax of draw column `j mod K` over the still-unranked
  candidates), so a batch of N suggestions reflects N independent draws
  instead of one draw's total order;
- the constrained score is the expected-utility fold
  `p_valid * u + (1 - p_valid) * u_fail`, where `u_fail` is the mean recorded
  utility of observed failed evaluations capped at the configured pessimistic
  default (`baseline_utility + acquisition.failure_utility_delta`) — observed
  failures may deepen the failure penalty but can never lift it, so a failed
  run reporting an inflated utility cannot make failure attractive. The
  deterministic optimistic fallback applies the same fold.

### 3.8 Generic adapter protocol

Implement a typed adapter protocol that can support:
- registry discovery,
- eval-contract capture,
- candidate materialization,
- evaluation under an explicit execution context,
- optional commit,
- optional rethink summary hooks,
- status / probe reporting.

The protocol must be generic enough for future external loops and concrete enough to ship first-party support for `autoresearch` and `cevolve`.

All adapter subprocesses run under bounded wall-clock timeouts (env-configurable
via `AUTOCLANKER_SUBPROCESS_TIMEOUT_SEC` and `AUTOCLANKER_GIT_TIMEOUT_SEC`,
deliberately digest-neutral); expiry yields an eval result with status
`timeout` — never fabricated metrics — and git helper timeouts degrade to the
same conservative fallbacks as git being unavailable.

## 4. Modeling rules

### 4.1 Objective surrogate

Use a Bayesian linear interaction model over:
- main effects,
- a screened subset of pair effects,
- small global features such as active-gene count.

Paired preference pseudo-observations enter the exact fit as difference rows:
a preference "left over right" observes the utility difference
`u(left) - u(right)`, so the intercept cancels exactly and no baseline
centering applies; ties are informative equality evidence. Strength maps to
utility units via `beliefs.preference_delta_per_strength_unit`, and row
precision derives from the belief's confidence-mapped scale and optional
observation weight. Preference rows are never counted as eval observations
(only their precisions join the effective-observation-count diagnostic, and
the applied count is reported as `preference_row_count`); the heuristic
fallback backend cannot consume difference rows, so when a fit falls back the
inert preferences are recorded in the fallback reason rather than applied
silently.

### 4.2 Feasibility surrogate

Use a separate feasibility model, ideally Bayesian logistic or a robust regularized approximation.

### 4.3 Utility target

Model utility rather than raw benchmark score:

```text
utility = delta_perf - lambda_sparsity * complexity - lambda_vram * soft_vram_overage
```

### 4.4 Replication and aggregation

- aggregate repeated observations by `patch_hash`;
- preserve count and empirical variance where possible;
- objective aggregation excludes failed and non-real observations; feasibility
  aggregation sees all rows. Concretely: only rows with status `valid`, an
  effective metric provenance of `real` or `fixture`, and no
  `fixture_fallback` execution-mode marker may inform the objective posterior
  (`objective_count` on each aggregate records how many rows qualified, and
  aggregates where none qualified are dropped from the objective fit), while
  valid-rate, status counts, runtime, and VRAM statistics keep covering every
  row so failures continue to train feasibility;
- reserve replication for baseline, incumbent, near-commit, and high-value uncertain candidates.

### 4.5 Commit policy

The commit gate must be able to fire from accumulating evidence alone.

- Judged candidate: the argmax of posterior-mean predicted utility among
  ranked candidates meeting the feasibility threshold (never the Thompson
  exploration pick); when none qualify, the global posterior-best is judged
  and the gate fails on the feasibility conjunct with a reason that says so.
- Incumbent: the CURRENT policy — the registry default genotype, i.e. the
  deployed configuration the adapter surfaced — never the best-observed
  utility, so observing the winner arms the gate instead of erasing its own
  gain.
- Gain probability: `Phi(d^T mu / max(sqrt(d^T Sigma d + v_unmodeled),
  min_contrast_std))` under the joint posterior, where `d` is the encoded
  feature difference between the judged candidate and the incumbent (the
  baseline cancels exactly) and `v_unmodeled` covers concrete gene-state
  mains present in exactly one of the two genotypes and absent from the
  fitted feature set (shared unmodeled mains cancel in the contrast). When
  only marginal predictions exist (heuristic backend), the contrast
  conservatively sums the two marginal variances and the decision records
  `gain_probability_backend: independent_marginals` — recorded, never silent.
- Effective epsilon: `max(epsilon_commit_floor_min,
  epsilon_commit_spread_fraction * spread)` with spread = max minus min
  aggregate utility mean over aggregates carrying at least one valid row —
  the minimum gain recalibrates to the surface's observed utility scale
  instead of demanding a fixed absolute gain.
- Gate: recommend commit iff predicted gain >= effective epsilon AND gain
  probability >= the posterior gain probability threshold AND the judged
  candidate's valid probability >= the feasibility threshold. When the
  posterior-best IS the incumbent policy the decision declines with gain 0,
  gain probability 0.5, and an equals-incumbent reason.
- Acceptance bar: on a solved fixture surface, evidence alone (no beliefs)
  must reach `recommended: true` within 30 evaluations.

## 5. User-lane rules

### 5.1 Simple lane

Default users should mostly work through:
- canonical IDs,
- bounded enums,
- relation hints,
- optional rationale,
- YAML-friendly payloads.

### 5.2 Expert lane

Power users may additionally specify:
- `expert_prior`,
- `graph_directive`,
- direct prior or exclusion overrides within the schema bounds.

### 5.3 Preview requirement

Preview remains mandatory before apply.

### 5.4 Common advanced-authoring workflow

The common expert-authoring path should remain:

```text
rough ideas
→ canonicalize-ideas
→ expand-ideas (optional alias)
→ preview
→ assistant-guided refinement only where needed
→ expert_prior / graph_directive
→ apply
```

Requirements:
- the assistant path must still produce typed inspectable beliefs, not hidden free-text influence;
- JSON should be the default machine-authored advanced belief format;
- YAML may remain available when hand editing is the expected next step.

## 6. Integration rules

### 6.1 Fixture adapter

A self-contained fixture adapter is required for deterministic tests and local development.

### 6.2 First-party upstream adapters

Ship first-party adapter modules for:
- `autoresearch`
- `cevolve`

They must not make the repo untestable when upstream repos are absent.
They should support `mode: auto` as the default front door, so users can bind
through a checkout path, an installed adapter module, or a runnable adapter command.

### 6.3 Optional local upstream checkout

If a local upstream path is configured, the adapter should be able to probe and use
it. But checkout paths are optional, not mandatory. If the path is absent, the error
must be explicit and optional tests must skip cleanly.

## 7. Robustness playbook

These eleven invariants are normative for every shipped package, present and
future. They are encoded as the `M11` compliance-matrix family. Invariants 1-7
are enforced by `tests/test_robustness_playbook.py` (AST checks over the
shipped trees plus self-contained behavioral re-assertions); invariants 8-11
are enforced by the session-CLI, eval-contract, encoder, and adapter test
modules (`tests/test_session_cli.py`, `tests/test_eval_contract_frontier.py`,
`tests/test_feature_encoder.py`, `tests/test_adapter_protocols.py`) that
drive the identifier-sanitization, genotype-boundary, and observation/manifest
concurrency paths directly. New subsystems must satisfy them from their first
commit rather than retrofitting later.

1. **Bounded subprocess timeouts.** Every subprocess execution in shipped
   packages runs under a bounded timeout; expiry maps to eval status `timeout`
   or goalloop's documented exit-124 convention, never an unbounded hang. An
   AST test scans every subprocess call site in the shipped package trees with
   a deliberately empty timeout allowlist: fix the call site, never exempt it.
   A `Popen` site counts as bounded only through a non-None
   `communicate(timeout=...)` in the same function — the shape of the two
   shared bounded runners: goalloop's shell gate runner (`goalloop/proc.py`)
   and the bayes layer's no-shell argv runner
   (`autoclanker/bayes_layer/proc.py`, used by the subprocess adapter and the
   live-upstream eval runs). Both start the command as the leader of its own
   session and kill the whole process group on expiry, taking with it every
   descendant that did not itself escape into a new session via `setsid()`;
   such escapees are the known residual of any process-group-based runner —
   they are bounded by the post-kill pipe drain, so they can never turn the
   enforced timeout back into a hang. Direct `subprocess.run(timeout=...)`
   sites kill only their direct child on expiry, so each remaining one
   (short-lived git/cargo plumbing) carries a written justification in the
   `direct_run` allowlist of `tests/robustness_baseline.json` — the ratchet
   that steers anything able to spawn its own children through the
   group-killing runners. Timeout knobs themselves are bounded: non-finite
   values (`nan`, `inf`) are rejected wherever a timeout is parsed, because a
   NaN or infinite deadline never fires.
2. **Atomic state writes.** Whole-file session and goalloop state writes are
   atomic (temp file + `os.replace`); shared append-only logs are written as
   single advisory-locked appends. State-writing modules route through the
   shared primitives (`autoclanker/bayes_layer/atomic_io.py`, mirrored in
   `goalloop/model.py`) instead of ad hoc `open()` calls.
3. **Quarantine, never brick.** Corrupt observation-log lines are quarantined
   to a sidecar and surfaced in session status; status and fit never fail
   because of a corrupt line.
4. **Idempotent executions.** Observations carry a content-derived `run_id`
   deduplicated on ingest; a dedup hit that reuses a `candidate_id` for a
   different genotype (which the id-keyed `run_id` cannot distinguish) is
   refused fail-closed rather than silently aliased onto the stored
   measurement, and goalloop audit ingestion is findings-digest idempotent
   and crash-resumable.
5. **Honest provenance.** Every new observation records `metric_provenance`
   and truthful isolation metadata; failed-gate and non-real rows are excluded
   from objective aggregation while remaining visible to feasibility.
6. **Explicit destructive acts.** Destructive or contract-changing operations
   (session re-init, relock-contract, goalloop repair) require explicit flags
   and record timestamped, actor-attributed provenance events.
7. **Justified shell execution.** Every `shell=True` subprocess invocation in
   shipped package code appears in the `shell_true` allowlist of
   `tests/robustness_baseline.json` with a recorded justification, keyed by
   repo-relative file and enclosing function. The allowlist is an exact-match
   ratchet: an unlisted call site fails the gate, and an entry that no longer
   matches a call site must be removed — the baseline only shrinks. The
   `missing_timeout` list in the same file is the fully-shrunk timeout
   ratchet and is locked empty.
8. **Safe artifact identifiers.** Identifiers that name on-disk session
   artifacts (`session_id` and `candidate_id`) are validated as single safe
   path components; traversal, separator-bearing, or absolute ids are rejected
   fail-closed with a validation error, so session artifacts can never escape
   the configured session root. The rejection is enforced at session init and
   again inside the store on every write, and the schemas pin a matching
   pattern — a hostile or malformed id is refused before any path is derived
   from it.
9. **One state per gene.** A genotype holds at most one state per gene: a
   gene is a single knob, so two states of the same gene cannot both be
   realized, yet adapters materialize genotypes through gene-keyed
   structures (`GOALLOOP_GENE_*` environment variables, settings maps) that
   would silently collapse duplicates to one arbitrary state while the
   recorded genotype listed every requested state. Duplicate gene states are
   rejected fail-closed at every genotype boundary: frontier candidate
   intake and eval-result `intended_genotype`/`realized_genotype` validation
   raise a validation error, feature encoding refuses to score a conflicted
   genotype (so no fit or suggest path can model an impossible combination),
   and every adapter's `materialize_candidate`/`evaluate_candidate` boundary
   raises an adapter failure before any environment or settings map is
   built. Belief member and scope lists are exempt by design — a belief may
   legitimately reference several states of one gene.
10. **Era-gated observation appends.** Observation appends re-read the session
    manifest under the same write lock that serializes forced re-init's
    evidence archival and fresh-manifest install, so an eval in flight across
    `session init --force` is refused fail-closed rather than appending a
    previous era's observation into the re-initialized session; era-mismatched
    rows encountered at read are quarantined with reason `era_mismatch` rather
    than surfaced as current-era evidence.
11. **Atomic manifest-mutating installs.** Manifest-mutating installs
    (apply-beliefs' compiled-priors install and relock-contract's contract
    flip) are single critical sections under the session's observations write
    lock: the manifest is re-read inside the lock shared with forced re-init's
    archival and fresh-manifest install, the install fails closed when the
    session was re-initialized mid-flight (a changed era or preview digest),
    writing nothing, and a permitted install applies its field flips to the
    freshly re-read manifest — never a stale pre-lock snapshot — so an
    in-flight apply or relock can never silently undo a forced re-init.
