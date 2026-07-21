# RFC T4-005: Diff/patch-backed gene surface — candidate = agent-authored code change as a first-class genotype

- Status: proposed (design RFC; implementation is its own multi-item wave)
- Scope: `autoclanker/bayes_layer/registry.py`,
  `autoclanker/bayes_layer/feature_encoder.py`,
  `autoclanker/bayes_layer/adapters/` (new `patchset.py`),
  `schemas/adapter_config.schema.json`, a new
  `schemas/patch_catalog.schema.json`,
  `autoclanker/bayes_layer/eval_contract.py` (consumption only, no changes),
  `autoclanker/bayes_layer/cli_session.py` (new `session register-patch`),
  `examples/patchset_demo/`
- All file:line citations below were verified against the tree at the time
  of writing (branch `sota-followup`, after waves T0–T3 landed).

The biggest representational gap for driving coding agents: today a
candidate is a vector of enumerated gene states — `GeneRegistry` genes carry
`{states, default_state}` (`GeneRegistry.from_serialized_dict`,
`registry.py:46`), and the goalloop adapter's `patch_hash` is a hash over the
genotype's canonical gene keys (`patch_basis`, `goalloop_loop.py:493-499`).
There is no home for "the agent wrote a diff". The design below makes a
patch a NORMAL gene state, so every downstream mechanism — encoding, pair
effects, per-`patch_hash` aggregation (`aggregate_eval_results`,
`feature_encoder.py:172-217`), feasibility learning from failures — keeps
working unchanged, while shared features over diff STRUCTURE let the linear
surrogate generalize across patches instead of treating each as an unrelated
bandit arm.

## Genotype encoding and patch catalog

A patch gene is a registry gene (id e.g. `patch.slot_a`) whose states are
patch ids drawn from a session-scoped PATCH CATALOG:
`.autoclanker/<session_id>/patches/catalog.json` plus one
`patches/<patch_id>.diff` file per entry. `default_state = "none"` (the
empty patch), so the all-defaults genotype
(`registry.default_genotype`, `registry.py:320-329`) remains the unpatched
tree and stays the commit gate's incumbent for free.

Catalog entry draft (`schemas/patch_catalog.schema.json`, enforced at
runtime via `validate_payload_against_schema`, `belief_io.py:381`):

```json
{
  "schema_version": "autoclanker.patch_catalog.v1",
  "patches": [
    {
      "patch_id": "p_cache_layer",
      "base_revision": "git:4be1cc4d90e1…",
      "diff_sha256": "sha256:…",
      "files_touched": ["svc/cache.py", "svc/handlers.py"],
      "diff_stats": {"insertions": 42, "deletions": 7, "hunks": 5, "files": 2},
      "ast_classes": ["adds_cache", "signature_change"],
      "provenance": {
        "author": "agent",
        "origin_query_ids": ["q_003"],
        "parent_belief_ids": ["belief_012"]
      }
    }
  ]
}
```

Catalog injection needs ZERO new registry plumbing: registering a patch
writes a surface overlay adding the state to the patch gene, and every
session handler already applies stored overlays before touching the registry
(`store.load_surface_overlay` / `registry.with_overlay` — overlay merge at
`registry.py:413-416`, store methods at `session_store.py:451-476`, applied
at eight call sites, e.g. `handle_fit` at `cli_session.py:917-919`). The
manifest already tracks `surface_overlay_active`
(`session_store.py:389`), so patched sessions are visibly overlaid.

New subcommand `session register-patch --session-id S --diff file.diff
--patch-id P [--ast-classes ...]`, registered in
`register_session_commands` (`cli_session.py:1466`): computes
`diff_sha256`/`diff_stats`/`files_touched` from the unified diff, copies the
diff into `patches/`, updates `catalog.json`, and extends the overlay. It
takes no local `--output` flag, so `_LOCAL_OUTPUT_COMMAND_PREFIXES`
(`autoclanker/cli.py:37-46`) is unaffected. Diff parsing uses the unified
format plus Python stdlib `ast` for `.py` hunks when classifying — no new
dependencies (repo convention: numpy/scipy/jsonschema/PyYAML only).

## Shared feature extraction

The point of the exercise: patch #7 must inform beliefs about patch #12 when
they share structure. Two channels, both already plumbed end-to-end:

- Numeric diff-shape features ride `EncodedCandidate.global_features`
  (`types.py:525`, today only `{"active_gene_count"}` set at
  `feature_encoder.py:149`). `encode_candidate`
  (`feature_encoder.py:124-150`) extends `global_features` for genotypes
  containing a non-`none` patch state with EXACTLY these keys:
  `"patch_files_touched"` (float count), `"patch_insertions_log"`
  (`log1p(insertions)`), `"patch_hunks"` (float count). The `global:<name>`
  channel already reaches both the fit design matrix
  (`_build_feature_vector`, `surrogate_objective.py:156-175`) and
  acquisition scoring (`_encoded_feature_vector`,
  `acquisition.py:246-266`); only feature-name inclusion is gated
  (`_sorted_feature_names`, `surrogate_objective.py:280-315`).
- One main-effect-style feature per AST class — `main:patch.class=adds_cache`
  style refs appended to `encoded.main_effects` — so the surrogate pools
  evidence across patches sharing a class AND experts can author priors
  targeting a class before any patch of that class has run.

The whole family ships dark behind the DORMANT config flag
`objective.surrogate.include_metadata_features`
(`ObjectiveSurrogateConfig.include_metadata_features`, `config.py:114`,
parsed at `config.py:336-340`): repo grep confirms it currently has zero
consumers outside `config.py`, so wiring it as this family's gate gives the
flag its first real meaning without touching default behavior. The
inclusion pattern mirrors the landed `include_active_gene_count` gate
(`surrogate_objective.py:298-315`).

patch_hash redefinition (the rationale): the eval result's `patch_hash` for
patchset candidates is the sha256 over the ACTUAL diff texts applied, not
over patch ids. Identical diffs registered under different ids then
aggregate together for free, because aggregation groups observations purely
by `patch_hash` (`feature_encoder.py:177-179`) — the id is a label, the
bytes are the identity. This matches the field's existing semantics (the
goalloop adapter already hashes semantic content — canonical gene keys — at
`goalloop_loop.py:493-499`, not candidate ids), and replicate variance per
diff (`utility_variance`, `feature_encoder.py:205`) feeds the T1-001 noise
model unchanged.

## Eval contract pinning

No contract-schema changes are needed; the landed capture machinery already
pins everything the patch surface requires:

- `base_revision` is pinnable today: `workspace_snapshot_id = "git:<sha>"`
  is captured for clean git workspaces
  (`capture_eval_contract`, `eval_contract.py:303-309`) and joins the
  digest payload only when set (`eval_contract.py:378-379`).
- The catalog joins the contract via `captured_paths`, folded into
  `contract_fields` only when present (`eval_contract.py:358-366` and
  `380-381`) before the digest is computed (`eval_contract.py:382`). Only
  NEW sessions pick up the extra key — no existing session lock is
  invalidated, the same only-when-set discipline T2-005 and RFC T4-001
  follow.
- Evaluation applies the diff with `git apply --check` then `git apply`
  inside the isolated worktree created by `isolated_execution_workspace`
  (`eval_contract.py:604-676`); the live repo is never patched. A failed
  apply returns `status: "compile_fail"` — already in the eval-result
  status enum (`schemas/eval_result.schema.json:36`) — so patch conflicts
  become learned feasibility with no new failure plumbing: `compile_fail`
  rows are excluded from the objective (`objective_eligible`,
  `feature_encoder.py:153-169`) but feasibility aggregation deliberately
  keeps seeing every row.
- `intended_genotype` lists the patch states as stated;
  `realized_genotype` is identical only when every apply succeeded.
- Idempotent ingest for asynchronously arriving agent patches comes free
  from the landed T0-006 identity (`compute_run_id`,
  `eval_contract.py:399-424`) — the plan flagged this as a soft
  dependency; it is now simply present.

## Minimal viable slice (patchset adapter)

New adapter kind `patchset`
(`autoclanker/bayes_layer/adapters/patchset.py`):

```yaml
adapter:
  kind: patchset
  mode: local_repo_path
  repo_path: /path/to/target/repo
  metadata:
    eval_command: "./bin/bench --json"
    genes:
      patch.slot_a: {states: [none], default_state: none}
```

- Registration: `load_adapter` dispatch (`adapters/__init__.py:29`, kind
  list at `adapters/__init__.py:19-27`), the `kind` enum in
  `schemas/adapter_config.schema.json` (line 14-17), and
  `validate_adapter_config` (`belief_io.py:1463`) extended together —
  schema and semantic validation are one contract (the goalloop kind's
  mode restriction at `belief_io.py:1492-1494` is the pattern to mirror:
  `patchset` requires `mode: local_repo_path` with `repo_path`).
- `evaluate_candidate`: resolve the run root from the execution context
  (reuse the honest isolation pattern, `_resolve_run_root`,
  `goalloop_loop.py:222-253`), `git apply` the genotype's diffs, run
  `metadata.eval_command`, and parse a `PATCHSET_METRICS={...}` stdout
  line reusing the exactly-one fail-closed posture of
  `_parse_metrics_line` (`goalloop_loop.py:108-142`) including
  `metric_provenance: "absent"` when gates pass silently.
- Candidate pool: `generate_candidate_pool` (`acquisition.py:90-186`)
  needs ZERO changes — each registered patch state is a single-gene flip
  from the default genotype (`acquisition.py:122-129`), and pair priors
  over two patch slots produce combo candidates
  (`acquisition.py:130-145`).
- Fixture: `examples/patchset_demo/` ships a tiny deterministic target
  (the demo repo is `git init`-ed by the test/demo script at run time
  rather than vendoring a `.git` directory) plus two example diffs,
  keeping the default lane self-contained. `examples/` READMEs are
  doc-sync-asserted — the new README follows the existing example README
  format exactly.

## Pool and mask interactions

The plan document deferred to "CL-03/CL-04a pool-mask caveats
(cross-reference their T1/T2 fixes)"; those fixes have LANDED and this
section records the current semantics the patch surface inherits:

- Hard masks actually gate, twice: pool generation filters masked
  genotypes before id assignment (`generate_candidate_pool`,
  `acquisition.py:100-117`) and ranking filters them again as a safety
  net (`rank_candidates`, `acquisition.py:503-518`, via
  `masked_candidate_ids`, `acquisition.py:69-88`). A belief
  hard-excluding `pattern:patch.slot_a=p_cache_layer` therefore removes
  every candidate containing that patch from both surfaces — agents
  cannot be told to evaluate what beliefs exclude.
- Full-factorial completion (`acquisition.py:163` onward) enumerates
  joint non-default combinations up to the configured limit
  (`CandidatePoolConfig.limit`, `config.py:127-129`), and
  `pool_coverage` is recorded on the frontier summary
  (`cli_session.py:394`, `types.py:746`). A patch gene with many
  registered states multiplies the factorial space, so truncation is
  expected and HONEST: coverage < 1.0 tells the operator the pool no
  longer spans the space, which is the signal to prune stale patches
  from the catalog (or raise the limit deliberately).

## Commit semantics

`adapter.commit_candidate` mirrors `GoalloopAdapter.commit_candidate`'s
advisory posture (`goalloop_loop.py:526-534`): v1 returns
`applied: false` with the winning diff paths and an instruction to apply
them on an explicit branch — the human (or the hosting agent harness)
performs the merge. Auto-apply (checkout a branch, `git apply`, commit) is
recorded as an open question rather than decided here, because it is the
first adapter surface that would WRITE to a user repo.

## Compliance obligations

Implementation (not this RFC) must land together:

- `schemas/adapter_config.schema.json` kind enum +
  `validate_adapter_config` (`belief_io.py:1463`) extended in the same
  change — the schema is the payload contract.
- New matrix ID `M4-014` — "The patchset adapter kind treats agent-authored
  diffs as first-class genotype states: registered patches become gene
  states via the session surface overlay, evaluation applies diffs in an
  isolated workspace with apply-failures recorded as compile_fail, and
  patch_hash is derived from applied diff content." — mirroring the
  per-adapter pattern of M4-008 (the goalloop adapter's entry).
  (Deviation from the plan document: it named "the M4 family"
  generically; M4-011 is reserved by RFC T4-001 and M4-012/M4-013 by RFC
  T4-004, so the patchset adapter takes M4-014.)
- `tests/compliance_matrix.json` + `docs/COMPLIANCE_MATRIX.md` mirror +
  `@covers("M4-014")` coverage, plus protocol-conformance additions in
  `tests/test_adapter_protocols.py`.
- `schemas/patch_catalog.schema.json` lands in `schemas/` with runtime
  validation through `validate_payload_against_schema`
  (`belief_io.py:381`).
- `docs/HOST_ADAPTERS.md` and `docs/INTEGRATIONS.md` gain the patchset
  adapter section (both doc-sync-pinned: extend, never reword);
  `docs/SPEC.md` section 6 ("Integration rules", `docs/SPEC.md:530`)
  gains the adapter's normative description alongside 6.1-6.3.
- `examples/patchset_demo/` README follows the existing example README
  format exactly (examples READMEs are literal-substring-asserted by
  doc-sync tests).
- `session register-patch` documents itself in the skills packs only if a
  belief-authoring surface changes — none does in v1, so
  `skills/advanced-belief-author` stays untouched.

## Dependencies (current status)

| Plan-time dependency | Status on this tree |
| --- | --- |
| T4-001 (soft: environment digests should be meaningful before patch evals are trusted unattended) | RFC landed (docs/rfcs/T4-001-eval-surface-hardening.md); its probe-command environment digests remain a recommended precursor for UNATTENDED patchset loops, not a blocker for the adapter itself. |
| T0 run_id item (soft: agent-authored patches arrive asynchronously; idempotent ingest matters more here) | RESOLVED by T0-006: content-derived `run_id` with dual-sided dedup (`eval_contract.py:399-424`, `cli_session.py:484-493`, `cli_session.py:836-861`). |
| T2 pool-mask enforcement (soft: hard_exclude must actually gate before agents author patches that beliefs say to exclude) | RESOLVED by T1-003/T1-004: masks enforced in pool generation (`acquisition.py:100-117`) and ranking (`acquisition.py:503-518`). |

## Open questions

1. Patch catalog residence: session-scoped via surface overlay
   (recommended above; zero new registry plumbing) means patch features
   do NOT transfer across sessions. Cross-session transfer needs a
   repo-level catalog referenced from adapter metadata — deferred until a
   real multi-session patch campaign exists to define requirements.
2. Commit semantics: advisory (v1, as specified) vs auto-apply on an
   explicit branch. Auto-apply interacts with host-adapter trust
   boundaries and is deferred to its own item.
3. AST-class vocabulary: the initial class list (`adds_cache`,
   `changes_loop_bound`, `signature_change`, `adds_dependency`, ...) is
   operator-extensible via `--ast-classes`; whether a curated closed
   vocabulary should gate `main:patch.class=*` refs (to keep the feature
   space bounded) is decided when the classifier is implemented.
4. Multi-slot patches: whether `patch.slot_a`/`patch.slot_b` composition
   should require an explicit compatibility declaration (patches touching
   disjoint files) or rely on `git apply` conflicts surfacing as learned
   `compile_fail` feasibility. Recommended: rely on learned feasibility
   first — it is the mechanism the surface already has.
