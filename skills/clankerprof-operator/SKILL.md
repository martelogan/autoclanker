---
name: clankerprof-operator
description: Use when analyzing pprof CPU profiles with clankerprof, authoring runtime rule packs, scope configs, or slice configs, checking sample-facts parity, or preparing a cross-language port of the clankerprof sample-facts engine.
---

# Clankerprof Operator

Use this skill when a task involves `clankerprof` profiles, target attribution,
scope decomposition, slice attribution, runtime rule packs, sample-facts
artifacts, or parity checks.

## Workflow

1. Read the contract before changing behavior.

- Treat [`docs/CLANKERPROF_SPEC.md`](../../docs/CLANKERPROF_SPEC.md) as the
  normative compatibility target.
- Treat [`docs/CLANKERPROF_PARITY.md`](../../docs/CLANKERPROF_PARITY.md) as the
  current tested capability matrix.
- Use [`clankerprof/README.md`](../../clankerprof/README.md) for compact user
  examples and [`docs/CLANKERPROF.md`](../../docs/CLANKERPROF.md) for the full
  guide.

2. Start with the smallest useful projection.

```bash
clankerprof targets --profile profile.pb.gz --target Boundary#call
clankerprof scopes --profile profile.pb.gz --config scopes.toml
clankerprof slices --profile profile.pb.gz
clankerprof facts --profile profile.pb.gz --output profile-facts.json
```

Facts artifacts are compact JSON by default; add `--pretty` for humans. Use
`--facts profile-facts.json` when replaying multiple projections from one
decoded profile. This is also the preferred seam for golden tests and
cross-language ports.

3. Keep behavior declarative.

- Put language/runtime details in `--runtime-rules runtime-rules.yml`.
- Put core/native class lists in `--core-classes core_classes.csv`.
- Put parent-denominator decomposition in `scopes.toml`: `[cost_kind]` for
  atomic work kinds, `[owner]` for owner frames, and `[[scope]]` for denominators.
- Use predicate expression tables only when needed: strings and arrays cover
  simple OR matching; `{ all = [...], not = ... }` covers crisp exclusions
  without custom code.
- Use `cost_kind:<label>` for configured cost-kind labels outside `[cost_kind]`
  definitions.
- Use `runtime_label:<label>` for labels produced by the runtime rule pack.
- Do not reference `cost_kind:` or `category:` recursively from cost-kind
  definitions; use rollups for display grouping.
- Put ownership, contacts, docs, or other domain labels in slice metadata.
- Prefer `library:`, `dependency:`, `package:`, `vendor:`, or selectors declared
  by `library_selector_path_patterns`.
- Keep compatibility aliases such as `boundaries`, `[category]`, `[domain]`,
  `[[boundary]]`, `[boundary.bucket]`, `category:`, `runtime_category:`, `gem:`,
  and older flag names only for existing configs or parity checks.

4. Make folding explicit and reviewable.

- `--fold-runtime-internals` folds configured runtime-internal categories into
  the first meaningful caller.
- `native_name_category_rules` classify folded native callers whose pseudo path
  cannot carry the semantic category.
- `caller_fallback_name_prefixes` controls native/delegated caller fallback when
  semantic runtime categorization is disabled.
- Rule order matters. Put specific rules before broad fallbacks.

5. Verify both profile and fact paths.

```bash
clankerprof facts --profile profile.pb.gz --output profile-facts.json
clankerprof targets --profile profile.pb.gz --config target_config.json --output targets-from-profile.json
clankerprof targets --facts profile-facts.json --config target_config.json --output targets-from-facts.json
clankerprof scopes --profile profile.pb.gz --config scopes.toml --output scopes-from-profile.json
clankerprof scopes --facts profile-facts.json --config scopes.toml --output scopes-from-facts.json
clankerprof slices --profile profile.pb.gz --config clankerprof-slices.yml --output slices-from-profile.json
clankerprof slices --facts profile-facts.json --config clankerprof-slices.yml --output slices-from-facts.json
clankerprof compare --before before-scopes.json --after after-scopes.json --focus-scopes "Request render"
```

The compare gate is dual-axis (`clankerprof.compare.v2`): a row regresses only
when its share crosses `--threshold-abs`/`--threshold-rel` AND its absolute
time grows by more than `--threshold-time-ns` (default 0 — any increase). A
uniformly faster profile whose mix shifts is never flagged; rows without time
fields keep the legacy share-only gate, recorded per row as
`"gate_basis": "share_only"`. Branch on exit codes, not output scraping:

| Exit code | Meaning |
| --- | --- |
| 0 | No regression; verdict JSON on stdout. |
| 5 | Regression found; verdict JSON on stdout. |
| 2 | Validation or usage error; `{"ok": false, "error": ...}` on stderr. |

The same codes apply through `autoclanker pprof compare` and `clankerprof-rs`.

For a statistically defensible verdict, gate on several benchmark runs instead
of one noisy sample. `--before`/`--after` are repeatable (equal, non-zero
counts on each side): run `i` pairs `before[i]` with `after[i]`. A single pair
is byte-identical to the single-run verdict; two or more aggregate the per-run
share deltas and add a one-sided paired Student t significance gate — a
regression then needs the dual-axis conjunction on the mean values AND a
significant paired result. Recommend three or more runs so the test has power.

```bash
clankerprof compare \
  --before r1-before.json --after r1-after.json \
  --before r2-before.json --after r2-after.json \
  --before r3-before.json --after r3-after.json
```

Multi-run verdicts add a per-row `"paired"` block (`n`, `mean_delta_pct`,
`std_delta_pct`, `t_stat`, `significant`), a top-level `"runs"`, per-run
`before_total_ns_runs`/`after_total_ns_runs` integer arrays, and float run-mean
totals. Unequal or zero counts exit `2` with
`Compare requires the same number of --before and --after reports.`

To wire the verdict into a goalloop charter gate, add
`--emit-goalloop-metrics` (and optionally `--emit-eval-evidence`): machine
lines print to stdout after the verdict or receipt JSON, byte-identical in
Python, the umbrella alias, and `clankerprof-rs`:

```bash
clankerprof compare \
  --before before-slices.json --after after-slices.json \
  --emit-goalloop-metrics --emit-eval-evidence
```

`GOALLOOP_METRICS={...}` carries `delta_perf`/`utility` =
`(before_total - after_total) / before_total` (positive = faster), totals,
`has_regression`, row status counts, and up to 8 flattened scalar
`delta_time_ns:<row-id>` keys; `GOALLOOP_EVIDENCE={...}` carries the row-level
envelope, which the adapter merges into the observation's `evidence_metadata`
under the schema-validated `clankerprof_compare` key. The goalloop adapter
accepts exactly one `GOALLOOP_METRICS` line and at most one
`GOALLOOP_EVIDENCE` line across all of a loop's gates, so
make the compare gate the only metrics-emitting gate. A regressing compare
still exits `5` and the adapter still parses the failed gate's stdout, so the
observation records a truthful negative `delta_perf`.

For a self-contained training example of the whole gate (uniformly faster
profile whose app share still climbs — stable under the dual-axis gate), use
the shipped deterministic pair `examples/clankerprof/profiles/before.pb.gz` /
`after.pb.gz` with its `slices.yml`; `examples/clankerprof/profiles/README.md`
documents the expected outputs, exit codes, and regeneration snippet.

When real-profile reference artifacts are available locally, use the parity
helper. Do not commit real profiles or private reference outputs (the
synthetic committed pair above is the only exception).

```bash
CLANKERPROF_REAL_PROFILE_PARITY=1 \
python scripts/clankerprof/check_real_profile_parity.py \
  --profile profile.pb.gz \
  --target-config target_config.json \
  --expected-target-json reference-targets.json
```

6. Use the Rust core when speed matters or when checking cross-language parity.

`crates/clankerprof-core` is the capabilities-complete Rust implementation:
facts (export and replay), targets (all formats and runtime flags), slices,
scopes/boundaries, compare gates, and a single-pass `report` mode. It loads
the same packaged rule packs the Python package ships (embedded at compile
time), and the parity suite pins its artifacts byte-for-byte against Python.

```bash
cargo run -p clankerprof-core --bin clankerprof-rs -- \
  facts --profile profile.pb.gz --output profile-facts.json

cargo run -p clankerprof-core --bin clankerprof-rs -- \
  targets --profile profile.pb.gz --config target_config.json --runtime ruby

cargo run -p clankerprof-core --bin clankerprof-rs -- \
  scopes --profile profile.pb.gz --config scopes.toml

cargo run -p clankerprof-core --bin clankerprof-rs -- \
  report --profile profile.pb.gz --config target_config.json \
  --slices slices.yml --scopes-config scopes.toml

CLANKERPROF_REAL_PROFILE_PARITY=1 \
python scripts/clankerprof/check_real_profile_parity.py \
  --profile profile.pb.gz \
  --target-config target_config.json \
  --slice-config clankerprof-slices.yml \
  --check-rust-core
```

7. Validate changes.

```bash
./bin/dev format
./bin/dev exec -- pytest tests/test_clankerprof.py tests/test_package.py tests/test_cli_commands.py -q
./bin/dev exec -- pytest tests/test_clankerprof_rust_parity.py -q
./bin/dev test-rust
./bin/dev check
```

## Cross-Language Port Checklist

- Preserve `clankerprof.sample_facts.v2` byte-level semantics, not Python object
  internals; keep accepting legacy `clankerprof.sample_facts.v1` imports.
- Preserve sparse pprof IDs, inline frames, folded-location markers, sample
  order, all sample values, and leaf-to-root stack order.
- Implement target, scope/boundary, and slice projections over sample facts, not over
  a separate decoder-specific call graph.
- Match JSON/CSV outputs through golden tests before optimizing internals.
- Keep runtime rules and slice metadata data-driven; do not bake one language,
  framework, owner model, or dependency layout into the core.
