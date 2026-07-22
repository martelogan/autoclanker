# Integrations

## 1. Integration philosophy

`autoclanker` is a Bayesian layer over an existing optimization loop. The core repo
owns belief ingestion, prior compilation, posterior summaries, and session
artifacts. Upstream engines own the search space, candidate materialization, eval
execution, and optional commit behavior.

That boundary is expressed through adapters.

For hardened sessions, the adapter boundary also owns two trust-critical jobs:

- capture the eval contract that defines the locked benchmark surface
- execute candidates under an explicit isolated execution context when
  `autoclanker` itself is running the eval

## 2. Built-in adapter kinds

`autoclanker` ships these adapter kinds:

- `fixture`
- `autoresearch`
- `cevolve`
- `python_module`
- `subprocess`
- `goalloop`

`fixture` keeps the repo self-contained.
`autoresearch` and `cevolve` are first-party integrations.
`python_module` and `subprocess` are the generic escape hatches for external loops.
`goalloop` evaluates candidates against a goal loop's charter gates (see
`docs/GOALLOOP.md`): it requires `mode: local_repo_path` with `repo_path`
pointing at the loop root and `metadata.genes` declaring the knobs the gates
read from `GOALLOOP_GENE_*` environment variables; gates report measurements
by printing exactly one `GOALLOOP_METRICS={...}` JSON line on stdout (absent
metrics are a recorded failure unless `metadata.allow_missing_metrics: true`
opts the loop out), and evaluation is refused while the loop's charter
contract is drifted from its lock. Gates may additionally print at most one
`GOALLOOP_EVIDENCE={...}` JSON line whose object keys are preserved into the
observation's `evidence_metadata`; the adapter's reserved provenance keys
(`goalloop_loop_name`, `goalloop_contract_digest`) can never be overridden by
gate evidence. See
`examples/adapters/goalloop.local.yaml`.

### 2.1 External adapter wire protocol

This is the contract an integrator implements to plug an external loop into
`autoclanker` without writing any Python inside this repo. A runnable
reference implementation ships in the tree:

- `examples/adapters/subprocess_echo_adapter.py` — a stdlib-only script
  serving every operation below (any `python3` on PATH can run it)
- `examples/adapters/subprocess_echo.yaml` — the matching adapter config
- `tests/test_subprocess_adapter_example.py` — exercises both, plus the
  failure modes

Try it from the repository root:

```bash
autoclanker adapter validate-config --input examples/adapters/subprocess_echo.yaml
autoclanker adapter probe --input examples/adapters/subprocess_echo.yaml
autoclanker adapter registry --input examples/adapters/subprocess_echo.yaml
```

#### The `subprocess` kind

Config shape: `kind: subprocess`, `mode: subprocess_cli`, and a non-empty
`command` list. Command entries are passed to the operating system verbatim
and execute from the caller's working directory — they are *not* resolved
relative to the config file (only `repo_path` gets that treatment) — so use
absolute paths or run from the repository root.

Every adapter operation is one fresh invocation of `command`:

1. `autoclanker` writes exactly one JSON request object to the process stdin:
   `{"operation": <op>, "config": <adapter config as JSON>, ...op-specific
   extras}`. The `config` object is the validated adapter config; fields left
   unset are omitted, and `base_dir` is the absolute directory the config file
   was loaded from.
2. The process answers with exactly one JSON value on stdout (every operation
   requires a JSON object) and exits 0. Anything else on stdout breaks the
   protocol, so route logging to stderr.

A captured `evaluate_candidate` request against the shipped example (only
`base_dir` shortened) — note how the genotype serializes:

```json
{
  "operation": "evaluate_candidate",
  "config": {
    "kind": "subprocess",
    "mode": "subprocess_cli",
    "session_root": ".autoclanker",
    "allow_missing": false,
    "command": [
      "python3",
      "examples/adapters/subprocess_echo_adapter.py"
    ],
    "base_dir": "/path/to/repo/examples/adapters"
  },
  "era_id": "era_demo_v1",
  "candidate_id": "cand_echo_demo",
  "genotype": [
    {
      "gene_id": "echo.delay",
      "state_id": "delay_off"
    }
  ],
  "seed": 7,
  "replication_index": 0,
  "execution_context": null
}
```

The operations and their response contracts:

| Operation | Extra request fields | Response contract |
| --- | --- | --- |
| `probe` | — | Object. `available` (bool; treated as `false` when absent) plus optional `detail`, `kind`, `mode`, `session_root`, and object `metadata`; omitted fields fall back to config-derived values. |
| `build_registry` | — | Object mapping each `gene_id` to a definition object with `states` (list of strings, required) and `default_state` (string, required), plus optional `description`, `aliases`, `state_descriptions`, `state_aliases`, `surface_kind`, `semantic_level`, `materializable`, `code_scopes`, `risk_hints`, `origin`, and `metadata`. |
| `capture_eval_contract` | — | Optional operation. On any failure or non-object response, `autoclanker` captures the eval contract locally from the config instead. When implemented, the response must carry string `contract_digest`, `benchmark_tree_digest`, `eval_harness_digest`, `adapter_config_digest`, and `environment_digest`, plus optional `workspace_snapshot_id`, `workspace_snapshot_mode`, `captured_paths`, and `captured_at`. |
| `materialize_candidate` | `genotype` | Any JSON object. |
| `evaluate_candidate` | `era_id`, `candidate_id`, `genotype`, `seed`, `replication_index`, `execution_context` (`null` unless the session supplies an isolated execution context) | An object that validates as an eval-result payload against `schemas/eval_result.schema.json` — the same shape as `examples/eval_results/valid_eval_result.json`. |
| `commit_candidate` | `candidate_id` | Any JSON object. |

Identity echo requirement (applies to every adapter kind, including
`python_module` delegates): an `evaluate_candidate` response must echo the
request's identity — `era_id`, `candidate_id`, `seed`, `replication_index`,
and `intended_genotype` (compared as the order-independent set of gene/state
pairs). The session execution paths (`session run-eval`,
`session run-frontier`) verify the echo after the adapter returns and before
the observation is hardened and appended: a response naming a different
identity is a recorded refusal (exit surface 3) listing each mismatched
field, and no observation is appended — mirroring the `session ingest-eval`
rule that observation identity is always recomputed from the result's own
fields (SPEC invariant 4).

Failure semantics are typed, never silent:

- nonzero exit status → adapter failure
  `Subprocess adapter command failed with rc=<code>: <stderr or stdout>`
  (CLI exit surface 4);
- stdout that does not parse as JSON → adapter failure
  `Subprocess adapter emitted invalid JSON: <detail>` (exit surface 4);
- a JSON response of the wrong shape (for example, a non-object where an
  object is required, or a `build_registry` entry missing `states` /
  `default_state`) → adapter failure naming the violated contract;
- wall clock is bounded by `AUTOCLANKER_SUBPROCESS_TIMEOUT_SEC` (default
  1800 seconds): a timed-out `evaluate_candidate` is recorded as a
  synthesized eval result with `status: "timeout"` and explicit
  `failure_metadata`, while a timeout on any other operation raises a typed
  adapter timeout (exit surface 4).

The subprocess inherits the caller's environment unchanged (section 9), so
upstream credentials and model selection keep working without remapping.

#### The `python_module` kind

Config shape: `kind: python_module`, `mode: installed_module`, and
`python_module` naming an importable module. The module must export either a
`build_autoclanker_adapter(config)` factory (preferred) or a module-level
`AUTOCLANKER_ADAPTER` object. The returned delegate must provide callable
`probe`, `build_registry`, `materialize_candidate`, `evaluate_candidate`, and
`commit_candidate` plus `kind` and `config` attributes; incomplete delegates
are refused with a typed adapter failure naming what is missing.

Differences from the subprocess wire:

- calls happen in-process with typed objects (the genotype arrives as
  `GeneStateRef` instances and `evaluate_candidate` must return a
  `ValidEvalResult`), not JSON envelopes;
- `capture_eval_contract` on the delegate is optional — when absent,
  `autoclanker` captures the contract locally from the config;
- `evaluate_candidate` receives `era_id`, `candidate_id`, `genotype`, `seed`,
  and `replication_index` as keyword arguments, and `execution_context` is
  passed only when the delegate's signature declares that keyword, so older
  delegates keep working.

## 3. First-party adapter modes

The first-party `autoresearch` and `cevolve` adapters support four modes:

- `auto`
- `local_repo_path`
- `installed_module`
- `subprocess_cli`

`auto` is the recommended default. It tries whichever integration hints you provide,
in this order:

1. `repo_path`
2. `python_module`
3. `command`

That means you do not need a local checkout just to use a first-party adapter. If
the upstream integration is already available as an importable adapter module or a
runnable adapter command, omit `repo_path`.

## 4. Recommended configs

If you want the shipped upstream smoke exercises without choosing paths manually, use:

```bash
./bin/dev deps upstreams
```

or provision one upstream at a time:

```bash
./bin/dev deps autoresearch
./bin/dev deps cevolve
```

### 4.1 Installed module or runnable command

Use this shape when the upstream is already installed on your machine and you do not
want to point `autoclanker` at a checkout path:

```yaml
adapter:
  kind: autoresearch
  mode: auto
  python_module: my_project.autoclanker_autoresearch_adapter
  command:
    - my-autoresearch-autoclanker
  session_root: .autoclanker
  allow_missing: true
```

Only one usable hint has to resolve. `auto` will pick the first available one.

### 4.2 Local checkout

Use this shape when you want to bind directly to a local repo checkout:

```yaml
adapter:
  kind: cevolve
  mode: auto
  repo_path: ../../.local/real-upstreams/cevolve
  session_root: .autoclanker
  allow_missing: true
```

`repo_path` is resolved relative to the adapter config file, not the current shell
working directory.

The shipped checkout-backed examples are:

- `examples/adapters/autoresearch.local.yaml`
- `examples/adapters/cevolve.local.yaml`

They resolve to:

- `repo_path: ../../.local/real-upstreams/autoresearch`
- `repo_path: ../../.local/real-upstreams/cevolve`

Both point at `.local/real-upstreams/` rather than a repo-specific vendor directory.

If you keep manual checkout copies elsewhere, the path-resolution helpers also
honor `references/autoresearch` and `references/cevolve` as optional local
fallbacks. Those paths are intentionally not tracked by the repo.

## 5. CLI expectations

The adapter CLI should support at least:

```bash
autoclanker adapter list
autoclanker adapter validate-config --input examples/adapters/autoresearch.local.yaml
autoclanker adapter probe --input examples/adapters/autoresearch.local.yaml
autoclanker adapter registry --input examples/adapters/autoresearch.local.yaml
autoclanker adapter surface --input examples/adapters/autoresearch.local.yaml
```

Generic graph artifacts use their own CLI family, independent of any adapter:

```bash
autoclanker graph validate --input graphs/evidence.clankergraph.json
autoclanker graph summarize --input graphs/benchmark.clankergraph.json
autoclanker beliefs from-graph --input graphs/context.clankergraph.json --era-id era_my_app_v1
```

This keeps internal or project-specific investigation tools behind a neutral
`clankergraph.v1` file boundary. Autoclanker consumes evidence, benchmark,
belief, and context graphs without depending on the tool that produced them.

Profile artifacts use the sibling `clankerprof` CLI, also independent of
adapters:

```bash
clankerprof targets --profile profile.pb.gz --config target_config.json --format json
clankerprof slices --profile profile.pb.gz --slices slices.yml --output profile-slices.json
clankerprof slices --profile profile.pb.gz --config clankerprof-slices.yml --output profile-slices.json
autoclanker pprof compare --before before.json --after after.json
```

This keeps pprof analysis reusable by local users, CI gates, and agent harnesses
without making a specific optimization loop depend on profiling internals.

## 6. Eval-contract metadata

Adapter metadata may include:

- `benchmark_root`
- `eval_harness_path`
- `environment_paths`
- `workspace_root`
- `workspace_snapshot_mode`
- `eval_policy.mode`
- `eval_policy.stabilization`
- `eval_policy.performance_sensitive`
- `eval_policy.lease_scope`

Those fields let `autoclanker` capture digests for the benchmark tree, eval
harness, adapter config, and environment inputs. They are generic on purpose:
the same contract model works for fixture-backed tests, checkout-backed
upstreams, importable module adapters, and future orchestration layers.

When the adapter can bind to a real repo snapshot, hardened execution defaults to
temp git worktrees. Non-git or fixture adapters may fall back to copy-mode or
fixture-mode isolation. Measurement-sensitive runs may also take a
contract-scoped advisory lease and record soft-stabilization metadata so local
performance probes do not silently overlap.

## 7. Real-upstream smoke lane

`./bin/dev test-upstream-live` provisions the public upstream repos into
`.local/real-upstreams/` by default and then runs checkout-backed contract-smoke
tests against them.

That lane exists to prove that the first-party adapters can bind to real upstream
source trees without fixture fallback and surface the execution backend and
metric source they actually used. It is intentionally separate from the more
general installed-module and runnable-command integrations described above.

It is a real-upstream contract smoke test, not a claim that every scoring path
is fully upstream-native end to end.

## 8. Stronger native-ish first-party paths

The first-party adapters still stay thin, but the preferred live path is now
more legitimate than a pure fixture shim:

- `autoresearch`: when a real binding is available, the adapter prefers a repo
  subprocess under the locked eval contract and isolated workspace. Metrics come
  from actual subprocess output when available and are otherwise marked as a
  repo-subprocess heuristic fallback.
- `cevolve`: the shipped smoke lane prefers a repo benchmark subprocess against
  the checked-out target and only falls back to the thinner private-session shim
  when that subprocess path is unavailable. A configured public command may also
  be used through adapter metadata, but the smoke lane does not overclaim that.

Both integrations reuse the shared trust boundary:
- isolated workspace execution,
- contract digests,
- measurement policy,
- lease and stabilization metadata,
- non-destructive default behavior.

## 9. Environment passthrough

When an upstream adapter resolves to an importable module or subprocess command,
`autoclanker` passes through the normal process environment. That means upstream
provider auth and model selection keep working the way the underlying engine expects,
instead of being remapped by `autoclanker`.

## 10. Headless supervisors and wrappers

`autoclanker` does not need to run inside a specific extension host. A headless
agent or external supervisor can drive the CLI directly by keeping the same
noninteractive loop:

1. initialize or resume a session;
2. preserve the locked eval contract and fixed eval surface;
3. run isolated candidate measurements or frontier batches through
   `session run-eval` or `session run-frontier`;
4. ingest, fit, suggest, and inspect `session status` or `session review-bundle`;
5. use frontier queries and merge suggestions to keep, drop, split, or combine
   candidate families over time;
6. persist uncertainty as queries, assumptions, risks, or proposal notes instead
   of stopping a long run for late clarification.

Candidate isolation is a measurement rule, not a search-limit rule. Long runs
should still evaluate merged candidates and preserve family lineage when the
Bayesian frontier suggests promising combinations.

True blockers remain explicit: contract drift, missing required credentials with
no fallback, destructive apply/commit behavior, or repeated infrastructure
failure. Everything else should be recorded in the session artifacts so a
wrapper can resume or review the run without adding a second optimization engine.

## 11. Future-proofing

This boundary is meant to stay extension-friendly:

- the Bayes core remains stable and typed;
- first-party adapters stay thin integration layers;
- future users can plug in their own loop via `python_module` or `subprocess`;
- future wrappers like `pi-autoclanker` can orchestrate the same machine-readable
  adapter, eval-contract, and frontier contracts.
