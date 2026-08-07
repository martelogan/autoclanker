<div align="center">

<img height="120" alt="autoclanker logo" src="docs/assets/autoclanker-logo.svg" />

# autoclanker

### Bayesian Harness over Agent Eval Loops

[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache%202.0-1E3A5F)](LICENSE)
[![Typed](https://img.shields.io/badge/typing-py.typed-0B1220)](autoclanker/py.typed)
[![Interface](https://img.shields.io/badge/interface-CLI%20%2B%20library-143D59)](#quickstart)
[![Adapters](https://img.shields.io/badge/adapters-autoresearch%20%7C%20cevolve%20%7C%20external-214E34)](docs/INTEGRATIONS.md)

**[Quickstart](#quickstart)** ·
**[Issue Seeds](#issue-seeds)** ·
**[Profile Analysis](#profile-analysis)** ·
**[Demo Paths](#demo-paths)** ·
**[How It Works](#how-it-works)** ·
**[Session Flow](#session-flow)** ·
**[Run Artifacts](#run-artifacts)** ·
**[Live Exercises](#live-exercises)** ·
**[Documentation](#documentation)**

</div>

*Guide the search you already trust with typed, previewable Bayesian priors and locked eval feedback.*

`autoclanker` sits between an outer search or evolutionary loop and an eval
harness. It turns rough optimization ideas into typed, previewable priors that
can influence ranking, active querying, and commit decisions without replacing
the underlying loop, so explicit candidate lanes can stay inspectable instead of
getting buried inside prompt history.

## Why autoclanker

- Keep your existing eval harness instead of rebuilding around a new optimizer.
- Keep several candidate lanes explicit so an outer harness can explore them in parallel when practical.
- Add inspectable human & LLM beliefs instead of relying on prompt-only steering.
- Preview compiled priors before they affect a session.
- Lock the eval contract for a session so benchmark drift is visible instead of implicit.
- Fit an exact joint linear posterior over explicit main and screened pair features when that math is safe, then fall back automatically when it is not.
- Use real finite-pool Thompson-style sampling when the posterior is sampleable, with an optimistic deterministic fallback when it is not.
- Separate utility and feasibility so risky candidates stay visible but bounded.
- Persist surface snapshots, append-only eval observations, canonicalization summaries, and influence summaries to disk.
- Work with generic external adapters, plus built-in `autoresearch` and `cevolve` integrations.

The through-line is a measurement thesis. Unattended agent loops routinely
self-report success, and even dedicated performance-optimization benchmarks
have been shown to conflate runtime instability, benchmark-specific scoring
rules, and already-solved tasks into their leaderboards
([arXiv:2607.01211](https://arxiv.org/abs/2607.01211)). This repo treats
completion and improvement claims as unproven until they carry measured,
contract-locked evidence: locked eval contracts with drift refusal,
digest-gated priors behind an explicit preview-then-apply step, exit-code
regression gates, and adversarial audit rounds that must converge.

## How It Works

<p align="center">
  <img src="docs/assets/autoclanker_simple_loop.png" width="460" alt="Autoclanker workflow diagram">
</p>

The core idea is simple: keep the outer loop you already trust, but make it
belief-aware in a way that is typed, previewable, resumable, and friendly to
explicit multi-lane exploration.

The loop itself is simpler than the full belief machinery:

```text
ideas / hints
     |
     v
pick next lanes: [A] [B] [A+B] ---> run evals ---> record results
      ^          (fixed eval snapshot)  (parallel)        |
      |                                                   |
      +---------- rank / refine / query <-----------------+
```

For a more detailed diagram, see [here](docs/assets/autoclanker_mermaid.png).

In practice, that means `suggest` can rank an explicit candidate pool instead of
one opaque prompt thread, an outer harness can evaluate the available lanes in
parallel when practical, and the session keeps a locked eval contract plus each
observed eval result on disk so the same comparison can be revisited later
without quietly drifting the benchmark surface.

When enough typed signal and usable explicit features are present, the objective
model is a small exact joint Bayesian linear posterior over explicit candidate
features: main effects, screened pair effects, and compact metadata like
active-gene count. When that feature set is empty, or when the exact solve or
its sampling path is numerically unsafe, `autoclanker` records the reason and
falls back to the earlier heuristic objective path instead of failing the
session.

Likewise, `constrained_thompson_sampling` is now a real sampled finite-pool
acquisition path over the explicit candidate frontier once there is observed
signal to sample against. Prior-only cold starts and numerically unsafe sampling
paths fall back to the deterministic optimistic scorer, and that backend choice
is reported in JSON artifacts.

The outer-layer adapter and session-boundary outer loop over
[Autoresearch](https://github.com/karpathy/autoresearch) here was inspired by
[cEvolve](https://github.com/jnormore/cevolve), which remains a first-party
integration target.

## What You Get

- A non-interactive `autoclanker` CLI.
- A typed belief schema with beginner and expert lanes.
- Deterministic and model-assisted canonicalization for rough ideas.
- Era-local objective and feasibility models with an exact explicit-feature
  posterior when safe, plus explicit fallback metadata when not.
- A filesystem-backed session store.
- A standalone `bigbets` portfolio compiler for ranked strategy registries,
  dependency graphs, and host-neutral static views.
- A standalone `clankerprof` pprof analyzer for target attribution, runtime
  semantic labeling, slice attribution, and profile comparisons.
- A portable issue-seed generator for turning evidence bundles into ready-to-run
  optimization issues.
- Public examples for Bayes-first, `autoresearch`, and `cevolve` workflows.

## Plain-Language Vocabulary

The smallest useful mental model is:

- `optimization lever (gene)`: one explicit upstream knob the adapter exposes
- `setting (state)`: one concrete value of that lever
- `candidate lane` or `pathway`: one concrete combination being evaluated
- `frontier`: the explicit set of lanes under comparison
- `belief`: a typed claim about one lever, relation, risk, or preference
- `fit`: update the era-local model from eval observations
- `suggest`: rank the current frontier and ask what to test next
- `comparison query`: a concrete lane-vs-lane or family-vs-family question that
  would reduce uncertainty next

The important honesty boundary is that `autoclanker` learns over explicit
candidate features and typed relations, not hidden prompt state.

## Installation

From a source checkout:

```bash
uv sync --dev
```

Or use the repo front door:

```bash
./bin/dev setup
```

Or with pip:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

The installed CLI entry point is:

```bash
autoclanker --help
bigbets --help
clankerprof --help
```

If `autoresearch` or `cevolve` are already installed on your machine, the
recommended first-party adapter shape is `mode: auto` plus either `python_module`
or `command`. A checkout-backed `repo_path` is still supported, but it is not the
only integration route.

If you do want checkout-backed optional upstreams for the shipped smoke exercises,
the quickest provisioning commands are:

```bash
./bin/dev deps upstreams
./bin/dev deps autoresearch
./bin/dev deps cevolve
```

Equivalent task surfaces are available through `mise` and `make`.

For local secrets or live-test overrides, copy
[`/.env.example`](.env.example) to `.env.local`. The repo ignores `.env`,
`.env.local`, and `.env.*.local`.

## Big Bets Portfolio Compiler

`bigbets` is a sibling CLI packaged with this repo for maintaining ranked
optimization portfolios. It validates one structured registry and renders the
derived JSON graph, CSV ranking, Mermaid graph, SVG visual, Markdown snapshot,
Excalidraw board, static `index.html`, and editable static site scaffold.

```bash
bigbets validate --input examples/bigbets/basic_portfolio.yaml
bigbets render --input examples/bigbets/basic_portfolio.yaml --output-dir tmp/bigbets-site
bigbets site scaffold --input examples/bigbets/basic_portfolio.yaml --output-dir ~/bigbets-site
autoclanker bigbets validate --input examples/bigbets/basic_portfolio.yaml
```

Registries and rendered artifacts are schema-versioned so durable meeting
surfaces can be audited and regenerated when `bigbets` evolves.

Use it when individual idea-family issues need to roll up into a smaller set of
ranked big bets. See [`docs/BIGBETS.md`](docs/BIGBETS.md).

## Issue Seeds

Use issue seeds when benchmark evidence, clankergraph files, profiler notes, or
prior runs need to become a ready-to-run issue for a long-running agent.

```bash
autoclanker issue-seed generate \
  --input examples/issue_seeder/pipeline_optimization.seed.json \
  --output-dir tmp/issue-seed
```

`examples/issue_seeder/request_rendering.seed.json` is the companion example
for generic request-rendering optimization: render plans, repeated component
lookups, view-model shape, and response correctness without framework-specific
assumptions.

The generated bundle includes an issue body, `autoclanker.ideas.json`,
`artifact-manifest.json`, `run-contract.json`, `lane-ledger.md`, a Pi prompt,
an executable headless command, and an optional host-adapter contract. The
browser preview in [`examples/issue_seeder`](examples/issue_seeder) is static
and credential-free; generated headless commands default to deterministic
canonicalization. Hosted storage, GitHub issue creation, artifact upload, and
LLM canonicalization should be added through optional server-side adapters, not
as required package dependencies.

See [`docs/ISSUE_SEEDER.md`](docs/ISSUE_SEEDER.md) and
[`docs/HOST_ADAPTERS.md`](docs/HOST_ADAPTERS.md).

## Profile Analysis

`clankerprof` is a sibling CLI and Python package for pprof CPU profile
analysis. It is useful on its own: decode a raw or gzipped profile once, keep the
call graph language-neutral, and project the same sample facts into target
attribution, slice attribution, runtime-semantic caller evidence, and
before/after comparison gates.

New to the tool? The 60-second quickstart in
[`clankerprof/README.md`](clankerprof/README.md) runs three copy-paste
commands against the shipped deterministic sample profiles in
[`examples/clankerprof/profiles`](examples/clankerprof/profiles) — no profile
of your own required.

```bash
clankerprof targets \
  --profile profile.pb.gz \
  --config target_config.json \
  --runtime ruby \
  --fold-runtime-internals \
  --format simple-csv \
  --output target-slices.csv

clankerprof slices \
  --profile profile.pb.gz \
  --slices slices.yml \
  --runtime ruby \
  --filter "<name:RequestHandler#render_response" \
  --collapse "library:telemetry-client" \
  --attribute "name:TemplateEngine::Native,to:rendering-native" \
  --output profile-slices.json

clankerprof facts \
  --profile profile.pb.gz \
  --output profile-facts.json

clankerprof targets \
  --facts profile-facts.json \
  --config target_config.json \
  --format json

autoclanker pprof compare --before before.json --after after.json
```

`crates/clankerprof-core` ships `clankerprof-rs`, a capabilities-complete Rust
implementation of the same engine (facts, targets, slices, scopes, compare,
and a single-pass `report` mode) whose artifacts are pinned byte-for-byte
against Python by the parity suite; run its lane with `./bin/dev test-rust`.

Use `targets` when you are explaining one request/rendering boundary, RPC
method, background job, or other parent frame. Use `slices` when you need
ownership-style path attribution, collapse rules, config-file replay, generic
slice metadata, and JSON outputs for comparison gates.

Target reports are meant to be reviewable evidence, not just raw profile dumps:
for a parent such as `TripPlanner#rank_itineraries`, the compact output can show
`I/O Overhead` at `24.8%` CPU, a proportional `35.2` ms p90 estimate, and the
app callsites and leaf functions that explain that bucket.

The standalone guide includes the sample-facts architecture visual, copyable
target/slice configs, a generic request-rendering example, fact export/replay,
direct Python library usage, and migration guardrails:
[`docs/CLANKERPROF.md`](docs/CLANKERPROF.md). Example configs live in
[`examples/clankerprof`](examples/clankerprof). The tested compatibility matrix
is in [`docs/CLANKERPROF_PARITY.md`](docs/CLANKERPROF_PARITY.md), and the
slice-tool architecture audit is recorded in
[`docs/CLANKERPROF_SLICE_AUDIT.md`](docs/CLANKERPROF_SLICE_AUDIT.md).

## Goal Loops

`goalloop` is a sibling CLI and Python package for running long implementation
efforts as deterministic, resumable goal loops. A charter defines the goal,
gates, and optional adversarial-audit policy; a tracker of wave-grouped
requirement rows is the single source of execution state; `goalloop goal`
exits 0 only when every row is finished, every gate passes, and any configured
audit has converged. Because the whole loop state lives in plain files, any
agent harness (Claude Code, Codex, pi) or a human can continue the same loop:

```bash
goalloop init --name my-effort --gate './bin/dev check' --auditor 'codex exec'
goalloop lock           # re-lock after intentional charter contract edits
goalloop handoff        # the next-iteration prompt for any harness
goalloop status         # per-wave progress JSON
goalloop goal           # the deterministic completion check
goalloop audit prompt   # charter for an independent auditor
goalloop audit ingest triaged-findings.json
goalloop repair --apply # heal a crash-torn audit ingest
```

Confirmed audit findings become new tracker waves; refutations enter a log the
auditor must not re-litigate; a round confirming nothing new converges the
loop (with `audit.countersign: true` in the charter, only after the auditor
countersigns that round via `goalloop audit countersign`). Goal loops also plug into the Bayesian layer: the `goalloop` adapter
kind lets a session evaluate suggested candidates against the loop's own
locked gates (see `docs/INTEGRATIONS.md`). The full contract is in
[`docs/GOALLOOP.md`](docs/GOALLOOP.md), and
[`skills/goal-loop`](skills/goal-loop) packages the operator workflow.
Paste-ready harness glue — a Claude Code stop-hook recipe and a Codex driver
with `goalloop goal` as the exit oracle — ships in
[`examples/goalloop`](examples/goalloop/README.md); for how this posture
compares with the harness-native goal modes (with honest limitations), see
[`docs/GOAL_WITH_RECEIPTS.md`](docs/GOAL_WITH_RECEIPTS.md).

`goalloop` also builds as a standalone distribution whose only third-party
dependency is PyYAML: `./bin/dev build-goalloop` stages and emits
`dist/goalloop-<version>-py3-none-any.whl` plus the sdist, installable with
`pip install dist/goalloop-*.whl`. A `pip install goalloop` from PyPI is
forthcoming (pending the first release and the name-availability check);
until that release lands, the wheel built above is the supported install
path. The release checklist (versioned in
lockstep with the monorepo, including the PyPI name-availability caveat)
lives in [`docs/RELEASING.md`](docs/RELEASING.md).

## Quickstart

Start with the parser-oriented beginner lane.

The smallest reusable input in the repo is:

```json
{
  "ideas": [
    "Compiled regex matching probably helps this parser on repeated log formats.",
    {
      "idea": "A wide capture window is likely to run out of memory on long traces.",
      "confidence": 3,
      "effect": "hurt",
      "risks": ["oom"]
    }
  ]
}
```

That is the exact shape from
[`examples/idea_inputs/minimal.json`](examples/idea_inputs/minimal.json).

This intake stays intentionally small: plain rough ideas plus optional light
directional hints. Keep the first preview easy to author, then introduce an
explicit candidate pool or frontier only when you are actually ready to compare
lanes.

Inspect the available optimization surface:

```bash
autoclanker adapter registry
autoclanker adapter surface
```

Preview that file directly:

```bash
autoclanker beliefs preview \
  --input examples/idea_inputs/minimal.json \
  --era-id era_log_parser_v1
```

Or try the same idea flow inline:

```bash
autoclanker beliefs preview \
  --era-id era_log_parser_v1 \
  --ideas-json '[
    "Compiled regex matching probably helps repeated incident formats.",
    "Keeping breadcrumbs beside each alarm probably pairs well with the context-pair plan."
  ]'
```

If you want the typed canonical beliefs back explicitly:

```bash
autoclanker beliefs canonicalize-ideas \
  --era-id era_log_parser_v1 \
  --ideas-json '[
    "Compiled regex matching probably helps repeated incident formats.",
    "Keeping breadcrumbs beside each alarm probably pairs well with the context-pair plan."
  ]'
```

If you prefer a reusable file, start from
[`examples/idea_inputs/minimal.json`](examples/idea_inputs/minimal.json) or
[`examples/idea_inputs/minimal.yaml`](examples/idea_inputs/minimal.yaml).

That beginner path works well when the underlying harness may later evaluate
several explicit lanes in parallel under the same locked eval contract. The
belief intake stays small; the comparison surface grows only when the search
needs it.

## Demo Paths

If you are deciding where to start, use these in order:

| Demo | Best for | Start with |
| --- | --- | --- |
| [`bayes_quickstart`](examples/live_exercises/bayes_quickstart/README.md) | clearest first demo; parser-based rough-ideas workflow | [`minimal.json`](examples/idea_inputs/minimal.json) or [`bayes_quickstart.json`](examples/idea_inputs/bayes_quickstart.json) |
| [`autoresearch_simple`](examples/live_exercises/autoresearch_simple/README.md) | real-upstream `autoresearch`; mostly additive landscape | [`autoresearch_simple.json`](examples/idea_inputs/autoresearch_simple.json) |
| [`cevolve_synergy`](examples/live_exercises/cevolve_synergy/README.md) | real-upstream `cevolve`; interaction-heavy landscape | [`cevolve_synergy.json`](examples/idea_inputs/cevolve_synergy.json) |
| [`bayes_complex`](examples/live_exercises/bayes_complex/README.md) | advanced priors, feasibility, and graph directives | [`docs/LIVE_EXERCISES.md`](docs/LIVE_EXERCISES.md) |

First commands for each path:

- `bayes_quickstart`: `autoclanker beliefs preview --input examples/idea_inputs/minimal.json --era-id era_log_parser_v1`
- `autoresearch_simple`: `./bin/dev test-upstream-live`
- `cevolve_synergy`: `./bin/dev test-upstream-live`
- `bayes_complex`: follow section `3.4` in [`docs/LIVE_EXERCISES.md`](docs/LIVE_EXERCISES.md)

The first row is the simplest product demo. The `autoresearch` and `cevolve`
rows are contrast exercises over different upstream-flavored workloads, not the
same parser app in three different modes.

If you are browsing the repo tree directly,
[`examples/README.md`](examples/README.md) separates the runnable demos from the
secondary toy examples.

## Session Flow

The intended flow is:

```text
rough ideas
→ preview or canonicalize
→ session init (store preview + locked eval contract)
→ apply previewed beliefs
→ run-eval or ingest eval results
→ fit
→ suggest against an explicit candidate pool or frontier
→ recommend-commit
```

The important additive behavior in this phase is:

- `fit` now records whether the objective backend was the exact joint linear
  posterior or the heuristic fallback, plus condition diagnostics and fit time;
- `suggest` records whether acquisition used real constrained Thompson sampling
  or the optimistic fallback path;
- `query.json` now prefers concrete candidate or family comparison prompts when
  uncertainty is localized enough to ask a clean lane-vs-lane question.

A minimal session kickoff looks like:

```bash
autoclanker session init \
  --session-id parser-demo \
  --era-id era_log_parser_v1 \
  --ideas-json '[
    "Compiled regex matching probably helps repeated incident formats.",
    "Keeping breadcrumbs beside each alarm probably pairs well with the context-pair plan."
  ]'
```

`session init` returns a `preview_digest`. Apply that digest before fitting or
suggesting so beliefs become active:

```bash
autoclanker session apply-beliefs \
  --session-id parser-demo \
  --preview-digest <digest-from-session-init>
```

If you want `autoclanker` itself to execute the evals under the locked contract,
use `run-eval` for one candidate or `run-frontier` for a multi-path frontier:

```bash
autoclanker session run-frontier \
  --session-id parser-demo \
  --frontier-input examples/frontiers/parser_frontier.json
```

Those hardened execution commands use the locked eval contract as the trust
boundary. They isolate the candidate workspace, and when the active eval policy
marks the benchmark as measurement-sensitive they also serialize the measured
phase behind a contract-scoped lease and record soft-stabilization metadata on
the eval result.

The trust boundary is enforced in both directions. If the benchmark surface
drifts after `session init`, then `run-eval`, `run-frontier`, and `ingest-eval`
all refuse to record observations against the stale locked contract; accept an
intentional change explicitly instead:

```bash
autoclanker session relock-contract \
  --session-id parser-demo \
  --reason "intentional benchmark refresh"
```

The relock (like a forced re-init) is recorded in an append-only
`contract_events.jsonl` provenance log with both digests, a timestamp, and the
acting user. Re-running `session init` on an existing session id requires
`--force`, which archives prior observations, eval runs, the previous
belief epoch's artifacts (beliefs, surface overlay, compiled preview and
priors, canonicalization summary), and the previous run-derived artifacts
(posterior and belief-delta summaries, query, frontier status, commit
decision, proposal ledger, influence summary, RESULTS report, plots, and the
observation quarantine) rather than mixing them with the fresh
contract; the `force_reinit` event and the init output record the archived
names (only `contract_events.jsonl` stays in place, as the append-only
provenance log), so a re-initialized session reports an empty frontier and no
inherited proposals until new evidence arrives, and a session
whose overlay artifact disagrees with its manifest flag fails closed rather
than silently applying a stale gene surface. An eval still in flight when the
re-init lands is refused at append: archival and the fresh manifest install
share the store's observations write lock with every observation append, which
re-reads the manifest and rejects era-mismatched observations fail-closed
(era-mismatched rows found at read are quarantined with reason
`era_mismatch`). Repeated executions of the same candidate, seed,
and replication under the same locked contract deduplicate by a content-derived
`run_id`, so retried loops never double-count observations.

That is the intended operational shape: keep the eval surface fixed, let the
outer harness parallelize what it safely can, and let `autoclanker` preserve
the trust boundary plus the belief-aware ranking and query state around those
results.

For an unattended inner loop, `session next` chains one full step in a single
verb: rank the current frontier, evaluate the top acquisition-ranked candidate
under the locked contract, append the observation, and refresh the posterior
artifacts. It never bypasses the preview-then-apply gate, `--dry-run` reports
the selection without evaluating, and `--run-id <key>` makes driver retries
safe: when a stored eval-run record already carries the same key, the recorded
result is replayed with `"replayed": true` instead of re-evaluating or
refitting, while observation identity itself stays content-derived and
deduplicated either way.

Eval JSON should keep scalar optimization inputs in `raw_metrics`. Put
structured, non-scalar support such as paired-test statistics, callsite
attribution, confidence notes, or profiler summaries in `evidence_metadata` so
the session preserves that evidence without treating it as a modeled metric.

Once the session has observations, `fit`, `suggest`, `frontier-status`,
`review-bundle`, `recommend-commit`, and `render-report` keep a small
human-readable report bundle refreshed inside the session root. When you have
several candidate lanes to compare, `suggest` can rank them together from
`--candidates-input` while the underlying eval runs stay parallelizable in
whatever outer harness you already trust.

## Run Artifacts

The session root now keeps machine-readable Bayesian state, a reproducible
surface snapshot, append-only eval observations, and a compact report bundle:

```text
.autoclanker/<session_id>/
  session_manifest.yaml
  eval_contract.json
  beliefs.yaml
  compiled_preview.json
  compiled_priors.json
  observations.jsonl
  frontier_status.json
  posterior_summary.json
  belief_delta_summary.json
  query.json
  commit_decision.json
  proposal_ledger.json
  influence_summary.json
  eval_runs/
  RESULTS.md
  convergence.png
  candidate_rankings.png
  belief_graph_prior.png
  belief_graph_posterior.png
```

The key files are:

- `RESULTS.md`: current run summary with top candidates, belief-change and
  proposal sections, follow-up queries, and commit state
- `eval_contract.json`: locked benchmark tree, eval harness, adapter, and
  environment digests for the session, plus the effective measurement policy
- `observations.jsonl`: append-only eval results recorded for the session
  including scalar `raw_metrics` and optional structured `evidence_metadata`;
  corrupt lines are quarantined to `observations.quarantine.jsonl` (and
  counted in `session status`) instead of failing reads
- `frontier_status.json`: persisted family representatives, pending queries, and
  heuristic merge suggestions for the active frontier
- `belief_delta_summary.json`: machine-readable prior-vs-posterior change
  summary for strengthened or weakened features, promoted or dropped lanes, and
  remaining uncertainty worth highlighting downstream
- `proposal_ledger.json`: machine-readable per-era proposal state for the
  current best lane, alternatives, blockers, and recommendation linkage
- `eval_runs/`: per-candidate execution records written by `run-eval` and
  `run-frontier`, including contract echo and lease/stabilization metadata;
  `next --run-id` stores its replay-keyed records one file per key, so
  distinct replay keys for the same candidate coexist
- `convergence.png`: observed utility over time plus best-so-far progress
- `candidate_rankings.png`: current ranked candidates with acquisition scores
- `belief_graph_prior.png`: the prior interaction structure implied by active
  beliefs
- `belief_graph_posterior.png`: the posterior interaction structure learned from
  the current era

For wrappers or dashboards, you can derive one normalized review surface without
creating another persisted artifact:

```bash
autoclanker session review-bundle \
  --session-id parser-demo \
  --format json
```

That derived bundle summarizes the same session as Prior / Run / Posterior /
Proposal briefs plus lane, proposal, lineage, trust, evidence, and next-action
state. `RESULTS.md` renders the same review model for human readers.

Treat those charts as evidence views:

- prior graph: what the session believed before evidence
- posterior graph: what still looks plausible after evals
- candidate rankings: which lanes currently look strongest
- convergence: whether new evals are still changing the picture

You can refresh that bundle explicitly at any point:

```bash
autoclanker session render-report \
  --session-id parser-demo
```

## Model-Assisted Canonicalization

`autoclanker` can canonicalize rough ideas with a real model provider, but free
text still never updates the posterior directly. The provider must emit typed
beliefs or explicit metadata-only proposals.

With Anthropic configured:

```bash
autoclanker beliefs canonicalize-ideas \
  --era-id era_log_parser_v1 \
  --canonicalization-model anthropic \
  --ideas-json '[
    "Bias the search toward reusing the parse path for recurring incident families."
  ]'
```

With any OpenAI-compatible chat endpoint configured:

```bash
export OPENAI_API_KEY="..."
export AUTOCLANKER_OPENAI_MODEL="gpt-5.5"
# Optional for proxies or self-hosted gateways:
export AUTOCLANKER_OPENAI_API_URL="https://api.openai.com/v1/chat/completions"

autoclanker beliefs canonicalize-ideas \
  --era-id era_log_parser_v1 \
  --canonicalization-model openai-compatible \
  --ideas-json '[
    "Bias the search toward reusing the parse path for recurring incident families."
  ]'
```

## Advanced Beliefs

The beginner lane is intentionally small. When you need direct prior geometry or
explicit pair-screening rules, use the advanced skill in
[`skills/advanced-belief-author/SKILL.md`](skills/advanced-belief-author/SKILL.md).

That workflow is:

```text
rough ideas
→ inspect registry and surface
→ canonicalize
→ preview
→ escalate only the unresolved or high-impact beliefs
→ emit a compact advanced JSON belief batch
```

## Live Exercises

Recommended runnable demos:

- [`examples/live_exercises/bayes_quickstart`](examples/live_exercises/bayes_quickstart)
- [`examples/live_exercises/autoresearch_simple`](examples/live_exercises/autoresearch_simple)
- [`examples/live_exercises/cevolve_synergy`](examples/live_exercises/cevolve_synergy)
- [`examples/live_exercises/bayes_complex`](examples/live_exercises/bayes_complex)

Secondary toy examples:

- [`docs/toy_examples/README.md`](docs/toy_examples/README.md)
- [`docs/TOY_EXAMPLES.md`](docs/TOY_EXAMPLES.md)

Useful validation lanes:

- `./bin/dev check`: self-contained required gate
- `./bin/dev test-upstream-live`: real-upstream non-billed smoke lane
- `AUTOCLANKER_ENABLE_LLM_LIVE=1 ./bin/dev test-live`: billed real-model-provider lane

## Documentation

- [`docs/SPEC.md`](docs/SPEC.md): normative product contract
- [`docs/DESIGN.md`](docs/DESIGN.md): architecture and workflow decisions
- [`docs/INTEGRATIONS.md`](docs/INTEGRATIONS.md): adapter model and upstream behavior
- [`docs/ISSUE_SEEDER.md`](docs/ISSUE_SEEDER.md): issue seed contract and artifact bundle
- [`docs/HOST_ADAPTERS.md`](docs/HOST_ADAPTERS.md): optional static-site, storage, and LLM adapter seams
- [`docs/BELIEF_INPUT_REFERENCE.md`](docs/BELIEF_INPUT_REFERENCE.md): belief fields, bounds, and beginner inputs
- [`docs/LIVE_EXERCISES.md`](docs/LIVE_EXERCISES.md): runnable demos and live lanes
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md): deterministic comparison targets and report script
- [`docs/LOOP_DIAGRAM.md`](docs/LOOP_DIAGRAM.md): compact loop visual
- [`docs/TOY_EXAMPLES.md`](docs/TOY_EXAMPLES.md): secondary toy examples for code-level intuition
- [`docs/WHITEPAPER.md`](docs/WHITEPAPER.md): research framing and design rationale
- [`docs/GOALLOOP.md`](docs/GOALLOOP.md): deterministic goal-loop contract and per-harness drivers
- [`docs/COMPLIANCE_MATRIX.md`](docs/COMPLIANCE_MATRIX.md): machine-readable acceptance mirror

## Development

From a checkout:

```bash
./bin/dev setup
./bin/dev check
```

The main local quality commands are:

```bash
./bin/dev format
./bin/dev lint
./bin/dev typecheck
./bin/dev pylint
./bin/dev test
./bin/dev test-full
./bin/dev check
```

See [`.github/CONTRIBUTING.md`](.github/CONTRIBUTING.md), [`docs/STYLE.md`](docs/STYLE.md), and
[`docs/developer-environment.md`](docs/developer-environment.md) for contributor
guidance.

## License

Apache 2.0. See [`LICENSE`](LICENSE).
