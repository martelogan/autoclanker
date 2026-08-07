# RFC T4-001: Eval-surface hardening — held-out gate splits, real environment digests, change-point monitoring

- Status: proposed (design RFC; implementation is a follow-on tier)
- Scope: `goalloop/model.py`, `goalloop/cli.py`,
  `autoclanker/bayes_layer/adapters/goalloop_loop.py`,
  `autoclanker/bayes_layer/eval_contract.py`,
  `autoclanker/bayes_layer/cli_session.py`, plus a new
  `autoclanker/bayes_layer/drift_monitor.py`
- Code citations are anchored on stable symbols (function, class, and constant
  names) rather than volatile line numbers, following the T4-006/T4-007
  precedent. Written against the tree after waves T0–T3 landed and re-verified
  by symbol against the current tree after audit waves R1–R4 landed — the R1–R3
  fixes shifted this file's original line numbers onto unrelated code, so the
  citations were re-anchored on symbols to end that drift class. Every cited
  symbol was confirmed present in the current tree; where a mechanism moved to a
  new primitive (e.g. gate execution to the bounded runner) the citation names
  the current symbol, not the superseded one.

The standing SOTA-audit verdict is "fix unattended-loop trust first". Waves
T0–T2 already closed the worst gaps: `session run-eval` and `session
run-frontier` re-verify the locked eval surface before executing
(`_require_unchanged_eval_surface`, `cli_session.py`, called at
`cli_session.py` and `cli_session.py`), observations carry a
content-derived `run_id` and ingest deduplicates on it
(`compute_run_id`, `eval_contract.py`; dedup at
`cli_session.py` and `cli_session.py`), the goalloop adapter
runs gates in the isolated workspace or honestly records
`isolation_mode: "none"` (`_resolve_run_root`,
`goalloop_loop.py`), and structural `goal` blocks exit with the
dedicated `EXIT_GOAL_BLOCKED = 3` namespace (`goalloop/cli.py`). This RFC
specifies the three remaining hardening layers: hiding part of the definition
of green from the optimizing agent, making `environment_digest` carry real
information, and watching the observation stream for regime shifts that no
digest can see.

## Holdout gate splits

Today the goalloop charter exposes 100% of its gates to the agent being
optimized: the charter frontmatter parses a single `gates:` list
(`goalloop/model.py`) into `Charter.gates`
(`goalloop/model.py`), every gate runs in the adapter's evaluation loop
and feeds metrics (`goalloop_loop.py`, metrics folded into
`utility`/`delta_perf` at `goalloop_loop.py`), and the same full list
runs under `goalloop gate` and `goalloop goal`
(`_run_gates`, `goalloop/cli.py`; invoked from `run_gate` at
`goalloop/cli.py` and from `run_goal` at `goalloop/cli.py`). METR's
visibility results and SpecBench-style spec-gaming motivate withholding part
of the definition of green from the optimizer.

### Decided semantics: hide outcomes, make tampering evident

A file-based contract cannot cryptographically hide gate COMMANDS from an
agent with filesystem read access. The design therefore hides OUTCOMES and
makes tampering detectable (the command-hiding variant is recorded under Open
questions):

1. Charter frontmatter gains an optional `holdout_gates:` string list,
   parsed with the same validation as `gates:` (insertion point directly
   after `goalloop/model.py`). `Charter` gains
   `holdout_gates: tuple[str, ...] = ()` alongside the existing opt-in
   fields (`pins` at `model.py`, `audit_countersign` at `model.py`,
   `tracker_locked` at `model.py`).
2. `contract_digest()` (`goalloop/model.py`) includes
   `"holdout_gates": list(charter.holdout_gates)` in the digest payload ONLY
   when the tuple is non-empty, following the established only-when-set
   pattern (`model.py`) so every currently locked loop keeps its
   digest bit-identical.
3. `goalloop gate` and the handoff prompt run/show only the visible
   `gates` (`_run_gates`, `goalloop/cli.py`; `HANDOFF_PROTOCOL`,
   `goalloop/model.py`). The implementing agent's inner loop never observes
   *per-gate* holdout results: no individual holdout gate name, command,
   output, or pass/fail is exposed through `gate`, the handoff surface, or the
   optimizer metrics of point 4. The claim is scoped deliberately — it is a
   guarantee about intermediate, per-gate signal, NOT about the single
   terminal done-bit that point 5 necessarily exposes (see the honest residual
   in point 5 and Open question 4).
4. `GoalloopAdapter.evaluate_candidate` (`goalloop_loop.py`) runs
   only visible gates. Holdout metrics never enter `utility`, `delta_perf`,
   or `raw_metrics`, so the Bayesian optimizer cannot fit to them.
5. `goalloop goal` (`run_goal`, `goalloop/cli.py`) runs BOTH sets after the
   existing structural checks and collapses the holdout result to a SINGLE
   terminal bit: the run's exit code and a `holdout_check` history event
   `{"event": "holdout_check", "passed": bool, "gates_total": int,
   "contract_digest": str}`, appended before emitting the verdict — matching
   `goal`'s record-before-print discipline (`run_goal`, `goalloop/cli.py`).
   Honest residual (the boundary of point 3's guarantee): a driver that polls
   `goal` every iteration — as the shipped `HANDOFF_PROTOCOL` step 5 and the
   `examples/goalloop/README.md` exit-oracle drivers do — therefore does
   observe a coarse holdout pass/fail oracle at the terminal done-check, even
   though it never sees which holdout gate failed, its command, or its output.
   To keep that residual as small and structural as the design intends,
   holdout failure is reported as the dedicated structural
   `EXIT_GOAL_BLOCKED` code (`goalloop/cli.py`) rather than propagating the
   failing holdout gate's own exit code verbatim: a polling driver learns only
   "not yet done", indistinguishable from any other structural block (pending
   rows, drift, unconverged audit), NOT a per-gate exit code it could
   fingerprint to a specific holdout check. This is the outcome-hiding design
   honoured to the file-based contract's limit; the irreducible one-bit
   done-oracle is recorded in Open question 4.
6. Because `holdout_gates` joins `contract_digest`, the adapter's existing
   drift refusal covers holdout edits with zero new code: evaluation
   recomputes the digest and refuses when it no longer matches the lock
   (`goalloop_loop.py`), and `goal` blocks on the same drift
   (`goalloop/cli.py`).

### Charter frontmatter example

```yaml
---
name: checkout-latency
gates:
  - ./bin/dev lint
  - uv run pytest tests/test_checkout.py
holdout_gates:
  - uv run pytest tests/holdout/test_checkout_invariants.py
  - ./scripts/holdout_p99_budget.sh
audit:
  auditor: "claude -p"
  convergence: no_major
---
```

### Optional stronger variant: sealed holdout file

For operators who also want command opacity, a charter key
`holdout_gates_file: <loop-root-relative path>` names a file whose commands
are loaded only by `goalloop goal`; the file's sha256 joins `contract_digest`
(same only-when-set rule). The operator instructs agents not to read the
file; enforcement is procedural, but drift is tamper-evident two ways: the
digest breaks if the charter key changes, and the file itself can (and
should) additionally be pinned via the T2-005 referent-pinning mechanism
(`lock --pin-files`, `pins` at `model.py`, checked by `pin_drift` in both
`run_goal` and the adapter at `goalloop_loop.py`), which `goal` and
`evaluate_candidate` already enforce. Gate SCRIPT contents referenced by
visible gates remain outside the charter digest by design — referent pins and
the session tree digests are the mechanisms that catch script edits.

## Environment digests

`environment_digest` is one of the five compared contract fields
(`compare_eval_contracts`, `eval_contract.py`) but is vacuous for
goalloop adapters today: it digests
`{"paths": [...]}` built from `metadata.environment_paths`
(`eval_contract.py`, digest built at `eval_contract.py`), and no
goalloop config sets `environment_paths` (repo grep: the key appears only in
`docs/INTEGRATIONS.md` and `tests/test_eval_contract_frontier.py`), so
every goalloop contract carries the digest of `{"paths": []}`.

Decision: keep the existing contract field and add no new keys to
`contract_fields` (`eval_contract.py`) — adding a key would change
`contract_digest` for every adapter and invalidate all stored session locks.
Instead:

1. Adapter configs gain `metadata.environment_probe_commands: [str]` —
   commands whose captured stdout (stripped) is folded into the
   `environment_digest` JSON payload as
   `{"paths": [...], "probes": [{"command": str, "output": str}]}`. The
   `"probes"` key is added only when probe commands are configured, so
   sessions without probes keep their current digests (same only-when-set
   discipline as the charter digest).
2. Stability rule (normative): probe outputs must be version-like —
   toolchain versions, lockfile hashes — never timestamps, loadavg, or
   PIDs. A volatile probe makes every capture a drift and bricks the
   session; the implementation must document this next to the key and the
   RFC recommends defaults for goalloop loops:
   `python3 --version`, `uv --version`, `shasum -a 256 uv.lock`.
3. Zero new enforcement code: `environment_digest` is already compared at
   ingest (`handle_ingest_eval` checks the result contract and the CURRENT
   surface, `cli_session.py`) and before every execution
   (`_require_unchanged_eval_surface`, `cli_session.py`). Only the
   capture changes.

Note that adding probe commands to an existing session's adapter config is
itself an intentional surface change: it shifts both `adapter_config_digest`
(metadata is digested at `eval_contract.py`) and
`environment_digest`, so the operator relocks with
`session relock-contract` (`cli_session.py`) and the change lands in
`contract_events.jsonl` — recorded, never silent.

## Change-point monitoring

Digests catch what they hash; they cannot see a regime shift arriving through
the measurements themselves (a dependency upgrade inside a probe-less
environment, a flaky benchmark machine, a gate script whose behavior changed
without its bytes changing — e.g. network state). The third layer watches
`observations.jsonl` directly.

New module `autoclanker/bayes_layer/drift_monitor.py`:

```python
def detect_observation_drift(
    observations: Sequence[ValidEvalResult],
    *,
    config: DriftMonitorConfig,
) -> DriftReport: ...
```

For each `patch_hash` with at least `min_series` observations (default 5),
run a deterministic CUSUM over the utility sequence in ingestion order
(quarantined lines are already excluded by
`read_observations_with_quarantine`, `session_store.py`). The
threshold is closed-form, `h = k * sigma`, with `sigma` estimated from
within-series variance — NO bootstrap or permutation testing, preserving the
required-gate determinism rule. Otava's e-divisive estimator is the cited
inspiration; the deterministic CUSUM is the adopted rule.

`DriftReport` is a frozen slotted dataclass in `types.py`, persisted as a new
session artifact `observation_drift_report.json`:

```json
{
  "era_id": "era_001",
  "generated_at": "2026-07-21T00:00:00+00:00",
  "series": [
    {
      "patch_hash": "…",
      "candidate_ids": ["cand_a"],
      "count": 9,
      "changepoints": [
        {"index": 5, "before_mean": 0.248, "after_mean": 0.121, "cusum_stat": 6.4}
      ],
      "verdict": "shifted"
    }
  ],
  "policy": {"kind": "cusum_v1", "k": 4.0, "min_series": 5},
  "drift_suspected": true
}
```

Wiring (all existing patterns, no new machinery):

- filename key `observation_drift_report` added to
  `session_store.artifact_filenames` in `configs/default_bayes_layer.yaml`
  (the `artifact_filenames:` block) and to `SessionArtifactConfig`
  (`config.py`), with write/load methods on
  `FilesystemSessionStore`;
- computed and written in `handle_ingest_eval` after the append
  (`cli_session.py`) and in `handle_fit` (`cli_session.py`);
- `drift_suspected` surfaces in `_status_payload`
  (`cli_session.py`);
- config-gated commit behavior: `monitoring.block_commit_on_drift`
  (default `false` = warn-only). When enabled, `recommend_commit`
  (`commit_policy.py`) returns `recommended=false` with a reason naming
  the drift artifact. Either way the report is persisted — recorded, never
  silent.

Sequencing note (updated to current reality): the plan-time caveat that
run-eval "currently skips" the lock check is RESOLVED — T0-010 landed the
run-eval/run-frontier drift guard (`cli_session.py`, `480-483`,
`1105-1110`), so monitoring complements a closed enforcement loop instead of
papering over a bypass. Its remaining unique value is exactly the class of
drift digests cannot express: measurement-level regime shifts.

## Digest and lock migration

Worked stability table — which locks survive which steps:

| Existing state | Action | Charter `contract_digest` | Session eval-contract lock | Consequence |
| --- | --- | --- | --- | --- |
| Locked loop, no holdout | none (upgrade goalloop) | unchanged (only-when-set) | unchanged | survives; zero migration |
| Locked loop, no holdout | add `holdout_gates:` | CHANGES | unchanged until recapture | `goal`/adapter block as drift until intentional `goalloop lock` — the desired recorded act |
| Locked loop with holdout | edit a holdout gate | CHANGES | — | drift refusal at `goalloop_loop.py`; re-lock required |
| Session, no probes | none (upgrade autoclanker) | — | unchanged (`{"paths": []}` digest and no `"probes"` key) | survives; zero migration |
| Session, no probes | add `environment_probe_commands` | — | CHANGES (`environment_digest` + `adapter_config_digest`) | `session relock-contract` required; event recorded in `contract_events.jsonl` |
| Session with probes | probed tool version changes | — | current capture drifts | run-eval/ingest refuse until relock — the point of the feature |
| Any session | drift monitor ships | — | unchanged (side artifact only) | no migration; new artifact appears on next fit/ingest |

## Compliance obligations

Implementation (not this RFC) must land the following together, per the
compliance-matrix coupling rules in `CLAUDE.md`:

- New matrix ID `M10-010` — "goalloop honors holdout gate splits: `gate`
  and the handoff surface run only visible gates, the goalloop adapter
  never folds holdout results into optimizer-visible metrics, and `goal`
  runs both sets and records a `holdout_check` history event." (Deviation
  from the plan document: it proposed M10-005, which was since taken by
  T2-005 referent pinning; M10-009 was subsequently taken by S8
  standalone-distribution packaging, so the M10 family currently ends at
  M10-009.)
- New matrix ID `M4-011` — "A deterministic observation drift report is
  computed and persisted as a session artifact, and commit recommendations
  surface `drift_suspected` per the configured monitoring policy."
  (Deviation: the plan proposed M4-009/M4-010, both since taken by T3-005
  and T3-008; the M4 family currently ends at M4-010.)
- Both IDs enter `tests/compliance_matrix.json` + `docs/COMPLIANCE_MATRIX.md`
  (literal-substring mirror) + `@covers` tests
  (`tests/test_goalloop_holdout.py`, `tests/test_drift_monitor.py` —
  flat, filename-mapped).
- `docs/GOALLOOP.md` charter-frontmatter documentation and
  `skills/goal-loop/SKILL.md` update together (skill/CLI sync rule).
- `docs/SPEC.md` section 6 gains normative holdout text.
- `docs/INTEGRATIONS.md` drift-refusal prose (literal-substring-pinned by
  doc-sync tests) must be extended, never reworded.
- New config keys (`environment_probe_commands`, `monitoring.*`,
  `min_series`/`k` for the CUSUM policy) follow the yaml + frozen-dataclass
  lockstep rule (`load_bayes_layer_config` raises on missing keys,
  `config.py`).

## Open questions

1. Outcome-hiding vs command-hiding: the sealed `holdout_gates_file`
   variant weakens to procedural enforcement against a filesystem-reading
   agent. This RFC recommends outcome-hiding as the default and the sealed
   file as an opt-in stronger mode; a genuinely adversarial setting needs an
   out-of-tree holdout runner (out of scope here, natural pi-autoclanker
   follow-on).
2. Should `goalloop status` disclose the COUNT of holdout gates (tamper
   deterrence) or nothing at all (maximum opacity)? Recommended: count
   only.
3. CUSUM `k` default: 4.0 (conservative, few false alarms) vs 3.0. Needs
   calibration against the fixture adapter's replicate spread once
   implemented; ship warn-only either way.
4. The irreducible one-bit done-oracle. Because `goalloop goal` must report
   whether the loop is done, and "done" includes "holdout passed", a driver
   that polls `goal` each iteration necessarily observes one bit of holdout
   information at the terminal check — a coarse pass/fail that a persistent
   agent could in principle tune against over many iterations. Point 5 shrinks
   this to the minimum a file-based contract allows: a structural
   `EXIT_GOAL_BLOCKED` that reveals no per-gate identity, command, or exit
   code, and never enters the optimizer's fitted metrics (point 4). Fully
   removing even that one bit requires the holdout check to run OUTSIDE the
   agent-visible `goal` command — the out-of-tree holdout runner already noted
   in Open question 1 — which is the recommended posture for a genuinely
   adversarial setting. This RFC accepts the residual one-bit terminal oracle
   as the honest limit of the in-tree, file-based design, and states it here
   rather than claiming an unqualified "never observes".
