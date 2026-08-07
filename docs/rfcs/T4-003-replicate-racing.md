# RFC T4-003: TRIPLE-style racing for replicate allocation, sized by paired-noise decomposition

- Status: proposed (design RFC; implementation is unblocked — see the
  dependency table at the end)
- Scope: new module `autoclanker/bayes_layer/replication_policy.py`, plus
  `autoclanker/bayes_layer/config.py`, `configs/default_bayes_layer.yaml`,
  `autoclanker/bayes_layer/cli_session.py`,
  `autoclanker/bayes_layer/types.py`, `docs/SPEC.md`
- Code citations are anchored on stable symbols (function, class, and constant
  names) rather than volatile line numbers, following the T4-006/T4-007
  precedent. Written against the tree after waves T0–T3 landed and re-verified
  by symbol against the current tree after audit waves R1–R4 landed — the R1–R3
  fixes shifted this file's original line numbers, so the citations were
  re-anchored on symbols to end that drift class. Every cited symbol was
  confirmed present in the current tree.

The motivating results: replicating an already-measured configuration beats
evaluating a new one when measurement noise dominates parameter uncertainty
(arXiv:2512.21326), and TRIPLE-style racing (arXiv:2402.09723) gives a
principled elimination rule for spending those replicates. The repo already
collects per-`patch_hash` replicate variance
(`aggregate_eval_results`, `feature_encoder.py`;
`utility_variance` at `feature_encoder.py`) and — since T1-001 — actually
uses it: `_pooled_observation_noise` and `_observation_precision`
(`surrogate_objective.py`) turn replicate spread into honest
observation precision instead of clamping it to a 0.25 floor. What is still
missing is any DECISION about when to replicate.

## Where replicate decisions live today

Nowhere.

- `query_policy.py` only emits human queries (`QuerySuggestion` prompts);
  no replication logic.
- `acquisition.py` only ranks a fixed pool (`rank_candidates`,
  `acquisition.py`); no replication logic.
- `replication_index` is an operator-chosen CLI passthrough: `session
  run-eval --replication-index` (`cli_session.py`) and `session next
  --replication-index` (`cli_session.py`) hand it straight to the
  adapter; nothing in the tree ever recommends a value.
- The `replication:` block in `configs/default_bayes_layer.yaml`
  (`enabled`, `fraction`, `always_consider: [baseline, incumbent,
  near_commit]`) is DEAD CONFIG: `load_bayes_layer_config`
  (`config.py`) never parses it, and `grep -rn 'always_consider'
  autoclanker/` returns zero Python consumers. (T1 added the
  `observation_noise` keys and T1-007 the commit-gate keys above this block;
  the block itself is unchanged and still unparsed.)
- `docs/SPEC.md` section 4.4 ("Replication and aggregation") states the policy
  as normative prose — "reserve replication for baseline, incumbent,
  near-commit, and high-value uncertain candidates" — with no implementation
  behind it.

Home for the new logic: `autoclanker/bayes_layer/replication_policy.py`
(NOT `query_policy.py`, the human-query surface; NOT `acquisition.py`, which
ranks a fixed pool). Public function:

```python
def recommend_replications(
    *,
    aggregates: Sequence[AggregatedObservation],
    ranked_candidates: Sequence[RankedCandidate],
    objective_posterior: ObjectivePosterior,
    config: BayesLayerConfig,
) -> tuple[ReplicationSuggestion, ...]: ...
```

with the result type added to `types.py`:

```python
@dataclass(frozen=True, slots=True)
class ReplicationSuggestion:
    candidate_id: str
    patch_hash: str | None
    current_count: int
    reason: Literal[
        "racing_overlap",
        "baseline_anchor",
        "incumbent_anchor",
        "near_commit",
    ]
    priority: float
    noise_share: float
```

## Paired-noise sizing rule

At the decision margin (posterior-best candidate vs the incumbent), split
the predictive variance of the CONTRAST into:

- `V_param` — parameter uncertainty: `d^T Sigma d` with
  `d = x_best - x_incumbent`, exactly the joint-contrast term
  `predict_utility_contrast` already computes (including the
  unmodeled-main contrast variance) at `surrogate_objective.py`
  (`_unmodeled_contrast_variance` at `surrogate_objective.py`).
- `V_meas` — measurement uncertainty: `sigma2_c / n_c`, where `sigma2_c`
  is the candidate's shrunk replicate variance under the T1-001 noise
  model — the same shrinkage `_observation_precision` applies
  (`surrogate_objective.py`), falling back to the pooled
  `sigma2_pool` (`surrogate_objective.py`) when the candidate is
  unobserved.

```
noise_share = V_meas / (V_meas + V_param)
```

Rule: recommend a replicate when `noise_share >
replication.noise_share_threshold` (default 0.5), else spend the slot on a
new candidate — the direct operationalization of "replicates beat new
questions when measurement noise dominates". `noise_share` is recorded on
every suggestion so the allocation is auditable.

## Racing rule

Successive elimination over an active set = the top-K ranked candidates plus
the anchors:

- Candidate `c` stays in the race while its posterior win probability
  against the incumbent exceeds `replication.elimination_eta` (default
  0.05). Win probabilities come from the SAME seeded 32-column coefficient
  draw matrix the ranker already produces (`_thompson_scores`,
  `acquisition.py`; `_THOMPSON_DRAW_COUNT = 32` at
  `acquisition.py`). Because every candidate's sampled utility is
  evaluated under shared coefficient draws
  (`sampled_coefficients` at `acquisition.py`), pairwise comparisons
  are PAIRED for free: the variance of the difference, not of the
  marginals, drives elimination.
- The next replicate goes to the active-set member maximizing
  `overlap = P(|u_c - u_incumbent| < delta)` estimated over the paired
  draw columns — the candidate whose contrast with the incumbent is least
  resolved.
- Current-reality note on the draw matrix: T1-006 already made the matrix
  partially load-bearing — ranking slots each consume an independent draw
  column (`_thompson_slot_selection`, `acquisition.py`) and the
  seed is posterior-salted (`_thompson_seed`, `acquisition.py`).
  `posterior_win_rate`, however, is still computed
  (`acquisition.py`) and carried on `RankedCandidate`
  (`types.py`) without any decision consuming it (its only other
  occurrence in the tree is that field definition). Racing makes it
  load-bearing.

Anchors give the dead yaml vocabulary (`always_consider`) real semantics:

- `incumbent_anchor` — the incumbent the commit gate judges against. Since
  T1-007 this is the REGISTRY-DEFAULT genotype
  (`_INCUMBENT_CANDIDATE_ID = "registry_default"`, `commit_policy.py`;
  `registry.default_genotype(materializable_only=True)` at
  `commit_policy.py`), scored under the joint posterior — the plan-era
  "argmax observed valid utility_mean with a default-0.0 wart" no longer
  exists, and the plan's open question about extracting that computation
  is resolved: racing reuses `registry.default_genotype` and
  `encode_and_score_candidate` directly, guaranteeing the racing incumbent
  and the commit-gate incumbent are the same genotype by construction.
- `baseline_anchor` — the all-defaults genotype. Under the current gate
  this coincides with `incumbent_anchor`; both reason values are kept in
  the vocabulary because they diverge the moment a committed-policy
  pointer exists (the gate's incumbent becomes the last committed
  genotype, while the baseline stays all-defaults). When they coincide the
  policy emits a single suggestion with reason `incumbent_anchor`.
- `near_commit` — the candidate the commit gate currently judges:
  `_select_judged_candidate` (`commit_policy.py`), the
  posterior-mean-best feasible candidate. T1-007 made this anchor real:
  the gate can actually fire (`tests/test_modeling.py`), so
  sharpening its contrast has direct decision value.

Anchors need not be members of the ranked frontier: they are encoded via
`encode_and_score_candidate` and evaluated under the same shared coefficient
draws, so their paired contrasts cost one matrix-vector product each.

## CLI and artifact surface

No new subcommand. `session suggest` gains `replication_suggestions` in its
return payload, and the same tuple is added to the `query.json` artifact by
extending the `store.write_query_artifact` call inside
`_suggest_from_frontier` (`cli_session.py`; protocol signature at
`session_store.py`, implementation at `session_store.py`).
`session next` (`handle_next`, `cli_session.py`) inherits the payload
through the shared `_suggest_from_frontier` path.

Executors act on suggestions through the existing surface:
`session run-eval --replication-index N` with `N = current_count` (the next
free index). Idempotency comes free from T0-006: observation identity is
content-derived over `(session_id, candidate_id, seed, replication_index,
contract_digest)` (`compute_run_id`, `eval_contract.py`), so a
retried replicate request deduplicates instead of double-counting, and a new
replicate requires a fresh `replication_index` (or seed) by construction.

## Config schema

The existing dead block becomes a parsed contract, plus three new keys:

```yaml
replication:
  enabled: true
  fraction: 0.1
  always_consider:
    - baseline
    - incumbent
    - near_commit
  noise_share_threshold: 0.5
  elimination_eta: 0.05
  max_replicates_per_candidate: 5
```

parsed into a frozen slotted `ReplicationPolicyConfig` (`enabled: bool`,
`fraction: float`, `always_consider: tuple[str, ...]`,
`noise_share_threshold: float`, `elimination_eta: float`,
`max_replicates_per_candidate: int`) as a new `replication` field on
`BayesLayerConfig` (`config.py`). `load_bayes_layer_config`
(`config.py`) raises on missing keys, so the yaml keys and the dataclass
must land in the same commit — converting dead config into contract is
itself the breaking change this RFC records.

Determinism: every statistic derives from the posterior-salted seeded draw
matrix and observed aggregates — same inputs, same suggestions — safe for
the required gate.

## Compliance obligations

Implementation (not this RFC) must land together:

- New matrix ID `M2-008` — "Replicate allocation implements the SPEC 4.4
  racing rule deterministically: paired-noise sizing decides
  replicate-vs-explore, successive elimination allocates within the active
  set, and suggestions surface in the suggest payload and query artifact."
  (Deviation from the plan document: it proposed M2-005, since taken; the
  M2 family currently ends at M2-006 and M2-007 is reserved by RFC
  T4-002.)
- `tests/compliance_matrix.json` + `docs/COMPLIANCE_MATRIX.md` mirror +
  `@covers("M2-008")` in `tests/test_replication_policy.py` (flat,
  filename-mapped).
- `docs/SPEC.md` section 4.4 ("Replication and aggregation") rewritten from
  prose wishlist to the normative racing rule — SPEC is normative, so this
  rewrite IS the behavior-change record.
- `configs/default_bayes_layer.yaml` and `config.py` land together (see
  Config schema).
- The `query.json` shape change must be checked against its consumers:
  `review_bundle.py` and `reporting.py` read query artifacts, and any
  pinned artifact expectations (`tests/test_bayes_showcase.py`,
  `examples/live_exercises/*/expected_outcome.json`) must be extended
  deliberately if they pin the artifact's key set.
- `skills/advanced-belief-author` stays untouched (no belief-surface
  change).

## Dependencies (current status)

| Plan-time dependency | Status on this tree |
| --- | --- |
| T1 CL-02a noise-floor fix ("racing on replicate variance is meaningless while max(0.25, var) clamps it") | RESOLVED by T1-001: replicate-informed shrinkage with floor `1.0e-4` (`configs/default_bayes_layer.yaml`, `surrogate_objective.py`). Implementation is unblocked. |
| T1 CL-01a commit-gate rework ("near_commit presumes a gate that can fire") | RESOLVED by T1-007: joint-contrast gate vs registry-default incumbent fires on solved fixtures (`commit_policy.py`, `tests/test_modeling.py`). |
| T4-002 (soft ordering: land discounting first so racing statistics use discounted posteriors) | Still the recommended landing order; both hooks touch fit-time plumbing. |

## Open questions

1. `delta` for the overlap statistic: fixed config value vs tied to the
   commit gate's `epsilon_effective` (`commit_policy.py`).
   Recommended: reuse `epsilon_effective` so "least resolved at the
   decision margin" means the same margin the gate judges.
2. Should `fraction` cap the SHARE of suggested replicates per suggest
   call, or only gate whether the policy runs? Recommended: cap the share,
   matching its name.
3. Whether a future `suggest --batch N` (RFC T4-004) reserves
   `floor(fraction * N)` slots for replicate suggestions — decided there.
