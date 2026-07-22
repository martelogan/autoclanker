# RFC T4-002: Evidence-adaptive prior discounting with misleading-prior detection

- Status: proposed (design RFC; implementation is a small follow-on now that
  its blockers have landed)
- Scope: `autoclanker/bayes_layer/surrogate_objective.py`,
  `autoclanker/bayes_layer/surrogate_feasibility.py`,
  `autoclanker/bayes_layer/config.py`, `configs/default_bayes_layer.yaml`,
  `autoclanker/bayes_layer/session_store.py`, `docs/SPEC.md`
- Code citations are anchored on stable symbols (function, class, and constant
  names) rather than volatile line numbers, following the T4-006/T4-007
  precedent. Written against the tree after waves T0–T3 landed and re-verified
  by symbol against the current tree after audit waves R1–R4 landed — the R1–R3
  fixes shifted this file's original line numbers, so the citations were
  re-anchored on symbols to end that drift class. Every cited symbol was
  confirmed present in the current tree.

Priors currently decay by TIME and ERA only: `_prior_lookup`
(`surrogate_objective.py`) multiplies each prior's precision by
`per_eval_multiplier ** observation_count` and by
`cross_era_transfer ** era_distance` (`configs/default_bayes_layer.yaml`
carries the defaults) — never by disagreement with observed evidence. The V1
audit (CL-01a) confirmed the resulting loophole: prior precision is unbounded
while data precision is finite, so a sufficiently confident expert prior can
override any amount of contradicting evidence. Wave T1 has since rebuilt both
sides of that trade — the commit gate now fires from accumulated evidence
against a registry-default incumbent (T1-007, `commit_policy.py`; the
first in-repo `recommended is True` assertion lives at
`tests/test_modeling.py`), and observation noise is replicate-
informed instead of floored at 0.25 (T1-001, `_pooled_observation_noise` and
`_observation_precision`, `surrogate_objective.py`). Evidence-gating
the priors is the remaining closure: a misleading prior must lose influence
in proportion to how strongly the data contradict it, and the discount must
be a persisted artifact (the repo's "never silent" idiom). This is also the
positioning against DynaBO (arXiv:2511.02570), which gates priors by
provenance metadata; we gate by observed evidence.

## Discount statistic

Per prior `target_ref` `f` with observed support:

```
z_f     = |mu_prior_f - delta_hat_f| / sqrt(V_prior_f + s2_f)
gamma_f = min(1.0, (z_crit / max(z_f, eps))^2)
```

applied as `effective_precision_f *= max(gamma_f, min_discount)`.

Where, tied to current code:

- `mu_prior_f`, `V_prior_f` come from the compiled spec: `spec.item.mean`
  and `max(spec.item.scale**2, _MIN_PRIOR_VARIANCE)` — exactly the
  variance rule at `surrogate_objective.py` (`_MIN_PRIOR_VARIANCE = 0.05`
  at `surrogate_objective.py`), aggregated across specs sharing a
  `target_ref` the same way `_prior_lookup` already precision-weights them.
- `delta_hat_f` is the precision-weighted mean of centered utilities
  (`utility_mean - baseline`) over aggregates whose encoded features contain
  `f` — the same iteration the exact backend's design-matrix loop performs
  at `surrogate_objective.py`, reusing `iter_feature_memberships`
  (`feature_encoder.py`).
- `s2_f = 1 / sum_a precision_a` over those aggregates, with `precision_a`
  from `_observation_precision` (`surrogate_objective.py`) — i.e.
  the replicate-informed, pool-shrunk noise that T1-001 landed, not a flat
  floor.
- `z_crit` defaults to 2.0; `eps` guards division by zero. The smooth
  quadratic taper is the adopted form (a hard threshold at `z_crit` is the
  recorded alternative under Open questions).
- Features with zero observed support get `gamma_f = 1` — no evidence, no
  discount. Time/era decay still applies unchanged, and the two compose
  multiplicatively (order irrelevant).

`min_discount` (default 0.05) floors the multiplier so a misleading prior is
neutralized, never erased — the belief remains inspectable in every artifact
that today shows `prior_mean`/`prior_variance` per feature.

## Hook points

`_prior_lookup` cannot compute the discount — it has no observations. The
hook lands in the fit functions:

1. Exact backend: in `fit_objective_surrogate`
   (`surrogate_objective.py`), after `aggregates` and `prior_lookup`
   are built (`surrogate_objective.py`) and at the point the
   per-feature prior precisions are assembled into `prior_precision_vector`
   (`surrogate_objective.py`), compute `gamma` per feature from the
   aggregate memberships and scale the corresponding
   `prior_precision_vector` entries. `sigma2_pool` is already computed one
   line below (`surrogate_objective.py`); the implementation hoists
   it above the prior assembly so `s2_f` and the design loop share one
   estimate.
2. Heuristic fallback backend: `_heuristic_fit_objective_surrogate`
   (`surrogate_objective.py`) applies the same `gamma_f` to
   `prior_precision` in its posterior update
   (`posterior_precision = prior_precision + support / observation_noise`,
   `surrogate_objective.py`). The V1 CL-02a constraint stands: the two
   backends must not diverge on discounting, and a shared helper computing
   `(delta_hat_f, s2_f, gamma_f)` per feature is the way to guarantee it.
3. Feasibility mirror: `surrogate_feasibility.py` consumes its own
   `_prior_lookup` (`surrogate_feasibility.py`) via
   `_feature_prior_lookup` (`surrogate_feasibility.py`) into the update
   at `surrogate_feasibility.py`
   (`posterior_precision = support + prior_precision`). The mirrored
   statistic is a Beta-binomial disagreement z on `aggregate.valid_rate`
   versus the prior-implied rate; it scales `prior_precision` the same way.
   Whether feasibility discounting ships in v1 or v2 is an open question
   (its statistic is less settled).
4. Duplication rule: `_era_distance` is deliberately duplicated between
   `surrogate_objective.py` and `surrogate_feasibility.py` with the
   CLAUDE.md lockstep note. The discount helper faces the same choice;
   decision: extract ONE shared helper into a neutral module (e.g.
   `feature_encoder.py` or a new `prior_evidence.py`) rather than
   duplicating — unlike `_era_distance` the discount math is nontrivial and
   divergence would be a correctness bug, not a style drift.

## Artifact shape

New session artifact `prior_evidence_report.json` — never silent:

```json
{
  "era_id": "era_001",
  "generated_at": "2026-07-21T00:00:00+00:00",
  "policy": {"kind": "prior_evidence_zsq_v1", "z_crit": 2.0, "min_support": 2},
  "targets": [
    {
      "target_ref": "main:tuning.mode=fast",
      "source_belief_ids": ["belief_0001"],
      "prior_mean": 1.0,
      "prior_variance": 0.05,
      "data_delta": -0.0011,
      "data_precision": 225000.0,
      "support": 3,
      "disagreement_z": 4.48,
      "discount_factor": 0.2,
      "flag": "misleading"
    }
  ]
}
```

- `flag` is `"misleading"` when `z_f > z_crit` AND `support >= min_support`
  (default 2), `"insufficient_evidence"` when support is positive but below
  `min_support`, else `"consistent"`.
- `source_belief_ids` come from `spec.source_belief_id` on the compiled
  specs, so a flagged prior is traceable to the belief that authored it.
- Wiring follows the established artifact pattern: filename key
  `prior_evidence_report` in `session_store.artifact_filenames`
  (`configs/default_bayes_layer.yaml`) + a field on
  `SessionArtifactConfig` (`config.py`) + write/load methods on
  `FilesystemSessionStore`. Written by `handle_fit`, `handle_suggest`, and
  `handle_recommend_commit` alongside `posterior_summary`
  (`cli_session.py`, `cli_session.py`,
  `cli_session.py`).
- Decision (flagged): `ObjectivePosterior` stays untouched in v1 to avoid
  churning pinned expectation JSONs (`tests/test_bayes_showcase.py`,
  `examples/live_exercises/bayes_complex/expected_outcome.json`) and the
  `posterior_summary` surface consumed by `reporting.py`/`ux_artifacts.py`;
  `PosteriorSummary` gains only `prior_discounts_active: bool` plus the
  artifact path.

## Config

New yaml block, parsed into a frozen slotted dataclass:

```yaml
beliefs:
  prior_evidence_policy:
    enabled: true
    z_crit: 2.0
    min_support: 2
    min_discount: 0.05
```

`PriorEvidencePolicyConfig` joins `BeliefCompilerConfig` in `config.py`;
`load_bayes_layer_config` (`config.py`) raises on missing keys, so the
yaml and dataclass land in the same commit. Determinism: the discount is a
pure function of the observations and the compiled bundle — same inputs,
same `gamma` — safe for the required gate.

## Worked example

Numbers from the V1 commit-gate probe (fixture adapter, 8 candidates × 3
replicates, incumbent aggregate `utility_mean = 0.2487`, best candidate
predicted `0.2476`, true fixture replicate variance in `4e-06 .. 4e-05`).
Feature `f` carries a confident misleading expert prior `mu_prior = +1.0`,
`scale = 0.1` (so `V_prior = max(0.01, 0.05) = 0.05` via the
`_MIN_PRIOR_VARIANCE` floor), one supporting aggregate with `n = 3`
replicates, observed centered delta `delta_hat_f = -0.0011`:

| Noise regime | `s2_f` (= sigma²/n) | `z_f` | `gamma_f` | flag |
| --- | --- | --- | --- | --- |
| Flat 0.25 floor (pre-T1-001) | 0.25 / 3 = 0.0833 | 1.0011 / √0.1333 = 2.74 | (2/2.74)² = 0.53 | misleading (barely) |
| Replicate-informed (current tree, σ² ≈ 4e-05) | 4e-05 / 3 ≈ 1.33e-05 | 1.0011 / √0.05001 = 4.48 | (2/4.48)² = 0.20 | misleading |

Counter-case, showing the statistic declines to punish humble priors: a weak
prior `mu_prior = +0.4`, `scale = 0.3` (`V_prior = 0.09`) on the same data
gives `z = 0.96` under the old floor and `z = 1.34` on the current tree —
`consistent` either way, `gamma = 1.0`. The old flat floor deflated `z` by up
to `sqrt(0.0833 / 1.33e-05) ≈ 79x` in the data-dominated limit (the plan's
"~sqrt(6000)x" figure, before the prior-variance floor bounds it); with
T1-001 landed the denominators are honest and confident misleading priors
separate cleanly from humble ones.

## Interactions with T0/T1

Every plan-time blocker for this design has landed; statuses are current
reality, not future work:

| Interaction | Plan-time status | Current status |
| --- | --- | --- |
| CL-02a noise floor (`_MIN_OBSERVATION_NOISE = 0.25` clamping `s2_f`, deflating z) | implementation-blocking | RESOLVED by T1-001: `_pooled_observation_noise` + `_observation_precision` (`surrogate_objective.py`), floor now `observation_noise.floor: 1.0e-4` (`configs/default_bayes_layer.yaml`) |
| CL-01a commit gate (fired only via prior override) | gate had never fired in-repo | RESOLVED by T1-007: gate is Phi of the joint-posterior contrast vs the registry-default incumbent (`commit_policy.py`, `predict_utility_contrast` at `surrogate_objective.py`); fires on evidence at `tests/test_modeling.py`. Discounting closes the remaining loophole from the other side: a misleading prior can no longer hold `predicted_gain` up against the data |
| Replicate double-counting inflating `support` | not addressed | RESOLVED by T0-006: content-derived `run_id` dedup (`compute_run_id`, `eval_contract.py`) keeps aggregate counts honest |
| Cross-era decay | composes | unchanged: `gamma_f` composes multiplicatively with `decay_factor` (`surrogate_objective.py`); order irrelevant |

## Compliance obligations

Implementation (not this RFC) must land together:

- New matrix ID `M2-007` — "Evidence-adaptive prior discounting is computed
  from observed disagreement, applied to prior precision on both objective
  backends, and recorded in `prior_evidence_report.json` — never silently."
  (Deviation from the plan document: it proposed M2-004, since taken by the
  T1-003/T1-004 factorial-pool work; the M2 family currently ends at
  M2-006, and M2-008 is reserved by RFC T4-003.)
- `tests/compliance_matrix.json` + `docs/COMPLIANCE_MATRIX.md` mirror +
  `@covers("M2-007")` in `tests/test_prior_evidence.py` (flat,
  filename-mapped).
- `docs/SPEC.md` gains section 4.6 with the normative discount rule
  (deviation: the plan said "section 4.5", which now names the commit
  policy — sections are never renumbered).
- `test_runtime_prior_decay_and_observation_weight_shape_posteriors`
  (`@covers("M2-002")`, `tests/test_modeling.py`) must keep
  passing: discounting defaults must not alter zero-observation posteriors
  (guaranteed by `gamma = 1` at zero support).
- Pinned expectation files (`tests/test_bayes_showcase.py`,
  `examples/live_exercises/bayes_complex/expected_outcome.json`) are
  insulated by the v1 decision to leave `ObjectivePosterior` untouched; any
  future promotion of discount fields into the posterior surface must
  update them deliberately.
- `skills/advanced-belief-author` mentions the new artifact only if a CLI
  flag is added (none is, in v1).

## Open questions

1. Functional form: smooth `gamma = min(1, (z_crit/z)^2)` (adopted) vs a
   hard gate at `z_crit`. The smooth taper avoids a cliff where one
   observation flips a prior's influence.
2. Feasibility-side discounting in v1 or v2: the Beta-binomial z is less
   settled than the Gaussian case; shipping objective-only first is
   acceptable if the artifact records `"feasibility": "not_applied_v1"`.
3. Discount record home: side artifact only (adopted for v1) vs optional
   fields on `ObjectivePosterior`/`PosteriorSummary` — more discoverable
   but churns pinned artifacts; revisit when the paper experiments
   (RFC T4-006) need machine-readable per-fit history.
