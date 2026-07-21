# Shipped sample profiles

`before.pb.gz` and `after.pb.gz` are small, deterministic, synthetic pprof CPU
profiles (sample type `cpu/nanoseconds`) committed so every clankerprof command
in the docs is runnable straight from a checkout — no real profile required.

The pair encodes the canonical dual-axis compare scenario:

| profile | `app_parse` (`/srv/app/parse.py`) | `runtime_eval_loop` (`/opt/runtime/eval_loop.c`) | total | app share |
| --- | --- | --- | --- | --- |
| `before.pb.gz` | 5s | 5s | 10s | 50% |
| `after.pb.gz` | 3s | 2s | 5s | 60% |

Everything got absolutely faster (total halved), but the app *share* rose from
50% to 60%. A share-only gate (pre-`clankerprof.compare.v2` semantics) would
have false-flagged this as a regression; the dual-axis gate requires the
absolute time to grow too, so it correctly reports `stable` with per-row
`gate_basis` `share_and_time`.

`slices.yml` defines the matching two-slice view: an `app` slice on path
`srv/app/**` plus a catch-all `default` slice.

## The three-command walk

From the repository root:

```bash
# 1. Decode once into versioned sample facts (exit 0).
clankerprof facts \
  --profile examples/clankerprof/profiles/before.pb.gz \
  --output tmp/before-facts.json
```

The receipt reports `"schema_version": "clankerprof.sample_facts.v2"` and a
summary with `"total_primary_value": 10000000000`.

```bash
# 2. Render the before/after slice reports (exit 0 each).
clankerprof slices \
  --profile examples/clankerprof/profiles/before.pb.gz \
  --slices examples/clankerprof/profiles/slices.yml \
  --output tmp/profiles-before.json
clankerprof slices \
  --profile examples/clankerprof/profiles/after.pb.gz \
  --slices examples/clankerprof/profiles/slices.yml \
  --output tmp/profiles-after.json
```

`tmp/profiles-before.json` shows `app` and `default` at 50% / 5000000000 ns
each; the after twin shows `app` at 60% / 3000000000 ns and `default` at
40% / 2000000000 ns.

```bash
# 3. Gate the pair (exit 0: no dual-axis regression).
clankerprof compare \
  --before tmp/profiles-before.json \
  --after tmp/profiles-after.json \
  --emit-goalloop-metrics
```

The verdict is `"has_regression": false` with slice `app` at
`"delta_abs": 10.0`, `"delta_time_ns": -2000000000`, `"gate_basis":
"share_and_time"`, `"status": "stable"` (share up, absolute time down) and
slice `default` at `"status": "improvement"`. A genuine dual-axis regression
would exit `5`; validation errors exit `2`. The trailing machine line is the
goalloop conduit (add `--emit-eval-evidence` for the row-level envelope):

```
GOALLOOP_METRICS={"after_total_ns": 5000000000, "before_total_ns": 10000000000, "compare_schema_version": "clankerprof.compare.v2", "delta_perf": 0.5, "delta_time_ns:app": -2000000000, "delta_time_ns:default": -3000000000, "has_regression": false, "improved_rows": 1, "regressed_rows": 0, "utility": 0.5}
```

`delta_perf` is `(before_total - after_total) / before_total = 0.5`: positive
means the profile got faster. The reports are byte-stable: re-running the walk
reproduces identical artifacts.

## Regenerating the binaries

The committed bytes are deterministic (the fixture builder gzips with
`mtime=0`). To regenerate, run this snippet from the repository root:

```bash
uv run python - <<'EOF'
from pathlib import Path

from tests.fixtures.pprof_builder import PprofFixtureBuilder


def build_profile(app_ns: int, runtime_ns: int) -> bytes:
    builder = PprofFixtureBuilder.create()
    app_parse = builder.function("app_parse", "/srv/app/parse.py")
    runtime_loop = builder.function("runtime_eval_loop", "/opt/runtime/eval_loop.c")
    builder.sample((builder.location(app_parse),), app_ns)
    builder.sample((builder.location(runtime_loop),), runtime_ns)
    return builder.encode(gzipped=True)


profiles = Path("examples/clankerprof/profiles")
profiles.joinpath("before.pb.gz").write_bytes(
    build_profile(5_000_000_000, 5_000_000_000)
)
profiles.joinpath("after.pb.gz").write_bytes(
    build_profile(3_000_000_000, 2_000_000_000)
)
EOF
```

`tests/test_clankerprof.py::test_clankerprof_example_profiles_decode_and_compare`
pins the shipped bytes to this snippet (the gunzipped payloads must match the
builder's output exactly) and pins the walk's verdict, so accidental drift in
either the binaries or the builder fails the default test lane.
