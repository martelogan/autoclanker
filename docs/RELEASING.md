# Releasing

This document is the release checklist for distributions built from this
monorepo. Today exactly one distribution has a release path: the standalone
`goalloop` package. Uploads are always a maintainer's manual act — no CI job,
agent, or script in this repo ever uploads to PyPI or TestPyPI.

## What ships

The repo-root `pyproject.toml` stays the dev umbrella (uv sync, pytest,
editable installs). Release artifacts for `goalloop` are built from a staging
tree by `scripts/release/build_goalloop_dist.py` (also available as
`./bin/dev build-goalloop`), so the published wheel differs from the dev
layout:

- packages only `goalloop/` (with `py.typed`), `LICENSE`, and the standalone
  README (`goalloop/README.md`);
- depends only on `PyYAML>=6.0.2` — no numpy, matplotlib, or jsonschema;
- exposes one console script: `goalloop = "goalloop.cli:main"`.

`tests/test_release_packaging.py` pins the staged manifest (file set, version,
dependency list) in the default test lane, without network or build steps.

## Versioning policy (lockstep)

- The single version source is `[project].version` in the root
  `pyproject.toml`; the staging script reads it. Bump the monorepo and the
  standalone dist together, and tag releases `goalloop-v<version>`.
- `0.1.x` is alpha: no API stability promise before `0.2`. Keep the
  `Development Status :: 3 - Alpha` classifier until then.

## Name availability (never assert it)

The distribution name `goalloop` is a **placeholder until first upload**.
Whether the name is free on PyPI (and on TestPyPI) must be checked at release
time — it can be claimed by anyone at any moment, so no doc or test in this
repo may assert availability. The same caveat applies to a future
`autoclanker` upload.

Check before every first-time upload:

```bash
pip index versions goalloop        # errors if unpublished; lists versions if taken
# and inspect in a browser:
#   https://pypi.org/project/goalloop/
#   https://test.pypi.org/project/goalloop/
#   https://pypi.org/project/autoclanker/   (phase 2)
```

If the name is taken, pick a new `[project].name` in
`scripts/release/build_goalloop_dist.py` (for example `goalloop-cli`); the
import package and console script stay `goalloop`.

## Release checklist

1. **Gate**: `./bin/dev check` is green on the release commit.
2. **Name availability**: run the checks above; do not proceed on a conflict.
3. **Build**: `./bin/dev build-goalloop` — stages `dist-staging/goalloop/`
   and emits `dist/goalloop-<version>-py3-none-any.whl` plus the sdist.
4. **Metadata check**: `uvx twine check dist/goalloop-*` passes.
5. **Local wheel smoke** (fresh venv):

   ```bash
   python -m venv /tmp/gl-venv && /tmp/gl-venv/bin/pip install dist/goalloop-*.whl
   /tmp/gl-venv/bin/goalloop init --name smoke --gate true --root /tmp/gl-smoke
   /tmp/gl-venv/bin/goalloop goal --root /tmp/gl-smoke   # exits 0 once rows are done
   /tmp/gl-venv/bin/pip list                             # PyYAML is the only third-party dep
   ```

6. **TestPyPI dry run** (manual, maintainer-only):
   `uvx twine upload --repository testpypi dist/goalloop-*`, then smoke it:

   ```bash
   uvx --index-url https://test.pypi.org/simple/ goalloop --help
   ```

   If PyYAML cannot be resolved from TestPyPI, add
   `--extra-index-url https://pypi.org/simple/ --index-strategy unsafe-best-match`.
7. **Real upload** (manual, maintainer-only):
   `uvx twine upload dist/goalloop-*`.
8. **Tag**: `git tag goalloop-v<version>` and push the tag.

## Phase 2: publishing `autoclanker` itself (not implemented)

When the `autoclanker` distribution publishes, its wheel must **exclude**
`goalloop*` and instead depend on `goalloop==<version>` (exact lockstep pin).
Until then, installing today's bundling `autoclanker` wheel alongside the
standalone `goalloop` wheel into one environment is **unsupported**: both
ship the `goalloop` import package and would collide. The `autoclanker` name
on PyPI carries the same availability caveat as above.
