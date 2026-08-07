#!/usr/bin/env python3
"""Stage and build the standalone ``goalloop`` distribution.

The repo-root ``pyproject.toml`` stays the dev umbrella (uv sync, pytest,
editable installs all keep working); release artifacts for the standalone
``goalloop`` distribution are built from a STAGING tree so the published
wheel differs from the dev layout without any repo restructure:

1. copy the ``goalloop/`` package tree (skipping ``__pycache__``), ``LICENSE``,
   and ``goalloop/README.md`` into the staging directory;
2. write a staged ``pyproject.toml`` whose version is read from the root
   pyproject's ``[project].version`` (single source — lockstep policy: bump
   both together, tag ``goalloop-v<version>``) and whose only dependency is
   PyYAML;
3. run ``python -m build --no-isolation`` in the staging tree and copy the
   artifacts to ``dist/``.

The distribution NAME is a placeholder: availability on PyPI must be checked
at release time, never asserted. This script never uploads anything; the
release checklist (including the TestPyPI and PyPI upload steps a maintainer
runs by hand) lives in ``docs/RELEASING.md``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tomllib

from collections.abc import Sequence
from pathlib import Path
from typing import cast

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STAGING_DIR = REPO_ROOT / "dist-staging" / "goalloop"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "dist"

# The staged distribution's single third-party dependency. goalloop imports
# nothing else outside the standard library, and never imports autoclanker;
# tests/test_release_packaging.py enforces both claims.
GOALLOOP_DEPENDENCIES = ("PyYAML>=6.0.2",)

BUILD_TIMEOUT_SEC = 600


def load_root_project_table() -> dict[str, object]:
    with (REPO_ROOT / "pyproject.toml").open("rb") as handle:
        payload = tomllib.load(handle)
    return cast(dict[str, object], payload["project"])


def _toml_string_list(values: Sequence[str]) -> str:
    rendered = ",\n".join(f"    {json.dumps(value)}" for value in values)
    return f"[\n{rendered},\n]"


def staged_pyproject_text(*, version: str, classifiers: Sequence[str]) -> str:
    return (
        "[build-system]\n"
        'requires = ["setuptools>=61.0", "wheel"]\n'
        'build-backend = "setuptools.build_meta"\n'
        "\n"
        "[project]\n"
        'name = "goalloop"\n'
        f"version = {json.dumps(version)}\n"
        'description = "Deterministic, host-neutral goal loops for agent harnesses"\n'
        'readme = "README.md"\n'
        'requires-python = ">=3.11"\n'
        'authors = [{ name = "autoclanker contributors" }]\n'
        'license = "Apache-2.0"\n'
        'license-files = ["LICENSE"]\n'
        'keywords = ["goal-loop", "agent-harness", "cli", "adversarial-audit"]\n'
        f"classifiers = {_toml_string_list(classifiers)}\n"
        f"dependencies = {_toml_string_list(GOALLOOP_DEPENDENCIES)}\n"
        "\n"
        "[project.urls]\n"
        'Repository = "https://github.com/martelogan/autoclanker"\n'
        "\n"
        "[project.scripts]\n"
        'goalloop = "goalloop.cli:main"\n'
        "\n"
        "[tool.setuptools.packages.find]\n"
        'include = ["goalloop*"]\n'
        "\n"
        "[tool.setuptools]\n"
        "include-package-data = true\n"
        "\n"
        "[tool.setuptools.package-data]\n"
        'goalloop = ["py.typed"]\n'
    )


def stage_goalloop_dist(staging_dir: Path) -> dict[str, object]:
    """Populate ``staging_dir`` with the standalone dist tree (no build)."""

    project = load_root_project_table()
    version = cast(str, project["version"])
    classifiers = cast(list[str], project["classifiers"])

    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True)

    shutil.copytree(
        REPO_ROOT / "goalloop",
        staging_dir / "goalloop",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    # goalloop/README.md doubles as the staged dist's top-level README; it is
    # not shipped inside the package itself.
    (staging_dir / "goalloop" / "README.md").unlink()
    shutil.copy2(REPO_ROOT / "LICENSE", staging_dir / "LICENSE")
    shutil.copy2(REPO_ROOT / "goalloop" / "README.md", staging_dir / "README.md")
    (staging_dir / "pyproject.toml").write_text(
        staged_pyproject_text(version=version, classifiers=classifiers),
        encoding="utf-8",
    )
    return {"staging_dir": str(staging_dir), "version": version}


def build_staged_dist(staging_dir: Path, output_dir: Path) -> list[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--no-isolation",
            "--outdir",
            str(output_dir),
        ],
        cwd=staging_dir,
        check=True,
        timeout=BUILD_TIMEOUT_SEC,
    )
    version = cast(str, load_root_project_table()["version"])
    artifacts = sorted(
        str(path)
        for path in output_dir.iterdir()
        if path.name.startswith(f"goalloop-{version}")
    )
    if len(artifacts) < 2:
        raise SystemExit(
            f"expected a goalloop-{version} wheel and sdist in {output_dir}; "
            f"found {artifacts}"
        )
    return artifacts


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=DEFAULT_STAGING_DIR,
        help="Directory to stage the standalone dist tree into.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to place built artifacts in.",
    )
    parser.add_argument(
        "--stage-only",
        action="store_true",
        help="Stage the dist tree without building (no network, no build).",
    )
    args = parser.parse_args(argv)

    summary = stage_goalloop_dist(args.staging_dir)
    if not args.stage_only:
        summary["artifacts"] = build_staged_dist(args.staging_dir, args.outdir)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
