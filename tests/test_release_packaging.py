"""Staged-manifest contract for the standalone ``goalloop`` distribution.

`scripts/release/build_goalloop_dist.py` builds release artifacts from a
staging tree so the published wheel differs from the dev umbrella layout.
These tests run the staging step only — no network, no build — and pin the
staged manifest: file set, lockstep version, and the PyYAML-only dependency
list. The upload procedure itself is a documented manual checklist in
`docs/RELEASING.md`; nothing in the test suite uploads anything.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import tomllib

from pathlib import Path
from typing import cast

from tests.compliance import covers

ROOT = Path(__file__).resolve().parents[1]
BUILD_SCRIPT = ROOT / "scripts" / "release" / "build_goalloop_dist.py"

# Modules the goalloop package may import from outside itself: the standard
# library plus exactly one third-party distribution (PyYAML).
_ALLOWED_THIRD_PARTY_TOP_LEVEL = frozenset({"yaml"})


def _stage(tmp_path: Path) -> Path:
    staging_dir = tmp_path / "staging"
    subprocess.run(
        [
            sys.executable,
            str(BUILD_SCRIPT),
            "--stage-only",
            "--staging-dir",
            str(staging_dir),
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    return staging_dir


@covers("M10-009")
def test_goalloop_dist_staging_manifest(tmp_path: Path) -> None:
    staging_dir = _stage(tmp_path)

    # The staged tree carries the package sources, py.typed marker, license,
    # and the standalone README — and nothing from the sibling packages.
    staged_modules = sorted(
        path.name for path in (staging_dir / "goalloop").glob("*.py")
    )
    repo_modules = sorted(path.name for path in (ROOT / "goalloop").glob("*.py"))
    assert staged_modules == repo_modules
    assert staged_modules  # non-empty by construction
    assert (staging_dir / "goalloop" / "py.typed").is_file()
    assert (staging_dir / "LICENSE").is_file()
    assert (staging_dir / "README.md").is_file()
    assert not (staging_dir / "goalloop" / "__pycache__").exists()
    staged_top_level = sorted(path.name for path in staging_dir.iterdir())
    assert staged_top_level == ["LICENSE", "README.md", "goalloop", "pyproject.toml"]

    with (ROOT / "pyproject.toml").open("rb") as handle:
        root_project = cast(dict[str, object], tomllib.load(handle)["project"])
    with (staging_dir / "pyproject.toml").open("rb") as handle:
        staged_project = cast(dict[str, object], tomllib.load(handle)["project"])

    # Lockstep version policy: the staged dist reads the root version.
    assert staged_project["name"] == "goalloop"
    assert staged_project["version"] == root_project["version"]
    assert staged_project["requires-python"] == ">=3.11"

    # The wedge promise: PyYAML is the only third-party dependency.
    assert staged_project["dependencies"] == ["PyYAML>=6.0.2"]

    scripts = cast(dict[str, str], staged_project["scripts"])
    assert scripts == {"goalloop": "goalloop.cli:main"}

    assert staged_project["classifiers"] == root_project["classifiers"]
    assert "Development Status :: 3 - Alpha" in cast(
        list[str], staged_project["classifiers"]
    )


@covers("M10-009")
def test_goalloop_package_imports_only_stdlib_and_pyyaml() -> None:
    """The PyYAML-only dependency claim is verified against the code itself:
    goalloop never imports autoclanker (or any sibling), and its only
    third-party top-level import is ``yaml``."""

    stdlib = sys.stdlib_module_names
    offending: list[str] = []
    for path in sorted((ROOT / "goalloop").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                assert node.module is not None
                names = [node.module]
            for name in names:
                top_level = name.split(".")[0]
                if top_level == "goalloop" or top_level in stdlib:
                    continue
                if top_level not in _ALLOWED_THIRD_PARTY_TOP_LEVEL:
                    offending.append(f"{path.name}: import {name}")
    assert offending == []
