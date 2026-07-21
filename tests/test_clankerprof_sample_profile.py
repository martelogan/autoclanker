"""The clankerprof 60-second quickstart stays runnable and truthful.

`clankerprof/README.md` opens with a quickstart that runs three commands
against the shipped deterministic sample pair in
`examples/clankerprof/profiles/`. These tests execute exactly those commands
and pin the documented expectations, so the quickstart can never rot into
prose that a fresh checkout fails to reproduce. (Byte-level pinning of the
shipped binaries themselves lives in
tests/test_clankerprof.py::test_clankerprof_example_profiles_decode_and_compare.)
"""

from __future__ import annotations

import json

from pathlib import Path
from typing import Any, cast

import pytest

from clankerprof.cli import main as clankerprof_main
from tests.compliance import covers

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "examples" / "clankerprof" / "profiles" / "before.pb.gz"
SLICES_CONFIG = ROOT / "examples" / "clankerprof" / "profiles" / "slices.yml"


def _run_json(capsys: pytest.CaptureFixture[str], argv: list[str]) -> dict[str, Any]:
    assert clankerprof_main(argv) == 0
    return cast("dict[str, Any]", json.loads(capsys.readouterr().out))


@covers("M9-005")
def test_quickstart_slices_command_matches_the_documented_split(
    capsys: pytest.CaptureFixture[str],
) -> None:
    payload = _run_json(
        capsys,
        ["slices", "--profile", str(PROFILE), "--slices", str(SLICES_CONFIG)],
    )
    assert payload["summary"]["total_time_ns"] == 10_000_000_000
    rows = {
        cast(str, row["name"]): row
        for row in cast("list[dict[str, Any]]", payload["slices"])
    }
    assert set(rows) == {"app", "default"}
    for row in rows.values():
        assert row["pct"] == 50.0
        assert row["time_ns"] == 5_000_000_000


@covers("M9-005")
def test_quickstart_targets_command_finds_the_documented_parent(
    capsys: pytest.CaptureFixture[str],
) -> None:
    payload = _run_json(
        capsys,
        ["targets", "--profile", str(PROFILE), "--target", "app_parse"],
    )
    parent = cast("dict[str, Any]", payload["parents"])["app_parse"]
    assert parent["total_time_ns"] == 5_000_000_000
    categories = cast("list[dict[str, Any]]", parent["categories"])
    assert [category["name"] for category in categories] == ["Other"]
    assert categories[0]["pct"] == 100.0


@covers("M9-005")
def test_quickstart_facts_export_then_replay_is_identical(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    facts_path = tmp_path / "sample-facts.json"
    receipt = _run_json(
        capsys,
        ["facts", "--profile", str(PROFILE), "--output", str(facts_path)],
    )
    assert receipt["schema_version"] == "clankerprof.sample_facts.v2"
    assert receipt["summary"]["total_primary_value"] == 10_000_000_000

    from_profile = _run_json(
        capsys,
        ["slices", "--profile", str(PROFILE), "--slices", str(SLICES_CONFIG)],
    )
    from_facts = _run_json(
        capsys,
        ["slices", "--facts", str(facts_path), "--slices", str(SLICES_CONFIG)],
    )
    assert from_facts == from_profile


@covers("M9-005")
def test_quickstart_section_documents_the_shipped_profile_paths() -> None:
    readme = (ROOT / "clankerprof" / "README.md").read_text(encoding="utf-8")
    assert "## 60-Second Quickstart" in readme
    for token in (
        "examples/clankerprof/profiles/before.pb.gz",
        "examples/clankerprof/profiles/slices.yml",
        "--target app_parse",
        "clankerprof.sample_facts.v2",
        "examples/clankerprof/profiles/README.md",
    ):
        assert token in readme
    assert PROFILE.is_file()
    assert SLICES_CONFIG.is_file()
