"""The shipped harness recipes are real glue, not documentation props.

``examples/goalloop/`` ships a Claude Code stop-hook script and a Codex
driver script whose contract halves are ``goalloop goal`` (the exit oracle)
and ``goalloop handoff`` (the iteration prompt). These tests run the actual
shipped scripts against a real scaffolded loop in ``tmp_path``, with
``GOALLOOP_BIN`` pointed at this interpreter's goalloop, so the recipes
cannot rot silently while the docs keep advertising them.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys

from pathlib import Path
from typing import Any

from goalloop.cli import main as goalloop_main
from goalloop.model import HANDOFF_PROTOCOL, TRACKER_FILENAME
from tests.compliance import covers

ROOT = Path(__file__).resolve().parents[1]
RECIPES_DIR = ROOT / "examples" / "goalloop"
STOP_HOOK = RECIPES_DIR / "claude-code" / "goalloop-stop-hook.sh"
SETTINGS_SNIPPET = RECIPES_DIR / "claude-code" / "settings.snippet.json"
CODEX_DRIVER = RECIPES_DIR / "codex" / "goalloop-codex-driver.sh"

COUNTER_FILENAME = ".goalloop-hook-iterations"

# Bounded per the robustness playbook: the scripts only shell out to this
# repo's goalloop plus coreutils, so a minute is generous headroom.
_SCRIPT_TIMEOUT_SEC = 60

_TRACKER_HEADER = (
    "# recipe-demo — requirements tracker\n\n"
    "## Wave A — recipes\n\n"
    "| ID | Requirement | Verify | Status | Notes |\n"
    "| --- | --- | --- | --- | --- |\n"
)


def _init_loop(loop_root: Path) -> None:
    assert (
        goalloop_main(
            [
                "init",
                "--name",
                "recipe-demo",
                "--gate",
                "true",
                "--root",
                str(loop_root),
            ]
        )
        == 0
    )


def _write_tracker(loop_root: Path, row: str) -> None:
    (loop_root / TRACKER_FILENAME).write_text(
        _TRACKER_HEADER + row + "\n", encoding="utf-8"
    )


def _write_goalloop_shim(tmp_path: Path) -> Path:
    """A GOALLOOP_BIN shim that runs this interpreter's goalloop CLI."""
    runner = "import sys; from goalloop.cli import main; sys.exit(main(sys.argv[1:]))"
    shim = tmp_path / "goalloop-shim"
    shim.write_text(
        "#!/usr/bin/env bash\n"
        f'exec {shlex.quote(sys.executable)} -c {shlex.quote(runner)} "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)
    return shim


def _run_script(
    script: Path,
    *,
    stdin_text: str,
    env_overrides: dict[str, str],
    cwd: Path,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env.update(env_overrides)
    return subprocess.run(
        ["bash", str(script)],
        input=stdin_text,
        capture_output=True,
        text=True,
        env=env,
        cwd=cwd,
        timeout=_SCRIPT_TIMEOUT_SEC,
        check=False,
    )


@covers("M10-003")
def test_recipe_scripts_pass_bash_syntax_check() -> None:
    for script in (STOP_HOOK, CODEX_DRIVER):
        completed = subprocess.run(
            ["bash", "-n", str(script)],
            capture_output=True,
            text=True,
            timeout=_SCRIPT_TIMEOUT_SEC,
            check=False,
        )
        assert completed.returncode == 0, f"{script.name}: {completed.stderr}"


@covers("M10-003")
def test_settings_snippet_is_valid_json_referencing_the_shipped_hook() -> None:
    snippet: Any = json.loads(SETTINGS_SNIPPET.read_text(encoding="utf-8"))
    hook = snippet["hooks"]["Stop"][0]["hooks"][0]
    assert hook["type"] == "command"
    command = hook["command"]
    assert isinstance(command, str)
    tokens = shlex.split(command)
    assert tokens[0] == "bash"
    referenced = ROOT / tokens[1]
    assert referenced == STOP_HOOK
    assert referenced.is_file()


@covers("M10-003")
def test_stop_hook_blocks_with_the_handoff_prompt_until_goal_met(
    tmp_path: Path,
) -> None:
    loop_root = tmp_path / "loop"
    loop_root.mkdir()
    _init_loop(loop_root)
    _write_tracker(loop_root, "| A-01 | ship the recipe | pytest | todo | |")
    shim = _write_goalloop_shim(tmp_path)
    env = {"GOALLOOP_ROOT": str(loop_root), "GOALLOOP_BIN": str(shim)}

    blocked = _run_script(STOP_HOOK, stdin_text="{}", env_overrides=env, cwd=tmp_path)
    assert blocked.returncode == 0, blocked.stderr
    payload: Any = json.loads(blocked.stdout)
    assert payload["decision"] == "block"
    reason = payload["reason"]
    assert isinstance(reason, str)
    assert HANDOFF_PROTOCOL.splitlines()[0] in reason
    assert "A-01" in reason
    counter = loop_root / COUNTER_FILENAME
    assert counter.read_text(encoding="utf-8").strip() == "1"

    # Goal met -> the hook allows the stop (no block JSON) and resets the
    # counter. stdin carries stop_hook_active to pin the documented posture:
    # the flag never terminates the loop early — the oracle and the cap do.
    _write_tracker(loop_root, "| A-01 | ship the recipe | pytest | done | |")
    met = _run_script(
        STOP_HOOK,
        stdin_text='{"stop_hook_active": true}',
        env_overrides=env,
        cwd=tmp_path,
    )
    assert met.returncode == 0, met.stderr
    assert met.stdout.strip() == ""
    assert not counter.exists()


@covers("M10-003")
def test_stop_hook_iteration_cap_allows_stop_with_escalation(tmp_path: Path) -> None:
    loop_root = tmp_path / "loop"
    loop_root.mkdir()
    _init_loop(loop_root)
    _write_tracker(loop_root, "| A-01 | ship the recipe | pytest | todo | |")
    shim = _write_goalloop_shim(tmp_path)
    (loop_root / COUNTER_FILENAME).write_text("2\n", encoding="utf-8")

    capped = _run_script(
        STOP_HOOK,
        stdin_text="{}",
        env_overrides={
            "GOALLOOP_ROOT": str(loop_root),
            "GOALLOOP_BIN": str(shim),
            "GOALLOOP_MAX_ITERATIONS": "2",
        },
        cwd=tmp_path,
    )
    assert capped.returncode == 0, capped.stderr
    assert capped.stdout.strip() == ""
    assert "iteration cap" in capped.stderr
    assert "escalate" in capped.stderr


@covers("M10-003")
def test_stop_hook_fails_closed_when_counter_root_unwritable_r6_04(
    tmp_path: Path,
) -> None:
    """R6-04: an unwritable loop root used to reset the counter to 1 on every
    invocation and emit decision:block forever; the cap must instead fail
    closed — allow the stop with an explanatory stderr message."""
    loop_root = tmp_path / "loop"
    loop_root.mkdir()
    _init_loop(loop_root)
    _write_tracker(loop_root, "| A-01 | ship the recipe | pytest | todo | |")
    shim = _write_goalloop_shim(tmp_path)
    env = {
        "GOALLOOP_ROOT": str(loop_root),
        "GOALLOOP_BIN": str(shim),
        "GOALLOOP_MAX_ITERATIONS": "1",
    }
    loop_root.chmod(0o555)
    try:
        # Repeated invocations prove the hook can no longer block forever:
        # every one allows the stop (exit 0, no block JSON on stdout).
        for _ in range(3):
            completed = _run_script(
                STOP_HOOK, stdin_text="{}", env_overrides=env, cwd=tmp_path
            )
            assert completed.returncode == 0, completed.stderr
            assert completed.stdout.strip() == ""
            assert "cannot persist iteration counter" in completed.stderr
            assert "fail closed" in completed.stderr
            assert "goalloop status" in completed.stderr
    finally:
        loop_root.chmod(0o755)
    assert not (loop_root / COUNTER_FILENAME).exists()


@covers("M10-003")
def test_stop_hook_fails_closed_on_nonexistent_root_r6_04(tmp_path: Path) -> None:
    """R6-04: a mistyped GOALLOOP_ROOT (directory does not exist) must allow
    the stop with the same fail-closed message, not block on a cap the hook
    cannot enforce."""
    shim = _write_goalloop_shim(tmp_path)
    completed = _run_script(
        STOP_HOOK,
        stdin_text="{}",
        env_overrides={
            "GOALLOOP_ROOT": str(tmp_path / "no-such-loop-root"),
            "GOALLOOP_BIN": str(shim),
            "GOALLOOP_MAX_ITERATIONS": "1",
        },
        cwd=tmp_path,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == ""
    assert "cannot persist iteration counter" in completed.stderr
    assert "fail closed" in completed.stderr


@covers("M10-003")
def test_stop_hook_fails_closed_on_unreadable_counter_r6_04(tmp_path: Path) -> None:
    """R6-04: an existing-but-unreadable counter used to be silently coerced
    to zero (unbounding the cap); it must fail closed like a failed write."""
    loop_root = tmp_path / "loop"
    loop_root.mkdir()
    _init_loop(loop_root)
    _write_tracker(loop_root, "| A-01 | ship the recipe | pytest | todo | |")
    shim = _write_goalloop_shim(tmp_path)
    counter = loop_root / COUNTER_FILENAME
    counter.write_text("1\n", encoding="utf-8")
    counter.chmod(0o000)
    try:
        completed = _run_script(
            STOP_HOOK,
            stdin_text="{}",
            env_overrides={"GOALLOOP_ROOT": str(loop_root), "GOALLOOP_BIN": str(shim)},
            cwd=tmp_path,
        )
    finally:
        counter.chmod(0o644)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == ""
    assert "cannot read iteration counter" in completed.stderr
    assert "fail closed" in completed.stderr
    assert counter.read_text(encoding="utf-8") == "1\n"


@covers("M10-003")
def test_stop_hook_fails_closed_on_malformed_max_iterations_r7_05(
    tmp_path: Path,
) -> None:
    """R7-05: a malformed GOALLOOP_MAX_ITERATIONS used to blow up the numeric
    comparison (`[: typo: integer expression expected`) and fall through to
    decision:block with the runaway cap silently disabled — the loop became
    unbounded. It must instead fail closed like R6-04: allow the stop (exit
    0, no block JSON) with a stderr message naming the bad value, leaving
    the counter untouched so a corrected cap resumes from the true count."""
    loop_root = tmp_path / "loop"
    loop_root.mkdir()
    _init_loop(loop_root)
    _write_tracker(loop_root, "| A-01 | ship the recipe | pytest | todo | |")
    shim = _write_goalloop_shim(tmp_path)
    counter = loop_root / COUNTER_FILENAME
    counter.write_text("5\n", encoding="utf-8")
    for bad_cap in ("typo", "", "-3", "0", "2.5"):
        completed = _run_script(
            STOP_HOOK,
            stdin_text="{}",
            env_overrides={
                "GOALLOOP_ROOT": str(loop_root),
                "GOALLOOP_BIN": str(shim),
                "GOALLOOP_MAX_ITERATIONS": bad_cap,
            },
            cwd=tmp_path,
        )
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.strip() == ""
        assert (
            f"GOALLOOP_MAX_ITERATIONS={bad_cap} is not a positive integer"
            in completed.stderr
        )
        assert "fail closed" in completed.stderr
        assert "goalloop status" in completed.stderr
        assert counter.read_text(encoding="utf-8") == "5\n"


@covers("M10-003")
def test_stop_hook_fails_closed_on_out_of_range_max_iterations_r8_06(
    tmp_path: Path,
) -> None:
    """R8-06: a digit-only GOALLOOP_MAX_ITERATIONS beyond the shell's signed
    64-bit integer range (e.g. a 36-digit value, or int64-max + 1) passed the
    R7-05 lexical all-digits check but then made every `[ ... -eq/-gt ... ]`
    comparison error (`integer expression expected`) and fall through to
    decision:block with the runaway cap silently disabled — the loop became
    unbounded, blocking forever. Such values must fail closed exactly like the
    other malformed caps: allow the stop (exit 0, no block JSON) with a stderr
    message naming the bad value, counter untouched. The exact int64 max stays
    valid so the bound-check is a ceiling, not an off-by-one."""
    loop_root = tmp_path / "loop"
    loop_root.mkdir()
    _init_loop(loop_root)
    _write_tracker(loop_root, "| A-01 | ship the recipe | pytest | todo | |")
    shim = _write_goalloop_shim(tmp_path)
    counter = loop_root / COUNTER_FILENAME
    counter.write_text("5\n", encoding="utf-8")
    # Digit-only but out of range: a 36-digit value, int64-max + 1, and a
    # 20-zero string (numerically 0 but arithmetic-overflowing) all fail closed.
    for bad_cap in (
        "999999999999999999999999999999999999",
        "9223372036854775808",
        "00000000000000000000",
    ):
        completed = _run_script(
            STOP_HOOK,
            stdin_text="{}",
            env_overrides={
                "GOALLOOP_ROOT": str(loop_root),
                "GOALLOOP_BIN": str(shim),
                "GOALLOOP_MAX_ITERATIONS": bad_cap,
            },
            cwd=tmp_path,
        )
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.strip() == ""
        assert (
            f"GOALLOOP_MAX_ITERATIONS={bad_cap} is not a positive integer"
            in completed.stderr
        )
        assert "fail closed" in completed.stderr
        assert "goalloop status" in completed.stderr
        assert counter.read_text(encoding="utf-8") == "5\n"

    # The exact signed 64-bit maximum is in range: the cap is enforced normally,
    # so the hook blocks (goal not met) and advances the counter past 5.
    in_range = _run_script(
        STOP_HOOK,
        stdin_text="{}",
        env_overrides={
            "GOALLOOP_ROOT": str(loop_root),
            "GOALLOOP_BIN": str(shim),
            "GOALLOOP_MAX_ITERATIONS": "9223372036854775807",
        },
        cwd=tmp_path,
    )
    assert in_range.returncode == 0, in_range.stderr
    payload: Any = json.loads(in_range.stdout)
    assert payload["decision"] == "block"
    assert counter.read_text(encoding="utf-8").strip() == "6"


@covers("M10-003")
def test_codex_driver_exits_zero_without_codex_when_goal_already_met(
    tmp_path: Path,
) -> None:
    loop_root = tmp_path / "loop"
    loop_root.mkdir()
    _init_loop(loop_root)
    _write_tracker(loop_root, "| A-01 | ship the recipe | pytest | done | |")
    shim = _write_goalloop_shim(tmp_path)
    marker = tmp_path / "codex-invoked"
    codex_stub = tmp_path / "codex-stub"
    codex_stub.write_text(
        f"#!/usr/bin/env bash\ntouch {shlex.quote(str(marker))}\n",
        encoding="utf-8",
    )
    codex_stub.chmod(0o755)

    completed = _run_script(
        CODEX_DRIVER,
        stdin_text="",
        env_overrides={
            "GOALLOOP_ROOT": str(loop_root),
            "GOALLOOP_BIN": str(shim),
            "CODEX_BIN": str(codex_stub),
            "GOALLOOP_MAX_ROUNDS": "3",
        },
        cwd=tmp_path,
    )
    assert completed.returncode == 0, completed.stderr
    assert "goal met" in completed.stderr
    assert not marker.exists()


@covers("M10-003")
def test_codex_driver_seeds_rounds_from_handoff_and_propagates_goal_exit(
    tmp_path: Path,
) -> None:
    loop_root = tmp_path / "loop"
    loop_root.mkdir()
    _init_loop(loop_root)
    _write_tracker(loop_root, "| A-01 | ship the recipe | pytest | todo | |")
    shim = _write_goalloop_shim(tmp_path)
    recorded = tmp_path / "codex-args.txt"
    codex_stub = tmp_path / "codex-stub"
    codex_stub.write_text(
        f"#!/usr/bin/env bash\nprintf '%s\\n' \"$@\" > {shlex.quote(str(recorded))}\n",
        encoding="utf-8",
    )
    codex_stub.chmod(0o755)

    completed = _run_script(
        CODEX_DRIVER,
        stdin_text="",
        env_overrides={
            "GOALLOOP_ROOT": str(loop_root),
            "GOALLOOP_BIN": str(shim),
            "CODEX_BIN": str(codex_stub),
            "GOALLOOP_MAX_ROUNDS": "1",
        },
        cwd=tmp_path,
    )
    # The row is still pending, so the final `goalloop goal` check is a
    # structural block: exit 3 propagates as the driver's exit code.
    assert completed.returncode == 3, completed.stderr
    verdict: Any = json.loads(completed.stdout)
    assert verdict["reason"] == "requirements pending"
    args = recorded.read_text(encoding="utf-8")
    assert args.startswith("exec\n--sandbox\nworkspace-write\n")
    assert HANDOFF_PROTOCOL.splitlines()[0] in args
    assert "A-01" in args
