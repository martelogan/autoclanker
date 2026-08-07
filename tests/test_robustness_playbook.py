"""Institutional teeth for the robustness playbook (the M11 matrix family).

SPEC.md section 7 makes eleven invariants normative for every shipped package.
This module is the enforcement point for invariants 1-7 (the eighth, M11-008
safe artifact identifiers; the ninth, M11-009 one state per gene; the tenth,
M11-010 era-gated observation appends; and the eleventh, M11-011 atomic
manifest-mutating installs, are enforced by the session-CLI, eval-contract,
encoder, and adapter test modules that drive the sanitization,
genotype-boundary, and observation/manifest concurrency paths directly):

- M11-001/M11-002/M11-007 are structural AST checks over the shipped source
  trees, so a FUTURE subsystem that copies the old unbounded/non-atomic/
  unjustified-shell patterns fails ``./bin/dev check`` on its first commit.
- M11-003..M11-006 are thin end-to-end behavioral re-assertions, deliberately
  self-contained (no imports from other test modules) so refactors elsewhere
  can never orphan the matrix coverage.

``tests/robustness_baseline.json`` is the ratchet's paper trail: the
``missing_timeout`` list is fully shrunk (empty) and must stay that way, the
``shell_true`` allowlist records every permitted ``shell=True`` call site
with a written justification, and the ``direct_run`` allowlist records every
``subprocess.run``-family site that kills only its direct child on expiry
(instead of routing through a group-killing bounded runner) with a written
justification. All of them may only shrink.
"""

from __future__ import annotations

import ast
import json

from pathlib import Path
from typing import Any, cast

import pytest

from autoclanker.bayes_layer import EraState, build_fixture_registry
from autoclanker.bayes_layer.adapters import load_adapter
from autoclanker.bayes_layer.feature_encoder import (
    aggregate_eval_results,
    objective_eligible,
)
from autoclanker.bayes_layer.session_store import FilesystemSessionStore
from autoclanker.bayes_layer.surrogate_feasibility import fit_feasibility_surrogate
from autoclanker.bayes_layer.surrogate_objective import fit_objective_surrogate
from autoclanker.bayes_layer.types import (
    CompiledPriorBundle,
    EvalStatus,
    GeneStateRef,
    JsonValue,
    SessionManifest,
    ValidAdapterConfig,
    ValidEvalResult,
)
from autoclanker.cli import main
from goalloop.cli import main as goalloop_main
from goalloop.model import (
    AUDIT_FILENAME,
    HISTORY_FILENAME,
    TRACKER_FILENAME,
    LoopPaths,
    load_audit_rounds,
    load_requirements,
)
from tests.compliance import covers

ROOT = Path(__file__).resolve().parents[1]

# Every shipped package tree is scanned, including the ones with no
# subprocess use today, so future use is bound from its first commit.
_SHIPPED_PACKAGES = ("autoclanker", "bigbets", "clankerprof", "goalloop")

_SUBPROCESS_CALLABLES = frozenset(
    {"run", "Popen", "check_output", "check_call", "call"}
)

# Deliberately empty and intended to stay that way: an unbounded subprocess is
# fixed at the call site (bounded timeout + explicit expiry handling), never
# exempted here.
_SUBPROCESS_TIMEOUT_ALLOWLIST: frozenset[str] = frozenset()


def _shipped_python_files() -> list[Path]:
    files: list[Path] = []
    for package in _SHIPPED_PACKAGES:
        files.extend(sorted((ROOT / package).rglob("*.py")))
    assert files
    return files


def _subprocess_name_bindings(tree: ast.Module) -> tuple[set[str], dict[str, str]]:
    """(module aliases, from-imported alias -> callable name) for subprocess."""

    module_aliases: set[str] = set()
    direct_names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "subprocess":
                    module_aliases.add(alias.asname or "subprocess")
        elif isinstance(node, ast.ImportFrom) and node.module == "subprocess":
            for alias in node.names:
                if alias.name in _SUBPROCESS_CALLABLES:
                    direct_names[alias.asname or alias.name] = alias.name
    return module_aliases, direct_names


def _subprocess_api_name(
    node: ast.Call, module_aliases: set[str], direct_names: dict[str, str]
) -> str | None:
    """The subprocess callable this call invokes (``run``, ``Popen``, ...)."""

    func = node.func
    if (
        isinstance(func, ast.Attribute)
        and func.attr in _SUBPROCESS_CALLABLES
        and isinstance(func.value, ast.Name)
        and func.value.id in module_aliases
    ):
        return func.attr
    if isinstance(func, ast.Name) and func.id in direct_names:
        return direct_names[func.id]
    return None


def _is_subprocess_call(
    node: ast.Call, module_aliases: set[str], direct_names: dict[str, str]
) -> bool:
    return _subprocess_api_name(node, module_aliases, direct_names) is not None


def _timeout_keyword(node: ast.Call) -> ast.keyword | None:
    return next(
        (keyword for keyword in node.keywords if keyword.arg == "timeout"),
        None,
    )


class _ScopedPopenAuditor(ast.NodeVisitor):
    """Collects ``Popen`` call sites left unbounded by their own function.

    ``Popen`` cannot carry ``timeout=`` itself; the only compliant shape is a
    ``.communicate(timeout=...)`` (non-None) in the SAME enclosing function —
    the pattern the shared gate runner (goalloop/proc.py) uses so a timed-out
    gate's whole process group can be killed. A communicate elsewhere never
    launders an unrelated ``Popen``."""

    def __init__(self, module_aliases: set[str], direct_names: dict[str, str]) -> None:
        self._module_aliases = module_aliases
        self._direct_names = direct_names
        self._popen_linenos: list[list[int]] = [[]]
        self._bounded: list[bool] = [False]
        self.unbounded_popen_linenos: list[int] = []

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._popen_linenos.append([])
        self._bounded.append(False)
        self.generic_visit(node)
        self._pop_scope()

    def _pop_scope(self) -> None:
        linenos = self._popen_linenos.pop()
        if not self._bounded.pop():
            self.unbounded_popen_linenos.extend(linenos)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_Call(self, node: ast.Call) -> None:
        api = _subprocess_api_name(node, self._module_aliases, self._direct_names)
        if api == "Popen":
            self._popen_linenos[-1].append(node.lineno)
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "communicate":
            timeout = _timeout_keyword(node)
            if timeout is not None and not (
                isinstance(timeout.value, ast.Constant) and timeout.value.value is None
            ):
                self._bounded[-1] = True
        self.generic_visit(node)

    def finish(self) -> list[int]:
        self._pop_scope()
        return sorted(self.unbounded_popen_linenos)


def _subprocess_timeout_violations(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    module_aliases, direct_names = _subprocess_name_bindings(tree)

    violations: list[str] = []
    auditor = _ScopedPopenAuditor(module_aliases, direct_names)
    auditor.visit(tree)
    for lineno in auditor.finish():
        violations.append(
            f"{path.relative_to(ROOT)}:{lineno} Popen without a bounded "
            "communicate(timeout=...) in the same function"
        )
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        api = _subprocess_api_name(node, module_aliases, direct_names)
        if api is None or api == "Popen":
            continue
        location = f"{path.relative_to(ROOT)}:{node.lineno}"
        timeout = _timeout_keyword(node)
        if timeout is None:
            violations.append(f"{location} subprocess call without timeout=")
        elif isinstance(timeout.value, ast.Constant) and timeout.value.value is None:
            violations.append(f"{location} timeout=None is an unbounded hang")
    return violations


@covers("M11-001")
def test_all_subprocess_call_sites_declare_timeouts() -> None:
    """Every subprocess call in shipped packages carries a bounded timeout.

    ``run``/``check_*``/``call`` sites must pass a non-None ``timeout=``;
    a ``Popen`` site is bounded only through a non-None
    ``communicate(timeout=...)`` in the same enclosing function (the shared
    gate runner's shape, which exists so a timed-out gate's whole process
    group is killed). The allowlist is empty by design: the fix for a
    violation is a bounded timeout at the call site, mapping expiry to eval
    status ``timeout`` or goalloop's exit-124 convention — never an
    exemption here.
    """

    violations = [
        violation
        for path in _shipped_python_files()
        for violation in _subprocess_timeout_violations(path)
        if violation.split(" ")[0] not in _SUBPROCESS_TIMEOUT_ALLOWLIST
    ]
    assert violations == []


class _ScopedDirectRunCollector(ast.NodeVisitor):
    """Collects (enclosing function, lineno) for ``run``-family subprocess
    sites. On POSIX, CPython's ``run(timeout=...)`` kills only the DIRECT
    child on expiry — descendants the command spawned survive — so every
    such site must either route through a group-killing bounded runner
    (``goalloop/proc.py`` / ``autoclanker/bayes_layer/proc.py``, which are
    ``Popen`` shapes and invisible to this collector) or carry a recorded
    justification in the ``direct_run`` allowlist."""

    def __init__(self, module_aliases: set[str], direct_names: dict[str, str]) -> None:
        self._module_aliases = module_aliases
        self._direct_names = direct_names
        self._functions: list[str] = []
        self.sites: list[tuple[str, int]] = []

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._functions.append(node.name)
        self.generic_visit(node)
        self._functions.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_Call(self, node: ast.Call) -> None:
        api = _subprocess_api_name(node, self._module_aliases, self._direct_names)
        if api is not None and api != "Popen":
            enclosing = self._functions[-1] if self._functions else "<module>"
            self.sites.append((enclosing, node.lineno))
        self.generic_visit(node)


def _direct_run_subprocess_sites(path: Path) -> list[tuple[str, int]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    module_aliases, direct_names = _subprocess_name_bindings(tree)
    collector = _ScopedDirectRunCollector(module_aliases, direct_names)
    collector.visit(tree)
    return collector.sites


@covers("M11-001")
def test_direct_run_subprocess_sites_match_the_group_kill_ratchet() -> None:
    """Every ``run``/``check_*``/``call`` subprocess site in shipped package
    code appears in the ``direct_run`` allowlist of
    tests/robustness_baseline.json with a recorded justification, keyed by
    {repo-relative file, enclosing function}. These sites kill only their
    direct child on timeout expiry, so anything that may spawn its own
    children (adapter commands, upstream eval runs, charter gates) must
    route through the group-killing bounded runners instead —
    ``goalloop/proc.py`` for shell gates, ``autoclanker/bayes_layer/proc.py``
    for no-shell argv commands. Exact-match ratchet, same shape as
    ``shell_true``: an unlisted site fails, a stale or over-counted entry
    fails demanding the allowlist shrink."""

    baseline = cast(
        dict[str, Any],
        json.loads(_ROBUSTNESS_BASELINE_PATH.read_text(encoding="utf-8")),
    )

    expected: dict[tuple[str, str], int] = {}
    for raw_entry in cast(list[dict[str, Any]], baseline["direct_run"]):
        justification = raw_entry["justification"]
        assert isinstance(justification, str) and justification.strip(), (
            "every direct_run allowlist entry needs a written justification"
        )
        key = (cast(str, raw_entry["file"]), cast(str, raw_entry["function"]))
        assert key not in expected, f"duplicate direct_run entry for {key}"
        count = cast(int, raw_entry["count"])
        assert isinstance(count, int) and count >= 1
        expected[key] = count

    observed: dict[tuple[str, str], int] = {}
    for path in _shipped_python_files():
        relative = str(path.relative_to(ROOT))
        for function, _lineno in _direct_run_subprocess_sites(path):
            key = (relative, function)
            observed[key] = observed.get(key, 0) + 1

    problems: list[str] = []
    for key in sorted(set(observed) - set(expected)):
        problems.append(
            f"{key[0]}:{key[1]} calls subprocess.run/check_*/call directly, "
            "which kills only the direct child on timeout expiry; route it "
            "through the group-killing bounded runners (goalloop/proc.py or "
            "autoclanker/bayes_layer/proc.py), or add a justified entry to "
            "tests/robustness_baseline.json as a reviewed diff"
        )
    for key in sorted(expected):
        observed_count = observed.get(key, 0)
        expected_count = expected[key]
        if observed_count == 0:
            problems.append(
                f"{key[0]}:{key[1]} no longer calls subprocess.run directly; "
                "shrink the direct_run allowlist in tests/robustness_baseline.json"
            )
        elif observed_count != expected_count:
            problems.append(
                f"{key[0]}:{key[1]} has {observed_count} direct run-family "
                f"call(s) but the allowlist records {expected_count}; new "
                "sites need their own reviewed justification, vanished ones "
                "must shrink the allowlist"
            )
    assert problems == []


# --- M11-007: shell=True only behind the shrinking, justified allowlist ------

_ROBUSTNESS_BASELINE_PATH = Path(__file__).with_name("robustness_baseline.json")


class _ScopedSubprocessShellCollector(ast.NodeVisitor):
    """Collects (enclosing function, lineno) for shell-enabled subprocess
    calls. A call is shell-enabled when it passes ``shell=`` with anything
    other than the constants ``False``/``None`` — a dynamic expression counts,
    conservatively, so nobody can dodge the allowlist with ``shell=flag``."""

    def __init__(self, module_aliases: set[str], direct_names: dict[str, str]) -> None:
        self._module_aliases = module_aliases
        self._direct_names = direct_names
        self._functions: list[str] = []
        self.sites: list[tuple[str, int]] = []

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._functions.append(node.name)
        self.generic_visit(node)
        self._functions.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_Call(self, node: ast.Call) -> None:
        if _is_subprocess_call(node, self._module_aliases, self._direct_names):
            shell = next(
                (keyword for keyword in node.keywords if keyword.arg == "shell"),
                None,
            )
            shell_enabled = shell is not None and not (
                isinstance(shell.value, ast.Constant)
                and shell.value.value in (False, None)
            )
            if shell_enabled:
                enclosing = self._functions[-1] if self._functions else "<module>"
                self.sites.append((enclosing, node.lineno))
        self.generic_visit(node)


def _shell_enabled_subprocess_sites(path: Path) -> list[tuple[str, int]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    module_aliases, direct_names = _subprocess_name_bindings(tree)
    collector = _ScopedSubprocessShellCollector(module_aliases, direct_names)
    collector.visit(tree)
    return collector.sites


@covers("M11-007")
def test_shell_true_call_sites_match_the_shrinking_allowlist() -> None:
    """Every shell=True subprocess invocation in shipped package code appears
    in the ``shell_true`` allowlist of tests/robustness_baseline.json with a
    recorded justification, keyed by {repo-relative file, enclosing function}
    (function names, never line numbers — churn-proof). Exact-match ratchet:
    an unlisted call site fails (adding an entry is a visible, reviewed diff
    with a mandatory justification), and an entry with no matching call — or
    with fewer matching calls than its count — fails demanding the allowlist
    shrink. The ``missing_timeout`` baseline is fully shrunk and locked empty:
    M11-001's allowlist is deliberately empty, so a timeout-less site is fixed
    at the call site, never re-baselined here."""

    baseline = cast(
        dict[str, Any],
        json.loads(_ROBUSTNESS_BASELINE_PATH.read_text(encoding="utf-8")),
    )
    assert baseline["missing_timeout"] == []

    expected: dict[tuple[str, str], int] = {}
    for raw_entry in cast(list[dict[str, Any]], baseline["shell_true"]):
        justification = raw_entry["justification"]
        assert isinstance(justification, str) and justification.strip(), (
            "every shell_true allowlist entry needs a written justification"
        )
        key = (cast(str, raw_entry["file"]), cast(str, raw_entry["function"]))
        assert key not in expected, f"duplicate shell_true entry for {key}"
        count = cast(int, raw_entry["count"])
        assert isinstance(count, int) and count >= 1
        expected[key] = count

    observed: dict[tuple[str, str], int] = {}
    for path in _shipped_python_files():
        relative = str(path.relative_to(ROOT))
        for function, _lineno in _shell_enabled_subprocess_sites(path):
            key = (relative, function)
            observed[key] = observed.get(key, 0) + 1

    problems: list[str] = []
    for key in sorted(set(observed) - set(expected)):
        problems.append(
            f"{key[0]}:{key[1]} uses shell=True without an allowlist entry; "
            "prefer a non-shell argv invocation, or add a justified entry to "
            "tests/robustness_baseline.json as a reviewed diff"
        )
    for key in sorted(expected):
        observed_count = observed.get(key, 0)
        expected_count = expected[key]
        if observed_count == 0:
            problems.append(
                f"{key[0]}:{key[1]} no longer uses shell=True; shrink the "
                "allowlist in tests/robustness_baseline.json"
            )
        elif observed_count < expected_count:
            problems.append(
                f"{key[0]}:{key[1]} has {observed_count} shell=True call(s) "
                f"but the allowlist records {expected_count}; shrink the "
                "allowlist count in tests/robustness_baseline.json"
            )
        elif observed_count > expected_count:
            problems.append(
                f"{key[0]}:{key[1]} has {observed_count} shell=True call(s) "
                f"but the allowlist permits {expected_count}; new shell=True "
                "sites need their own reviewed justification"
            )
    assert problems == []


# --- M11-002: state writes route through the atomic/locked primitives -------

# Raw write sites permitted per state-writer module, keyed by the enclosing
# function. goalloop's lock/append primitives and its lock-guarded audit
# ingest/countersign transactions are the only legitimate raw writers, and
# they may only append; everything else must call atomic_write_text /
# locked_append_line.
_STATE_WRITER_ALLOWED_SCOPES: dict[str, frozenset[str]] = {
    "autoclanker/bayes_layer/session_store.py": frozenset(),
    "autoclanker/bayes_layer/reporting.py": frozenset(),
    "goalloop/cli.py": frozenset({"run_audit_ingest", "run_audit_countersign"}),
    "goalloop/model.py": frozenset({"loop_lock", "append_history"}),
}
_REQUIRED_PRIMITIVE_CALLS: dict[str, frozenset[str]] = {
    "autoclanker/bayes_layer/session_store.py": frozenset(
        {"atomic_write_text", "locked_append_line"}
    ),
    "autoclanker/bayes_layer/reporting.py": frozenset({"atomic_write_text"}),
    "goalloop/cli.py": frozenset({"atomic_write_text", "loop_lock"}),
}
_WRITE_MODE_CHARS = frozenset("wax+")


def _mode_argument(node: ast.Call, *, position: int) -> ast.expr | None:
    for keyword in node.keywords:
        if keyword.arg == "mode":
            return keyword.value
    if len(node.args) > position:
        return node.args[position]
    return None


def _classify_write_call(node: ast.Call) -> tuple[str, str] | None:
    """(kind, mode) when the call opens a file for writing, else None."""

    func = node.func
    if isinstance(func, ast.Attribute) and func.attr in {
        "write_text",
        "write_bytes",
    }:
        return (func.attr, "")
    mode_expr: ast.expr | None
    if isinstance(func, ast.Name) and func.id == "open":
        mode_expr = _mode_argument(node, position=1)
    elif isinstance(func, ast.Attribute) and func.attr == "open":
        mode_expr = _mode_argument(node, position=0)
    else:
        return None
    if mode_expr is None:
        return None  # default mode "r": read-only
    if not (isinstance(mode_expr, ast.Constant) and isinstance(mode_expr.value, str)):
        return ("open", "<dynamic>")
    mode = mode_expr.value
    if _WRITE_MODE_CHARS.intersection(mode):
        return ("open", mode)
    return None


class _ScopedWriteSiteCollector(ast.NodeVisitor):
    """Collects (enclosing_scope, line, kind, mode) for raw write calls."""

    def __init__(self) -> None:
        self.scopes: list[str] = []
        self.sites: list[tuple[str, int, str, str]] = []

    def _visit_scope(self, name: str, node: ast.AST) -> None:
        self.scopes.append(name)
        self.generic_visit(node)
        self.scopes.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_scope(node.name, node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_scope(node.name, node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._visit_scope(node.name, node)

    def visit_Call(self, node: ast.Call) -> None:
        classified = _classify_write_call(node)
        if classified is not None:
            kind, mode = classified
            scope = self.scopes[-1] if self.scopes else "<module>"
            self.sites.append((scope, node.lineno, kind, mode))
        self.generic_visit(node)


def _called_function_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            names.add(node.func.id)
    return names


@covers("M11-002")
def test_state_writers_route_through_atomic_primitives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """State-writer modules have no ad hoc write sites, and the atomic
    primitive really is atomic under a simulated mid-rename crash."""

    problems: list[str] = []
    for relative, allowed_scopes in _STATE_WRITER_ALLOWED_SCOPES.items():
        tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
        collector = _ScopedWriteSiteCollector()
        collector.visit(tree)
        for scope, line, kind, mode in collector.sites:
            if scope not in allowed_scopes:
                problems.append(
                    f"{relative}:{line} raw {kind} write in {scope}; route it "
                    "through atomic_write_text / locked_append_line"
                )
            elif kind != "open" or mode != "a":
                problems.append(
                    f"{relative}:{line} {scope} may only append "
                    f"(saw {kind} mode {mode or '<none>'})"
                )
        required = _REQUIRED_PRIMITIVE_CALLS.get(relative, frozenset())
        missing = required - _called_function_names(tree)
        if missing:
            problems.append(
                f"{relative} no longer calls the shared primitives: {sorted(missing)}"
            )
    assert problems == []

    # Behavioral teeth: a crash during the rename leaves the previous state
    # byte-identical and still parseable.
    store = FilesystemSessionStore(root=tmp_path)
    manifest = SessionManifest(
        session_id="playbook_atomic",
        era_id="era_playbook_v1",
        adapter_kind="fixture",
        adapter_execution_mode="fixture",
        session_root=str(tmp_path),
        created_at="2026-07-17T00:00:00+00:00",
        preview_required=True,
    )
    store.write_manifest(manifest)
    manifest_path = tmp_path / "playbook_atomic" / "session_manifest.yaml"
    original_bytes = manifest_path.read_bytes()

    def _crash(src: object, dst: object) -> None:
        raise OSError("simulated crash during rename")

    monkeypatch.setattr("autoclanker.bayes_layer.atomic_io.os.replace", _crash)
    with pytest.raises(OSError, match="simulated crash"):
        store.write_manifest(
            SessionManifest(
                session_id="playbook_atomic",
                era_id="era_playbook_v2",
                adapter_kind="fixture",
                adapter_execution_mode="fixture",
                session_root=str(tmp_path),
                created_at="2026-07-17T00:00:00+00:00",
                preview_required=True,
            )
        )
    monkeypatch.undo()
    assert manifest_path.read_bytes() == original_bytes
    assert store.load_manifest("playbook_atomic").era_id == "era_playbook_v1"


# --- Shared CLI helpers (self-contained by design) ---------------------------


def _init_plain_session(
    session_root: Path,
    session_id: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        main(
            [
                "session",
                "init",
                "--session-id",
                session_id,
                "--era-id",
                "era_playbook_v1",
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    capsys.readouterr()


def _write_candidate(directory: Path, candidate_id: str) -> Path:
    candidate_path = directory / f"{candidate_id}.json"
    candidate_path.write_text(
        json.dumps(
            {
                "candidate_id": candidate_id,
                "genotype": [
                    {"gene_id": "parser.matcher", "state_id": "matcher_compiled"}
                ],
            }
        ),
        encoding="utf-8",
    )
    return candidate_path


def _run_eval(
    *,
    session_root: Path,
    session_id: str,
    candidate_path: Path,
    capsys: pytest.CaptureFixture[str],
    seed: int = 7,
    replication_index: int = 0,
) -> dict[str, Any]:
    assert (
        main(
            [
                "session",
                "run-eval",
                "--session-id",
                session_id,
                "--candidate-input",
                str(candidate_path),
                "--seed",
                str(seed),
                "--replication-index",
                str(replication_index),
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    return cast(dict[str, Any], json.loads(capsys.readouterr().out))


_LOOP_TRACKER_HEADER = (
    "# playbook — requirements tracker\n\n"
    "## Wave A — playbook\n\n"
    "| ID | Requirement | Verify | Status | Notes |\n"
    "| --- | --- | --- | --- | --- |\n"
)


def _init_audit_loop(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert (
        goalloop_main(
            [
                "init",
                "--name",
                "playbook",
                "--root",
                str(root),
                "--auditor",
                "codex exec",
                "--max-audit-rounds",
                "3",
            ]
        )
        == 0
    )
    (root / TRACKER_FILENAME).write_text(
        _LOOP_TRACKER_HEADER + "| A-01 | first | check | done | |\n",
        encoding="utf-8",
    )
    capsys.readouterr()


def _write_findings(directory: Path) -> Path:
    findings_path = directory / "findings.json"
    findings_path.write_text(
        json.dumps(
            [
                {
                    "title": "boundary bug",
                    "verdict": "confirmed",
                    "evidence": "pytest -k boundary",
                    "severity": "major",
                }
            ]
        ),
        encoding="utf-8",
    )
    return findings_path


def _history_events(root: Path) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], json.loads(line))
        for line in (root / HISTORY_FILENAME).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# --- M11-003: quarantine, never brick ---------------------------------------


@covers("M11-003")
def test_corrupt_observation_lines_quarantine_never_brick_the_session(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session_root = tmp_path / "sessions"
    session_id = "playbook_quarantine"
    _init_plain_session(session_root, session_id, capsys)
    candidate_path = _write_candidate(tmp_path, "cand_playbook")
    _run_eval(
        session_root=session_root,
        session_id=session_id,
        candidate_path=candidate_path,
        capsys=capsys,
    )
    observations_path = session_root / session_id / "observations.jsonl"
    with observations_path.open("a", encoding="utf-8") as handle:
        handle.write("{corrupt playbook line\n")

    assert (
        main(
            [
                "session",
                "status",
                "--session-id",
                session_id,
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    status_payload = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert status_payload["observation_count"] == 1
    assert status_payload["quarantined_observation_count"] == 1

    sidecar = session_root / session_id / "observations.quarantine.jsonl"
    assert sidecar.exists()
    sidecar_lines = sidecar.read_text(encoding="utf-8").splitlines()
    assert len(sidecar_lines) == 1
    record = cast(dict[str, Any], json.loads(sidecar_lines[0]))
    assert record["raw_line"] == "{corrupt playbook line"

    assert (
        main(
            [
                "session",
                "fit",
                "--session-id",
                session_id,
                "--session-root",
                str(session_root),
            ]
        )
        == 0
    )
    fit_payload = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert fit_payload["observation_count"] == 1


# --- M11-004: idempotent executions ------------------------------------------


@covers("M11-004")
def test_executions_are_idempotent_across_session_and_audit_ingest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Session side: a byte-identical re-run dedups on the content-derived
    # run_id instead of appending a duplicate observation.
    session_root = tmp_path / "sessions"
    session_id = "playbook_dedup"
    _init_plain_session(session_root, session_id, capsys)
    candidate_path = _write_candidate(tmp_path, "cand_dedup")
    first = _run_eval(
        session_root=session_root,
        session_id=session_id,
        candidate_path=candidate_path,
        capsys=capsys,
    )
    assert first["deduplicated"] is False
    run_id = first["run_id"]
    assert isinstance(run_id, str) and run_id.startswith("sha256:")
    second = _run_eval(
        session_root=session_root,
        session_id=session_id,
        candidate_path=candidate_path,
        capsys=capsys,
    )
    assert second["deduplicated"] is True
    assert second["run_id"] == run_id
    assert second["observation_count"] == 1
    observations_path = session_root / session_id / "observations.jsonl"
    assert len(observations_path.read_text(encoding="utf-8").splitlines()) == 1

    # goalloop side: re-ingesting the same findings file is a verified no-op
    # keyed on the findings digest — one round, one wave, one history event.
    loop_root = tmp_path / "loop"
    loop_root.mkdir()
    _init_audit_loop(loop_root, capsys)
    findings_path = _write_findings(tmp_path)
    assert (
        goalloop_main(["audit", "ingest", str(findings_path), "--root", str(loop_root)])
        == 0
    )
    first_ingest = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert "already_ingested" not in first_ingest
    assert (
        goalloop_main(["audit", "ingest", str(findings_path), "--root", str(loop_root)])
        == 0
    )
    second_ingest = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert second_ingest["already_ingested"] is True
    assert second_ingest["round"] == 1

    paths = LoopPaths(root=loop_root)
    rows = load_requirements(paths)
    assert [row.requirement_id for row in rows if row.wave == "R1"] == ["R1-01"]
    assert not [row for row in rows if row.wave == "R2"]
    assert [item.number for item in load_audit_rounds(paths)] == [1]
    events = _history_events(loop_root)
    assert sum(1 for event in events if event["event"] == "audit_ingest") == 1


# --- M11-005: honest provenance, objective-eligible aggregation --------------


def _empty_bundle(era_id: str) -> CompiledPriorBundle:
    return CompiledPriorBundle(
        era_id=era_id,
        main_effect_priors=(),
        pair_priors=(),
        feasibility_priors=(),
        vram_priors=(),
        hard_masks=(),
        preference_observations=(),
        candidate_generation_hints=(),
        linkage_hints=(),
        belief_previews=(),
    )


def _observation(
    *,
    candidate_id: str,
    patch_hash: str,
    status: EvalStatus,
    utility: float,
) -> ValidEvalResult:
    genotype = (GeneStateRef(gene_id="parser.matcher", state_id="matcher_compiled"),)
    return ValidEvalResult(
        era_id="era_playbook_agg",
        candidate_id=candidate_id,
        intended_genotype=genotype,
        realized_genotype=genotype,
        patch_hash=patch_hash,
        status=status,
        seed=0,
        runtime_sec=100.0,
        peak_vram_mb=1_000.0,
        raw_metrics={},
        delta_perf=utility,
        utility=utility,
        replication_index=0,
        metric_provenance="real",
    )


@covers("M11-005")
def test_observations_record_provenance_and_failed_rows_stay_out_of_objective(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Every observation appended through the CLI records metric_provenance.
    session_root = tmp_path / "sessions"
    session_id = "playbook_provenance"
    _init_plain_session(session_root, session_id, capsys)
    candidate_path = _write_candidate(tmp_path, "cand_provenance")
    _run_eval(
        session_root=session_root,
        session_id=session_id,
        candidate_path=candidate_path,
        capsys=capsys,
    )
    observations_path = session_root / session_id / "observations.jsonl"
    row = cast(
        dict[str, Any],
        json.loads(observations_path.read_text(encoding="utf-8").splitlines()[0]),
    )
    assert row["metric_provenance"] == "fixture"
    assert isinstance(row["run_id"], str) and row["run_id"].startswith("sha256:")

    # Isolation metadata is truthful: without an isolated workspace the
    # goalloop adapter records isolation_mode "none" instead of claiming one.
    loop_root = tmp_path / "loop"
    loop_root.mkdir()
    assert (
        goalloop_main(
            [
                "init",
                "--name",
                "playbook-adapter",
                "--root",
                str(loop_root),
                "--gate",
                "printf 'GOALLOOP_METRICS={\"delta_perf\": 0.25}\n'",
            ]
        )
        == 0
    )
    capsys.readouterr()
    genes: dict[str, JsonValue] = {
        "tuning.chunk": {
            "states": ["chunk_small", "chunk_large"],
            "default_state": "chunk_small",
        }
    }
    adapter = load_adapter(
        ValidAdapterConfig(
            kind="goalloop",
            mode="local_repo_path",
            session_root=".autoclanker",
            repo_path=str(loop_root),
            metadata={"genes": cast(JsonValue, genes)},
        )
    )
    result = adapter.evaluate_candidate(
        era_id="era_playbook_v1",
        candidate_id="cand_isolation",
        genotype=adapter.build_registry().default_genotype(),
        seed=1,
    )
    assert result.status == "valid"
    assert result.metric_provenance == "real"
    assert result.execution_metadata is not None
    assert result.execution_metadata.isolation_mode == "none"

    # Failed-gate rows are excluded from objective aggregation but remain
    # visible to feasibility: a crashed 10.0 must never outrank an honest 0.0.
    registry = build_fixture_registry()
    crashed = _observation(
        candidate_id="cand_crashed",
        patch_hash="sha256:playbook_crashed",
        status="runtime_fail",
        utility=10.0,
    )
    honest = _observation(
        candidate_id="cand_honest",
        patch_hash="sha256:playbook_honest",
        status="valid",
        utility=0.0,
    )
    assert objective_eligible(crashed) is False
    assert objective_eligible(honest) is True
    aggregates = {
        aggregate.patch_hash: aggregate
        for aggregate in aggregate_eval_results((crashed, honest), registry=registry)
    }
    assert aggregates["sha256:playbook_crashed"].objective_count == 0
    assert aggregates["sha256:playbook_crashed"].objective_excluded_count == 1
    assert aggregates["sha256:playbook_honest"].objective_count == 1

    era_state = EraState(era_id="era_playbook_agg", observation_count=2)
    objective = fit_objective_surrogate(
        (crashed, honest),
        registry=registry,
        compiled_priors=_empty_bundle("era_playbook_agg"),
        era_state=era_state,
    )
    assert objective.observation_count == 1
    feasibility = fit_feasibility_surrogate(
        (crashed, honest),
        registry=registry,
        compiled_priors=_empty_bundle("era_playbook_agg"),
        era_state=era_state,
    )
    assert feasibility.observation_count == 2


# --- M11-006: destructive operations are explicit and attributed -------------


@covers("M11-006")
def test_destructive_operations_require_flags_and_record_provenance(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Session re-init refuses to clobber without --force and leaves every
    # artifact byte-intact; --force archives evidence and records an
    # actor-attributed provenance event.
    session_root = tmp_path / "sessions"
    session_id = "playbook_destructive"
    _init_plain_session(session_root, session_id, capsys)
    candidate_path = _write_candidate(tmp_path, "cand_destructive")
    _run_eval(
        session_root=session_root,
        session_id=session_id,
        candidate_path=candidate_path,
        capsys=capsys,
    )
    session_path = session_root / session_id
    manifest_bytes = (session_path / "session_manifest.yaml").read_bytes()
    observation_bytes = (session_path / "observations.jsonl").read_bytes()

    assert (
        main(
            [
                "session",
                "init",
                "--session-id",
                session_id,
                "--era-id",
                "era_playbook_v2",
                "--session-root",
                str(session_root),
            ]
        )
        == 3
    )
    assert "--force" in capsys.readouterr().err
    assert (session_path / "session_manifest.yaml").read_bytes() == manifest_bytes
    assert (session_path / "observations.jsonl").read_bytes() == observation_bytes

    assert (
        main(
            [
                "session",
                "init",
                "--session-id",
                session_id,
                "--era-id",
                "era_playbook_v2",
                "--session-root",
                str(session_root),
                "--force",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert list(session_path.glob("observations.pre-reinit-*.jsonl"))
    events = [
        cast(dict[str, Any], json.loads(line))
        for line in (session_path / "contract_events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert events[-1]["event"] == "force_reinit"
    assert isinstance(events[-1]["at"], str) and events[-1]["at"]
    assert isinstance(events[-1]["actor"], str) and events[-1]["actor"]

    # relock-contract demands an explicit --reason (argparse exit 2).
    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "session",
                "relock-contract",
                "--session-id",
                session_id,
                "--session-root",
                str(session_root),
            ]
        )
    assert excinfo.value.code == 2

    # goalloop repair mutates nothing without --apply; with --apply the
    # rebuilt round's history event is timestamped and actor-attributed.
    monkeypatch.setenv("GOALLOOP_ACTOR", "playbook-probe")
    loop_root = tmp_path / "loop"
    loop_root.mkdir()
    _init_audit_loop(loop_root, capsys)
    findings_path = _write_findings(tmp_path)
    assert (
        goalloop_main(["audit", "ingest", str(findings_path), "--root", str(loop_root)])
        == 0
    )
    capsys.readouterr()
    # Simulate a crash that lost the audit log and its history event.
    (loop_root / AUDIT_FILENAME).unlink()
    history_path = loop_root / HISTORY_FILENAME
    history_path.write_text(
        "".join(
            line + "\n"
            for line in history_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
            and cast(dict[str, Any], json.loads(line))["event"] != "audit_ingest"
        ),
        encoding="utf-8",
    )

    assert goalloop_main(["repair", "--root", str(loop_root)]) == 0
    dry_run = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert dry_run["applied"] is False
    assert not (loop_root / AUDIT_FILENAME).exists()

    assert goalloop_main(["repair", "--apply", "--root", str(loop_root)]) == 0
    applied = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert applied["applied"] is True
    assert (loop_root / AUDIT_FILENAME).exists()
    repaired_events = [
        event
        for event in _history_events(loop_root)
        if event["event"] == "audit_ingest"
    ]
    assert repaired_events
    assert repaired_events[-1]["repaired"] is True
    assert isinstance(repaired_events[-1]["ts"], str) and repaired_events[-1]["ts"]
    assert repaired_events[-1]["actor"] == "playbook-probe"
