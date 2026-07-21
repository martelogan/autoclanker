from __future__ import annotations

import json
import math

from dataclasses import dataclass
from typing import Any, Final, cast

from clankerprof.model import AGGREGATE_MAX, AGGREGATE_MIN

# v1 is the retroactive name for the unversioned legacy verdict; v2 adds the
# dual-axis gate fields (before/after/delta_time_ns, gate_basis) and this
# top-level version marker.
COMPARE_SCHEMA_VERSION: Final = "clankerprof.compare.v2"

_TIME_THRESHOLD_MESSAGE: Final = (
    "Compare time threshold must be a non-negative integer."
)

_RUN_COUNT_MESSAGE: Final = (
    "Compare requires the same number of --before and --after reports."
)

# One-sided paired Student t critical values at alpha=0.05, indexed by degrees
# of freedom (dof = n - 1) from 1 to 30. Generated once from
# scipy.stats.t.ppf(0.95, dof) and pinned as identical f64 literals here and in
# compare.rs; a dof beyond 30 uses the normal-limit z-value. No p-values or
# special functions enter the gate, which is what keeps Python/Rust byte parity
# tractable. A symmetry test asserts these literals match the Rust table.
_T_CRIT_ONE_SIDED_P05: Final[tuple[float, ...]] = (
    6.313751514675037,
    2.9199855803537242,
    2.3533634348018233,
    2.1318467863266495,
    2.015048373333023,
    1.9431802805153042,
    1.8945786050900058,
    1.8595480375308975,
    1.8331129326562368,
    1.812461122811676,
    1.7958848187040437,
    1.7822875556493194,
    1.7709333959868727,
    1.7613101357748913,
    1.7530503556925727,
    1.7458836762762504,
    1.7396067260750727,
    1.7340636066175388,
    1.7291328115213687,
    1.7247182429207875,
    1.7207429028118781,
    1.7171443743802424,
    1.713871527747048,
    1.710882079909428,
    1.7081407612518988,
    1.705617919759273,
    1.7032884457221267,
    1.7011309342659309,
    1.6991270265334975,
    1.6972608865939571,
)
# Normal-limit critical value (scipy.stats.norm.ppf(0.95)) used for dof > 30.
_T_CRIT_LARGE_DOF: Final = 1.644853626951472


def _t_critical(dof: int) -> float:
    """One-sided paired-t critical value at alpha=0.05 for ``dof`` degrees of
    freedom. dof is ``n - 1`` and this is only consulted for ``n >= 2`` (so
    ``dof >= 1``); dof beyond the pinned table uses the normal limit."""
    if dof <= 0:
        # Unreachable for the paired gate (n >= 2), but keep the bound explicit.
        return _T_CRIT_LARGE_DOF
    if dof <= len(_T_CRIT_ONE_SIDED_P05):
        return _T_CRIT_ONE_SIDED_P05[dof - 1]
    return _T_CRIT_LARGE_DOF


@dataclass(frozen=True, slots=True)
class CompareOptions:
    threshold_abs: float = 2.0
    threshold_rel: float = 15.0
    threshold_time_ns: int = 0
    focus_slices: frozenset[str] = frozenset()
    focus_boundaries: frozenset[str] = frozenset()


def _finite_or_none(value: float) -> float | None:
    """Compare artifacts are strict JSON: non-finite ratios serialize as null."""
    return value if math.isfinite(value) else None


def _validated_options(options: CompareOptions | None) -> CompareOptions:
    resolved = options or CompareOptions()
    if (
        not (
            math.isfinite(resolved.threshold_abs)
            and math.isfinite(resolved.threshold_rel)
        )
        or resolved.threshold_abs < 0
        or resolved.threshold_rel < 0
    ):
        # A non-finite threshold would silently disable gating; a negative one
        # would gate identical reports as regressions (0 > -1).
        raise ValueError("Compare thresholds must be finite, non-negative numbers.")
    if isinstance(resolved.threshold_time_ns, bool) or not (
        0 <= resolved.threshold_time_ns <= 2**63 - 1
    ):
        # Same fail-closed posture as the share thresholds: a negative time
        # threshold would gate identical reports as regressions (0 > -1), and
        # values beyond i64 could not be mirrored by the Rust core.
        raise ValueError(_TIME_THRESHOLD_MESSAGE)
    return resolved


def _finite_value(value: float, name: str) -> float:
    """Derived compare values (frame-percentage sums and absolute deltas) must
    stay finite; overflow fails closed rather than serializing an uncontracted
    null. Only ``delta_rel`` has a documented null path."""
    if not math.isfinite(value):
        raise ValueError(f"Compare values for '{name}' are not finite.")
    return value


def _require_number(payload: dict[str, Any], key: str, context: str) -> float:
    """Rows present in a report must carry their numeric fields; absent or
    non-numeric is malformed input. Row-level absence (a name missing from one
    report entirely) is handled by the callers, never by defaulting here."""
    value: object = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context} field {key!r} must be a number.")
    return float(value)


def _row_time(payload: dict[str, Any], key: str, context: str) -> int | None:
    """Per-row absolute time for the dual-axis gate: a present row without its
    time key resolves to ``None`` (the recorded share-only fallback), while a
    present value must be a JSON integer within the aggregate bounds. Callers
    resolve row-level absence (a name missing from one report entirely) to 0,
    mirroring the pct default."""
    if key not in payload:
        return None
    value: object = payload[key]
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not AGGREGATE_MIN <= value <= AGGREGATE_MAX
    ):
        # Absent and out-of-range values share the message because Rust's JSON
        # parser cannot distinguish out-of-range integers from non-integers.
        raise ValueError(f"{context} field {key!r} must be an integer.")
    return value


def _delta_time_ns(
    before_time: int | None, after_time: int | None, name: str
) -> int | None:
    """Absolute-time delta, computed exactly in unbounded ints; a delta of two
    in-bound values can still exceed the aggregate bound, and fails closed
    rather than serializing an integer the Rust core cannot represent."""
    if before_time is None or after_time is None:
        return None
    delta = after_time - before_time
    if not AGGREGATE_MIN <= delta <= AGGREGATE_MAX:
        raise ValueError(
            f"Compare time delta for '{name}' exceeds the aggregate bound."
        )
    return delta


def _require_name(payload: dict[str, Any], key: str, context: str) -> str:
    value: object = payload.get(key)
    if not isinstance(value, str):
        raise ValueError(f"{context} rows must carry a string {key!r}.")
    return value


def _optional_rows(
    payload: dict[str, Any], key: str, context: str
) -> list[dict[str, Any]]:
    """Structural row arrays may be absent, but a present key must be an array
    of objects — wrong shapes (including a present null) are malformed input,
    never silently empty. Conflating null with absence would let a nulled-out
    array turn a real regression into an apparent removal."""
    if key not in payload:
        return []
    raw: object = payload[key]
    if not isinstance(raw, list):
        raise ValueError(f"{context} field {key!r} must be an array.")
    rows: list[dict[str, Any]] = []
    for item in cast(list[object], raw):
        if not isinstance(item, dict):
            raise ValueError(f"{_ROW_CONTEXTS[key]} rows must be objects.")
        rows.append(cast(dict[str, Any], item))
    return rows


_ROW_CONTEXTS = {
    "slices": "Slice",
    "frames": "Frame",
    "boundaries": "Boundary",
    "buckets": "Bucket",
    "categories": "Category",
    "domains": "Domain",
}


def _summary_total(payload: dict[str, Any]) -> int:
    raw_summary: object = payload.get("summary")
    if not isinstance(raw_summary, dict):
        raise ValueError("Report summary must be an object.")
    value: object = cast(dict[str, Any], raw_summary).get("total_time_ns")
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not AGGREGATE_MIN <= value <= AGGREGATE_MAX
    ):
        # Absent and out-of-range values share the message because Rust's JSON
        # parser cannot distinguish out-of-range integers from non-integers.
        raise ValueError("Report summary field 'total_time_ns' must be an integer.")
    return value


def _slice_map(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw_slices: object = payload.get("slices")
    if not isinstance(raw_slices, list):
        raise ValueError("Profile comparison input must contain a slices array.")
    result: dict[str, dict[str, Any]] = {}
    for item in cast(list[object], raw_slices):
        if not isinstance(item, dict):
            raise ValueError("Slice rows must be objects.")
        raw_item = cast(dict[str, Any], item)
        name = _require_name(raw_item, "name", "Slice")
        if name in result:
            # Projections never emit duplicate top-level names; a duplicate is
            # malformed input and last-wins would make the gate order-dependent.
            raise ValueError(f"Duplicate Slice row '{name}' in comparison input.")
        result[name] = raw_item
    return result


def _frames_by_function(slice_payload: dict[str, Any]) -> dict[str, float]:
    frames: dict[str, float] = {}
    for raw_item in _optional_rows(slice_payload, "frames", "Slice"):
        function = _require_name(raw_item, "function", "Frame")
        frames[function] = frames.get(function, 0.0) + _require_number(
            raw_item, "pct", "Frame"
        )
    return frames


def _delta_rel(before_pct: float, after_pct: float) -> float:
    """Relative delta against the magnitude of the baseline.

    Sample values are signed, so rows can carry negative percentages; dividing
    by ``abs(before_pct)`` keeps the sign of the change meaningful (-10% ->
    -5% is a +50% increase and must be gateable). A zero baseline yields an
    unbounded delta in the direction of the absolute change, serialized as
    null by the finite-JSON path. Positive baselines are bit-identical to the
    plain ``delta/before`` form.
    """
    delta_abs = after_pct - before_pct
    if before_pct != 0:
        return (delta_abs / abs(before_pct)) * 100
    if delta_abs > 0:
        return float("inf")
    if delta_abs < 0:
        return float("-inf")
    return 0.0


def _status(
    *,
    before_pct: float,
    after_pct: float,
    threshold_abs: float,
    threshold_rel: float,
    in_focus: bool,
    delta_time_ns: int | None,
    threshold_time_ns: int,
) -> tuple[str, bool]:
    delta_abs = after_pct - before_pct
    delta_rel = _delta_rel(before_pct, after_pct)
    # Dual-axis gate: a regression must increase BOTH the share and the
    # absolute time. Rows whose absolute time cannot be resolved keep the
    # legacy share-only gate, recorded per row as gate_basis 'share_only'
    # rather than silently weakening or hardening the verdict.
    time_regressed = (
        delta_time_ns > threshold_time_ns if delta_time_ns is not None else True
    )
    time_improved = (
        delta_time_ns < -threshold_time_ns if delta_time_ns is not None else True
    )
    is_regression = (
        in_focus
        and delta_abs > threshold_abs
        and delta_rel > threshold_rel
        and time_regressed
    )
    is_improvement = (
        delta_abs < -threshold_abs and delta_rel < -threshold_rel and time_improved
    )
    status = (
        "regression" if is_regression else "improvement" if is_improvement else "stable"
    )
    return status, is_regression


def _gate_basis(delta_time_ns: int | None) -> str:
    return "share_and_time" if delta_time_ns is not None else "share_only"


def _sequential_sum(values: list[float]) -> float:
    """Left-to-right f64 summation. A plain sequential IEEE-754 double sum is
    bit-identical between Python and Rust when both walk the same run order,
    which is what makes the paired-statistic floats byte-parity-safe (unlike
    ``math.fsum``, whose exact-rounding result Rust cannot cheaply reproduce)."""
    total = 0.0
    for value in values:
        total += value
    return total


def _paired_stat(deltas: list[float]) -> tuple[float, float, float | None, bool]:
    """One-sided paired Student t on per-run share deltas.

    Returns ``(mean_delta, std_delta, t_stat, significant)``. ``t_stat`` is
    ``None`` when the sample std is zero (all runs agree exactly, so the
    statistic is undefined); a zero-variance run whose mean is nonzero is
    treated as significant because every run moved the share the same way.
    Sums run in list order in both languages so the f64 result is byte-stable.
    Only consulted for ``n >= 2``.
    """
    count = len(deltas)
    mean = _sequential_sum(deltas) / count
    # Sample variance (n - 1 in the denominator); dof = n - 1 selects the
    # critical value. Sequential summation in run order keeps the result
    # bit-identical to the Rust core.
    variance = _sequential_sum(
        [(value - mean) * (value - mean) for value in deltas]
    ) / (count - 1)
    std = math.sqrt(variance)
    if std > 0:
        t_stat = mean / (std / math.sqrt(count))
        critical = _t_critical(count - 1)
        significant = (t_stat > critical and mean > 0) or (
            t_stat < -critical and mean < 0
        )
        return mean, std, t_stat, significant
    # std == 0: every run's delta is identical. The statistic is undefined
    # (division by zero), but a nonzero shared delta is a perfectly consistent
    # signal, so it is significant in its direction.
    return mean, std, None, mean != 0.0


def compare_slice_json(
    before: dict[str, Any],
    after: dict[str, Any],
    options: CompareOptions | None = None,
) -> dict[str, Any]:
    resolved = _validated_options(options)
    before_slices = _slice_map(before)
    after_slices = _slice_map(after)
    names = sorted(set(before_slices) | set(after_slices))
    # A focus name matching zero rows would silently disable gating for it,
    # exactly like a non-finite threshold; the union keeps focusing a row
    # that was added or removed between reports legal.
    # Focus values are comma-split, so a comma-bearing row name can never be
    # focused directly; pre-existing reports with such names fail closed
    # instead of silently gating the split parts (producers now reject them).
    if resolved.focus_slices:
        comma_named = sorted(name for name in names if "," in name)
        if comma_named:
            raise ValueError(
                f"Focus filtering rejects comma-bearing row name: '{comma_named[0]}'."
            )
    unknown_focus = sorted(resolved.focus_slices - set(names))
    if unknown_focus:
        raise ValueError(
            "Focus slices not present in either report: "
            + ", ".join(f"'{name}'" for name in unknown_focus)
            + "."
        )
    slice_deltas: list[dict[str, Any]] = []
    frame_deltas_all: list[dict[str, Any]] = []
    has_regression = False

    for name in names:
        before_payload = before_slices.get(name)
        after_payload = after_slices.get(name)
        before_pct = (
            0.0
            if before_payload is None
            else _require_number(before_payload, "pct", "Slice")
        )
        after_pct = (
            0.0
            if after_payload is None
            else _require_number(after_payload, "pct", "Slice")
        )
        delta_abs = _finite_value(after_pct - before_pct, name)
        delta_rel = _delta_rel(before_pct, after_pct)
        before_time = (
            0
            if before_payload is None
            else _row_time(before_payload, "time_ns", "Slice")
        )
        after_time = (
            0 if after_payload is None else _row_time(after_payload, "time_ns", "Slice")
        )
        delta_time = _delta_time_ns(before_time, after_time, name)

        in_focus = not resolved.focus_slices or name in resolved.focus_slices
        status, is_regression = _status(
            before_pct=before_pct,
            after_pct=after_pct,
            threshold_abs=resolved.threshold_abs,
            threshold_rel=resolved.threshold_rel,
            in_focus=in_focus,
            delta_time_ns=delta_time,
            threshold_time_ns=resolved.threshold_time_ns,
        )
        if is_regression:
            has_regression = True

        before_frames = (
            {} if before_payload is None else _frames_by_function(before_payload)
        )
        after_frames = (
            {} if after_payload is None else _frames_by_function(after_payload)
        )
        # Finiteness is checked while walking the sorted union so both
        # languages report the same first offender when several overflow.
        frame_deltas: list[dict[str, Any]] = []
        for function in sorted(set(before_frames) | set(after_frames)):
            before_frame_pct = _finite_value(before_frames.get(function, 0.0), function)
            after_frame_pct = _finite_value(after_frames.get(function, 0.0), function)
            frame_deltas.append(
                {
                    "function": function,
                    "slice": name,
                    "before_pct": before_frame_pct,
                    "after_pct": after_frame_pct,
                    "delta_abs": _finite_value(
                        after_frame_pct - before_frame_pct, function
                    ),
                }
            )
        frame_deltas.sort(
            key=lambda item: abs(cast(float, item["delta_abs"])), reverse=True
        )
        frame_deltas_all.extend(frame_deltas)
        slice_deltas.append(
            {
                "name": name,
                "before_pct": before_pct,
                "after_pct": after_pct,
                "before_time_ns": before_time,
                "after_time_ns": after_time,
                "delta_abs": delta_abs,
                "delta_rel": _finite_or_none(delta_rel),
                "delta_time_ns": delta_time,
                "gate_basis": _gate_basis(delta_time),
                "status": status,
                "frame_deltas": frame_deltas,
            }
        )

    slice_deltas.sort(
        key=lambda item: abs(cast(float, item["delta_abs"])), reverse=True
    )
    frame_deltas_all.sort(key=lambda item: cast(float, item["delta_abs"]), reverse=True)
    top_regressions = [
        item for item in frame_deltas_all if cast(float, item["delta_abs"]) > 0.1
    ][:10]
    top_improvements = [
        item
        for item in reversed(frame_deltas_all)
        if cast(float, item["delta_abs"]) < -0.1
    ][:10]

    return {
        "tool": "clankerprof_compare",
        "schema_version": COMPARE_SCHEMA_VERSION,
        "before_total_ns": _summary_total(before),
        "after_total_ns": _summary_total(after),
        "slices": slice_deltas,
        "top_regressions": top_regressions,
        "top_improvements": top_improvements,
        "has_regression": has_regression,
    }


def _insert_row(
    rows: dict[tuple[str, str, str], tuple[float, int | None]],
    key: tuple[str, str, str],
    value: tuple[float, int | None],
    context: str,
) -> None:
    if key in rows:
        # Projections never emit duplicate row names; a duplicate is malformed
        # input and last-wins would make the gate order-dependent.
        raise ValueError(f"Duplicate {context} row '{key[2]}' in comparison input.")
    rows[key] = value


def _boundary_rows(
    payload: dict[str, Any],
) -> dict[tuple[str, str, str], tuple[float, int | None]]:
    raw_boundaries: object = payload.get("boundaries")
    if not isinstance(raw_boundaries, list):
        raise ValueError("Boundary comparison input must contain a boundaries array.")
    # Values are (pct, absolute time): boundary rows carry their absolute time
    # as 'total_time_ns'; bucket/category/domain rows carry 'time_ns' — the
    # exact keys the render layer emits.
    rows: dict[tuple[str, str, str], tuple[float, int | None]] = {}
    for item in cast(list[object], raw_boundaries):
        if not isinstance(item, dict):
            raise ValueError("Boundary rows must be objects.")
        boundary = cast(dict[str, Any], item)
        boundary_name = _require_name(boundary, "name", "Boundary")
        _insert_row(
            rows,
            ("boundary", boundary_name, boundary_name),
            (
                _require_number(boundary, "pct_of_profile", "Boundary"),
                _row_time(boundary, "total_time_ns", "Boundary"),
            ),
            "Boundary",
        )
        for bucket in _optional_rows(boundary, "buckets", "Boundary"):
            bucket_name = _require_name(bucket, "name", "Bucket")
            _insert_row(
                rows,
                ("bucket", boundary_name, bucket_name),
                (
                    _require_number(bucket, "pct", "Bucket"),
                    _row_time(bucket, "time_ns", "Bucket"),
                ),
                "Bucket",
            )
            for category in _optional_rows(bucket, "categories", "Bucket"):
                category_name = _require_name(category, "name", "Category")
                _insert_row(
                    rows,
                    ("category", boundary_name, category_name),
                    (
                        _require_number(category, "pct", "Category"),
                        _row_time(category, "time_ns", "Category"),
                    ),
                    "Category",
                )
        for domain in _optional_rows(boundary, "domains", "Boundary"):
            domain_name = _require_name(domain, "name", "Domain")
            _insert_row(
                rows,
                ("domain", boundary_name, domain_name),
                (
                    _require_number(domain, "pct", "Domain"),
                    _row_time(domain, "time_ns", "Domain"),
                ),
                "Domain",
            )
    return rows


def compare_boundary_json(
    before: dict[str, Any],
    after: dict[str, Any],
    options: CompareOptions | None = None,
) -> dict[str, Any]:
    resolved = _validated_options(options)
    before_rows = _boundary_rows(before)
    after_rows = _boundary_rows(after)
    row_keys = set(before_rows) | set(after_rows)
    boundary_names = {boundary for (_, boundary, _) in row_keys}
    # Same comma backstop as the slice path: focus values are comma-split,
    # so comma-bearing boundary names fail closed instead of gating parts.
    if resolved.focus_boundaries:
        comma_named = sorted(name for name in boundary_names if "," in name)
        if comma_named:
            raise ValueError(
                f"Focus filtering rejects comma-bearing row name: '{comma_named[0]}'."
            )
    unknown_focus = sorted(resolved.focus_boundaries - boundary_names)
    if unknown_focus:
        raise ValueError(
            "Focus boundaries not present in either report: "
            + ", ".join(f"'{name}'" for name in unknown_focus)
            + "."
        )
    row_deltas: list[dict[str, Any]] = []
    has_regression = False

    for kind, boundary, name in sorted(row_keys):
        before_pct, before_time = before_rows.get((kind, boundary, name), (0.0, 0))
        after_pct, after_time = after_rows.get((kind, boundary, name), (0.0, 0))
        delta_abs = _finite_value(after_pct - before_pct, name)
        delta_rel = _delta_rel(before_pct, after_pct)
        delta_time = _delta_time_ns(before_time, after_time, name)
        in_focus = (
            not resolved.focus_boundaries or boundary in resolved.focus_boundaries
        )
        status, is_regression = _status(
            before_pct=before_pct,
            after_pct=after_pct,
            threshold_abs=resolved.threshold_abs,
            threshold_rel=resolved.threshold_rel,
            in_focus=in_focus,
            delta_time_ns=delta_time,
            threshold_time_ns=resolved.threshold_time_ns,
        )
        if is_regression:
            has_regression = True
        row_deltas.append(
            {
                "kind": kind,
                "boundary": boundary,
                "name": name,
                "before_pct": before_pct,
                "after_pct": after_pct,
                "before_time_ns": before_time,
                "after_time_ns": after_time,
                "delta_abs": delta_abs,
                "delta_rel": _finite_or_none(delta_rel),
                "delta_time_ns": delta_time,
                "gate_basis": _gate_basis(delta_time),
                "status": status,
            }
        )

    row_deltas.sort(key=lambda item: abs(cast(float, item["delta_abs"])), reverse=True)
    return {
        "tool": "clankerprof_compare",
        "schema_version": COMPARE_SCHEMA_VERSION,
        "projection": "boundaries",
        "before_total_ns": _summary_total(before),
        "after_total_ns": _summary_total(after),
        "rows": row_deltas,
        "top_regressions": [
            item for item in row_deltas if cast(float, item["delta_abs"]) > 0.1
        ][:10],
        "top_improvements": sorted(
            (item for item in row_deltas if cast(float, item["delta_abs"]) < -0.1),
            key=lambda item: cast(float, item["delta_abs"]),
        )[:10],
        "has_regression": has_regression,
    }


def compare_json(
    before: dict[str, Any],
    after: dict[str, Any],
    options: CompareOptions | None = None,
) -> dict[str, Any]:
    before_tool = before.get("tool")
    after_tool = after.get("tool")
    if before_tool != after_tool:
        raise ValueError("Compare inputs must use the same clankerprof projection.")
    if before_tool == "clankerprof_boundaries":
        return compare_boundary_json(before, after, options)
    if before_tool == "clankerprof_slices":
        return compare_slice_json(before, after, options)
    raise ValueError(
        "Compare inputs must be clankerprof_slices or clankerprof_boundaries "
        f"reports; got tool {before_tool!r}."
    )


def _mean(values: list[float]) -> float:
    """Run-order mean; sequential f64 summation matches the Rust core so the
    aggregate is byte-stable."""
    return _sequential_sum(values) / len(values)


def _multi_run_status(
    *,
    delta_abs: float,
    delta_rel: float,
    threshold_abs: float,
    threshold_rel: float,
    in_focus: bool,
    delta_time_ns: float | None,
    threshold_time_ns: int,
    significant: bool,
) -> tuple[str, bool]:
    """Multi-run gate: the T3-001 dual-axis conjunction on the aggregate share
    and mean absolute-time delta, additionally requiring the paired test to be
    significant in the matching direction. Rows whose absolute time cannot be
    resolved in every run keep the share-only fallback (``delta_time_ns`` is
    ``None``). ``delta_abs`` is ``mean_d`` so its sign selects the direction."""
    time_regressed = (
        delta_time_ns > threshold_time_ns if delta_time_ns is not None else True
    )
    time_improved = (
        delta_time_ns < -threshold_time_ns if delta_time_ns is not None else True
    )
    is_regression = (
        in_focus
        and delta_abs > threshold_abs
        and delta_rel > threshold_rel
        and time_regressed
        and significant
        and delta_abs > 0
    )
    is_improvement = (
        delta_abs < -threshold_abs
        and delta_rel < -threshold_rel
        and time_improved
        and significant
        and delta_abs < 0
    )
    status = (
        "regression" if is_regression else "improvement" if is_improvement else "stable"
    )
    return status, is_regression


def _run_time_delta_mean(
    before_times: list[int | None], after_times: list[int | None]
) -> float | None:
    """Mean per-run absolute-time delta, resolved only when every run carries
    both before and after time (mirrors the single-run share-and-time basis).
    The mean is f64: multi-run time aggregates widen int -> float."""
    deltas: list[float] = []
    for before_time, after_time in zip(before_times, after_times, strict=True):
        if before_time is None or after_time is None:
            return None
        deltas.append(float(after_time - before_time))
    return _mean(deltas)


def compare_slice_runs_json(
    befores: list[dict[str, Any]],
    afters: list[dict[str, Any]],
    options: CompareOptions | None = None,
) -> dict[str, Any]:
    resolved = _validated_options(options)
    run_count = len(befores)
    # Each run is validated independently through the same _slice_map path, so
    # dup-row/summary/comma checks fire across the union of every run.
    before_maps = [_slice_map(report) for report in befores]
    after_maps = [_slice_map(report) for report in afters]
    names: set[str] = set()
    for run_map in (*before_maps, *after_maps):
        names.update(run_map)
    ordered_names = sorted(names)
    if resolved.focus_slices:
        comma_named = sorted(name for name in ordered_names if "," in name)
        if comma_named:
            raise ValueError(
                f"Focus filtering rejects comma-bearing row name: '{comma_named[0]}'."
            )
    unknown_focus = sorted(resolved.focus_slices - names)
    if unknown_focus:
        raise ValueError(
            "Focus slices not present in either report: "
            + ", ".join(f"'{name}'" for name in unknown_focus)
            + "."
        )

    slice_deltas: list[dict[str, Any]] = []
    frame_deltas_all: list[dict[str, Any]] = []
    has_regression = False

    for name in ordered_names:
        before_pcts: list[float] = []
        after_pcts: list[float] = []
        deltas: list[float] = []
        before_times: list[int | None] = []
        after_times: list[int | None] = []
        # Frame pcts accumulate per function across runs, then average.
        before_frame_sums: dict[str, float] = {}
        after_frame_sums: dict[str, float] = {}
        frame_functions: set[str] = set()
        for run in range(run_count):
            before_payload = before_maps[run].get(name)
            after_payload = after_maps[run].get(name)
            before_pct = (
                0.0
                if before_payload is None
                else _require_number(before_payload, "pct", "Slice")
            )
            after_pct = (
                0.0
                if after_payload is None
                else _require_number(after_payload, "pct", "Slice")
            )
            before_pcts.append(before_pct)
            after_pcts.append(after_pct)
            deltas.append(_finite_value(after_pct - before_pct, name))
            before_times.append(
                0
                if before_payload is None
                else _row_time(before_payload, "time_ns", "Slice")
            )
            after_times.append(
                0
                if after_payload is None
                else _row_time(after_payload, "time_ns", "Slice")
            )
            run_before_frames = (
                {} if before_payload is None else _frames_by_function(before_payload)
            )
            run_after_frames = (
                {} if after_payload is None else _frames_by_function(after_payload)
            )
            for function, pct in run_before_frames.items():
                before_frame_sums[function] = before_frame_sums.get(function, 0.0) + pct
                frame_functions.add(function)
            for function, pct in run_after_frames.items():
                after_frame_sums[function] = after_frame_sums.get(function, 0.0) + pct
                frame_functions.add(function)

        mean_before = _mean(before_pcts)
        mean_after = _mean(after_pcts)
        delta_abs = _finite_value(_mean(deltas), name)
        delta_rel = _delta_rel(mean_before, mean_after)
        delta_time = _run_time_delta_mean(before_times, after_times)
        mean_delta, std_delta, t_stat, significant = _paired_stat(deltas)

        in_focus = not resolved.focus_slices or name in resolved.focus_slices
        status, is_regression = _multi_run_status(
            delta_abs=delta_abs,
            delta_rel=delta_rel,
            threshold_abs=resolved.threshold_abs,
            threshold_rel=resolved.threshold_rel,
            in_focus=in_focus,
            delta_time_ns=delta_time,
            threshold_time_ns=resolved.threshold_time_ns,
            significant=significant,
        )
        if is_regression:
            has_regression = True

        frame_deltas: list[dict[str, Any]] = []
        for function in sorted(frame_functions):
            before_frame_pct = _finite_value(
                before_frame_sums.get(function, 0.0) / run_count, function
            )
            after_frame_pct = _finite_value(
                after_frame_sums.get(function, 0.0) / run_count, function
            )
            frame_deltas.append(
                {
                    "function": function,
                    "slice": name,
                    "before_pct": before_frame_pct,
                    "after_pct": after_frame_pct,
                    "delta_abs": _finite_value(
                        after_frame_pct - before_frame_pct, function
                    ),
                }
            )
        frame_deltas.sort(
            key=lambda item: abs(cast(float, item["delta_abs"])), reverse=True
        )
        frame_deltas_all.extend(frame_deltas)
        slice_deltas.append(
            {
                "name": name,
                "before_pct": mean_before,
                "after_pct": mean_after,
                "before_time_ns": _mean_time(before_times),
                "after_time_ns": _mean_time(after_times),
                "delta_abs": delta_abs,
                "delta_rel": _finite_or_none(delta_rel),
                "delta_time_ns": delta_time,
                "gate_basis": _gate_basis_multi(delta_time),
                "status": status,
                "paired": _paired_block(
                    run_count, mean_delta, std_delta, t_stat, significant
                ),
                "frame_deltas": frame_deltas,
            }
        )

    slice_deltas.sort(
        key=lambda item: abs(cast(float, item["delta_abs"])), reverse=True
    )
    frame_deltas_all.sort(key=lambda item: cast(float, item["delta_abs"]), reverse=True)
    top_regressions = [
        item for item in frame_deltas_all if cast(float, item["delta_abs"]) > 0.1
    ][:10]
    top_improvements = [
        item
        for item in reversed(frame_deltas_all)
        if cast(float, item["delta_abs"]) < -0.1
    ][:10]

    before_totals = [_summary_total(report) for report in befores]
    after_totals = [_summary_total(report) for report in afters]
    return {
        "tool": "clankerprof_compare",
        "schema_version": COMPARE_SCHEMA_VERSION,
        "runs": run_count,
        "before_total_ns": _mean([float(value) for value in before_totals]),
        "after_total_ns": _mean([float(value) for value in after_totals]),
        "before_total_ns_runs": before_totals,
        "after_total_ns_runs": after_totals,
        "slices": slice_deltas,
        "top_regressions": top_regressions,
        "top_improvements": top_improvements,
        "has_regression": has_regression,
    }


def _mean_time(times: list[int | None]) -> float | None:
    """Mean per-run absolute time, resolved only when every run carries it."""
    if any(value is None for value in times):
        return None
    return _mean([float(cast(int, value)) for value in times])


def _gate_basis_multi(delta_time_ns: float | None) -> str:
    return "share_and_time" if delta_time_ns is not None else "share_only"


def _paired_block(
    run_count: int,
    mean_delta: float,
    std_delta: float,
    t_stat: float | None,
    significant: bool,
) -> dict[str, Any]:
    return {
        "n": run_count,
        "mean_delta_pct": _finite_value(mean_delta, "paired mean"),
        "std_delta_pct": _finite_value(std_delta, "paired std"),
        "t_stat": None if t_stat is None else _finite_value(t_stat, "paired t"),
        "significant": significant,
    }


def compare_boundary_runs_json(
    befores: list[dict[str, Any]],
    afters: list[dict[str, Any]],
    options: CompareOptions | None = None,
) -> dict[str, Any]:
    resolved = _validated_options(options)
    run_count = len(befores)
    before_run_rows = [_boundary_rows(report) for report in befores]
    after_run_rows = [_boundary_rows(report) for report in afters]
    row_keys: set[tuple[str, str, str]] = set()
    for run_rows in (*before_run_rows, *after_run_rows):
        row_keys.update(run_rows)
    boundary_names = {boundary for (_, boundary, _) in row_keys}
    if resolved.focus_boundaries:
        comma_named = sorted(name for name in boundary_names if "," in name)
        if comma_named:
            raise ValueError(
                f"Focus filtering rejects comma-bearing row name: '{comma_named[0]}'."
            )
    unknown_focus = sorted(resolved.focus_boundaries - boundary_names)
    if unknown_focus:
        raise ValueError(
            "Focus boundaries not present in either report: "
            + ", ".join(f"'{name}'" for name in unknown_focus)
            + "."
        )

    row_deltas: list[dict[str, Any]] = []
    has_regression = False

    for kind, boundary, name in sorted(row_keys):
        key = (kind, boundary, name)
        before_pcts: list[float] = []
        after_pcts: list[float] = []
        deltas: list[float] = []
        before_times: list[int | None] = []
        after_times: list[int | None] = []
        for run in range(run_count):
            before_pct, before_time = before_run_rows[run].get(key, (0.0, 0))
            after_pct, after_time = after_run_rows[run].get(key, (0.0, 0))
            before_pcts.append(before_pct)
            after_pcts.append(after_pct)
            deltas.append(_finite_value(after_pct - before_pct, name))
            before_times.append(before_time)
            after_times.append(after_time)

        mean_before = _mean(before_pcts)
        mean_after = _mean(after_pcts)
        delta_abs = _finite_value(_mean(deltas), name)
        delta_rel = _delta_rel(mean_before, mean_after)
        delta_time = _run_time_delta_mean(before_times, after_times)
        mean_delta, std_delta, t_stat, significant = _paired_stat(deltas)

        in_focus = (
            not resolved.focus_boundaries or boundary in resolved.focus_boundaries
        )
        status, is_regression = _multi_run_status(
            delta_abs=delta_abs,
            delta_rel=delta_rel,
            threshold_abs=resolved.threshold_abs,
            threshold_rel=resolved.threshold_rel,
            in_focus=in_focus,
            delta_time_ns=delta_time,
            threshold_time_ns=resolved.threshold_time_ns,
            significant=significant,
        )
        if is_regression:
            has_regression = True
        row_deltas.append(
            {
                "kind": kind,
                "boundary": boundary,
                "name": name,
                "before_pct": mean_before,
                "after_pct": mean_after,
                "before_time_ns": _mean_time(before_times),
                "after_time_ns": _mean_time(after_times),
                "delta_abs": delta_abs,
                "delta_rel": _finite_or_none(delta_rel),
                "delta_time_ns": delta_time,
                "gate_basis": _gate_basis_multi(delta_time),
                "status": status,
                "paired": _paired_block(
                    run_count, mean_delta, std_delta, t_stat, significant
                ),
            }
        )

    row_deltas.sort(key=lambda item: abs(cast(float, item["delta_abs"])), reverse=True)
    before_totals = [_summary_total(report) for report in befores]
    after_totals = [_summary_total(report) for report in afters]
    return {
        "tool": "clankerprof_compare",
        "schema_version": COMPARE_SCHEMA_VERSION,
        "projection": "boundaries",
        "runs": run_count,
        "before_total_ns": _mean([float(value) for value in before_totals]),
        "after_total_ns": _mean([float(value) for value in after_totals]),
        "before_total_ns_runs": before_totals,
        "after_total_ns_runs": after_totals,
        "rows": row_deltas,
        "top_regressions": [
            item for item in row_deltas if cast(float, item["delta_abs"]) > 0.1
        ][:10],
        "top_improvements": sorted(
            (item for item in row_deltas if cast(float, item["delta_abs"]) < -0.1),
            key=lambda item: cast(float, item["delta_abs"]),
        )[:10],
        "has_regression": has_regression,
    }


def compare_runs_json(
    befores: list[dict[str, Any]],
    afters: list[dict[str, Any]],
    options: CompareOptions | None = None,
) -> dict[str, Any]:
    """Aggregate one or more paired before/after runs.

    ``n == 1`` is byte-identical to the single-run :func:`compare_json` verdict
    (no ``runs``/``paired`` keys) so the existing byte-parity flag matrix is
    unaffected; ``n >= 2`` aggregates share deltas with a one-sided paired
    Student t significance gate.
    """
    if not befores or len(befores) != len(afters):
        raise ValueError(_RUN_COUNT_MESSAGE)
    if len(befores) == 1:
        return compare_json(befores[0], afters[0], options)
    tools = {report.get("tool") for report in (*befores, *afters)}
    if len(tools) != 1:
        raise ValueError("Compare inputs must use the same clankerprof projection.")
    (tool,) = tools
    if tool == "clankerprof_boundaries":
        return compare_boundary_runs_json(befores, afters, options)
    if tool == "clankerprof_slices":
        return compare_slice_runs_json(befores, afters, options)
    raise ValueError(
        "Compare inputs must be clankerprof_slices or clankerprof_boundaries "
        f"reports; got tool {tool!r}."
    )


# Machine-line prefixes for the goalloop conduit: `compare
# --emit-goalloop-metrics` / `--emit-eval-evidence` append these lines to
# stdout AFTER the verdict (or --output receipt) JSON. The metrics line is the
# adapter-facing contract (goalloop gates report measurements as exactly one
# GOALLOOP_METRICS= line on stdout); the evidence envelope is parsed by the
# adapter into the observation's evidence_metadata under the designated
# clankerprof_compare key (also exactly one line across all gates). Both are
# compact sorted-keys JSON, rendered byte-identically by clankerprof-rs.
GOALLOOP_METRICS_LINE_PREFIX: Final = "GOALLOOP_METRICS="
GOALLOOP_EVIDENCE_LINE_PREFIX: Final = "GOALLOOP_EVIDENCE="

# Flattened per-row absolute deltas: at most this many resolvable rows, ranked
# by |delta_time_ns| descending (ties by row id ascending). Flattening is
# mandatory: eval-result raw_metrics values must be scalars, never objects.
_METRICS_ROW_CAP: Final = 8
# Evidence rows ride the verdict's own |delta_abs|-descending order.
_EVIDENCE_ROW_CAP: Final = 32


def _verdict_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    key = "rows" if payload.get("projection") == "boundaries" else "slices"
    return cast(list[dict[str, Any]], payload[key])


def _row_identity(row: dict[str, Any]) -> str:
    """Stable row id: the slice name, or ``<kind>/<boundary>/<name>`` for
    boundary-projection rows."""
    if "kind" in row:
        return f"{row['kind']}/{row['boundary']}/{row['name']}"
    return cast(str, row["name"])


def goalloop_metrics_line(payload: dict[str, Any]) -> str:
    """Render the ``GOALLOOP_METRICS=`` machine line for a compare verdict.

    ``delta_perf`` is ``(before_total - after_total) / before_total`` (0.0 when
    the before total is zero) — positive means the profile got FASTER, so a
    real speedup reaches a goalloop session's posterior as positive utility;
    ``utility`` repeats it explicitly (the adapter's default made visible).
    ``peak_vram_mb`` is intentionally omitted: the adapter defaults it to 0.0.
    Per-row absolute deltas flatten to scalar ``delta_time_ns:<row-id>`` keys
    because eval-result raw_metrics values must be scalars, never objects.
    """
    before_total = float(cast(float, payload["before_total_ns"]))
    after_total = float(cast(float, payload["after_total_ns"]))
    delta_perf = (
        0.0 if before_total == 0.0 else (before_total - after_total) / before_total
    )
    rows = _verdict_rows(payload)
    statuses = [cast(str, row["status"]) for row in rows]
    metrics: dict[str, Any] = {
        "after_total_ns": payload["after_total_ns"],
        "before_total_ns": payload["before_total_ns"],
        "compare_schema_version": payload["schema_version"],
        "delta_perf": delta_perf,
        "has_regression": payload["has_regression"],
        "improved_rows": statuses.count("improvement"),
        "regressed_rows": statuses.count("regression"),
        "utility": delta_perf,
    }
    resolvable = [row for row in rows if row["delta_time_ns"] is not None]
    # Integer magnitudes compare exactly (never squeezed through f64) and the
    # multi-run means are finite f64s, so this order is byte-stable across
    # languages; both sorts are stable with the same input order.
    resolvable.sort(
        key=lambda row: (-abs(cast(float, row["delta_time_ns"])), _row_identity(row))
    )
    for row in resolvable[:_METRICS_ROW_CAP]:
        metrics[f"delta_time_ns:{_row_identity(row)}"] = row["delta_time_ns"]
    return GOALLOOP_METRICS_LINE_PREFIX + json.dumps(metrics, sort_keys=True)


def goalloop_evidence_line(
    payload: dict[str, Any], options: CompareOptions | None = None
) -> str:
    """Render the ``GOALLOOP_EVIDENCE=`` machine line: a compact envelope of
    the verdict's top rows (the verdict's own ``|delta_abs|``-descending
    order) plus the thresholds the gate ran with. The goalloop adapter merges
    the envelope into the observation's ``evidence_metadata`` under the
    schema-validated ``clankerprof_compare`` key."""
    resolved = _validated_options(options)
    is_boundaries = payload.get("projection") == "boundaries"
    evidence_rows: list[dict[str, Any]] = []
    for row in _verdict_rows(payload)[:_EVIDENCE_ROW_CAP]:
        entry: dict[str, Any] = {
            "after_pct": row["after_pct"],
            "before_pct": row["before_pct"],
            "delta_abs": row["delta_abs"],
            "delta_time_ns": row["delta_time_ns"],
            "gate_basis": row["gate_basis"],
            "name": row["name"],
            "status": row["status"],
        }
        if is_boundaries:
            entry["boundary"] = row["boundary"]
            entry["kind"] = row["kind"]
        if "paired" in row:
            entry["paired"] = row["paired"]
        evidence_rows.append(entry)
    envelope: dict[str, Any] = {
        "clankerprof_compare": {
            "after_total_ns": payload["after_total_ns"],
            "before_total_ns": payload["before_total_ns"],
            "has_regression": payload["has_regression"],
            "options": {
                "threshold_abs": resolved.threshold_abs,
                "threshold_rel": resolved.threshold_rel,
                "threshold_time_ns": resolved.threshold_time_ns,
            },
            "projection": "boundaries" if is_boundaries else "slices",
            "rows": evidence_rows,
            "schema_version": payload["schema_version"],
        }
    }
    return GOALLOOP_EVIDENCE_LINE_PREFIX + json.dumps(envelope, sort_keys=True)
