use crate::model::{AGGREGATE_MAX, AGGREGATE_MIN};
use serde_json::{json, Value};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

/// v1 is the retroactive name for the unversioned legacy verdict; v2 adds the
/// dual-axis gate fields (before/after/delta_time_ns, gate_basis) and this
/// top-level version marker. A parity test pins this constant against the
/// Python `COMPARE_SCHEMA_VERSION`.
pub const COMPARE_SCHEMA_VERSION: &str = "clankerprof.compare.v2";

const TIME_THRESHOLD_MESSAGE: &str = "Compare time threshold must be a non-negative integer.";

const RUN_COUNT_MESSAGE: &str = "Compare requires the same number of --before and --after reports.";

/// One-sided paired Student t critical values at alpha=0.05, indexed by degrees
/// of freedom (dof = n - 1) from 1 to 30. Generated once from
/// `scipy.stats.t.ppf(0.95, dof)` and pinned as identical f64 literals here and
/// in `compare.py`; a dof beyond 30 uses the normal-limit z-value. No p-values
/// or special functions enter the gate, which is what keeps Python/Rust byte
/// parity tractable. A symmetry test asserts these literals match the Python
/// table.
pub const T_CRIT_ONE_SIDED_P05: [f64; 30] = [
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
];
/// Normal-limit critical value (`scipy.stats.norm.ppf(0.95)`) used for dof > 30.
pub const T_CRIT_LARGE_DOF: f64 = 1.644853626951472;

/// One-sided paired-t critical value at alpha=0.05 for `dof` degrees of freedom
/// (mirrors Python `_t_critical`). dof is `n - 1` and this is only consulted
/// for `n >= 2`; dof beyond the pinned table uses the normal limit.
fn t_critical(dof: usize) -> f64 {
    if dof == 0 {
        return T_CRIT_LARGE_DOF;
    }
    if dof <= T_CRIT_ONE_SIDED_P05.len() {
        return T_CRIT_ONE_SIDED_P05[dof - 1];
    }
    T_CRIT_LARGE_DOF
}

/// One-sided paired Student t on per-run share deltas (mirrors Python
/// `_paired_stat`). Returns `(mean, std, t_stat, significant)`; `t_stat` is
/// `None` when the sample std is zero. Sums run in slice order using plain
/// sequential f64 addition, bit-identical to Python's `_sequential_sum`.
fn paired_stat(deltas: &[f64]) -> (f64, f64, Option<f64>, bool) {
    let count = deltas.len();
    let mean_delta = sequential_sum(deltas.iter().copied()) / count as f64;
    let variance = sequential_sum(
        deltas
            .iter()
            .map(|value| (value - mean_delta) * (value - mean_delta)),
    ) / (count - 1) as f64;
    let std = variance.sqrt();
    if std > 0.0 {
        let t_stat = mean_delta / (std / (count as f64).sqrt());
        let critical = t_critical(count - 1);
        let significant =
            (t_stat > critical && mean_delta > 0.0) || (t_stat < -critical && mean_delta < 0.0);
        (mean_delta, std, Some(t_stat), significant)
    } else {
        // std == 0: every run's delta is identical. The statistic is undefined,
        // but a nonzero shared delta is a consistent signal in its direction.
        (mean_delta, std, None, mean_delta != 0.0)
    }
}

/// Left-to-right f64 summation, bit-identical to Python's `_sequential_sum`
/// when both walk the same run order: a plain sequential IEEE-754 double sum
/// is deterministic across languages (unlike `math.fsum`'s exact rounding).
fn sequential_sum(values: impl Iterator<Item = f64>) -> f64 {
    let mut total = 0.0_f64;
    for value in values {
        total += value;
    }
    total
}

fn mean(values: &[f64]) -> f64 {
    sequential_sum(values.iter().copied()) / values.len() as f64
}

#[derive(Debug, Clone, PartialEq)]
pub struct CompareOptions {
    pub threshold_abs: f64,
    pub threshold_rel: f64,
    pub threshold_time_ns: i64,
    pub focus_slices: BTreeSet<String>,
    pub focus_boundaries: BTreeSet<String>,
}

impl Default for CompareOptions {
    fn default() -> Self {
        Self {
            threshold_abs: 2.0,
            threshold_rel: 15.0,
            threshold_time_ns: 0,
            focus_slices: BTreeSet::new(),
            focus_boundaries: BTreeSet::new(),
        }
    }
}

/// Dispatch on the shared `tool` field, mirroring the Python contract:
/// both inputs must be the same projection and one of the comparable report
/// kinds.
pub fn compare_json(
    before: &Value,
    after: &Value,
    options: &CompareOptions,
) -> Result<Value, String> {
    let before_tool = before.get("tool").and_then(Value::as_str);
    let after_tool = after.get("tool").and_then(Value::as_str);
    if before_tool != after_tool {
        return Err("Compare inputs must use the same clankerprof projection.".to_string());
    }
    match before_tool {
        Some("clankerprof_boundaries") => compare_boundary_json(before, after, options),
        Some("clankerprof_slices") => compare_slice_json(before, after, options),
        other => Err(format!(
            "Compare inputs must be clankerprof_slices or clankerprof_boundaries reports; got tool {other:?}."
        )),
    }
}

fn validate_options(options: &CompareOptions) -> Result<(), String> {
    // A non-finite threshold would silently disable gating; a negative one
    // would gate identical reports as regressions (0 > -1).
    if !options.threshold_abs.is_finite()
        || !options.threshold_rel.is_finite()
        || options.threshold_abs < 0.0
        || options.threshold_rel < 0.0
    {
        return Err("Compare thresholds must be finite, non-negative numbers.".to_string());
    }
    // Same fail-closed posture as the share thresholds: a negative time
    // threshold would gate identical reports as regressions (0 > -1).
    if options.threshold_time_ns < 0 {
        return Err(TIME_THRESHOLD_MESSAGE.to_string());
    }
    Ok(())
}

/// Per-row absolute time for the dual-axis gate (mirrors Python `_row_time`):
/// a present row without its time key resolves to `None` (the recorded
/// share-only fallback), while a present value must be a JSON integer within
/// the aggregate bounds — serde_json parses exactly `[i64::MIN, u64::MAX]`
/// integer tokens as integers, matching Python's explicit bound check.
/// Callers resolve row-level absence (a name missing from one report
/// entirely) to 0, mirroring the pct default.
fn row_time(payload: &Value, key: &str, context: &str) -> Result<Option<i128>, String> {
    let Some(value) = payload.get(key) else {
        return Ok(None);
    };
    if let Some(number) = value.as_i64() {
        return Ok(Some(i128::from(number)));
    }
    if let Some(number) = value.as_u64() {
        return Ok(Some(i128::from(number)));
    }
    // Absent and out-of-range values share the message because this JSON
    // parser cannot distinguish out-of-range integers from non-integers.
    Err(format!("{context} field '{key}' must be an integer."))
}

/// Absolute-time delta, computed exactly in i128 (mirrors Python's unbounded
/// ints); a delta of two in-bound values can still exceed the aggregate
/// bound, and fails closed rather than serializing an unrepresentable
/// integer.
fn delta_time_ns(
    before_time: Option<i128>,
    after_time: Option<i128>,
    name: &str,
) -> Result<Option<i128>, String> {
    let (Some(before), Some(after)) = (before_time, after_time) else {
        return Ok(None);
    };
    let delta = after - before;
    if !(AGGREGATE_MIN..=AGGREGATE_MAX).contains(&delta) {
        return Err(format!(
            "Compare time delta for '{name}' exceeds the aggregate bound."
        ));
    }
    Ok(Some(delta))
}

/// Serialize an in-bound time value as a JSON integer (never a float): the
/// aggregate range spans `[i64::MIN, u64::MAX]`, so non-negative values ride
/// through u64 and negative values through i64.
fn time_json(value: Option<i128>) -> Value {
    match value {
        None => Value::Null,
        Some(number) if number >= 0 => json!(number as u64),
        Some(number) => json!(number as i64),
    }
}

fn gate_basis(delta_time: Option<i128>) -> &'static str {
    if delta_time.is_some() {
        "share_and_time"
    } else {
        "share_only"
    }
}

/// Dual-axis gate (mirrors Python `_status`): a regression must increase BOTH
/// the share and the absolute time. Rows whose absolute time cannot be
/// resolved keep the legacy share-only gate, recorded per row as gate_basis
/// 'share_only' rather than silently weakening or hardening the verdict.
fn row_status(
    delta_abs: f64,
    delta_rel: f64,
    delta_time: Option<i128>,
    in_focus: bool,
    options: &CompareOptions,
) -> (&'static str, bool) {
    let threshold_time = i128::from(options.threshold_time_ns);
    let time_regressed = match delta_time {
        Some(delta) => delta > threshold_time,
        None => true,
    };
    let time_improved = match delta_time {
        Some(delta) => delta < -threshold_time,
        None => true,
    };
    let is_regression = in_focus
        && delta_abs > options.threshold_abs
        && delta_rel > options.threshold_rel
        && time_regressed;
    let is_improvement =
        delta_abs < -options.threshold_abs && delta_rel < -options.threshold_rel && time_improved;
    let status = if is_regression {
        "regression"
    } else if is_improvement {
        "improvement"
    } else {
        "stable"
    };
    (status, is_regression)
}

/// Exact ordering of a finite `f64` against an `i64`, mirroring CPython's
/// `float`-vs-`int` comparison (no lossy `as f64` cast of the integer). The
/// multi-run time delta is a mean widened to `f64` while `threshold_time_ns`
/// stays an integer; casting the integer to `f64` would round a threshold like
/// `2**53 - 1` up to the same representable double as a slightly larger delta,
/// flipping the gate versus Python (which compares the integer exactly). We
/// split the double into its integral and fractional parts and compare the
/// integral part in `i128` (the delta's aggregate range fits), then let the
/// sign of the fractional part break exact-integer ties — exactly how CPython
/// orders a non-integral double against an integer.
fn float_cmp_int(delta: f64, threshold: i128) -> Ordering {
    // Callers only ever pass finite deltas (finite-checked upstream) whose
    // magnitude sits well inside the aggregate bound, so truncation is exact.
    let truncated = delta.trunc();
    let integral = truncated as i128;
    match integral.cmp(&threshold) {
        Ordering::Equal => {
            let fractional = delta - truncated;
            if fractional > 0.0 {
                Ordering::Greater
            } else if fractional < 0.0 {
                Ordering::Less
            } else {
                Ordering::Equal
            }
        }
        other => other,
    }
}

/// Multi-run gate (mirrors Python `_multi_run_status`): the dual-axis
/// conjunction on the aggregate share and mean absolute-time delta, plus a
/// significant paired test in the matching direction. Rows whose absolute time
/// cannot be resolved in every run keep the share-only fallback (`delta_time`
/// is `None`). `delta_abs` is `mean_d`, so its sign selects the direction.
fn multi_run_status(
    delta_abs: f64,
    delta_rel: f64,
    delta_time: Option<f64>,
    in_focus: bool,
    significant: bool,
    options: &CompareOptions,
) -> (&'static str, bool) {
    let threshold_time = i128::from(options.threshold_time_ns);
    // Match Python's exact `delta_time_ns > threshold_time_ns` /
    // `delta_time_ns < -threshold_time_ns`: the threshold is an integer, so it
    // must not be rounded through `f64` before the comparison.
    let time_regressed = match delta_time {
        Some(delta) => float_cmp_int(delta, threshold_time) == Ordering::Greater,
        None => true,
    };
    let time_improved = match delta_time {
        Some(delta) => float_cmp_int(delta, -threshold_time) == Ordering::Less,
        None => true,
    };
    let is_regression = in_focus
        && delta_abs > options.threshold_abs
        && delta_rel > options.threshold_rel
        && time_regressed
        && significant
        && delta_abs > 0.0;
    let is_improvement = delta_abs < -options.threshold_abs
        && delta_rel < -options.threshold_rel
        && time_improved
        && significant
        && delta_abs < 0.0;
    let status = if is_regression {
        "regression"
    } else if is_improvement {
        "improvement"
    } else {
        "stable"
    };
    (status, is_regression)
}

/// Mean per-run absolute-time delta, resolved only when every run carries both
/// before and after time (mirrors Python `_run_time_delta_mean`). The mean is
/// f64: multi-run time aggregates widen int -> float.
fn run_time_delta_mean(before_times: &[Option<i128>], after_times: &[Option<i128>]) -> Option<f64> {
    let mut deltas = Vec::with_capacity(before_times.len());
    for (before, after) in before_times.iter().zip(after_times.iter()) {
        match (before, after) {
            (Some(before), Some(after)) => deltas.push((after - before) as f64),
            _ => return None,
        }
    }
    Some(mean(&deltas))
}

/// Mean per-run absolute time, resolved only when every run carries it
/// (mirrors Python `_mean_time`).
fn mean_time(times: &[Option<i128>]) -> Option<f64> {
    if times.iter().any(Option::is_none) {
        return None;
    }
    let values: Vec<f64> = times.iter().map(|value| value.unwrap() as f64).collect();
    Some(mean(&values))
}

fn gate_basis_multi(delta_time: Option<f64>) -> &'static str {
    if delta_time.is_some() {
        "share_and_time"
    } else {
        "share_only"
    }
}

/// The additive `paired` block (mirrors Python `_paired_block`). Finiteness is
/// guaranteed by the callers (deltas are finite-checked), so the mean/std/t
/// values serialize as CPython-repr floats byte-for-byte.
fn paired_block(
    run_count: usize,
    mean_delta: f64,
    std_delta: f64,
    t_stat: Option<f64>,
    significant: bool,
) -> Value {
    json!({
        "mean_delta_pct": mean_delta,
        "n": run_count,
        "significant": significant,
        "std_delta_pct": std_delta,
        "t_stat": t_stat,
    })
}

/// Serialize a resolved multi-run mean time (or null) as a JSON float; time
/// aggregates widen int -> float in multi-run mode.
fn mean_time_json(value: Option<f64>) -> Value {
    match value {
        Some(number) => json!(number),
        None => Value::Null,
    }
}

/// Derived compare values (frame-percentage sums and absolute deltas) must
/// stay finite; overflow fails closed rather than serializing an uncontracted
/// null. Only `delta_rel` has a documented null path.
fn finite_value(value: f64, name: &str) -> Result<f64, String> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(format!("Compare values for '{name}' are not finite."))
    }
}

/// Relative delta against the magnitude of the baseline (mirrors Python
/// `_delta_rel`). Sample values are signed, so rows can carry negative
/// percentages; dividing by `before_pct.abs()` keeps the sign of the change
/// meaningful (-10% -> -5% is a +50% increase and must be gateable). A zero
/// baseline yields an unbounded delta in the direction of the absolute
/// change, serialized as null by `finite_json_number`. Positive baselines
/// are bit-identical to the plain `delta/before` form.
fn delta_rel(before_pct: f64, after_pct: f64) -> f64 {
    let delta_abs = after_pct - before_pct;
    if before_pct != 0.0 {
        delta_abs / before_pct.abs() * 100.0
    } else if delta_abs > 0.0 {
        f64::INFINITY
    } else if delta_abs < 0.0 {
        f64::NEG_INFINITY
    } else {
        0.0
    }
}

pub fn compare_slice_json(
    before: &Value,
    after: &Value,
    options: &CompareOptions,
) -> Result<Value, String> {
    validate_options(options)?;
    let before_slices = slice_map(before)?;
    let after_slices = slice_map(after)?;
    let names: BTreeSet<_> = before_slices
        .keys()
        .chain(after_slices.keys())
        .cloned()
        .collect();
    // Focus values are comma-split, so a comma-bearing row name can never be
    // focused directly; pre-existing reports with such names fail closed
    // instead of silently gating the split parts (producers now reject them).
    if !options.focus_slices.is_empty() {
        if let Some(comma_named) = names.iter().find(|name| name.contains(',')) {
            return Err(format!(
                "Focus filtering rejects comma-bearing row name: '{comma_named}'."
            ));
        }
    }
    // A focus name matching zero rows would silently disable gating for it,
    // exactly like a non-finite threshold; the union keeps focusing a row
    // that was added or removed between reports legal. BTreeSet iteration is
    // byte-wise UTF-8 order, matching Python sorted() code points.
    let unknown_focus: Vec<String> = options
        .focus_slices
        .iter()
        .filter(|name| !names.contains(*name))
        .map(|name| format!("'{name}'"))
        .collect();
    if !unknown_focus.is_empty() {
        return Err(format!(
            "Focus slices not present in either report: {}.",
            unknown_focus.join(", ")
        ));
    }
    let mut slice_deltas = Vec::new();
    let mut frame_deltas_all = Vec::new();
    let mut has_regression = false;

    for name in names {
        let before_payload = before_slices.get(&name);
        let after_payload = after_slices.get(&name);
        let before_pct = before_payload
            .map(|value| require_number(value, "pct", "Slice"))
            .transpose()?
            .unwrap_or(0.0);
        let after_pct = after_payload
            .map(|value| require_number(value, "pct", "Slice"))
            .transpose()?
            .unwrap_or(0.0);
        let delta_abs = finite_value(after_pct - before_pct, &name)?;
        let delta_rel = delta_rel(before_pct, after_pct);
        let before_time = match before_payload {
            Some(payload) => row_time(payload, "time_ns", "Slice")?,
            None => Some(0),
        };
        let after_time = match after_payload {
            Some(payload) => row_time(payload, "time_ns", "Slice")?,
            None => Some(0),
        };
        let delta_time = delta_time_ns(before_time, after_time, &name)?;
        let in_focus = options.focus_slices.is_empty() || options.focus_slices.contains(&name);
        let (status, is_regression) =
            row_status(delta_abs, delta_rel, delta_time, in_focus, options);
        if is_regression {
            has_regression = true;
        }

        let before_frames = before_payload
            .map(frames_by_function)
            .transpose()?
            .unwrap_or_default();
        let after_frames = after_payload
            .map(frames_by_function)
            .transpose()?
            .unwrap_or_default();
        let functions: BTreeSet<_> = before_frames
            .keys()
            .chain(after_frames.keys())
            .cloned()
            .collect();
        // Finiteness is checked while walking the sorted union so both
        // languages report the same first offender when several overflow.
        let mut frame_deltas = Vec::new();
        for function in functions {
            let before_frame_pct = finite_value(
                before_frames.get(&function).copied().unwrap_or(0.0),
                &function,
            )?;
            let after_frame_pct = finite_value(
                after_frames.get(&function).copied().unwrap_or(0.0),
                &function,
            )?;
            frame_deltas.push(json!({
                "after_pct": after_frame_pct,
                "before_pct": before_frame_pct,
                "delta_abs": finite_value(after_frame_pct - before_frame_pct, &function)?,
                "function": function,
                "slice": name,
            }));
        }
        frame_deltas.sort_by(|left, right| {
            abs_number(right, "delta_abs").total_cmp(&abs_number(left, "delta_abs"))
        });
        frame_deltas_all.extend(frame_deltas.clone());
        slice_deltas.push(json!({
            "after_pct": after_pct,
            "after_time_ns": time_json(after_time),
            "before_pct": before_pct,
            "before_time_ns": time_json(before_time),
            "delta_abs": delta_abs,
            "delta_rel": finite_json_number(delta_rel),
            "delta_time_ns": time_json(delta_time),
            "frame_deltas": frame_deltas,
            "gate_basis": gate_basis(delta_time),
            "name": name,
            "status": status,
        }));
    }

    slice_deltas.sort_by(|left, right| {
        abs_number(right, "delta_abs").total_cmp(&abs_number(left, "delta_abs"))
    });
    frame_deltas_all
        .sort_by(|left, right| number(right, "delta_abs").total_cmp(&number(left, "delta_abs")));
    let top_regressions = frame_deltas_all
        .iter()
        .filter(|item| number(item, "delta_abs") > 0.1)
        .take(10)
        .cloned()
        .collect::<Vec<_>>();
    let top_improvements = frame_deltas_all
        .iter()
        .rev()
        .filter(|item| number(item, "delta_abs") < -0.1)
        .take(10)
        .cloned()
        .collect::<Vec<_>>();

    Ok(json!({
        "after_total_ns": summary_total(after)?,
        "before_total_ns": summary_total(before)?,
        "has_regression": has_regression,
        "schema_version": COMPARE_SCHEMA_VERSION,
        "slices": slice_deltas,
        "tool": "clankerprof_compare",
        "top_improvements": top_improvements,
        "top_regressions": top_regressions,
    }))
}

fn slice_map(payload: &Value) -> Result<BTreeMap<String, Value>, String> {
    let items = payload
        .get("slices")
        .and_then(Value::as_array)
        .ok_or_else(|| "Profile comparison input must contain a slices array.".to_string())?;
    let mut result = BTreeMap::new();
    for item in items {
        if !item.is_object() {
            return Err("Slice rows must be objects.".to_string());
        }
        let name = require_name(item, "name", "Slice")?;
        if result.insert(name.clone(), item.clone()).is_some() {
            // Projections never emit duplicate top-level names; a duplicate is
            // malformed input and last-wins would make the gate order-dependent.
            return Err(format!("Duplicate Slice row '{name}' in comparison input."));
        }
    }
    Ok(result)
}

/// Frames sharing a function name are summed; iteration follows the frames
/// array in both languages, so f64 accumulation order (and byte parity) is
/// preserved. Output ordering never depends on this map's iteration order:
/// both sides walk the sorted union of function names.
fn frames_by_function(slice_payload: &Value) -> Result<BTreeMap<String, f64>, String> {
    let mut frames = BTreeMap::new();
    for item in optional_rows(slice_payload, "frames", "Slice")? {
        let function = require_name(item, "function", "Frame")?;
        let pct = require_number(item, "pct", "Frame")?;
        *frames.entry(function).or_insert(0.0) += pct;
    }
    Ok(frames)
}

fn summary_total(payload: &Value) -> Result<Value, String> {
    let summary = payload.get("summary").unwrap_or(&Value::Null);
    if !summary.is_object() {
        return Err("Report summary must be an object.".to_string());
    }
    match summary.get("total_time_ns") {
        // Valid report totals span [i64::MIN, u64::MAX] (aggregate bound), so
        // preserve the exact JSON integer instead of coercing through i64.
        Some(value) if value.is_i64() || value.is_u64() => Ok(value.clone()),
        // Absent and out-of-range values share the message because this JSON
        // parser cannot distinguish out-of-range integers from non-integers.
        _ => Err("Report summary field 'total_time_ns' must be an integer.".to_string()),
    }
}

/// Rows present in a report must carry their numeric fields; absent or
/// non-numeric is malformed input (mirrors Python `_require_number`).
/// Row-level absence (a name missing from one report entirely) is handled
/// by the callers, never by defaulting here.
fn require_number(payload: &Value, key: &str, context: &str) -> Result<f64, String> {
    payload
        .get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("{context} field '{key}' must be a number."))
}

fn require_name(payload: &Value, key: &str, context: &str) -> Result<String, String> {
    payload
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| format!("{context} rows must carry a string '{key}'."))
}

fn row_context(key: &str) -> &'static str {
    match key {
        "slices" => "Slice",
        "frames" => "Frame",
        "boundaries" => "Boundary",
        "buckets" => "Bucket",
        "categories" => "Category",
        _ => "Domain",
    }
}

/// Structural row arrays may be absent, but a present key must be an array
/// of objects — wrong shapes are malformed input, never silently empty.
fn optional_rows<'a>(
    payload: &'a Value,
    key: &str,
    context: &str,
) -> Result<Vec<&'a Value>, String> {
    let Some(raw) = payload.get(key) else {
        return Ok(Vec::new());
    };
    let Some(items) = raw.as_array() else {
        return Err(format!("{context} field '{key}' must be an array."));
    };
    for item in items {
        if !item.is_object() {
            return Err(format!("{} rows must be objects.", row_context(key)));
        }
    }
    Ok(items.iter().collect())
}

/// Read for rows this module constructed itself: delta fields are checked
/// finite before insertion (`finite_value`), so a missing or null value here
/// is an internal invariant violation, never reachable from user input —
/// defaulting it to zero would silently corrupt ranking instead.
fn number(payload: &Value, key: &str) -> f64 {
    payload
        .get(key)
        .and_then(Value::as_f64)
        .expect("compare rows carry finite numeric fields by construction")
}

fn abs_number(payload: &Value, key: &str) -> f64 {
    number(payload, key).abs()
}

fn finite_json_number(value: f64) -> Value {
    if value.is_finite() {
        json!(value)
    } else {
        Value::Null
    }
}

type BoundaryRowKey = (String, String, String);
/// (pct, absolute time): boundary rows carry their absolute time as
/// 'total_time_ns'; bucket/category/domain rows carry 'time_ns' — the exact
/// keys the render layer emits.
type BoundaryRowValue = (f64, Option<i128>);

fn insert_row(
    rows: &mut BTreeMap<BoundaryRowKey, BoundaryRowValue>,
    key: BoundaryRowKey,
    value: BoundaryRowValue,
    context: &str,
) -> Result<(), String> {
    let name = key.2.clone();
    if rows.insert(key, value).is_some() {
        // Projections never emit duplicate row names; a duplicate is malformed
        // input and last-wins would make the gate order-dependent.
        return Err(format!(
            "Duplicate {context} row '{name}' in comparison input."
        ));
    }
    Ok(())
}

fn boundary_rows(payload: &Value) -> Result<BTreeMap<BoundaryRowKey, BoundaryRowValue>, String> {
    let mut rows = BTreeMap::new();
    let boundaries = payload
        .get("boundaries")
        .and_then(Value::as_array)
        .ok_or_else(|| "Boundary comparison input must contain a boundaries array.".to_string())?;
    for boundary in boundaries {
        if !boundary.is_object() {
            return Err("Boundary rows must be objects.".to_string());
        }
        let boundary_name = require_name(boundary, "name", "Boundary")?;
        insert_row(
            &mut rows,
            (
                "boundary".to_string(),
                boundary_name.clone(),
                boundary_name.clone(),
            ),
            (
                require_number(boundary, "pct_of_profile", "Boundary")?,
                row_time(boundary, "total_time_ns", "Boundary")?,
            ),
            "Boundary",
        )?;
        for bucket in optional_rows(boundary, "buckets", "Boundary")? {
            let bucket_name = require_name(bucket, "name", "Bucket")?;
            insert_row(
                &mut rows,
                ("bucket".to_string(), boundary_name.clone(), bucket_name),
                (
                    require_number(bucket, "pct", "Bucket")?,
                    row_time(bucket, "time_ns", "Bucket")?,
                ),
                "Bucket",
            )?;
            for category in optional_rows(bucket, "categories", "Bucket")? {
                let category_name = require_name(category, "name", "Category")?;
                insert_row(
                    &mut rows,
                    ("category".to_string(), boundary_name.clone(), category_name),
                    (
                        require_number(category, "pct", "Category")?,
                        row_time(category, "time_ns", "Category")?,
                    ),
                    "Category",
                )?;
            }
        }
        for domain in optional_rows(boundary, "domains", "Boundary")? {
            let domain_name = require_name(domain, "name", "Domain")?;
            insert_row(
                &mut rows,
                ("domain".to_string(), boundary_name.clone(), domain_name),
                (
                    require_number(domain, "pct", "Domain")?,
                    row_time(domain, "time_ns", "Domain")?,
                ),
                "Domain",
            )?;
        }
    }
    Ok(rows)
}

pub fn compare_boundary_json(
    before: &Value,
    after: &Value,
    options: &CompareOptions,
) -> Result<Value, String> {
    validate_options(options)?;
    let before_rows = boundary_rows(before)?;
    let after_rows = boundary_rows(after)?;
    let keys: BTreeSet<_> = before_rows.keys().chain(after_rows.keys()).collect();
    let boundary_names: BTreeSet<&String> = keys.iter().map(|(_, boundary, _)| boundary).collect();
    // Same comma backstop as the slice path: focus values are comma-split,
    // so comma-bearing boundary names fail closed instead of gating parts.
    if !options.focus_boundaries.is_empty() {
        if let Some(comma_named) = boundary_names.iter().find(|name| name.contains(',')) {
            return Err(format!(
                "Focus filtering rejects comma-bearing row name: '{comma_named}'."
            ));
        }
    }
    let unknown_focus: Vec<String> = options
        .focus_boundaries
        .iter()
        .filter(|name| !boundary_names.contains(name))
        .map(|name| format!("'{name}'"))
        .collect();
    if !unknown_focus.is_empty() {
        return Err(format!(
            "Focus boundaries not present in either report: {}.",
            unknown_focus.join(", ")
        ));
    }
    let mut row_deltas = Vec::new();
    let mut has_regression = false;

    for key in keys {
        let (kind, boundary, name) = key;
        let (before_pct, before_time) = before_rows.get(key).copied().unwrap_or((0.0, Some(0)));
        let (after_pct, after_time) = after_rows.get(key).copied().unwrap_or((0.0, Some(0)));
        let delta_abs = finite_value(after_pct - before_pct, name)?;
        let delta_rel = delta_rel(before_pct, after_pct);
        let delta_time = delta_time_ns(before_time, after_time, name)?;
        let in_focus =
            options.focus_boundaries.is_empty() || options.focus_boundaries.contains(boundary);
        let (status, is_regression) =
            row_status(delta_abs, delta_rel, delta_time, in_focus, options);
        if is_regression {
            has_regression = true;
        }
        row_deltas.push(json!({
            "after_pct": after_pct,
            "after_time_ns": time_json(after_time),
            "before_pct": before_pct,
            "before_time_ns": time_json(before_time),
            "boundary": boundary,
            "delta_abs": delta_abs,
            "delta_rel": finite_json_number(delta_rel),
            "delta_time_ns": time_json(delta_time),
            "gate_basis": gate_basis(delta_time),
            "kind": kind,
            "name": name,
            "status": status,
        }));
    }

    row_deltas.sort_by(|left, right| {
        abs_number(right, "delta_abs").total_cmp(&abs_number(left, "delta_abs"))
    });
    let top_regressions = row_deltas
        .iter()
        .filter(|item| number(item, "delta_abs") > 0.1)
        .take(10)
        .cloned()
        .collect::<Vec<_>>();
    let mut improvements = row_deltas
        .iter()
        .filter(|item| number(item, "delta_abs") < -0.1)
        .cloned()
        .collect::<Vec<_>>();
    improvements
        .sort_by(|left, right| number(left, "delta_abs").total_cmp(&number(right, "delta_abs")));
    improvements.truncate(10);

    Ok(json!({
        "after_total_ns": summary_total(after)?,
        "before_total_ns": summary_total(before)?,
        "has_regression": has_regression,
        "projection": "boundaries",
        "rows": row_deltas,
        "schema_version": COMPARE_SCHEMA_VERSION,
        "tool": "clankerprof_compare",
        "top_improvements": improvements,
        "top_regressions": top_regressions,
    }))
}

/// A summary total's exact JSON integer plus its f64 value: the array output
/// keeps the exact integer while the mean widens to f64.
fn summary_total_pair(payload: &Value) -> Result<(Value, f64), String> {
    let value = summary_total(payload)?;
    let as_f64 = value
        .as_f64()
        .expect("summary total is an i64/u64 integer by construction");
    Ok((value, as_f64))
}

/// Aggregate n>=2 paired slice runs. n==1 is handled by `compare_runs_json`
/// delegating to the single-run path, so this is only reached for n>=2.
pub fn compare_slice_runs_json(
    befores: &[Value],
    afters: &[Value],
    options: &CompareOptions,
) -> Result<Value, String> {
    validate_options(options)?;
    let run_count = befores.len();
    let before_maps: Vec<BTreeMap<String, Value>> =
        befores.iter().map(slice_map).collect::<Result<_, _>>()?;
    let after_maps: Vec<BTreeMap<String, Value>> =
        afters.iter().map(slice_map).collect::<Result<_, _>>()?;
    let names: BTreeSet<String> = before_maps
        .iter()
        .chain(after_maps.iter())
        .flat_map(|run| run.keys().cloned())
        .collect();
    if !options.focus_slices.is_empty() {
        if let Some(comma_named) = names.iter().find(|name| name.contains(',')) {
            return Err(format!(
                "Focus filtering rejects comma-bearing row name: '{comma_named}'."
            ));
        }
    }
    let unknown_focus: Vec<String> = options
        .focus_slices
        .iter()
        .filter(|name| !names.contains(*name))
        .map(|name| format!("'{name}'"))
        .collect();
    if !unknown_focus.is_empty() {
        return Err(format!(
            "Focus slices not present in either report: {}.",
            unknown_focus.join(", ")
        ));
    }

    let mut slice_deltas = Vec::new();
    let mut frame_deltas_all = Vec::new();
    let mut has_regression = false;

    for name in &names {
        let mut before_pcts = Vec::with_capacity(run_count);
        let mut after_pcts = Vec::with_capacity(run_count);
        let mut deltas = Vec::with_capacity(run_count);
        let mut before_times: Vec<Option<i128>> = Vec::with_capacity(run_count);
        let mut after_times: Vec<Option<i128>> = Vec::with_capacity(run_count);
        let mut before_frame_sums: BTreeMap<String, f64> = BTreeMap::new();
        let mut after_frame_sums: BTreeMap<String, f64> = BTreeMap::new();
        let mut frame_functions: BTreeSet<String> = BTreeSet::new();
        for run in 0..run_count {
            let before_payload = before_maps[run].get(name);
            let after_payload = after_maps[run].get(name);
            let before_pct = before_payload
                .map(|value| require_number(value, "pct", "Slice"))
                .transpose()?
                .unwrap_or(0.0);
            let after_pct = after_payload
                .map(|value| require_number(value, "pct", "Slice"))
                .transpose()?
                .unwrap_or(0.0);
            before_pcts.push(before_pct);
            after_pcts.push(after_pct);
            deltas.push(finite_value(after_pct - before_pct, name)?);
            before_times.push(match before_payload {
                Some(payload) => row_time(payload, "time_ns", "Slice")?,
                None => Some(0),
            });
            after_times.push(match after_payload {
                Some(payload) => row_time(payload, "time_ns", "Slice")?,
                None => Some(0),
            });
            if let Some(payload) = before_payload {
                for (function, pct) in frames_by_function(payload)? {
                    *before_frame_sums.entry(function.clone()).or_insert(0.0) += pct;
                    frame_functions.insert(function);
                }
            }
            if let Some(payload) = after_payload {
                for (function, pct) in frames_by_function(payload)? {
                    *after_frame_sums.entry(function.clone()).or_insert(0.0) += pct;
                    frame_functions.insert(function);
                }
            }
        }

        let mean_before = mean(&before_pcts);
        let mean_after = mean(&after_pcts);
        let delta_abs = finite_value(mean(&deltas), name)?;
        let delta_rel = delta_rel(mean_before, mean_after);
        let delta_time = run_time_delta_mean(&before_times, &after_times);
        let (mean_delta, std_delta, t_stat, significant) = paired_stat(&deltas);
        let in_focus = options.focus_slices.is_empty() || options.focus_slices.contains(name);
        let (status, is_regression) = multi_run_status(
            delta_abs,
            delta_rel,
            delta_time,
            in_focus,
            significant,
            options,
        );
        if is_regression {
            has_regression = true;
        }

        let mut frame_deltas = Vec::new();
        for function in &frame_functions {
            let before_frame_pct = finite_value(
                before_frame_sums.get(function).copied().unwrap_or(0.0) / run_count as f64,
                function,
            )?;
            let after_frame_pct = finite_value(
                after_frame_sums.get(function).copied().unwrap_or(0.0) / run_count as f64,
                function,
            )?;
            frame_deltas.push(json!({
                "after_pct": after_frame_pct,
                "before_pct": before_frame_pct,
                "delta_abs": finite_value(after_frame_pct - before_frame_pct, function)?,
                "function": function,
                "slice": name,
            }));
        }
        frame_deltas.sort_by(|left, right| {
            abs_number(right, "delta_abs").total_cmp(&abs_number(left, "delta_abs"))
        });
        frame_deltas_all.extend(frame_deltas.clone());
        slice_deltas.push(json!({
            "after_pct": mean_after,
            "after_time_ns": mean_time_json(mean_time(&after_times)),
            "before_pct": mean_before,
            "before_time_ns": mean_time_json(mean_time(&before_times)),
            "delta_abs": delta_abs,
            "delta_rel": finite_json_number(delta_rel),
            "delta_time_ns": mean_time_json(delta_time),
            "frame_deltas": frame_deltas,
            "gate_basis": gate_basis_multi(delta_time),
            "name": name,
            "paired": paired_block(run_count, mean_delta, std_delta, t_stat, significant),
            "status": status,
        }));
    }

    slice_deltas.sort_by(|left, right| {
        abs_number(right, "delta_abs").total_cmp(&abs_number(left, "delta_abs"))
    });
    frame_deltas_all
        .sort_by(|left, right| number(right, "delta_abs").total_cmp(&number(left, "delta_abs")));
    let top_regressions = frame_deltas_all
        .iter()
        .filter(|item| number(item, "delta_abs") > 0.1)
        .take(10)
        .cloned()
        .collect::<Vec<_>>();
    let top_improvements = frame_deltas_all
        .iter()
        .rev()
        .filter(|item| number(item, "delta_abs") < -0.1)
        .take(10)
        .cloned()
        .collect::<Vec<_>>();

    let before_pairs: Vec<(Value, f64)> = befores
        .iter()
        .map(summary_total_pair)
        .collect::<Result<_, _>>()?;
    let after_pairs: Vec<(Value, f64)> = afters
        .iter()
        .map(summary_total_pair)
        .collect::<Result<_, _>>()?;
    let before_runs: Vec<Value> = before_pairs
        .iter()
        .map(|(value, _)| value.clone())
        .collect();
    let after_runs: Vec<Value> = after_pairs.iter().map(|(value, _)| value.clone()).collect();
    let before_mean = mean(&before_pairs.iter().map(|(_, f)| *f).collect::<Vec<_>>());
    let after_mean = mean(&after_pairs.iter().map(|(_, f)| *f).collect::<Vec<_>>());

    Ok(json!({
        "after_total_ns": after_mean,
        "after_total_ns_runs": after_runs,
        "before_total_ns": before_mean,
        "before_total_ns_runs": before_runs,
        "has_regression": has_regression,
        "runs": run_count,
        "schema_version": COMPARE_SCHEMA_VERSION,
        "slices": slice_deltas,
        "tool": "clankerprof_compare",
        "top_improvements": top_improvements,
        "top_regressions": top_regressions,
    }))
}

/// Aggregate n>=2 paired boundary runs. Only reached for n>=2.
pub fn compare_boundary_runs_json(
    befores: &[Value],
    afters: &[Value],
    options: &CompareOptions,
) -> Result<Value, String> {
    validate_options(options)?;
    let run_count = befores.len();
    let before_run_rows: Vec<BTreeMap<BoundaryRowKey, BoundaryRowValue>> = befores
        .iter()
        .map(boundary_rows)
        .collect::<Result<_, _>>()?;
    let after_run_rows: Vec<BTreeMap<BoundaryRowKey, BoundaryRowValue>> =
        afters.iter().map(boundary_rows).collect::<Result<_, _>>()?;
    let keys: BTreeSet<BoundaryRowKey> = before_run_rows
        .iter()
        .chain(after_run_rows.iter())
        .flat_map(|run| run.keys().cloned())
        .collect();
    let boundary_names: BTreeSet<&String> = keys.iter().map(|(_, boundary, _)| boundary).collect();
    if !options.focus_boundaries.is_empty() {
        if let Some(comma_named) = boundary_names.iter().find(|name| name.contains(',')) {
            return Err(format!(
                "Focus filtering rejects comma-bearing row name: '{comma_named}'."
            ));
        }
    }
    let unknown_focus: Vec<String> = options
        .focus_boundaries
        .iter()
        .filter(|name| !boundary_names.contains(name))
        .map(|name| format!("'{name}'"))
        .collect();
    if !unknown_focus.is_empty() {
        return Err(format!(
            "Focus boundaries not present in either report: {}.",
            unknown_focus.join(", ")
        ));
    }

    let mut row_deltas = Vec::new();
    let mut has_regression = false;

    for key in &keys {
        let (kind, boundary, name) = key;
        let mut before_pcts = Vec::with_capacity(run_count);
        let mut after_pcts = Vec::with_capacity(run_count);
        let mut deltas = Vec::with_capacity(run_count);
        let mut before_times: Vec<Option<i128>> = Vec::with_capacity(run_count);
        let mut after_times: Vec<Option<i128>> = Vec::with_capacity(run_count);
        for run in 0..run_count {
            let (before_pct, before_time) = before_run_rows[run]
                .get(key)
                .copied()
                .unwrap_or((0.0, Some(0)));
            let (after_pct, after_time) = after_run_rows[run]
                .get(key)
                .copied()
                .unwrap_or((0.0, Some(0)));
            before_pcts.push(before_pct);
            after_pcts.push(after_pct);
            deltas.push(finite_value(after_pct - before_pct, name)?);
            before_times.push(before_time);
            after_times.push(after_time);
        }

        let mean_before = mean(&before_pcts);
        let mean_after = mean(&after_pcts);
        let delta_abs = finite_value(mean(&deltas), name)?;
        let delta_rel = delta_rel(mean_before, mean_after);
        let delta_time = run_time_delta_mean(&before_times, &after_times);
        let (mean_delta, std_delta, t_stat, significant) = paired_stat(&deltas);
        let in_focus =
            options.focus_boundaries.is_empty() || options.focus_boundaries.contains(boundary);
        let (status, is_regression) = multi_run_status(
            delta_abs,
            delta_rel,
            delta_time,
            in_focus,
            significant,
            options,
        );
        if is_regression {
            has_regression = true;
        }
        row_deltas.push(json!({
            "after_pct": mean_after,
            "after_time_ns": mean_time_json(mean_time(&after_times)),
            "before_pct": mean_before,
            "before_time_ns": mean_time_json(mean_time(&before_times)),
            "boundary": boundary,
            "delta_abs": delta_abs,
            "delta_rel": finite_json_number(delta_rel),
            "delta_time_ns": mean_time_json(delta_time),
            "gate_basis": gate_basis_multi(delta_time),
            "kind": kind,
            "name": name,
            "paired": paired_block(run_count, mean_delta, std_delta, t_stat, significant),
            "status": status,
        }));
    }

    row_deltas.sort_by(|left, right| {
        abs_number(right, "delta_abs").total_cmp(&abs_number(left, "delta_abs"))
    });
    let top_regressions = row_deltas
        .iter()
        .filter(|item| number(item, "delta_abs") > 0.1)
        .take(10)
        .cloned()
        .collect::<Vec<_>>();
    let mut improvements = row_deltas
        .iter()
        .filter(|item| number(item, "delta_abs") < -0.1)
        .cloned()
        .collect::<Vec<_>>();
    improvements
        .sort_by(|left, right| number(left, "delta_abs").total_cmp(&number(right, "delta_abs")));
    improvements.truncate(10);

    let before_pairs: Vec<(Value, f64)> = befores
        .iter()
        .map(summary_total_pair)
        .collect::<Result<_, _>>()?;
    let after_pairs: Vec<(Value, f64)> = afters
        .iter()
        .map(summary_total_pair)
        .collect::<Result<_, _>>()?;
    let before_runs: Vec<Value> = before_pairs
        .iter()
        .map(|(value, _)| value.clone())
        .collect();
    let after_runs: Vec<Value> = after_pairs.iter().map(|(value, _)| value.clone()).collect();
    let before_mean = mean(&before_pairs.iter().map(|(_, f)| *f).collect::<Vec<_>>());
    let after_mean = mean(&after_pairs.iter().map(|(_, f)| *f).collect::<Vec<_>>());

    Ok(json!({
        "after_total_ns": after_mean,
        "after_total_ns_runs": after_runs,
        "before_total_ns": before_mean,
        "before_total_ns_runs": before_runs,
        "has_regression": has_regression,
        "projection": "boundaries",
        "rows": row_deltas,
        "runs": run_count,
        "schema_version": COMPARE_SCHEMA_VERSION,
        "tool": "clankerprof_compare",
        "top_improvements": improvements,
        "top_regressions": top_regressions,
    }))
}

/// Aggregate one or more paired before/after runs (mirrors Python
/// `compare_runs_json`). `n == 1` is byte-identical to the single-run
/// `compare_json` verdict so the byte-parity flag matrix is unaffected;
/// `n >= 2` aggregates with a one-sided paired Student t significance gate.
pub fn compare_runs_json(
    befores: &[Value],
    afters: &[Value],
    options: &CompareOptions,
) -> Result<Value, String> {
    if befores.is_empty() || befores.len() != afters.len() {
        return Err(RUN_COUNT_MESSAGE.to_string());
    }
    if befores.len() == 1 {
        return compare_json(&befores[0], &afters[0], options);
    }
    let tools: BTreeSet<Option<&str>> = befores
        .iter()
        .chain(afters.iter())
        .map(|report| report.get("tool").and_then(Value::as_str))
        .collect();
    if tools.len() != 1 {
        return Err("Compare inputs must use the same clankerprof projection.".to_string());
    }
    match tools.into_iter().next().flatten() {
        Some("clankerprof_boundaries") => compare_boundary_runs_json(befores, afters, options),
        Some("clankerprof_slices") => compare_slice_runs_json(befores, afters, options),
        other => Err(format!(
            "Compare inputs must be clankerprof_slices or clankerprof_boundaries reports; got tool {other:?}."
        )),
    }
}

/// Machine-line prefixes for the goalloop conduit (mirror the Python
/// `GOALLOOP_METRICS_LINE_PREFIX` / `GOALLOOP_EVIDENCE_LINE_PREFIX`): the
/// metrics line is the adapter-facing contract, and the evidence envelope is
/// parsed by the adapter into the observation's evidence_metadata under the
/// designated `clankerprof_compare` key (also exactly one line across gates).
pub const GOALLOOP_METRICS_LINE_PREFIX: &str = "GOALLOOP_METRICS=";
pub const GOALLOOP_EVIDENCE_LINE_PREFIX: &str = "GOALLOOP_EVIDENCE=";

/// Flattened per-row absolute deltas: at most this many resolvable rows,
/// ranked by |delta_time_ns| descending (ties by row id ascending).
/// Flattening is mandatory: eval-result raw_metrics values must be scalars,
/// never objects.
const METRICS_ROW_CAP: usize = 8;
/// Evidence rows ride the verdict's own |delta_abs|-descending order.
const EVIDENCE_ROW_CAP: usize = 32;

fn verdict_rows(payload: &Value) -> &[Value] {
    let key = if payload.get("projection").and_then(Value::as_str) == Some("boundaries") {
        "rows"
    } else {
        "slices"
    };
    payload
        .get(key)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

/// Stable row id: the slice name, or `<kind>/<boundary>/<name>` for
/// boundary-projection rows (mirrors Python `_row_identity`).
fn row_identity(row: &Value) -> String {
    let name = row.get("name").and_then(Value::as_str).unwrap_or_default();
    match row.get("kind").and_then(Value::as_str) {
        Some(kind) => {
            let boundary = row
                .get("boundary")
                .and_then(Value::as_str)
                .unwrap_or_default();
            format!("{kind}/{boundary}/{name}")
        }
        None => name.to_string(),
    }
}

/// Exact integer |delta_time_ns| magnitude when the value is a JSON integer
/// (u64 covers the full aggregate range), None for the multi-run f64 means.
fn integer_magnitude(value: &Value) -> Option<u64> {
    if let Some(number) = value.as_i64() {
        return Some(number.unsigned_abs());
    }
    value.as_u64()
}

/// |delta_time_ns| ordering, matching Python's exact-int / finite-f64 keys: a
/// payload never mixes the two (single-run deltas are integers, multi-run
/// means are floats), and integer magnitudes are never squeezed through f64.
fn magnitude_cmp(left: &Value, right: &Value) -> std::cmp::Ordering {
    match (integer_magnitude(left), integer_magnitude(right)) {
        (Some(left_int), Some(right_int)) => left_int.cmp(&right_int),
        _ => {
            let left_abs = left.as_f64().unwrap_or(0.0).abs();
            let right_abs = right.as_f64().unwrap_or(0.0).abs();
            left_abs
                .partial_cmp(&right_abs)
                .unwrap_or(std::cmp::Ordering::Equal)
        }
    }
}

/// Render the `GOALLOOP_METRICS=` machine line for a compare verdict
/// (byte-identical to Python `goalloop_metrics_line`). `delta_perf` is
/// `(before_total - after_total) / before_total` (0.0 when the before total
/// is zero) — positive means the profile got FASTER — and `utility` repeats
/// it explicitly; `peak_vram_mb` is intentionally omitted (the adapter
/// defaults it). Per-row absolute deltas flatten to scalar
/// `delta_time_ns:<row-id>` keys because eval-result raw_metrics values must
/// be scalars, never objects.
pub fn goalloop_metrics_line(payload: &Value) -> String {
    let before_total = payload
        .get("before_total_ns")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let after_total = payload
        .get("after_total_ns")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let delta_perf = if before_total == 0.0 {
        0.0
    } else {
        (before_total - after_total) / before_total
    };
    let rows = verdict_rows(payload);
    let count_status = |status: &str| -> u64 {
        rows.iter()
            .filter(|row| row.get("status").and_then(Value::as_str) == Some(status))
            .count() as u64
    };
    let mut metrics = serde_json::Map::new();
    metrics.insert(
        "after_total_ns".to_string(),
        payload["after_total_ns"].clone(),
    );
    metrics.insert(
        "before_total_ns".to_string(),
        payload["before_total_ns"].clone(),
    );
    metrics.insert(
        "compare_schema_version".to_string(),
        payload["schema_version"].clone(),
    );
    metrics.insert("delta_perf".to_string(), json!(delta_perf));
    metrics.insert(
        "has_regression".to_string(),
        payload["has_regression"].clone(),
    );
    metrics.insert(
        "improved_rows".to_string(),
        json!(count_status("improvement")),
    );
    metrics.insert(
        "regressed_rows".to_string(),
        json!(count_status("regression")),
    );
    metrics.insert("utility".to_string(), json!(delta_perf));
    let mut resolvable: Vec<(&Value, String)> = rows
        .iter()
        .filter(|row| !row["delta_time_ns"].is_null())
        .map(|row| (row, row_identity(row)))
        .collect();
    // Stable sort with the same input order as Python keeps ties byte-stable.
    resolvable.sort_by(|left, right| {
        magnitude_cmp(&right.0["delta_time_ns"], &left.0["delta_time_ns"])
            .then_with(|| left.1.cmp(&right.1))
    });
    for (row, identity) in resolvable.into_iter().take(METRICS_ROW_CAP) {
        metrics.insert(
            format!("delta_time_ns:{identity}"),
            row["delta_time_ns"].clone(),
        );
    }
    format!(
        "{GOALLOOP_METRICS_LINE_PREFIX}{}",
        crate::pyjson::dumps_compact(&Value::Object(metrics))
    )
}

/// Render the `GOALLOOP_EVIDENCE=` machine line (byte-identical to Python
/// `goalloop_evidence_line`): a compact envelope of the verdict's top rows
/// (the verdict's own |delta_abs|-descending order) plus the thresholds the
/// gate ran with.
pub fn goalloop_evidence_line(payload: &Value, options: &CompareOptions) -> String {
    let is_boundaries = payload.get("projection").and_then(Value::as_str) == Some("boundaries");
    let mut evidence_rows: Vec<Value> = Vec::new();
    for row in verdict_rows(payload).iter().take(EVIDENCE_ROW_CAP) {
        let mut entry = serde_json::Map::new();
        for key in [
            "after_pct",
            "before_pct",
            "delta_abs",
            "delta_time_ns",
            "gate_basis",
            "name",
            "status",
        ] {
            entry.insert(key.to_string(), row[key].clone());
        }
        if is_boundaries {
            entry.insert("boundary".to_string(), row["boundary"].clone());
            entry.insert("kind".to_string(), row["kind"].clone());
        }
        if let Some(paired) = row.get("paired") {
            entry.insert("paired".to_string(), paired.clone());
        }
        evidence_rows.push(Value::Object(entry));
    }
    let envelope = json!({
        "clankerprof_compare": {
            "after_total_ns": payload["after_total_ns"].clone(),
            "before_total_ns": payload["before_total_ns"].clone(),
            "has_regression": payload["has_regression"].clone(),
            "options": {
                "threshold_abs": options.threshold_abs,
                "threshold_rel": options.threshold_rel,
                "threshold_time_ns": options.threshold_time_ns,
            },
            "projection": if is_boundaries { "boundaries" } else { "slices" },
            "rows": evidence_rows,
            "schema_version": payload["schema_version"].clone(),
        }
    });
    format!(
        "{GOALLOOP_EVIDENCE_LINE_PREFIX}{}",
        crate::pyjson::dumps_compact(&envelope)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slice_report(slices: Value) -> Value {
        json!({
            "tool": "clankerprof_slices",
            "summary": {"total_time_ns": 100},
            "slices": slices,
        })
    }

    #[test]
    fn missing_row_arrays_are_validation_errors() {
        let report = slice_report(json!([]));
        let truncated = json!({"tool": "clankerprof_slices"});
        let error = compare_slice_json(&truncated, &report, &CompareOptions::default())
            .expect_err("missing slices array must be rejected");
        assert!(error.contains("must contain a slices array"));
        let boundary_truncated = json!({"tool": "clankerprof_boundaries"});
        let error = compare_boundary_json(
            &boundary_truncated,
            &boundary_truncated,
            &CompareOptions::default(),
        )
        .expect_err("missing boundaries array must be rejected");
        assert!(error.contains("must contain a boundaries array"));
    }

    #[test]
    fn non_numeric_fields_are_validation_errors() {
        let good = slice_report(json!([{"name": "A", "pct": 10.0, "frames": []}]));
        let bad_pct = slice_report(json!([{"name": "A", "pct": "not-a-number"}]));
        let error = compare_slice_json(&good, &bad_pct, &CompareOptions::default())
            .expect_err("non-numeric pct must be rejected");
        assert_eq!(error, "Slice field 'pct' must be a number.");
        let bad_frame = slice_report(
            json!([{"name": "A", "pct": 10.0, "frames": [{"function": "f", "pct": true}]}]),
        );
        let error = compare_slice_json(&good, &bad_frame, &CompareOptions::default())
            .expect_err("non-numeric frame pct must be rejected");
        assert_eq!(error, "Frame field 'pct' must be a number.");
        let bad_total = json!({
            "tool": "clankerprof_slices",
            "summary": {"total_time_ns": "later"},
            "slices": [],
        });
        let error = compare_slice_json(&bad_total, &good, &CompareOptions::default())
            .expect_err("non-integer summary total must be rejected");
        assert_eq!(
            error,
            "Report summary field 'total_time_ns' must be an integer."
        );
    }

    #[test]
    fn non_finite_or_negative_thresholds_are_validation_errors() {
        let report = slice_report(json!([]));
        for threshold in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, -0.001] {
            let options = CompareOptions {
                threshold_abs: threshold,
                ..CompareOptions::default()
            };
            let error = compare_slice_json(&report, &report, &options)
                .expect_err("bad threshold must be rejected");
            assert_eq!(
                error,
                "Compare thresholds must be finite, non-negative numbers."
            );
            let options = CompareOptions {
                threshold_rel: threshold,
                ..CompareOptions::default()
            };
            compare_boundary_json(
                &json!({"tool": "clankerprof_boundaries", "boundaries": []}),
                &json!({"tool": "clankerprof_boundaries", "boundaries": []}),
                &options,
            )
            .expect_err("bad threshold must be rejected");
        }
        // Zero thresholds stay legal: gating uses strict `>`, so identical
        // reports never regress at zero.
        let identical = slice_report(json!([{"name": "A", "pct": 10.0}]));
        let zero = CompareOptions {
            threshold_abs: 0.0,
            threshold_rel: 0.0,
            ..CompareOptions::default()
        };
        let compared =
            compare_slice_json(&identical, &identical, &zero).expect("zero thresholds are legal");
        assert_eq!(compared["has_regression"], json!(false));
    }

    #[test]
    fn present_null_row_arrays_are_validation_errors() {
        let good = slice_report(json!([{"name": "hot", "pct": 10.0, "frames": []}]));
        let nulled = slice_report(json!([{"name": "hot", "pct": 10.0, "frames": null}]));
        let error = compare_slice_json(&good, &nulled, &CompareOptions::default())
            .expect_err("present null frames must fail");
        assert_eq!(error, "Slice field 'frames' must be an array.");
        let boundary_nulled = json!({
            "tool": "clankerprof_boundaries",
            "summary": {"total_time_ns": 100},
            "boundaries": [{"name": "B", "pct_of_profile": 40.0, "buckets": null}],
        });
        let error = compare_boundary_json(
            &boundary_nulled,
            &boundary_nulled,
            &CompareOptions::default(),
        )
        .expect_err("present null buckets must fail");
        assert_eq!(error, "Boundary field 'buckets' must be an array.");
    }

    #[test]
    fn non_finite_derived_values_fail_closed() {
        // Duplicate-frame summation overflow.
        let before = slice_report(json!([{"name": "A", "pct": 10.0, "frames": []}]));
        let after = slice_report(json!([{"name": "A", "pct": 10.0, "frames": [
            {"function": "f", "pct": 1e308},
            {"function": "f", "pct": 1e308},
        ]}]));
        let error = compare_slice_json(&before, &after, &CompareOptions::default())
            .expect_err("overflowing frame sum must fail");
        assert_eq!(error, "Compare values for 'f' are not finite.");
        // Slice-level delta subtraction overflow.
        let low = slice_report(json!([{"name": "A", "pct": -1e308}]));
        let high = slice_report(json!([{"name": "A", "pct": 1e308}]));
        let error = compare_slice_json(&low, &high, &CompareOptions::default())
            .expect_err("overflowing slice delta must fail");
        assert_eq!(error, "Compare values for 'A' are not finite.");
    }

    #[test]
    fn duplicate_function_frames_aggregate_instead_of_overwrite() {
        let before = slice_report(json!([{"name": "A", "pct": 30.0, "frames": [
            {"function": "f", "filename": "/one", "pct": 10.0},
            {"function": "f", "filename": "/two", "pct": 15.0},
            {"function": "g", "filename": "/g", "pct": 5.0},
        ]}]));
        let after = slice_report(json!([{"name": "A", "pct": 30.0, "frames": [
            {"function": "f", "filename": "/one", "pct": 15.0},
            {"function": "f", "filename": "/two", "pct": 15.0},
            {"function": "g", "filename": "/g", "pct": 0.0},
        ]}]));
        let compared = compare_slice_json(&before, &after, &CompareOptions::default())
            .expect("valid reports compare");
        let deltas = compared["slices"][0]["frame_deltas"]
            .as_array()
            .expect("frame deltas");
        let f_row = deltas
            .iter()
            .find(|row| row["function"] == "f")
            .expect("aggregated f row");
        assert_eq!(f_row["before_pct"], json!(25.0));
        assert_eq!(f_row["after_pct"], json!(30.0));
        assert_eq!(f_row["delta_abs"], json!(5.0));
        let regressions = compared["top_regressions"]
            .as_array()
            .expect("top regressions");
        assert!(regressions.iter().any(|row| row["function"] == "f"));
    }

    #[test]
    fn present_rows_missing_fields_fail_closed() {
        let good = slice_report(json!([{"name": "hot", "pct": 10.0, "frames": []}]));
        let cases = [
            (
                slice_report(json!([{"name": "hot"}])),
                "Slice field 'pct' must be a number.",
            ),
            (
                slice_report(json!([{"pct": 10.0}])),
                "Slice rows must carry a string 'name'.",
            ),
            (slice_report(json!(["hot"])), "Slice rows must be objects."),
            (
                slice_report(json!([{"name": "hot", "pct": 10.0, "frames": "junk"}])),
                "Slice field 'frames' must be an array.",
            ),
            (
                slice_report(json!([{"name": "hot", "pct": 10.0, "frames": [{"pct": 1.0}]}])),
                "Frame rows must carry a string 'function'.",
            ),
        ];
        for (after, message) in cases {
            let error = compare_slice_json(&good, &after, &CompareOptions::default())
                .expect_err("malformed row must fail");
            assert_eq!(error, message);
        }
    }

    #[test]
    fn reports_require_summary_totals() {
        let good = slice_report(json!([{"name": "hot", "pct": 10.0}]));
        let mut missing_summary = good.clone();
        missing_summary
            .as_object_mut()
            .expect("report object")
            .remove("summary");
        let error = compare_slice_json(&missing_summary, &good, &CompareOptions::default())
            .expect_err("missing summary must fail");
        assert_eq!(error, "Report summary must be an object.");
        let mut empty_summary = good.clone();
        empty_summary["summary"] = json!({});
        let error = compare_slice_json(&empty_summary, &good, &CompareOptions::default())
            .expect_err("missing total must fail");
        assert_eq!(
            error,
            "Report summary field 'total_time_ns' must be an integer."
        );
    }

    #[test]
    fn signed_rows_gate_on_relative_increase() {
        let before = slice_report(json!([{"name": "negative", "pct": -10.0, "frames": []}]));
        let after = slice_report(json!([{"name": "negative", "pct": -5.0, "frames": []}]));
        let compared = compare_slice_json(&before, &after, &CompareOptions::default())
            .expect("signed rows compare");
        assert_eq!(compared["slices"][0]["delta_rel"], json!(50.0));
        assert_eq!(compared["slices"][0]["status"], json!("regression"));
        assert_eq!(compared["has_regression"], json!(true));
        // Zero baseline: unbounded improvement serializes delta_rel as null.
        let empty = slice_report(json!([]));
        let credit = slice_report(json!([{"name": "credit", "pct": -5.0, "frames": []}]));
        let improved = compare_slice_json(&empty, &credit, &CompareOptions::default())
            .expect("new negative rows compare");
        assert_eq!(improved["slices"][0]["delta_rel"], Value::Null);
        assert_eq!(improved["slices"][0]["status"], json!("improvement"));
    }

    #[test]
    fn duplicate_rows_are_validation_errors() {
        let clean = slice_report(json!([{"name": "hot", "pct": 10.0, "frames": []}]));
        let duplicated = slice_report(json!([
            {"name": "hot", "pct": 30.0, "frames": []},
            {"name": "hot", "pct": 10.0, "frames": []},
        ]));
        let error = compare_slice_json(&clean, &duplicated, &CompareOptions::default())
            .expect_err("duplicate slice rows must be rejected");
        assert_eq!(error, "Duplicate Slice row 'hot' in comparison input.");
        let boundary = json!({
            "tool": "clankerprof_boundaries",
            "summary": {"total_time_ns": 100},
            "boundaries": [
                {"name": "web", "pct_of_profile": 10.0},
                {"name": "web", "pct_of_profile": 30.0},
            ],
        });
        let error = compare_boundary_json(&boundary, &boundary, &CompareOptions::default())
            .expect_err("duplicate boundary rows must be rejected");
        assert_eq!(error, "Duplicate Boundary row 'web' in comparison input.");
    }

    #[test]
    fn row_absence_keeps_new_and_removed_semantics() {
        let good = slice_report(json!([{"name": "hot", "pct": 10.0, "frames": []}]));
        let empty = slice_report(json!([]));
        let compared = compare_slice_json(&good, &empty, &CompareOptions::default())
            .expect("row absence stays legal");
        assert_eq!(compared["slices"][0]["before_pct"], json!(10.0));
        assert_eq!(compared["slices"][0]["after_pct"], json!(0.0));
    }

    fn timed_report(total: u64, slices: Value) -> Value {
        json!({
            "tool": "clankerprof_slices",
            "summary": {"total_time_ns": total},
            "slices": slices,
        })
    }

    #[test]
    fn absolute_speedup_is_not_a_regression() {
        // The verifier probe: everything absolutely faster, app share rises
        // 50% -> 60%. The dual-axis gate must not flag it.
        let before = timed_report(
            10_000_000_000,
            json!([
                {"name": "app", "pct": 50.0, "time_ns": 5_000_000_000_u64},
                {"name": "other", "pct": 50.0, "time_ns": 5_000_000_000_u64},
            ]),
        );
        let after = timed_report(
            5_000_000_000,
            json!([
                {"name": "app", "pct": 60.0, "time_ns": 3_000_000_000_u64},
                {"name": "other", "pct": 40.0, "time_ns": 2_000_000_000_u64},
            ]),
        );
        let compared = compare_slice_json(&before, &after, &CompareOptions::default())
            .expect("timed reports compare");
        assert_eq!(compared["has_regression"], json!(false));
        assert_eq!(compared["schema_version"], json!(COMPARE_SCHEMA_VERSION));
        let app = compared["slices"]
            .as_array()
            .expect("slice rows")
            .iter()
            .find(|row| row["name"] == "app")
            .expect("app row")
            .clone();
        assert_eq!(app["status"], json!("stable"));
        assert_eq!(app["gate_basis"], json!("share_and_time"));
        assert_eq!(app["delta_time_ns"], json!(-2_000_000_000_i64));
        assert_eq!(app["before_time_ns"], json!(5_000_000_000_u64));
        assert_eq!(app["after_time_ns"], json!(3_000_000_000_u64));
        // Both axes regressing still gates.
        let slower = timed_report(
            12_000_000_000,
            json!([
                {"name": "app", "pct": 60.0, "time_ns": 7_200_000_000_u64},
                {"name": "other", "pct": 40.0, "time_ns": 4_800_000_000_u64},
            ]),
        );
        let regressed = compare_slice_json(&before, &slower, &CompareOptions::default())
            .expect("timed reports compare");
        assert_eq!(regressed["has_regression"], json!(true));
    }

    #[test]
    fn share_only_rows_keep_legacy_gate() {
        let before = slice_report(json!([{"name": "hot", "pct": 10.0, "frames": []}]));
        let after = slice_report(json!([{"name": "hot", "pct": 50.0, "frames": []}]));
        let compared = compare_slice_json(&before, &after, &CompareOptions::default())
            .expect("share-only rows compare");
        assert_eq!(compared["has_regression"], json!(true));
        assert_eq!(compared["slices"][0]["gate_basis"], json!("share_only"));
        assert_eq!(compared["slices"][0]["delta_time_ns"], Value::Null);
        assert_eq!(compared["slices"][0]["before_time_ns"], Value::Null);
    }

    #[test]
    fn time_fields_must_be_integers() {
        let good = timed_report(100, json!([{"name": "hot", "pct": 10.0, "time_ns": 10}]));
        for bad_time in [json!(10.5), json!(true), json!("10"), json!(1e30)] {
            let bad = timed_report(
                100,
                json!([{"name": "hot", "pct": 10.0, "time_ns": bad_time}]),
            );
            let error = compare_slice_json(&good, &bad, &CompareOptions::default())
                .expect_err("non-integer time_ns must be rejected");
            assert_eq!(error, "Slice field 'time_ns' must be an integer.");
        }
        let boundary_bad = json!({
            "tool": "clankerprof_boundaries",
            "summary": {"total_time_ns": 100},
            "boundaries": [{"name": "B", "pct_of_profile": 40.0, "total_time_ns": 1.5}],
        });
        let error = compare_boundary_json(&boundary_bad, &boundary_bad, &CompareOptions::default())
            .expect_err("non-integer total_time_ns must be rejected");
        assert_eq!(error, "Boundary field 'total_time_ns' must be an integer.");
    }

    #[test]
    fn time_deltas_beyond_the_aggregate_bound_fail_closed() {
        let low = timed_report(
            100,
            json!([{"name": "hot", "pct": 10.0, "time_ns": i64::MIN}]),
        );
        let high = timed_report(
            100,
            json!([{"name": "hot", "pct": 10.0, "time_ns": u64::MAX}]),
        );
        let error = compare_slice_json(&low, &high, &CompareOptions::default())
            .expect_err("out-of-bound delta must fail closed");
        assert_eq!(
            error,
            "Compare time delta for 'hot' exceeds the aggregate bound."
        );
    }

    #[test]
    fn negative_time_thresholds_are_validation_errors() {
        let report = slice_report(json!([]));
        let options = CompareOptions {
            threshold_time_ns: -1,
            ..CompareOptions::default()
        };
        let error = compare_slice_json(&report, &report, &options)
            .expect_err("negative time threshold must be rejected");
        assert_eq!(
            error,
            "Compare time threshold must be a non-negative integer."
        );
    }

    #[test]
    fn time_threshold_requires_strictly_greater_deltas() {
        let before = timed_report(100, json!([{"name": "hot", "pct": 10.0, "time_ns": 10}]));
        let after = timed_report(100, json!([{"name": "hot", "pct": 50.0, "time_ns": 15}]));
        let at_threshold = CompareOptions {
            threshold_time_ns: 5,
            ..CompareOptions::default()
        };
        let compared =
            compare_slice_json(&before, &after, &at_threshold).expect("threshold compare");
        assert_eq!(compared["has_regression"], json!(false));
        let below_threshold = CompareOptions {
            threshold_time_ns: 4,
            ..CompareOptions::default()
        };
        let compared =
            compare_slice_json(&before, &after, &below_threshold).expect("threshold compare");
        assert_eq!(compared["has_regression"], json!(true));
    }

    fn timed_slices(app_pct: f64, app_time: u64, other_pct: f64, other_time: u64) -> Value {
        json!([
            {"name": "app", "pct": app_pct, "time_ns": app_time},
            {"name": "other", "pct": other_pct, "time_ns": other_time},
        ])
    }

    #[test]
    fn multi_run_paired_gate_flags_significant_mean_regression() {
        let befores: Vec<Value> = (0..3)
            .map(|_| {
                timed_report(
                    10_000_000_000,
                    timed_slices(50.0, 5_000_000_000, 50.0, 5_000_000_000),
                )
            })
            .collect();
        let afters = vec![
            timed_report(
                12_000_000_000,
                timed_slices(60.0, 7_200_000_000, 40.0, 4_800_000_000),
            ),
            timed_report(
                12_100_000_000,
                timed_slices(61.0, 7_300_000_000, 39.0, 4_800_000_000),
            ),
            timed_report(
                11_900_000_000,
                timed_slices(59.0, 7_100_000_000, 41.0, 4_800_000_000),
            ),
        ];
        let compared = compare_slice_runs_json(&befores, &afters, &CompareOptions::default())
            .expect("multi-run compares");
        assert_eq!(compared["has_regression"], json!(true));
        assert_eq!(compared["runs"], json!(3));
        assert_eq!(compared["schema_version"], json!(COMPARE_SCHEMA_VERSION));
        let app = compared["slices"]
            .as_array()
            .expect("slices")
            .iter()
            .find(|row| row["name"] == "app")
            .expect("app row");
        assert_eq!(app["status"], json!("regression"));
        assert_eq!(app["gate_basis"], json!("share_and_time"));
        assert_eq!(app["paired"]["n"], json!(3));
        assert_eq!(app["paired"]["mean_delta_pct"], json!(10.0));
        assert_eq!(app["paired"]["significant"], json!(true));
    }

    #[test]
    fn multi_run_high_variance_is_not_significant() {
        let befores: Vec<Value> = (0..3)
            .map(|_| {
                timed_report(
                    10_000_000_000,
                    timed_slices(50.0, 5_000_000_000, 50.0, 5_000_000_000),
                )
            })
            .collect();
        // app deltas 40, -20, 10 -> mean 10 but t below the dof=2 critical.
        let afters = vec![
            timed_report(
                12_000_000_000,
                timed_slices(90.0, 7_000_000_000, 10.0, 5_000_000_000),
            ),
            timed_report(
                12_000_000_000,
                timed_slices(30.0, 7_000_000_000, 70.0, 5_000_000_000),
            ),
            timed_report(
                12_000_000_000,
                timed_slices(60.0, 7_000_000_000, 40.0, 5_000_000_000),
            ),
        ];
        let compared = compare_slice_runs_json(&befores, &afters, &CompareOptions::default())
            .expect("multi-run compares");
        assert_eq!(compared["has_regression"], json!(false));
        let app = compared["slices"]
            .as_array()
            .expect("slices")
            .iter()
            .find(|row| row["name"] == "app")
            .expect("app row");
        assert_eq!(app["status"], json!("stable"));
        assert_eq!(app["paired"]["mean_delta_pct"], json!(10.0));
        assert_eq!(app["paired"]["significant"], json!(false));
    }

    #[test]
    fn multi_run_zero_variance_is_significant_with_null_t_stat() {
        let befores: Vec<Value> = (0..3)
            .map(|_| slice_report(json!([{"name": "hot", "pct": 10.0, "frames": []}])))
            .collect();
        let afters: Vec<Value> = (0..3)
            .map(|_| slice_report(json!([{"name": "hot", "pct": 50.0, "frames": []}])))
            .collect();
        let compared = compare_slice_runs_json(&befores, &afters, &CompareOptions::default())
            .expect("multi-run compares");
        let hot = &compared["slices"][0];
        assert_eq!(hot["paired"]["t_stat"], Value::Null);
        assert_eq!(hot["paired"]["significant"], json!(true));
        assert_eq!(hot["paired"]["std_delta_pct"], json!(0.0));
        // Share-only rows keep the fallback and still gate on a significant mean.
        assert_eq!(hot["gate_basis"], json!("share_only"));
        assert_eq!(compared["has_regression"], json!(true));
    }

    #[test]
    fn float_cmp_int_matches_cpython_at_the_representability_boundary() {
        // 2**53 + 4 is a finite f64 but the integer 2**53 + 3 immediately below
        // it is not exactly representable, so casting the threshold through f64
        // would round it up to the same double and swallow the ordering. The
        // exact comparison must keep them distinct, matching CPython float>int.
        let delta = 9_007_199_254_740_996.0_f64; // 2**53 + 4
        assert_eq!(
            float_cmp_int(delta, 9_007_199_254_740_995),
            Ordering::Greater
        );
        assert_eq!(float_cmp_int(delta, 9_007_199_254_740_996), Ordering::Equal);
        assert_eq!(float_cmp_int(delta, 9_007_199_254_740_997), Ordering::Less);
        // A fractional mean breaks exact-integer ties by the fraction's sign.
        assert_eq!(float_cmp_int(4.5, 4), Ordering::Greater);
        assert_eq!(float_cmp_int(4.0, 4), Ordering::Equal);
        assert_eq!(float_cmp_int(-4.5, -4), Ordering::Less);
        assert_eq!(float_cmp_int(-4.0, -4), Ordering::Equal);
        assert_eq!(float_cmp_int(-3.5, -4), Ordering::Greater);
    }

    #[test]
    fn multi_run_time_threshold_is_exact_at_the_representability_boundary() {
        // Two identical runs (zero variance -> significant) with a delta of
        // 2**53 + 4 ns. A threshold one below the delta must keep the row a
        // regression (Python compares the integer exactly); a lossy f64 cast of
        // the threshold would round it up to the delta and drop to 'stable'.
        let delta = 9_007_199_254_740_996_u64; // 2**53 + 4
        let befores: Vec<Value> = (0..2)
            .map(|_| timed_report(100, json!([{"name": "app", "pct": 10.0, "time_ns": 0}])))
            .collect();
        let afters: Vec<Value> = (0..2)
            .map(|_| timed_report(100, json!([{"name": "app", "pct": 50.0, "time_ns": delta}])))
            .collect();
        let below = CompareOptions {
            threshold_time_ns: (delta - 1) as i64,
            ..CompareOptions::default()
        };
        let compared =
            compare_slice_runs_json(&befores, &afters, &below).expect("multi-run compares");
        assert_eq!(compared["slices"][0]["status"], json!("regression"));
        assert_eq!(compared["has_regression"], json!(true));
        let at = CompareOptions {
            threshold_time_ns: delta as i64,
            ..CompareOptions::default()
        };
        let compared = compare_slice_runs_json(&befores, &afters, &at).expect("multi-run compares");
        assert_eq!(compared["slices"][0]["status"], json!("stable"));
        assert_eq!(compared["has_regression"], json!(false));
    }

    #[test]
    fn multi_run_requires_equal_nonzero_run_counts() {
        let report = slice_report(json!([{"name": "hot", "pct": 10.0}]));
        let error = compare_runs_json(&[report.clone()], &[], &CompareOptions::default())
            .expect_err("empty after must fail");
        assert_eq!(
            error,
            "Compare requires the same number of --before and --after reports."
        );
        let error = compare_runs_json(
            &[report.clone(), report.clone()],
            &[report.clone()],
            &CompareOptions::default(),
        )
        .expect_err("unequal counts must fail");
        assert_eq!(
            error,
            "Compare requires the same number of --before and --after reports."
        );
    }

    #[test]
    fn single_run_dispatch_is_identical_to_compare_json() {
        let before = timed_report(100, json!([{"name": "hot", "pct": 10.0, "time_ns": 10}]));
        let after = timed_report(100, json!([{"name": "hot", "pct": 50.0, "time_ns": 50}]));
        let via_runs = compare_runs_json(
            std::slice::from_ref(&before),
            std::slice::from_ref(&after),
            &CompareOptions::default(),
        )
        .expect("single-run runs");
        let direct = compare_slice_json(&before, &after, &CompareOptions::default())
            .expect("single compare");
        assert_eq!(via_runs, direct);
        // No multi-run-only keys leak into the n==1 verdict.
        assert!(via_runs.get("runs").is_none());
        assert!(via_runs["slices"][0].get("paired").is_none());
    }

    #[test]
    fn goalloop_metrics_line_flattens_ranked_scalar_deltas() {
        // 10 resolvable rows: only the 8 largest |delta_time_ns| survive the
        // flattening cap, share-only rows are excluded, and delta_perf is
        // positive for a faster after profile.
        let rows: Vec<Value> = (0..10)
            .map(|index| {
                json!({
                    "name": format!("row{index:02}"),
                    "pct": 10.0,
                    "time_ns": 1_000 * (index + 1),
                })
            })
            .chain(std::iter::once(json!({"name": "share-only", "pct": 5.0})))
            .collect();
        let before = timed_report(10_000_000_000, Value::Array(rows));
        let after = timed_report(5_000_000_000, json!([]));
        let payload =
            compare_json(&before, &after, &CompareOptions::default()).expect("compare runs");
        let line = goalloop_metrics_line(&payload);
        let rendered = line
            .strip_prefix(GOALLOOP_METRICS_LINE_PREFIX)
            .expect("metrics prefix");
        let metrics: Value = serde_json::from_str(rendered).expect("metrics JSON");
        let object = metrics.as_object().expect("metrics object");
        assert_eq!(object["delta_perf"], json!(0.5));
        assert_eq!(object["utility"], json!(0.5));
        assert_eq!(
            object["compare_schema_version"],
            json!(COMPARE_SCHEMA_VERSION)
        );
        let flattened: Vec<&String> = object
            .keys()
            .filter(|key| key.starts_with("delta_time_ns:"))
            .collect();
        assert_eq!(flattened.len(), METRICS_ROW_CAP);
        // Largest magnitudes (rows 09..02) survive; row00/row01 and the
        // share-only row do not.
        assert!(object.contains_key("delta_time_ns:row09"));
        assert!(object.contains_key("delta_time_ns:row02"));
        assert!(!object.contains_key("delta_time_ns:row01"));
        assert!(!object.contains_key("delta_time_ns:share-only"));
        assert_eq!(object["delta_time_ns:row09"], json!(-10_000));
    }

    #[test]
    fn goalloop_metrics_line_zero_before_total_records_zero_delta_perf() {
        let before = timed_report(0, json!([]));
        let after = timed_report(0, json!([]));
        let payload =
            compare_json(&before, &after, &CompareOptions::default()).expect("compare runs");
        let line = goalloop_metrics_line(&payload);
        let metrics: Value = serde_json::from_str(
            line.strip_prefix(GOALLOOP_METRICS_LINE_PREFIX)
                .expect("metrics prefix"),
        )
        .expect("metrics JSON");
        assert_eq!(metrics["delta_perf"], json!(0.0));
        assert_eq!(metrics["utility"], json!(0.0));
    }

    #[test]
    fn goalloop_evidence_line_caps_rows_and_names_projection() {
        let rows: Vec<Value> = (0..40)
            .map(|index| {
                json!({
                    "name": format!("row{index:02}"),
                    "pct": f64::from(index),
                    "time_ns": 100 * (index + 1),
                })
            })
            .collect();
        let before = timed_report(100_000, Value::Array(rows.clone()));
        let after = timed_report(100_000, Value::Array(rows));
        let payload =
            compare_json(&before, &after, &CompareOptions::default()).expect("compare runs");
        let line = goalloop_evidence_line(&payload, &CompareOptions::default());
        let envelope: Value = serde_json::from_str(
            line.strip_prefix(GOALLOOP_EVIDENCE_LINE_PREFIX)
                .expect("evidence prefix"),
        )
        .expect("evidence JSON");
        let compare = &envelope["clankerprof_compare"];
        assert_eq!(compare["projection"], json!("slices"));
        assert_eq!(compare["schema_version"], json!(COMPARE_SCHEMA_VERSION));
        assert_eq!(
            compare["options"],
            json!({"threshold_abs": 2.0, "threshold_rel": 15.0, "threshold_time_ns": 0})
        );
        let evidence_rows = compare["rows"].as_array().expect("evidence rows");
        assert_eq!(evidence_rows.len(), EVIDENCE_ROW_CAP);
        assert_eq!(evidence_rows[0]["gate_basis"], json!("share_and_time"));
    }
}
