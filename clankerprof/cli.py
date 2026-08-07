from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import tomllib
import zlib

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final, NoReturn, cast

import yaml

from clankerprof import __version__
from clankerprof.analysis import (
    DEFAULT_LIBRARY_SELECTORS,
    DEFAULT_RUNTIME_RULES,
    RESERVED_SLICE_NAMES,
    RESERVED_SLICE_NAMES_MESSAGE,
    AttributionRule,
    BoundaryAnalysisOptions,
    BoundaryCategoryDefinition,
    BoundaryCountMode,
    BoundaryDefinition,
    BoundaryDomainDefinition,
    FramePredicate,
    FramePredicateExpr,
    JsonValue,
    RuntimeRuleSet,
    SliceAnalysisOptions,
    SliceDefinition,
    TargetAnalysisOptions,
    analyze_boundary_facts,
    analyze_slice_facts,
    analyze_target_facts,
    frame_predicate_expr_leaf_predicates,
    load_default_ruby_core_classes,
    load_json_mapping,
    load_ruby_core_classes,
    parse_frame_predicate,
    parse_frame_predicates,
    ruby_rules,
    runtime_rules_from_file,
    validate_slice_definitions,
)
from clankerprof.compare import (
    CompareOptions,
    compare_runs_json,
    goalloop_evidence_line,
    goalloop_metrics_line,
)
from clankerprof.facts import (
    SampleFactsInput,
    dumps_sample_facts,
    read_sample_facts,
    sample_facts_to_jsonable,
    write_sample_facts,
)
from clankerprof.jsonio import parse_strict_json, parse_strict_yaml
from clankerprof.proto import load_profile
from clankerprof.render import (
    render_boundary_json,
    render_json_payload,
    render_semantic_callers_csv,
    render_slice_json,
    render_target_csv,
    render_target_json,
    render_target_text,
    strict_float,
    strict_int64,
)
from clankerprof.stats import CategoryStats

# A measured regression is not a malformed input: exit-code-only consumers
# (goalloop gates, CI) must be able to tell 'regression found' (5, verdict on
# stdout) from validation errors (2, error envelope on stderr). Mirrored by
# clankerprof-rs and the autoclanker pprof umbrella.
EXIT_REGRESSION: Final = 5


class _JsonArgumentParser(argparse.ArgumentParser):
    """Route argparse usage errors through the JSON error envelope.

    argparse would otherwise print prose usage text and SystemExit before the
    ValueError-to-envelope boundary in main(); subparsers inherit this class
    via add_subparsers' parser_class default. --help/--version use
    parser.exit(), not error(), so they stay human-readable with exit 0.
    """

    def error(self, message: str) -> NoReturn:
        raise ValueError(message)


def _contracted(
    handler: Callable[[argparse.Namespace], dict[str, Any]],
) -> Callable[[argparse.Namespace], dict[str, Any]]:
    """Map environment failures onto the exit-2 validation contract.

    Missing/corrupt inputs (files, gzip streams, YAML configs) and numeric
    conversion failures must surface as the JSON error envelope through both
    the standalone and umbrella CLIs, never as tracebacks.
    """

    def wrapped(args: argparse.Namespace) -> dict[str, Any]:
        try:
            return handler(args)
        except ValueError:
            raise
        except RecursionError as exc:
            # PyYAML's composer recurses on deep nesting; by the time this
            # handler runs the recursive frames have unwound. Message core
            # matches serde's parse-time limit (location suffix is
            # engine-specific detail).
            raise ValueError("recursion limit exceeded") from exc
        except (
            OSError,
            EOFError,
            zlib.error,
            yaml.YAMLError,
            OverflowError,
            csv.Error,
        ) as exc:
            raise ValueError(str(exc) or exc.__class__.__name__) from exc

    return wrapped


def _load_attributables(path: str | None) -> dict[str, dict[str, float]] | None:
    if path is None:
        return None
    payload = parse_strict_json(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Attributables must be a JSON object.")
    result: dict[str, dict[str, float]] = {}
    for name, values in cast(dict[object, object], payload).items():
        if not isinstance(values, dict):
            raise ValueError(f"Attributable column {name} must be an object.")
        raw_values = cast(dict[object, object], values)
        column: dict[str, float] = {}
        for key, value in raw_values.items():
            # Rust reads these through as_f64, which rejects JSON booleans
            # and strings that Python's float() would silently coerce.
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Attributable column {name} values must be numbers.")
            metric = float(value)
            # Rust never sees a non-finite here (serde_json rejects 1e309 at
            # parse); Python's unbounded parse must fail closed at load so
            # both exit 2 before any estimate is scaled.
            if not math.isfinite(metric):
                raise ValueError(f"Attributable estimate for '{name}' is not finite.")
            column[str(key)] = metric
        result[str(name)] = column
    return result


def _load_projection_input(
    profile_path: str | None,
    facts_path: str | None,
) -> SampleFactsInput:
    if profile_path is not None and facts_path is not None:
        raise ValueError("--profile and --facts are mutually exclusive.")
    if facts_path is not None:
        return read_sample_facts(facts_path)
    if profile_path is None:
        raise ValueError("--profile or --facts is required.")
    return load_profile(profile_path).to_sample_facts()


# Exactly the keys run_slices consumes (mirrored in the Rust loader): the
# config is fixed-shape, so a typo (filterz) must never silently disable
# the option it meant to set — the scope-config unknown-key principle.
_SLICES_CONFIG_KEYS = frozenset(
    {
        "profile",
        "facts",
        "slices",
        "top",
        "by_slice",
        "show_paths",
        "no_collapse_native",
        "unattributed_gems",
        "unattributed_libraries",
        "filters",
        "filter",
        "collapse",
        "attribute",
    }
)


def _load_slices_config(path: str | None) -> dict[str, object]:
    if path is None:
        return {}
    config_path = Path(path)
    if config_path.suffix == ".toml":
        payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    else:
        payload = parse_strict_yaml(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Slice config file must be a YAML object.")
    config = cast(dict[str, object], payload)
    unknown = sorted(set(config) - _SLICES_CONFIG_KEYS)
    if unknown:
        raise ValueError(f"Unknown slice config key: {unknown[0]}.")
    return config


def _string_array(payload: dict[str, object], key: str) -> tuple[str, ...]:
    value = payload.get(key, [])
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"{key} in slice config must be an array.")
    return tuple(str(item) for item in cast(list[object], value))


def _optional_bool(payload: dict[str, object], key: str) -> bool | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ValueError(f"{key} in slice config must be a boolean.")
    return value


def _config_int_from_str(raw: str, message: str) -> int:
    # Mirrors Rust's `raw.trim().parse::<i64>()`: ASCII signed decimal only
    # (Python's bare int() would admit underscores and unicode digits) and
    # the i64 domain.
    text = raw.strip()
    if re.fullmatch(r"[-+]?[0-9]+", text, re.ASCII) is None:
        raise ValueError(message)
    value = int(text)
    if not -(2**63) <= value <= 2**63 - 1:
        raise ValueError(message)
    return value


def _optional_int(payload: dict[str, object], key: str) -> int | None:
    value = payload.get(key)
    if value is None:
        return None
    message = f"{key} in slice config must be an integer."
    if isinstance(value, bool):
        raise ValueError(message)
    if isinstance(value, str):
        return _config_int_from_str(value, message)
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(message)
    try:
        return int(cast(Any, value))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc


def _optional_by_slice(payload: dict[str, object]) -> str | None:
    value = payload.get("by_slice")
    if value is None:
        return None
    if isinstance(value, bool):
        return "0.1%" if value else None
    if isinstance(value, int | float):
        if isinstance(value, float) and not value.is_integer():
            return f"{value}%"
        return str(int(value))
    return str(value)


def _optional_unattributed_libraries(payload: dict[str, object]) -> int | None:
    values = {
        key: payload[key]
        for key in ("unattributed_gems", "unattributed_libraries")
        if key in payload and payload[key] is not None
    }
    if not values:
        return None
    if len(values) > 1:
        raise ValueError(
            "unattributed_gems and unattributed_libraries are aliases; use only one."
        )
    key = next(iter(values))
    value = values[key]
    if isinstance(value, bool):
        return 2**63 - 1 if value else None
    message = f"{key} in slice config must be an integer."
    if isinstance(value, str):
        return _config_int_from_str(value, message)
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(message)
    try:
        return int(cast(Any, value))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc


def _focus_slices(value: str | None) -> frozenset[str]:
    # The documented grammar is one comma-delimited value; a repeated flag
    # keeps the last occurrence (argparse store), mirrored by clap's
    # overrides_with in the Rust CLI.
    if not value:
        return frozenset()
    return frozenset(part for part in value.split(",") if part)


_TOP_INT_MESSAGE = "--top values must be integers."
_UNATTRIBUTED_LIBRARIES_INT_MESSAGE = (
    "--unattributed-libraries values must be integers."
)


def _int64_flag(raw: object, *, message: str) -> int | None:
    """Strict CLI integer grammar shared with the Rust core (i64::from_str);
    argparse type=int would also accept underscores, whitespace, non-ASCII
    digits, and unbounded magnitude. Non-string values (an argparse const)
    pass through unchanged."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        return cast(int, raw)
    return strict_int64(raw, message=message)


def _merge_single_value(
    cli_value: str | None,
    config_value: object,
    *,
    name: str,
) -> str | None:
    if cli_value is not None and config_value is not None:
        raise ValueError(f"{name} specified both on command line and in config file.")
    if cli_value is not None:
        return cli_value
    if config_value is None:
        return None
    return str(config_value)


def _uses_slice_reference(raw_filter: str) -> bool:
    body = raw_filter
    while body.startswith(("!", "<")):
        body = body[1:]
    return body.startswith("slice:")


def _needs_slices(
    *,
    slices_path: str | None,
    filters: Sequence[str],
    collapse: Sequence[str],
    attributes: Sequence[AttributionRule],
    by_slice: str | None,
) -> bool:
    if slices_path is not None or by_slice is not None or attributes:
        return True
    return any(_uses_slice_reference(item) for item in (*filters, *collapse))


def _filter_body(raw_filter: str) -> str:
    body = raw_filter
    while body.startswith(("!", "<")):
        body = body[1:]
    return body


def _validate_slice_options(options: SliceAnalysisOptions) -> None:
    names = {item.name for item in options.slices}
    valid_filter_keys = _valid_filter_keys(options.runtime_rules)
    if not options.slices:
        if options.by_slice is not None:
            raise ValueError("--by-slice requires --slices=<file>.")
        if options.attributes:
            raise ValueError("--attribute requires --slices=<file>.")
        if any(
            _uses_slice_reference(item)
            for item in (*options.filters, *options.collapse)
        ):
            raise ValueError("slice:... requires --slices=<file>.")
    for raw_filter in (*options.filters, *options.collapse):
        body = _filter_body(raw_filter)
        key, _, value = body.partition(":")
        if not key or not value:
            raise ValueError(f"Filter must be '<key>:<value>': {raw_filter}")
        if key not in valid_filter_keys:
            raise ValueError(f"Unsupported filter key: {key}")
        if key == "slice" and value not in names:
            raise ValueError(f"Unknown slice: {value}")
    for raw_collapse in options.collapse:
        if raw_collapse.startswith(("!", "<")):
            raise ValueError(
                f"Collapse filters do not support prefixes: {raw_collapse}"
            )
    seen_attributes: set[tuple[str, str]] = set()
    valid_attribute_keys = valid_filter_keys - {"slice"}
    for attribute in options.attributes:
        key = (attribute.key, attribute.value)
        if attribute.key not in valid_attribute_keys:
            raise ValueError(f"Unsupported attribute filter key: {attribute.key}")
        if attribute.target_slice in RESERVED_SLICE_NAMES:
            # The virtual-slice opt-in waives only the must-name-a-configured-
            # slice rule; a (gc)/(uncollapsible) target would be attributed
            # and then stripped at render, and an (all) target would merge
            # with the implicit fallback row.
            raise ValueError(
                f"Attribute target names reserved pseudo-slice name: "
                f"{attribute.target_slice}. " + RESERVED_SLICE_NAMES_MESSAGE
            )
        if (
            attribute.target_slice not in names
            and not options.allow_virtual_attribute_slices
        ):
            raise ValueError(f"Unknown slice in --attribute: {attribute.target_slice}")
        if key in seen_attributes:
            raise ValueError(
                f"Duplicate attribute rule filter: {attribute.key}:{attribute.value}"
            )
        seen_attributes.add(key)


def _valid_filter_keys(rules: RuntimeRuleSet) -> frozenset[str]:
    return frozenset(
        {
            "name",
            "path",
            "slice",
            *DEFAULT_LIBRARY_SELECTORS,
            *rules.library_selector_path_patterns,
        }
    )


def _runtime_rules(args: argparse.Namespace) -> RuntimeRuleSet:
    runtime = str(getattr(args, "runtime", "generic"))
    runtime_rules_path = getattr(args, "runtime_rules", None)
    core_classes: frozenset[str] = (
        load_ruby_core_classes(args.ruby_core_classes)
        if args.ruby_core_classes is not None
        else load_default_ruby_core_classes()
        if runtime == "ruby"
        else frozenset[str]()
    )
    if runtime_rules_path is not None:
        return runtime_rules_from_file(
            runtime_rules_path,
            core_classes=core_classes,
            verbose=bool(args.verbose_runtime_internals),
        )
    if runtime == "generic":
        return DEFAULT_RUNTIME_RULES
    if runtime != "ruby":
        raise ValueError(f"Unsupported runtime: {runtime}")
    return ruby_rules(
        core_classes,
        verbose=bool(args.verbose_runtime_internals),
    )


def _use_compat_target_csv_layout(args: argparse.Namespace) -> bool:
    layout = getattr(args, "target_csv_layout", None)
    legacy_layout = bool(getattr(args, "legacy_target_csv_layout", False))
    if legacy_layout and layout == "standard":
        raise ValueError(
            "--legacy-target-csv-layout conflicts with --target-csv-layout=standard."
        )
    return legacy_layout or layout == "compat"


def _write_legacy_target_csv_artifacts(
    output_path: str,
    results: Mapping[str, Mapping[str, CategoryStats]],
    attributables: dict[str, dict[str, float]] | None,
) -> dict[str, Any]:
    base_name = Path(output_path).name
    output_dir = Path("output")
    verbose_dir = output_dir / "verbose"
    verbose_dir.mkdir(parents=True, exist_ok=True)

    simplified_path = output_dir / base_name
    verbose_path = verbose_dir / base_name
    simplified_path.write_text(
        render_target_csv(
            results,
            attributables=attributables,
            simplified=True,
            legacy_layout=True,
        ),
        encoding="utf-8",
    )
    verbose_path.write_text(
        render_target_csv(
            results,
            attributables=attributables,
            simplified=False,
            legacy_layout=True,
        ),
        encoding="utf-8",
    )
    return {
        "tool": "clankerprof_targets",
        "ok": True,
        "output": str(simplified_path),
        "compat_target_csv_layout": True,
        "legacy_target_csv_layout": True,
        "outputs": {
            "simplified_csv": str(simplified_path),
            "verbose_csv": str(verbose_path),
        },
    }


def _parse_attribute(raw: str) -> AttributionRule:
    filter_part, separator, target = raw.partition(",to:")
    if not separator or not target:
        raise ValueError(f"Attribute rule must be '<filter>,to:<slice>': {raw}")
    if filter_part.startswith("!"):
        raise ValueError(f"Attribute rules do not support '!': {raw}")
    descendant = filter_part.startswith("<")
    body = filter_part[1:] if descendant else filter_part
    if body.startswith("!"):
        raise ValueError(f"Attribute rules do not support '!': {raw}")
    key, separator, value = body.partition(":")
    if not separator or not key or not value:
        # An empty value would substring-match every frame and silently
        # reassign all ownership; filters already reject the same shape.
        raise ValueError(f"Attribute rule filter must be '<key>:<value>': {raw}")
    if key == "slice":
        raise ValueError(f"Attribute rules do not support slice: filters: {raw}")
    return AttributionRule(
        key=key,
        value=value,
        target_slice=target,
        descendant=descendant,
    )


def _load_slices(path: str | None) -> tuple[SliceDefinition, ...]:
    if path is None:
        return ()
    payload = parse_strict_yaml(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Slices file must be a YAML object.")
    raw_payload = cast(dict[object, object], payload)
    if "slices" not in raw_payload:
        # Rust requires the key; defaulting it to [] let a `slice:` typo
        # silently discard the entire supplied ownership configuration.
        raise ValueError("Slices file must contain a slices array.")
    raw_slices = raw_payload["slices"]
    if not isinstance(raw_slices, list):
        raise ValueError("Slices file must contain a slices array.")
    slices: list[SliceDefinition] = []
    for item in cast(list[object], raw_slices):
        if not isinstance(item, dict):
            raise ValueError("Each slice entry must be an object.")
        raw_item = cast(dict[object, object], item)
        paths = raw_item.get("paths", [])
        if paths is None:
            paths = []
        if not isinstance(paths, list):
            raise ValueError("Slice paths must be an array.")
        if "name" not in raw_item:
            raise ValueError("Each slice entry must include a name.")
        slice_name = raw_item["name"]
        if not isinstance(slice_name, str):
            raise ValueError("Slice name must be a string.")
        for path_pattern in cast(list[object], paths):
            if not isinstance(path_pattern, str):
                raise ValueError("Slice paths values must be strings.")
        raw_default = raw_item.get("default", False)
        if raw_default is None:
            raw_default = False
        if not isinstance(raw_default, bool):
            # Truthiness would diverge from Rust's as_bool (`1` was default
            # in Python, silently non-default in Rust); only YAML booleans
            # are accepted in either language.
            raise ValueError("Slice default must be a boolean.")
        metadata = _slice_metadata(raw_item)
        slices.append(
            SliceDefinition(
                name=slice_name,
                path_patterns=tuple(cast(list[str], paths)),
                is_default=raw_default,
                metadata=metadata,
            )
        )
    return tuple(slices)


def _load_config_payload(path: str | Path, *, description: str) -> dict[str, object]:
    config_path = Path(path)
    if config_path.suffix == ".toml":
        payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    else:
        payload = parse_strict_yaml(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{description} config file must be an object.")
    return cast(dict[str, object], payload)


def _aliased_config_value(
    payload: dict[str, object],
    *names: str,
    description: str,
) -> tuple[str, object | None]:
    present = [name for name in names if name in payload]
    if len(present) > 1:
        formatted = " or ".join(f"[{name}]" for name in names)
        raise ValueError(f"Use only one of {formatted} for {description}.")
    if not present:
        return names[0], None
    name = present[0]
    return name, payload[name]


def _aliased_mapping_value(
    payload: Mapping[object, object],
    *names: str,
    description: str,
) -> tuple[str, object | None]:
    present = [name for name in names if name in payload]
    if len(present) > 1:
        formatted = " or ".join(names)
        raise ValueError(f"Use only one of {formatted} for {description}.")
    if not present:
        return names[0], None
    name = present[0]
    return name, payload[name]


def _string_values(value: object, *, field_name: str) -> tuple[str, ...]:
    message = f"{field_name} must be a string or array of strings."
    if isinstance(value, str):
        return (value,)
    if isinstance(value, list):
        items = cast(list[object], value)
        # Python str() and Rust's Display disagree on bool/number spellings,
        # so non-string items fail closed in both implementations.
        if not all(isinstance(item, str) for item in items):
            raise ValueError(message)
        return tuple(cast(list[str], items))
    raise ValueError(message)


def _predicate_expr_children(
    value: object,
    *,
    field_name: str,
    default_key: str,
) -> tuple[FramePredicateExpr, ...]:
    if isinstance(value, str):
        return (
            FramePredicateExpr(
                predicates=(parse_frame_predicate(value, default_key=default_key),)
            ),
        )
    if isinstance(value, list):
        children: list[FramePredicateExpr] = []
        for index, item in enumerate(cast(list[object], value)):
            if isinstance(item, str):
                children.append(
                    FramePredicateExpr(
                        predicates=(
                            parse_frame_predicate(item, default_key=default_key),
                        )
                    )
                )
                continue
            if isinstance(item, dict):
                children.append(
                    _predicate_expr(
                        cast(dict[object, object], item),
                        field_name=f"{field_name}[{index}]",
                        default_key=default_key,
                    )
                )
                continue
            raise ValueError(
                f"{field_name}[{index}] must be a string or predicate table."
            )
        return tuple(children)
    if isinstance(value, dict):
        return (
            _predicate_expr(
                cast(dict[object, object], value),
                field_name=field_name,
                default_key=default_key,
            ),
        )
    raise ValueError(f"{field_name} must be a string, array, or predicate table.")


def _predicate_expr(
    value: object,
    *,
    field_name: str,
    default_key: str,
) -> FramePredicateExpr:
    if isinstance(value, str):
        return FramePredicateExpr(
            predicates=(parse_frame_predicate(value, default_key=default_key),)
        )
    if isinstance(value, list):
        raw_list = cast(list[object], value)
        return FramePredicateExpr(
            predicates=parse_frame_predicates(
                _string_values(raw_list, field_name=field_name),
                default_key=default_key,
            )
        )
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} must be a string, array, or predicate table.")

    raw_value = cast(dict[object, object], value)
    allowed_keys = {"patterns", "match", "selector", "any", "all", "not"}
    unknown_keys = sorted(str(key) for key in raw_value if key not in allowed_keys)
    if unknown_keys:
        raise ValueError(
            f"{field_name} contains unsupported predicate keys: "
            f"{', '.join(unknown_keys)}."
        )
    selector_keys = [
        key for key in ("patterns", "match", "selector") if key in raw_value
    ]
    if len(selector_keys) > 1:
        raise ValueError(
            f"{field_name} must use only one of patterns, match, or selector."
        )

    predicates: tuple[FramePredicate, ...] = ()
    if "patterns" in raw_value:
        predicates = parse_frame_predicates(
            _string_values(raw_value["patterns"], field_name=f"{field_name}.patterns"),
            default_key=default_key,
        )
    if "match" in raw_value:
        predicates = parse_frame_predicates(
            _string_values(raw_value["match"], field_name=f"{field_name}.match"),
            default_key=default_key,
        )
    if "selector" in raw_value:
        predicates = parse_frame_predicates(
            _string_values(
                raw_value["selector"],
                field_name=f"{field_name}.selector",
            ),
            default_key=default_key,
        )
    any_expr = (
        _predicate_expr_children(
            raw_value["any"],
            field_name=f"{field_name}.any",
            default_key=default_key,
        )
        if "any" in raw_value
        else ()
    )
    all_expr = (
        _predicate_expr_children(
            raw_value["all"],
            field_name=f"{field_name}.all",
            default_key=default_key,
        )
        if "all" in raw_value
        else ()
    )
    not_expr = (
        _predicate_expr_children(
            raw_value["not"],
            field_name=f"{field_name}.not",
            default_key=default_key,
        )
        if "not" in raw_value
        else ()
    )
    if not (predicates or any_expr or all_expr or not_expr):
        raise ValueError(f"{field_name} predicate table cannot be empty.")
    return FramePredicateExpr(
        predicates=predicates,
        any=any_expr,
        all=all_expr,
        not_=not_expr,
    )


def _load_boundary_categories(
    raw_table: object,
    *,
    section_name: str = "category",
) -> tuple[BoundaryCategoryDefinition, ...]:
    if raw_table is None:
        return ()
    if not isinstance(raw_table, dict):
        raise ValueError(f"[{section_name}] must be an object.")
    categories: list[BoundaryCategoryDefinition] = []
    seen: set[str] = set()
    for raw_name, raw_value in cast(dict[object, object], raw_table).items():
        name = str(raw_name)
        if name in seen:
            raise ValueError(f"Duplicate category label: {name}")
        seen.add(name)
        categories.append(
            BoundaryCategoryDefinition(
                name=name,
                predicates=_predicate_expr(
                    raw_value,
                    field_name=f"{section_name} {name}",
                    default_key="path",
                ),
            )
        )
    return tuple(categories)


def _load_boundary_domains(
    raw_table: object,
    *,
    section_name: str = "domain",
) -> tuple[BoundaryDomainDefinition, ...]:
    if raw_table is None:
        return ()
    if not isinstance(raw_table, dict):
        raise ValueError(f"[{section_name}] must be an object.")
    domains: list[BoundaryDomainDefinition] = []
    seen: set[str] = set()
    for raw_name, raw_value in cast(dict[object, object], raw_table).items():
        name = str(raw_name)
        if name in seen:
            raise ValueError(f"Duplicate domain label: {name}")
        seen.add(name)
        fallback = False
        if isinstance(raw_value, dict):
            raw_domain_mapping = cast(dict[object, object], raw_value)
            fallback = bool(raw_domain_mapping.get("fallback", False))
            raw_domain_predicate = {
                key: value
                for key, value in raw_domain_mapping.items()
                if key != "fallback"
            }
            expression = _predicate_expr(
                raw_domain_predicate,
                field_name=f"{section_name} {name}",
                default_key="path",
            )
        else:
            expression = _predicate_expr(
                raw_value,
                field_name=f"{section_name} {name}",
                default_key="path",
            )
        domains.append(
            BoundaryDomainDefinition(
                name=name,
                predicates=expression,
                fallback=fallback,
            )
        )
    return tuple(domains)


def _load_boundary_bucket(
    raw_value: object,
    *,
    field_name: str = "boundary.bucket",
) -> dict[str, tuple[str, ...]]:
    if raw_value is None:
        return {}
    if not isinstance(raw_value, dict):
        raise ValueError(f"{field_name} must be an object.")
    buckets: dict[str, tuple[str, ...]] = {}
    category_to_bucket: dict[str, str] = {}
    for raw_name, raw_categories in cast(dict[object, object], raw_value).items():
        name = str(raw_name)
        # Rendering appends an implicit `Other` bucket for unbucketed cost
        # kinds; a configured `Other` would emit duplicate bucket rows that
        # the compare gate rejects.
        if name == "Other":
            raise ValueError(
                f"{field_name} name 'Other' is reserved for unbucketed cost kinds."
            )
        categories = _string_values(
            raw_categories,
            field_name=f"{field_name} {name}",
        )
        for category in categories:
            if category in category_to_bucket:
                raise ValueError(
                    f"Category {category} appears in both "
                    f"{category_to_bucket[category]} and {name} buckets."
                )
            category_to_bucket[category] = name
        buckets[name] = categories
    return buckets


def _load_boundary_attributables(
    raw_value: object,
    *,
    field_name: str = "boundary.attributables",
) -> dict[str, float]:
    if raw_value is None:
        return {}
    if not isinstance(raw_value, dict):
        raise ValueError(f"{field_name} must be an object.")
    result: dict[str, float] = {}
    for raw_name, raw_metric in cast(dict[object, object], raw_value).items():
        # Rust reads these through as_f64, which rejects the booleans and
        # numeric strings float() would coerce; message text matches Rust.
        if isinstance(raw_metric, bool) or not isinstance(raw_metric, (int, float)):
            raise ValueError(f"Boundary attributable {raw_name} must be a number.")
        metric = float(raw_metric)
        if metric < 0:
            raise ValueError(f"Boundary attributable {raw_name} cannot be negative.")
        result[str(raw_name)] = metric
    return result


def _boundary_predicate_value(
    raw_boundary: dict[object, object],
    *,
    section_name: str = "boundary",
) -> object:
    if "selector" in raw_boundary:
        return raw_boundary["selector"]
    if "matcher" in raw_boundary:
        return raw_boundary["matcher"]
    if "match" in raw_boundary:
        return raw_boundary["match"]
    if "function" in raw_boundary:
        # Non-string function values fail closed: Python str() and Rust
        # Display disagree on bool/number spellings, so neither is trusted.
        message = f"{section_name}.function must be a string or array of strings."
        raw_function = raw_boundary["function"]
        if isinstance(raw_function, list):
            items = cast(list[object], raw_function)
            if not all(isinstance(item, str) for item in items):
                raise ValueError(message)
            return [f"name_eq:{item}" for item in items]
        if not isinstance(raw_function, str):
            raise ValueError(message)
        return f"name_eq:{raw_function}"
    raise ValueError("Each scope must define selector, matcher, match, or function.")


def _require_string_selector_entries(
    raw_predicates: object, *, section_name: str
) -> None:
    # Validated before the label fallback, which derives the label from the
    # first entry: Python str() and Rust's Display disagree on non-string
    # spellings, so both implementations reject them here.
    if not isinstance(raw_predicates, list):
        return
    if not all(isinstance(entry, str) for entry in cast(list[object], raw_predicates)):
        raise ValueError(f"{section_name} selector values must be strings.")


def _boundary_label_fallback(raw_predicates: object) -> str:
    if isinstance(raw_predicates, str):
        return raw_predicates
    if isinstance(raw_predicates, list):
        # Entries are validated as strings before this fallback runs.
        raw_values = cast(list[object], raw_predicates)
        if raw_values and isinstance(raw_values[0], str):
            return raw_values[0]
    return "boundary"


def _load_boundaries(
    raw_value: object,
    *,
    section_name: str = "boundary",
) -> tuple[BoundaryDefinition, ...]:
    if not isinstance(raw_value, list):
        raise ValueError(f"Scope config must contain a {section_name} array.")
    boundaries: list[BoundaryDefinition] = []
    seen_names: set[str] = set()
    known_entry_keys = {
        "selector",
        "matcher",
        "match",
        "function",
        "label",
        "name",
        "count",
        "rollup",
        "bucket",
        "attributables",
        "exclude_descendants",
    }
    for item in cast(list[object], raw_value):
        if not isinstance(item, dict):
            raise ValueError("Each boundary entry must be an object.")
        raw_boundary = cast(dict[object, object], item)
        # Entries are fixed-shape: a typoed key (exclude_descendents) must
        # never silently disable its rule, mirroring the rule-pack principle.
        unknown_keys = sorted(
            str(key) for key in raw_boundary if str(key) not in known_entry_keys
        )
        if unknown_keys:
            raise ValueError(f"Unknown {section_name} field: {unknown_keys[0]}.")
        raw_predicates = _boundary_predicate_value(
            raw_boundary, section_name=section_name
        )
        _require_string_selector_entries(raw_predicates, section_name=section_name)
        for key in ("label", "name"):
            value = raw_boundary.get(key)
            if value is not None and not isinstance(value, str):
                # str(True) and Rust's Display disagree ("True" vs "true");
                # non-string labels fail closed in both implementations.
                raise ValueError(f"{section_name}.{key} must be a string.")
        label = str(
            raw_boundary.get("label")
            or raw_boundary.get("name")
            or raw_boundary.get("function")
            or _boundary_label_fallback(raw_predicates)
        )
        # The compare focus grammar splits values on ','; a comma-bearing
        # row name would make focusing it silently gate the split parts.
        if "," in label:
            raise ValueError(f"{section_name} label must not contain ','.")
        if label in seen_names:
            raise ValueError(f"Duplicate boundary label: {label}")
        seen_names.add(label)
        count = str(raw_boundary.get("count", "occurrence"))
        if count not in {"occurrence", "once_per_sample"}:
            raise ValueError(
                f"{section_name}.count must be occurrence or once_per_sample."
            )
        rollup_name, raw_rollup = _aliased_mapping_value(
            raw_boundary,
            "rollup",
            "bucket",
            description=f"{section_name} {label} rollup",
        )
        boundaries.append(
            BoundaryDefinition(
                name=label,
                predicates=_predicate_expr(
                    raw_predicates,
                    field_name=f"{section_name} {label}",
                    default_key="name_eq",
                ),
                buckets=_load_boundary_bucket(
                    raw_rollup,
                    field_name=f"{section_name}.{rollup_name}",
                ),
                attributables=_load_boundary_attributables(
                    raw_boundary.get("attributables"),
                    field_name=f"{section_name}.attributables",
                ),
                exclude_descendants=_predicate_expr(
                    raw_boundary.get("exclude_descendants", []),
                    field_name=f"{section_name} {label} exclude_descendants",
                    default_key="name_eq",
                ),
                count=cast(BoundaryCountMode, count),
            )
        )
    return tuple(boundaries)


def _uses_slice_predicate_in_boundary_options(
    options: BoundaryAnalysisOptions,
) -> bool:
    predicates = [
        predicate
        for category in options.categories
        for predicate in frame_predicate_expr_leaf_predicates(category.predicates)
    ]
    predicates.extend(
        predicate
        for domain in options.domains
        for predicate in frame_predicate_expr_leaf_predicates(domain.predicates)
    )
    for boundary in options.boundaries:
        predicates.extend(frame_predicate_expr_leaf_predicates(boundary.predicates))
        predicates.extend(
            frame_predicate_expr_leaf_predicates(boundary.exclude_descendants)
        )
    return any(predicate.key == "slice" for predicate in predicates)


def _load_boundary_options(
    path: str | Path,
    *,
    runtime_rules: RuntimeRuleSet,
) -> BoundaryAnalysisOptions:
    payload = _load_config_payload(path, description="Boundary")
    # Top-level scope configs are fixed-shape like their entries: a typo such
    # as `owenr:` must never silently drop a whole section.
    allowed_top_level = {
        "boundary",
        "category",
        "cost_kind",
        "domain",
        "owner",
        "scope",
        "slices",
    }
    for key in sorted(payload):
        if key not in allowed_top_level:
            raise ValueError(f"Unknown scope config field: {key}.")
    slices_path = payload.get("slices")
    slices: tuple[SliceDefinition, ...] = ()
    if slices_path is not None:
        if not isinstance(slices_path, str):
            # Rust's as_str would silently treat non-strings as absent and
            # Python's str() would leak an OS error for the spelled value.
            raise ValueError("Boundary config slices must be a string path.")
        raw_slices_path = Path(slices_path)
        if not raw_slices_path.is_absolute():
            raw_slices_path = Path(path).parent / raw_slices_path
        slices = _load_slices(str(raw_slices_path))
        # Scope configs never run slice analysis, so duplicate/multi-default/
        # reserved-name validation must happen at this loading surface too.
        validate_slice_definitions(slices)
    category_name, raw_categories = _aliased_config_value(
        payload,
        "cost_kind",
        "category",
        description="cost-kind definitions",
    )
    domain_name, raw_domains = _aliased_config_value(
        payload,
        "owner",
        "domain",
        description="owner definitions",
    )
    scope_name, raw_scopes = _aliased_config_value(
        payload,
        "scope",
        "boundary",
        description="scope definitions",
    )
    options = BoundaryAnalysisOptions(
        runtime_rules=runtime_rules,
        categories=_load_boundary_categories(
            raw_categories,
            section_name=category_name,
        ),
        domains=_load_boundary_domains(raw_domains, section_name=domain_name),
        boundaries=_load_boundaries(raw_scopes, section_name=scope_name),
        slices=slices,
    )
    if _uses_slice_predicate_in_boundary_options(options) and not options.slices:
        raise ValueError("slice: predicates in boundary config require slices.")
    return options


def _json_compatible(value: object, depth: int = 0) -> JsonValue:
    if depth >= 128:
        # serde_yaml detects alias cycles and deep nesting at parse time
        # with its 128-level limit; PyYAML builds the (possibly cyclic)
        # object graph first, so the walk enforces the same cap — a cyclic
        # alias necessarily exceeds any finite limit.
        raise ValueError("recursion limit exceeded")
    if isinstance(value, float) and not math.isfinite(value):
        # serde_json would silently null a non-finite number; neither
        # implementation can "preserve" it, so both fail closed.
        raise ValueError(
            "Slice metadata values must be finite JSON-compatible numbers."
        )
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, list):
        return [_json_compatible(item, depth + 1) for item in cast(list[object], value)]
    if isinstance(value, dict):
        return {
            str(key): _json_compatible(item, depth + 1)
            for key, item in cast(dict[object, object], value).items()
        }
    return str(value)


def _slice_metadata(raw_item: dict[object, object]) -> dict[str, JsonValue]:
    reserved = {"name", "paths", "default"}
    metadata: dict[str, JsonValue] = {}
    for key, value in raw_item.items():
        key_text = str(key)
        if key_text in reserved:
            continue
        if key_text == "metadata" and isinstance(value, dict):
            for nested_key, nested_value in cast(dict[object, object], value).items():
                metadata[str(nested_key)] = _json_compatible(nested_value)
            continue
        metadata[key_text] = _json_compatible(value)
    return metadata


def run_targets(args: argparse.Namespace) -> dict[str, Any]:
    sample_facts = _load_projection_input(args.profile, args.facts)
    config = load_json_mapping(args.config) if args.config is not None else {}
    for target in args.targets:
        config.setdefault(target, {})
    if not config:
        raise ValueError("--config or --target is required.")
    attributables = _load_attributables(args.cpu_attributables)
    runtime_rules = _runtime_rules(args)
    compat_target_csv_layout = _use_compat_target_csv_layout(args)
    if compat_target_csv_layout and (args.format != "csv" or not args.output):
        raise ValueError(
            "--target-csv-layout=compat requires --format csv and --output."
        )
    results = analyze_target_facts(
        sample_facts,
        config,
        TargetAnalysisOptions(
            runtime_rules=runtime_rules,
            enhanced_runtime_categorization=not bool(args.no_enhanced),
            fold_runtime_internals=bool(args.fold_runtime_internals),
            track_semantic_callers=bool(args.track_semantic_callers),
            attributables=attributables,
            caller_fallback_when_uncategorized=bool(args.no_enhanced),
        ),
    )
    if args.semantic_callers_csv:
        if not args.track_semantic_callers:
            raise ValueError(
                "--semantic-callers-csv requires --track-semantic-callers."
            )
        Path(args.semantic_callers_csv).write_text(
            render_semantic_callers_csv(
                results,
                runtime_rules=runtime_rules,
                dependency_prefix=("gems" if compat_target_csv_layout else "deps"),
                legacy_layout=compat_target_csv_layout,
            )
            + ("" if compat_target_csv_layout else "\n"),
            encoding="utf-8",
        )
    if args.format == "json":
        payload = cast(dict[str, Any], render_target_json(results))
        if args.output:
            Path(args.output).write_text(
                render_json_payload(payload) + "\n", encoding="utf-8"
            )
            return {"tool": "clankerprof_targets", "ok": True, "output": args.output}
        return payload
    if compat_target_csv_layout:
        return _write_legacy_target_csv_artifacts(
            args.output,
            results,
            attributables,
        )
    rendered = (
        render_target_csv(
            results,
            attributables=attributables,
            simplified=args.format == "simple-csv",
        )
        if args.format in {"csv", "simple-csv"}
        else render_target_text(
            results,
            show_folded=bool(args.fold_runtime_internals),
            show_semantic_callers=bool(args.track_semantic_callers),
        )
    )
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
        return {"tool": "clankerprof_targets", "ok": True, "output": args.output}
    return {"tool": "clankerprof_targets", "ok": True, "raw_output": rendered}


def run_slices(args: argparse.Namespace) -> dict[str, Any]:
    config = _load_slices_config(args.config)
    raw_profile = _merge_single_value(
        args.profile, config.get("profile"), name="profile"
    )
    raw_facts = _merge_single_value(args.facts, config.get("facts"), name="facts")
    sample_facts = _load_projection_input(raw_profile, raw_facts)
    raw_slices = _merge_single_value(args.slices, config.get("slices"), name="slices")
    cli_top = _int64_flag(args.top, message=_TOP_INT_MESSAGE)
    raw_top = _optional_int(config, "top")
    if cli_top is not None and raw_top is not None:
        raise ValueError("top specified both on command line and in config file.")
    top = cli_top if cli_top is not None else raw_top
    raw_by_slice = _optional_by_slice(config)
    if args.by_slice is not None and raw_by_slice is not None:
        raise ValueError("by_slice specified both on command line and in config file.")
    by_slice = args.by_slice if args.by_slice is not None else raw_by_slice
    raw_show_paths = _optional_bool(config, "show_paths")
    raw_no_collapse_native = _optional_bool(config, "no_collapse_native")
    if args.show_paths and raw_show_paths is not None:
        raise ValueError(
            "show_paths specified both on command line and in config file."
        )
    show_paths = args.show_paths if args.show_paths else bool(raw_show_paths)
    if args.no_collapse_native and raw_no_collapse_native is not None:
        raise ValueError(
            "no_collapse_native specified both on command line and in config file."
        )
    no_collapse_native = (
        args.no_collapse_native
        if args.no_collapse_native
        else bool(raw_no_collapse_native)
    )
    cli_unattributed_libraries = _int64_flag(
        args.unattributed_libraries, message=_UNATTRIBUTED_LIBRARIES_INT_MESSAGE
    )
    raw_unattributed_libraries = _optional_unattributed_libraries(config)
    if (
        cli_unattributed_libraries is not None
        and raw_unattributed_libraries is not None
    ):
        raise ValueError(
            "unattributed_libraries specified both on command line and in config file "
            "(--unattributed-gems is a compatibility alias)."
        )
    unattributed_libraries = (
        cli_unattributed_libraries
        if cli_unattributed_libraries is not None
        else raw_unattributed_libraries
    )
    raw_filters = (
        *_string_array(config, "filters"),
        *_string_array(config, "filter"),
        *tuple(args.filters),
    )
    raw_collapse = (*_string_array(config, "collapse"), *tuple(args.collapse))
    attributes = tuple(
        _parse_attribute(raw)
        for raw in (*_string_array(config, "attribute"), *tuple(args.attribute))
    )
    if raw_slices is None and _needs_slices(
        slices_path=None,
        filters=raw_filters,
        collapse=raw_collapse,
        attributes=attributes,
        by_slice=by_slice,
    ):
        default_slices = Path("slices.yml")
        if default_slices.exists():
            raw_slices = str(default_slices)
    options = SliceAnalysisOptions(
        runtime_rules=_runtime_rules(args),
        slices=_load_slices(raw_slices),
        filters=raw_filters,
        collapse=raw_collapse,
        attributes=attributes,
        top=top,
        by_slice=by_slice,
        show_paths=show_paths,
        no_collapse_native=no_collapse_native,
        unattributed_gems=unattributed_libraries,
        unattributed_libraries=unattributed_libraries,
        allow_virtual_attribute_slices=bool(args.allow_virtual_attribute_slices),
    )
    _validate_slice_options(options)
    result = analyze_slice_facts(
        sample_facts,
        options,
    )
    payload = cast(dict[str, Any], render_slice_json(result, options))
    if args.output:
        Path(args.output).write_text(
            render_json_payload(payload) + "\n", encoding="utf-8"
        )
        return {"tool": "clankerprof_slices", "ok": True, "output": args.output}
    return payload


def run_boundaries(args: argparse.Namespace) -> dict[str, Any]:
    sample_facts = _load_projection_input(args.profile, args.facts)
    runtime_rules = _runtime_rules(args)
    options = _load_boundary_options(args.config, runtime_rules=runtime_rules)
    options = BoundaryAnalysisOptions(
        boundaries=options.boundaries,
        categories=options.categories,
        domains=options.domains,
        slices=options.slices,
        runtime_rules=options.runtime_rules,
        enhanced_runtime_categorization=not bool(args.no_enhanced),
        fold_runtime_internals=bool(args.fold_runtime_internals),
        caller_fallback_when_uncategorized=bool(args.no_enhanced),
        legacy_no_enhanced_caller_fallback=bool(args.no_enhanced),
    )
    payload = cast(
        dict[str, Any],
        render_boundary_json(
            analyze_boundary_facts(sample_facts, options),
            top=_int64_flag(args.top, message=_TOP_INT_MESSAGE),
        ),
    )
    if args.output:
        Path(args.output).write_text(
            render_json_payload(payload) + "\n",
            encoding="utf-8",
        )
        return {"tool": "clankerprof_boundaries", "ok": True, "output": args.output}
    return payload


_COMPARE_THRESHOLD_MESSAGE = "Compare thresholds must be finite, non-negative numbers."
_COMPARE_TIME_THRESHOLD_MESSAGE = (
    "Compare time threshold must be a non-negative integer."
)


def _compare_threshold(raw: object) -> float:
    if isinstance(raw, str):
        value = strict_float(raw, message=_COMPARE_THRESHOLD_MESSAGE)
    else:
        value = float(cast(float, raw))
    if value < 0:
        raise ValueError(_COMPARE_THRESHOLD_MESSAGE)
    return value


def _compare_time_threshold(raw: str) -> int:
    """Strict shared grammar with the Rust core: ASCII digits only (no sign,
    whitespace, or underscores), range 0..=i64::MAX."""
    if re.fullmatch(r"\d+", raw, re.ASCII) is None:
        raise ValueError(_COMPARE_TIME_THRESHOLD_MESSAGE)
    value = int(raw)
    if value > 2**63 - 1:
        raise ValueError(_COMPARE_TIME_THRESHOLD_MESSAGE)
    return value


def _load_compare_report(path: str) -> dict[str, Any]:
    parsed = parse_strict_json(Path(path).read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("Compare inputs must be JSON objects.")
    return cast(dict[str, Any], parsed)


def run_compare(args: argparse.Namespace) -> dict[str, Any]:
    # --before/--after are repeatable (action='append'); run i pairs
    # before[i] with after[i]. n==1 is byte-identical to the single-run
    # verdict; unequal or zero counts fail closed with the shared message.
    befores = [_load_compare_report(path) for path in args.before]
    afters = [_load_compare_report(path) for path in args.after]
    options = CompareOptions(
        threshold_abs=_compare_threshold(args.threshold_abs),
        threshold_rel=_compare_threshold(args.threshold_rel),
        threshold_time_ns=_compare_time_threshold(args.threshold_time_ns),
        focus_slices=_focus_slices(args.focus_slices),
        focus_boundaries=_focus_slices(args.focus_boundaries),
    )
    payload = compare_runs_json(befores, afters, options)
    # Machine lines for the goalloop conduit always ride stdout AFTER the
    # verdict or receipt JSON: 'emit_lines' is popped by _emit_json before
    # rendering (and never written to --output), so the artifact bytes are
    # unchanged by the flags.
    emit_lines: list[str] = []
    if args.emit_goalloop_metrics:
        emit_lines.append(goalloop_metrics_line(payload))
    if args.emit_eval_evidence:
        emit_lines.append(goalloop_evidence_line(payload, options))
    if args.output:
        Path(args.output).write_text(
            render_json_payload(payload) + "\n", encoding="utf-8"
        )
        # The receipt keeps the regression gate intact: main() reads the tool
        # and has_regression keys to decide the exit code.
        receipt: dict[str, Any] = {
            "tool": "clankerprof_compare",
            "ok": True,
            "output": args.output,
            "schema_version": payload["schema_version"],
            "has_regression": payload["has_regression"],
        }
        if emit_lines:
            receipt["emit_lines"] = emit_lines
        return receipt
    if emit_lines:
        payload["emit_lines"] = emit_lines
    return payload


def run_facts(args: argparse.Namespace) -> dict[str, Any]:
    profile = load_profile(args.profile)
    facts = profile.to_sample_facts()
    if args.output:
        payload = sample_facts_to_jsonable(facts)
        write_sample_facts(args.output, facts, pretty=bool(args.pretty))
        return {
            "tool": "clankerprof_facts",
            "ok": True,
            "output": args.output,
            "schema_version": payload["schema_version"],
            "summary": payload["summary"],
        }
    # stdout carries exactly the artifact bytes: compact by default,
    # --pretty opt-in, matching clankerprof-rs.
    return {
        "tool": "clankerprof_facts",
        "ok": True,
        "raw_output": dumps_sample_facts(facts, pretty=bool(args.pretty)),
    }


def register_pprof_commands(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "pprof",
        help="Analyze pprof CPU profiles with clankerprof.",
    )
    register_commands(parser.add_subparsers(dest="pprof_command", required=True))


def register_commands(subparsers: Any) -> None:
    targets = subparsers.add_parser(
        "targets",
        help="Attribute target-function self time to configured categories.",
    )
    targets.add_argument("--profile")
    targets.add_argument(
        "--facts",
        help="Read versioned sample-facts JSON instead of a pprof profile.",
    )
    targets.add_argument(
        "--config",
        help=(
            "JSON target config mapping parent functions to category path "
            "patterns or explicit regex: patterns. Use --target for the "
            "minimal no-config path."
        ),
    )
    targets.add_argument(
        "--target",
        dest="targets",
        action="append",
        default=[],
        help=(
            "Parent function to explain without a config file. Repeat for "
            "multiple targets; uncategorized cost is reported as Other."
        ),
    )
    targets.add_argument("--output")
    targets.add_argument(
        "--format",
        choices=("text", "csv", "simple-csv", "json"),
        default="json",
    )
    targets.add_argument("--runtime", choices=("generic", "ruby"), default="generic")
    targets.add_argument(
        "--runtime-rules",
        help=(
            "Load a YAML runtime rule pack from disk. This keeps runtime or "
            "domain-specific labels outside the package while preserving the "
            "same categorization and folding machinery."
        ),
    )
    targets.add_argument(
        "--ruby-core-classes", "--core-classes", dest="ruby_core_classes"
    )
    targets.add_argument(
        "--no-enhanced",
        action="store_true",
        help=(
            "Disable runtime semantic categorization and use configured "
            "native/delegated caller fallbacks before category matching."
        ),
    )
    targets.add_argument(
        "--fold-runtime-internals",
        "--fold-ruby-internals",
        action="store_true",
        dest="fold_runtime_internals",
    )
    targets.add_argument(
        "--verbose-runtime-internals",
        "--verbose-ruby-internals",
        action="store_true",
        dest="verbose_runtime_internals",
    )
    targets.add_argument("--track-semantic-callers", action="store_true")
    targets.add_argument("--cpu-attributables", "--attributables")
    targets.add_argument("--semantic-callers-csv")
    targets.add_argument(
        "--target-csv-layout",
        choices=("standard", "compat"),
        default=None,
        help=(
            "Use standard single-file CSV output or compat two-file output under "
            "output/ and output/verbose/."
        ),
    )
    targets.add_argument(
        "--legacy-target-csv-layout",
        action="store_true",
        dest="legacy_target_csv_layout",
        help=(
            "With --format csv --output, write output/<name> and "
            "output/verbose/<name> for compatibility with older target reports."
        ),
    )
    targets.set_defaults(handler=_contracted(run_targets))

    boundary_help = "Run scope/cost-kind/rollup/owner decomposition over a profile."

    def add_boundary_like_command(name: str) -> None:
        parser = subparsers.add_parser(name, help=boundary_help)
        parser.add_argument("--profile")
        parser.add_argument(
            "--facts",
            help="Read versioned sample-facts JSON instead of a pprof profile.",
        )
        parser.add_argument(
            "--config",
            required=True,
            help=(
                "TOML/YAML config with [cost_kind], optional [owner], and "
                "[[scope]] sections. Legacy [category], [domain], and "
                "[[boundary]] sections remain accepted."
            ),
        )
        parser.add_argument("--output")
        parser.add_argument("--top")
        parser.add_argument("--runtime", choices=("generic", "ruby"), default="generic")
        parser.add_argument(
            "--runtime-rules",
            help=(
                "Load a YAML runtime rule pack from disk for native/core labels, "
                "library extraction, and folding categories."
            ),
        )
        parser.add_argument(
            "--ruby-core-classes", "--core-classes", dest="ruby_core_classes"
        )
        parser.add_argument(
            "--no-enhanced",
            action="store_true",
            help=(
                "Disable runtime semantic categorization and use configured "
                "native/delegated caller fallbacks before category matching."
            ),
        )
        parser.add_argument(
            "--fold-runtime-internals",
            "--fold-ruby-internals",
            action="store_true",
            dest="fold_runtime_internals",
        )
        parser.add_argument(
            "--verbose-runtime-internals",
            "--verbose-ruby-internals",
            action="store_true",
            dest="verbose_runtime_internals",
        )
        parser.set_defaults(handler=_contracted(run_boundaries))

    add_boundary_like_command("scopes")
    add_boundary_like_command("boundaries")

    slices = subparsers.add_parser(
        "slices",
        help="Run slice attribution over a pprof profile.",
    )
    slices.add_argument("--profile")
    slices.add_argument(
        "--facts",
        help="Read versioned sample-facts JSON instead of a pprof profile.",
    )
    slices.add_argument("--config")
    slices.add_argument("--slices")
    slices.add_argument("--filter", dest="filters", action="append", default=[])
    slices.add_argument("--collapse", action="append", default=[])
    slices.add_argument("--attribute", action="append", default=[])
    slices.add_argument("--top")
    slices.add_argument("--by-slice", nargs="?", const="0.1%")
    slices.add_argument("--show-paths", action="store_true")
    slices.add_argument("--no-collapse-native", action="store_true")
    slices.add_argument(
        "--unattributed-gems",
        "--unattributed-libraries",
        dest="unattributed_libraries",
        nargs="?",
        const=2**63 - 1,
    )
    slices.add_argument("--runtime", choices=("generic", "ruby"), default="generic")
    slices.add_argument(
        "--runtime-rules",
        help=(
            "Load a YAML runtime rule pack from disk for native/core labels, "
            "library extraction, and folding categories."
        ),
    )
    slices.add_argument(
        "--ruby-core-classes", "--core-classes", dest="ruby_core_classes"
    )
    slices.add_argument(
        "--verbose-runtime-internals",
        "--verbose-ruby-internals",
        action="store_true",
        dest="verbose_runtime_internals",
    )
    slices.add_argument("--allow-virtual-attribute-slices", action="store_true")
    slices.add_argument("--output")
    slices.set_defaults(handler=_contracted(run_slices))

    compare = subparsers.add_parser(
        "compare",
        help="Compare two clankerprof JSON slice or boundary outputs.",
    )
    # Repeatable: pass --before/--after once per run. Run i pairs before[i]
    # with after[i]; n>=2 aggregates with a paired-t significance gate.
    compare.add_argument("--before", required=True, action="append")
    compare.add_argument("--after", required=True, action="append")
    # Strings, not type=float: the strict shared grammar (Rust f64::from_str)
    # rejects spellings like '1_0' and ' 2 ' that bare float() accepts.
    compare.add_argument("--threshold-abs", default=2.0)
    compare.add_argument("--threshold-rel", default=15.0)
    # String for the same reason: the shared digits-only int grammar rejects
    # signs, whitespace, and underscores identically in both languages. The
    # default 0 makes any absolute-time increase a necessary condition while
    # keeping identical reports non-regressing (strictly-greater gate).
    compare.add_argument("--threshold-time-ns", default="0")
    compare.add_argument("--focus-slices")
    compare.add_argument(
        "--focus-boundaries",
        "--focus-scopes",
        dest="focus_boundaries",
    )
    compare.add_argument(
        "--emit-goalloop-metrics",
        action="store_true",
        help=(
            "Print a GOALLOOP_METRICS= machine line after the verdict or "
            "receipt JSON so a goalloop gate reports the measured deltas."
        ),
    )
    compare.add_argument(
        "--emit-eval-evidence",
        action="store_true",
        help=(
            "Print a GOALLOOP_EVIDENCE= machine line after the verdict or "
            "receipt JSON (merged by the goalloop adapter into the "
            "observation's evidence_metadata)."
        ),
    )
    compare.add_argument("--output")
    compare.set_defaults(handler=_contracted(run_compare))

    facts = subparsers.add_parser(
        "facts",
        help="Export decoded pprof sample facts as stable JSON.",
    )
    facts.add_argument("--profile", required=True)
    facts.add_argument("--output")
    facts.add_argument(
        "--pretty",
        action="store_true",
        help="Indent the facts artifact for humans (default is compact JSON).",
    )
    facts.set_defaults(handler=_contracted(run_facts))


def build_parser() -> argparse.ArgumentParser:
    parser = _JsonArgumentParser(
        prog="clankerprof",
        description="Language-agnostic pprof analyzer with runtime-specific rule packs.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    parser.add_argument("--output")
    register_commands(parser.add_subparsers(dest="command", required=True))
    return parser


def _emit_json(payload: dict[str, Any]) -> None:
    # emit_lines (compare's goalloop machine lines) always print AFTER the
    # JSON so the verdict/receipt stays a parseable prefix of stdout.
    emit_lines = cast(list[str], payload.pop("emit_lines", None) or [])
    raw_output = payload.pop("raw_output", None)
    if raw_output is not None:
        print(raw_output)
    else:
        print(render_json_payload(payload))
    for line in emit_lines:
        print(line)


def _hoist_global_output(argv: Sequence[str]) -> list[str]:
    """Treat a global --output before the subcommand as the subcommand's own.

    Every clankerprof subcommand defines a local --output; without this, the
    subparser's default would silently overwrite the global value.
    """
    tokens = list(argv)
    moved: list[str] = []
    index = 0
    while index < len(tokens):
        item = tokens[index]
        if not item.startswith("-"):
            break
        if item == "--output":
            if index + 1 >= len(tokens):
                raise ValueError("--output requires a path argument.")
            moved = tokens[index : index + 2]
            del tokens[index : index + 2]
            continue
        if item.startswith("--output="):
            moved = [item]
            del tokens[index]
            continue
        index += 1
    # Insert right after the subcommand token (not at the end) so a local
    # --output typed later still wins per the last-wins option rule.
    insert_at = index + 1 if index < len(tokens) else len(tokens)
    return tokens[:insert_at] + moved + tokens[insert_at:]


# Options whose values are filesystem paths. Rust's clap PathBuf parser
# rejects an explicitly-supplied empty value; Python's argparse accepts it and
# truthiness guards then treated it as absent — validate centrally instead
# (message text is engine-specific per the documented usage-error precedent).
_PATH_OPTION_DESTS = frozenset(
    {
        "after",
        "before",
        "config",
        "cpu_attributables",
        "facts",
        "output",
        "profile",
        "ruby_core_classes",
        "runtime_rules",
        "semantic_callers_csv",
        "slices",
    }
)


def _reject_empty_path_options(args: argparse.Namespace) -> None:
    for dest in sorted(_PATH_OPTION_DESTS):
        value = getattr(args, dest, None)
        flag = "--" + dest.replace("_", "-")
        # --before/--after are repeatable (action='append'), so their value is a
        # list; an empty element is still an empty path and must fail closed.
        if isinstance(value, list):
            items = cast(list[object], value)
            if any(isinstance(item, str) and not item for item in items):
                raise ValueError(f"{flag} requires a non-empty path.")
        elif isinstance(value, str) and not value:
            raise ValueError(f"{flag} requires a non-empty path.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        resolved_argv = list(sys.argv[1:]) if argv is None else list(argv)
        args = parser.parse_args(_hoist_global_output(resolved_argv))
        _reject_empty_path_options(args)
        payload = cast(dict[str, Any], args.handler(args))
        _emit_json(payload)
        if payload.get("tool") == "clankerprof_compare" and payload.get(
            "has_regression"
        ):
            return EXIT_REGRESSION
        return 0
    except ValueError as exc:
        print(
            json.dumps({"ok": False, "error": str(exc)}, sort_keys=True),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
