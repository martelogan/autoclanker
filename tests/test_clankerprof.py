from __future__ import annotations

import argparse
import gzip
import json

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest

import clankerprof.cli as clankerprof_cli
import clankerprof.scopes as clankerprof_scopes

from autoclanker.cli import main as autoclanker_main
from clankerprof.analysis import (
    DEFAULT_RUNTIME_RULES,
    AttributionRule,
    BoundaryAnalysisOptions,
    BoundaryCategoryDefinition,
    BoundaryDefinition,
    BoundaryDomainDefinition,
    FramePredicateExpr,
    SliceAnalysisOptions,
    SliceDefinition,
    TargetAnalysisOptions,
    analyze_boundaries,
    analyze_boundary_facts,
    analyze_slice_facts,
    analyze_slices,
    analyze_target_facts,
    analyze_targets,
    categorize_ruby_frame,
    extract_gem_name,
    extract_library_name,
    frame_predicate_expr,
    is_runtime_stdlib_path,
    load_default_ruby_core_classes,
    match_category_pattern,
    match_path_pattern,
    parse_frame_predicates,
    ruby_rules,
    runtime_rules_from_file,
)
from clankerprof.cli import main as clankerprof_main
from clankerprof.compare import (
    COMPARE_SCHEMA_VERSION,
    CompareOptions,
    compare_boundary_json,
    compare_json,
    compare_runs_json,
    compare_slice_json,
)
from clankerprof.facts import (
    SAMPLE_FACTS_SCHEMA_VERSION,
    ProfileFactIndex,
    dumps_sample_facts,
    loads_sample_facts,
    sample_facts_to_jsonable,
)
from clankerprof.model import Frame, ValueType
from clankerprof.proto import PprofDecodeError, decode_profile_bytes, load_profile
from clankerprof.render import (
    render_boundary_json,
    render_json_payload,
    render_semantic_callers_csv,
    render_slice_json,
    render_target_csv,
    render_target_json,
    render_target_text,
)
from clankerprof.rules import (
    RuntimeRuleSet,
    load_runtime_rules,
    load_runtime_rules_file,
)
from tests.compliance import covers
from tests.fixtures.pprof_builder import PprofFixtureBuilder


def _target_profile_bytes(*, gzipped: bool = False) -> bytes:
    builder = PprofFixtureBuilder.create()
    target = builder.location(
        builder.function("Target#render", "/app/responders/target.rb")
    )
    template = builder.location(
        builder.function("Template#emit", "/app/templates/view.rb")
    )
    template_native = builder.location(
        builder.function("TemplateEngine::Native#render", "<cfunc>")
    )
    gem = builder.location(
        builder.function("OtherGem#run", "/gems/other-gem/lib/run.rb")
    )
    random = builder.location(builder.function("RandomWork", "/elsewhere/random.rb"))
    builder.sample((template, target), 1_000_000)
    builder.sample((template_native, target), 3_000_000)
    builder.sample((random, gem, target), 4_000_000)
    return builder.encode(gzipped=gzipped)


def _ruby_profile_bytes() -> bytes:
    builder = PprofFixtureBuilder.create()
    target = builder.location(
        builder.function("Target#render", "/app/responders/target.rb")
    )
    app = builder.location(
        builder.function("App::Presenter#build", "/app/presenter.rb")
    )
    string_gsub = builder.location(builder.function("String#gsub", "<cfunc>"))
    statsd = builder.location(
        builder.function(
            "StatsD::Instrument::Aggregator#increment",
            "/gems/statsd-instrument/lib/statsd/instrument/aggregator.rb",
        )
    )
    kernel_clone = builder.location(
        builder.function("Kernel#clone", "<internal:kernel>")
    )
    marshal_load = builder.location(builder.function("Marshal.load", "<cfunc>"))
    template_native = builder.location(
        builder.function("TemplateEngine::Native#render", "<cfunc>")
    )
    builder.sample((string_gsub, app, target), 1_000_000_000)
    builder.sample((kernel_clone, statsd, target), 2_000_000_000)
    builder.sample((marshal_load, target), 3_000_000_000)
    builder.sample((template_native, target), 4_000_000_000)
    return builder.encode()


def _ruby_core_classes() -> set[str]:
    return {
        "Array",
        "BigDecimal",
        "CGI",
        "Class",
        "Digest",
        "Dir",
        "Enumerable",
        "Enumerator",
        "File",
        "GC",
        "Hash",
        "Integer",
        "IO",
        "JSON",
        "Kernel",
        "Marshal",
        "Module",
        "Monitor",
        "Object",
        "Psych",
        "Ractor",
        "Random",
        "Set",
        "String",
        "StringScanner",
        "Thread",
        "Time",
        "YAML",
    }


def _legacy_flag_matrix_profile_bytes() -> bytes:
    builder = PprofFixtureBuilder.create()
    target = builder.location(
        builder.function(
            "Example::HtmlResponder#render_template",
            "/app/controllers/responders/base_html_responder.rb",
        )
    )

    string_gsub = builder.location(builder.function("String#gsub", "<cfunc>"))
    array_map = builder.location(builder.function("Array#map", "<internal:array>"))
    hash_each = builder.location(builder.function("Hash#each", "<internal:array>"))
    monitor_sync = builder.location(builder.function("Monitor#synchronize", "<cfunc>"))
    time_at = builder.location(builder.function("Time.at", "<internal:timev>"))
    kernel_clone = builder.location(
        builder.function("Kernel#clone", "<internal:kernel>")
    )
    gc_stat = builder.location(builder.function("GC.stat", "<internal:gc>"))
    statsd = builder.location(
        builder.function(
            "StatsD::Instrument::Aggregator#increment",
            "/gems/statsd-instrument/lib/statsd/aggregator.rb",
        )
    )
    opentelemetry = builder.location(
        builder.function(
            "OpenTelemetry::SDK::Trace::Span#attributes",
            "/gems/opentelemetry-sdk/lib/opentelemetry/trace/span.rb",
        )
    )
    message_codec = builder.location(
        builder.function(
            "MessageCodec::Types.time_unpack",
            "/gems/message-codec/lib/message_codec.rb",
        )
    )
    i18n = builder.location(
        builder.function("I18n::Backend::Base#translate", "/gems/i18n/lib/i18n.rb")
    )
    marshal_load = builder.location(builder.function("Marshal.load", "<cfunc>"))
    openssl = builder.location(
        builder.function("OpenSSL::Digest#initialize", "<cfunc>")
    )
    template_native = builder.location(
        builder.function("TemplateEngine::Native#render", "<cfunc>")
    )

    builder.sample((string_gsub, statsd, target), 1_000_000_000)
    builder.sample((kernel_clone, opentelemetry, target), 2_000_000_000)
    builder.sample((marshal_load, target), 1_500_000_000)
    builder.sample((array_map, target), 1_000_000_000)
    builder.sample((monitor_sync, target), 500_000_000)
    builder.sample((time_at, message_codec, target), 800_000_000)
    builder.sample((openssl, target), 600_000_000)
    builder.sample((template_native, target), 1_200_000_000)
    builder.sample((gc_stat, target), 100_000_000)
    builder.sample((hash_each, i18n, target), 700_000_000)
    return builder.encode()


def _main_category_profile_bytes() -> bytes:
    builder = PprofFixtureBuilder.create()
    target = builder.location(
        builder.function(
            "Example::HtmlResponder#render_template",
            "/app/responders/base_html_responder.rb",
        )
    )
    marshal_load = builder.location(builder.function("Marshal.load", "/app/file.rb"))
    json_parse = builder.location(builder.function("JSON.parse", "/app/parser.rb"))
    io_read = builder.location(builder.function("IO.read", "<cfunc>"))
    trilogy = builder.location(builder.function("Trilogy#query", "<cfunc>"))
    statsd = builder.location(builder.function("StatsD.increment", "<cfunc>"))
    otel = builder.location(
        builder.function(
            "OpenTelemetry::Trace#span", "/gems/opentelemetry/lib/trace.rb"
        )
    )
    active_support = builder.location(
        builder.function(
            "ActiveSupport::Cache#fetch", "/gems/activesupport/lib/cache.rb"
        )
    )
    i18n = builder.location(
        builder.function("I18n.translate", "/gems/i18n/lib/i18n.rb")
    )

    builder.sample((marshal_load, target), 2_000_000_000)
    builder.sample((json_parse, target), 1_000_000_000)
    builder.sample((io_read, target), 1_500_000_000)
    builder.sample((trilogy, target), 1_000_000_000)
    builder.sample((statsd, target), 800_000_000)
    builder.sample((otel, target), 700_000_000)
    builder.sample((active_support, target), 1_200_000_000)
    builder.sample((i18n, target), 800_000_000)
    return builder.encode()


def _request_rendering_profile_bytes() -> bytes:
    builder = PprofFixtureBuilder.create()
    request = builder.location(
        builder.function("RequestHandler#render_response", "/app/http/request.rb")
    )
    view_model = builder.location(
        builder.function("ReportView#build", "/app/view_models/report_view.rb")
    )
    component = builder.location(
        builder.function("ComponentRenderer#render", "/app/components/product_card.rb")
    )
    cache = builder.location(
        builder.function(
            "CacheClient#get_multi",
            "/vendor/cache-client-1.2.3/lib/client.rb",
        )
    )
    template_engine = builder.location(
        builder.function("TemplateEngine::Native#render", "<cfunc>")
    )
    router = builder.location(
        builder.function("Router#dispatch", "/app/http/router.rb")
    )
    background_job = builder.location(
        builder.function("BackgroundJob#perform", "/app/jobs/background_job.rb")
    )
    builder.sample((view_model, request), 10_000_000)
    builder.sample((component, request), 20_000_000)
    builder.sample((cache, component, request), 30_000_000)
    builder.sample((template_engine, component, request), 40_000_000)
    builder.sample((router,), 50_000_000)
    builder.sample((background_job,), 60_000_000)
    return builder.encode()


def _boundary_decomposition_profile_bytes(sample_repetitions: int = 1) -> bytes:
    builder = PprofFixtureBuilder.create()
    request = builder.location(
        builder.function("RequestHandler#render_response", "/app/http/request.rb")
    )
    middleware = builder.location(
        builder.function("MiddlewareStack#call", "/app/http/middleware.rb")
    )
    template = builder.location(
        builder.function("TemplateRenderer#render", "/app/rendering/template.rb")
    )
    component = builder.location(
        builder.function("ComponentRenderer#render", "/app/components/card.rb")
    )
    view_model = builder.location(
        builder.function("ReportView#build", "/app/view_models/report_view.rb")
    )
    cache = builder.location(
        builder.function(
            "CacheClient#get_multi",
            "/srv/vendor/cache-client-1.2.3/lib/client.rb",
        )
    )
    json_generate = builder.location(
        builder.function("JSON.generate", "/runtime/json/encoder.rb")
    )
    worker = builder.location(
        builder.function("BackgroundJob#perform", "/app/jobs/background_job.rb")
    )
    for _ in range(sample_repetitions):
        builder.sample((view_model, template, request, middleware), 10_000_000)
        builder.sample((component, template, request, middleware), 20_000_000)
        builder.sample((cache, component, template, request, middleware), 30_000_000)
        builder.sample(
            (json_generate, view_model, template, request, middleware),
            40_000_000,
        )
        builder.sample((worker,), 50_000_000)
    return builder.encode()


def _descendant_attribute_profile_bytes() -> bytes:
    builder = PprofFixtureBuilder.create()
    request = builder.location(
        builder.function("RequestHandler#render_response", "/app/http/request.rb")
    )
    component = builder.location(
        builder.function("ComponentRenderer#render", "/app/components/card.rb")
    )
    wrapper = builder.location(
        builder.function("TelemetryWrapper#call", "/app/lib/telemetry.rb")
    )
    cache = builder.location(
        builder.function("CacheClient#get", "/vendor/cache-client-1.2.3/lib/client.rb")
    )
    builder.sample((cache, wrapper, component, request), 70_000_000)
    return builder.encode()


def _slice_semantics_profile_bytes() -> bytes:
    builder = PprofFixtureBuilder.create()
    request = builder.location(
        builder.function("RequestHandler#render_response", "/app/http/request.rb")
    )
    component = builder.location(
        builder.function("ComponentRenderer#render", "/app/components/card.rb")
    )
    native = builder.location(builder.function("NativeRenderer#render", "<cfunc>"))
    gem = builder.location(
        builder.function("Instrumentation#wrap", "/gems/statsd-instrument/lib/wrap.rb")
    )
    gc_mark = builder.location(builder.function("(marking)", "<internal:gc>"))

    builder.sample((native, component, request), 10_000_000)
    builder.sample((gem,), 20_000_000)
    builder.sample((gc_mark, request), 30_000_000)
    return builder.encode()


def _stdlib_caller_profile_bytes() -> bytes:
    builder = PprofFixtureBuilder.create()
    target = builder.location(
        builder.function("Target#render", "/app/responders/target.rb")
    )
    app = builder.location(builder.function("App::Presenter#call", "/app/presenter.rb"))
    forwardable = builder.location(
        builder.function(
            "Forwardable#_delegator_method", "/usr/local/lib/ruby/3.2.0/forwardable.rb"
        )
    )
    string_gsub = builder.location(builder.function("String#gsub", "<cfunc>"))
    builder.sample((string_gsub, forwardable, app, target), 12_000_000)
    return builder.encode()


def _inline_target_profile_bytes() -> bytes:
    builder = PprofFixtureBuilder.create()
    leaf = builder.function("InlineLeaf#work", "/app/inline_leaf.rb")
    target = builder.function("Target#render", "/app/responders/target.rb")
    inline_location = builder.inline_location((leaf, target))
    builder.sample((inline_location,), 9_000_000)
    return builder.encode()


def _folded_location_profile_bytes() -> bytes:
    builder = PprofFixtureBuilder.create()
    target = builder.location(
        builder.function("Target#render", "/app/responders/target.rb")
    )
    folded_leaf = builder.folded_location(
        builder.function("FoldedLeaf#work", "/app/folded_leaf.rb")
    )
    builder.sample((folded_leaf, target), 6_000_000)
    return builder.encode()


def _non_contiguous_function_id_profile_bytes() -> bytes:
    builder = PprofFixtureBuilder.create()
    target = builder.function("Target#render", "/app/responders/target.rb")
    leaf = builder.function("Leaf#work", "/app/leaf.rb")
    target_entry = builder.functions[target - 1]
    leaf_entry = builder.functions[leaf - 1]
    builder.functions[target - 1] = (100, target_entry[1], target_entry[2])
    builder.functions[leaf - 1] = (250, leaf_entry[1], leaf_entry[2])
    leaf_location = builder.location(250)
    target_location = builder.location(100)
    builder.sample((leaf_location, target_location), 13_000_000)
    return builder.encode()


def _legacy_no_enhanced_profile_bytes() -> bytes:
    builder = PprofFixtureBuilder.create()
    target = builder.location(
        builder.function("Target#render", "/app/responders/target.rb")
    )
    app_caller = builder.location(
        builder.function("App::Renderer#render", "/app/renderers/app_renderer.rb")
    )
    native_leaf = builder.location(builder.function("NativeExtension#work", "<cfunc>"))
    builder.sample((native_leaf, app_caller, target), 5_000_000)
    return builder.encode()


def _rule_driven_native_path_profile_bytes() -> bytes:
    builder = PprofFixtureBuilder.create()
    request = builder.location(
        builder.function("RequestHandler#render_response", "/app/http/request.rb")
    )
    component = builder.location(
        builder.function("ComponentRenderer#render", "/app/components/card.rb")
    )
    native_runtime = builder.location(
        builder.function(
            "RuntimeCore#dispatch",
            "/opt/runtime/ruby/4.0.0/core/runtime_core.rb",
        )
    )
    builder.sample((native_runtime, component, request), 15_000_000)
    return builder.encode()


def _uncollapsible_profile_bytes() -> bytes:
    builder = PprofFixtureBuilder.create()
    root = builder.location(builder.function("Root#call", "/app/root.rb"))
    collapsed_mid = builder.location(builder.function("Collapsed#wrap", "/app/mid.rb"))
    collapsed_leaf = builder.location(
        builder.function("Collapsed#leaf", "/app/leaf.rb")
    )
    builder.sample((collapsed_leaf, collapsed_mid, root), 40_000_000)
    return builder.encode()


@covers("M9-001")
def test_clankerprof_decodes_raw_and_gzipped_pprof_profiles() -> None:
    raw = decode_profile_bytes(_target_profile_bytes())
    gzipped = decode_profile_bytes(_target_profile_bytes(gzipped=True))

    assert len(raw.samples) == 3
    assert len(gzipped.samples) == 3
    assert raw.stack_for_sample(raw.samples[0])[0].name == "Template#emit"
    assert gzipped.stack_for_sample(gzipped.samples[1])[0].filename == "<cfunc>"


@covers("M9-002")
def test_clankerprof_expands_inline_location_frames_for_target_traversal() -> None:
    profile = decode_profile_bytes(_inline_target_profile_bytes())
    stack = profile.stack_for_sample(profile.samples[0])
    assert [frame.name for frame in stack] == ["InlineLeaf#work", "Target#render"]

    results = analyze_targets(
        profile,
        {"Target#render": {"Application": r"[/\\]app[/\\]"}},
    )["Target#render"]

    assert results["Application"].cpu_time == 9_000_000
    assert results["Application"].functions["InlineLeaf#work"].cpu_time == 9_000_000


@covers("M9-001")
def test_clankerprof_supports_non_contiguous_pprof_function_ids() -> None:
    profile = decode_profile_bytes(_non_contiguous_function_id_profile_bytes())
    assert sorted(profile.functions) == [100, 250]

    stack = profile.stack_for_sample(profile.samples[0])
    assert [frame.function_id for frame in stack] == [250, 100]
    assert [frame.name for frame in stack] == ["Leaf#work", "Target#render"]

    results = analyze_targets(
        profile,
        {"Target#render": {"Application": r"[/\\]app[/\\]"}},
    )["Target#render"]

    assert results["Application"].cpu_time == 13_000_000
    assert results["Application"].functions["Leaf#work"].cpu_time == 13_000_000


@covers("M9-001", "M9-002")
def test_clankerprof_sample_facts_are_the_shared_projection_surface() -> None:
    profile = decode_profile_bytes(_inline_target_profile_bytes())
    profile_facts = profile.to_sample_facts()
    facts = profile.sample_facts()

    assert profile_facts.samples == facts
    assert profile_facts.total_primary_value == 9_000_000
    assert profile_facts.empty_sample_count == 0
    assert profile_facts.non_empty_sample_count == 1
    assert profile_facts.non_empty_samples() == facts
    assert profile.total_primary_value() == 9_000_000
    assert len(facts) == 1
    assert facts[0].sample_index == 0
    assert facts[0].primary_value == 9_000_000
    assert facts[0].leaf is not None
    assert facts[0].leaf.name == "InlineLeaf#work"
    assert [frame.name for frame in facts[0].stack] == [
        "InlineLeaf#work",
        "Target#render",
    ]
    assert [frame.location_id for frame in facts[0].stack] == [1, 1]


@covers("M9-001", "M9-006")
def test_clankerprof_sample_facts_export_round_trips_projection_inputs() -> None:
    profile = decode_profile_bytes(_request_rendering_profile_bytes())
    config = {
        "RequestHandler#render_response": {
            "View Model": "app/view_models/**",
            "Components": "path:app/components/**",
            "Cache Client": "library:cache-client",
        }
    }

    exported = sample_facts_to_jsonable(profile.to_sample_facts())
    assert exported["schema_version"] == SAMPLE_FACTS_SCHEMA_VERSION
    assert exported["summary"] == {
        "empty_sample_count": 0,
        "non_empty_sample_count": 6,
        "sample_count": 6,
        "total_primary_value": 210_000_000,
    }
    imported = loads_sample_facts(json.dumps(exported))

    assert imported == profile.to_sample_facts()
    assert render_target_json(
        analyze_target_facts(imported, config)
    ) == render_target_json(analyze_targets(profile, config))
    options = SliceAnalysisOptions(
        slices=(
            SliceDefinition("components", ("app/components/**",)),
            SliceDefinition("default", is_default=True),
        ),
        collapse=("library:*",),
        unattributed_libraries=1,
    )
    imported_slice_json = render_slice_json(
        analyze_slice_facts(imported, options), options
    )
    profile_slice_json = render_slice_json(analyze_slices(profile, options), options)
    assert imported_slice_json == profile_slice_json


@covers("M9-001", "M9-006")
def test_clankerprof_sample_facts_import_rejects_malformed_frames() -> None:
    profile = decode_profile_bytes(_request_rendering_profile_bytes())
    exported = sample_facts_to_jsonable(profile.to_sample_facts())
    samples = cast(list[dict[str, object]], exported["samples"])
    samples[0]["stack"] = ["not-a-frame"]

    with pytest.raises(ValueError, match="stack entries must be frame indexes"):
        loads_sample_facts(json.dumps(exported))

    exported = sample_facts_to_jsonable(profile.to_sample_facts())
    samples = cast(list[dict[str, object]], exported["samples"])
    samples[0]["stack"] = [10_000]
    with pytest.raises(ValueError, match="frame index 10000 is out of range"):
        loads_sample_facts(json.dumps(exported))

    exported = sample_facts_to_jsonable(profile.to_sample_facts())
    frames = cast(list[list[object]], exported["frames"])
    frames[0] = frames[0][:5]
    with pytest.raises(ValueError, match="six-element array"):
        loads_sample_facts(json.dumps(exported))

    exported = sample_facts_to_jsonable(profile.to_sample_facts())
    summary = cast(dict[str, object], exported["summary"])
    summary["total_primary_value"] = 1
    with pytest.raises(ValueError, match="summary total does not match"):
        loads_sample_facts(json.dumps(exported))


def _multi_value_profile_bytes(
    *,
    default_sample_type: str | None = None,
    packed_samples: bool = False,
) -> bytes:
    builder = PprofFixtureBuilder.create(
        sample_types=(("samples", "count"), ("cpu", "nanoseconds")),
        default_sample_type=default_sample_type,
        period_type=("cpu", "nanoseconds"),
        period=10_000_000,
    )
    handler = builder.location(
        builder.function("RequestHandler#call", "/srv/app/handler.py")
    )
    worker = builder.location(builder.function("Worker#perform", "/srv/app/worker.py"))
    builder.sample((worker, handler), (3, 30_000_000))
    builder.sample((handler,), (2, 20_000_000))
    return builder.encode(packed_samples=packed_samples)


def _recursive_target_profile_bytes() -> bytes:
    builder = PprofFixtureBuilder.create()
    target = builder.location(builder.function("Target#render", "/srv/app/target.py"))
    helper = builder.location(builder.function("Helper#step", "/srv/app/helper.py"))
    leaf = builder.location(builder.function("Leaf#work", "/srv/app/leaf.py"))
    builder.sample((leaf, target, helper, target), 8_000_000)
    builder.sample((leaf, target), 2_000_000)
    return builder.encode()


def test_clankerprof_targets_recursive_frames_count_once_per_sample() -> None:
    profile = decode_profile_bytes(_recursive_target_profile_bytes())
    config = {"Target#render": {"App": "path:srv/app"}}

    categories = analyze_targets(profile, config)["Target#render"]
    total = sum(stats.cpu_time for stats in categories.values())
    assert total == 10_000_000
    assert sum(stats.sample_count for stats in categories.values()) == 2

    rendered = render_target_json(analyze_targets(profile, config))
    parents = cast(dict[str, Any], rendered["parents"])
    assert parents["Target#render"]["total_time_ns"] == 10_000_000


def test_clankerprof_target_category_precedence_and_tie_order() -> None:
    builder = PprofFixtureBuilder.create()
    target = builder.location(builder.function("Target#render", "/srv/app/target.py"))
    zebra = builder.location(builder.function("ZebraWork#run", "/srv/app/zone/z.py"))
    alpha = builder.location(builder.function("AlphaWork#run", "/srv/app/azone/a.py"))
    shared = builder.location(builder.function("BothWork#run", "/srv/app/shared/b.py"))
    builder.sample((zebra, target), 5_000_000)
    builder.sample((alpha, target), 5_000_000)
    builder.sample((shared, target), 2_000_000)

    config = {
        "Target#render": {
            "Zebra": "path:srv/app/zone",
            "Alpha": "path:srv/app/azone",
            "Shared Z": "path:srv/app/shared",
            "Shared A": "path:srv/app/shared",
        }
    }
    profile = decode_profile_bytes(builder.encode())
    rendered = render_target_json(analyze_targets(profile, config))
    parent = cast(
        dict[str, Any],
        cast(dict[str, Any], rendered["parents"])["Target#render"],
    )
    names = [
        cast(str, category["name"])
        for category in cast(list[dict[str, Any]], parent["categories"])
    ]
    assert names == ["Zebra", "Alpha", "Shared Z"]


def test_clankerprof_primary_value_defaults_to_last_value_type() -> None:
    profile = decode_profile_bytes(_multi_value_profile_bytes())
    assert profile.sample_types == (
        ValueType(type_name="samples", unit="count"),
        ValueType(type_name="cpu", unit="nanoseconds"),
    )
    assert profile.period_type == ValueType(type_name="cpu", unit="nanoseconds")
    assert profile.period == 10_000_000
    assert profile.primary_value_index == 1

    facts = profile.to_sample_facts()
    assert facts.total_primary_value == 50_000_000
    assert [fact.primary_value for fact in facts.samples] == [30_000_000, 20_000_000]


def test_clankerprof_primary_value_honors_default_sample_type() -> None:
    profile = decode_profile_bytes(
        _multi_value_profile_bytes(default_sample_type="samples")
    )
    assert profile.default_sample_type == "samples"
    assert profile.primary_value_index == 0
    assert profile.to_sample_facts().total_primary_value == 5


def test_clankerprof_primary_value_unknown_default_falls_back_to_last() -> None:
    profile = decode_profile_bytes(
        _multi_value_profile_bytes(default_sample_type="walltime")
    )
    assert profile.primary_value_index == 1
    assert profile.to_sample_facts().total_primary_value == 50_000_000


def test_clankerprof_decodes_packed_sample_encoding_identically() -> None:
    unpacked = decode_profile_bytes(_multi_value_profile_bytes())
    packed = decode_profile_bytes(_multi_value_profile_bytes(packed_samples=True))
    assert packed == unpacked


def test_clankerprof_decodes_signed_int64_fields_as_twos_complement() -> None:
    builder = PprofFixtureBuilder.create()
    negative_line = builder.location(
        builder.function("Native#call", "<cfunc>"),
        line=-1,
    )
    builder.sample((negative_line,), -5)

    profile = decode_profile_bytes(builder.encode())
    frame = profile.stack_for_sample(profile.samples[0])[0]
    assert frame.line == -1
    assert profile.samples[0].values == (-5,)
    assert profile.samples[0].primary_value == -5


def test_clankerprof_facts_replay_matches_direct_decode_for_multi_value() -> None:
    profile = decode_profile_bytes(_multi_value_profile_bytes())
    facts = profile.to_sample_facts()

    imported = loads_sample_facts(dumps_sample_facts(facts))
    assert imported == facts
    assert imported.primary_value_index == 1
    assert imported.value_types == facts.value_types
    assert imported.period == 10_000_000

    config = {"RequestHandler#call": {"Workers": "path:srv/app"}}
    assert render_target_json(
        analyze_target_facts(imported, config)
    ) == render_target_json(analyze_target_facts(facts, config))


def test_clankerprof_facts_import_accepts_v1_payloads() -> None:
    payload = {
        "schema_version": "clankerprof.sample_facts.v1",
        "tool": "clankerprof_facts",
        "summary": {
            "sample_count": 1,
            "empty_sample_count": 0,
            "non_empty_sample_count": 1,
            "total_primary_value": 7,
        },
        "samples": [
            {
                "sample_index": 0,
                "primary_value": 7,
                "values": [7, 9],
                "location_ids": [1],
                "is_empty": False,
                "stack": [
                    {
                        "location_id": 1,
                        "function_id": 1,
                        "name": "Legacy#call",
                        "filename": "/srv/app/legacy.py",
                        "line": 3,
                        "location_is_folded": False,
                    }
                ],
            }
        ],
    }

    imported = loads_sample_facts(json.dumps(payload))
    assert imported.total_primary_value == 7
    assert imported.samples[0].stack[0].name == "Legacy#call"
    assert imported.primary_value_index == 0


def test_clankerprof_facts_import_rejects_unknown_schema_version() -> None:
    with pytest.raises(ValueError, match="Unsupported sample facts schema version"):
        loads_sample_facts(
            json.dumps({"schema_version": "clankerprof.sample_facts.v9"})
        )


def test_clankerprof_facts_export_is_compact_with_pretty_opt_in() -> None:
    facts = decode_profile_bytes(_multi_value_profile_bytes()).to_sample_facts()

    compact = dumps_sample_facts(facts)
    assert "\n" not in compact
    assert '"schema_version":"clankerprof.sample_facts.v2"' in compact

    pretty = dumps_sample_facts(facts, pretty=True)
    assert pretty.startswith("{\n  ")
    assert json.loads(pretty) == json.loads(compact)


def _compare_slice_report(slices: list[dict[str, object]]) -> dict[str, Any]:
    return {
        "tool": "clankerprof_slices",
        "summary": {
            "matching_time_ns": 100,
            "total_time_ns": 100,
            "matching_pct": 100.0,
        },
        "slices": slices,
    }


def _compare_boundary_report(boundaries: list[dict[str, object]]) -> dict[str, Any]:
    return {
        "tool": "clankerprof_boundaries",
        "summary": {"total_time_ns": 1_000},
        "boundaries": boundaries,
    }


def test_clankerprof_compare_new_rows_emit_finite_json() -> None:
    before = _compare_slice_report([{"name": "existing", "pct": 50.0, "frames": []}])
    after = _compare_slice_report(
        [
            {"name": "existing", "pct": 40.0, "frames": []},
            {"name": "brand-new", "pct": 10.0, "frames": []},
        ]
    )

    compared = compare_slice_json(before, after)
    by_name = {
        cast(str, row["name"]): row
        for row in cast(list[dict[str, Any]], compared["slices"])
    }
    assert by_name["brand-new"]["delta_rel"] is None
    assert by_name["existing"]["delta_rel"] == -20.0

    rendered = render_json_payload(compared)
    assert "Infinity" not in rendered

    boundary_compared = compare_boundary_json(
        _compare_boundary_report([]),
        _compare_boundary_report([{"name": "fresh", "pct_of_profile": 12.0}]),
    )
    fresh_row = cast(list[dict[str, Any]], boundary_compared["rows"])[0]
    assert fresh_row["delta_rel"] is None
    assert "Infinity" not in render_json_payload(boundary_compared)


def test_clankerprof_compare_absolute_speedup_is_not_a_regression() -> None:
    # The verifier probe: the profile got 2x absolutely faster (10s -> 5s),
    # the app slice's share rose 50% -> 60% while its absolute time fell
    # 5e9 -> 3e9 ns. The legacy share-only gate false-flagged this; the
    # dual-axis gate must not.
    before: dict[str, Any] = {
        "tool": "clankerprof_slices",
        "summary": {"total_time_ns": 10_000_000_000},
        "slices": [
            {"name": "app", "pct": 50.0, "time_ns": 5_000_000_000},
            {"name": "other", "pct": 50.0, "time_ns": 5_000_000_000},
        ],
    }
    after: dict[str, Any] = {
        "tool": "clankerprof_slices",
        "summary": {"total_time_ns": 5_000_000_000},
        "slices": [
            {"name": "app", "pct": 60.0, "time_ns": 3_000_000_000},
            {"name": "other", "pct": 40.0, "time_ns": 2_000_000_000},
        ],
    }
    compared = compare_slice_json(before, after)
    assert compared["has_regression"] is False
    assert compared["schema_version"] == COMPARE_SCHEMA_VERSION
    rows = {
        cast(str, row["name"]): row
        for row in cast(list[dict[str, Any]], compared["slices"])
    }
    app = rows["app"]
    assert app["status"] == "stable"
    assert app["gate_basis"] == "share_and_time"
    assert app["delta_time_ns"] == -2_000_000_000
    assert app["before_time_ns"] == 5_000_000_000
    assert app["after_time_ns"] == 3_000_000_000

    # A genuine dual-axis regression (share AND absolute time up) still gates.
    slower: dict[str, Any] = {
        "tool": "clankerprof_slices",
        "summary": {"total_time_ns": 12_000_000_000},
        "slices": [
            {"name": "app", "pct": 60.0, "time_ns": 7_200_000_000},
            {"name": "other", "pct": 40.0, "time_ns": 4_800_000_000},
        ],
    }
    regressed = compare_slice_json(before, slower)
    assert regressed["has_regression"] is True

    # Boundary rows resolve their absolute time from the exact keys the render
    # layer emits: 'total_time_ns' for boundaries, 'time_ns' for buckets.
    boundary_before: dict[str, Any] = {
        "tool": "clankerprof_boundaries",
        "summary": {"total_time_ns": 10_000_000_000},
        "boundaries": [
            {
                "name": "render",
                "pct_of_profile": 50.0,
                "total_time_ns": 5_000_000_000,
                "buckets": [{"name": "app", "pct": 50.0, "time_ns": 5_000_000_000}],
            }
        ],
    }
    boundary_after: dict[str, Any] = {
        "tool": "clankerprof_boundaries",
        "summary": {"total_time_ns": 5_000_000_000},
        "boundaries": [
            {
                "name": "render",
                "pct_of_profile": 60.0,
                "total_time_ns": 3_000_000_000,
                "buckets": [{"name": "app", "pct": 60.0, "time_ns": 3_000_000_000}],
            }
        ],
    }
    boundary_compared = compare_boundary_json(boundary_before, boundary_after)
    assert boundary_compared["has_regression"] is False
    assert boundary_compared["schema_version"] == COMPARE_SCHEMA_VERSION
    for row in cast(list[dict[str, Any]], boundary_compared["rows"]):
        assert row["status"] == "stable"
        assert row["gate_basis"] == "share_and_time"
        assert row["delta_time_ns"] == -2_000_000_000


def test_clankerprof_compare_share_only_rows_keep_legacy_gate() -> None:
    # Rows without time fields keep the legacy share-only gate — recorded per
    # row as gate_basis 'share_only', never silently.
    before = _compare_slice_report([{"name": "hot", "pct": 10.0, "frames": []}])
    after = _compare_slice_report([{"name": "hot", "pct": 50.0, "frames": []}])
    compared = compare_slice_json(before, after)
    assert compared["has_regression"] is True
    row = cast(list[dict[str, Any]], compared["slices"])[0]
    assert row["status"] == "regression"
    assert row["gate_basis"] == "share_only"
    assert row["delta_time_ns"] is None
    assert row["before_time_ns"] is None
    assert row["after_time_ns"] is None

    # Mixed resolution (one side missing its time key) is also share-only.
    timed_after = _compare_slice_report(
        [{"name": "hot", "pct": 50.0, "time_ns": 50, "frames": []}]
    )
    mixed = compare_slice_json(before, timed_after)
    mixed_row = cast(list[dict[str, Any]], mixed["slices"])[0]
    assert mixed_row["gate_basis"] == "share_only"
    assert mixed_row["before_time_ns"] is None
    assert mixed_row["after_time_ns"] == 50
    assert mixed_row["delta_time_ns"] is None

    # A row absent from one report resolves its time to 0 (mirroring the pct
    # default), so a new row with resolved time gates on both axes.
    added = compare_slice_json(
        _compare_slice_report([]),
        _compare_slice_report([{"name": "hot", "pct": 50.0, "time_ns": 50}]),
    )
    added_row = cast(list[dict[str, Any]], added["slices"])[0]
    assert added_row["gate_basis"] == "share_and_time"
    assert added_row["before_time_ns"] == 0
    assert added_row["delta_time_ns"] == 50


def test_clankerprof_compare_time_fields_must_be_integers() -> None:
    good = _compare_slice_report([{"name": "hot", "pct": 10.0, "time_ns": 10}])
    for bad_time in (10.5, True, "10", 10**30):
        bad = _compare_slice_report([{"name": "hot", "pct": 10.0, "time_ns": bad_time}])
        with pytest.raises(
            ValueError, match=r"Slice field 'time_ns' must be an integer\."
        ):
            compare_slice_json(good, bad)
    boundary_bad = _compare_boundary_report(
        [{"name": "B", "pct_of_profile": 40.0, "total_time_ns": 1.5}]
    )
    with pytest.raises(
        ValueError, match=r"Boundary field 'total_time_ns' must be an integer\."
    ):
        compare_boundary_json(boundary_bad, boundary_bad)
    bucket_bad = _compare_boundary_report(
        [
            {
                "name": "B",
                "pct_of_profile": 40.0,
                "buckets": [{"name": "X", "pct": 10.0, "time_ns": False}],
            }
        ]
    )
    with pytest.raises(
        ValueError, match=r"Bucket field 'time_ns' must be an integer\."
    ):
        compare_boundary_json(bucket_bad, bucket_bad)
    # A delta of two in-bound values can exceed the aggregate bound: fail
    # closed rather than emit an integer the Rust core cannot represent.
    low = _compare_slice_report([{"name": "hot", "pct": 10.0, "time_ns": -(2**63)}])
    high = _compare_slice_report([{"name": "hot", "pct": 10.0, "time_ns": 2**64 - 1}])
    with pytest.raises(
        ValueError, match=r"Compare time delta for 'hot' exceeds the aggregate bound\."
    ):
        compare_slice_json(low, high)


def test_clankerprof_compare_time_threshold_flag_uses_strict_grammar(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    before_path = tmp_path / "before.json"
    after_path = tmp_path / "after.json"
    before_path.write_text(
        json.dumps(
            _compare_slice_report([{"name": "hot", "pct": 10.0, "time_ns": 10}])
        ),
        encoding="utf-8",
    )
    after_path.write_text(
        json.dumps(
            _compare_slice_report([{"name": "hot", "pct": 50.0, "time_ns": 15}])
        ),
        encoding="utf-8",
    )
    base = ["compare", "--before", str(before_path), "--after", str(after_path)]
    # Digits only: no sign, whitespace, underscores, floats, or overflow.
    for spelling in ("1_0", " 2 ", "1.5", "+1", "", "9223372036854775808"):
        exit_code = clankerprof_main([*base, f"--threshold-time-ns={spelling}"])
        assert exit_code == 2, spelling
        envelope = _error_envelope(capsys)
        assert (
            envelope["error"]
            == "Compare time threshold must be a non-negative integer."
        ), spelling
    exit_code = clankerprof_main([*base, "--threshold-time-ns=-1"])
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == "Compare time threshold must be a non-negative integer."
    # The gate is strictly-greater: a delta equal to the threshold does not
    # regress; one nanosecond below it does.
    assert clankerprof_main([*base, "--threshold-time-ns", "5"]) == 0
    capsys.readouterr()
    assert clankerprof_main([*base, "--threshold-time-ns", "4"]) == 5
    capsys.readouterr()


def test_clankerprof_compare_regression_exit_is_distinct_from_validation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # An exit-code-only consumer (goalloop gates, CI) must be able to tell a
    # measured regression (5, verdict JSON on stdout) from garbage input
    # (2, error envelope on stderr, empty stdout) — through the standalone
    # CLI and the autoclanker pprof umbrella alike.
    before_path = tmp_path / "before.json"
    after_path = tmp_path / "after.json"
    malformed_path = tmp_path / "malformed.json"
    before_path.write_text(
        json.dumps(
            _compare_slice_report([{"name": "hot", "pct": 10.0, "time_ns": 10}])
        ),
        encoding="utf-8",
    )
    after_path.write_text(
        json.dumps(
            _compare_slice_report([{"name": "hot", "pct": 50.0, "time_ns": 50}])
        ),
        encoding="utf-8",
    )
    malformed_path.write_text(
        json.dumps({"tool": "clankerprof_slices"}), encoding="utf-8"
    )

    regressing = ["compare", "--before", str(before_path), "--after", str(after_path)]
    malformed = ["compare", "--before", str(malformed_path), "--after", str(after_path)]
    for entry_point, prefix in (
        (clankerprof_main, []),
        (autoclanker_main, ["pprof"]),
    ):
        assert entry_point([*prefix, *regressing]) == 5
        captured = capsys.readouterr()
        verdict = json.loads(captured.out)
        assert verdict["has_regression"] is True
        assert verdict["tool"] == "clankerprof_compare"

        assert entry_point([*prefix, *malformed]) == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        envelope = json.loads(captured.err)
        assert envelope["ok"] is False
        assert envelope["error"]


def _timed_slice_report(
    total: int, app_pct: float, app_time: int, other_pct: float, other_time: int
) -> dict[str, Any]:
    return {
        "tool": "clankerprof_slices",
        "summary": {"total_time_ns": total},
        "slices": [
            {"name": "app", "pct": app_pct, "time_ns": app_time},
            {"name": "other", "pct": other_pct, "time_ns": other_time},
        ],
    }


def test_clankerprof_compare_multi_run_paired_gate() -> None:
    # Three runs whose mean app-share delta is +10pp with modest variance: the
    # paired t is above the dof=2 critical value, so the dual-axis regression
    # stands. Same means with huge variance fall below the critical value and
    # read 'stable' with significant False.
    befores = [
        _timed_slice_report(10_000_000_000, 50.0, 5_000_000_000, 50.0, 5_000_000_000)
        for _ in range(3)
    ]
    afters = [
        _timed_slice_report(12_000_000_000, 60.0, 7_200_000_000, 40.0, 4_800_000_000),
        _timed_slice_report(12_100_000_000, 61.0, 7_300_000_000, 39.0, 4_800_000_000),
        _timed_slice_report(11_900_000_000, 59.0, 7_100_000_000, 41.0, 4_800_000_000),
    ]
    compared = compare_runs_json(befores, afters)
    assert compared["has_regression"] is True
    assert compared["runs"] == 3
    assert compared["schema_version"] == COMPARE_SCHEMA_VERSION
    assert compared["before_total_ns"] == 10_000_000_000.0
    assert compared["before_total_ns_runs"] == [
        10_000_000_000,
        10_000_000_000,
        10_000_000_000,
    ]
    assert compared["after_total_ns_runs"] == [
        12_000_000_000,
        12_100_000_000,
        11_900_000_000,
    ]
    by_name = {
        cast(str, row["name"]): row
        for row in cast(list[dict[str, Any]], compared["slices"])
    }
    app = by_name["app"]
    assert app["status"] == "regression"
    assert app["gate_basis"] == "share_and_time"
    assert app["delta_abs"] == 10.0
    assert app["paired"] == {
        "n": 3,
        "mean_delta_pct": 10.0,
        "std_delta_pct": 1.0,
        "t_stat": 17.32050807568877,
        "significant": True,
    }

    # Same +10pp mean, wildly varying per run (deltas 40, -20, 10): t below the
    # critical value, so the regression is not significant.
    noisy_afters = [
        _timed_slice_report(12_000_000_000, 90.0, 7_000_000_000, 10.0, 5_000_000_000),
        _timed_slice_report(12_000_000_000, 30.0, 7_000_000_000, 70.0, 5_000_000_000),
        _timed_slice_report(12_000_000_000, 60.0, 7_000_000_000, 40.0, 5_000_000_000),
    ]
    noisy = compare_runs_json(befores, noisy_afters)
    assert noisy["has_regression"] is False
    noisy_app = {
        cast(str, row["name"]): row
        for row in cast(list[dict[str, Any]], noisy["slices"])
    }["app"]
    assert noisy_app["status"] == "stable"
    assert noisy_app["paired"]["mean_delta_pct"] == 10.0
    assert noisy_app["paired"]["significant"] is False


def test_clankerprof_compare_multi_run_degenerate_zero_variance() -> None:
    # Identical share-only deltas each run: the sample std is zero, so the
    # statistic is undefined (t_stat null) but the consistent positive delta is
    # significant. Share-only rows keep the recorded fallback and still gate.
    befores = [
        _compare_slice_report([{"name": "hot", "pct": 10.0, "frames": []}])
        for _ in range(3)
    ]
    afters = [
        _compare_slice_report([{"name": "hot", "pct": 50.0, "frames": []}])
        for _ in range(3)
    ]
    compared = compare_runs_json(befores, afters)
    row = cast(list[dict[str, Any]], compared["slices"])[0]
    assert row["paired"]["t_stat"] is None
    assert row["paired"]["significant"] is True
    assert row["paired"]["std_delta_pct"] == 0.0
    assert row["gate_basis"] == "share_only"
    assert compared["has_regression"] is True


def test_clankerprof_compare_multi_run_requires_equal_counts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Direct API: zero and unequal counts share one message.
    report = _compare_slice_report([{"name": "hot", "pct": 10.0}])
    for befores, afters in (([report], []), ([report, report], [report])):
        with pytest.raises(
            ValueError,
            match=(
                r"Compare requires the same number of --before and --after reports\."
            ),
        ):
            compare_runs_json(befores, afters)

    # CLI: mismatched --before/--after counts exit 2 with the shared envelope.
    before_path = tmp_path / "before.json"
    after_path = tmp_path / "after.json"
    before_path.write_text(json.dumps(report), encoding="utf-8")
    after_path.write_text(json.dumps(report), encoding="utf-8")
    exit_code = clankerprof_main(
        [
            "compare",
            "--before",
            str(before_path),
            "--after",
            str(after_path),
            "--before",
            str(before_path),
        ]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert (
        envelope["error"]
        == "Compare requires the same number of --before and --after reports."
    )


def test_clankerprof_compare_single_run_output_is_unchanged() -> None:
    # n==1 through compare_runs_json is byte-identical to the single-run
    # verdict: no 'runs'/'paired' keys, so the existing byte-parity flag matrix
    # is unaffected.
    before = _timed_slice_report(100, 10.0, 10, 90.0, 90)
    after = _timed_slice_report(100, 50.0, 50, 50.0, 50)
    via_runs = compare_runs_json([before], [after])
    direct = compare_json(before, after)
    assert via_runs == direct
    assert "runs" not in via_runs
    assert all(
        "paired" not in row for row in cast(list[dict[str, Any]], via_runs["slices"])
    )


def test_clankerprof_compare_multi_run_boundary_reports() -> None:
    # Multi-run aggregation covers boundary reports too, with the paired block
    # on every row and the same significance gate.
    def boundary(total: int, pct: float, time: int) -> dict[str, Any]:
        return {
            "tool": "clankerprof_boundaries",
            "summary": {"total_time_ns": total},
            "boundaries": [
                {
                    "name": "web",
                    "pct_of_profile": pct,
                    "total_time_ns": time,
                }
            ],
        }

    befores = [boundary(1000, 40.0, 400) for _ in range(3)]
    afters = [
        boundary(1200, 60.0, 720),
        boundary(1200, 61.0, 730),
        boundary(1200, 59.0, 710),
    ]
    compared = compare_runs_json(befores, afters)
    assert compared["projection"] == "boundaries"
    assert compared["runs"] == 3
    web = cast(list[dict[str, Any]], compared["rows"])[0]
    assert web["status"] == "regression"
    assert web["paired"]["n"] == 3
    assert web["paired"]["significant"] is True
    assert compared["has_regression"] is True


def test_clankerprof_boundary_compare_orders_top_improvements_by_magnitude() -> None:
    before = _compare_boundary_report(
        [
            {"name": "alpha", "pct_of_profile": 40.0},
            {"name": "beta", "pct_of_profile": 30.0},
            {"name": "gamma", "pct_of_profile": 20.0},
        ]
    )
    after = _compare_boundary_report(
        [
            {"name": "alpha", "pct_of_profile": 9.0},
            {"name": "beta", "pct_of_profile": 25.0},
            {"name": "gamma", "pct_of_profile": 19.5},
        ]
    )

    compared = compare_boundary_json(before, after)
    improvements = cast(list[dict[str, Any]], compared["top_improvements"])
    assert [row["name"] for row in improvements] == ["alpha", "beta", "gamma"]
    assert [row["delta_abs"] for row in improvements] == [-31.0, -5.0, -0.5]


def test_clankerprof_compare_rejects_wrong_payload_types() -> None:
    facts_like: dict[str, Any] = {"tool": "clankerprof_facts"}
    with pytest.raises(
        ValueError,
        match="must be clankerprof_slices or clankerprof_boundaries",
    ):
        compare_json(facts_like, dict(facts_like))

    with pytest.raises(ValueError, match="same clankerprof projection"):
        compare_json(
            {"tool": "clankerprof_slices"},
            {"tool": "clankerprof_boundaries"},
        )


def test_clankerprof_compare_rejects_missing_row_arrays_and_bad_numbers() -> None:
    report = _compare_slice_report([{"name": "A", "pct": 10.0, "frames": []}])
    with pytest.raises(ValueError, match="must contain a slices array"):
        compare_slice_json({"tool": "clankerprof_slices"}, report)
    with pytest.raises(ValueError, match="must contain a boundaries array"):
        compare_boundary_json(
            {"tool": "clankerprof_boundaries"},
            _compare_boundary_report([]),
        )
    with pytest.raises(ValueError, match="Slice field 'pct' must be a number"):
        compare_slice_json(
            report,
            _compare_slice_report([{"name": "A", "pct": "not-a-number"}]),
        )
    with pytest.raises(ValueError, match="Frame field 'pct' must be a number"):
        compare_slice_json(
            report,
            _compare_slice_report(
                [{"name": "A", "pct": 10.0, "frames": [{"function": "f", "pct": True}]}]
            ),
        )
    with pytest.raises(ValueError, match="field 'total_time_ns' must be an integer"):
        compare_slice_json(
            {
                "tool": "clankerprof_slices",
                "summary": {"total_time_ns": "later"},
                "slices": [],
            },
            report,
        )
    with pytest.raises(
        ValueError, match="Boundary field 'pct_of_profile' must be a number"
    ):
        compare_boundary_json(
            _compare_boundary_report([{"name": "web", "pct_of_profile": []}]),
            _compare_boundary_report([]),
        )


def test_clankerprof_compare_rejects_non_finite_thresholds() -> None:
    before = _compare_slice_report([{"name": "A", "pct": 10.0, "frames": []}])
    after = _compare_slice_report([{"name": "A", "pct": 20.0, "frames": []}])
    assert compare_slice_json(before, after)["has_regression"] is True
    for threshold in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="thresholds must be finite"):
            compare_slice_json(before, after, CompareOptions(threshold_abs=threshold))
        with pytest.raises(ValueError, match="thresholds must be finite"):
            compare_boundary_json(
                _compare_boundary_report([]),
                _compare_boundary_report([]),
                CompareOptions(threshold_rel=threshold),
            )


def test_clankerprof_compare_rejects_rows_missing_required_fields() -> None:
    good = _compare_slice_report([{"name": "hot", "pct": 10.0, "frames": []}])
    with pytest.raises(ValueError, match="Slice field 'pct' must be a number"):
        compare_slice_json(good, _compare_slice_report([{"name": "hot"}]))
    with pytest.raises(ValueError, match="Slice rows must carry a string 'name'"):
        compare_slice_json(good, _compare_slice_report([{"pct": 10.0}]))
    with pytest.raises(ValueError, match="Slice rows must be objects"):
        compare_slice_json(
            good,
            _compare_slice_report(cast(list[dict[str, object]], ["hot"])),
        )
    with pytest.raises(ValueError, match="Slice field 'frames' must be an array"):
        compare_slice_json(
            good,
            _compare_slice_report([{"name": "hot", "pct": 10.0, "frames": "junk"}]),
        )
    with pytest.raises(ValueError, match="Frame rows must be objects"):
        compare_slice_json(
            good,
            _compare_slice_report([{"name": "hot", "pct": 10.0, "frames": ["f"]}]),
        )
    with pytest.raises(ValueError, match="Frame rows must carry a string 'function'"):
        compare_slice_json(
            good,
            _compare_slice_report(
                [{"name": "hot", "pct": 10.0, "frames": [{"pct": 1.0}]}]
            ),
        )
    with pytest.raises(ValueError, match="Report summary must be an object"):
        compare_slice_json(
            {"tool": "clankerprof_slices", "slices": [{"name": "hot", "pct": 1.0}]},
            good,
        )
    with pytest.raises(ValueError, match="'total_time_ns' must be an integer"):
        compare_slice_json(
            {
                "tool": "clankerprof_slices",
                "summary": {},
                "slices": [{"name": "hot", "pct": 1.0}],
            },
            good,
        )
    with pytest.raises(ValueError, match="Boundary rows must be objects"):
        compare_boundary_json(
            _compare_boundary_report(cast(list[dict[str, object]], ["web"])),
            _compare_boundary_report([]),
        )
    with pytest.raises(ValueError, match="Bucket rows must carry a string 'name'"):
        compare_boundary_json(
            _compare_boundary_report(
                [{"name": "web", "pct_of_profile": 5.0, "buckets": [{"pct": 1.0}]}]
            ),
            _compare_boundary_report([]),
        )
    # Row-level absence stays legal: names present in only one report compare
    # against zero instead of failing field validation.
    removed = compare_slice_json(good, _compare_slice_report([]))
    assert removed["slices"][0]["after_pct"] == 0.0
    assert removed["slices"][0]["before_pct"] == 10.0


def test_clankerprof_scope_config_rejects_empty_tables_and_bad_count(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    facts_path = tmp_path / "facts.json"
    builder = PprofFixtureBuilder.create()
    leaf = builder.location(builder.function("Leaf", "/app/leaf.rb"))
    parent = builder.location(builder.function("T", "/app/t.rb"))
    builder.sample((leaf, parent), 7)
    facts_path.write_text(
        dumps_sample_facts(decode_profile_bytes(builder.encode()).to_sample_facts()),
        encoding="utf-8",
    )
    cases = [
        (
            "cost_kind:\n  Empty: {}\nscope:\n  - function: T\n",
            "cost_kind Empty predicate table cannot be empty.",
        ),
        (
            "scope:\n  - function: T\n    count: 1\n",
            "scope.count must be occurrence or once_per_sample.",
        ),
    ]
    for index, (config_text, message) in enumerate(cases):
        config_path = tmp_path / f"scopes-{index}.yml"
        config_path.write_text(config_text, encoding="utf-8")
        exit_code = clankerprof_main(
            ["scopes", "--facts", str(facts_path), "--config", str(config_path)]
        )
        assert exit_code == 2
        envelope = _error_envelope(capsys)
        assert envelope["error"] == message


def test_clankerprof_library_regex_group_fallback(tmp_path: Path) -> None:
    from clankerprof.patterns import extract_library_path

    pack_path = tmp_path / "pack.yml"
    pack_path.write_text(
        "schema_version: clankerprof.runtime_rules.v1\n"
        "name: fallback\n"
        "library_path_patterns:\n"
        '  - "regex:/gems/(foo)?bar/"\n'
        '  - "regex:/vendor/[^/]+/"\n',
        encoding="utf-8",
    )
    rules = load_runtime_rules_file(pack_path)
    participating = extract_library_path("/gems/foobar/file.rb", rules)
    assert participating is not None
    assert participating.name == "foo"
    assert participating.relative_path == "foobar/file.rb"
    # Group 1 declared but not participating: the whole match names the
    # library, exactly as the Rust implementation computes it.
    fallback = extract_library_path("/gems/bar/file.rb", rules)
    assert fallback is not None
    assert fallback.name == "gems/bar"
    assert fallback.relative_path == "/gems/bar/file.rb"
    # No groups declared: whole match, relative path to the end of the path.
    zero_group = extract_library_path("/x/vendor/acme/lib.rb", rules)
    assert zero_group is not None
    assert zero_group.name == "vendor/acme"
    assert zero_group.relative_path == "/vendor/acme/lib.rb"


def test_clankerprof_compare_aggregates_duplicate_function_frames() -> None:
    before = _compare_slice_report(
        [
            {
                "name": "A",
                "pct": 30.0,
                "frames": [
                    {"function": "f", "filename": "/one", "pct": 10.0},
                    {"function": "f", "filename": "/two", "pct": 15.0},
                    {"function": "g", "filename": "/g", "pct": 5.0},
                ],
            }
        ]
    )
    after = _compare_slice_report(
        [
            {
                "name": "A",
                "pct": 30.0,
                "frames": [
                    {"function": "f", "filename": "/one", "pct": 15.0},
                    {"function": "f", "filename": "/two", "pct": 15.0},
                    {"function": "g", "filename": "/g", "pct": 0.0},
                ],
            }
        ]
    )
    compared = compare_slice_json(before, after)
    frame_deltas = cast(
        list[dict[str, Any]],
        cast(list[dict[str, Any]], compared["slices"])[0]["frame_deltas"],
    )
    f_row = next(row for row in frame_deltas if row["function"] == "f")
    assert f_row["before_pct"] == 25.0
    assert f_row["after_pct"] == 30.0
    assert f_row["delta_abs"] == 5.0
    regressions = cast(list[dict[str, Any]], compared["top_regressions"])
    assert [(row["function"], row["delta_abs"]) for row in regressions] == [("f", 5.0)]


def _runtime_args(**overrides: object) -> argparse.Namespace:
    args: dict[str, object] = {
        "runtime": "generic",
        "no_enhanced": False,
        "runtime_rules": None,
        "ruby_core_classes": None,
        "verbose_runtime_internals": False,
    }
    args.update(overrides)
    return argparse.Namespace(**args)


def test_clankerprof_no_enhanced_generic_runtime_keeps_generic_rules() -> None:
    generic_no_enhanced = clankerprof_cli._runtime_rules(  # pyright: ignore[reportPrivateUsage]
        _runtime_args(no_enhanced=True)
    )
    assert generic_no_enhanced.name == "generic"
    assert generic_no_enhanced is DEFAULT_RUNTIME_RULES

    ruby_no_enhanced = clankerprof_cli._runtime_rules(  # pyright: ignore[reportPrivateUsage]
        _runtime_args(runtime="ruby", no_enhanced=True)
    )
    assert ruby_no_enhanced.name == "ruby"

    with pytest.raises(ValueError, match="Unsupported runtime"):
        clankerprof_cli._runtime_rules(  # pyright: ignore[reportPrivateUsage]
            _runtime_args(runtime="python")
        )


def test_clankerprof_public_api_exports() -> None:
    import clankerprof

    for name in clankerprof.__all__:
        assert getattr(clankerprof, name, None) is not None, name

    profile = clankerprof.decode_profile_bytes(_target_profile_bytes())
    facts = profile.to_sample_facts()
    round_tripped = clankerprof.loads_sample_facts(
        clankerprof.dumps_sample_facts(facts)
    )
    assert round_tripped == facts
    results = clankerprof.analyze_targets(
        profile,
        {"Target#render": {"Application": "path:app/**"}},
    )
    assert "Target#render" in results


def test_clankerprof_cli_rejects_malformed_flags(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(_target_profile_bytes())
    cases: list[list[str]] = [
        ["targets", "--profile", str(profile_path), "--bogus-flag"],
        ["targets", "--profile"],
        ["slices", "--profile", str(profile_path), "--top", "not-an-int"],
        ["unknown-subcommand"],
    ]
    for argv in cases:
        assert clankerprof_main(argv) == 2, argv
        envelope = _error_envelope(capsys)
        assert envelope["error"], argv


def test_clankerprof_decoder_rejects_truncated_and_overlong_fields() -> None:
    overlong_varint = bytes([0x48]) + b"\xff" * 10 + b"\x01"
    with pytest.raises(PprofDecodeError, match="Invalid protobuf varint"):
        decode_profile_bytes(overlong_varint)

    truncated_fixed64 = bytes([0x79, 0x01, 0x02])
    with pytest.raises(PprofDecodeError, match="Skip extends beyond stream"):
        decode_profile_bytes(truncated_fixed64)

    truncated_fixed32 = bytes([0x7D, 0x01])
    with pytest.raises(PprofDecodeError, match="Skip extends beyond stream"):
        decode_profile_bytes(truncated_fixed32)

    ten_byte_varint = bytes([0x48]) + b"\xff" * 9 + b"\x01"
    decode_profile_bytes(ten_byte_varint)


def test_clankerprof_rule_packs_reject_unknown_keys_and_versions(
    tmp_path: Path,
) -> None:
    bad_key = tmp_path / "bad-key.yml"
    bad_key.write_text("name: x\nsurprise_key: 1\n", encoding="utf-8")
    with pytest.raises(
        ValueError, match="Unknown runtime rule pack keys: surprise_key"
    ):
        load_runtime_rules_file(bad_key)

    bad_version = tmp_path / "bad-version.yml"
    bad_version.write_text(
        "schema_version: clankerprof.runtime_rules.v9\nname: x\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsupported runtime rules schema version"):
        load_runtime_rules_file(bad_version)

    bad_rule = tmp_path / "bad-rule.yml"
    bad_rule.write_text(
        "name: x\nsemantic_rules:\n  - category: A\n    name_glob: '*'\n",
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError, match="Unknown semantic_rules entry keys: name_glob"
    ):
        load_runtime_rules_file(bad_rule)

    versioned = tmp_path / "ok.yml"
    versioned.write_text(
        "schema_version: clankerprof.runtime_rules.v1\nname: ok\n",
        encoding="utf-8",
    )
    assert load_runtime_rules_file(versioned).name == "ok"


def _error_envelope(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    captured = capsys.readouterr()
    assert captured.out == ""
    envelope = json.loads(captured.err)
    assert envelope["ok"] is False
    return cast(dict[str, Any], envelope)


def test_clankerprof_error_envelope_for_truncated_gzip(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import gzip as gzip_module

    profile_path = tmp_path / "profile.pb.gz"
    profile_path.write_bytes(gzip_module.compress(_target_profile_bytes())[:-5])
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"Target#render": {}}), encoding="utf-8")

    exit_code = clankerprof_main(
        ["targets", "--profile", str(profile_path), "--config", str(config_path)]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert "Truncated or corrupt gzip" in cast(str, envelope["error"])


def test_clankerprof_error_envelope_for_missing_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"Target#render": {}}), encoding="utf-8")

    exit_code = clankerprof_main(
        [
            "targets",
            "--profile",
            str(tmp_path / "does-not-exist.pb"),
            "--config",
            str(config_path),
        ]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert "does-not-exist.pb" in cast(str, envelope["error"])


def test_clankerprof_error_envelope_for_malformed_yaml(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(_slice_semantics_profile_bytes())
    slices_path = tmp_path / "slices.yml"
    slices_path.write_text("slices: [unclosed\n  - broken", encoding="utf-8")

    exit_code = clankerprof_main(
        ["slices", "--profile", str(profile_path), "--slices", str(slices_path)]
    )
    assert exit_code == 2
    _error_envelope(capsys)


def test_clankerprof_error_envelope_for_facts_missing_keys(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    facts_path = tmp_path / "facts.json"
    facts_path.write_text(
        json.dumps(
            {
                "schema_version": "clankerprof.sample_facts.v1",
                "samples": [{"values": [1], "location_ids": [1], "stack": []}],
            }
        ),
        encoding="utf-8",
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"Target#render": {}}), encoding="utf-8")

    exit_code = clankerprof_main(
        ["targets", "--facts", str(facts_path), "--config", str(config_path)]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert "missing required key" in cast(str, envelope["error"])


def test_clankerprof_csv_format_stdout_is_not_mixed_with_envelope(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile_path = tmp_path / "profile.pb"
    config_path = tmp_path / "config.json"
    profile_path.write_bytes(_target_profile_bytes())
    config_path.write_text(
        json.dumps({"Target#render": {"Application": "path:app/**"}}),
        encoding="utf-8",
    )

    exit_code = clankerprof_main(
        [
            "targets",
            "--profile",
            str(profile_path),
            "--config",
            str(config_path),
            "--format",
            "csv",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("Parent Function,")
    assert "{" not in captured.out

    exit_code = autoclanker_main(
        [
            "pprof",
            "targets",
            "--profile",
            str(profile_path),
            "--config",
            str(config_path),
            "--format",
            "text",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "{" not in captured.out
    assert captured.out.strip()


def test_clankerprof_standalone_global_output_is_honored(tmp_path: Path) -> None:
    profile_path = tmp_path / "profile.pb"
    config_path = tmp_path / "config.json"
    output_path = tmp_path / "targets.json"
    profile_path.write_bytes(_target_profile_bytes())
    config_path.write_text(
        json.dumps({"Target#render": {"Application": "path:app/**"}}),
        encoding="utf-8",
    )

    exit_code = clankerprof_main(
        [
            "--output",
            str(output_path),
            "targets",
            "--profile",
            str(profile_path),
            "--config",
            str(config_path),
        ]
    )
    assert exit_code == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["tool"] == "clankerprof_targets"


def test_clankerprof_output_writes_print_json_receipts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile_path = tmp_path / "profile.pb"
    config_path = tmp_path / "config.json"
    output_path = tmp_path / "targets.json"
    profile_path.write_bytes(_target_profile_bytes())
    config_path.write_text(
        json.dumps({"Target#render": {"Application": "path:app/**"}}),
        encoding="utf-8",
    )

    exit_code = clankerprof_main(
        [
            "targets",
            "--profile",
            str(profile_path),
            "--config",
            str(config_path),
            "--format",
            "json",
            "--output",
            str(output_path),
        ]
    )
    assert exit_code == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt == {
        "ok": True,
        "output": str(output_path),
        "tool": "clankerprof_targets",
    }
    artifact = json.loads(output_path.read_text(encoding="utf-8"))
    assert artifact["tool"] == "clankerprof_targets"
    assert "Target#render" in artifact["parents"]


def test_clankerprof_compare_output_receipt_preserves_regression_exit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    before_path = tmp_path / "before.json"
    after_path = tmp_path / "after.json"
    output_path = tmp_path / "compare.json"
    global_output_path = tmp_path / "compare-global.json"
    # The fixture regresses on BOTH axes (share and absolute time) so it
    # exercises the dual-axis gate rather than the share-only fallback.
    before_path.write_text(
        json.dumps(
            {
                "tool": "clankerprof_slices",
                "summary": {"total_time_ns": 100},
                "slices": [{"name": "A", "pct": 10.0, "time_ns": 10}],
            }
        ),
        encoding="utf-8",
    )
    after_path.write_text(
        json.dumps(
            {
                "tool": "clankerprof_slices",
                "summary": {"total_time_ns": 100},
                "slices": [{"name": "A", "pct": 50.0, "time_ns": 50}],
            }
        ),
        encoding="utf-8",
    )

    exit_code = clankerprof_main(
        [
            "compare",
            "--before",
            str(before_path),
            "--after",
            str(after_path),
            "--output",
            str(output_path),
        ]
    )
    assert exit_code == 5
    receipt = json.loads(capsys.readouterr().out)
    assert receipt == {
        "has_regression": True,
        "ok": True,
        "output": str(output_path),
        "schema_version": "clankerprof.compare.v2",
        "tool": "clankerprof_compare",
    }
    artifact = json.loads(output_path.read_text(encoding="utf-8"))
    assert artifact["tool"] == "clankerprof_compare"
    assert artifact["schema_version"] == "clankerprof.compare.v2"
    assert artifact["has_regression"] is True

    exit_code = clankerprof_main(
        [
            "--output",
            str(global_output_path),
            "compare",
            "--before",
            str(before_path),
            "--after",
            str(after_path),
        ]
    )
    assert exit_code == 5
    capsys.readouterr()
    assert global_output_path.read_text(encoding="utf-8") == output_path.read_text(
        encoding="utf-8"
    )


def test_autoclanker_pprof_compare_output_receipt_both_placements(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    before_path = tmp_path / "before.json"
    after_path = tmp_path / "after.json"
    local_path = tmp_path / "compare-local.json"
    global_path = tmp_path / "compare-global.json"
    report = {
        "tool": "clankerprof_slices",
        "summary": {"total_time_ns": 100},
        "slices": [{"name": "A", "pct": 10.0}],
    }
    before_path.write_text(json.dumps(report), encoding="utf-8")
    after_path.write_text(json.dumps(report), encoding="utf-8")

    exit_code = autoclanker_main(
        [
            "pprof",
            "compare",
            "--before",
            str(before_path),
            "--after",
            str(after_path),
            "--output",
            str(local_path),
        ]
    )
    assert exit_code == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt == {
        "has_regression": False,
        "ok": True,
        "output": str(local_path),
        "schema_version": "clankerprof.compare.v2",
        "tool": "clankerprof_compare",
    }

    exit_code = autoclanker_main(
        [
            "--output",
            str(global_path),
            "pprof",
            "compare",
            "--before",
            str(before_path),
            "--after",
            str(after_path),
        ]
    )
    assert exit_code == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["output"] == str(global_path)
    assert global_path.read_text(encoding="utf-8") == local_path.read_text(
        encoding="utf-8"
    )


def _goalloop_probe_paths(tmp_path: Path) -> tuple[Path, Path]:
    """The T3-001 verifier probe: the profile got 2x absolutely faster
    (10s -> 5s) while the app slice's share rose — delta_perf must land at a
    truthful +0.5 (positive = faster) with zero regressed rows."""
    before_path = tmp_path / "gl-before.json"
    after_path = tmp_path / "gl-after.json"
    before_path.write_text(
        json.dumps(
            {
                "tool": "clankerprof_slices",
                "summary": {"total_time_ns": 10_000_000_000},
                "slices": [
                    {"name": "app", "pct": 50.0, "time_ns": 5_000_000_000},
                    {"name": "other", "pct": 50.0, "time_ns": 5_000_000_000},
                ],
            }
        ),
        encoding="utf-8",
    )
    after_path.write_text(
        json.dumps(
            {
                "tool": "clankerprof_slices",
                "summary": {"total_time_ns": 5_000_000_000},
                "slices": [
                    {"name": "app", "pct": 60.0, "time_ns": 3_000_000_000},
                    {"name": "other", "pct": 40.0, "time_ns": 2_000_000_000},
                ],
            }
        ),
        encoding="utf-8",
    )
    return before_path, after_path


_GOALLOOP_PROBE_METRICS = {
    "after_total_ns": 5_000_000_000,
    "before_total_ns": 10_000_000_000,
    "compare_schema_version": "clankerprof.compare.v2",
    "delta_perf": 0.5,
    # Flattened scalar per-row absolute deltas, ranked by |delta_time_ns|.
    "delta_time_ns:app": -2_000_000_000,
    "delta_time_ns:other": -3_000_000_000,
    "has_regression": False,
    "improved_rows": 1,
    "regressed_rows": 0,
    "utility": 0.5,
}


def test_clankerprof_compare_emits_goalloop_metrics_line(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    before_path, after_path = _goalloop_probe_paths(tmp_path)
    argv = [
        "compare",
        "--before",
        str(before_path),
        "--after",
        str(after_path),
        "--emit-goalloop-metrics",
    ]

    assert clankerprof_main(argv) == 0
    standalone_out = capsys.readouterr().out
    lines = standalone_out.splitlines()
    metrics_lines = [line for line in lines if line.startswith("GOALLOOP_METRICS=")]
    # Exactly one machine line, after the verdict JSON: the goalloop adapter
    # treats multiple GOALLOOP_METRICS lines as a hard failure, and the JSON
    # must stay a parseable prefix of stdout.
    assert len(metrics_lines) == 1
    assert lines[-1] == metrics_lines[0]
    verdict = json.loads("\n".join(lines[:-1]))
    assert verdict["tool"] == "clankerprof_compare"
    assert verdict["has_regression"] is False
    assert "emit_lines" not in verdict
    # A truthful positive delta_perf for a 2x speedup — the inverted signal
    # (share-only regression reading as negative utility) is gone.
    metrics = json.loads(metrics_lines[0].removeprefix("GOALLOOP_METRICS="))
    assert metrics == _GOALLOOP_PROBE_METRICS

    # The umbrella shares run_compare and must emit identical bytes.
    assert autoclanker_main(["pprof", *argv]) == 0
    assert capsys.readouterr().out == standalone_out


def test_clankerprof_compare_emits_eval_evidence_line(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    before_path, after_path = _goalloop_probe_paths(tmp_path)

    assert (
        clankerprof_main(
            [
                "compare",
                "--before",
                str(before_path),
                "--after",
                str(after_path),
                "--emit-goalloop-metrics",
                "--emit-eval-evidence",
            ]
        )
        == 0
    )
    lines = capsys.readouterr().out.splitlines()
    # Combinable flags emit metrics first, then evidence, both after the JSON.
    assert lines[-2].startswith("GOALLOOP_METRICS=")
    assert lines[-1].startswith("GOALLOOP_EVIDENCE=")
    envelope = json.loads(lines[-1].removeprefix("GOALLOOP_EVIDENCE="))
    assert envelope == {
        "clankerprof_compare": {
            "after_total_ns": 5_000_000_000,
            "before_total_ns": 10_000_000_000,
            "has_regression": False,
            "options": {
                "threshold_abs": 2.0,
                "threshold_rel": 15.0,
                "threshold_time_ns": 0,
            },
            "projection": "slices",
            "rows": [
                {
                    "after_pct": 60.0,
                    "before_pct": 50.0,
                    "delta_abs": 10.0,
                    "delta_time_ns": -2_000_000_000,
                    "gate_basis": "share_and_time",
                    "name": "app",
                    "status": "stable",
                },
                {
                    "after_pct": 40.0,
                    "before_pct": 50.0,
                    "delta_abs": -10.0,
                    "delta_time_ns": -3_000_000_000,
                    "gate_basis": "share_and_time",
                    "name": "other",
                    "status": "improvement",
                },
            ],
            "schema_version": "clankerprof.compare.v2",
        }
    }

    # The envelope caps its rows at 32, keeping the verdict's own
    # |delta_abs|-descending order.
    wide_before = tmp_path / "wide-before.json"
    wide_after = tmp_path / "wide-after.json"
    wide_before.write_text(
        json.dumps(
            _compare_slice_report(
                [{"name": f"row{index:02}", "pct": 1.0} for index in range(40)]
            )
        ),
        encoding="utf-8",
    )
    wide_after.write_text(
        json.dumps(
            _compare_slice_report(
                [
                    {"name": f"row{index:02}", "pct": 1.0 + index * 0.01}
                    for index in range(40)
                ]
            )
        ),
        encoding="utf-8",
    )
    assert (
        clankerprof_main(
            [
                "compare",
                "--before",
                str(wide_before),
                "--after",
                str(wide_after),
                "--emit-eval-evidence",
            ]
        )
        == 0
    )
    wide_lines = capsys.readouterr().out.splitlines()
    wide_envelope = json.loads(wide_lines[-1].removeprefix("GOALLOOP_EVIDENCE="))
    wide_rows = wide_envelope["clankerprof_compare"]["rows"]
    assert len(wide_rows) == 32
    assert wide_rows[0]["name"] == "row39"
    assert wide_rows[0]["gate_basis"] == "share_only"


def test_clankerprof_compare_emit_lines_survive_output_receipt(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    before_path, after_path = _goalloop_probe_paths(tmp_path)
    plain_artifact = tmp_path / "verdict-plain.json"
    flagged_artifact = tmp_path / "verdict-flagged.json"
    base_argv = [
        "compare",
        "--before",
        str(before_path),
        "--after",
        str(after_path),
    ]

    assert clankerprof_main([*base_argv, "--output", str(plain_artifact)]) == 0
    capsys.readouterr()
    assert (
        clankerprof_main(
            [
                *base_argv,
                "--emit-goalloop-metrics",
                "--emit-eval-evidence",
                "--output",
                str(flagged_artifact),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    lines = out.splitlines()
    # Receipt JSON first, then both machine lines on stdout only.
    assert lines[-2].startswith("GOALLOOP_METRICS=")
    assert lines[-1].startswith("GOALLOOP_EVIDENCE=")
    receipt = json.loads("\n".join(lines[:-2]))
    assert receipt == {
        "has_regression": False,
        "ok": True,
        "output": str(flagged_artifact),
        "schema_version": "clankerprof.compare.v2",
        "tool": "clankerprof_compare",
    }
    metrics = json.loads(lines[-2].removeprefix("GOALLOOP_METRICS="))
    assert metrics == _GOALLOOP_PROBE_METRICS
    # The verdict artifact bytes are unchanged by the emit flags.
    assert flagged_artifact.read_text(encoding="utf-8") == plain_artifact.read_text(
        encoding="utf-8"
    )
    assert "emit_lines" not in json.loads(flagged_artifact.read_text(encoding="utf-8"))

    # The umbrella receipt path prints the same receipt-then-lines shape.
    umbrella_artifact = tmp_path / "verdict-umbrella.json"
    assert (
        autoclanker_main(
            [
                "pprof",
                *base_argv,
                "--emit-goalloop-metrics",
                "--emit-eval-evidence",
                "--output",
                str(umbrella_artifact),
            ]
        )
        == 0
    )
    umbrella_lines = capsys.readouterr().out.splitlines()
    assert umbrella_lines[-2] == lines[-2]
    assert umbrella_lines[-1] == lines[-1]
    assert umbrella_artifact.read_text(encoding="utf-8") == plain_artifact.read_text(
        encoding="utf-8"
    )


def test_clankerprof_facts_stdout_matches_artifact_bytes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile_path = tmp_path / "profile.pb"
    artifact_path = tmp_path / "facts.json"
    profile_path.write_bytes(_target_profile_bytes())

    assert clankerprof_main(["facts", "--profile", str(profile_path)]) == 0
    compact_stdout = capsys.readouterr().out
    assert (
        clankerprof_main(
            ["facts", "--profile", str(profile_path), "--output", str(artifact_path)]
        )
        == 0
    )
    capsys.readouterr()
    assert compact_stdout == artifact_path.read_text(encoding="utf-8")

    assert clankerprof_main(["facts", "--profile", str(profile_path), "--pretty"]) == 0
    pretty_stdout = capsys.readouterr().out
    assert pretty_stdout != compact_stdout
    assert json.loads(pretty_stdout) == json.loads(compact_stdout)


def test_clankerprof_slice_config_rejects_non_finite_top(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(_slice_semantics_profile_bytes())
    config_path = tmp_path / "slices-config.yml"
    config_path.write_text(
        f"profile: {profile_path}\ntop: .inf\n",
        encoding="utf-8",
    )

    exit_code = clankerprof_main(["slices", "--config", str(config_path)])
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == "top in slice config must be an integer."


def test_clankerprof_filter_validation_applies_without_slices_config(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(_slice_semantics_profile_bytes())

    exit_code = clankerprof_main(
        ["slices", "--profile", str(profile_path), "--filter", "name:"]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert "Filter must be" in cast(str, envelope["error"])

    exit_code = clankerprof_main(
        ["slices", "--profile", str(profile_path), "--filter", "bogus:value"]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert "Unsupported filter key" in cast(str, envelope["error"])


def test_clankerprof_csv_layout_compat_rejected_with_json_format(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile_path = tmp_path / "profile.pb"
    config_path = tmp_path / "config.json"
    profile_path.write_bytes(_target_profile_bytes())
    config_path.write_text(json.dumps({"Target#render": {}}), encoding="utf-8")

    exit_code = clankerprof_main(
        [
            "targets",
            "--profile",
            str(profile_path),
            "--config",
            str(config_path),
            "--target-csv-layout",
            "compat",
            "--format",
            "json",
        ]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert "requires --format csv" in cast(str, envelope["error"])


def test_clankerprof_slice_filter_negation_respects_descendant_attribution() -> None:
    builder = PprofFixtureBuilder.create()
    request = builder.location(
        builder.function("RequestHandler#render_response", "/app/http/request.rb")
    )
    component = builder.location(
        builder.function("ComponentRenderer#render", "/app/components/card.rb")
    )
    wrapper = builder.location(
        builder.function("TelemetryWrapper#call", "/app/lib/telemetry.rb")
    )
    cache = builder.location(
        builder.function("CacheClient#get", "/vendor/cache-client-1.2.3/lib/client.rb")
    )
    builder.sample((cache, wrapper, component, request), 70_000_000)
    builder.sample((cache, component, request), 30_000_000)
    profile = decode_profile_bytes(builder.encode())

    options = SliceAnalysisOptions(
        filters=("!slice:instrumentation",),
        slices=(
            SliceDefinition("components", ("app/components/**",)),
            SliceDefinition("instrumentation", ()),
        ),
        attributes=(
            AttributionRule(
                "name",
                "TelemetryWrapper#call",
                "instrumentation",
                descendant=True,
            ),
        ),
    )
    result = analyze_slices(profile, options)
    assert result.matching_time_ns == 30_000_000

    positive = analyze_slices(
        profile,
        SliceAnalysisOptions(
            filters=("slice:instrumentation",),
            slices=options.slices,
            attributes=options.attributes,
        ),
    )
    assert positive.matching_time_ns == 70_000_000


def test_clankerprof_duplicate_default_slices_rejected() -> None:
    profile = decode_profile_bytes(_slice_semantics_profile_bytes())
    options = SliceAnalysisOptions(
        slices=(
            SliceDefinition("first", is_default=True),
            SliceDefinition("second", is_default=True),
        ),
    )
    with pytest.raises(ValueError, match="multiple default slices"):
        analyze_slices(profile, options)


def test_clankerprof_native_predicate_value_honored(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(ValueError, match="native: predicate value must be"):
        parse_frame_predicates(("native:maybe",))

    builder = PprofFixtureBuilder.create()
    target = builder.location(
        builder.function("Target#render", "/app/responders/target.rb")
    )
    native_leaf = builder.location(builder.function("NativeExtension#work", "<cfunc>"))
    app_leaf = builder.location(builder.function("Presenter#call", "/app/presenter.rb"))
    builder.sample((native_leaf, target), 4_000_000)
    builder.sample((app_leaf, target), 6_000_000)

    profile_path = tmp_path / "profile.pb"
    config_path = tmp_path / "boundaries.toml"
    profile_path.write_bytes(builder.encode())
    config_path.write_text(
        """
[category]
"Native work" = "native:true"
"Pure app" = "native:false"

[[boundary]]
label = "Request render"
match = "name_eq:Target#render"

[boundary.bucket]
"Native" = ["Native work"]
"App" = ["Pure app"]
""".strip(),
        encoding="utf-8",
    )

    assert (
        clankerprof_main(
            [
                "boundaries",
                "--profile",
                str(profile_path),
                "--config",
                str(config_path),
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    boundary = cast(list[dict[str, object]], payload["boundaries"])[0]
    buckets = {
        item["name"]: item
        for item in cast(list[dict[str, object]], boundary["buckets"])
    }
    assert buckets["Native"]["time_ns"] == 4_000_000
    assert buckets["App"]["time_ns"] == 6_000_000


def _fold_window_profile_bytes(*, inline_padding: bool) -> bytes:
    builder = PprofFixtureBuilder.create()
    target_fn = builder.function("Target#render", "/app/responders/target.rb")
    gem_fn = builder.function(
        "StatsD::Batcher#flush",
        "/gems/statsd-instrument-3.5.0/lib/batcher.rb",
    )
    leaf_fn = builder.function("Array#map", "<cfunc>")
    if inline_padding:
        helper_a = builder.function("Helper#a", "/app/lib/helper_a.rb")
        helper_b = builder.function("Helper#b", "/app/lib/helper_b.rb")
        leaf_location = builder.inline_location((leaf_fn, helper_a, helper_b))
    else:
        leaf_location = builder.location(leaf_fn)
    gem_location = builder.location(gem_fn)
    target_location = builder.location(target_fn)
    builder.sample((leaf_location, gem_location, target_location), 9_000_000)
    return builder.encode()


def test_clankerprof_fold_heuristic_ignores_leaf_inline_expansion() -> None:
    config = {"Target#render": {"Application": r"[/\\]app[/\\]"}}
    for inline_padding in (False, True):
        profile = decode_profile_bytes(
            _fold_window_profile_bytes(inline_padding=inline_padding)
        )
        categories = analyze_targets(
            profile,
            config,
            TargetAnalysisOptions(runtime_rules=ruby_rules(_ruby_core_classes())),
        )["Target#render"]
        folded = {
            name: dict(stats.folded_from)
            for name, stats in categories.items()
            if stats.folded_from
        }
        assert folded, f"expected runtime-internal folding (inline={inline_padding})"
        folded_leaves = {leaf for leaves in folded.values() for leaf in leaves}
        assert folded_leaves == {"Array#map"}


def test_clankerprof_no_enhanced_runtime_selection_is_observable(
    tmp_path: Path,
) -> None:
    builder = PprofFixtureBuilder.create()
    target = builder.location(
        builder.function("Target#render", "/app/responders/target.rb")
    )
    app_caller = builder.location(
        builder.function("App::Renderer#render", "/app/renderers/app_renderer.rb")
    )
    stdlib_delegator = builder.location(
        builder.function(
            "Forwardable#def_delegator",
            "/usr/local/lib/ruby/3.2.0/forwardable.rb",
        )
    )
    native_leaf = builder.location(builder.function("NativeExtension#work", "<cfunc>"))
    builder.sample((native_leaf, stdlib_delegator, app_caller, target), 5_000_000)

    profile_path = tmp_path / "profile.pb"
    config_path = tmp_path / "target-config.json"
    profile_path.write_bytes(builder.encode())
    config_path.write_text(
        json.dumps({"Target#render": {"Application": r"[/\\]app[/\\]"}}),
        encoding="utf-8",
    )

    def top_category(*extra: str) -> str:
        output_path = tmp_path / f"out-{len(extra)}.json"
        assert (
            clankerprof_main(
                [
                    "targets",
                    "--profile",
                    str(profile_path),
                    "--config",
                    str(config_path),
                    "--no-enhanced",
                    *extra,
                    "--output",
                    str(output_path),
                ]
            )
            == 0
        )
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        parent = cast(
            dict[str, Any],
            cast(dict[str, Any], payload["parents"])["Target#render"],
        )
        return cast(str, cast(list[dict[str, Any]], parent["categories"])[0]["name"])

    assert top_category() == "Other"
    assert top_category("--runtime", "ruby") == "Application"


def test_clankerprof_semantic_rules_do_not_claim_app_frames_by_substring() -> None:
    rules = ruby_rules(_ruby_core_classes())

    def category(name: str, filename: str) -> str | None:
        return categorize_ruby_frame(
            Frame(location_id=1, function_id=1, name=name, filename=filename),
            rules,
        )

    assert category("MyStatsDHelper#emit", "/srv/app/lib/my_statsd_helper.rb") is None
    assert category("ShopI18nAudit#run", "/app/services/shop_i18n_audit.rb") is None
    assert category("ActiveRecordish::Auditor#call", "/app/models/auditor.rb") is None

    assert (
        category(
            "StatsD::Batcher#flush",
            "/gems/statsd-instrument-3.5.0/lib/batcher.rb",
        )
        == "StatsD Gem"
    )
    assert (
        category("StatsD.distribution", "/usr/local/lib/ruby/3.2.0/forwardable.rb")
        == "StatsD Gem"
    )
    assert category("StatsD.increment", "<cfunc>") == "StatsD (Native)"


def test_clankerprof_special_namespace_guard_covers_bare_module_names() -> None:
    rules = ruby_rules(_ruby_core_classes())

    def category(name: str, filename: str) -> str | None:
        return categorize_ruby_frame(
            Frame(location_id=1, function_id=1, name=name, filename=filename),
            rules,
        )

    assert category("Zlib.inflate", "<cfunc>") == "Compression (Native)"
    assert (
        category("OpenSSL.fixed_length_secure_compare", "<cfunc>") == "OpenSSL (Native)"
    )
    assert category("Zlib::Deflate.deflate", "<cfunc>") == "Compression (Native)"
    assert category("OpenSSL::Cipher#encrypt", "<cfunc>") == "OpenSSL (Native)"


@covers("M9-001", "M9-006")
def test_clankerprof_fact_index_exposes_shared_stack_operations() -> None:
    profile = decode_profile_bytes(_request_rendering_profile_bytes())
    index = ProfileFactIndex.from_input(profile.to_sample_facts())
    fact = next(
        sample
        for sample in index.samples()
        if any(frame.name == "RequestHandler#render_response" for frame in sample.stack)
        and any(frame.name == "ComponentRenderer#render" for frame in sample.stack)
        and any(frame.name == "CacheClient#get_multi" for frame in sample.stack)
    )

    assert index.total_primary_value == profile.total_primary_value()
    assert [
        frame.name
        for frame in index.target_frames(fact, {"RequestHandler#render_response"})
    ] == ["RequestHandler#render_response"]
    assert index.any_frame_matches(
        fact,
        lambda frame: frame.name == "ComponentRenderer#render",
    )
    caller = index.first_caller_after_leaf(
        fact,
        lambda frame: frame.name == "ComponentRenderer#render",
    )
    assert caller is not None
    assert caller.name == "ComponentRenderer#render"

    selection = index.select_bottom_frame(
        fact,
        is_eligible=lambda frame: not frame.filename.startswith("<"),
        is_collapsed=lambda frame: "cache-client" in frame.filename,
    )

    assert selection is not None
    assert selection.bottom.name == "ComponentRenderer#render"
    assert selection.found_uncollapsed_eligible is True


@covers("M9-001")
def test_clankerprof_sample_facts_preserve_location_folded_markers() -> None:
    profile = decode_profile_bytes(_folded_location_profile_bytes())
    facts = profile.sample_facts()

    assert facts[0].leaf is not None
    assert facts[0].leaf.name == "FoldedLeaf#work"
    assert facts[0].leaf.location_is_folded is True
    assert facts[0].stack[1].location_is_folded is False


@covers("M9-001", "M9-002")
def test_clankerprof_target_projection_matches_sample_fact_projection() -> None:
    profile = decode_profile_bytes(_request_rendering_profile_bytes())
    config = {
        "RequestHandler#render_response": {
            "View Model": "app/view_models/**",
            "Components": "path:app/components/**",
            "Cache Client": "library:cache-client",
        }
    }

    profile_results = render_target_json(analyze_targets(profile, config))
    fact_results = render_target_json(
        analyze_target_facts(profile.to_sample_facts(), config)
    )

    assert fact_results == profile_results


@covers("M9-001", "M9-006")
def test_clankerprof_slice_projection_matches_sample_fact_projection() -> None:
    profile = decode_profile_bytes(_slice_semantics_profile_bytes())
    options = SliceAnalysisOptions(
        slices=(
            SliceDefinition("components", ("app/components/**",)),
            SliceDefinition("default", is_default=True),
        ),
        collapse=("library:*",),
        runtime_rules=ruby_rules(_ruby_core_classes()),
        unattributed_libraries=1,
    )

    profile_results = render_slice_json(analyze_slices(profile, options), options)
    fact_results = render_slice_json(
        analyze_slice_facts(profile.to_sample_facts(), options),
        options,
    )

    assert fact_results == profile_results


@covers("M9-002")
def test_clankerprof_preserves_target_attribution_parity() -> None:
    profile = decode_profile_bytes(_target_profile_bytes())
    results = analyze_targets(
        profile,
        {
            "Target#render": {
                "Template Engine Gem": r"[/\\]gems[/\\]template[_-]engine",
                "App Templates": r"[/\\]app[/\\]templates[/\\]",
                "Ruby Gems": r"[/\\]gems[/\\]",
            }
        },
    )

    categories = results["Target#render"]
    assert categories["App Templates"].cpu_time == 1_000_000
    assert categories["Other"].cpu_time == 7_000_000
    assert sum(stats.cpu_time for stats in categories.values()) == 8_000_000

    rendered = render_target_json(results)
    parent = cast(
        dict[str, object], cast(dict[str, object], rendered["parents"])["Target#render"]
    )
    assert parent["total_time_ns"] == 8_000_000


@covers("M9-002")
def test_clankerprof_supports_generic_request_rendering_attribution() -> None:
    profile = decode_profile_bytes(_request_rendering_profile_bytes())
    results = analyze_targets(
        profile,
        {
            "RequestHandler#render_response": {
                "View Model": r"[/\\]app[/\\]view_models[/\\]",
                "Components": r"[/\\]app[/\\]components[/\\]",
                "Cache Client": r"[/\\]vendor[/\\]cache-client",
            }
        },
    )["RequestHandler#render_response"]

    assert results["View Model"].cpu_time == 10_000_000
    assert results["Components"].cpu_time == 20_000_000
    assert results["Cache Client"].cpu_time == 30_000_000
    assert results["Other"].cpu_time == 40_000_000
    assert sum(item.cpu_time for item in results.values()) == 100_000_000


@covers("M9-002")
def test_clankerprof_target_categories_support_simplified_path_patterns() -> None:
    profile = decode_profile_bytes(_request_rendering_profile_bytes())
    results = analyze_targets(
        profile,
        {
            "RequestHandler#render_response": {
                "View Model": "app/view_models/**",
                "Components": "path:app/components/**",
                "Cache Client": "library:cache-client",
            }
        },
    )["RequestHandler#render_response"]

    assert results["View Model"].cpu_time == 10_000_000
    assert results["Components"].cpu_time == 20_000_000
    assert results["Cache Client"].cpu_time == 30_000_000
    assert results["Other"].cpu_time == 40_000_000


def _generic_boundary_options() -> BoundaryAnalysisOptions:
    return BoundaryAnalysisOptions(
        categories=(
            BoundaryCategoryDefinition(
                "View Models",
                parse_frame_predicates(("path:app/view_models/**",)),
            ),
            BoundaryCategoryDefinition(
                "Components",
                parse_frame_predicates(("path:app/components/**",)),
            ),
            BoundaryCategoryDefinition(
                "Cache Client",
                parse_frame_predicates(("library:cache-client",)),
            ),
            BoundaryCategoryDefinition(
                "Serialization",
                parse_frame_predicates(("name:JSON.generate",)),
            ),
        ),
        domains=(
            BoundaryDomainDefinition(
                "Component rendering",
                parse_frame_predicates(("path:app/components/**",)),
            ),
            BoundaryDomainDefinition(
                "View models",
                parse_frame_predicates(("path:app/view_models/**",)),
            ),
            BoundaryDomainDefinition(
                "Rendering fallback",
                parse_frame_predicates(("path:app/rendering/**",)),
                fallback=True,
            ),
        ),
        boundaries=(
            BoundaryDefinition(
                name="Request render",
                predicates=parse_frame_predicates(
                    ("name_eq:RequestHandler#render_response",),
                    default_key="name_eq",
                ),
                buckets={
                    "Application code": ("View Models", "Components"),
                    "Mechanics": ("Cache Client", "Serialization"),
                },
                attributables={"p90_ms": 200.0},
            ),
        ),
    )


@covers("M9-007")
def test_clankerprof_boundary_decomposition_tracks_domain_cost_kinds() -> None:
    profile = decode_profile_bytes(_boundary_decomposition_profile_bytes())
    result = analyze_boundaries(profile, _generic_boundary_options())
    rendered = render_boundary_json(result)

    boundary = cast(list[dict[str, object]], rendered["boundaries"])[0]
    assert boundary["name"] == "Request render"
    assert boundary["total_time_ns"] == 100_000_000

    buckets = {
        item["name"]: item
        for item in cast(list[dict[str, object]], boundary["buckets"])
    }
    assert buckets["Application code"]["time_ns"] == 30_000_000
    assert buckets["Mechanics"]["time_ns"] == 70_000_000
    assert cast(dict[str, float], buckets["Mechanics"]["attributable_estimates"]) == {
        "p90_ms": 140.0
    }

    domains = {
        item["name"]: item
        for item in cast(list[dict[str, object]], boundary["domains"])
    }
    component = domains["Component rendering"]
    assert component["time_ns"] == 50_000_000
    component_costs = {
        item["name"]: item
        for item in cast(list[dict[str, object]], component["cost_kinds"])
    }
    assert component_costs["Cache Client"]["time_ns"] == 30_000_000
    assert component_costs["Components"]["time_ns"] == 20_000_000

    view_models = domains["View models"]
    assert view_models["time_ns"] == 50_000_000
    view_costs = {
        item["name"]: item
        for item in cast(list[dict[str, object]], view_models["cost_kinds"])
    }
    assert view_costs["Serialization"]["time_ns"] == 40_000_000
    files = cast(list[dict[str, object]], view_models["files"])
    assert files[0]["filename"] == "/app/view_models/report_view.rb"
    pairs = cast(list[dict[str, object]], files[0]["caller_leaf_pairs"])
    assert pairs[0]["caller"] == "ReportView#build"
    assert pairs[0]["leaf"] == "JSON.generate"


@covers("M9-007")
def test_clankerprof_boundary_config_cli_replays_sample_facts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile_path = tmp_path / "profile.pb"
    facts_path = tmp_path / "facts.json"
    config_path = tmp_path / "boundaries.toml"
    output_path = tmp_path / "boundaries.json"
    profile_path.write_bytes(_boundary_decomposition_profile_bytes())
    facts_path.write_text(
        dumps_sample_facts(load_profile(str(profile_path)).to_sample_facts()),
        encoding="utf-8",
    )
    config_path.write_text(
        """
[category]
"View Models" = "path:app/view_models/**"
"Components" = "path:app/components/**"
"Cache Client" = "library:cache-client"
"Serialization" = "name:JSON.generate"

[domain]
"Component rendering" = "path:app/components/**"
"View models" = "path:app/view_models/**"
"Rendering fallback" = { patterns = ["path:app/rendering/**"], fallback = true }

[[boundary]]
label = "Request render"
function = "RequestHandler#render_response"

[boundary.attributables]
p90_ms = 200.0

[boundary.bucket]
"Application code" = ["View Models", "Components"]
"Mechanics" = ["Cache Client", "Serialization"]
""".strip(),
        encoding="utf-8",
    )

    assert (
        clankerprof_main(
            [
                "boundaries",
                "--profile",
                str(profile_path),
                "--config",
                str(config_path),
            ]
        )
        == 0
    )
    profile_payload = json.loads(capsys.readouterr().out)
    boundary = cast(list[dict[str, object]], profile_payload["boundaries"])[0]
    assert boundary["total_time_ns"] == 100_000_000
    assert boundary["domains"]

    assert (
        autoclanker_main(
            [
                "pprof",
                "boundaries",
                "--facts",
                str(facts_path),
                "--config",
                str(config_path),
                "--output",
                str(output_path),
            ]
        )
        == 0
    )
    alias_payload = json.loads(capsys.readouterr().out)
    assert alias_payload == {
        "tool": "clankerprof_boundaries",
        "ok": True,
        "output": str(output_path),
    }
    assert json.loads(output_path.read_text(encoding="utf-8")) == profile_payload


@covers("M9-007")
def test_clankerprof_boundary_function_shorthand_handles_colon_names(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    builder = PprofFixtureBuilder.create()
    boundary = builder.location(
        builder.function(
            "Example::BaseResponder#render",
            "/app/responders/base_responder.rb",
        )
    )
    leaf = builder.location(builder.function("Presenter#call", "/app/presenter.rb"))
    builder.sample((leaf, boundary), 7_000_000)

    profile_path = tmp_path / "profile.pb"
    config_path = tmp_path / "boundaries.toml"
    profile_path.write_bytes(builder.encode())
    config_path.write_text(
        """
[category]
"Application" = "path:app/**"

[[boundary]]
label = "Request render"
function = "Example::BaseResponder#render"
""".strip(),
        encoding="utf-8",
    )

    assert (
        clankerprof_main(
            [
                "boundaries",
                "--profile",
                str(profile_path),
                "--config",
                str(config_path),
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    boundary_payload = cast(list[dict[str, object]], payload["boundaries"])[0]
    assert boundary_payload["total_time_ns"] == 7_000_000


@covers("M9-007")
def test_clankerprof_boundary_config_supports_predicate_expressions_and_category_refs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile_path = tmp_path / "profile.pb"
    rules_path = tmp_path / "runtime.yml"
    config_path = tmp_path / "boundaries.toml"
    profile_path.write_bytes(_boundary_decomposition_profile_bytes())
    rules_path.write_text(
        """
name: test-runtime
semantic_rules:
  - category: Runtime Serialization
    name_prefixes:
      - JSON.
""".strip(),
        encoding="utf-8",
    )
    config_path.write_text(
        """
[category]
"View Models" = { all = ["path:app/**"], not = "path:app/components/**" }
"Components" = "path:app/components/**"
"Serialization grouped" = "runtime_category:Runtime Serialization"

[domain]
"Non-component application" = { all = ["path:app/**"], not = "path:app/components/**" }
"Component rendering" = "category:Components"

[[boundary]]
label = "Request render"
match = { all = ["name_eq:RequestHandler#render_response"], not = "path:app/jobs/**" }

[boundary.bucket]
"Application code" = ["View Models", "Components"]
"Runtime work" = ["Serialization grouped"]
""".strip(),
        encoding="utf-8",
    )

    assert (
        clankerprof_main(
            [
                "boundaries",
                "--profile",
                str(profile_path),
                "--config",
                str(config_path),
                "--runtime-rules",
                str(rules_path),
                "--no-enhanced",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    boundary = cast(list[dict[str, object]], payload["boundaries"])[0]
    buckets = {
        item["name"]: item
        for item in cast(list[dict[str, object]], boundary["buckets"])
    }
    assert buckets["Application code"]["time_ns"] == 30_000_000
    assert buckets["Runtime work"]["time_ns"] == 40_000_000

    domains = {
        item["name"]: item
        for item in cast(list[dict[str, object]], boundary["domains"])
    }
    assert domains["Non-component application"]["time_ns"] == 50_000_000
    assert domains["Component rendering"]["time_ns"] == 50_000_000
    domain_costs = {
        item["name"]: item
        for item in cast(
            list[dict[str, object]],
            domains["Non-component application"]["cost_kinds"],
        )
    }
    assert domain_costs["Serialization grouped"]["time_ns"] == 40_000_000


@covers("M9-007")
def test_clankerprof_scope_config_aliases_preserve_boundary_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile_path = tmp_path / "profile.pb"
    rules_path = tmp_path / "runtime.yml"
    legacy_config_path = tmp_path / "boundaries.toml"
    scope_config_path = tmp_path / "scopes.toml"
    profile_path.write_bytes(_boundary_decomposition_profile_bytes())
    rules_path.write_text(
        """
name: test-runtime
semantic_rules:
  - category: Runtime Serialization
    name_prefixes:
      - JSON.
""".strip(),
        encoding="utf-8",
    )
    legacy_config_path.write_text(
        """
[category]
"View Models" = { all = ["path:app/**"], not = "path:app/components/**" }
"Components" = "path:app/components/**"
"Serialization grouped" = "runtime_category:Runtime Serialization"

[domain]
"Non-component application" = { all = ["path:app/**"], not = "path:app/components/**" }
"Component rendering" = "category:Components"

[[boundary]]
label = "Request render"
match = { all = ["name_eq:RequestHandler#render_response"], not = "path:app/jobs/**" }

[boundary.bucket]
"Application code" = ["View Models", "Components"]
"Runtime work" = ["Serialization grouped"]
""".strip(),
        encoding="utf-8",
    )
    scope_config_path.write_text(
        """
[cost_kind]
"View Models" = { all = ["path:app/**"], not = "path:app/components/**" }
"Components" = "path:app/components/**"
"Serialization grouped" = "runtime_label:Runtime Serialization"

[owner]
"Non-component application" = { all = ["path:app/**"], not = "path:app/components/**" }
"Component rendering" = "cost_kind:Components"

[[scope]]
label = "Request render"
selector = { all = ["name_eq:RequestHandler#render_response"], not = "path:app/jobs/**" }

[scope.rollup]
"Application code" = ["View Models", "Components"]
"Runtime work" = ["Serialization grouped"]
""".strip(),
        encoding="utf-8",
    )

    legacy_args = [
        "boundaries",
        "--profile",
        str(profile_path),
        "--config",
        str(legacy_config_path),
        "--runtime-rules",
        str(rules_path),
        "--no-enhanced",
    ]
    scope_args = [
        "scopes",
        "--profile",
        str(profile_path),
        "--config",
        str(scope_config_path),
        "--runtime-rules",
        str(rules_path),
        "--no-enhanced",
    ]

    assert clankerprof_main(legacy_args) == 0
    legacy_payload = json.loads(capsys.readouterr().out)
    assert clankerprof_main(scope_args) == 0
    scope_payload = json.loads(capsys.readouterr().out)

    assert scope_payload == legacy_payload
    assert scope_payload["tool"] == "clankerprof_boundaries"
    assert "boundaries" in scope_payload


@covers("M9-007")
def test_clankerprof_scope_config_rejects_mixed_preferred_and_legacy_sections(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile_path = tmp_path / "profile.pb"
    config_path = tmp_path / "scopes.toml"
    profile_path.write_bytes(_boundary_decomposition_profile_bytes())
    config_path.write_text(
        """
[cost_kind]
"Application" = "path:app/**"

[category]
"Runtime" = "name:JSON.generate"

[[scope]]
label = "Request render"
function = "RequestHandler#render_response"
""".strip(),
        encoding="utf-8",
    )

    assert (
        clankerprof_main(
            [
                "scopes",
                "--profile",
                str(profile_path),
                "--config",
                str(config_path),
            ]
        )
        == 2
    )
    payload = json.loads(capsys.readouterr().err)
    assert "Use only one of [cost_kind] or [category]" in payload["error"]


@covers("M9-007")
def test_clankerprof_boundary_config_rejects_recursive_category_predicates(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile_path = tmp_path / "profile.pb"
    config_path = tmp_path / "boundaries.toml"
    profile_path.write_bytes(_boundary_decomposition_profile_bytes())
    config_path.write_text(
        """
[category]
"Outer" = "category:Inner"
"Inner" = "path:app/**"

[[boundary]]
label = "Request render"
function = "RequestHandler#render_response"
""".strip(),
        encoding="utf-8",
    )

    assert (
        clankerprof_main(
            [
                "boundaries",
                "--profile",
                str(profile_path),
                "--config",
                str(config_path),
            ]
        )
        == 2
    )
    payload = json.loads(capsys.readouterr().err)
    assert "cannot reference category:" in payload["error"]


@covers("M9-007")
def test_clankerprof_boundary_exclusions_build_residual_scopes() -> None:
    options = BoundaryAnalysisOptions(
        categories=(
            BoundaryCategoryDefinition(
                "Application",
                parse_frame_predicates(("path:app/**",)),
            ),
        ),
        boundaries=(
            BoundaryDefinition(
                name="Request total",
                predicates=parse_frame_predicates(
                    ("name_eq:MiddlewareStack#call",),
                    default_key="name_eq",
                ),
                buckets={"Application": ("Application",)},
            ),
            BoundaryDefinition(
                name="Request outside render",
                predicates=parse_frame_predicates(
                    ("name_eq:MiddlewareStack#call",),
                    default_key="name_eq",
                ),
                buckets={"Application": ("Application",)},
                exclude_descendants=parse_frame_predicates(
                    ("name_eq:RequestHandler#render_response",),
                    default_key="name_eq",
                ),
            ),
        ),
    )

    rendered = render_boundary_json(
        analyze_boundaries(
            decode_profile_bytes(_boundary_decomposition_profile_bytes()),
            options,
        )
    )
    boundaries = {
        item["name"]: item
        for item in cast(list[dict[str, object]], rendered["boundaries"])
    }
    assert boundaries["Request total"]["total_time_ns"] == 100_000_000
    assert boundaries["Request outside render"]["total_time_ns"] == 0


@covers("M9-007")
def test_clankerprof_boundary_predicate_matching_is_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = decode_profile_bytes(
        _boundary_decomposition_profile_bytes(sample_repetitions=100)
    )
    options = _generic_boundary_options()
    original = clankerprof_scopes.match_path_pattern
    call_count = 0

    def counted_match_path_pattern(
        pattern: str,
        path: str,
        rules: RuntimeRuleSet = DEFAULT_RUNTIME_RULES,
    ) -> bool:
        nonlocal call_count
        call_count += 1
        return original(pattern, path, rules)

    monkeypatch.setattr(
        clankerprof_scopes,
        "match_path_pattern",
        counted_match_path_pattern,
    )

    result = analyze_boundary_facts(profile.to_sample_facts(), options)

    assert result.boundaries[0].total_time == 10_000_000_000
    assert call_count < 40


@covers("M9-007")
def test_clankerprof_boundary_expression_matching_stays_frame_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = decode_profile_bytes(
        _boundary_decomposition_profile_bytes(sample_repetitions=100)
    )
    options = BoundaryAnalysisOptions(
        categories=(
            BoundaryCategoryDefinition(
                "Non-job application",
                FramePredicateExpr(
                    all=(frame_predicate_expr(("path:app/**",)),),
                    not_=(frame_predicate_expr(("path:app/jobs/**",)),),
                ),
            ),
        ),
        boundaries=(
            BoundaryDefinition(
                name="Request render",
                predicates=FramePredicateExpr(
                    all=(
                        frame_predicate_expr(
                            ("name_eq:RequestHandler#render_response",),
                            default_key="name_eq",
                        ),
                    ),
                    not_=(frame_predicate_expr(("path:app/jobs/**",)),),
                ),
            ),
        ),
    )
    original = clankerprof_scopes.match_path_pattern
    call_count = 0

    def counted_match_path_pattern(
        pattern: str,
        path: str,
        rules: RuntimeRuleSet = DEFAULT_RUNTIME_RULES,
    ) -> bool:
        nonlocal call_count
        call_count += 1
        return original(pattern, path, rules)

    monkeypatch.setattr(
        clankerprof_scopes,
        "match_path_pattern",
        counted_match_path_pattern,
    )

    result = analyze_boundary_facts(profile.to_sample_facts(), options)

    assert result.boundaries[0].total_time == 10_000_000_000
    assert call_count < 50


@covers("M9-007")
def test_clankerprof_boundary_category_predicates_stay_frame_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = decode_profile_bytes(
        _boundary_decomposition_profile_bytes(sample_repetitions=100)
    )
    options = BoundaryAnalysisOptions(
        categories=(
            BoundaryCategoryDefinition(
                "View Models",
                parse_frame_predicates(("path:app/view_models/**",)),
            ),
            BoundaryCategoryDefinition(
                "Components",
                parse_frame_predicates(("path:app/components/**",)),
            ),
            BoundaryCategoryDefinition(
                "Serialization",
                parse_frame_predicates(("name:JSON.generate",)),
            ),
        ),
        domains=(
            BoundaryDomainDefinition(
                "Component rendering",
                parse_frame_predicates(("category:Components",)),
            ),
            BoundaryDomainDefinition(
                "View models",
                parse_frame_predicates(("category:View Models",)),
            ),
        ),
        boundaries=(
            BoundaryDefinition(
                name="Request render",
                predicates=parse_frame_predicates(
                    ("name_eq:RequestHandler#render_response",),
                    default_key="name_eq",
                ),
            ),
        ),
    )
    original = clankerprof_scopes.match_path_pattern
    call_count = 0

    def counted_match_path_pattern(
        pattern: str,
        path: str,
        rules: RuntimeRuleSet = DEFAULT_RUNTIME_RULES,
    ) -> bool:
        nonlocal call_count
        call_count += 1
        return original(pattern, path, rules)

    monkeypatch.setattr(
        clankerprof_scopes,
        "match_path_pattern",
        counted_match_path_pattern,
    )

    result = analyze_boundary_facts(profile.to_sample_facts(), options)

    assert result.boundaries[0].total_time == 10_000_000_000
    assert call_count < 50


@covers("M9-002")
def test_clankerprof_path_pattern_matching_keeps_legacy_regex_and_gem_compatibility() -> (
    None
):
    path = "/workspace/app/view_models/card.rb"

    assert match_category_pattern(r"[/\\]app[/\\]view_models[/\\]", path)
    assert match_category_pattern("app/view_models/**", path)
    assert match_category_pattern("path:app/view_models/**", path)
    assert match_category_pattern(r"regex:[/\\]app[/\\]view_models[/\\]", path)
    assert match_path_pattern("app/view_models/**", path)
    assert match_path_pattern("regex:[/\\\\]app[/\\\\]view_models[/\\\\]", path)
    assert match_category_pattern(
        "gem:cache-client",
        "/bundle/ruby/4.0.0/gems/cache-client-1.2.3/lib/client.rb",
    )
    assert match_category_pattern(
        "library:cache-client",
        "/bundle/ruby/4.0.0/gems/cache-client-1.2.3/lib/client.rb",
        ruby_rules(_ruby_core_classes()),
    )


@covers("M9-003", "M9-004")
def test_clankerprof_dependency_selectors_are_runtime_rule_driven() -> None:
    generic_rules = load_runtime_rules("generic")
    ruby = ruby_rules(_ruby_core_classes())

    assert (
        extract_library_name(
            "/srv/app/vendor/cache-client-1.2.3/lib/client.rb",
            generic_rules,
        )
        == "cache-client"
    )
    assert (
        extract_library_name(
            "/workspace/node_modules/@maps/tile-cache/dist/index.js",
            generic_rules,
        )
        == "@maps/tile-cache"
    )
    assert (
        extract_library_name(
            "/bundle/ruby/4.0.0/gems/cache-client-1.2.3/lib/client.rb",
            generic_rules,
        )
        is None
    )
    assert (
        extract_library_name(
            "/bundle/ruby/4.0.0/gems/cache-client-1.2.3/lib/client.rb",
            ruby,
        )
        == "cache-client"
    )
    assert (
        extract_gem_name("/bundle/ruby/4.0.0/gems/cache-client-1.2.3/lib/client.rb")
        == "cache-client"
    )
    assert match_path_pattern(
        "dependency:cache-client",
        "/srv/app/vendor/cache-client-1.2.3/lib/client.rb",
        generic_rules,
    )
    assert match_path_pattern(
        "library:cache-client",
        "/bundle/ruby/4.0.0/gems/cache-client-1.2.3/lib/client.rb",
        ruby,
    )
    assert match_path_pattern(
        "gem:cache-client",
        "/bundle/ruby/4.0.0/gems/cache-client-1.2.3/lib/client.rb",
        generic_rules,
    )


@covers("M9-005")
def test_clankerprof_target_cli_supports_minimal_target_shortcut(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(_request_rendering_profile_bytes())

    assert (
        clankerprof_main(
            [
                "targets",
                "--profile",
                str(profile_path),
                "--target",
                "RequestHandler#render_response",
            ]
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out)
    parent = cast(
        dict[str, object],
        cast(dict[str, object], payload["parents"])["RequestHandler#render_response"],
    )
    categories = cast(list[dict[str, object]], parent["categories"])
    assert parent["total_time_ns"] == 100_000_000
    assert categories[0]["name"] == "Other"
    assert categories[0]["time_ns"] == 100_000_000
    assert categories[0]["samples"] == 4


@covers("M9-003")
def test_clankerprof_ruby_rules_support_simplification_folding_and_attributables() -> (
    None
):
    profile = decode_profile_bytes(_ruby_profile_bytes())
    config = {
        "Target#render": {
            "Application": r"[/\\]app[/\\]",
            "Gem": r"[/\\]gems[/\\]",
        }
    }
    core = {"String", "Kernel", "Marshal"}

    simplified = analyze_targets(
        profile,
        config,
        TargetAnalysisOptions(runtime_rules=ruby_rules(core)),
    )["Target#render"]
    assert simplified["Ruby Core (Native)"].cpu_time == 1_000_000_000
    assert simplified["Instrumentation Overhead"].cpu_time == 2_000_000_000
    assert simplified["Serialization Overhead"].cpu_time == 3_000_000_000
    assert simplified["Template Engine Native"].cpu_time == 4_000_000_000

    folded = analyze_targets(
        profile,
        config,
        TargetAnalysisOptions(
            runtime_rules=ruby_rules(core, verbose=True),
            fold_runtime_internals=True,
            track_semantic_callers=True,
        ),
    )["Target#render"]
    assert "Ruby Core (Native)" not in folded
    assert folded["Application"].cpu_time == 4_000_000_000
    assert folded["StatsD Gem"].cpu_time == 2_000_000_000
    assert folded["Template Engine Native"].cpu_time == 4_000_000_000
    assert folded["Application"].folded_from == {
        "String#gsub": 1_000_000_000,
        "Marshal.load": 3_000_000_000,
    }

    csv_output = render_target_csv(
        {"Target#render": folded},
        attributables={"request_count": {"Target#render": 10_000}},
        simplified=True,
    )
    assert "request_count" in csv_output
    assert "Application" in csv_output
    assert "4000.0" in csv_output


@covers("M9-003")
def test_clankerprof_loads_external_runtime_rule_packs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    builder = PprofFixtureBuilder.create()
    target = builder.location(builder.function("Target#render", "/srv/app/target.py"))
    app = builder.location(builder.function("App::Page#render", "/srv/app/page.py"))
    allocation = builder.location(builder.function("Object#new", "<native>"))
    trace = builder.location(
        builder.function("TraceLib::Span#finish", "/deps/trace-lib/span.py")
    )
    native_constructor = builder.location(
        builder.function("ReportBuilder::Row.new", "<native>")
    )
    view_constructor = builder.location(
        builder.function("ReceiptView::Line.new", "<native>")
    )
    builder.sample((allocation, app, target), 10_000_000)
    builder.sample((allocation, trace, target), 20_000_000)
    builder.sample((trace, target), 30_000_000)
    builder.sample((allocation, native_constructor, target), 5_000_000)
    builder.sample((allocation, view_constructor, target), 7_000_000)

    profile = decode_profile_bytes(builder.encode())
    rules_path = tmp_path / "runtime-rules.yml"
    rules_path.write_text(
        """
name: demo-runtime
core_native_default_category: Runtime Allocation
native_path_markers:
  - <native>
library_path_patterns:
  - regex:/deps/([^/]+)/
library_selector_path_patterns:
  plugin:
    - regex:/plugins/([^/]+)/
library_name_suffix_patterns:
  - -[0-9].*
semantic_rules:
  - category: Tracing Library
    name_contains:
      - TraceLib
native_name_category_rules:
  - category: Presentation Model
    name_patterns:
      - '^(?=.*View)[A-Z][A-Za-z0-9_]*(::[A-Z][A-Za-z0-9_]*)*\\.new$'
  - category: Application
    name_patterns:
      - '^[A-Z][A-Za-z0-9_]*(::[A-Z][A-Za-z0-9_]*)*\\.new$'
always_foldable_categories:
  - Runtime Allocation
""",
        encoding="utf-8",
    )
    runtime_rules = load_runtime_rules_file(
        rules_path,
        core_classes={"Object"},
    )
    assert match_path_pattern(
        "plugin:maps-extension",
        "/srv/plugins/maps-extension-2.1.0/lib/extension.py",
        runtime_rules,
    )

    result = analyze_targets(
        profile,
        {"Target#render": {"Application": "path:/srv/app/**"}},
        TargetAnalysisOptions(
            runtime_rules=runtime_rules,
            fold_runtime_internals=True,
            track_semantic_callers=True,
        ),
    )["Target#render"]

    assert result["Application"].cpu_time == 15_000_000
    assert result["Application"].folded_from == {"Object#new": 15_000_000}
    assert result["Presentation Model"].cpu_time == 7_000_000
    assert result["Presentation Model"].folded_from == {"Object#new": 7_000_000}
    assert result["Tracing Library"].cpu_time == 50_000_000
    assert result["Tracing Library"].folded_from == {"Object#new": 20_000_000}

    config_path = tmp_path / "target-config.json"
    profile_path = tmp_path / "profile.pb"
    attributables_path = tmp_path / "attributables.json"
    profile_path.write_bytes(builder.encode())
    config_path.write_text(
        json.dumps({"Target#render": {"Application": "path:/srv/app/**"}}),
        encoding="utf-8",
    )
    attributables_path.write_text(
        json.dumps({"p90_ms": {"Target#render": 120.0}}),
        encoding="utf-8",
    )
    assert (
        clankerprof_main(
            [
                "targets",
                "--profile",
                str(profile_path),
                "--config",
                str(config_path),
                "--runtime-rules",
                str(rules_path),
                "--core-classes",
                str(_write_core_csv(tmp_path)),
                "--fold-runtime-internals",
                "--format",
                "simple-csv",
                "--attributables",
                str(attributables_path),
            ]
        )
        == 0
    )
    rendered = capsys.readouterr().out
    assert "Tracing Library" in rendered
    assert "Presentation Model" in rendered
    assert "p90_ms" in rendered
    assert "83.3" in rendered

    assert runtime_rules_from_file(rules_path, core_classes={"Object"}).name == (
        "demo-runtime"
    )


@covers("M9-003")
def test_clankerprof_loads_packaged_ruby_core_classes_by_default(
    tmp_path: Path,
) -> None:
    assert len(load_default_ruby_core_classes()) > 1_000

    builder = PprofFixtureBuilder.create()
    target = builder.location(builder.function("Target#render", "/app/target.rb"))
    monitor = builder.location(builder.function("Monitor#synchronize", "<cfunc>"))
    builder.sample((monitor, target), 11_000_000)

    profile_path = tmp_path / "profile.pb"
    config_path = tmp_path / "target-config.json"
    output_path = tmp_path / "targets.json"
    profile_path.write_bytes(builder.encode())
    config_path.write_text(json.dumps({"Target#render": {}}), encoding="utf-8")

    assert (
        clankerprof_main(
            [
                "targets",
                "--profile",
                str(profile_path),
                "--config",
                str(config_path),
                "--runtime",
                "ruby",
                "--format",
                "json",
                "--output",
                str(output_path),
            ]
        )
        == 0
    )

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    parent = cast(
        dict[str, object], cast(dict[str, object], payload["parents"])["Target#render"]
    )
    categories = cast(list[dict[str, object]], parent["categories"])
    assert categories[0]["name"] == "Ruby Core (Native)"
    assert categories[0]["time_ns"] == 11_000_000


@covers("M9-003")
def test_clankerprof_ruby_rule_pack_preserves_legacy_categorization_cases() -> None:
    rules = ruby_rules(_ruby_core_classes())

    def category(name: str, filename: str) -> str | None:
        return categorize_ruby_frame(
            Frame(
                location_id=1,
                function_id=1,
                name=name,
                filename=filename,
            ),
            rules,
        )

    cases = [
        ("String#gsub", "<cfunc>", "Ruby Core (Native)"),
        ("Array#map", "<cfunc>", "Ruby Core (Native)"),
        ("Hash#each", "<cfunc>", "Ruby Core (Native)"),
        ("Enumerator#next", "<cfunc>", "Ruby Core (Native)"),
        ("Integer#to_s", "<cfunc>", "Ruby Core (Native)"),
        ("Time.now", "<cfunc>", "Ruby Core (Native)"),
        ("File.read", "<cfunc>", "Ruby Core (Native)"),
        ("Dir.glob", "<cfunc>", "Ruby Core (Native)"),
        ("Class#new", "<cfunc>", "Ruby Core (Native)"),
        ("Module#include", "<cfunc>", "Ruby Core (Native)"),
        ("Object#send", "<cfunc>", "Ruby Core (Native)"),
        ("foo", "<internal:kernel>", "Ruby Internals"),
        ("bar", "<internal:marshal>", "Ruby Internals"),
        (
            "Enumerable#index_by",
            "/usr/local/lib/ruby/3.2.0/enumerable.rb",
            "Ruby Stdlib",
        ),
        ("Enumerable#map", "/usr/lib/ruby/3.2.0/enumerable.rb", "Ruby Stdlib"),
        ("Enumerable#index_by", "/app/vendor/ruby/3.2.0/lib/enumerable.rb", None),
        ("Digest::MD5#digest", "<cfunc>", "Digest (Native)"),
        ("BigDecimal#to_s", "<cfunc>", "Ruby Core (Native)"),
        ("CGI::escape", "<cfunc>", "Ruby Core (Native)"),
        ("Set#add", "<cfunc>", "Ruby Core (Native)"),
        ("StringScanner#scan", "<cfunc>", "Ruby Core (Native)"),
        ("Random.bytes", "<cfunc>", "Ruby Core (Native)"),
        ("TemplateEngine::Native#render", "<cfunc>", "Template Engine Native"),
        ("MessagePack::Unpacker#read", "<cfunc>", "Serialization (Native)"),
        ("Snappy.inflate", "<cfunc>", "Compression (Native)"),
        ("Zlib::Deflate.deflate", "<cfunc>", "Compression (Native)"),
        ("Trilogy#query", "<cfunc>", "Trilogy (Native)"),
        ("OpenSSL::Cipher#encrypt", "<cfunc>", "OpenSSL (Native)"),
        ("OpenSSL::Digest#initialize", "<cfunc>", "OpenSSL (Native)"),
        ("OpenSSL::HMAC#update", "<cfunc>", "OpenSSL (Native)"),
        ("OpenSSL::Cipher#decrypt", "<cfunc>", "OpenSSL (Native)"),
        ("OpenSSL::PKey::EC#initialize", "<cfunc>", "OpenSSL (Native)"),
        ("JSON::parse", "<cfunc>", "JSON (Native)"),
        ("JSON::State#initialize", "<cfunc>", "JSON (Native)"),
        ("JSONC.Parser#parse", "<cfunc>", "JSON (Native)"),
        ("Psych::load", "<cfunc>", "YAML (Native)"),
        ("Psych::Parser#parse", "<cfunc>", "YAML (Native)"),
        ("Thread::Mutex#lock", "<cfunc>", "Ruby Threading"),
        ("IO#read", "<cfunc>", "IO (Native)"),
        ("StatsD.increment", "<cfunc>", "StatsD (Native)"),
        (
            "StatsD.distribution",
            "/usr/local/lib/ruby/3.2.0/forwardable.rb",
            "StatsD Gem",
        ),
        (
            "OpenTelemetry::SDK::Internal#valid_simple_value?",
            "<cfunc>",
            "OpenTelemetry (Native)",
        ),
        (
            "OpenTelemetry::Context.stack",
            "/gems/opentelemetry-api/lib/context.rb",
            "OpenTelemetry Gems",
        ),
        (
            "ActiveSupport::Cache::Entry#value",
            "/gems/activesupport/lib/cache.rb",
            "ActiveSupport Gem",
        ),
        (
            "ActiveRecord::Base.connection",
            "/gems/activerecord/lib/base.rb",
            "ActiveRecord Gem",
        ),
        ("I18n.translate", "/gems/i18n/lib/i18n.rb", "I18n Gem"),
        (
            "I18n::Backend::Base#translate",
            "/gems/i18n/lib/i18n/backend/base.rb",
            "I18n Gem",
        ),
        (
            "CacheClient::Native#with_cache",
            "<cfunc>",
            "Cache Client (Native)",
        ),
        (
            "CacheClient::Memcached#read_multi",
            "/app/gems/cache-client/lib/cache_client/memcached.rb",
            "Cache Client Gem",
        ),
        (
            "Dalli::Protocol::ConnectionManager#flush",
            "/gems/dalli/lib/dalli.rb",
            "Dalli Gem",
        ),
        ("Dalli::Client#get", "<cfunc>", "Dalli (Native)"),
        ("Trilogy::Connection#query", "/gems/trilogy/lib/trilogy.rb", "Trilogy Gem"),
        (
            "MessageCodec::Types.time_unpack",
            "/gems/message-codec/lib/types.rb",
            "Message Codec Gem",
        ),
        ("MessageCodec::Native#load", "<cfunc>", "Serialization (Native)"),
        ("Net::HTTP#get", "<cfunc>", None),
        ("::Array#map", "<cfunc>", "Ruby Core (Native)"),
        ("Foo::String#process", "/app/lib/foo.rb", None),
        ("App::Array#custom", "/app/models/array.rb", None),
        (
            "Hash#stringify_keys",
            "/gems/activesupport/lib/active_support/core_ext/hash/keys.rb",
            None,
        ),
        (
            "Hash#deep_symbolize_keys",
            "/gems/activesupport/lib/active_support/core_ext/hash/keys.rb",
            None,
        ),
        (
            "Object#present?",
            "/gems/activesupport/lib/active_support/core_ext/object/blank.rb",
            None,
        ),
        ("Monitor#synchronize", "<cfunc>", "Ruby Core (Native)"),
        ("Ractor#[]", "<internal:ractor>", "Ruby Internals"),
        ("Ractor.current", "<internal:ractor>", "Ruby Internals"),
    ]
    for name, filename, expected in cases:
        assert category(name, filename) == expected


@covers("M9-003")
@pytest.mark.parametrize(
    ("verbose", "fold", "present", "absent"),
    [
        (
            False,
            False,
            {
                "Instrumentation Overhead",
                "Serialization Overhead",
                "Translation & HTML Sanitization",
                "Template Engine Native",
                "Ruby Core (Native)",
                "Ruby Internals",
            },
            {"StatsD Gem", "OpenTelemetry Gems"},
        ),
        (
            True,
            False,
            {
                "StatsD Gem",
                "OpenTelemetry Gems",
                "Serialization (Native)",
                "OpenSSL (Native)",
                "Message Codec Gem",
                "I18n Gem",
                "Template Engine Native",
                "Ruby Core (Native)",
                "Ruby Internals",
            },
            {
                "Instrumentation Overhead",
                "Serialization Overhead",
                "Translation & HTML Sanitization",
            },
        ),
        (
            False,
            True,
            {
                "Instrumentation Overhead",
                "Serialization Overhead",
                "Translation & HTML Sanitization",
                "Template Engine Native",
            },
            {
                "Ruby Core (Native)",
                "Ruby Internals",
                "StatsD Gem",
                "OpenTelemetry Gems",
            },
        ),
        (
            True,
            True,
            {
                "StatsD Gem",
                "OpenTelemetry Gems",
                "Message Codec Gem",
                "I18n Gem",
                "Template Engine Native",
            },
            {
                "Ruby Core (Native)",
                "Ruby Internals",
                "Serialization (Native)",
                "OpenSSL (Native)",
                "Instrumentation Overhead",
                "Serialization Overhead",
            },
        ),
    ],
)
def test_clankerprof_preserves_legacy_ruby_flag_combinations(
    verbose: bool,
    fold: bool,
    present: set[str],
    absent: set[str],
) -> None:
    profile = decode_profile_bytes(_legacy_flag_matrix_profile_bytes())
    categories = analyze_targets(
        profile,
        {"Example::HtmlResponder#render_template": {}},
        TargetAnalysisOptions(
            runtime_rules=ruby_rules(_ruby_core_classes(), verbose=verbose),
            fold_runtime_internals=fold,
        ),
    )["Example::HtmlResponder#render_template"]

    assert sum(item.cpu_time for item in categories.values()) == 9_400_000_000
    assert present <= set(categories)
    assert absent.isdisjoint(categories)


@covers("M9-003")
def test_clankerprof_preserves_main_simplified_category_totals_and_never_folds() -> (
    None
):
    profile = decode_profile_bytes(_main_category_profile_bytes())
    config = {
        "Example::HtmlResponder#render_template": {
            "Application": r"[/\\]app[/\\]",
            "OpenTelemetry Gems": r"[/\\]gems[/\\]opentelemetry",
            "StatsD Gem": r"[/\\]gems[/\\]statsd",
            "ActiveSupport Gem": r"[/\\]gems[/\\]activesupport",
            "I18n Gem": r"[/\\]gems[/\\]i18n",
        }
    }

    for fold in (False, True):
        categories = analyze_targets(
            profile,
            config,
            TargetAnalysisOptions(
                runtime_rules=ruby_rules(_ruby_core_classes()),
                fold_runtime_internals=fold,
            ),
        )["Example::HtmlResponder#render_template"]
        assert categories["Serialization Overhead"].cpu_time == 3_000_000_000
        assert categories["I/O Overhead"].cpu_time == 2_500_000_000
        assert categories["Instrumentation Overhead"].cpu_time == 1_500_000_000
        assert categories["Translation & HTML Sanitization"].cpu_time == 2_000_000_000


@covers("M9-003")
def test_clankerprof_exports_semantic_caller_csv(tmp_path: Path) -> None:
    profile = decode_profile_bytes(_ruby_profile_bytes())
    results = analyze_targets(
        profile,
        {"Target#render": {"Application": r"[/\\]app[/\\]", "Gem": r"[/\\]gems[/\\]"}},
        TargetAnalysisOptions(
            runtime_rules=ruby_rules(_ruby_core_classes(), verbose=True),
            fold_runtime_internals=True,
            track_semantic_callers=True,
        ),
    )
    rendered = render_semantic_callers_csv(
        results,
        runtime_rules=ruby_rules(_ruby_core_classes()),
    )
    assert (
        "Parent Function,Category,Leaf Function,Leaf Samples,Top Caller,"
        "Caller Samples,Caller File"
    ) in rendered
    assert "Kernel#clone" in rendered
    assert "StatsD::Instrument::Aggregator#increment" in rendered
    assert "deps/statsd-instrument/lib/statsd/instrument/aggregator.rb" in rendered

    profile_path = tmp_path / "profile.pb"
    config_path = tmp_path / "target-config.json"
    semantic_path = tmp_path / "semantic-callers.csv"
    profile_path.write_bytes(_ruby_profile_bytes())
    config_path.write_text(
        json.dumps({"Target#render": {"Application": r"[/\\]app[/\\]"}}),
        encoding="utf-8",
    )
    assert (
        clankerprof_main(
            [
                "targets",
                "--profile",
                str(profile_path),
                "--config",
                str(config_path),
                "--runtime",
                "ruby",
                "--ruby-core-classes",
                str(_write_core_csv(tmp_path)),
                "--track-semantic-callers",
                "--semantic-callers-csv",
                str(semantic_path),
            ]
        )
        == 0
    )
    assert "Kernel#clone" in semantic_path.read_text(encoding="utf-8")


@covers("M9-003")
def test_clankerprof_text_report_includes_folded_and_semantic_caller_sections() -> None:
    profile = decode_profile_bytes(_ruby_profile_bytes())
    results = analyze_targets(
        profile,
        {"Target#render": {"Application": r"[/\\]app[/\\]", "Gem": r"[/\\]gems[/\\]"}},
        TargetAnalysisOptions(
            runtime_rules=ruby_rules(_ruby_core_classes(), verbose=True),
            fold_runtime_internals=True,
            track_semantic_callers=True,
        ),
    )

    rendered = render_target_text(
        results,
        show_folded=True,
        show_semantic_callers=True,
    )

    assert "Total runtime internals folded into categories" in rendered
    assert "Runtime internals folded into categories" in rendered
    assert "Semantic callers for runtime internals" in rendered
    assert "Kernel#clone" in rendered
    assert "StatsD::Instrument::Aggregator#increment" in rendered


@covers("M9-003")
def test_clankerprof_target_csv_skips_runtime_stdlib_when_selecting_callsite() -> None:
    profile = decode_profile_bytes(_stdlib_caller_profile_bytes())
    results = analyze_targets(
        profile,
        {"Target#render": {"Application": r"[/\\]app[/\\]"}},
        TargetAnalysisOptions(
            runtime_rules=ruby_rules(_ruby_core_classes(), verbose=True),
            fold_runtime_internals=True,
        ),
    )
    csv_output = render_target_csv(results, simplified=True)
    assert "App::Presenter#call" in csv_output
    assert "Forwardable#_delegator_method" not in csv_output


@covers("M9-003")
def test_clankerprof_supports_legacy_no_enhanced_native_caller_fallback(
    tmp_path: Path,
) -> None:
    profile = decode_profile_bytes(_legacy_no_enhanced_profile_bytes())
    config = {"Target#render": {"Application": r"[/\\]app[/\\]"}}

    generic = analyze_targets(profile, config)["Target#render"]
    assert generic["Other"].cpu_time == 5_000_000

    no_enhanced = analyze_targets(
        profile,
        config,
        TargetAnalysisOptions(
            runtime_rules=ruby_rules(_ruby_core_classes()),
            enhanced_runtime_categorization=False,
            legacy_no_enhanced_caller_fallback=True,
        ),
    )["Target#render"]
    assert no_enhanced["Application"].cpu_time == 5_000_000

    profile_path = tmp_path / "profile.pb"
    config_path = tmp_path / "target-config.json"
    output_path = tmp_path / "targets.json"
    profile_path.write_bytes(_legacy_no_enhanced_profile_bytes())
    config_path.write_text(json.dumps(config), encoding="utf-8")
    assert (
        clankerprof_main(
            [
                "targets",
                "--profile",
                str(profile_path),
                "--config",
                str(config_path),
                "--no-enhanced",
                "--format",
                "json",
                "--output",
                str(output_path),
            ]
        )
        == 0
    )
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    parent = cast(
        dict[str, object], cast(dict[str, object], payload["parents"])["Target#render"]
    )
    categories = cast(list[dict[str, object]], parent["categories"])
    assert categories[0]["name"] == "Application"


@covers("M9-003")
def test_clankerprof_caller_fallback_prefixes_are_generic_rule_config(
    tmp_path: Path,
) -> None:
    builder = PprofFixtureBuilder.create()
    target = builder.location(builder.function("Target#render", "/srv/app/target.py"))
    app_caller = builder.location(
        builder.function("App::Renderer#render", "/srv/app/renderer.py")
    )
    delegated_leaf = builder.location(
        builder.function("Delegator.forward", "/opt/runtime/stdlib/delegator.py")
    )
    builder.sample((delegated_leaf, app_caller, target), 9_000_000)
    profile = decode_profile_bytes(builder.encode())
    config = {"Target#render": {"Application": "path:/srv/app/**"}}

    def load_rules(field_name: str) -> RuntimeRuleSet:
        path = tmp_path / f"{field_name}.yml"
        path.write_text(
            f"""
name: demo-runtime
stdlib_path_markers:
  - /opt/runtime/stdlib/
{field_name}:
  - Delegator.
""",
            encoding="utf-8",
        )
        return load_runtime_rules_file(path)

    generic_rules = load_rules("caller_fallback_name_prefixes")
    alias_rules = load_rules("legacy_caller_fallback_name_prefixes")
    assert generic_rules.caller_fallback_name_prefixes == ("Delegator.",)
    assert alias_rules.caller_fallback_name_prefixes == ("Delegator.",)

    for rules in (generic_rules, alias_rules):
        categories = analyze_targets(
            profile,
            config,
            TargetAnalysisOptions(
                runtime_rules=rules,
                enhanced_runtime_categorization=False,
                caller_fallback_when_uncategorized=True,
            ),
        )["Target#render"]
        assert categories["Application"].cpu_time == 9_000_000


@covers("M9-006")
def test_clankerprof_operator_skill_documents_portable_workflow() -> None:
    root = Path(__file__).resolve().parents[1]
    skill_dir = root / "skills" / "clankerprof-operator"
    skill = skill_dir / "SKILL.md"
    agent = skill_dir / "agents" / "openai.yaml"

    assert skill.exists()
    assert agent.exists()
    rendered = skill.read_text(encoding="utf-8")
    for phrase in [
        "docs/CLANKERPROF_SPEC.md",
        "clankerprof.sample_facts.v2",
        "clankerprof.sample_facts.v1",
        "runtime-rules.yml",
        "caller_fallback_name_prefixes",
        "check_real_profile_parity.py",
        "Cross-Language Port Checklist",
    ]:
        assert phrase in rendered

    def term(*codes: int) -> str:
        return "".join(chr(code) for code in codes)

    for forbidden in [
        term(112, 112, 114, 111, 102, 45, 114, 101, 97, 100, 101, 114),
        term(80, 104, 97, 115, 101, 114),
        term(83, 104, 111, 112, 105, 102, 121),
        term(83, 116, 111, 114, 101, 102, 114, 111, 110, 116),
        term(76, 105, 113, 117, 105, 100),
    ]:
        assert forbidden not in rendered


@covers("M9-003")
def test_clankerprof_can_emit_legacy_target_csv_artifact_pair(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    profile_path = tmp_path / "profile.pb"
    config_path = tmp_path / "target-config.json"
    attributables_path = tmp_path / "attributables.json"
    profile_path.write_bytes(_ruby_profile_bytes())
    config_path.write_text(
        json.dumps({"Target#render": {"Application": r"[/\\]app[/\\]"}}),
        encoding="utf-8",
    )
    attributables_path.write_text(
        json.dumps({"request_count": {"Target#render": 10_000}}),
        encoding="utf-8",
    )

    assert (
        clankerprof_main(
            [
                "targets",
                "--profile",
                str(profile_path),
                "--config",
                str(config_path),
                "--runtime",
                "ruby",
                "--fold-ruby-internals",
                "--track-semantic-callers",
                "--semantic-callers-csv",
                "semantic-callers.csv",
                "--format",
                "csv",
                "--cpu-attributables",
                str(attributables_path),
                "--output",
                "slices.csv",
                "--legacy-target-csv-layout",
            ]
        )
        == 0
    )

    simplified_path = tmp_path / "output" / "slices.csv"
    verbose_path = tmp_path / "output" / "verbose" / "slices.csv"
    assert simplified_path.exists()
    assert verbose_path.exists()
    simplified = simplified_path.read_text(encoding="utf-8")
    verbose = verbose_path.read_text(encoding="utf-8")
    assert simplified.startswith("Parent Function,Category,CPU %,request_count")
    assert "Top 3 Callsites,Top Leaf Functions" in simplified.splitlines()[0]
    assert verbose.startswith("Parent Function,Category,CPU Time (ns),CPU Time,%")
    assert "Top Caller\u2192Leaf Pair" in verbose.splitlines()[0]
    assert " \u2192 " in verbose
    semantic = (tmp_path / "semantic-callers.csv").read_text(encoding="utf-8")
    assert "gems/statsd-instrument/lib/statsd/instrument/aggregator.rb" in semantic

    assert (
        clankerprof_main(
            [
                "targets",
                "--profile",
                str(profile_path),
                "--config",
                str(config_path),
                "--runtime",
                "ruby",
                "--format",
                "csv",
                "--output",
                "generic-layout.csv",
                "--target-csv-layout",
                "compat",
            ]
        )
        == 0
    )
    assert (tmp_path / "output" / "generic-layout.csv").exists()


@covers("M9-004")
def test_clankerprof_slice_analysis_supports_filters_collapse_attributes_and_compare() -> (
    None
):
    profile = decode_profile_bytes(_target_profile_bytes())
    result = analyze_slices(
        profile,
        SliceAnalysisOptions(
            slices=(
                SliceDefinition("app", ("app/**",)),
                SliceDefinition("default", (), is_default=True),
            ),
            collapse=("library:*",),
            attributes=(
                AttributionRule(
                    "name",
                    "TemplateEngine::Native",
                    "native-template",
                ),
            ),
            filters=("<name:Target#render",),
            no_collapse_native=True,
        ),
    )
    payload = render_slice_json(result)
    slices = {
        item["name"]: item for item in cast(list[dict[str, object]], payload["slices"])
    }

    assert slices["app"]["time_ns"] == 1_000_000
    assert slices["native-template"]["time_ns"] == 3_000_000
    assert slices["default"]["time_ns"] == 4_000_000

    collapsed = analyze_slices(
        profile,
        SliceAnalysisOptions(
            slices=(
                SliceDefinition("app", ("app/**",)),
                SliceDefinition("default", (), is_default=True),
            ),
            collapse=("library:*",),
            filters=("<name:Target#render",),
        ),
    )
    collapsed_payload = render_slice_json(collapsed)
    collapsed_slices = {
        item["name"]: item
        for item in cast(list[dict[str, object]], collapsed_payload["slices"])
    }
    assert collapsed_slices["app"]["time_ns"] == 4_000_000

    before = payload
    after = json.loads(json.dumps(payload))
    after_slices = cast(list[dict[str, object]], after["slices"])
    for item in after_slices:
        if item["name"] == "app":
            # Regress on both axes: the dual-axis gate requires the absolute
            # time to increase alongside the share.
            item["pct"] = 30.0
            item["time_ns"] = 3_000_000
    compared = compare_slice_json(
        before,
        cast(dict[str, object], after),
        CompareOptions(
            threshold_abs=2.0, threshold_rel=15.0, focus_slices=frozenset({"app"})
        ),
    )
    assert compared["has_regression"] is True
    assert cast(list[dict[str, object]], compared["slices"])[0]["name"] == "app"


@covers("M9-005", "M9-007")
def test_clankerprof_compare_supports_boundary_outputs() -> None:
    before = render_boundary_json(
        analyze_boundaries(
            decode_profile_bytes(_boundary_decomposition_profile_bytes()),
            _generic_boundary_options(),
        )
    )
    after = json.loads(json.dumps(before))
    after_boundary = cast(list[dict[str, object]], after["boundaries"])[0]
    after_buckets = cast(list[dict[str, object]], after_boundary["buckets"])
    for bucket in after_buckets:
        if bucket["name"] == "Mechanics":
            # Regress on both axes: the dual-axis gate requires the absolute
            # time to increase alongside the share.
            bucket["pct"] = 90.0
            bucket["time_ns"] = cast(int, bucket["time_ns"]) * 10

    compared = compare_boundary_json(
        cast(dict[str, Any], before),
        cast(dict[str, Any], after),
        CompareOptions(threshold_abs=2.0, threshold_rel=15.0),
    )
    assert compared["has_regression"] is True
    rows = cast(list[dict[str, object]], compared["rows"])
    assert rows[0]["kind"] == "bucket"
    assert rows[0]["boundary"] == "Request render"
    assert rows[0]["name"] == "Mechanics"


def _write_core_csv(tmp_path: Path) -> Path:
    path = tmp_path / "ruby_core_classes.csv"
    path.write_text("\n".join(sorted(_ruby_core_classes())) + "\n", encoding="utf-8")
    return path


@covers("M9-004")
def test_clankerprof_slice_filters_apply_to_bottom_frame_after_native_collapse() -> (
    None
):
    profile = decode_profile_bytes(_slice_semantics_profile_bytes())
    result = analyze_slices(
        profile,
        SliceAnalysisOptions(
            filters=("name:ComponentRenderer#render",),
            slices=(SliceDefinition("components", ("app/components/**",)),),
        ),
    )
    assert result.matching_time_ns == 10_000_000
    payload = render_slice_json(result)
    slices = cast(list[dict[str, object]], payload["slices"])
    assert slices[0]["name"] == "components"
    assert slices[0]["time_ns"] == 10_000_000


@covers("M9-004")
def test_clankerprof_slice_paths_support_legacy_regex_and_simplified_patterns() -> None:
    for raw_pattern in (
        "app/components/**",
        "path:app/components/**",
        r"regex:[/\\]app[/\\]components[/\\]",
        "library:*",
        "gem:*",
    ):
        if raw_pattern in {"gem:*", "library:*"}:
            profile = decode_profile_bytes(_slice_semantics_profile_bytes())
            filters = ("name:Instrumentation#wrap",)
            expected_time_ns = 20_000_000
        else:
            profile = decode_profile_bytes(_slice_semantics_profile_bytes())
            filters = ("name:ComponentRenderer#render",)
            expected_time_ns = 10_000_000
        result = analyze_slices(
            profile,
            SliceAnalysisOptions(
                runtime_rules=(
                    ruby_rules(_ruby_core_classes())
                    if raw_pattern == "library:*"
                    else load_runtime_rules("generic")
                ),
                filters=filters,
                slices=(SliceDefinition("components", (raw_pattern,)),),
            ),
        )
        payload = render_slice_json(result)
        slices = cast(list[dict[str, object]], payload["slices"])
        assert slices[0]["name"] == "components"
        assert slices[0]["time_ns"] == expected_time_ns


@covers("M9-003", "M9-004")
def test_clankerprof_slice_native_collapse_uses_runtime_rules() -> None:
    profile = decode_profile_bytes(_rule_driven_native_path_profile_bytes())

    generic = analyze_slices(
        profile,
        SliceAnalysisOptions(
            filters=("<name:RequestHandler#render_response",),
            slices=(
                SliceDefinition("runtime", ("path:opt/runtime/ruby/4.0.0/**",)),
                SliceDefinition("components", ("app/components/**",)),
            ),
        ),
    )
    generic_payload = render_slice_json(generic)
    generic_slices = cast(list[dict[str, object]], generic_payload["slices"])
    assert generic_slices[0]["name"] == "runtime"

    ruby = analyze_slices(
        profile,
        SliceAnalysisOptions(
            runtime_rules=ruby_rules(_ruby_core_classes()),
            filters=("<name:RequestHandler#render_response",),
            slices=(
                SliceDefinition("runtime", ("path:opt/runtime/ruby/4.0.0/**",)),
                SliceDefinition("components", ("app/components/**",)),
            ),
        ),
    )
    ruby_payload = render_slice_json(ruby)
    ruby_slices = cast(list[dict[str, object]], ruby_payload["slices"])
    assert ruby_slices[0]["name"] == "components"
    assert ruby_slices[0]["time_ns"] == 15_000_000
    assert is_runtime_stdlib_path(
        "/usr/local/lib/ruby/3.2.0/forwardable.rb",
        ruby_rules(_ruby_core_classes()),
    )


@covers("M9-004")
def test_clankerprof_slice_descendant_filters_use_or_semantics() -> None:
    profile = decode_profile_bytes(_request_rendering_profile_bytes())

    descendant_result = analyze_slices(
        profile,
        SliceAnalysisOptions(
            filters=(
                "<name:RequestHandler#render_response",
                "<name:BackgroundJob#perform",
            ),
        ),
    )
    assert descendant_result.matching_time_ns == 160_000_000

    mixed_result = analyze_slices(
        profile,
        SliceAnalysisOptions(
            filters=(
                "path:app/components/product_card.rb",
                "<name:RequestHandler#render_response",
                "<name:BackgroundJob#perform",
            ),
        ),
    )
    assert mixed_result.matching_time_ns == 60_000_000

    inverted_descendant_result = analyze_slices(
        profile,
        SliceAnalysisOptions(
            filters=(
                "<!name:DoesNotExist",
                "path:app/jobs/background_job.rb",
            ),
        ),
    )
    assert inverted_descendant_result.matching_time_ns == 60_000_000

    # Negation binds to descendant EXISTENCE: a stack that contains the
    # forbidden frame is excluded even though its other frames don't match
    # (any(not m) would let it pass whenever any unrelated frame exists).
    forbidden_present_result = analyze_slices(
        profile,
        SliceAnalysisOptions(filters=("<!name:RequestHandler#render_response",)),
    )
    request_stack_result = analyze_slices(
        profile,
        SliceAnalysisOptions(filters=("<name:RequestHandler#render_response",)),
    )
    assert request_stack_result.matching_time_ns > 0
    assert (
        forbidden_present_result.matching_time_ns
        == request_stack_result.total_time_ns - request_stack_result.matching_time_ns
    )


@covers("M9-004")
def test_clankerprof_slice_filter_prefixes_can_repeat_in_any_order() -> None:
    profile = decode_profile_bytes(_request_rendering_profile_bytes())

    repeated_prefix_result = analyze_slices(
        profile,
        SliceAnalysisOptions(
            filters=(
                "!<!<name:DoesNotExist",
                "path:app/jobs/background_job.rb",
            ),
        ),
    )
    assert repeated_prefix_result.matching_time_ns == 60_000_000


@covers("M9-004")
def test_clankerprof_slice_filter_honors_descendant_attribute_slice_matches() -> None:
    profile = decode_profile_bytes(_descendant_attribute_profile_bytes())
    result = analyze_slices(
        profile,
        SliceAnalysisOptions(
            filters=("slice:instrumentation",),
            slices=(
                SliceDefinition("components", ("app/components/**",)),
                SliceDefinition("instrumentation", ()),
            ),
            attributes=(
                AttributionRule(
                    "name",
                    "TelemetryWrapper#call",
                    "instrumentation",
                    descendant=True,
                ),
            ),
        ),
    )
    payload = render_slice_json(result)
    assert result.matching_time_ns == 70_000_000
    assert (
        cast(list[dict[str, object]], payload["slices"])[0]["name"] == "instrumentation"
    )


@covers("M9-004")
def test_clankerprof_slice_collapse_does_not_use_descendant_attribute_rescue() -> None:
    profile = decode_profile_bytes(_descendant_attribute_profile_bytes())
    options = SliceAnalysisOptions(
        filters=("slice:instrumentation",),
        collapse=("slice:instrumentation",),
        slices=(
            SliceDefinition("components", ("app/components/**",)),
            SliceDefinition("instrumentation", ()),
        ),
        attributes=(
            AttributionRule(
                "name",
                "TelemetryWrapper#call",
                "instrumentation",
                descendant=True,
            ),
        ),
    )
    result = analyze_slices(profile, options)
    payload = render_slice_json(result, options)

    assert result.matching_time_ns == 70_000_000
    slices = cast(list[dict[str, object]], payload["slices"])
    assert slices[0]["name"] == "instrumentation"
    frames = cast(list[dict[str, object]], slices[0]["frames"])
    assert frames[0]["function"] == "CacheClient#get"


@covers("M9-004")
def test_clankerprof_slice_outputs_gc_uncollapsible_and_unattributed_libraries() -> (
    None
):
    profile = decode_profile_bytes(_slice_semantics_profile_bytes())
    result = analyze_slices(
        profile,
        SliceAnalysisOptions(
            runtime_rules=ruby_rules(_ruby_core_classes()),
            collapse=("library:*",),
            slices=(SliceDefinition("default", (), is_default=True),),
            unattributed_libraries=1,
        ),
    )
    payload = render_slice_json(
        result,
        SliceAnalysisOptions(
            runtime_rules=ruby_rules(_ruby_core_classes()),
            collapse=("library:*",),
            slices=(SliceDefinition("default", (), is_default=True),),
            unattributed_libraries=1,
        ),
    )

    assert cast(dict[str, object], payload["gc"])["time_ns"] == 30_000_000
    uncollapsible = cast(dict[str, object], payload["uncollapsible"])
    assert uncollapsible["name"] == "(uncollapsible)"
    assert uncollapsible["time_ns"] == 20_000_000
    default_slice = cast(list[dict[str, object]], payload["slices"])[0]
    libraries = cast(list[dict[str, object]], default_slice["unattributed_libraries"])
    assert libraries[0]["name"] == "statsd-instrument"
    gems = cast(list[dict[str, object]], default_slice["unattributed_gems"])
    assert gems[0]["name"] == "statsd-instrument"


@covers("M9-004")
def test_clankerprof_uncollapsible_reports_root_eligible_frame() -> None:
    profile = decode_profile_bytes(_uncollapsible_profile_bytes())
    options = SliceAnalysisOptions(
        collapse=("name:Collapsed", "name:Root#call"),
        top=3,
    )
    result = analyze_slices(profile, options)
    payload = render_slice_json(result, options)

    uncollapsible = cast(dict[str, object], payload["uncollapsible"])
    frames = cast(list[dict[str, object]], uncollapsible["frames"])
    assert frames[0]["function"] == "Root#call"
    assert frames[0]["time_ns"] == 40_000_000


@covers("M9-004")
def test_clankerprof_slice_cli_supports_config_and_output_limits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    profile_path = tmp_path / "request-rendering.pb"
    slices_path = tmp_path / "slices.yml"
    config_path = tmp_path / "clankerprof-slices.yml"
    profile_path.write_bytes(_request_rendering_profile_bytes())
    slices_path.write_text(
        """
slices:
  - name: request-core
    paths:
      - app/http/**
      - app/view_models/**
  - name: rendering
    paths:
      - app/components/**
    metadata:
      owner: rendering-platform
      docs:
        - https://example.invalid/rendering
    contacts:
      - "#rendering-performance"
  - name: rendering-native
  - name: default
    default: true
""".strip(),
        encoding="utf-8",
    )
    config_path.write_text(
        f"""
slices: {slices_path}
filters:
  - <name:RequestHandler#render_response
collapse:
  - library:*
attribute:
  - name:TemplateEngine::Native,to:rendering-native
by_slice: 2
top: 1
show_paths: true
no_collapse_native: true
""".strip(),
        encoding="utf-8",
    )

    assert (
        clankerprof_main(
            [
                "slices",
                "--profile",
                str(profile_path),
                "--config",
                str(config_path),
            ]
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out)
    slices = cast(list[dict[str, object]], payload["slices"])
    assert [item["name"] for item in slices] == ["rendering", "rendering-native"]
    assert slices[0]["time_ns"] == 50_000_000
    assert slices[0]["metadata"] == {
        "contacts": ["#rendering-performance"],
        "docs": ["https://example.invalid/rendering"],
        "owner": "rendering-platform",
    }
    assert slices[1]["time_ns"] == 40_000_000
    assert len(cast(list[dict[str, object]], slices[0]["frames"])) == 1


@covers("M9-004")
def test_clankerprof_slice_cli_validates_attribute_contract(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    profile_path = tmp_path / "profile.pb"
    slices_path = tmp_path / "slices.yml"
    profile_path.write_bytes(_request_rendering_profile_bytes())
    slices_path.write_text(
        """
slices:
  - name: default
    default: true
""".strip(),
        encoding="utf-8",
    )

    for raw_attribute, expected in [
        ("!library:cache-client,to:default", "do not support '!'"),
        ("slice:default,to:default", "do not support slice: filters"),
    ]:
        assert (
            clankerprof_main(
                [
                    "slices",
                    "--profile",
                    str(profile_path),
                    "--slices",
                    str(slices_path),
                    "--attribute",
                    raw_attribute,
                ]
            )
            == 2
        )
        assert expected in capsys.readouterr().err

    assert (
        clankerprof_main(
            [
                "slices",
                "--profile",
                str(profile_path),
                "--slices",
                str(slices_path),
                "--attribute",
                "library:cache-client,to:default",
                "--attribute",
                "<library:cache-client,to:default",
            ]
        )
        == 2
    )
    assert "Duplicate attribute rule filter" in capsys.readouterr().err

    assert (
        clankerprof_main(
            [
                "slices",
                "--profile",
                str(profile_path),
                "--slices",
                str(slices_path),
                "--attribute",
                "library:cache-client,to:virtual-cache",
                "--filter",
                "<name:RequestHandler#render_response",
            ]
        )
        == 2
    )
    assert "Unknown slice in --attribute: virtual-cache" in capsys.readouterr().err

    assert (
        clankerprof_main(
            [
                "slices",
                "--profile",
                str(profile_path),
                "--slices",
                str(slices_path),
                "--attribute",
                "library:cache-client,to:virtual-cache",
                "--allow-virtual-attribute-slices",
                "--filter",
                "<name:RequestHandler#render_response",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    slices = cast(list[dict[str, object]], payload["slices"])
    assert any(item["name"] == "virtual-cache" for item in slices)


@covers("M9-004")
def test_clankerprof_slice_cli_validates_filter_and_collapse_contract(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    profile_path = tmp_path / "profile.pb"
    slices_path = tmp_path / "slices.yml"
    profile_path.write_bytes(_request_rendering_profile_bytes())
    slices_path.write_text(
        """
slices:
  - name: default
    default: true
""".strip(),
        encoding="utf-8",
    )

    for flag, raw_filter, expected in [
        ("--filter", "category:unknown", "Unsupported filter key: category"),
        ("--filter", "name", "Filter must be '<key>:<value>'"),
        ("--collapse", "!name:Wrapper", "Collapse filters do not support prefixes"),
        ("--collapse", "<name:Wrapper", "Collapse filters do not support prefixes"),
    ]:
        assert (
            clankerprof_main(
                [
                    "slices",
                    "--profile",
                    str(profile_path),
                    "--slices",
                    str(slices_path),
                    flag,
                    raw_filter,
                ]
            )
            == 2
        )
        assert expected in capsys.readouterr().err


@covers("M9-004")
def test_clankerprof_slice_cli_rejects_duplicate_scalar_config_options(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    profile_path = tmp_path / "profile.pb"
    config_path = tmp_path / "clankerprof-slices.toml"
    profile_path.write_bytes(_request_rendering_profile_bytes())
    config_path.write_text(
        f'''
profile = "{profile_path}"
show_paths = true
no_collapse_native = false
unattributed_libraries = 1
'''.strip(),
        encoding="utf-8",
    )

    for flag, expected in [
        ("--show-paths", "show_paths specified both"),
        ("--no-collapse-native", "no_collapse_native specified both"),
        ("--unattributed-libraries", "unattributed_libraries specified both"),
    ]:
        args = ["slices", "--config", str(config_path), flag]
        if flag == "--unattributed-libraries":
            args.append("2")
        assert clankerprof_main(args) == 2
        assert expected in capsys.readouterr().err


@covers("M9-004")
def test_clankerprof_slice_cli_supports_toml_config_default_slices_and_optional_by_slice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(_request_rendering_profile_bytes())
    (tmp_path / "slices.yml").write_text(
        """
slices:
  - name: components
    paths:
      - app/components/**
  - name: default
    default: true
""".strip(),
        encoding="utf-8",
    )
    config_path = tmp_path / "clankerprof-slices.toml"
    config_path.write_text(
        f'''
profile = "{profile_path}"
filter = ["<name:RequestHandler#render_response"]
top = 1
unattributed_libraries = 1
'''.strip(),
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    assert (
        clankerprof_main(
            [
                "slices",
                "--config",
                str(config_path),
                "--by-slice",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    slices = cast(list[dict[str, object]], payload["slices"])
    assert [item["name"] for item in slices] == ["components", "default"]
    default_slice = next(item for item in slices if item["name"] == "default")
    libraries = cast(list[dict[str, object]], default_slice["unattributed_libraries"])
    assert len(libraries) == 1
    assert libraries[0]["name"] == "cache-client"


@covers("M9-005", "M9-006")
def test_clankerprof_cli_and_autoclanker_alias_generate_outputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    profile_path = tmp_path / "profile.pb.gz"
    facts_path = tmp_path / "profile-facts.json"
    alias_facts_path = tmp_path / "alias-profile-facts.json"
    config_path = tmp_path / "target_config.json"
    output_path = tmp_path / "targets.csv"
    profile_path.write_bytes(_target_profile_bytes(gzipped=True))
    facts_path.write_text(
        dumps_sample_facts(load_profile(str(profile_path)).to_sample_facts()),
        encoding="utf-8",
    )
    config_path.write_text(
        json.dumps(
            {"Target#render": {"App Templates": r"[/\\]app[/\\]templates[/\\]"}}
        ),
        encoding="utf-8",
    )

    assert (
        clankerprof_main(
            [
                "targets",
                "--profile",
                str(profile_path),
                "--config",
                str(config_path),
                "--format",
                "csv",
                "--output",
                str(output_path),
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert "App Templates" in output_path.read_text(encoding="utf-8")

    assert (
        autoclanker_main(
            [
                "pprof",
                "targets",
                "--profile",
                str(profile_path),
                "--config",
                str(config_path),
                "--format",
                "json",
            ]
        )
        == 0
    )
    alias_payload = json.loads(capsys.readouterr().out)
    assert alias_payload["tool"] == "clankerprof_targets"
    assert "Target#render" in alias_payload["parents"]

    assert (
        clankerprof_main(
            [
                "targets",
                "--facts",
                str(facts_path),
                "--config",
                str(config_path),
                "--format",
                "json",
            ]
        )
        == 0
    )
    facts_target_payload = json.loads(capsys.readouterr().out)
    assert facts_target_payload == alias_payload

    assert (
        clankerprof_main(
            [
                "facts",
                "--profile",
                str(profile_path),
            ]
        )
        == 0
    )
    facts_payload = json.loads(capsys.readouterr().out)
    assert facts_payload["tool"] == "clankerprof_facts"
    assert facts_payload["schema_version"] == SAMPLE_FACTS_SCHEMA_VERSION
    assert facts_payload["summary"]["sample_count"] == 3

    assert (
        autoclanker_main(
            [
                "pprof",
                "facts",
                "--profile",
                str(profile_path),
                "--output",
                str(alias_facts_path),
            ]
        )
        == 0
    )
    alias_facts_payload = json.loads(capsys.readouterr().out)
    assert alias_facts_payload["tool"] == "clankerprof_facts"
    alias_facts_file = json.loads(alias_facts_path.read_text(encoding="utf-8"))
    assert alias_facts_file["tool"] == "clankerprof_facts"
    assert alias_facts_file["schema_version"] == SAMPLE_FACTS_SCHEMA_VERSION
    assert "samples" in alias_facts_file


@covers("M9-004", "M9-005", "M9-006")
def test_clankerprof_cli_uses_sample_facts_for_slice_projection(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    profile_path = tmp_path / "profile.pb"
    facts_path = tmp_path / "profile-facts.json"
    slices_path = tmp_path / "slices.yml"
    config_path = tmp_path / "clankerprof-slices.yml"
    profile_path.write_bytes(_slice_semantics_profile_bytes())
    facts_path.write_text(
        dumps_sample_facts(load_profile(str(profile_path)).to_sample_facts()),
        encoding="utf-8",
    )
    slices_path.write_text(
        """
slices:
  - name: components
    paths:
      - app/components/**
  - name: default
    default: true
""".strip(),
        encoding="utf-8",
    )

    profile_args = [
        "slices",
        "--profile",
        str(profile_path),
        "--slices",
        str(slices_path),
        "--collapse",
        "library:*",
        "--unattributed-libraries",
        "1",
        "--runtime",
        "ruby",
    ]
    assert clankerprof_main(profile_args) == 0
    profile_payload = json.loads(capsys.readouterr().out)

    assert (
        autoclanker_main(
            [
                "pprof",
                "slices",
                "--facts",
                str(facts_path),
                "--slices",
                str(slices_path),
                "--collapse",
                "library:*",
                "--unattributed-libraries",
                "1",
                "--runtime",
                "ruby",
            ]
        )
        == 0
    )
    facts_payload = json.loads(capsys.readouterr().out)
    assert facts_payload == profile_payload

    config_path.write_text(
        f"""
facts: {facts_path}
slices: {slices_path}
collapse:
  - library:*
unattributed_libraries: 1
""".strip(),
        encoding="utf-8",
    )
    assert (
        clankerprof_main(["slices", "--config", str(config_path), "--runtime", "ruby"])
        == 0
    )
    config_payload = json.loads(capsys.readouterr().out)
    assert config_payload == profile_payload


@covers("M9-005")
def test_clankerprof_compare_exits_nonzero_for_regression_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Regresses on BOTH axes (share and absolute time) so the dual-axis gate
    # itself is exercised, not the share-only fallback.
    before: dict[str, Any] = {
        "tool": "clankerprof_slices",
        "summary": {"total_time_ns": 100, "matching_time_ns": 100},
        "slices": [{"name": "rendering", "pct": 10.0, "time_ns": 10, "frames": []}],
    }
    after: dict[str, Any] = {
        "tool": "clankerprof_slices",
        "summary": {"total_time_ns": 100, "matching_time_ns": 100},
        "slices": [{"name": "rendering", "pct": 15.0, "time_ns": 15, "frames": []}],
    }
    before_path = tmp_path / "before.json"
    after_path = tmp_path / "after.json"
    before_path.write_text(json.dumps(before), encoding="utf-8")
    after_path.write_text(json.dumps(after), encoding="utf-8")

    assert (
        clankerprof_main(
            [
                "compare",
                "--before",
                str(before_path),
                "--after",
                str(after_path),
                "--threshold-abs",
                "2",
                "--threshold-rel",
                "15",
                "--focus-slices",
                "rendering",
            ]
        )
        == 5
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["has_regression"] is True
    assert payload["schema_version"] == "clankerprof.compare.v2"
    assert payload["slices"][0]["gate_basis"] == "share_and_time"


@covers("M9-005")
def test_clankerprof_loads_real_profile_file_from_disk(tmp_path: Path) -> None:
    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(_target_profile_bytes())
    profile = load_profile(str(profile_path))
    assert len(profile.functions) == 5


@covers("M9-006")
def test_clankerprof_real_profile_parity_helper_requires_opt_in(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from clankerprof.parity import main as parity_main

    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(_target_profile_bytes())
    monkeypatch.delenv("CLANKERPROF_REAL_PROFILE_PARITY", raising=False)

    assert parity_main(["--profile", str(profile_path)]) == 2
    error_payload = json.loads(capsys.readouterr().err)
    assert "CLANKERPROF_REAL_PROFILE_PARITY" in error_payload["error"]


def test_clankerprof_cargo_timeout_knob_rejects_non_finite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The `cargo run` timeout knob is a bounded-subprocess-timeout site
    (M11 invariant 1): a non-finite value parses as a float but would silently
    disable the bound — a NaN or infinite deadline never fires — so `inf`,
    `-inf`, `+inf`, `Infinity`, and `nan` must all fall back to the default,
    exactly like the shared autoclanker timeout helper. clankerprof cannot
    import that helper (one-way dependency direction), so this mirrors the
    sanctioned math.isfinite guard inline; enforce it here for this site."""
    from clankerprof.parity import (
        CARGO_TIMEOUT_ENV,
        DEFAULT_CARGO_TIMEOUT_SEC,
        _cargo_timeout_sec,  # pyright: ignore[reportPrivateUsage]
    )

    monkeypatch.delenv(CARGO_TIMEOUT_ENV, raising=False)
    assert _cargo_timeout_sec() == DEFAULT_CARGO_TIMEOUT_SEC

    for rejected in (
        "nan",
        "inf",
        "-inf",
        "+inf",
        "Infinity",
        "not_a_number",
        "0",
        "-5",
    ):
        monkeypatch.setenv(CARGO_TIMEOUT_ENV, rejected)
        assert _cargo_timeout_sec() == DEFAULT_CARGO_TIMEOUT_SEC, rejected

    monkeypatch.setenv(CARGO_TIMEOUT_ENV, "42.5")
    assert _cargo_timeout_sec() == 42.5


@covers("M9-006")
def test_clankerprof_real_profile_parity_helper_covers_legacy_target_artifacts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from clankerprof.parity import main as parity_main

    profile_path = tmp_path / "profile.pb"
    config_path = tmp_path / "target-config.json"
    attributables_path = tmp_path / "attributables.json"
    expected_simple_path = tmp_path / "expected-simple.csv"
    expected_verbose_path = tmp_path / "expected-verbose.csv"
    expected_semantic_path = tmp_path / "expected-semantic.csv"
    profile_path.write_bytes(_ruby_profile_bytes())
    config_path.write_text(
        json.dumps({"Target#render": {"Application": r"[/\\]app[/\\]"}}),
        encoding="utf-8",
    )
    attributables_path.write_text(
        json.dumps({"request_count": {"Target#render": 10_000}}),
        encoding="utf-8",
    )
    runtime_rules = ruby_rules(_ruby_core_classes())
    results = analyze_targets(
        decode_profile_bytes(_ruby_profile_bytes()),
        {"Target#render": {"Application": r"[/\\]app[/\\]"}},
        TargetAnalysisOptions(
            runtime_rules=runtime_rules,
            fold_runtime_internals=True,
            track_semantic_callers=True,
            attributables={"request_count": {"Target#render": 10_000}},
        ),
    )
    expected_simple_path.write_text(
        render_target_csv(
            results,
            attributables={"request_count": {"Target#render": 10_000}},
            simplified=True,
            legacy_layout=True,
        ),
        encoding="utf-8",
    )
    expected_verbose_path.write_text(
        render_target_csv(
            results,
            attributables={"request_count": {"Target#render": 10_000}},
            legacy_layout=True,
        ),
        encoding="utf-8",
    )
    expected_semantic_path.write_text(
        render_semantic_callers_csv(
            results,
            runtime_rules=runtime_rules,
            dependency_prefix="gems",
            legacy_layout=True,
        ),
        encoding="utf-8",
    )

    assert (
        parity_main(
            [
                "--allow-local-inputs",
                "--profile",
                str(profile_path),
                "--target-config",
                str(config_path),
                "--runtime",
                "ruby",
                "--core-classes",
                str(_write_core_csv(tmp_path)),
                "--fold-runtime-internals",
                "--track-semantic-callers",
                "--attributables",
                str(attributables_path),
                "--legacy-target-csv-layout",
                "--expected-target-csv",
                str(expected_simple_path),
                "--expected-verbose-target-csv",
                str(expected_verbose_path),
                "--expected-semantic-callers-csv",
                str(expected_semantic_path),
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"checked": ["targets"], "ok": True}


@covers("M9-006", "M9-007")
def test_clankerprof_real_profile_parity_helper_covers_boundary_outputs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from clankerprof.parity import main as parity_main

    profile_path = tmp_path / "profile.pb"
    config_path = tmp_path / "boundaries.toml"
    expected_path = tmp_path / "expected-boundaries.json"
    profile_path.write_bytes(_boundary_decomposition_profile_bytes())
    config_path.write_text(
        """
[category]
"View Models" = "path:app/view_models/**"
"Components" = "path:app/components/**"
"Cache Client" = "library:cache-client"
"Serialization" = "name:JSON.generate"

[domain]
"Component rendering" = "category:Components"
"View models" = "category:View Models"
"Rendering fallback" = { patterns = ["path:app/rendering/**"], fallback = true }

[[boundary]]
label = "Request render"
function = "RequestHandler#render_response"

[boundary.attributables]
p90_ms = 200.0

[boundary.bucket]
"Application code" = ["View Models", "Components"]
"Mechanics" = ["Cache Client", "Serialization"]
""".strip(),
        encoding="utf-8",
    )
    expected = render_boundary_json(
        analyze_boundaries(
            decode_profile_bytes(_boundary_decomposition_profile_bytes()),
            BoundaryAnalysisOptions(
                categories=(
                    BoundaryCategoryDefinition(
                        "View Models",
                        parse_frame_predicates(("path:app/view_models/**",)),
                    ),
                    BoundaryCategoryDefinition(
                        "Components",
                        parse_frame_predicates(("path:app/components/**",)),
                    ),
                    BoundaryCategoryDefinition(
                        "Cache Client",
                        parse_frame_predicates(("library:cache-client",)),
                    ),
                    BoundaryCategoryDefinition(
                        "Serialization",
                        parse_frame_predicates(("name:JSON.generate",)),
                    ),
                ),
                domains=(
                    BoundaryDomainDefinition(
                        "Component rendering",
                        parse_frame_predicates(("category:Components",)),
                    ),
                    BoundaryDomainDefinition(
                        "View models",
                        parse_frame_predicates(("category:View Models",)),
                    ),
                    BoundaryDomainDefinition(
                        "Rendering fallback",
                        parse_frame_predicates(("path:app/rendering/**",)),
                        fallback=True,
                    ),
                ),
                boundaries=(
                    BoundaryDefinition(
                        name="Request render",
                        predicates=parse_frame_predicates(
                            ("name_eq:RequestHandler#render_response",),
                            default_key="name_eq",
                        ),
                        buckets={
                            "Application code": ("View Models", "Components"),
                            "Mechanics": ("Cache Client", "Serialization"),
                        },
                        attributables={"p90_ms": 200.0},
                    ),
                ),
            ),
        )
    )
    expected_path.write_text(
        json.dumps(expected, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    assert (
        parity_main(
            [
                "--allow-local-inputs",
                "--profile",
                str(profile_path),
                "--boundary-config",
                str(config_path),
                "--expected-boundary-json",
                str(expected_path),
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"checked": ["boundaries"], "ok": True}

    assert (
        parity_main(
            [
                "--allow-local-inputs",
                "--profile",
                str(profile_path),
                "--scope-config",
                str(config_path),
                "--expected-boundary-json",
                str(expected_path),
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"checked": ["boundaries"], "ok": True}


def test_clankerprof_unicode_names_flow_through_decode_facts_and_projections() -> None:
    builder = PprofFixtureBuilder.create()
    target = builder.location(
        builder.function("Обработчик#render", "/srv/приложение/handler.py")
    )
    leaf = builder.location(builder.function("渲染器#draw", "/srv/приложение/绘制.py"))
    builder.sample((leaf, target), 7_000_000)

    profile = decode_profile_bytes(builder.encode())
    facts = profile.to_sample_facts()
    assert facts.samples[0].stack[0].name == "渲染器#draw"

    round_tripped = loads_sample_facts(dumps_sample_facts(facts))
    assert round_tripped == facts

    config = {"Обработчик#render": {"App": "path:srv/приложение"}}
    categories = analyze_target_facts(facts, config)["Обработчик#render"]
    assert sum(stats.cpu_time for stats in categories.values()) == 7_000_000

    options = SliceAnalysisOptions(
        slices=(
            SliceDefinition("приложение", ("srv/приложение/**",)),
            SliceDefinition("default", is_default=True),
        ),
    )
    result = analyze_slice_facts(facts, options)
    assert result.matching_time_ns == 7_000_000
    assert result.slices[0].name == "приложение"


def test_clankerprof_deep_stacks_decode_and_project() -> None:
    builder = PprofFixtureBuilder.create()
    locations = tuple(
        builder.location(
            builder.function(f"Layer{depth:03d}#call", f"/srv/app/layer_{depth}.py")
        )
        for depth in range(120)
    )
    builder.sample(locations, 5_000_000)

    profile = decode_profile_bytes(builder.encode())
    facts = profile.to_sample_facts()
    assert len(facts.samples[0].stack) == 120
    assert loads_sample_facts(dumps_sample_facts(facts)) == facts

    root_parent = "Layer119#call"
    categories = analyze_target_facts(facts, {root_parent: {"App": "path:srv/app"}})[
        root_parent
    ]
    assert sum(stats.cpu_time for stats in categories.values()) == 5_000_000


def test_clankerprof_combined_inline_and_folded_location() -> None:
    builder = PprofFixtureBuilder.create()
    leaf_fn = builder.function("InlineLeaf#work", "/srv/app/inline_leaf.py")
    parent_fn = builder.function("InlineParent#call", "/srv/app/inline_parent.py")
    root = builder.location(builder.function("Root#main", "/srv/app/root.py"))
    combined = builder.inline_location((leaf_fn, parent_fn), folded=True)
    builder.sample((combined, root), 3_000_000)

    profile = decode_profile_bytes(builder.encode())
    stack = profile.to_sample_facts().samples[0].stack
    assert [frame.name for frame in stack] == [
        "InlineLeaf#work",
        "InlineParent#call",
        "Root#main",
    ]
    assert stack[0].location_is_folded and stack[1].location_is_folded
    assert not stack[2].location_is_folded
    assert stack[0].location_id == stack[1].location_id

    round_tripped = loads_sample_facts(dumps_sample_facts(profile.to_sample_facts()))
    assert round_tripped == profile.to_sample_facts()


def _random_profile_bytes(seed: int) -> bytes:
    import random as random_module

    rng = random_module.Random(seed)
    multi_value = seed % 2 == 0
    builder = (
        PprofFixtureBuilder.create(
            sample_types=(("samples", "count"), ("cpu", "nanoseconds")),
        )
        if multi_value
        else PprofFixtureBuilder.create()
    )
    locations = [
        builder.location(
            builder.function(
                f"Fn{index:02d}#call_{seed}",
                f"/srv/app/pkg{index % 5}/mod{index}.py",
            )
        )
        for index in range(30)
    ]
    for _ in range(rng.randint(20, 60)):
        depth = rng.randint(1, 12)
        stack = tuple(rng.choice(locations) for _ in range(depth))
        if rng.random() < 0.1:
            stack = (999,)  # unknown location -> empty decoded stack
        primary = rng.randint(1, 40) * 1_000_000
        builder.sample(
            stack,
            (rng.randint(1, 9), primary) if multi_value else primary,
        )
    return builder.encode(packed_samples=seed % 3 == 0)


def test_clankerprof_slice_totals_reconcile_across_random_profiles() -> None:
    for seed in range(6):
        facts = decode_profile_bytes(_random_profile_bytes(seed)).to_sample_facts()
        options = SliceAnalysisOptions(
            slices=(
                SliceDefinition("pkg0", ("srv/app/pkg0/**",)),
                SliceDefinition("pkg1", ("srv/app/pkg1/**",)),
                SliceDefinition("default", is_default=True),
            ),
        )
        result = analyze_slice_facts(facts, options)
        assert result.total_time_ns == facts.total_primary_value, seed
        empty_value = sum(fact.primary_value for fact in facts.samples if fact.is_empty)
        assert result.matching_time_ns == result.total_time_ns - empty_value, seed
        assert sum(item.time_ns for item in result.slices) == result.matching_time_ns, (
            seed
        )


def test_clankerprof_target_category_sums_reconcile_across_random_profiles() -> None:
    for seed in range(6):
        facts = decode_profile_bytes(_random_profile_bytes(seed)).to_sample_facts()
        parents = {f"Fn{index:02d}#call_{seed}" for index in (0, 7, 19)}
        config = {parent: {"App": "path:srv/app"} for parent in parents}
        rendered = render_target_json(analyze_target_facts(facts, config))
        for parent, payload in cast(
            dict[str, dict[str, Any]], rendered["parents"]
        ).items():
            assert parent in parents
            categories = cast(list[dict[str, Any]], payload["categories"])
            assert (
                sum(cast(int, item["time_ns"]) for item in categories)
                == payload["total_time_ns"]
            ), (seed, parent)
            assert cast(int, payload["total_time_ns"]) <= facts.total_primary_value, (
                seed,
                parent,
            )


def test_clankerprof_facts_round_trip_identity_across_random_profiles() -> None:
    for seed in range(6):
        facts = decode_profile_bytes(_random_profile_bytes(seed)).to_sample_facts()
        assert loads_sample_facts(dumps_sample_facts(facts)) == facts, seed


def _valid_facts_export() -> dict[str, Any]:
    return cast(
        dict[str, Any],
        json.loads(
            dumps_sample_facts(
                decode_profile_bytes(_multi_value_profile_bytes()).to_sample_facts()
            )
        ),
    )


_INVALID_V2_CASES: list[tuple[Callable[[dict[str, Any]], object], str]] = [
    (lambda p: p.__setitem__("profile", None), "must contain a profile object"),
    (
        lambda p: p["profile"].__setitem__("value_types", {}),
        "value_types must be an array",
    ),
    (
        lambda p: p["profile"].__setitem__("value_types", ["cpu"]),
        "value type must be an object",
    ),
    (
        lambda p: p["profile"].__setitem__("period_type", "cpu"),
        "value type must be an object",
    ),
    (
        lambda p: p["profile"].__setitem__("primary_value_index", True),
        "primary_value_index must be an integer",
    ),
    (
        lambda p: p["profile"].__setitem__("primary_value_index", -1),
        "primary_value_index must be non-negative",
    ),
    (lambda p: p.__setitem__("strings", None), "must contain a strings array"),
    (
        lambda p: p["strings"].__setitem__(0, 42),
        "strings entries must be strings",
    ),
    (lambda p: p.__setitem__("frames", {}), "must contain a frames array"),
    (
        lambda p: p["frames"].__setitem__(0, p["frames"][0][:5] + ["extra", 1]),
        "six-element array",
    ),
    (
        lambda p: p["frames"][0].__setitem__(0, "loc"),
        "location_id must be an unsigned 64-bit integer",
    ),
    (
        lambda p: p["frames"][0].__setitem__(4, True),
        "line must be an integer",
    ),
    (
        lambda p: p["frames"][0].__setitem__(5, "yes"),
        "folded flag must be a boolean",
    ),
    (
        lambda p: p["frames"][0].__setitem__(2, 10_000),
        "string index 10000 is out of range",
    ),
    (lambda p: p.__setitem__("samples", {}), "must contain a samples array"),
    (
        lambda p: p["samples"].__setitem__(0, "sample"),
        "entry must be an object",
    ),
    (
        lambda p: p["samples"][0].__setitem__("stack", {}),
        "stack must be an array",
    ),
    (
        lambda p: p["samples"][0].__setitem__("stack", [True]),
        "entries must be frame indexes",
    ),
    (
        lambda p: p["samples"][0].__setitem__("values", "nope"),
        "values must be an array",
    ),
    (
        lambda p: p["summary"].__setitem__("sample_count", 99),
        "sample count does not match",
    ),
    (
        lambda p: p["summary"].__setitem__("empty_sample_count", 99),
        "empty count does not match",
    ),
    (
        lambda p: p["summary"].__setitem__("non_empty_sample_count", 99),
        "non-empty count does not match",
    ),
    (
        lambda p: p["samples"][0].__delitem__("sample_index"),
        "missing required key",
    ),
    (
        lambda p: p["samples"][0].__delitem__("values"),
        "missing required key: 'values'",
    ),
    (
        lambda p: p["samples"][0].__delitem__("location_ids"),
        "missing required key: 'location_ids'",
    ),
    (
        lambda p: p["samples"][0].__delitem__("stack"),
        "missing required key: 'stack'",
    ),
]


@pytest.mark.parametrize(("mutate", "match"), _INVALID_V2_CASES)
def test_clankerprof_facts_import_rejects_each_invalid_v2_shape(
    mutate: Callable[[dict[str, Any]], object],
    match: str,
) -> None:
    payload = _valid_facts_export()
    mutate(payload)
    with pytest.raises(ValueError, match=match):
        loads_sample_facts(json.dumps(payload))


def test_clankerprof_facts_import_accepts_uint64_ids() -> None:
    big_id = 2**63
    payload = _valid_facts_export()
    payload["frames"][0][0] = big_id
    payload["frames"][0][1] = big_id
    payload["samples"][0]["location_ids"] = [big_id]
    facts = loads_sample_facts(json.dumps(payload))
    assert facts.samples[0].stack[0].location_id == big_id
    assert facts.samples[0].stack[0].function_id == big_id
    assert facts.samples[0].sample.location_ids == (big_id,)


def test_clankerprof_facts_import_rejects_non_integral_numeric_fields() -> None:
    cases: list[tuple[Callable[[dict[str, Any]], object], str]] = [
        (
            lambda p: p["samples"][0].__setitem__("values", [7.9]),
            "values entries must be signed 64-bit integers",
        ),
        (
            lambda p: p["samples"][0].__setitem__("values", [2**63]),
            "values entries must be signed 64-bit integers",
        ),
        (
            lambda p: p["samples"][0].__setitem__("values", [True]),
            "values entries must be signed 64-bit integers",
        ),
        (
            lambda p: p["samples"][0].__setitem__("location_ids", [-1]),
            "location_ids entries must be unsigned 64-bit integers",
        ),
        (
            lambda p: p["samples"][0].__setitem__("location_ids", [2**64]),
            "location_ids entries must be unsigned 64-bit integers",
        ),
        (
            lambda p: p["samples"][0].__setitem__("sample_index", 1.5),
            "sample_index must be a non-negative integer",
        ),
        (
            lambda p: p["frames"][0].__setitem__(0, -1),
            "location_id must be an unsigned 64-bit integer",
        ),
        (
            lambda p: p["profile"].__setitem__("period", 1.25),
            "profile period must be an integer",
        ),
        (
            lambda p: p["summary"].__setitem__("total_primary_value", 30.0),
            "summary total_primary_value must be an integer",
        ),
    ]
    for mutate, match in cases:
        payload = _valid_facts_export()
        mutate(payload)
        with pytest.raises(ValueError, match=match):
            loads_sample_facts(json.dumps(payload))


def test_clankerprof_facts_aggregate_bounds() -> None:
    i64_max = 2**63 - 1

    def artifact(sample_count: int) -> dict[str, Any]:
        payload = _valid_facts_export()
        template = cast(dict[str, Any], payload["samples"][0])
        template["values"] = [i64_max]
        payload["samples"] = [
            dict(template, sample_index=index) for index in range(sample_count)
        ]
        payload.pop("summary", None)
        return payload

    # Two i64::MAX samples stay within the aggregate bound: the exact total
    # (2**64 - 2) is representable in both languages.
    facts = loads_sample_facts(json.dumps(artifact(2)))
    assert facts.total_primary_value == 2**64 - 2

    with pytest.raises(
        ValueError,
        match="Aggregate sample values exceed the supported integer range",
    ):
        loads_sample_facts(json.dumps(artifact(3)))


def test_clankerprof_json_inputs_reject_non_finite_tokens(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    facts_path = tmp_path / "facts.json"
    facts_path.write_text(
        '{"schema_version": "clankerprof.sample_facts.v2", "samples": [], '
        '"strings": [], "frames": [], "profile": {"period": Infinity}}',
        encoding="utf-8",
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"Target#render": {}}), encoding="utf-8")
    exit_code = clankerprof_main(
        ["targets", "--facts", str(facts_path), "--config", str(config_path)]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert "non-finite token 'Infinity'" in cast(str, envelope["error"])

    report_path = tmp_path / "report.json"
    report_path.write_text(
        '{"tool": "clankerprof_slices", "slices": [{"name": "A", "pct": NaN}]}',
        encoding="utf-8",
    )
    exit_code = clankerprof_main(
        ["compare", "--before", str(report_path), "--after", str(report_path)]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert "non-finite token 'NaN'" in cast(str, envelope["error"])


def test_clankerprof_json_out_of_range_integers_reject_in_integer_domains(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # serde_json parses integer literals beyond [i64::MIN, u64::MAX] as f64;
    # Python keeps an unbounded int. Integer-domain fields must reject both
    # representations (float-domain fields coerce to the identical f64 — the
    # parity suite pins that side).
    report_path = tmp_path / "report.json"
    report_path.write_text(
        '{"tool": "clankerprof_slices", '
        '"summary": {"total_time_ns": 1000000000000000000000000000000}, '
        '"slices": [{"name": "A", "pct": 1}]}',
        encoding="utf-8",
    )
    exit_code = clankerprof_main(
        ["compare", "--before", str(report_path), "--after", str(report_path)]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert "total_time_ns" in cast(str, envelope["error"])


def test_clankerprof_facts_import_rejects_invalid_v1_shapes() -> None:
    with pytest.raises(ValueError, match="JSON must be an object"):
        loads_sample_facts("[]")

    base: dict[str, Any] = {
        "schema_version": "clankerprof.sample_facts.v1",
        "samples": [
            {
                "sample_index": 0,
                "values": [5],
                "location_ids": [1],
                "stack": [],
            }
        ],
    }

    broken = json.loads(json.dumps(base))
    broken["samples"] = {}
    with pytest.raises(ValueError, match="must contain a samples array"):
        loads_sample_facts(json.dumps(broken))

    broken = json.loads(json.dumps(base))
    broken["samples"][0]["stack"] = "frames"
    with pytest.raises(ValueError, match="stack must be an array"):
        loads_sample_facts(json.dumps(broken))

    broken = json.loads(json.dumps(base))
    broken["samples"][0]["is_empty"] = False
    with pytest.raises(ValueError, match="is_empty does not match"):
        loads_sample_facts(json.dumps(broken))

    broken = json.loads(json.dumps(base))
    broken["samples"][0]["primary_value"] = 999
    with pytest.raises(ValueError, match="primary value does not match"):
        loads_sample_facts(json.dumps(broken))


def test_clankerprof_facts_import_edge_branches() -> None:
    v1_bad_sample: dict[str, Any] = {
        "schema_version": "clankerprof.sample_facts.v1",
        "samples": ["not-an-object"],
    }
    with pytest.raises(ValueError, match="entry must be an object"):
        loads_sample_facts(json.dumps(v1_bad_sample))

    v1_bad_frame: dict[str, Any] = {
        "schema_version": "clankerprof.sample_facts.v1",
        "samples": [
            {
                "sample_index": 0,
                "values": [1],
                "location_ids": [1],
                "stack": ["not-a-frame-object"],
            }
        ],
    }
    with pytest.raises(ValueError, match="frame must be an object"):
        loads_sample_facts(json.dumps(v1_bad_frame))

    # A present summary must be an object; only absent or null skip the
    # redundancy cross-check.
    wrong_type = _valid_facts_export()
    wrong_type["summary"] = "free-form"
    with pytest.raises(ValueError, match="summary must be an object"):
        loads_sample_facts(json.dumps(wrong_type))
    wrong_type["summary"] = []
    with pytest.raises(ValueError, match="summary must be an object"):
        loads_sample_facts(json.dumps(wrong_type))
    null_summary = _valid_facts_export()
    null_summary["summary"] = None
    imported = loads_sample_facts(json.dumps(null_summary))
    assert imported.total_primary_value == 50_000_000


def test_clankerprof_by_slice_values_validate_and_support_negative_limits(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    builder = PprofFixtureBuilder.create()
    target = builder.location(builder.function("T#render", "/srv/app/t.rb"))
    app_leaf = builder.location(builder.function("Leaf#call", "/srv/app/leaf.rb"))
    gem_leaf = builder.location(
        builder.function("Client#post", "/gems/http-5.1.0/lib/http.rb")
    )
    builder.sample((app_leaf, target), 7_000_000)
    builder.sample((gem_leaf, target), 3_000_000)
    profile_path = tmp_path / "by-slice.pb"
    profile_path.write_bytes(builder.encode())
    slices_path = tmp_path / "by-slice-slices.yml"
    slices_path.write_text(
        "slices:\n"
        "  - name: app\n"
        "    paths:\n"
        "      - /srv/app\n"
        "  - name: default\n"
        "    default: true\n",
        encoding="utf-8",
    )
    base = [
        "slices",
        "--profile",
        str(profile_path),
        "--slices",
        str(slices_path),
    ]

    assert clankerprof_main(base) == 0
    full_payload = json.loads(capsys.readouterr().out)
    full_names = [item["name"] for item in full_payload["slices"]]
    assert len(full_names) == 2

    # Negative limits drop from the tail (Python list slicing), and stay
    # supported so the Rust port must honor the same semantics.
    assert clankerprof_main([*base, "--by-slice", "-1"]) == 0
    negative_payload = json.loads(capsys.readouterr().out)
    negative_names = [item["name"] for item in negative_payload["slices"]]
    assert negative_names == full_names[:-1]

    # Malformed values fail closed with the shared strict messages instead of
    # leaking int()/float() exception text.
    for value, message in (
        ("garbage", "--by-slice values must be integers."),
        ("1_0", "--by-slice values must be integers."),
        # An empty PRESENT value is not an integer — truthiness must not
        # silently disable filtering (Rust already rejects it).
        ("", "--by-slice values must be integers."),
        ("garbage%", "--by-slice percentage thresholds must be finite numbers."),
        ("inf%", "--by-slice percentage thresholds must be finite numbers."),
        ("nan%", "--by-slice percentage thresholds must be finite numbers."),
        ("%", "--by-slice percentage thresholds must be finite numbers."),
    ):
        assert clankerprof_main([*base, "--by-slice", value]) == 2, value
        assert json.loads(capsys.readouterr().err) == {
            "ok": False,
            "error": message,
        }, value


def test_clankerprof_slices_tail_limits_accept_i64_min(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    builder = PprofFixtureBuilder.create()
    target = builder.location(builder.function("T#render", "/srv/app/t.py"))
    leaf = builder.location(builder.function("Leaf", "/srv/app/leaf.py"))
    builder.sample((leaf, target), 7_000_000)
    profile_path = tmp_path / "i64-min.pb"
    profile_path.write_bytes(builder.encode())
    slices_path = tmp_path / "i64-min-slices.yml"
    slices_path.write_text(
        "slices:\n  - name: app\n    paths:\n      - /srv/app\n",
        encoding="utf-8",
    )
    base = [
        "slices",
        "--profile",
        str(profile_path),
        "--slices",
        str(slices_path),
    ]

    # i64::MIN is inside the documented signed-64-bit limit domain; the tail
    # drop must empty the list without erroring (Python `list[:-n]`).
    for flag in ("--by-slice", "--top"):
        assert clankerprof_main([*base, flag, "-9223372036854775808"]) == 0, flag
        payload = json.loads(capsys.readouterr().out)
        if flag == "--by-slice":
            assert payload["slices"] == []
        else:
            assert all(item["frames"] == [] for item in payload["slices"])


def test_clankerprof_scope_occurrence_aggregates_fail_closed_beyond_bound(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    builder = PprofFixtureBuilder.create()
    target = builder.location(builder.function("T", "/srv/app/t.py"))
    leaf = builder.location(builder.function("Leaf", "/srv/app/leaf.py"))
    # One valid sample (import bound holds: i64::MAX <= u64::MAX), but the
    # scope frame appears three times, so occurrence attribution would reach
    # 3 * i64::MAX > u64::MAX.
    builder.sample((leaf, target, target, target), 2**63 - 1)
    profile_path = tmp_path / "occurrence-overflow.pb"
    profile_path.write_bytes(builder.encode())
    config_path = tmp_path / "occurrence-overflow.yml"
    config_path.write_text(
        'cost_kind:\n  AppWork: "name:Leaf"\nscope:\n  - function: T\n',
        encoding="utf-8",
    )

    argv = [
        "scopes",
        "--profile",
        str(profile_path),
        "--config",
        str(config_path),
    ]
    assert clankerprof_main(argv) == 2
    assert json.loads(capsys.readouterr().err) == {
        "ok": False,
        "error": "Aggregate sample values exceed the supported integer range.",
    }

    # once_per_sample mode keeps the aggregate a subset sum, which the import
    # bound already covers: the identical profile stays valid.
    once_config = tmp_path / "occurrence-once.yml"
    once_config.write_text(
        'cost_kind:\n  AppWork: "name:Leaf"\n'
        "scope:\n  - function: T\n    count: once_per_sample\n",
        encoding="utf-8",
    )
    assert (
        clankerprof_main(
            ["scopes", "--profile", str(profile_path), "--config", str(once_config)]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["boundaries"][0]["total_time_ns"] == 2**63 - 1


def test_clankerprof_scope_rollups_render_negative_costs_additively(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    builder = PprofFixtureBuilder.create()
    target = builder.location(builder.function("T", "/srv/app/t.py"))
    pos = builder.location(builder.function("Pos", "/srv/app/pos.py"))
    neg = builder.location(builder.function("Neg", "/srv/app/neg.py"))
    builder.sample((pos, target), 10)
    builder.sample((neg, target), -5)
    profile_path = tmp_path / "mixed-sign.pb"
    profile_path.write_bytes(builder.encode())
    config_path = tmp_path / "mixed-sign.yml"
    config_path.write_text(
        'cost_kind:\n  Pos: "name:Pos"\n  Neg: "name:Neg"\nscope:\n  - function: T\n',
        encoding="utf-8",
    )

    argv = ["scopes", "--profile", str(profile_path), "--config", str(config_path)]
    assert clankerprof_main(argv) == 0
    boundary = json.loads(capsys.readouterr().out)["boundaries"][0]
    assert boundary["total_time_ns"] == 5
    bucket_total = sum(bucket["time_ns"] for bucket in boundary["buckets"])
    assert bucket_total == boundary["total_time_ns"]
    categories = {
        category["name"]: category["time_ns"]
        for bucket in boundary["buckets"]
        for category in bucket["categories"]
    }
    # Negative aggregates must be rendered (dropping them breaks additivity);
    # only zero-aggregate rows may be omitted.
    assert categories == {"Pos": 10, "Neg": -5}


def test_clankerprof_zero_sum_buckets_keep_nonzero_categories(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A bucket whose signed categories cancel to zero is not an omittable
    # zero row: its nonzero children must render.
    builder = PprofFixtureBuilder.create()
    target = builder.location(builder.function("S", "/srv/app/s.py"))
    pos = builder.location(builder.function("Pos", "/srv/app/pos.py"))
    neg = builder.location(builder.function("Neg", "/srv/app/neg.py"))
    builder.sample((pos, target), 10)
    builder.sample((neg, target), -10)
    builder.sample((builder.location(builder.function("Unrelated", "/x/u.py")),), 5)
    profile_path = tmp_path / "cancel-bucket.pb"
    profile_path.write_bytes(builder.encode())
    config_path = tmp_path / "cancel-bucket.yml"
    config_path.write_text(
        'cost_kind:\n  Positive: "name:Pos"\n  Negative: "name:Neg"\n'
        "scope:\n  - function: S\n"
        '    rollup:\n      Work: ["Positive", "Negative"]\n',
        encoding="utf-8",
    )
    argv = ["scopes", "--profile", str(profile_path), "--config", str(config_path)]
    assert clankerprof_main(argv) == 0
    boundary = json.loads(capsys.readouterr().out)["boundaries"][0]
    assert boundary["total_time_ns"] == 0
    assert [bucket["name"] for bucket in boundary["buckets"]] == ["Work"]
    bucket = boundary["buckets"][0]
    assert bucket["time_ns"] == 0
    assert {
        category["name"]: category["time_ns"] for category in bucket["categories"]
    } == {"Positive": 10, "Negative": -10}


def test_clankerprof_scope_rollup_name_other_is_reserved(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Rendering appends an implicit `Other` bucket for unbucketed cost kinds;
    # a configured `Other` would emit duplicate bucket rows that the compare
    # gate rejects.
    builder = PprofFixtureBuilder.create()
    target = builder.location(builder.function("T", "/srv/app/t.py"))
    leaf = builder.location(builder.function("LeafA", "/srv/app/a.py"))
    builder.sample((leaf, target), 10)
    profile_path = tmp_path / "other.pb"
    profile_path.write_bytes(builder.encode())
    for rollup_key, expected_field in (
        ("rollup", "scope.rollup"),
        ("bucket", "scope.bucket"),
    ):
        config_path = tmp_path / "other.yml"
        config_path.write_text(
            'cost_kind:\n  A: "name:LeafA"\n'
            "scope:\n  - function: T\n"
            f'    {rollup_key}:\n      Other: ["A"]\n',
            encoding="utf-8",
        )
        argv = ["scopes", "--profile", str(profile_path), "--config", str(config_path)]
        assert clankerprof_main(argv) == 2
        envelope = _error_envelope(capsys)
        assert envelope["error"] == (
            f"{expected_field} name 'Other' is reserved for unbucketed cost kinds."
        )


def test_clankerprof_scope_attributables_scale_for_negative_totals(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    builder = PprofFixtureBuilder.create()
    target = builder.location(builder.function("T", "/srv/app/t.py"))
    leaf = builder.location(builder.function("Leaf", "/srv/app/leaf.py"))
    builder.sample((leaf, target), -10)
    profile_path = tmp_path / "negative-total.pb"
    profile_path.write_bytes(builder.encode())
    config_path = tmp_path / "negative-total.yml"
    config_path.write_text(
        'cost_kind:\n  Work: "name:Leaf"\n'
        "scope:\n  - function: T\n"
        '    rollup:\n      All: ["Work"]\n'
        "    attributables:\n      p90: 100.0\n",
        encoding="utf-8",
    )

    argv = ["scopes", "--profile", str(profile_path), "--config", str(config_path)]
    assert clankerprof_main(argv) == 0
    boundary = json.loads(capsys.readouterr().out)["boundaries"][0]
    assert boundary["total_time_ns"] == -10
    # A -10/-10 row is 100% of its scope: estimates scale by signed share for
    # any nonzero total instead of vanishing on negative totals.
    assert boundary["attributable_estimates"] == {"p90": 100.0}
    bucket = boundary["buckets"][0]
    assert bucket["attributable_estimates"] == {"p90": 100.0}
    assert bucket["categories"][0]["attributable_estimates"] == {"p90": 100.0}


def test_clankerprof_slice_metadata_rejects_non_finite_numbers(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    builder = PprofFixtureBuilder.create()
    leaf = builder.location(builder.function("Leaf", "/srv/app/leaf.py"))
    builder.sample((leaf,), 7)
    profile_path = tmp_path / "metadata.pb"
    profile_path.write_bytes(builder.encode())
    for label, yaml_text in (
        ("nested-map", "slices:\n  - name: app\n    metadata: {score: .nan}\n"),
        ("top-level", "slices:\n  - name: app\n    score: .inf\n"),
        ("list-item", "slices:\n  - name: app\n    labels: [ok, .nan]\n"),
    ):
        slices_path = tmp_path / f"metadata-{label}.yml"
        slices_path.write_text(yaml_text, encoding="utf-8")
        exit_code = clankerprof_main(
            ["slices", "--profile", str(profile_path), "--slices", str(slices_path)]
        )
        assert exit_code == 2, label
        assert json.loads(capsys.readouterr().err) == {
            "ok": False,
            "error": "Slice metadata values must be finite JSON-compatible numbers.",
        }, label


def test_clankerprof_compare_summary_totals_span_u64_range() -> None:
    def report(total: int) -> dict[str, Any]:
        return {
            "tool": "clankerprof_slices",
            "summary": {"total_time_ns": total},
            "slices": [{"name": "A", "pct": 50.0, "frames": []}],
        }

    valid_total = 18_446_744_073_709_551_614  # 2 * i64::MAX, the spec example
    payload = compare_slice_json(report(valid_total), report(valid_total))
    assert payload["before_total_ns"] == valid_total
    assert payload["after_total_ns"] == valid_total

    for total in (2**64, -(2**63) - 1):
        with pytest.raises(
            ValueError,
            match="Report summary field 'total_time_ns' must be an integer.",
        ):
            compare_slice_json(report(total), report(total))


def _scope_facts_fixture(tmp_path: Path) -> Path:
    facts_path = tmp_path / "order-facts.json"
    builder = PprofFixtureBuilder.create()
    leaf = builder.location(builder.function("Leaf", "/srv/app/leaf.py"))
    parent = builder.location(builder.function("T", "/srv/app/t.py"))
    builder.sample((leaf, parent), 7)
    facts_path.write_text(
        dumps_sample_facts(decode_profile_bytes(builder.encode()).to_sample_facts()),
        encoding="utf-8",
    )
    return facts_path


def test_clankerprof_invalid_regex_patterns_fail_closed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    facts_path = _scope_facts_fixture(tmp_path)
    config_path = tmp_path / "bad-regex-targets.json"
    config_path.write_text(json.dumps({"T": {"Bad": "regex:["}}), encoding="utf-8")
    exit_code = clankerprof_main(
        ["targets", "--facts", str(facts_path), "--config", str(config_path)]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert str(envelope["error"]).startswith("Invalid regex pattern '[':")

    pack_path = tmp_path / "bad-pattern-pack.yml"
    pack_path.write_text(
        'semantic_rules:\n  - category: Broken\n    name_patterns: ["("]\n',
        encoding="utf-8",
    )
    exit_code = clankerprof_main(
        [
            "targets",
            "--facts",
            str(facts_path),
            "--target",
            "T",
            "--runtime-rules",
            str(pack_path),
        ]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == "Invalid runtime rule name pattern '('."


def test_clankerprof_scope_tables_respect_declaration_order(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    facts_path = _scope_facts_fixture(tmp_path)
    yaml_config = tmp_path / "order.yml"
    yaml_config.write_text(
        'cost_kind:\n  ZFirst: "path:/srv/app"\n  ASecond: "path:/srv/app"\n'
        "scope:\n  - function: T\n",
        encoding="utf-8",
    )
    toml_config = tmp_path / "order.toml"
    toml_config.write_text(
        '[cost_kind]\nZFirst = "path:/srv/app"\nASecond = "path:/srv/app"\n\n'
        '[[scope]]\nfunction = "T"\n',
        encoding="utf-8",
    )
    for config_path in (yaml_config, toml_config):
        exit_code = clankerprof_main(
            ["scopes", "--facts", str(facts_path), "--config", str(config_path)]
        )
        assert exit_code == 0
        payload = json.loads(capsys.readouterr().out)
        categories = {
            category["name"]
            for boundary in payload["boundaries"]
            for bucket in boundary["buckets"]
            for category in bucket["categories"]
        }
        # First matching definition in declaration order wins, even though
        # ASecond sorts first alphabetically.
        assert categories == {"ZFirst"}, config_path.suffix


def test_clankerprof_scope_labels_must_be_strings(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    facts_path = _scope_facts_fixture(tmp_path)
    cases = [
        (
            'cost_kind:\n  AppWork: "name:Leaf"\n'
            "scope:\n  - function: T\n    label: true\n",
            "scope.label must be a string.",
        ),
        (
            'cost_kind:\n  AppWork: "name:Leaf"\n'
            "scope:\n  - function: T\n    name: 7\n",
            "scope.name must be a string.",
        ),
        (
            'cost_kind:\n  AppWork: "name:Leaf"\nscope:\n  - function: [true]\n',
            "scope.function must be a string or array of strings.",
        ),
        (
            'cost_kind:\n  AppWork: "name:Leaf"\nscope:\n  - function: 3\n',
            "scope.function must be a string or array of strings.",
        ),
    ]
    for index, (config_text, message) in enumerate(cases):
        config_path = tmp_path / f"labels-{index}.yml"
        config_path.write_text(config_text, encoding="utf-8")
        exit_code = clankerprof_main(
            ["scopes", "--facts", str(facts_path), "--config", str(config_path)]
        )
        assert exit_code == 2, message
        envelope = _error_envelope(capsys)
        assert envelope["error"] == message


def test_clankerprof_yaml_inputs_reject_duplicate_keys(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    facts_path = _scope_facts_fixture(tmp_path)
    dup_config = tmp_path / "dup.yml"
    dup_config.write_text(
        'cost_kind:\n  AppWork: "name:Leaf"\ncost_kind:\n  Other2: "name:Nope"\n'
        "scope:\n  - function: T\n",
        encoding="utf-8",
    )
    exit_code = clankerprof_main(
        ["scopes", "--facts", str(facts_path), "--config", str(dup_config)]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == 'duplicate entry with key "cost_kind"'

    dup_pack = tmp_path / "dup-pack.yml"
    dup_pack.write_text(
        "semantic_rules: []\nsemantic_rules: []\n",
        encoding="utf-8",
    )
    exit_code = clankerprof_main(
        [
            "targets",
            "--facts",
            str(facts_path),
            "--target",
            "T",
            "--runtime-rules",
            str(dup_pack),
        ]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == 'duplicate entry with key "semantic_rules"'


def _grammar_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    builder = PprofFixtureBuilder.create()
    leaf = builder.location(builder.function("Leaf", "/app/leaf.rb"))
    parent = builder.location(builder.function("T", "/app/t.rb"))
    builder.sample((leaf, parent), 7)
    facts_path = tmp_path / "grammar-facts.json"
    facts_path.write_text(
        dumps_sample_facts(decode_profile_bytes(builder.encode()).to_sample_facts()),
        encoding="utf-8",
    )
    slices_path = tmp_path / "grammar-slices.yml"
    slices_path.write_text(
        "slices:\n  - name: app\n    paths:\n      - /app\n",
        encoding="utf-8",
    )
    scopes_path = tmp_path / "grammar-scopes.yml"
    scopes_path.write_text(
        'cost_kind:\n  AppWork: "name:Leaf"\nscope:\n  - function: T\n',
        encoding="utf-8",
    )
    return facts_path, slices_path, scopes_path


def test_clankerprof_cli_integer_flags_use_strict_int64_grammar(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    facts_path, slices_path, scopes_path = _grammar_fixture(tmp_path)
    slice_base = ["slices", "--facts", str(facts_path), "--slices", str(slices_path)]
    scope_base = ["scopes", "--facts", str(facts_path), "--config", str(scopes_path)]
    cases = [
        ([*slice_base, "--top", "1_0"], "--top values must be integers."),
        ([*slice_base, "--top", " 10 "], "--top values must be integers."),
        ([*slice_base, "--top", "١٢"], "--top values must be integers."),
        (
            [*slice_base, "--top", "99999999999999999999"],
            "--top values must be integers.",
        ),
        (
            [*slice_base, "--unattributed-libraries", "1_0"],
            "--unattributed-libraries values must be integers.",
        ),
        ([*scope_base, "--top", "1_0"], "--top values must be integers."),
    ]
    for argv, message in cases:
        assert clankerprof_main(argv) == 2, argv
        envelope = _error_envelope(capsys)
        assert envelope["error"] == message, argv
    # int64 boundary values and the bare-flag const stay accepted.
    for argv in (
        [*slice_base, "--top", "-9223372036854775808"],
        [*scope_base, "--top", "-1"],
        [*slice_base, "--unattributed-libraries"],
    ):
        assert clankerprof_main(argv) == 0, argv
        capsys.readouterr()


def test_clankerprof_scopes_negative_top_drops_from_tail(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    builder = PprofFixtureBuilder.create()
    leaf = builder.location(builder.function("Leaf", "/app/leaf.rb"))
    zeaf = builder.location(builder.function("Zeaf", "/lib/z.rb"))
    parent = builder.location(builder.function("T", "/app/t.rb"))
    builder.sample((leaf, parent), 7)
    builder.sample((zeaf, parent), 3)
    facts_path = tmp_path / "negative-top-facts.json"
    facts_path.write_text(
        dumps_sample_facts(decode_profile_bytes(builder.encode()).to_sample_facts()),
        encoding="utf-8",
    )
    scopes_path = tmp_path / "negative-top-scopes.yml"
    scopes_path.write_text(
        'cost_kind:\n  AppWork: "name:Leaf"\n'
        'domain:\n  DomA: "path:/app"\n  DomB: "path:/lib"\n'
        "scope:\n  - function: T\n",
        encoding="utf-8",
    )
    base = ["scopes", "--facts", str(facts_path), "--config", str(scopes_path)]
    assert clankerprof_main(base) == 0
    unlimited = json.loads(capsys.readouterr().out)
    assert clankerprof_main([*base, "--top", "-1"]) == 0
    tail_dropped = json.loads(capsys.readouterr().out)
    domains = unlimited["boundaries"][0]["domains"]
    dropped_domains = tail_dropped["boundaries"][0]["domains"]
    # list[:-1] semantics: the ranked domain list loses its final row.
    assert len(domains) == 2
    assert len(dropped_domains) == 1
    assert dropped_domains[0]["name"] == domains[0]["name"]


def test_clankerprof_compare_focus_flags_take_one_comma_delimited_value(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report_path = tmp_path / "focus-report.json"
    report_path.write_text(
        json.dumps(
            {
                "tool": "clankerprof_slices",
                "summary": {"total_time_ns": 100},
                "slices": [{"name": "a", "pct": 10}, {"name": "b", "pct": 5}],
            }
        ),
        encoding="utf-8",
    )
    base = ["compare", "--before", str(report_path), "--after", str(report_path)]
    # Space-separated multi-value lists are no longer part of the grammar.
    assert clankerprof_main([*base, "--focus-slices", "a", "b"]) == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == "unrecognized arguments: b"
    # Focus gates regression detection; a repeated flag keeps the last
    # occurrence (argparse store), so which rows can trip the gate follows
    # the final value.
    regressed = tmp_path / "focus-report-after.json"
    regressed.write_text(
        json.dumps(
            {
                "tool": "clankerprof_slices",
                "summary": {"total_time_ns": 100},
                "slices": [{"name": "a", "pct": 10}, {"name": "b", "pct": 20}],
            }
        ),
        encoding="utf-8",
    )
    gated = ["compare", "--before", str(report_path), "--after", str(regressed)]
    assert clankerprof_main([*gated, "--focus-slices", "a"]) == 0
    capsys.readouterr()
    assert clankerprof_main([*gated, "--focus-slices", "b", "--focus-slices", "a"]) == 0
    capsys.readouterr()
    assert clankerprof_main([*gated, "--focus-slices", "a", "--focus-slices", "b"]) == 5
    last_wins = json.loads(capsys.readouterr().out)
    assert last_wins["has_regression"] is True


def test_clankerprof_compare_unknown_focus_names_fail_closed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A zero-match focus name would silently disable gating (a typo or stale
    # CI focus list), exactly like a non-finite threshold: fail closed. The
    # union of before/after row names keeps focusing added/removed rows legal.
    before_path = tmp_path / "focus-before.json"
    before_path.write_text(
        json.dumps(
            {
                "tool": "clankerprof_slices",
                "summary": {"total_time_ns": 100},
                "slices": [{"name": "hot", "pct": 10}],
            }
        ),
        encoding="utf-8",
    )
    after_path = tmp_path / "focus-after.json"
    after_path.write_text(
        json.dumps(
            {
                "tool": "clankerprof_slices",
                "summary": {"total_time_ns": 100},
                "slices": [{"name": "hot", "pct": 50}, {"name": "added", "pct": 1}],
            }
        ),
        encoding="utf-8",
    )
    base = ["compare", "--before", str(before_path), "--after", str(after_path)]
    assert clankerprof_main([*base, "--focus-slices", "typo"]) == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == "Focus slices not present in either report: 'typo'."
    assert clankerprof_main([*base, "--focus-slices", "zz,typo"]) == 2
    envelope = _error_envelope(capsys)
    assert (
        envelope["error"] == "Focus slices not present in either report: 'typo', 'zz'."
    )
    # A row present in only one report is a legal focus target.
    assert clankerprof_main([*base, "--focus-slices", "added"]) == 0
    capsys.readouterr()

    boundary_path = tmp_path / "focus-boundary.json"
    boundary_path.write_text(
        json.dumps(
            {
                "tool": "clankerprof_boundaries",
                "summary": {"total_time_ns": 100},
                "boundaries": [
                    {
                        "name": "B",
                        "pct_of_profile": 40.0,
                        "buckets": [{"name": "X", "pct": 10.0}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert (
        clankerprof_main(
            [
                "compare",
                "--before",
                str(boundary_path),
                "--after",
                str(boundary_path),
                "--focus-boundaries",
                "typo",
            ]
        )
        == 2
    )
    envelope = _error_envelope(capsys)
    assert envelope["error"] == "Focus boundaries not present in either report: 'typo'."


def test_clankerprof_repeated_scalar_options_keep_last_occurrence(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Pins argparse's native last-wins semantics as the shared repeated-option
    # contract (Rust needs explicit overrides_with annotations to match).
    empty = tmp_path / "empty.pb"
    empty.write_bytes(b"")
    exit_code = clankerprof_main(
        ["facts", "--profile", str(tmp_path / "missing.pb"), "--profile", str(empty)]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["sample_count"] == 0

    report_path = tmp_path / "report.json"
    report_path.write_text(
        json.dumps(
            {
                "tool": "clankerprof_slices",
                "summary": {"total_time_ns": 100},
                "slices": [{"name": "hot", "pct": 10}],
            }
        ),
        encoding="utf-8",
    )
    exit_code = clankerprof_main(
        [
            "compare",
            "--before",
            str(report_path),
            "--after",
            str(report_path),
            "--threshold-abs",
            "1",
            "--threshold-abs",
            "2",
        ]
    )
    assert exit_code == 0
    capsys.readouterr()


def test_clankerprof_yaml_inputs_reject_non_string_mapping_keys(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from clankerprof.jsonio import parse_strict_yaml

    facts_path, _slices_path, _scopes_path = _grammar_fixture(tmp_path)
    for key in ("1", "true", "1.5", "null", "[a, b]"):
        with pytest.raises(ValueError, match="YAML mapping keys must be strings."):
            parse_strict_yaml(f"{key}: x\n")
    # The YAML 1.1 timestamp resolver is removed to match serde_yaml: date-like
    # scalars stay plain strings in keys and values.
    assert parse_strict_yaml("2026-01-01: 2026-01-02") == {"2026-01-01": "2026-01-02"}
    scope_config = tmp_path / "badkey-scopes.yml"
    scope_config.write_text(
        'cost_kind:\n  true: "name:Leaf"\nscope:\n  - function: T\n',
        encoding="utf-8",
    )
    assert (
        clankerprof_main(
            ["scopes", "--facts", str(facts_path), "--config", str(scope_config)]
        )
        == 2
    )
    envelope = _error_envelope(capsys)
    assert envelope["error"] == "YAML mapping keys must be strings."


def test_clankerprof_scope_selector_arrays_require_string_entries(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    facts_path, _slices_path, _scopes_path = _grammar_fixture(tmp_path)
    cases = [
        (
            'cost_kind:\n  AppWork: "name:Leaf"\nscope:\n  - selector: [true]\n',
            "scope selector values must be strings.",
        ),
        (
            'cost_kind:\n  AppWork: ["name:Leaf", true]\nscope:\n  - function: T\n',
            "cost_kind AppWork must be a string or array of strings.",
        ),
    ]
    for index, (config_text, message) in enumerate(cases):
        config_path = tmp_path / f"string-items-{index}.yml"
        config_path.write_text(config_text, encoding="utf-8")
        assert (
            clankerprof_main(
                ["scopes", "--facts", str(facts_path), "--config", str(config_path)]
            )
            == 2
        )
        envelope = _error_envelope(capsys)
        assert envelope["error"] == message


# One row per plain YAML scalar in value position: (scalar text, expected
# typing). This table is byte-identical to SCALAR_TABLE in
# crates/clankerprof-core/tests/yaml_scalar_semantics.rs, where the same
# expectations are asserted against serde_yaml itself — together they pin
# both engines to one scalar-resolution contract.
_YAML_SCALAR_TABLE: list[tuple[str, str]] = [
    ("12", "int:12"),
    ("-7", "int:-7"),
    ("+12", "int:12"),
    ("0", "int:0"),
    ("-0", "int:0"),
    ("+0", "int:0"),
    ("007", "str:007"),
    ("017", "str:017"),
    ("00", "str:00"),
    ("-007", "str:-007"),
    ("9223372036854775807", "int:9223372036854775807"),
    ("-9223372036854775808", "int:-9223372036854775808"),
    ("18446744073709551615", "int:18446744073709551615"),
    ("18446744073709551616", "parse-error"),
    ("-9223372036854775809", "parse-error"),
    ("0x1F", "int:31"),
    ("-0x1F", "int:-31"),
    ("+0x1F", "int:31"),
    ("0x1_F", "str:0x1_F"),
    ("-0x8000000000000000", "int:-9223372036854775808"),
    ("0x10000000000000000", "parse-error"),
    ("0o17", "int:15"),
    ("-0o17", "int:-15"),
    ("0o8", "str:0o8"),
    ("0o1_7", "str:0o1_7"),
    ("0b101", "int:5"),
    ("-0b101", "int:-5"),
    ("0b2", "str:0b2"),
    ("0b1_01", "str:0b1_01"),
    ("1_0", "str:1_0"),
    ("1__0", "str:1__0"),
    ("1_0_0", "str:1_0_0"),
    ("1:2:3", "str:1:2:3"),
    ("60:1", "str:60:1"),
    ("3.14", "float:3.14e0"),
    ("-2.5", "float:-2.5e0"),
    ("1.", "float:1e0"),
    (".5", "float:5e-1"),
    ("+.5", "float:5e-1"),
    ("-.5", "float:-5e-1"),
    ("+0.5", "float:5e-1"),
    (".0", "float:0e0"),
    ("0.", "float:0e0"),
    ("00.5", "float:5e-1"),
    ("007.5", "float:7.5e0"),
    ("1e2", "float:1e2"),
    ("1E2", "float:1e2"),
    ("1e+2", "float:1e2"),
    ("1e-2", "float:1e-2"),
    ("+1e2", "float:1e2"),
    ("-1e2", "float:-1e2"),
    ("01e2", "float:1e2"),
    ("12e03", "float:1.2e4"),
    ("1.5e10", "float:1.5e10"),
    ("1.5E+10", "float:1.5e10"),
    ("5.e3", "float:5e3"),
    (".5e3", "float:5e2"),
    ("0e0", "float:0e0"),
    ("0.0e0", "float:0e0"),
    ("-0.0", "float:-0e0"),
    ("1_0.5", "str:1_0.5"),
    ("1.5_5", "str:1.5_5"),
    ("1:2:3.5", "str:1:2:3.5"),
    (".inf", "float:inf"),
    (".Inf", "float:inf"),
    (".INF", "float:inf"),
    ("-.inf", "float:-inf"),
    ("+.inf", "float:inf"),
    (".nan", "float:nan"),
    (".NaN", "float:nan"),
    (".NAN", "float:nan"),
    ("-.nan", "str:-.nan"),
    ("+.nan", "str:+.nan"),
    ("inf", "str:inf"),
    ("nan", "str:nan"),
    ("Infinity", "str:Infinity"),
    ("1e309", "str:1e309"),
    ("-1e309", "str:-1e309"),
    ("1e400", "str:1e400"),
    ("true", "bool:true"),
    ("True", "bool:true"),
    ("TRUE", "bool:true"),
    ("false", "bool:false"),
    ("False", "bool:false"),
    ("FALSE", "bool:false"),
    ("yes", "str:yes"),
    ("Yes", "str:Yes"),
    ("YES", "str:YES"),
    ("no", "str:no"),
    ("on", "str:on"),
    ("off", "str:off"),
    ("Off", "str:Off"),
    ("y", "str:y"),
    ("N", "str:N"),
    ("~", "null"),
    ("null", "null"),
    ("Null", "null"),
    ("NULL", "null"),
    ("", "null"),
    ("2026-01-01", "str:2026-01-01"),
    ("=", "str:="),
    (".", "str:."),
    (".e5", "str:.e5"),
]


def test_clankerprof_strict_yaml_scalars_match_serde_yaml() -> None:
    import math as _math

    from clankerprof.jsonio import parse_strict_yaml

    failures: list[str] = []
    for scalar, expected in _YAML_SCALAR_TABLE:
        if expected == "parse-error":
            with pytest.raises(ValueError, match="expected any YAML value"):
                parse_strict_yaml(f"v: {scalar}")
            continue
        value = parse_strict_yaml(f"v: {scalar}")["v"]
        kind, _, payload = expected.partition(":")
        if kind == "null":
            ok = value is None
        elif kind == "bool":
            ok = isinstance(value, bool) and value is (payload == "true")
        elif kind == "int":
            ok = (
                isinstance(value, int)
                and not isinstance(value, bool)
                and value == int(payload)
            )
        elif kind == "str":
            ok = isinstance(value, str) and value == payload
        else:  # float
            if payload == "nan":
                ok = isinstance(value, float) and _math.isnan(value)
            else:
                ok = isinstance(value, float) and value == float(payload)
        if not ok:
            failures.append(f"{scalar!r}: expected {expected}, got {value!r}")
    assert not failures, "scalar typing drifted from serde_yaml:\n" + "\n".join(
        failures
    )


def test_clankerprof_attributables_reject_non_numeric_values(
    tmp_path: Path,
) -> None:
    from clankerprof.cli import (
        _load_attributables,  # pyright: ignore[reportPrivateUsage]
        _load_boundary_attributables,  # pyright: ignore[reportPrivateUsage]
    )

    good_path = tmp_path / "attributables-good.json"
    good_path.write_text('{"col": {"T": 2.5, "U": 3}}', encoding="utf-8")
    loaded = _load_attributables(str(good_path))
    assert loaded == {"col": {"T": 2.5, "U": 3.0}}

    for bad_value in ("true", '"10"', "[1]"):
        bad_path = tmp_path / "attributables-bad.json"
        bad_path.write_text(f'{{"col": {{"T": {bad_value}}}}}', encoding="utf-8")
        with pytest.raises(
            ValueError, match="Attributable column col values must be numbers."
        ):
            _load_attributables(str(bad_path))

    assert _load_boundary_attributables({"p90": 5}) == {"p90": 5.0}
    for bad_metric in (True, "10", [1]):
        with pytest.raises(
            ValueError, match="Boundary attributable p90 must be a number."
        ):
            _load_boundary_attributables({"p90": bad_metric})


def _round3_slice_report(slices: list[dict[str, object]]) -> dict[str, object]:
    return {
        "tool": "clankerprof_slices",
        "summary": {"total_time_ns": 100},
        "slices": slices,
    }


def test_clankerprof_compare_gates_signed_rows() -> None:
    # -10% -> -5% is a +50% relative increase against |before| and must gate;
    # the old positive-only branch silently disabled gating for signed rows.
    before = _round3_slice_report([{"name": "negative", "pct": -10.0, "frames": []}])
    after = _round3_slice_report([{"name": "negative", "pct": -5.0, "frames": []}])
    compared = compare_slice_json(
        before, after, CompareOptions(threshold_abs=2.0, threshold_rel=15.0)
    )
    row = cast(dict[str, object], cast(list[object], compared["slices"])[0])
    assert row["delta_rel"] == 50.0
    assert row["status"] == "regression"
    assert compared["has_regression"] is True

    # A zero baseline yields an unbounded delta in the direction of the
    # absolute change: new negative rows are unbounded improvements (null
    # delta_rel), symmetric with the documented new-row regression rule.
    improved = compare_slice_json(
        _round3_slice_report([]),
        _round3_slice_report([{"name": "credit", "pct": -5.0, "frames": []}]),
        CompareOptions(threshold_abs=2.0, threshold_rel=15.0),
    )
    row = cast(dict[str, object], cast(list[object], improved["slices"])[0])
    assert row["delta_rel"] is None
    assert row["status"] == "improvement"
    assert improved["has_regression"] is False


def test_clankerprof_compare_rejects_duplicate_rows() -> None:
    duplicated = _round3_slice_report(
        [
            {"name": "hot", "pct": 10.0, "frames": []},
            {"name": "hot", "pct": 30.0, "frames": []},
        ]
    )
    clean = _round3_slice_report([{"name": "hot", "pct": 10.0, "frames": []}])
    with pytest.raises(
        ValueError, match="Duplicate Slice row 'hot' in comparison input."
    ):
        compare_slice_json(duplicated, clean)
    boundary_report: dict[str, object] = {
        "tool": "clankerprof_boundaries",
        "summary": {"total_time_ns": 100},
        "boundaries": [
            {"name": "web", "pct_of_profile": 10.0},
            {"name": "web", "pct_of_profile": 30.0},
        ],
    }
    with pytest.raises(
        ValueError, match="Duplicate Boundary row 'web' in comparison input."
    ):
        compare_json(boundary_report, dict(boundary_report))


def test_clankerprof_attributable_overflow_fails_closed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    builder = PprofFixtureBuilder.create()
    scope_fn = builder.function("ScopeFn", "/srv/app/scope.py")
    pos_leaf = builder.function("PosLeaf", "/srv/app/pos.py")
    neg_leaf = builder.function("NegLeaf", "/srv/app/neg.py")
    scope_loc = builder.location(scope_fn)
    builder.sample((builder.location(pos_leaf), scope_loc), 110)
    builder.sample((builder.location(neg_leaf), scope_loc), -10)
    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(builder.encode())
    config_path = tmp_path / "scopes.yml"
    config_path.write_text(
        'cost_kind:\n  Pos: "name_eq:PosLeaf"\n  Neg: "name_eq:NegLeaf"\n'
        "scope:\n  - function: ScopeFn\n"
        '    rollup:\n      Positive: ["Pos"]\n      Negative: ["Neg"]\n'
        "    attributables:\n      huge: 1.7e308\n",
        encoding="utf-8",
    )
    # 1.7e308 is a finite, valid input; scaling by the 110% positive bucket
    # overflows to infinity and must fail closed, naming the metric.
    exit_code = clankerprof_main(
        ["scopes", "--profile", str(profile_path), "--config", str(config_path)]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == "Attributable estimate for 'huge' is not finite."


def _signed_target_profile(tmp_path: Path) -> tuple[Path, Path]:
    builder = PprofFixtureBuilder.create()
    t_fn = builder.function("T", "/app/t.py")
    pos_leaf = builder.function("PosLeaf", "/srv/app/pos.py")
    neg_leaf = builder.function("NegLeaf", "/srv/app/neg.py")
    t_loc = builder.location(t_fn)
    builder.sample((builder.location(pos_leaf), t_loc), 110)
    builder.sample((builder.location(neg_leaf), t_loc), -10)
    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(builder.encode())
    config_path = tmp_path / "targets.json"
    config_path.write_text(
        json.dumps({"T": {"Positive": "pos.py", "Negative": "neg.py"}}),
        encoding="utf-8",
    )
    return profile_path, config_path


def test_clankerprof_target_attributable_overflow_fails_closed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Targets twin of the scope guard: a finite metric scaled by the 110%
    # category share overflows and must fail closed in every CSV layout.
    monkeypatch.chdir(tmp_path)
    profile_path, config_path = _signed_target_profile(tmp_path)
    attrs_path = tmp_path / "attrs.json"
    attrs_path.write_text(json.dumps({"huge": {"T": 1.7e308}}), encoding="utf-8")
    base = [
        "targets",
        "--profile",
        str(profile_path),
        "--config",
        str(config_path),
        "--cpu-attributables",
        str(attrs_path),
    ]
    for extra in (
        ["--format", "csv"],
        ["--format", "simple-csv"],
        ["--format", "csv", "--target-csv-layout", "compat", "--output", "x.csv"],
    ):
        exit_code = clankerprof_main([*base, *extra])
        assert exit_code == 2
        envelope = _error_envelope(capsys)
        assert envelope["error"] == "Attributable estimate for 'huge' is not finite."

    # Non-finite at load (1e309 parses to inf in Python): rejected before any
    # scaling, matching Rust's parse-time rejection outcome (exit 2).
    attrs_path.write_text('{"huge": {"T": 1e309}}', encoding="utf-8")
    exit_code = clankerprof_main([*base, "--format", "csv"])
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == "Attributable estimate for 'huge' is not finite."


def test_clankerprof_zero_total_targets_render_without_division_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Valid signed samples cancelling to zero previously crashed the CSV
    # renderers with ZeroDivisionError; every pct over a zero total is 0.
    builder = PprofFixtureBuilder.create()
    t_fn = builder.function("T", "/app/t.py")
    pos_leaf = builder.function("PosLeaf", "/srv/app/pos.py")
    neg_leaf = builder.function("NegLeaf", "/srv/app/neg.py")
    t_loc = builder.location(t_fn)
    builder.sample((builder.location(pos_leaf), t_loc), 10)
    builder.sample((builder.location(neg_leaf), t_loc), -10)
    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(builder.encode())
    config_path = tmp_path / "targets.json"
    config_path.write_text(
        json.dumps({"T": {"Pos": "pos.py", "Neg": "neg.py"}}),
        encoding="utf-8",
    )
    base = ["targets", "--profile", str(profile_path), "--config", str(config_path)]
    for fmt in ("csv", "simple-csv", "text"):
        exit_code = clankerprof_main([*base, "--format", fmt])
        assert exit_code == 0
        output = capsys.readouterr().out
        assert "inf" not in output and "NaN" not in output
        if fmt == "text":
            # The TOTAL row must not claim 100% of a zero total.
            assert "0.00%" in output and "100.00%" not in output


def test_clankerprof_simple_csv_renders_negative_categories(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The simplified noise gate is magnitude-aware: |pct| < 0.1 is omitted,
    # so a material negative category must render (signed data rule).
    monkeypatch.chdir(tmp_path)
    profile_path, config_path = _signed_target_profile(tmp_path)
    base = ["targets", "--profile", str(profile_path), "--config", str(config_path)]
    exit_code = clankerprof_main([*base, "--format", "simple-csv"])
    assert exit_code == 0
    output = capsys.readouterr().out
    assert "T,Negative,-10.0" in output

    exit_code = clankerprof_main(
        [*base, "--format", "csv", "--target-csv-layout", "compat", "--output", "x.csv"]
    )
    assert exit_code == 0
    capsys.readouterr()
    simplified_csv = (tmp_path / "output" / "x.csv").read_text(encoding="utf-8")
    assert '"T","Negative",-10.0' in simplified_csv


def test_clankerprof_caller_selection_scans_past_deep_native_runs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The first eligible application caller wins at ANY depth (an arbitrary
    # nine-frame window used to fall back to the first native frame); the
    # immediate caller remains the fallback only when no frame is eligible.
    def build(native_frames: int, with_app_caller: bool) -> Path:
        builder = PprofFixtureBuilder.create()
        stack = [builder.location(builder.function("Leaf", "<native>"))]
        for index in range(native_frames):
            stack.append(
                builder.location(builder.function(f"Native{index + 1}", "<native>"))
            )
        if with_app_caller:
            stack.append(
                builder.location(builder.function("AppCaller", "/app/caller.py"))
            )
        # The parent target is native too, so the fallback case genuinely has
        # no eligible application frame anywhere in the stack.
        parent_filename = "/app/t.py" if with_app_caller else "<native>"
        stack.append(builder.location(builder.function("T", parent_filename)))
        builder.sample(tuple(stack), 100)
        profile_path = tmp_path / f"profile_{native_frames}_{with_app_caller}.pb"
        profile_path.write_bytes(builder.encode())
        return profile_path

    deep = build(9, with_app_caller=True)
    exit_code = clankerprof_main(
        ["targets", "--profile", str(deep), "--target", "T", "--format", "simple-csv"]
    )
    assert exit_code == 0
    assert "AppCaller (100.0%)" in capsys.readouterr().out

    no_app = build(2, with_app_caller=False)
    exit_code = clankerprof_main(
        ["targets", "--profile", str(no_app), "--target", "T", "--format", "simple-csv"]
    )
    assert exit_code == 0
    assert "Native1 (100.0%)" in capsys.readouterr().out


def test_clankerprof_pseudo_slices_render_negative_aggregates(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    builder = PprofFixtureBuilder.create()
    marking = builder.function("(marking)", "")
    builder.sample((builder.location(marking),), -10)
    gc_path = tmp_path / "gc_neg.pb"
    gc_path.write_bytes(builder.encode())
    assert clankerprof_main(["slices", "--profile", str(gc_path)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["gc"] == {"pct": 100.0, "time_ns": -10}

    builder = PprofFixtureBuilder.create()
    leaf = builder.function("Leaf", "/srv/app/leaf.py")
    builder.sample((builder.location(leaf),), -10)
    collapse_path = tmp_path / "collapse_neg.pb"
    collapse_path.write_bytes(builder.encode())
    exit_code = clankerprof_main(
        [
            "slices",
            "--profile",
            str(collapse_path),
            "--collapse",
            "path:/srv/app/leaf.py",
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["uncollapsible"]["time_ns"] == -10


def test_clankerprof_config_string_fields_fail_closed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    builder = PprofFixtureBuilder.create()
    leaf = builder.function("work", "/srv/123/file.py")
    builder.sample((builder.location(leaf),), 7)
    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(builder.encode())

    slices_path = tmp_path / "slices.yml"
    slices_path.write_text(
        "slices:\n  - name: numeric\n    paths: [123]\n"
        "  - name: fallback\n    default: true\n",
        encoding="utf-8",
    )
    exit_code = clankerprof_main(
        ["slices", "--profile", str(profile_path), "--slices", str(slices_path)]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == "Slice paths values must be strings."

    # `default` must be a YAML boolean: truthiness (`1`, `"yes"`) diverged
    # from Rust's as_bool, observably flipping which slice is the default.
    for bad_default in ("1", '"yes"'):
        default_path = tmp_path / "slices_default.yml"
        default_path.write_text(
            f"slices:\n  - name: catch\n    default: {bad_default}\n",
            encoding="utf-8",
        )
        exit_code = clankerprof_main(
            ["slices", "--profile", str(profile_path), "--slices", str(default_path)]
        )
        assert exit_code == 2
        envelope = _error_envelope(capsys)
        assert envelope["error"] == "Slice default must be a boolean."

    numeric_config = tmp_path / "targets_numeric.json"
    numeric_config.write_text('{"T": {"Numeric": 123}}', encoding="utf-8")
    exit_code = clankerprof_main(
        [
            "targets",
            "--profile",
            str(profile_path),
            "--config",
            str(numeric_config),
            "--format",
            "json",
        ]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == "Target config pattern for Numeric must be a string."

    rules_path = tmp_path / "rules.yml"
    rules_path.write_text(
        "schema_version: clankerprof.runtime_rules.v1\nname: strictness\n"
        "native_rules:\n  - category: Hit\n    name_contains:\n      - null\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "targets.json"
    config_path.write_text('{"T": {"App": "path:/srv"}}', encoding="utf-8")
    exit_code = clankerprof_main(
        [
            "targets",
            "--profile",
            str(profile_path),
            "--config",
            str(config_path),
            "--runtime-rules",
            str(rules_path),
        ]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert (
        envelope["error"] == "Runtime rule field name_contains entries must be strings."
    )


def test_clankerprof_compare_threshold_flags_use_strict_grammar(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report_path = tmp_path / "report.json"
    report_path.write_text(
        json.dumps(_round3_slice_report([{"name": "hot", "pct": 10.0}])),
        encoding="utf-8",
    )
    for spelling in ("1_0", " 2 ", "nan", "1e999"):
        exit_code = clankerprof_main(
            [
                "compare",
                "--before",
                str(report_path),
                "--after",
                str(report_path),
                "--threshold-abs",
                spelling,
            ]
        )
        assert exit_code == 2, spelling
        envelope = _error_envelope(capsys)
        assert (
            envelope["error"]
            == "Compare thresholds must be finite, non-negative numbers."
        )
    # Negative thresholds would gate identical reports as regressions (0 > -1).
    exit_code = clankerprof_main(
        [
            "compare",
            "--before",
            str(report_path),
            "--after",
            str(report_path),
            "--threshold-abs=-1",
        ]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert (
        envelope["error"] == "Compare thresholds must be finite, non-negative numbers."
    )
    exit_code = clankerprof_main(
        [
            "compare",
            "--before",
            str(report_path),
            "--after",
            str(report_path),
            "--threshold-abs",
            "2.5",
        ]
    )
    assert exit_code == 0


def test_clankerprof_compare_rejects_present_null_row_arrays() -> None:
    # A present null must not read as an absent array: nulling out `frames`/
    # `buckets` would turn a real regression into an apparent removal.
    good = _round3_slice_report([{"name": "hot", "pct": 10.0, "frames": []}])
    nulled = _round3_slice_report([{"name": "hot", "pct": 10.0, "frames": None}])
    with pytest.raises(ValueError, match=r"Slice field 'frames' must be an array\."):
        compare_slice_json(good, nulled)
    boundary_nulled: dict[str, object] = {
        "tool": "clankerprof_boundaries",
        "summary": {"total_time_ns": 100},
        "boundaries": [{"name": "B", "pct_of_profile": 40.0, "buckets": None}],
    }
    with pytest.raises(
        ValueError, match=r"Boundary field 'buckets' must be an array\."
    ):
        compare_boundary_json(boundary_nulled, boundary_nulled)


def test_clankerprof_json_inputs_reject_duplicate_member_names(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from clankerprof.jsonio import parse_strict_json

    # Duplicate members are last-wins in stdlib parsers, so the same multiset
    # of members flips the compare gate with ordering — the JSON-member-level
    # twin of the duplicate-row and YAML duplicate-key rules.
    with pytest.raises(ValueError, match='duplicate entry with key "a"'):
        parse_strict_json('{"a": 1, "a": 2}')
    with pytest.raises(ValueError, match='duplicate entry with key "pct"'):
        parse_strict_json('{"rows": [{"pct": 30.0, "pct": 10.0}]}')

    before_path = tmp_path / "before.json"
    before_path.write_text(
        json.dumps(_round3_slice_report([{"name": "A", "pct": 10.0}])),
        encoding="utf-8",
    )
    for ordering in ('"pct": 30.0, "pct": 10.0', '"pct": 10.0, "pct": 30.0'):
        after_path = tmp_path / "after.json"
        after_path.write_text(
            '{"tool": "clankerprof_slices", "summary": {"total_time_ns": 100}, '
            '"slices": [{"name": "A", ' + ordering + "}]}",
            encoding="utf-8",
        )
        exit_code = clankerprof_main(
            ["compare", "--before", str(before_path), "--after", str(after_path)]
        )
        assert exit_code == 2, ordering
        envelope = _error_envelope(capsys)
        assert 'duplicate entry with key "pct"' in cast(str, envelope["error"])


def test_clankerprof_compare_derived_values_fail_closed_on_overflow() -> None:
    # Finite inputs whose sums or deltas overflow must fail closed with the
    # shared typed message, never serialize an uncontracted null.
    before = _round3_slice_report([{"name": "A", "pct": 10.0, "frames": []}])
    after = _round3_slice_report(
        [
            {
                "name": "A",
                "pct": 10.0,
                "frames": [
                    {"function": "f", "pct": 1e308},
                    {"function": "f", "pct": 1e308},
                ],
            }
        ]
    )
    with pytest.raises(ValueError, match=r"Compare values for 'f' are not finite\."):
        compare_slice_json(before, after)
    low = _round3_slice_report([{"name": "A", "pct": -1e308}])
    high = _round3_slice_report([{"name": "A", "pct": 1e308}])
    with pytest.raises(ValueError, match=r"Compare values for 'A' are not finite\."):
        compare_slice_json(low, high)


def _minimal_v2_facts(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": "clankerprof.sample_facts.v2",
        "tool": "clankerprof_facts",
        "profile": {
            "value_types": [],
            "period_type": None,
            "period": 0,
            "default_sample_type": "",
            "primary_value_index": 0,
        },
        "summary": {
            "sample_count": 0,
            "empty_sample_count": 0,
            "non_empty_sample_count": 0,
            "total_primary_value": 0,
        },
        "strings": [],
        "frames": [],
        "samples": [],
    }
    payload.update(overrides)
    return payload


def test_clankerprof_recursion_limit_envelopes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    facts_path = tmp_path / "facts.json"
    facts_path.write_text(json.dumps(_minimal_v2_facts()), encoding="utf-8")

    # YAML alias cycle: PyYAML constructs a cyclic graph; the metadata walk
    # enforces serde_yaml's 128-level limit (its parse-time position suffix
    # is engine-specific detail).
    cycle_path = tmp_path / "cycle.yml"
    cycle_path.write_text(
        "slices:\n  - name: app\n    metadata: &a\n      x: *a\n", encoding="utf-8"
    )
    exit_code = clankerprof_main(
        ["slices", "--facts", str(facts_path), "--slices", str(cycle_path)]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert cast(str, envelope["error"]).startswith("recursion limit exceeded")

    # Deep JSON: serde_json's fixed limit is 128; the pre-scan mirrors its
    # reported position exactly (pinned byte-for-byte by the parity suite).
    deep_path = tmp_path / "deep.json"
    deep_path.write_text("[" * 1100 + "]" * 1100, encoding="utf-8")
    exit_code = clankerprof_main(
        ["targets", "--facts", str(deep_path), "--target", "X"]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == "recursion limit exceeded at line 1 column 128"

    # 129..~1000 band: previously parsed in Python while Rust errored.
    band_path = tmp_path / "band.json"
    band_path.write_text("[" * 300 + "]" * 300, encoding="utf-8")
    exit_code = clankerprof_main(
        ["targets", "--facts", str(band_path), "--target", "X"]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == "recursion limit exceeded at line 1 column 128"


def test_clankerprof_duplicate_slice_names_rejected(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    facts_path = tmp_path / "facts.json"
    facts_path.write_text(json.dumps(_minimal_v2_facts()), encoding="utf-8")
    slices_path = tmp_path / "slices.yml"
    slices_path.write_text(
        "slices:\n"
        "  - name: App\n    paths: [/app]\n"
        "  - name: App\n    paths: [/other]\n",
        encoding="utf-8",
    )
    exit_code = clankerprof_main(
        ["slices", "--facts", str(facts_path), "--slices", str(slices_path)]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == (
        "Slice config declares duplicate slice name: App. "
        "Each slice name may be defined once."
    )


def test_clankerprof_reserved_pseudo_slice_names_rejected(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A user slice under a pseudo name would be attributed and then stripped
    # at render, reporting matched time with no owning row.
    facts_path = tmp_path / "facts.json"
    facts_path.write_text(json.dumps(_minimal_v2_facts()), encoding="utf-8")
    for reserved in ("(all)", "(gc)", "(uncollapsible)"):
        slices_path = tmp_path / "slices.yml"
        slices_path.write_text(
            f'slices:\n  - name: "{reserved}"\n    paths: [/app]\n',
            encoding="utf-8",
        )
        exit_code = clankerprof_main(
            ["slices", "--facts", str(facts_path), "--slices", str(slices_path)]
        )
        assert exit_code == 2
        envelope = _error_envelope(capsys)
        assert envelope["error"] == (
            f"Slice config declares reserved pseudo-slice name: {reserved}. "
            "The names (all), (gc) and (uncollapsible) are reserved for "
            "analyzer pseudo-outputs."
        )


def test_clankerprof_zero_sum_filtered_slices_use_zero_percentages(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Percentages are shares of matching time; when the filtered signed
    # samples cancel to exactly zero the zero arm renders 0 — never a
    # fallback to the unrelated whole-profile total.
    builder = PprofFixtureBuilder.create()
    builder.sample((builder.location(builder.function("match_a", "/a/one.rb")),), 10)
    builder.sample((builder.location(builder.function("match_b", "/b/two.rb")),), -10)
    builder.sample((builder.location(builder.function("other_c", "/c/three.rb")),), 5)
    profile_path = tmp_path / "cancel.pb"
    profile_path.write_bytes(builder.encode())
    slices_path = tmp_path / "slices.yml"
    slices_path.write_text(
        "slices:\n"
        "  - name: A\n    paths: [/a/**]\n"
        "  - name: B\n    paths: [/b/**]\n"
        "  - name: default\n    default: true\n",
        encoding="utf-8",
    )
    argv = [
        "slices",
        "--profile",
        str(profile_path),
        "--slices",
        str(slices_path),
        "--filter",
        "name:match",
    ]
    assert clankerprof_main(argv) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"] == {
        "matching_pct": 0.0,
        "matching_time_ns": 0,
        "total_time_ns": 5,
    }
    rows = {
        item["name"]: (item["time_ns"], item["pct"], [f["pct"] for f in item["frames"]])
        for item in payload["slices"]
    }
    # Signed time_ns is preserved; every dependent pct is integer 0.
    assert rows == {"A": (10, 0, [0]), "B": (-10, 0, [0])}

    # %-threshold selection compares against the rendered 0 percentages:
    # thresholds <= 0 keep every row (0 >= 0 and 0 >= -1), never deleting
    # signed rows through a nonzero-total short-circuit; positive thresholds
    # still drop them all (0 >= 1 is false).
    threshold_cases: list[tuple[str, set[str]]] = [
        ("0%", {"A", "B"}),
        ("-1%", {"A", "B"}),
        ("1%", set()),
    ]
    for threshold, expected in threshold_cases:
        assert clankerprof_main([*argv, f"--by-slice={threshold}"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert {item["name"] for item in payload["slices"]} == expected, threshold


def test_clankerprof_zero_total_simple_csv_keeps_signed_rows(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Under a zero parent total every share renders as 0, so the simplified
    # noise gate may omit only exactly-zero rows; signed rows keep rendering.
    builder = PprofFixtureBuilder.create()
    parent = builder.function("T", "/app/t.py")
    builder.sample(
        (
            builder.location(builder.function("PosLeaf", "/app/pos.py")),
            builder.location(parent),
        ),
        10,
    )
    builder.sample(
        (
            builder.location(builder.function("NegLeaf", "/app/neg.py")),
            builder.location(parent),
        ),
        -10,
    )
    profile_path = tmp_path / "cancel.pb"
    profile_path.write_bytes(builder.encode())
    config_path = tmp_path / "targets.json"
    config_path.write_text(
        json.dumps({"T": {"Pos": "pos.py", "Neg": "neg.py"}}), encoding="utf-8"
    )
    assert (
        clankerprof_main(
            [
                "targets",
                "--profile",
                str(profile_path),
                "--config",
                str(config_path),
                "--format",
                "simple-csv",
            ]
        )
        == 0
    )
    lines = capsys.readouterr().out.splitlines()
    categories = {line.split(",")[1] for line in lines[1:]}
    assert {"Pos", "Neg"} <= categories

    # Negative rows also render at any magnitude under a nonzero total.
    builder = PprofFixtureBuilder.create()
    parent = builder.function("T", "/app/t.py")
    builder.sample(
        (
            builder.location(builder.function("PosLeaf", "/app/pos.py")),
            builder.location(parent),
        ),
        100000,
    )
    builder.sample(
        (
            builder.location(builder.function("NegLeaf", "/app/neg.py")),
            builder.location(parent),
        ),
        -10,
    )
    tiny_path = tmp_path / "tiny.pb"
    tiny_path.write_bytes(builder.encode())
    assert (
        clankerprof_main(
            [
                "targets",
                "--profile",
                str(tiny_path),
                "--config",
                str(config_path),
                "--format",
                "simple-csv",
            ]
        )
        == 0
    )
    lines = capsys.readouterr().out.splitlines()
    categories = {line.split(",")[1] for line in lines[1:]}
    assert "Neg" in categories


def test_clankerprof_attribute_targets_cannot_use_reserved_pseudo_slices(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    builder = PprofFixtureBuilder.create()
    builder.sample((builder.location(builder.function("Leaf", "/app/leaf.py")),), 10)
    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(builder.encode())
    slices_path = tmp_path / "slices.yml"
    slices_path.write_text(
        "slices:\n  - name: App\n    paths: [/app/*]\n", encoding="utf-8"
    )
    base = ["slices", "--profile", str(profile_path), "--slices", str(slices_path)]

    # The virtual-slice opt-in waives only the must-name-a-configured-slice
    # rule; a pseudo-slice target would be attributed then stripped at render.
    for name in ("(all)", "(gc)", "(uncollapsible)"):
        exit_code = clankerprof_main(
            [
                *base,
                "--attribute",
                f"name:Leaf,to:{name}",
                "--allow-virtual-attribute-slices",
            ]
        )
        assert exit_code == 2
        envelope = _error_envelope(capsys)
        assert envelope["error"] == (
            f"Attribute target names reserved pseudo-slice name: {name}. "
            "The names (all), (gc) and (uncollapsible) are reserved for "
            "analyzer pseudo-outputs."
        )

    # Empty predicate keys/values would substring-match every frame.
    for raw in ("name:,to:App", ":x,to:App"):
        exit_code = clankerprof_main([*base, "--attribute", raw])
        assert exit_code == 2
        envelope = _error_envelope(capsys)
        assert envelope["error"] == (
            f"Attribute rule filter must be '<key>:<value>': {raw}"
        )


def test_clankerprof_facts_rejects_out_of_range_primary_value_index(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    builder = PprofFixtureBuilder.create(
        sample_types=(("samples", "count"), ("cpu", "nanoseconds")),
        default_sample_type="cpu",
    )
    builder.sample(
        (builder.location(builder.function("Leaf", "/app/leaf.py")),), (1, 100)
    )
    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(builder.encode())
    facts_path = tmp_path / "facts.json"
    assert (
        clankerprof_main(
            ["facts", "--profile", str(profile_path), "--output", str(facts_path)]
        )
        == 0
    )
    capsys.readouterr()
    payload = json.loads(facts_path.read_text(encoding="utf-8"))
    assert payload["profile"]["primary_value_index"] == 1

    # No selection rule can produce an index outside the declared types; the
    # per-sample values[0] fallback must not silently select the wrong metric.
    payload["profile"]["primary_value_index"] = 99
    del payload["summary"]
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(payload), encoding="utf-8")
    exit_code = clankerprof_main(
        ["targets", "--facts", str(bad_path), "--target", "Leaf"]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == (
        "Sample facts primary_value_index 99 is out of range for 2 declared "
        "value types."
    )


def test_clankerprof_scope_entries_reject_unknown_keys(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    builder = PprofFixtureBuilder.create()
    builder.sample(
        (
            builder.location(builder.function("Block", "/app/block.py")),
            builder.location(builder.function("S", "/app/s.py")),
        ),
        10,
    )
    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(builder.encode())
    config_path = tmp_path / "scopes.yml"
    config_path.write_text(
        'cost_kind:\n  AppWork: "path:app/**"\n'
        "scope:\n"
        "  - label: Audited\n"
        "    function: S\n"
        '    exclude_descendents: "name_eq:Block"\n',
        encoding="utf-8",
    )
    exit_code = clankerprof_main(
        ["scopes", "--profile", str(profile_path), "--config", str(config_path)]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    # A typo must never silently disable its rule.
    assert envelope["error"] == "Unknown scope field: exclude_descendents."


def test_clankerprof_facts_profile_metadata_strictness(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cases: list[tuple[dict[str, Any], str]] = []
    missing = _minimal_v2_facts()
    del missing["profile"]["primary_value_index"]
    cases.append(
        (missing, "Sample facts payload missing required key: 'primary_value_index'.")
    )
    bool_type = _minimal_v2_facts()
    bool_type["profile"]["value_types"] = [{"type": True, "unit": 7}]
    cases.append((bool_type, "Sample facts value type type must be a string."))
    bool_period = _minimal_v2_facts()
    bool_period["profile"]["period_type"] = {"type": False, "unit": 8}
    cases.append((bool_period, "Sample facts value type type must be a string."))
    bool_default = _minimal_v2_facts()
    bool_default["profile"]["default_sample_type"] = True
    cases.append(
        (bool_default, "Sample facts profile default_sample_type must be a string.")
    )
    for payload, message in cases:
        facts_path = tmp_path / "facts.json"
        facts_path.write_text(json.dumps(payload), encoding="utf-8")
        exit_code = clankerprof_main(
            ["targets", "--facts", str(facts_path), "--target", "X"]
        )
        assert exit_code == 2
        envelope = _error_envelope(capsys)
        assert envelope["error"] == message


def test_clankerprof_aggregation_keys_use_tuple_identity(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # (A, B\0C) and (A\0B, C) collide under "name\0filename" string keys.
    nul = "\x00"
    facts = _minimal_v2_facts(
        strings=["A", f"B{nul}C", f"A{nul}B", "C"],
        frames=[[1, 1, 0, 1, 0, False], [2, 2, 2, 3, 0, False]],
        samples=[
            {"sample_index": 0, "values": [10], "location_ids": [1], "stack": [0]},
            {"sample_index": 1, "values": [20], "location_ids": [2], "stack": [1]},
        ],
        summary={
            "sample_count": 2,
            "empty_sample_count": 0,
            "non_empty_sample_count": 2,
            "total_primary_value": 30,
        },
    )
    facts_path = tmp_path / "facts.json"
    facts_path.write_text(json.dumps(facts), encoding="utf-8")
    exit_code = clankerprof_main(["slices", "--facts", str(facts_path)])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    frames = [
        (frame["function"], frame["filename"], frame["time_ns"])
        for item in payload["slices"]
        for frame in item["frames"]
    ]
    assert sorted(frames) == [("A", f"B{nul}C", 10), (f"A{nul}B", "C", 20)]


def test_clankerprof_decoder_rejects_field_zero_and_invalid_utf8(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    field_zero = tmp_path / "field0.pb"
    field_zero.write_bytes(b"\x00\x00")
    exit_code = clankerprof_main(["facts", "--profile", str(field_zero)])
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == "Illegal protobuf field number 0."

    bad_utf8 = tmp_path / "badutf8.pb"
    bad_utf8.write_bytes(b"\x32\x01\xff")
    exit_code = clankerprof_main(["facts", "--profile", str(bad_utf8)])
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == "Invalid UTF-8 in pprof string table."


def test_clankerprof_core_class_csv_bare_cr_is_a_record_break(
    tmp_path: Path,
) -> None:
    # Verified non-divergence (R5-12): the file loader's newline="" open
    # splits records on bare \r exactly like the Rust whole-payload scanner.
    from clankerprof.categorize import load_ruby_core_classes

    csv_path = tmp_path / "core.csv"
    csv_path.write_bytes(b"Array\rExtra\nOther\n")
    assert load_ruby_core_classes(csv_path) == frozenset({"Array", "Extra", "Other"})


def test_clankerprof_yaml_explicit_tags_follow_serde_semantics() -> None:
    import re

    from clankerprof.jsonio import parse_strict_yaml

    # Global tags are ignored in favor of the underlying node, exactly as
    # serde_yaml parses them (pinned against the engine by the Rust
    # yaml_scalar_semantics tests and the cross-language parity suite).
    assert parse_strict_yaml("x: !!binary SGVsbG8=") == {"x": "SGVsbG8="}
    assert parse_strict_yaml("x: !!set {a: null, b: null}") == {
        "x": {"a": None, "b": None}
    }
    assert parse_strict_yaml("x: !!timestamp 2026-01-01") == {"x": "2026-01-01"}
    assert parse_strict_yaml("x: !!omap [{a: 1}]") == {"x": [{"a": 1}]}
    assert parse_strict_yaml("x: !!str [1, 2]") == {"x": [1, 2]}
    assert parse_strict_yaml("x: !!python/name:os.system ''") == {"x": ""}
    assert parse_strict_yaml("x: !<tag:example.com,2000:foo> bar") == {"x": "bar"}

    # Typed core tags apply the strict scalar grammars (serde message core).
    for doc, expected_error in (
        ("x: !!int 1_0", 'invalid value: string "1_0", expected an integer'),
        ("x: !!float inf", 'invalid value: string "inf", expected a float'),
        ("x: !!bool yes", 'invalid value: string "yes", expected a boolean'),
        ("x: !!null x", 'invalid value: string "x", expected null'),
    ):
        with pytest.raises(ValueError, match=re.escape(expected_error)):
            parse_strict_yaml(doc)
    assert parse_strict_yaml("x: !!float 5") == {"x": 5.0}
    assert parse_strict_yaml("x: !!int 0x1F") == {"x": 31}

    # Local tags are rejected with the message shared with Rust's walk;
    # strict mapping rules still apply inside tag-ignored collections.
    with pytest.raises(
        ValueError, match="YAML local tags are not supported in clankerprof inputs."
    ):
        parse_strict_yaml("x: !foo bar")
    with pytest.raises(ValueError, match='duplicate entry with key "a"'):
        parse_strict_yaml("x: !!set {a: null, a: null}")


def test_clankerprof_yaml_merge_keys_rejected(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import re

    from clankerprof.jsonio import YAML_MERGE_KEY_MESSAGE, parse_strict_yaml

    # PyYAML would expand `<<` while serde_yaml keeps it as an ordinary key,
    # silently changing slice ownership; both engines now fail closed. The
    # quoted spelling is indistinguishable from a merge key after serde's
    # parse, so it is rejected too, as is the explicit !!merge tag.
    for doc in (
        'defaults: &defaults\n  paths: ["/a"]\nslices:\n  - name: A\n    <<: *defaults\n',
        'a: 1\n"<<": 2\n',
        'defaults: &defaults\n  paths: ["/a"]\nslices:\n  - name: A\n    !!merge x: *defaults\n',
    ):
        with pytest.raises(ValueError, match=re.escape(YAML_MERGE_KEY_MESSAGE)):
            parse_strict_yaml(doc)

    builder = PprofFixtureBuilder.create()
    builder.sample((builder.location(builder.function("work", "/a/x.py")),), 7)
    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(builder.encode())
    slices_path = tmp_path / "slices.yml"
    slices_path.write_text(
        'defaults: &defaults\n  paths: ["/a"]\nslices:\n  - name: A\n    <<: *defaults\n',
        encoding="utf-8",
    )
    exit_code = clankerprof_main(
        ["slices", "--profile", str(profile_path), "--slices", str(slices_path)]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == YAML_MERGE_KEY_MESSAGE


def test_clankerprof_json_and_yaml_inputs_reject_lone_surrogates() -> None:
    import re

    from clankerprof.jsonio import parse_strict_json, parse_strict_yaml

    # serde_json cannot represent unpaired UTF-16 surrogates; message cores
    # mirror serde's two distinct errors (probed empirically).
    for doc, core in (
        ('{"a": "\\ud800"}', "unexpected end of hex escape"),
        ('{"a": "\\ud800x"}', "unexpected end of hex escape"),
        ('{"a": "\\ud800\\n"}', "unexpected end of hex escape"),
        ('{"a": "\\ud800\\u0041"}', "lone leading surrogate in hex escape"),
        ('{"a": "\\ud800\\ud800"}', "lone leading surrogate in hex escape"),
        ('{"a": "\\udc00"}', "lone leading surrogate in hex escape"),
    ):
        with pytest.raises(ValueError, match=re.escape(core)):
            parse_strict_json(doc)
    # Valid astral pairs keep parsing in both engines.
    assert parse_strict_json('{"a": "\\ud83d\\ude00"}') == {"a": "\U0001f600"}

    # YAML never combines surrogate halves: PyYAML constructs two lone
    # surrogates from a "pair" of \u escapes and serde_yaml rejects any
    # \u escape in the surrogate range, so BOTH spellings fail in both
    # engines; the 8-hex \U form is the supported astral spelling.
    for doc in ('name: "s\\ud800"', 'name: "s\\ud83d\\ude00"'):
        with pytest.raises(
            ValueError, match="found invalid Unicode character escape code"
        ):
            parse_strict_yaml(doc)
    assert parse_strict_yaml('name: "s\\U0001F600"') == {"name": "s\U0001f600"}


def test_clankerprof_core_class_csv_accepts_large_fields(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The csv module's default 131072-byte field cap is a Python-side guard,
    # not a dialect property; Rust's scanner is unbounded.
    builder = PprofFixtureBuilder.create()
    leaf = builder.location(builder.function("child", "<cfunc>"))
    parent = builder.location(builder.function("parent", "/srv/app/p.rb"))
    builder.sample((leaf, parent), 1)
    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(builder.encode())
    core_path = tmp_path / "big.csv"
    core_path.write_text("A" * 131073 + "\n", encoding="utf-8")
    exit_code = clankerprof_main(
        [
            "targets",
            "--profile",
            str(profile_path),
            "--target",
            "parent",
            "--runtime",
            "ruby",
            "--core-classes",
            str(core_path),
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["tool"] == "clankerprof_targets"


def test_clankerprof_scope_config_slices_must_be_string(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    builder = PprofFixtureBuilder.create()
    leaf = builder.location(builder.function("Leaf", "/srv/app/leaf.py"))
    parent = builder.location(builder.function("T", "/srv/app/t.py"))
    builder.sample((leaf, parent), 7)
    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(builder.encode())
    for bad_slices in ("slices: 123", "slices: [a]"):
        config_path = tmp_path / "scopes.yml"
        config_path.write_text(
            f'{bad_slices}\ncost_kind:\n  AppWork: "name:Leaf"\nscope:\n  - function: T\n',
            encoding="utf-8",
        )
        exit_code = clankerprof_main(
            ["scopes", "--profile", str(profile_path), "--config", str(config_path)]
        )
        assert exit_code == 2
        envelope = _error_envelope(capsys)
        assert envelope["error"] == "Boundary config slices must be a string path."


def _cluster_w_zero_sum_profile() -> bytes:
    builder = PprofFixtureBuilder.create()
    scope = builder.location(builder.function("S", "/srv/app/s.py"))
    pos = builder.location(builder.function("Pos", "/srv/app/pos.py"))
    neg = builder.location(builder.function("Neg", "/srv/app/neg.py"))
    other = builder.location(builder.function("Unrelated", "/srv/app/u.py"))
    builder.sample((pos, scope), 10)
    builder.sample((neg, scope), -10)
    builder.sample((other,), 5)
    return builder.encode()


def test_clankerprof_scope_zero_sum_categories_render_with_signed_children(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(_cluster_w_zero_sum_profile())
    config_path = tmp_path / "scopes.yml"
    config_path.write_text(
        'cost_kind:\n  Work: ["name:Pos", "name:Neg"]\n'
        'scope:\n  - function: S\n    rollup:\n      All: ["Work"]\n',
        encoding="utf-8",
    )
    exit_code = clankerprof_main(
        ["scopes", "--profile", str(profile_path), "--config", str(config_path)]
    )
    assert exit_code == 0
    boundary = json.loads(capsys.readouterr().out)["boundaries"][0]
    # The zero-sum Work category keeps its nonzero signed leaf subtree, so
    # neither the category nor its bucket is erased.
    assert [bucket["name"] for bucket in boundary["buckets"]] == ["All"]
    categories = boundary["buckets"][0]["categories"]
    assert [(row["name"], row["time_ns"]) for row in categories] == [("Work", 0)]
    leaf_functions = categories[0]["leaf_functions"]
    assert leaf_functions["Pos"]["cpu_time"] == 10
    assert leaf_functions["Neg"]["cpu_time"] == -10


def _cluster_w_leaf_profile() -> bytes:
    builder = PprofFixtureBuilder.create()
    leaf = builder.location(builder.function("Leaf", "/srv/app/leaf.py"))
    parent = builder.location(builder.function("T", "/srv/app/t.py"))
    builder.sample((leaf, parent), 7)
    return builder.encode()


def test_clankerprof_scope_slice_predicates_use_effective_ownership(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(_cluster_w_leaf_profile())
    slices_path = tmp_path / "slices.yml"
    slices_path.write_text(
        "slices:\n  - name: A\n    paths: [/srv/app/**]\n"
        "  - name: B\n    paths: [/srv/app/**]\n",
        encoding="utf-8",
    )
    for owner, predicate, expected_domains in (
        ("BOwner", "slice:B", ["Uncategorized"]),
        ("AOwner", "slice:A", ["AOwner"]),
    ):
        config_path = tmp_path / f"scopes-{owner}.yml"
        config_path.write_text(
            f'slices: {slices_path}\nowner:\n  {owner}: "{predicate}"\n'
            "scope:\n  - function: T\n",
            encoding="utf-8",
        )
        exit_code = clankerprof_main(
            ["scopes", "--profile", str(profile_path), "--config", str(config_path)]
        )
        assert exit_code == 0
        boundary = json.loads(capsys.readouterr().out)["boundaries"][0]
        # First-match ownership: definition A owns every /srv/app frame, so
        # slice:B matches nothing and slice:A matches everything.
        assert [domain["name"] for domain in boundary["domains"]] == expected_domains


def test_clankerprof_facts_summary_requires_all_members(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(_cluster_w_leaf_profile())
    facts_path = tmp_path / "facts.json"
    assert (
        clankerprof_main(
            ["facts", "--profile", str(profile_path), "--output", str(facts_path)]
        )
        == 0
    )
    capsys.readouterr()
    payload = cast(dict[str, Any], json.loads(facts_path.read_text(encoding="utf-8")))
    message = (
        "Sample facts summary must contain sample_count, total_primary_value, "
        "empty_sample_count, and non_empty_sample_count."
    )
    for label, summary in (("empty", {}), ("null-member", {"sample_count": None})):
        mutated = dict(payload)
        mutated["summary"] = summary
        bad_path = tmp_path / f"facts-{label}.json"
        bad_path.write_text(json.dumps(mutated), encoding="utf-8")
        exit_code = clankerprof_main(["slices", "--facts", str(bad_path)])
        assert exit_code == 2
        assert _error_envelope(capsys)["error"] == message


def test_clankerprof_scope_config_validates_loaded_slice_definitions(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(_cluster_w_leaf_profile())
    cases = (
        (
            "slices:\n  - name: App\n    paths: [/srv/app/**]\n"
            "  - name: App\n    paths: [/other/**]\n",
            "Slice config declares duplicate slice name: App. "
            "Each slice name may be defined once.",
        ),
        (
            "slices:\n  - name: A\n    default: true\n  - name: B\n    default: true\n",
            "Slice config declares multiple default slices: A, B. "
            "Exactly one slice may set default.",
        ),
        (
            'slices:\n  - name: "(gc)"\n    paths: [/srv/app/**]\n',
            "Slice config declares reserved pseudo-slice name: (gc). "
            "The names (all), (gc) and (uncollapsible) are reserved for "
            "analyzer pseudo-outputs.",
        ),
    )
    for index, (slices_text, message) in enumerate(cases):
        slices_path = tmp_path / f"slices-{index}.yml"
        slices_path.write_text(slices_text, encoding="utf-8")
        config_path = tmp_path / f"scopes-{index}.yml"
        config_path.write_text(
            f'slices: {slices_path}\ncost_kind:\n  Work: "name:Leaf"\n'
            "scope:\n  - function: T\n",
            encoding="utf-8",
        )
        exit_code = clankerprof_main(
            ["scopes", "--profile", str(profile_path), "--config", str(config_path)]
        )
        assert exit_code == 2
        assert _error_envelope(capsys)["error"] == message


def test_clankerprof_slice_filter_rescue_uses_winning_attribute_rule(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(_cluster_w_leaf_profile())
    slices_path = tmp_path / "slices.yml"
    slices_path.write_text(
        "slices:\n  - name: A\n    paths: []\n  - name: B\n    paths: []\n",
        encoding="utf-8",
    )
    base = ["slices", "--profile", str(profile_path), "--slices", str(slices_path)]
    rules = ["--attribute", "<name:Leaf,to:A", "--attribute", "<name:T,to:B"]
    # The first-match winner targets A: filtering for the losing rule's
    # target must reject the sample in both polarities.
    for filter_value, expected in (
        ("slice:B", 0),
        ("slice:A", 7),
        ("!slice:B", 7),
        ("!slice:A", 0),
    ):
        exit_code = clankerprof_main([*base, *rules, "--filter", filter_value])
        assert exit_code == 0
        summary = json.loads(capsys.readouterr().out)["summary"]
        assert summary["matching_time_ns"] == expected, filter_value
    # Swapping rule order flips the winner.
    swapped = ["--attribute", "<name:T,to:B", "--attribute", "<name:Leaf,to:A"]
    exit_code = clankerprof_main([*base, *swapped, "--filter", "slice:B"])
    assert exit_code == 0
    summary = json.loads(capsys.readouterr().out)["summary"]
    assert summary["matching_time_ns"] == 7


def test_clankerprof_facts_primary_index_must_match_selection(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    builder = PprofFixtureBuilder.create(
        sample_types=(("samples", "count"), ("cpu", "nanoseconds")),
        default_sample_type="cpu",
    )
    builder.sample(
        (builder.location(builder.function("Leaf", "/app/leaf.py")),), (1, 100)
    )
    profile_path = tmp_path / "typed.pb"
    profile_path.write_bytes(builder.encode())
    facts_path = tmp_path / "facts.json"
    assert (
        clankerprof_main(
            ["facts", "--profile", str(profile_path), "--output", str(facts_path)]
        )
        == 0
    )
    capsys.readouterr()
    payload = cast(dict[str, Any], json.loads(facts_path.read_text(encoding="utf-8")))
    cast(dict[str, Any], payload["profile"])["primary_value_index"] = 0
    bad_path = tmp_path / "facts-contradictory.json"
    bad_path.write_text(json.dumps(payload), encoding="utf-8")
    exit_code = clankerprof_main(["slices", "--facts", str(bad_path)])
    assert exit_code == 2
    assert _error_envelope(capsys)["error"] == (
        "Sample facts primary_value_index 0 contradicts the declared default "
        "sample type selection (expected 1)."
    )


def test_clankerprof_decoder_skips_balanced_unknown_groups() -> None:
    base = b"\x32\x00\x12\x02\x10\x07"
    plain = decode_profile_bytes(base)
    empty_group = decode_profile_bytes(b"\x7b\x7c" + base)
    nested_group = decode_profile_bytes(b"\x7b\x8b\x01\x8c\x01\x7c" + base)
    assert empty_group.samples == plain.samples
    assert nested_group.samples == plain.samples

    with pytest.raises(PprofDecodeError, match="Unexpected end of protobuf stream"):
        decode_profile_bytes(b"\x7b")
    with pytest.raises(PprofDecodeError, match="Unmatched protobuf group end"):
        decode_profile_bytes(b"\x7c")
    with pytest.raises(PprofDecodeError, match="Mismatched protobuf group end"):
        decode_profile_bytes(b"\x7b\x84\x01")
    with pytest.raises(
        PprofDecodeError, match="group nesting exceeds the supported depth"
    ):
        decode_profile_bytes(b"\x7b" * 200 + b"\x7c")


def test_clankerprof_decoder_merges_repeated_period_type_fields() -> None:
    # period_type split across two field-11 occurrences: {type: 1}, {unit: 2}.
    profile = decode_profile_bytes(
        b"\x32\x00\x32\x03cpu\x32\x0bnanoseconds\x5a\x02\x08\x01\x5a\x02\x10\x02"
    )
    assert profile.period_type is not None
    assert profile.period_type.type_name == "cpu"
    assert profile.period_type.unit == "nanoseconds"


def test_clankerprof_slices_file_requires_top_level_slices_key(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    builder = PprofFixtureBuilder.create()
    leaf = builder.function("work", "/srv/app/leaf.py")
    builder.sample((builder.location(leaf),), 7)
    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(builder.encode())

    for content in (
        "slice:\n  - name: app\n    paths: [/srv/app/**]\n",
        "slices: null\n",
    ):
        slices_path = tmp_path / "slices.yml"
        slices_path.write_text(content, encoding="utf-8")
        exit_code = clankerprof_main(
            ["slices", "--profile", str(profile_path), "--slices", str(slices_path)]
        )
        assert exit_code == 2
        envelope = _error_envelope(capsys)
        assert envelope["error"] == "Slices file must contain a slices array."


def test_clankerprof_empty_path_option_values_are_rejected(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Rust's clap PathBuf parser rejects explicitly-empty values; truthiness
    # guards previously treated them as absent in Python.
    exit_code = clankerprof_main(["slices", "--facts", "x.json", "--output", ""])
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == "--output requires a non-empty path."

    exit_code = clankerprof_main(["targets", "--profile", "", "--target", "T"])
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == "--profile requires a non-empty path."


def test_clankerprof_scope_config_rejects_unknown_top_level_keys(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    builder = PprofFixtureBuilder.create()
    leaf = builder.function("Leaf", "/srv/app/leaf.py")
    parent = builder.function("T", "/srv/parent.py")
    builder.sample((builder.location(leaf), builder.location(parent)), 7)
    profile_path = tmp_path / "profile.pb"
    profile_path.write_bytes(builder.encode())
    config_path = tmp_path / "scopes.yml"
    config_path.write_text(
        'owenr:\n  Intended: "name:Leaf"\nscope:\n  - function: T\n',
        encoding="utf-8",
    )
    exit_code = clankerprof_main(
        ["scopes", "--profile", str(profile_path), "--config", str(config_path)]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == "Unknown scope config field: owenr."


def test_clankerprof_zero_sum_rollups_keep_caller_pair_evidence(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Caller-to-leaf pairs are rendered subtree rows: a category (or domain)
    # whose aggregate and leaf functions cancel must still render when its
    # signed caller pairs are nonzero.
    builder = PprofFixtureBuilder.create()
    leaf = builder.location(builder.function("Leaf", "/x/leaf.rb"))
    caller_a = builder.location(builder.function("CallerA", "/x/ca.rb"))
    caller_b = builder.location(builder.function("CallerB", "/x/cb.rb"))
    boundary = builder.location(builder.function("Boundary", "/x/b.rb"))
    builder.sample((leaf, caller_a, boundary), 10)
    builder.sample((leaf, caller_b, boundary), -10)
    profile_path = tmp_path / "pairs.pb"
    profile_path.write_bytes(builder.encode())
    config_path = tmp_path / "pairs.yml"
    config_path.write_text(
        'cost_kind:\n  Work: "name:Leaf"\nscope:\n  - function: Boundary\n',
        encoding="utf-8",
    )
    exit_code = clankerprof_main(
        ["scopes", "--profile", str(profile_path), "--config", str(config_path)]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    buckets = payload["boundaries"][0]["buckets"]
    assert len(buckets) == 1
    categories = buckets[0]["categories"]
    assert [(c["name"], c["time_ns"]) for c in categories] == [("Work", 0)]
    pairs = {row["pair"]: row["time_ns"] for row in categories[0]["caller_leaf_pairs"]}
    assert pairs == {"CallerA -> Leaf": 10, "CallerB -> Leaf": -10}

    # Domain flavor: per-file caller pairs keep a zero-sum domain rendered.
    builder = PprofFixtureBuilder.create()
    owner = builder.function("Owner", "/own/o.rb")
    leaf_a = builder.location(builder.function("LeafA", "/x/a.rb"))
    leaf_b = builder.location(builder.function("LeafB", "/x/b.rb"))
    owner_loc = builder.location(owner)
    boundary = builder.location(builder.function("Boundary", "/x/bd.rb"))
    builder.sample((leaf_a, owner_loc, boundary), 10)
    builder.sample((leaf_b, owner_loc, boundary), -10)
    profile_path = tmp_path / "domains.pb"
    profile_path.write_bytes(builder.encode())
    config_path = tmp_path / "domains.yml"
    config_path.write_text(
        'cost_kind:\n  Work: "path:/x/**"\nowner:\n  D: "path:/own/**"\n'
        "scope:\n  - function: Boundary\n",
        encoding="utf-8",
    )
    exit_code = clankerprof_main(
        ["scopes", "--profile", str(profile_path), "--config", str(config_path)]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    domains = payload["boundaries"][0]["domains"]
    assert [(d["name"], d["time_ns"]) for d in domains] == [("D", 0)]


def test_clankerprof_core_class_native_routing_is_exclusion_aware(
    tmp_path: Path,
) -> None:
    from clankerprof.categorize import categorize_runtime_frame
    from clankerprof.model import Frame

    def frame(path: str) -> Frame:
        return Frame(
            location_id=1,
            function_id=1,
            name="Object#new",
            filename=path,
            line=1,
            location_is_folded=False,
        )

    pack_path = tmp_path / "pack.yml"
    pack_path.write_text(
        "schema_version: clankerprof.runtime_rules.v1\n"
        "core_native_default_category: Native Core\n"
        "native_path_markers:\n  - /native/\n"
        "native_path_exclude_markers:\n  - /native/app/\n",
        encoding="utf-8",
    )
    rules = runtime_rules_from_file(pack_path, core_classes=["Object"])
    # Markers route core classes natively...
    assert categorize_runtime_frame(frame("/native/object.rb"), rules) == "Native Core"
    # ...but exclusions veto them (previously markers ignored exclude keys).
    assert categorize_runtime_frame(frame("/native/app/object.rb"), rules) is None

    # native_path_patterns deliberately do NOT core-route (they feed the
    # pack's general native detection); packs wanting pattern-style core
    # routing declare the substring as a marker.
    pattern_pack = tmp_path / "pattern-pack.yml"
    pattern_pack.write_text(
        "schema_version: clankerprof.runtime_rules.v1\n"
        "core_native_default_category: Native Core\n"
        "native_path_patterns:\n  - regex:/native/\n",
        encoding="utf-8",
    )
    pattern_rules = runtime_rules_from_file(pattern_pack, core_classes=["Object"])
    assert categorize_runtime_frame(frame("/native/ext.so"), pattern_rules) is None


def test_clankerprof_facts_v2_sample_index_must_match_position(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from clankerprof.facts import dumps_sample_facts
    from clankerprof.proto import decode_profile_bytes

    builder = PprofFixtureBuilder.create()
    leaf = builder.location(builder.function("T", "/x/t.rb"))
    builder.sample((leaf,), 1)
    builder.sample((leaf,), 1)
    exported = json.loads(
        dumps_sample_facts(decode_profile_bytes(builder.encode()).to_sample_facts())
    )
    for label, indexes in (("duplicate", [7, 7]), ("one-based", [1, 2])):
        payload = json.loads(json.dumps(exported))
        for entry, index in zip(payload["samples"], indexes, strict=True):
            entry["sample_index"] = index
        facts_path = tmp_path / f"{label}.json"
        facts_path.write_text(json.dumps(payload), encoding="utf-8")
        exit_code = clankerprof_main(
            ["targets", "--facts", str(facts_path), "--target", "T"]
        )
        assert exit_code == 2
        envelope = _error_envelope(capsys)
        expected_index = indexes[0]
        position = 0 if label == "duplicate" else 0
        assert envelope["error"] == (
            f"Sample fact sample_index {expected_index} does not match "
            f"its profile-order position {position}."
        )


def test_clankerprof_comma_names_rejected_and_focus_fails_closed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from clankerprof.facts import dumps_sample_facts

    builder = PprofFixtureBuilder.create()
    builder.sample((builder.location(builder.function("Leaf", "/srv/l.py")),), 7)
    facts_path = tmp_path / "facts.json"
    facts_path.write_text(
        dumps_sample_facts(decode_profile_bytes(builder.encode()).to_sample_facts()),
        encoding="utf-8",
    )

    # Producers reject comma-bearing names: the focus grammar splits on ','.
    comma_slices = tmp_path / "slices.yml"
    comma_slices.write_text(
        'slices:\n  - name: "A,B"\n    paths: [/srv/**]\n', encoding="utf-8"
    )
    exit_code = clankerprof_main(
        ["slices", "--facts", str(facts_path), "--slices", str(comma_slices)]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == (
        "Slice config declares comma-bearing slice name: A,B. "
        "Slice names must not contain ','."
    )
    comma_scope = tmp_path / "scope.yml"
    comma_scope.write_text(
        'cost_kind:\n  Work: "name:Leaf"\nscope:\n  - function: Leaf\n'
        '    label: "S,T"\n',
        encoding="utf-8",
    )
    exit_code = clankerprof_main(
        ["scopes", "--facts", str(facts_path), "--config", str(comma_scope)]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == "scope label must not contain ','."

    # Backstop: focus against a pre-existing comma-named report fails closed
    # instead of silently gating the split parts.
    report = {
        "tool": "clankerprof_slices",
        "summary": {"total_time_ns": 100},
        "slices": [
            {"name": "A", "pct": 1.0},
            {"name": "B", "pct": 1.0},
            {"name": "A,B", "pct": 10.0},
        ],
    }
    before_path = tmp_path / "before.json"
    before_path.write_text(json.dumps(report), encoding="utf-8")
    after = json.loads(json.dumps(report))
    after["slices"][2]["pct"] = 20.0
    after_path = tmp_path / "after.json"
    after_path.write_text(json.dumps(after), encoding="utf-8")
    exit_code = clankerprof_main(
        [
            "compare",
            "--before",
            str(before_path),
            "--after",
            str(after_path),
            "--focus-slices",
            "A,B",
        ]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == (
        "Focus filtering rejects comma-bearing row name: 'A,B'."
    )
    # Unfocused, the comma-named row still gates normally.
    exit_code = clankerprof_main(
        ["compare", "--before", str(before_path), "--after", str(after_path)]
    )
    assert exit_code == 5
    payload = json.loads(capsys.readouterr().out)
    assert payload["has_regression"] is True


def test_clankerprof_slice_config_rejects_unknown_keys(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from clankerprof.facts import dumps_sample_facts

    builder = PprofFixtureBuilder.create()
    builder.sample((builder.location(builder.function("Leaf", "/srv/l.py")),), 7)
    facts_path = tmp_path / "facts.json"
    facts_path.write_text(
        dumps_sample_facts(decode_profile_bytes(builder.encode()).to_sample_facts()),
        encoding="utf-8",
    )
    config_path = tmp_path / "config.yml"
    config_path.write_text("filterz:\n  - name:Never\n", encoding="utf-8")
    exit_code = clankerprof_main(
        ["slices", "--facts", str(facts_path), "--config", str(config_path)]
    )
    assert exit_code == 2
    envelope = _error_envelope(capsys)
    assert envelope["error"] == "Unknown slice config key: filterz."


def test_clankerprof_decoder_rejects_over_maximum_field_numbers() -> None:
    # Field number 2^29 is one above protobuf's tag maximum: a decode error,
    # never a silent skip. The maximum legal field number still skips.
    with pytest.raises(
        PprofDecodeError, match=r"Illegal protobuf field number 536870912\."
    ):
        decode_profile_bytes(b"\x80\x80\x80\x80\x10\x00")
    profile = decode_profile_bytes(b"\xf8\xff\xff\xff\x0f\x00")
    assert profile.to_sample_facts().samples == ()


def _example_profile_payload(app_ns: int, runtime_ns: int) -> bytes:
    """The examples/clankerprof/profiles regeneration recipe, ungzipped.

    Keep this in lockstep with the snippet documented verbatim in
    examples/clankerprof/profiles/README.md: the shipped binaries are pinned
    to this builder output below.
    """
    builder = PprofFixtureBuilder.create()
    app_parse = builder.function("app_parse", "/srv/app/parse.py")
    runtime_loop = builder.function("runtime_eval_loop", "/opt/runtime/eval_loop.c")
    builder.sample((builder.location(app_parse),), app_ns)
    builder.sample((builder.location(runtime_loop),), runtime_ns)
    return builder.encode()


def test_clankerprof_example_profiles_decode_and_compare(tmp_path: Path) -> None:
    """The shipped example profiles stay decodable, regenerable, and stable.

    The committed before/after pair encodes the canonical dual-axis scenario:
    uniformly faster (10s -> 5s) while the app share climbs 50% -> 60%, so a
    share-only gate would false-flag a regression the v2 dual-axis gate
    correctly reports as stable.
    """
    root = Path(__file__).resolve().parents[1]
    profiles_dir = root / "examples" / "clankerprof" / "profiles"
    before_path = profiles_dir / "before.pb.gz"
    after_path = profiles_dir / "after.pb.gz"
    slices_config = profiles_dir / "slices.yml"

    # The committed binaries are exactly the documented regeneration
    # snippet's output; the pin compares gunzipped payloads so it is
    # independent of the platform's compressed-byte choices.
    assert gzip.decompress(before_path.read_bytes()) == _example_profile_payload(
        5_000_000_000, 5_000_000_000
    )
    assert gzip.decompress(after_path.read_bytes()) == _example_profile_payload(
        3_000_000_000, 2_000_000_000
    )

    facts_payload = sample_facts_to_jsonable(
        load_profile(str(before_path)).to_sample_facts()
    )
    assert facts_payload["schema_version"] == SAMPLE_FACTS_SCHEMA_VERSION
    assert facts_payload["schema_version"] == "clankerprof.sample_facts.v2"
    facts_summary = cast("dict[str, Any]", facts_payload["summary"])
    assert facts_summary["total_primary_value"] == 10_000_000_000

    reports: dict[str, dict[str, Any]] = {}
    for name, profile_path in (("before", before_path), ("after", after_path)):
        output_path = tmp_path / f"{name}.json"
        assert (
            clankerprof_main(
                [
                    "slices",
                    "--profile",
                    str(profile_path),
                    "--slices",
                    str(slices_config),
                    "--output",
                    str(output_path),
                ]
            )
            == 0
        )
        reports[name] = cast(
            "dict[str, Any]", json.loads(output_path.read_text(encoding="utf-8"))
        )

    assert reports["before"]["summary"]["total_time_ns"] == 10_000_000_000
    assert reports["after"]["summary"]["total_time_ns"] == 5_000_000_000

    verdict = compare_json(reports["before"], reports["after"])
    assert verdict["has_regression"] is False
    assert verdict["before_total_ns"] == 10_000_000_000
    assert verdict["after_total_ns"] == 5_000_000_000
    rows = {
        cast(str, row["name"]): row
        for row in cast("list[dict[str, Any]]", verdict["slices"])
    }
    app = rows["app"]
    assert (app["before_pct"], app["after_pct"]) == (50.0, 60.0)
    # Share-only (pre-v2) semantics would have gated this row: both share
    # thresholds are exceeded ...
    assert app["delta_abs"] == 10.0
    assert app["delta_rel"] == 20.0
    # ... but the absolute time fell, so the dual-axis gate holds it stable.
    assert app["delta_time_ns"] == -2_000_000_000
    assert app["gate_basis"] == "share_and_time"
    assert app["status"] == "stable"
    assert rows["default"]["status"] == "improvement"
