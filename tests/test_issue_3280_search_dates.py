"""Local search dates through tool dispatch, SQLite, and stub vectors (#3280)."""

import json
import math
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from hermes_lcm import cloud_reader, mcp_reader, tools
from tests.test_recall_time_bounds import (
    CURRENT,
    SCORE,
    MockProvider,
    _message,
    _seed_chunk_vectors,
    _seed_summary_vectors,
    _summary,
    recall_engine as recall_engine,
)
from tests.test_tool_registry_characterization import (
    FROZEN_SCHEMAS,
    isolated_env as isolated_env,
    plugin as plugin,
)


DAY = "2026-11-25"
BANGKOK = "Asia/Bangkok"
DAYS = [
    ("America/Los_Angeles", "2026-03-08", "2026-03-08T08:00:00Z", "2026-03-09T07:00:00Z"),
    ("America/Los_Angeles", "2026-11-01", "2026-11-01T07:00:00Z", "2026-11-02T08:00:00Z"),
    ("Asia/Kolkata", DAY, "2026-11-24T18:30:00Z", "2026-11-25T18:30:00Z"),
    (BANGKOK, DAY, "2026-11-24T17:00:00Z", "2026-11-25T17:00:00Z"),
    ("Asia/Tokyo", DAY, "2026-11-24T15:00:00Z", "2026-11-25T15:00:00Z"),
    ("UTC", DAY, "2026-11-25T00:00:00Z", "2026-11-26T00:00:00Z"),
]
MODES = [
    (tools.lcm_grep, {"mode": "full_text"}),
    (tools.lcm_grep, {"mode": "semantic"}),
    (tools.lcm_grep, {"mode": "hybrid"}),
    (tools.lcm_recall, {"include": "all"}),
    (tools.lcm_recall, {"include": "verbatim"}),
    (tools.lcm_recall, {"include": "summaries"}),
    (tools.lcm_recall, {"include": "summaries", "detail": "answer_ready"}),
]


def _call(tool, engine, **args):
    return tool({"query": "kiln", "limit": 25, **args}, engine=engine)


def _window(tool, result):
    return result if tool is tools.lcm_grep else result["time_window"]


@pytest.mark.parametrize(("tool", "options"), MODES)
@pytest.mark.parametrize(("zone", "day", "start_z", "end_z"), DAYS)
def test_local_edges(recall_engine, monkeypatch, tool, options, zone, day, start_z, end_z):
    engine = recall_engine
    engine._config.local_days = True
    engine._config.summary_time_zone = zone
    monkeypatch.setattr(tools, "resolve_provider", lambda _config: MockProvider())
    start = datetime.fromisoformat(start_z).timestamp()
    end = datetime.fromisoformat(end_z).timestamp()
    last = math.nextafter(end, -math.inf)
    inside = {start, start + 1, end - 1, last}
    stamps = sorted({start - 1, *inside, end, end + 1})
    rows, nodes = {}, {}
    for index, stamp in enumerate(stamps):
        body = f"kiln ledger entry {index}"
        rows[stamp] = row = _message(engine, monkeypatch, CURRENT, body, stamp)
        _seed_chunk_vectors(engine, [(row, 0, 0, len(body), SCORE)])
        nodes[stamp] = _summary(engine, stamp, stamp, created_at=stamp, source_ids=[row])
    _seed_summary_vectors(engine, [(node, SCORE) for node in nodes.values()])

    result = json.loads(_call(tool, engine, time_from=day, time_to=day, **options))
    assert "error" not in result, result
    assert result["time_zone"] == zone
    window = _window(tool, result)
    assert (window["time_from"], window["time_to"]) == (start, last)
    expected_rows = {rows[stamp] for stamp in inside}
    expected_nodes = {nodes[stamp] for stamp in inside}
    if tool is tools.lcm_grep:
        assert {hit["store_id"] for hit in result["results"] if hit["type"] == "message"} == expected_rows
        assert {hit["node_id"] for hit in result["results"] if hit["type"] == "summary"} == expected_nodes
        if options["mode"] != "full_text":
            assert result["degraded_to_fts"]
    elif options.get("detail") == "answer_ready":
        assert {hit["store_id"] for hit in result["hits"]} == expected_rows
        assert {lead["node_id"] for lead in result["provenance"]["answer_ready"]["summary_leads"]} == expected_nodes
    else:
        expected = {"fts": expected_rows, "chunk": expected_rows, "summary": expected_nodes}
        if options["include"] == "verbatim":
            del expected["summary"]
        if options["include"] == "summaries":
            expected = {"summary": expected_nodes}
        actual = {}
        for hit in result["hits"]:
            for arm in hit["arms"]:
                actual.setdefault(arm, set()).add(hit["node_id" if arm == "summary" else "store_id"])
        assert actual == expected


@pytest.mark.parametrize("tool", [tools.lcm_grep, tools.lcm_recall])
@pytest.mark.parametrize(("lower", "upper", "start_z", "end_z"), [
    (DAY, "2026-11-25T10:00:00+07:00", "2026-11-24T17:00:00Z", "2026-11-25T03:00:00Z"),
    ("2026-11-25T10:00:00+07:00", DAY, "2026-11-25T03:00:00Z", "2026-11-25T17:00:00Z"),
    (DAY, None, "2026-11-24T17:00:00Z", None),
    (None, DAY, None, "2026-11-25T17:00:00Z"),
])
def test_mixed_and_one_sided(recall_engine, tool, lower, upper, start_z, end_z):
    engine = recall_engine
    engine._config.embeddings_enabled = False
    engine._config.local_days = True
    engine._config.summary_time_zone = BANGKOK
    result = json.loads(_call(tool, engine, time_from=lower, time_to=upper))
    assert "error" not in result, result
    assert result["time_zone"] == BANGKOK
    window = _window(tool, result)
    start = datetime.fromisoformat(start_z).timestamp() if start_z else None
    end = datetime.fromisoformat(end_z).timestamp() if end_z else None
    if upper == DAY:
        end = math.nextafter(end, -math.inf)
    assert (window.get("time_from"), window.get("time_to")) == (start, end)


@pytest.mark.parametrize("tool", [tools.lcm_grep, tools.lcm_recall])
@pytest.mark.parametrize("name", ["time_from", "time_to"])
@pytest.mark.parametrize(("value", "message"), [
    ("20261125", "2026-11-25"),
    ("2011-12-30", "does not exist in Pacific/Apia"),
    ("2026-02-30", "2026-02-30"),
])
def test_local_invalid_dates(recall_engine, tool, name, value, message):
    engine = recall_engine
    engine._config.local_days = True
    engine._config.summary_time_zone = "Pacific/Apia"
    error = json.loads(_call(tool, engine, **{name: value}))["error"]
    assert name in error and message in error


@pytest.mark.parametrize("tool", [tools.lcm_grep, tools.lcm_recall])
@pytest.mark.parametrize("bounds", [
    {"time_from": 20261125, "time_to": "20261125.5"},
    {"time_from": "2026-11-25T04:05:06Z", "time_to": "2026-11-25T12:05:06+07:00"},
    {"time_from": "2026-11-25T00:00:00"},
    {"time_to": ""},
    {"time_from": 2, "time_to": 1},
    {},
])
def test_non_dates_keep_answer_bytes(recall_engine, monkeypatch, tool, bounds):
    engine = recall_engine
    engine._config.embeddings_enabled = False
    engine._config.summary_time_zone = BANGKOK
    _message(engine, monkeypatch, CURRENT, "kiln result", 20261125)
    monkeypatch.setattr(tools.time, "time", lambda: 2_000_000_000)
    before = _call(tool, engine, **bounds)
    if bounds.get("time_from") == 20261125:
        result = json.loads(before)
        assert _window(tool, result)["time_from"] == 20261125
        assert len(result["results" if tool is tools.lcm_grep else "hits"]) == 1
    engine._config.local_days = True
    assert _call(tool, engine, **bounds) == before
    assert "time_zone" not in json.loads(before)


@pytest.mark.parametrize("tool", [tools.lcm_grep, tools.lcm_recall])
def test_switch_off_pins_legacy_dates(recall_engine, tool):
    engine = recall_engine
    engine._config.embeddings_enabled = False
    engine._config.summary_time_zone = "Pacific/Apia"
    for value in (DAY, f" {DAY} ", "2011-12-30"):
        assert _call(tool, engine, time_from=value) == (
            '{"error": "time_from ISO timestamp must include a timezone offset or Z"}'
        )
    assert _call(tool, engine, time_to="2026-02-30") == (
        '{"error": "time_to must be a Unix timestamp or timezone-aware ISO 8601 string"}'
    )
    assert _call(tool, engine, time_from="20261125") == _call(tool, engine, time_from=20261125)


def test_as_of_keeps_legacy_parser(recall_engine):
    engine = recall_engine
    engine._config.local_days = True
    engine._config.summary_time_zone = BANGKOK
    engine._assertions = SimpleNamespace(query_state=lambda **kwargs: [])
    for as_of in (DAY, f" {DAY} "):
        assert tools.lcm_query_state({"subject_key": "test", "as_of": as_of}, engine=engine) == (
            '{"error": "as_of ISO timestamp must include a timezone offset or Z"}'
        )


@pytest.mark.parametrize("enabled", [False, True])
def test_both_schema_exposures(plugin, monkeypatch, enabled):
    monkeypatch.setenv("LCM_LOCAL_DAYS", str(enabled).lower())
    monkeypatch.setenv("LCM_SUMMARY_TIME_ZONE", BANGKOK)
    registered = {}

    class Context:
        context_engine_tool_handlers_receive_messages = True
        engine = None

        def register_context_engine(self, engine):
            self.engine = engine

        def register_tool(self, name, toolset, schema, handler, **kwargs):
            registered[name] = schema

    ctx = Context()
    try:
        plugin.register(ctx)
        active = {schema["name"]: schema for schema in ctx.engine.get_tool_schemas()}
        for frozen in FROZEN_SCHEMAS:
            name = frozen["name"]
            if name not in ("lcm_grep", "lcm_recall"):
                continue
            assert registered[name] == active[name]
            if not enabled:
                assert json.dumps(active[name]) == json.dumps(frozen)
                continue
            for bound in ("time_from", "time_to"):
                description = active[name]["parameters"]["properties"][bound]["description"]
                assert "YYYY-MM-DD" in description and BANGKOK in description
    finally:
        if ctx.engine is not None:
            ctx.engine.shutdown()


@pytest.mark.parametrize("tool", [tools.lcm_grep, tools.lcm_recall])
def test_spaces_around_a_date_do_not_matter(recall_engine, tool):
    engine = recall_engine
    engine._config.local_days = True
    engine._config.summary_time_zone = BANGKOK
    plain = json.loads(_call(tool, engine, time_from=DAY, time_to=DAY))
    assert "error" not in plain
    assert json.loads(_call(tool, engine, time_from=f" {DAY} ", time_to=f"{DAY}\n")) == plain


def test_a_routed_recall_keeps_the_zone(recall_engine, monkeypatch):
    engine = recall_engine
    engine._config.embeddings_enabled = False
    engine._config.local_days = True
    engine._config.summary_time_zone = BANGKOK
    _message(engine, monkeypatch, CURRENT, "kiln calibration",
             datetime(2026, 11, 25, 3, tzinfo=timezone.utc).timestamp())

    def ask(raw):
        request = json.loads(raw)
        result = json.loads(tools.lcm_recall(request["params"]["arguments"], engine=engine))
        future = cloud_reader.Future()
        future.set_result(cloud_reader.Merger.answer(request, result))
        return future

    prefix = "a" * 32
    merger = cloud_reader.Merger.__new__(cloud_reader.Merger)
    merger.own, merger.enabled_tools, merger.database = "b" * 32, {"lcm_recall"}, engine._store.db_path
    merger.replicas = {prefix: SimpleNamespace(
        prefix=prefix, child=SimpleNamespace(ask=ask), status="ok", generation=1)}
    monkeypatch.setattr(merger, "refresh", lambda _digest: None)
    body, _ = cloud_reader.tool_body(merger.handle(cloud_reader.tool_request("lcm_recall", {
        "query": "kiln", "session_id": f"{prefix}:{CURRENT}", "time_from": DAY, "time_to": DAY})))
    assert body["hits"] and body["time_zone"] == BANGKOK


@pytest.mark.parametrize("enabled", [False, True])
def test_the_standalone_reader_names_plain_dates_only_with_local_days(enabled):
    config = SimpleNamespace(local_days=enabled, summary_time_zone=BANGKOK)
    tools_by_name = {tool["name"]: tool for tool in mcp_reader.tool_definitions(set(), config)}
    for name in ("lcm_grep", "lcm_recall"):
        for bound in ("time_from", "time_to"):
            text = tools_by_name[name]["inputSchema"]["properties"][bound]["description"]
            assert ("YYYY-MM-DD" in text and BANGKOK in text) is enabled
    if not enabled:
        assert mcp_reader.tool_definitions(set(), config) == mcp_reader.tool_definitions(set())
