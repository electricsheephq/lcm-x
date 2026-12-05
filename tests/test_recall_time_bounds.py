"""Explicit recall bounds through the real keyword and vector retrieval arms."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest

from hermes_lcm import cloud_reader, message_copy, tools
from hermes_lcm.dag import SummaryNode
from hermes_lcm.readonly_store import ReadOnlySummaryDAG
from hermes_lcm.vector_store import VectorStore
from tests import test_lcm_recall, test_recall_later_statements
from tests.test_adaptive_retrieval import _call, _engine, _start
from tests.test_lcm_recall import (
    CURRENT,
    MockProvider,
    _seed_chunk_vectors,
    _seed_summary_vectors,
)

recall_engine = test_lcm_recall.recall_engine
statements = test_recall_later_statements.statements

START = 1_700_000_000
END = START + 10
MID = START + 5
QUERY = "kiln"
SCORE = [1.0, 0.0]


def _message(engine, monkeypatch, session, text, stamp, *, role="user"):
    with monkeypatch.context() as patch:
        patch.setattr(tools.time, "time", lambda: stamp)
        return engine._store.append(session, {"role": role, "content": text})


def _summary(engine, start, end, *, created_at, source_ids=()):
    return engine._dag.add_node(SummaryNode(
        session_id=CURRENT,
        depth=0,
        summary="kiln temperature log",
        token_count=4,
        source_token_count=12,
        source_ids=list(source_ids),
        source_type="messages",
        created_at=created_at,
        earliest_at=start,
        latest_at=end,
    ))


def _recall(engine, **args):
    return json.loads(tools.lcm_recall({"query": QUERY, "limit": 25, **args}, engine=engine))


def _hits_by_arm(result):
    return {
        arm: {
            hit["node_id"] if arm == "summary" else hit["store_id"]
            for hit in result["hits"] if arm in hit["arms"]
        }
        for arm in ("fts", "chunk", "summary")
    }


@pytest.mark.parametrize(("bounds", "eligible"), [
    ({"time_from": START, "time_to": END}, ("start", "inside", "end")),
    ({"time_from": str(START)}, ("start", "inside", "end", "after")),
    ({"time_to": str(END)}, ("before", "start", "inside", "end")),
    ({"time_from": START, "time_to": START}, ("start",)),
    ({"time_from": END, "time_to": END}, ("end",)),
], ids=["both", "from-only", "to-only", "lower-edge", "upper-edge"])
def test_bounds_filter_every_arm(recall_engine, monkeypatch, bounds, eligible):
    engine = recall_engine
    monkeypatch.setattr(tools, "resolve_provider", lambda _config: MockProvider())
    fts, chunks, summaries = {}, {}, {}
    for label, stamp in [
        ("before", START - 1), ("start", START), ("inside", MID),
        ("end", END), ("after", END + 1),
    ]:
        fts[label] = _message(engine, monkeypatch, CURRENT, f"kiln {label}", stamp)
        chunk_text = f"ceramic heating {label}"
        chunks[label] = chunk_id = _message(engine, monkeypatch, CURRENT, chunk_text, stamp)
        _seed_chunk_vectors(engine, [(chunk_id, 0, 0, len(chunk_text), SCORE)])
        summaries[label] = _summary(engine, stamp, stamp, created_at=stamp)
    _seed_summary_vectors(engine, [(node, SCORE) for node in summaries.values()])

    result = _recall(engine, **bounds)
    assert _hits_by_arm(result) == {
        arm: {items[label] for label in eligible}
        for arm, items in (("fts", fts), ("chunk", chunks), ("summary", summaries))
    }


@pytest.mark.parametrize("binary", [False, True], ids=["exact", "binary"])
def test_summary_covered_span_and_endpoint_fallbacks(recall_engine, monkeypatch, binary):
    engine = recall_engine
    engine._config.embedding_binary_prescreen = binary
    monkeypatch.setattr(tools, "resolve_provider", lambda _config: MockProvider())
    late = END + 3 * 86_400
    inside = [
        _summary(engine, START - 1, END + 1, created_at=late),
        _summary(engine, MID, MID, created_at=late),
        _summary(engine, None, MID, created_at=late),
        _summary(engine, MID, None, created_at=late),
        _summary(engine, None, None, created_at=MID),
    ]
    outside = [
        _summary(engine, START - 4, START - 1, created_at=MID),
        _summary(engine, END + 1, END + 4, created_at=MID),
        _summary(engine, None, END + 1, created_at=MID),
        _summary(engine, START - 1, None, created_at=MID),
    ]
    _seed_summary_vectors(engine, [(node, SCORE) for node in inside + outside])

    result = _recall(engine, include="summaries", time_from=START, time_to=END)
    assert {hit["node_id"] for hit in result["hits"]} == set(inside)
    if binary:
        assert result["provenance"]["coverage"]["summary"] == "full_approx"


def test_answer_ready_summary_sources_honor_bounds(recall_engine, monkeypatch):
    engine = recall_engine
    monkeypatch.setattr(tools, "resolve_provider", lambda _config: MockProvider())
    earlier = _message(engine, monkeypatch, CURRENT, "ceramic records", START - 1)
    inside = _message(engine, monkeypatch, CURRENT, "ceramic temperature", MID)
    node = _summary(engine, START - 1, MID, created_at=MID, source_ids=[earlier, inside])
    _seed_summary_vectors(engine, [(node, SCORE)])

    result = _recall(engine, include="summaries", detail="answer_ready", time_from=START, time_to=END)
    assert [(hit["store_id"], hit["arms"]) for hit in result["hits"]] == [(inside, ["summary"])]
    assert [lead["node_id"] for lead in result["provenance"]["answer_ready"]["summary_leads"]] == [node]


@pytest.mark.parametrize("feature", ["adjacent", "later", "session"])
def test_delivery_neighbors_stay_in_window(recall_engine, monkeypatch, feature):
    engine = recall_engine
    engine._config.embeddings_enabled = False
    engine._config.recall_adjacent_reply = feature == "adjacent"
    engine._config.recall_later_statements = int(feature == "later")
    engine._config.recall_delivery_unit = "session" if feature == "session" else "hits"
    before = _message(engine, monkeypatch, CURRENT, "Ceramic records", START - 1)
    inside = _message(engine, monkeypatch, CURRENT, "Kiln calibration?", MID)
    after = _message(engine, monkeypatch, CURRENT, "Calibration completed.", END + 1, role="assistant")

    unbounded_ids = {hit["store_id"] for hit in _recall(engine)["hits"]}
    assert {inside, after} <= unbounded_ids
    assert (before in unbounded_ids) == (feature == "session")
    bounded = _recall(engine, time_from=START, time_to=END)
    assert {hit["store_id"] for hit in bounded["hits"]} == {inside}
    if feature == "session":
        session, = bounded["provenance"]["delivery"]["sessions"]
        assert session["seed_ids"] == [inside]
        assert session["returned_id_ranges"] == [[inside, inside]]
        assert "expand_hint" not in session


@pytest.mark.parametrize("detail", ["snippets", "answer_ready", "session"])
@pytest.mark.parametrize("has_source", [True, False], ids=["overlap", "creation-fallback"])
def test_summary_source_pointers_stay_in_window(recall_engine, monkeypatch, detail, has_source):
    engine = recall_engine
    engine._config.recall_session_hints = True
    monkeypatch.setattr(tools, "resolve_provider", lambda _config: MockProvider())
    earlier = _message(engine, monkeypatch, CURRENT, "Ceramic records", START - 1)
    inside = _message(engine, monkeypatch, CURRENT, "Ceramic temperature", MID)
    node = _summary(
        engine, START - 1 if has_source else None, MID if has_source else None,
        created_at=MID, source_ids=[earlier, inside] if has_source else [earlier],
    )
    _seed_summary_vectors(engine, [(node, SCORE)])
    if detail == "session":
        engine._config.recall_delivery_unit = "session"
    result = _recall(engine, include="summaries", time_from=START, time_to=END,
                     detail="answer_ready" if detail == "answer_ready" else "snippets")

    if detail == "snippets":
        hit, = result["hits"]
        assert hit["node_id"] == node
        assert hit.get("store_id") == (inside if has_source else None)
    else:
        assert [hit["store_id"] for hit in result["hits"]] == ([inside] if has_source else [])
        if detail == "answer_ready":
            lead, = result["provenance"]["answer_ready"]["summary_leads"]
            assert lead["node_id"] == node
            if has_source:
                assert lead["session_hint"].endswith(f"anchor_store_id={inside})")
                assert lead["store_id"] == inside
            else:
                assert "session_hint" not in lead
                assert "store_id" not in lead
        elif not has_source:
            lead, = result["provenance"]["delivery"]["summary_leads"]
            assert lead["node_id"] == node


def test_summary_source_limit_applies_after_time_filter(recall_engine, monkeypatch):
    engine = recall_engine
    monkeypatch.setattr(tools, "resolve_provider", lambda _config: MockProvider())
    earlier = [_message(engine, monkeypatch, CURRENT, f"Ceramic entry {i}", START - 1)
               for i in range(4)]
    inside = _message(engine, monkeypatch, CURRENT, "Ceramic temperature", MID)
    node = _summary(engine, START - 1, MID, created_at=MID, source_ids=[*earlier, inside])
    _seed_summary_vectors(engine, [(node, SCORE)])

    result = _recall(engine, include="summaries", detail="answer_ready", time_from=START, time_to=END)
    assert [(hit["store_id"], hit["arms"]) for hit in result["hits"]] == [(inside, ["summary"])]


def test_readonly_dag_filters_summary_sources_before_limit(recall_engine, monkeypatch):
    engine = recall_engine
    before = _message(engine, monkeypatch, CURRENT, "Ceramic records", START - 1)
    edge = _message(engine, monkeypatch, CURRENT, "Ceramic temperature", START)
    node = _summary(engine, START - 1, START, created_at=START, source_ids=[before, edge])
    path = Path(engine._store.db_path).resolve()
    conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        dag = ReadOnlySummaryDAG(path, conn)
        assert dag.source_message_ids(node, limit=1, since=START, until=START) == [edge]
        assert dag.source_message_ids(node, limit=1) == [before]
    finally:
        conn.close()


def test_session_delivery_keeps_time_straddling_tool_group_atomic(recall_engine, monkeypatch):
    engine = recall_engine
    engine._config.embeddings_enabled = False
    engine._config.recall_delivery_unit = "session"
    with monkeypatch.context() as patch:
        patch.setattr(tools.time, "time", lambda: MID)
        call = engine._store.append(CURRENT, {
            "role": "assistant", "content": "kiln calibration",
            "tool_calls": [{"id": "test-call", "type": "function",
                            "function": {"name": "lookup", "arguments": "{}"}}],
        })
        patch.setattr(tools.time, "time", lambda: END + 1)
        reply = engine._store.append(CURRENT, {
            "role": "tool", "content": "calibrated", "tool_call_id": "test-call",
        })

    assert [hit["store_id"] for hit in _recall(engine)["hits"]] == [call, reply]
    bounded = _recall(engine, time_from=START, time_to=END)
    assert bounded["hits"] == []
    assert f"store_id={reply}" not in json.dumps(bounded)


def test_copy_occurrences_stay_in_window(recall_engine, monkeypatch):
    engine = recall_engine
    engine._config.embeddings_enabled = False
    engine._config.recall_hide_copies = "all"
    content = "Kiln calibration records"
    kept = _message(engine, monkeypatch, CURRENT, content, MID)
    edge = _message(engine, monkeypatch, CURRENT, content, END)
    future = _message(engine, monkeypatch, CURRENT, content, 1_800_000_000)
    assert message_copy.mark_copies(engine._store)["copies_marked"] == 2
    for bounds, count, latest, stamp in [
        ({}, 2, future, 1_800_000_000),
        ({"time_from": START, "time_to": END}, 1, edge, END),
    ]:
        hit, = _recall(engine, **bounds)["hits"]
        assert hit["store_id"] in {kept, edge, latest}
        assert hit["copy_occurrences"] == {"count": count, "latest_store_id": latest, "latest_timestamp": stamp}
        if bounds:
            assert future not in hit.get("duplicate_store_ids", [])
    hit, = _recall(engine, time_from=START, time_to=MID)["hits"]
    assert hit["store_id"] == kept
    assert "copy_occurrences" not in hit


@pytest.mark.parametrize("binary", [False, True], ids=["exact", "binary"])
def test_healthy_vectors_outside_window_are_empty_not_unavailable(recall_engine, monkeypatch, binary):
    engine = recall_engine
    engine._config.embedding_binary_prescreen = binary
    monkeypatch.setattr(tools, "resolve_provider", lambda _config: MockProvider())
    text = "ceramic archive"
    outside = _message(engine, monkeypatch, CURRENT, text, START - 1)
    with closing(VectorStore(engine._store.db_path, config=engine._config)) as vectors:
        vectors.register_profile("mock-model", "mock", 2, task="chunk")
        identity = vectors._identity_from_profile(vectors._current_chunk_profile())
        vectors.record_chunk_embedding(
            f"{outside}:0", "mock-model", SCORE, store_id=outside, chunk_index=0,
            char_start=0, char_end=len(text), token_estimate=3, identity=identity,
        )
    node = _summary(engine, START - 1, START - 1, created_at=START - 1)
    _seed_summary_vectors(engine, [(node, SCORE)])
    inside = _message(engine, monkeypatch, CURRENT, "kiln calibration", MID)

    all_arms = _recall(engine, time_from=START, time_to=END)
    summaries = _recall(engine, include="summaries", time_from=START, time_to=END)
    assert [hit["store_id"] for hit in all_arms["hits"]] == [inside]
    assert all_arms["provenance"]["coverage"] == {"fts": "ok", "summary": "full", "chunk": "full"}
    assert all_arms["degraded"] is False
    assert summaries["hits"] == []
    assert summaries["provenance"]["coverage"] == {"summary": "full"}
    assert summaries["degraded"] is False


@pytest.mark.parametrize("arm", ["summary", "chunk"])
@pytest.mark.parametrize("backfill_at", ["after_knn", "after_candidate_read"])
def test_backfill_does_not_change_empty_window_coverage(recall_engine, monkeypatch, arm, backfill_at):
    engine = recall_engine
    monkeypatch.setattr(tools, "resolve_provider", lambda _config: MockProvider())
    text = "kiln calibration"
    message = _message(engine, monkeypatch, CURRENT, text, MID)
    if arm == "summary":
        node = _summary(engine, MID, MID, created_at=MID)
        seed = _seed_summary_vectors
        rows = [(node, SCORE)]
        runner_name = "run_knn"
        reader_name = "_bounded_candidate_ids"
        include = "summaries"
    else:
        seed = _seed_chunk_vectors
        rows = [(message, 0, 0, len(text), SCORE)]
        runner_name = "run_chunk_knn"
        reader_name = "_bounded_chunk_candidate_ids"
        include = "verbatim"

    if backfill_at == "after_candidate_read":
        seed(engine, [])
        if arm == "chunk":
            with closing(VectorStore(engine._store.db_path, config=engine._config)) as vectors:
                vectors.ensure_chunk_schema()
    run = getattr(tools, runner_name)
    read_candidates = getattr(VectorStore, reader_name)
    bounds = {"include": include, "time_from": START, "time_to": END}
    before = _recall(engine, **bounds)
    backfills = []

    def run_then_backfill(*args, **kwargs):
        result = run(*args, **kwargs)
        assert result.coverage == "none"
        seed(engine, rows)
        backfills.append(arm)
        return result

    def read_then_backfill(*args, **kwargs):
        ids = read_candidates(*args, **kwargs)
        if kwargs["since"] is not None:
            assert not ids
            seed(engine, rows)
            backfills.append(arm)
        return ids

    with monkeypatch.context() as patch:
        if backfill_at == "after_knn":
            patch.setattr(tools, runner_name, run_then_backfill)
        else:
            patch.setattr(VectorStore, reader_name, read_then_backfill)
        during = _recall(engine, **bounds)

    assert backfills == [arm]
    assert before["provenance"]["coverage"][arm] == "none"
    assert during["provenance"]["coverage"] == before["provenance"]["coverage"]
    assert during["degraded"] is True
    assert [hit["store_id"] for hit in during["hits"]] == [message]
    after = _recall(engine, **bounds)
    assert any(arm in hit["arms"] for hit in after["hits"])


@pytest.mark.parametrize("tool", [tools.lcm_recall, tools.lcm_grep], ids=["recall", "grep"])
@pytest.mark.parametrize("value", ["NaN", "inf", "1e999", float("-inf"), 10**400],
                         ids=["nan", "inf", "overflow-string", "negative-inf", "overflow-int"])
def test_non_finite_bounds_are_rejected(recall_engine, tool, value):
    recall_engine._config.embeddings_enabled = False
    assert json.loads(tool({"query": QUERY, "time_to": value}, engine=recall_engine)) == {
        "error": "time_to must be a finite Unix timestamp or timezone-aware ISO 8601 string",
    }


def test_routed_cloud_recall_preserves_time_window(recall_engine, monkeypatch):
    engine = recall_engine
    engine._config.embeddings_enabled = False
    inside = _message(engine, monkeypatch, CURRENT, "kiln calibration", MID)
    prefix = "a" * 32

    def ask(raw):
        request = json.loads(raw)
        assert request["params"]["name"] == "lcm_recall"
        args = request["params"]["arguments"]
        assert args["session_id"] == CURRENT
        result = json.loads(tools.lcm_recall(args, engine=engine))
        future = cloud_reader.Future()
        future.set_result(cloud_reader.Merger.answer(request, result))
        return future

    merger = cloud_reader.Merger.__new__(cloud_reader.Merger)
    merger.own = "b" * 32
    merger.enabled_tools = {"lcm_recall"}
    merger.database = engine._store.db_path
    merger.replicas = {
        prefix: SimpleNamespace(prefix=prefix, child=SimpleNamespace(ask=ask), status="ok", generation=1),
    }
    monkeypatch.setattr(merger, "refresh", lambda _digest: None)
    for bounds in ({}, {"time_to": END}):
        raw = cloud_reader.tool_request("lcm_recall", {
            "query": QUERY, "session_id": f"{prefix}:{CURRENT}", **bounds,
        })
        body, reply = cloud_reader.tool_body(merger.handle(raw))
        assert not reply["result"]["isError"]
        assert [hit["store_id"] for hit in body["hits"]] == [f"{prefix}:{inside}"]
        if bounds:
            assert body.get("time_window") == {"time_from": None, "time_to": END}
        else:
            assert "time_window" not in body


@pytest.mark.parametrize("bounds", [
    {"time_from": "2023-11-14T22:13:20"},
    {"time_to": ""},
    {"time_to": False},
    {"time_from": END, "time_to": START},
], ids=["naive-iso", "empty", "boolean", "reversed"])
def test_invalid_bound_errors_match_grep(recall_engine, bounds):
    recall_engine._config.embeddings_enabled = False
    grep = json.loads(tools.lcm_grep({"query": QUERY, **bounds}, engine=recall_engine))
    assert "error" in grep
    assert _recall(recall_engine, **bounds) == grep


@pytest.mark.parametrize(("bounds", "expected"), [
    ({"time_from": "2023-11-14T22:13:20Z", "time_to": "2023-11-14T23:13:30+01:00"},
     {"time_from": START, "time_to": END}),
    ({"time_from": START}, {"time_from": START, "time_to": None}),
    ({"time_to": 0}, {"time_from": None, "time_to": 0}),
], ids=["iso-both", "from-only", "epoch-to-only"])
def test_applied_window_is_reported(recall_engine, bounds, expected):
    recall_engine._config.embeddings_enabled = False
    assert _recall(recall_engine, **bounds)["time_window"] == expected


def test_adaptive_recall_passes_bounds(tmp_path, monkeypatch):
    monkeypatch.setenv("LCM_EMBEDDINGS_ENABLED", "false")
    engine = _engine(tmp_path)
    try:
        _message(engine, monkeypatch, "session-a", "kiln before", START - 1)
        inside = _message(engine, monkeypatch, "session-a", "kiln inside", MID)
        _message(engine, monkeypatch, "session-a", "kiln after", END + 1)
        episode = _start(engine)
        result = _call(
            engine,
            action="search",
            retrieval_id=episode["retrieval_id"],
            missing_slot="visits",
            tool="lcm_recall",
            tool_args={"query": QUERY, "detail": "answer_ready", "time_from": START, "time_to": END},
        )
        assert "error" not in result, result
        assert [item["store_id"] for item in result["evidence"]] == [inside]
    finally:
        engine.shutdown()


def test_no_window_preserves_unbounded_response_bytes(statements):
    engine, _, _ = statements
    golden = json.loads((Path(__file__).parent / "fixtures/recall_later_statements_golden.json").read_text())
    for detail, expected in golden.items():
        response = test_recall_later_statements.invoke(engine, detail)
        assert "time_window" not in json.loads(response)
        assert response == tools.lcm_recall({
            "query": "orchidpassport", "limit": 4, "detail": detail,
            "time_from": None, "time_to": None,
        }, engine=engine) == expected
