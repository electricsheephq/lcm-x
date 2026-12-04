"""Explicit recall bounds through the real keyword and vector retrieval arms."""

import json
from pathlib import Path

import pytest

from hermes_lcm import tools
from hermes_lcm.dag import SummaryNode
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


def _message(engine, monkeypatch, session, text, stamp):
    with monkeypatch.context() as patch:
        patch.setattr(tools.time, "time", lambda: stamp)
        return engine._store.append(session, {"role": "user", "content": text})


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
        assert response == test_recall_later_statements.invoke(
            engine, detail, time_from=None, time_to=None
        ) == expected
