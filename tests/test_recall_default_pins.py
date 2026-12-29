"""The page of lcm_recall at default settings, pinned byte for byte from the time before any option existed."""
import hashlib
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hermes_lcm import recall_delivery, schemas, tools
from tests import test_lcm_recall

recall_engine = test_lcm_recall.recall_engine

GOLDEN = Path(__file__).parent / "fixtures/recall_default_page_golden.json"


def make_delivery(lengths=(1300,) * 7):
    rows, entries = {}, []
    for i, length in enumerate(lengths, 1):
        text = "x" * 799 + " ANSWER_TOKEN " + "y" * (length - 813)
        rows[i] = {"content": text, "role": "assistant", "source": "chat"}
        entries.append({
            "hit": {"kind": "message_excerpt", "store_id": i, "session_id": f"s{i}",
                    "timestamp": 100, "snippet": text[:300],
                    "chunk_span": {"char_start": 800, "char_end": 812},
                    "expand_hint": f"lcm_expand(store_id={i})"},
            "ranks": {0: i}, "_final_score": 1 / i,
        })
    batch = Mock(side_effect=lambda ids: {i: rows[i] for i in ids if i in rows})
    engine = SimpleNamespace(_store=SimpleNamespace(get_batch=batch))
    hydrate = Mock(wraps=partial(tools._lcm_recall_answer_ready_content, engine))
    read_time = Mock(return_value=(rows, None))
    options = dict(
        query="ANSWER_TOKEN", limit=len(entries), requested_limit=len(entries), scope_bias=0.0,
        include="all", detail="snippets", reference_strict=False, delta_requested=False,
        seen_refs=set(), include_occurrence_time=False, deadline=float("inf"),
        fts_arm_index=0, arm_order=["chunk"], arm_weights=[1.0], arm_hits={},
        coverage={"chunk": "full"}, served_fts_index="stem", rerank_status="disabled",
        rerank_scores=[], embedding_query_metrics=[], degraded_reasons=[], timed_out=False,
        fts_anchor_info=None, summary_leads=[], limit_cap=tools._LCM_RECALL_LIMIT_CAP,
        snippet_chars=tools._LCM_RECALL_SNIPPET_CHARS,
        response_char_cap=tools._LCM_RECALL_RESPONSE_CHAR_CAP,
        per_session_limit=tools._LCM_RECALL_ANSWER_READY_PER_SESSION_LIMIT,
        expanded_hit_limit=tools._LCM_RECALL_ANSWER_READY_EXPANDED_HIT_LIMIT,
        content_chars=tools._LCM_RECALL_ANSWER_READY_CONTENT_CHARS,
        strict_selector_factory=Mock(), hydrate=hydrate, read_event_time=read_time,
        event_time_fields=tools._lcm_recall_event_time, read_occurrence_source=Mock(),
        rerank_enabled=lambda: False,
    )

    def invoke(**kwargs):
        return recall_delivery.deliver_recall(entries, **{**options, **kwargs})

    return SimpleNamespace(invoke=invoke, entries=entries, rows=rows, hydrate=hydrate,
                           batch=batch, read_time=read_time)


def fts_hit(content, *, store_id=1):
    # Match the real _lcm_recall_fts_arm producer, including its marked excerpt.
    match = content.index("ANSWER_TOKEN")
    snippet = content[match - 100:match] + ">>>ANSWER_TOKEN<<<" + content[match + 12:match + 112]
    return {
        "kind": "message_excerpt", "store_id": store_id, "session_id": f"s{store_id}",
        "source": "chat", "role": "assistant", "timestamp": 100, "content_offset": 0,
        "snippet": snippet[:300], "_fts_snippet": snippet, "from_current_session": False,
        "expand_hint": f"lcm_expand(store_id={store_id})",
    }


# These literals pin JSON bytes, including the order of the keys.
BASELINE_JSON = '{"query": "ANSWER_TOKEN", "limit": 1, "scope_bias": 0.0, "include": "all", "total_results": 1, "hits": [{"kind": "message_excerpt", "session_id": "s1", "timestamp": 100, "snippet": "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx", "score": 1.0, "expand_hint": "lcm_expand(store_id=1)", "from_current_session": false, "arms": ["chunk"], "store_id": 1, "chunk_span": {"char_start": 800, "char_end": 812}}], "provenance": {"arms_run": ["chunk"], "arm_weights": {"chunk": 1.0}, "coverage": {"chunk": "full"}, "fts_index": "stem", "rerank": "disabled", "ordering": "rrf-fusion -> scope/recency prior -> rerank reorder (top window); the reported score is the scope/recency-adjusted RRF score, and rerank (when applied) only permutes the top window without replacing that score"}, "metrics": {"embedding_query_calls": 0, "embedding_query_tokens": 0, "embedding_query_tokens_complete": true, "embedding_queries": []}, "degraded": false}'
FTS_BASELINE_JSON = '{"query": "ANSWER_TOKEN", "limit": 1, "scope_bias": 0.0, "include": "all", "total_results": 1, "hits": [{"kind": "message_excerpt", "session_id": "s1", "timestamp": 100, "snippet": "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx >>>ANSWER_TOKEN<<< yyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyy", "score": 1.0, "expand_hint": "lcm_expand(store_id=1)", "from_current_session": false, "arms": ["fts"], "store_id": 1}], "provenance": {"arms_run": ["fts"], "arm_weights": {"fts": 1.0}, "coverage": {"chunk": "full"}, "fts_index": "stem", "rerank": "disabled", "ordering": "rrf-fusion -> scope/recency prior -> rerank reorder (top window); the reported score is the scope/recency-adjusted RRF score, and rerank (when applied) only permutes the top window without replacing that score"}, "metrics": {"embedding_query_calls": 0, "embedding_query_tokens": 0, "embedding_query_tokens_complete": true, "embedding_queries": []}, "degraded": false}'


def test_default_bytes_match_base():
    d = make_delivery((1300,))
    assert d.invoke() == BASELINE_JSON
    d.hydrate.assert_not_called()


def test_fts_default_bytes_match_base():
    d = make_delivery((1300,))
    d.entries[0]["hit"] = fts_hit(d.rows[1]["content"])
    assert d.invoke(arm_order=["fts"]) == FTS_BASELINE_JSON
    d.hydrate.assert_not_called()


def test_session_floor_delivered_refreshed_during_envelope_fitting():
    d = make_delivery(lengths=(2150,) * 25)
    for entry in d.entries:
        entry["hit"]["snippet"] = d.rows[entry["hit"]["store_id"]]["content"]
    raw = d.invoke(snippet_chars=2400, response_char_cap=60_000, session_floor_info=dict(
        requested=10, achieved=25, promoted=0, delivered=None))
    result = json.loads(raw)
    assert result["response_cap_truncated"] is True
    delivered = len({hit["session_id"] for hit in result["hits"]})
    assert 0 < delivered < 25
    assert result["provenance"]["session_floor"]["delivered"] == delivered
    assert len(raw) <= 60_000


def shaped(name):
    limit = 25 if name == "locomo" else 20
    d = make_delivery((1300 if name == "lme" else 80,) * 55)
    for i, entry in enumerate(d.entries):
        if name != "lme":
            d.rows[i + 1]["content"] = "ANSWER_TOKEN turn " + str(i)
            entry["hit"]["snippet"] = d.rows[i + 1]["content"]
        if name == "locomo":
            entry["hit"]["session_id"] = "one-store"
            if i % 7 == 0:
                entry["hit"].update(kind="summary", node_id=i + 1, store_id=None)
        if name == "pmv2":
            entry["hit"]["session_id"] = f"batch-{i // 20}"
            if i < limit:
                entry["hit"]["duplicate_store_ids"] = [i + 21]
    return d, limit


def real_payload(e, monkeypatch, **kwargs):
    e._config.embeddings_enabled = False
    if not e._store.get_batch([1]):
        for i in range(4):
            e._store.append(f"s{i}", {"role": "assistant", "content": "ANSWER_TOKEN " + str(i)})
    monkeypatch.setattr(tools.time, "time", lambda: 1700000000)
    original = tools._lcm_recall_fts_arm

    def fixed(*args, **kw):
        hits, error = original(*args, **kw)
        for hit in hits:
            hit["timestamp"] = 100
        return hits, error

    monkeypatch.setattr(tools, "_lcm_recall_fts_arm", fixed)
    return tools.lcm_recall({"query": "ANSWER_TOKEN", "limit": 2}, engine=e, **kwargs)


@pytest.mark.parametrize("name", ["lme", "locomo", "pmv2"])
def test_page_bytes(name):
    d, limit = shaped(name)
    assert d.invoke(limit=limit) == json.loads(GOLDEN.read_text())[name]


def test_real_page_bytes(recall_engine, monkeypatch):
    assert real_payload(recall_engine, monkeypatch) == json.loads(GOLDEN.read_text())["real"]


@pytest.mark.parametrize("detail", ["snippets", "answer_ready"])
def test_default_page_with_a_later_statement(recall_engine, monkeypatch, detail):
    engine = recall_engine
    engine._config.embeddings_enabled = False
    monkeypatch.setattr(tools.time, "time", lambda: 1700000200)
    engine._store.append("old", {"role": "user", "content": "orchidpassport My favorite hobby is pottery.",
                                "timestamp": 1700000000})
    engine._store.append("new", {"role": "user", "content": "My favorite hobby is now watercolor painting.",
                                "timestamp": 1700000100})
    golden = json.loads(GOLDEN.with_name("recall_default_golden.json").read_text())
    assert tools.lcm_recall({"query": "orchidpassport", "limit": 4, "detail": detail}, engine=engine) == golden[detail]


def test_recall_schema_matches_pinned_bytes():
    encoded = json.dumps(schemas.LCM_RECALL, sort_keys=True)
    # Pin the public schema with the explicit time bounds from #3279 and their event-time descriptions.
    assert hashlib.sha256(encoded.encode()).hexdigest() == "d50710f6026558164df462660ee7c8d59bf298282385c51d103649da9aa7d08e"
    assert all(setting not in encoded for setting in ("extra_entries", "later_statements"))


@pytest.mark.parametrize("limit", [20, 25])
def test_limit_sizes_the_candidate_pool_and_the_rerank_window(recall_engine, monkeypatch, limit):
    e = recall_engine
    e._config.embeddings_enabled = False
    e._config.rerank_enabled = False
    for i in range(55):
        e._store.append(f"s{i}", {"role": "assistant", "content": f"ANSWER_TOKEN turn {i}"})
    arm = Mock(wraps=tools._lcm_recall_fts_arm)
    rerank = Mock(wraps=tools._lcm_recall_rerank)
    monkeypatch.setattr(tools, "_lcm_recall_fts_arm", arm)
    monkeypatch.setattr(tools, "_lcm_recall_rerank", rerank)
    payload = json.loads(tools.lcm_recall({"query": "ANSWER_TOKEN", "limit": limit}, engine=e))
    assert len(payload["hits"]) == limit
    assert [call.kwargs["candidate_limit"] for call in arm.call_args_list] == [limit * 4]
    assert [call.kwargs["window"] for call in rerank.call_args_list] == [50]
