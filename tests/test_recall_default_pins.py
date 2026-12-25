"""The page of lcm_recall at default settings, pinned byte for byte from the time before any option existed."""
import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from hermes_lcm import schemas, tools
from tests import test_recall_snippet_windows as windows

make_delivery = windows.make_delivery
recall_engine = windows.recall_engine

GOLDEN = Path(__file__).parent / "fixtures/recall_default_page_golden.json"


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


def test_recall_schema_matches_pinned_bytes():
    encoded = json.dumps(schemas.LCM_RECALL, sort_keys=True)
    # Pin the public schema with the explicit time bounds from #3279 and their event-time descriptions.
    assert hashlib.sha256(encoded.encode()).hexdigest() == "fe260d3327b75c4c20b5ee2214e7b3bbff901d88bb8194f3184f549e6a1bfa4d"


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
