"""Marked-copy recall over synthetic rows and the suite's stand-in vectors."""

import json
import time

import pytest

from hermes_lcm import message_copy, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.mcp_reader import StoreReader
from tests.test_lcm_recall import (
    MockProvider,
    _add_summary,
    _seed_chunk_vectors,
    _seed_summary_vectors,
    recall_engine,  # noqa: F401 - pytest fixture
)

NOW = 1_800_000_000.0
DAY = 86400.0
TEXT = "ceramic kiln calibration"


def append(engine, text=TEXT, *, session="archive", stored_at=NOW, observed_at=None):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(time, "time", lambda: stored_at)
        return engine._store.append(
            session,
            {"role": "user", "content": text, "timestamp": observed_at},
            conversation_id=session,
        )


def recall(engine, mode, **args):
    engine._config.recall_hide_copies = mode
    raw = tools.lcm_recall({"query": TEXT, "scope_bias": 0, **args}, engine=engine)
    result = json.loads(raw)
    assert "error" not in result and "timeout" not in result, result
    return result


def ids(result):
    return [hit["store_id"] for hit in result["hits"]]


@pytest.fixture
def engine(recall_engine, monkeypatch):  # noqa: F811 - imported fixture
    recall_engine._config.embeddings_enabled = False
    recall_engine._config.embedding_binary_prescreen = False
    monkeypatch.setattr(time, "time", lambda: NOW)
    monkeypatch.setattr(tools, "resolve_provider", lambda _config: MockProvider())
    return recall_engine


def repeated(engine, *, old=NOW - 90 * DAY, text=TEXT):
    kept = append(engine, text, stored_at=old, observed_at=old)
    copy = append(engine, text, observed_at=NOW)
    assert message_copy.mark_copies(engine._store)["copies_marked"] == 1
    return kept, copy


@pytest.mark.parametrize("vectors", [False, True], ids=["fts", "chunks"])
def test_base_marked_copies_are_visible_with_setting_off(engine, vectors):
    kept, copy = repeated(engine)
    engine._config.embeddings_enabled = vectors
    if vectors:
        _seed_chunk_vectors(engine, [(i, 0, 0, len(TEXT), [1.0, 0.0]) for i in (kept, copy)])
    response = recall(engine, "off", include="verbatim")
    print([(h["store_id"], h["arms"], h["score"]) for h in response["hits"]])
    assert ids(response) == [copy, kept]
    assert all(hit["arms"] == (["chunk", "fts"] if vectors else ["fts"])
               for hit in response["hits"])
    assert "copy_filter" not in response["provenance"]
    assert all("copy_occurrences" not in hit for hit in response["hits"])


def test_t1_marked_crowding_refills_fts(engine):
    target = append(engine, "ceramic kiln wiring is documented in the maintenance handbook",
                    session="target", stored_at=NOW - DAY)
    kept = append(engine)
    for _ in range(60):
        append(engine)
    assert message_copy.mark_copies(engine._store)["copies_marked"] == 60
    assert target not in ids(recall(engine, "off"))
    assert set(ids(recall(engine, "all"))) == {kept, target}


def test_t2_different_host_days_are_only_hidden_in_all_mode(engine, monkeypatch):
    kept, copy = repeated(engine)
    real_lookup = message_copy.copy_occurrences
    calls = []

    def lookup(conn, store_ids):
        calls.append(set(store_ids))
        return real_lookup(conn, store_ids)

    monkeypatch.setattr(message_copy, "copy_occurrences", lookup)
    result = recall(engine, "all")
    assert ids(result) == [kept]
    assert result["hits"][0]["copy_occurrences"] == {
        "count": 1, "latest_store_id": copy, "latest_timestamp": NOW,
    }
    assert calls == [{kept}]
    assert result["provenance"]["copy_filter"]["mode"] == "all"
    assert set(ids(recall(engine, "same_observed_at"))) == {kept, copy}


def test_t3_recent_copy_keeps_old_canonical_on_the_page(engine):
    text = "ceramic kiln calibration target 🧪"
    kept = append(engine, text, stored_at=NOW - 90 * DAY, observed_at=NOW - 90 * DAY)
    for i in range(220):
        append(engine, f"ceramic kiln calibration filler {i:03d} 🧪", session=f"filler-{i}",
               stored_at=NOW - DAY)
    copy = append(engine, text, observed_at=NOW)
    assert message_copy.mark_copies(engine._store)["copies_marked"] == 1
    query = "ceramic kiln calibration 🧪"
    off = recall(engine, "off", query=query, limit=1)
    assert ids(off) == [copy]
    assert kept not in {row["store_id"] for row in engine._store.search(
        query, sort="recency", limit=200, hide_copies=True,
    )}
    result = recall(engine, "all", query=query, limit=1)
    assert ids(result) == [kept]
    assert result["hits"][0]["score"] == off["hits"][0]["score"]
    assert result["hits"][0]["timestamp"] == NOW - 90 * DAY


def test_t4_unmarked_store_is_byte_identical(engine):
    append(engine, observed_at=NOW - DAY)
    append(engine, observed_at=NOW)
    raw = tools.lcm_recall({"query": TEXT}, engine=engine)
    engine._config.recall_hide_copies = "all"
    assert tools.lcm_recall({"query": TEXT}, engine=engine) == raw


def test_t5_private_key_is_ignored_in_recall_and_grep(engine):
    repeated(engine)
    recall_args = {"query": TEXT}
    grep_args = {"query": TEXT, "session_scope": "all"}
    grep_base = tools.lcm_grep(grep_args, engine=engine)
    for func, args in [(tools.lcm_recall, recall_args), (tools.lcm_grep, grep_args)]:
        expected = func(args, engine=engine)
        assert func({**args, "_recall_hide_copies": "all"}, engine=engine) == expected
    engine._config.recall_hide_copies = "all"
    assert tools.lcm_grep(grep_args, engine=engine) == grep_base
    assert tools.lcm_grep({**grep_args, "_recall_hide_copies": "all"}, engine=engine) == grep_base
    ordinary = tools.lcm_recall(recall_args, engine=engine)
    assert tools.lcm_recall({**recall_args, "_recall_hide_copies": "off"}, engine=engine) == ordinary


def test_internal_fts_and_read_only_reader_keep_both_rows(engine):
    kept, copy = repeated(engine)
    reader = StoreReader(engine._store.db_path, engine._hermes_home, config=engine._config)
    base, error = reader.call("lcm_recall", {"query": TEXT})
    assert not error
    assert set(ids(json.loads(base))) == {kept, copy}
    reader.config.recall_hide_copies = "all"
    assert reader.call("lcm_recall", {"query": TEXT}) == (base, False)

    engine._config.recall_hide_copies = "all"
    hits, error = tools._lcm_recall_fts_arm(
        engine, TEXT, candidate_limit=10, deadline=time.monotonic() + 2,
        excluded_session_ids=set(),
    )
    assert error is None
    assert {hit["store_id"] for hit in hits} == {kept, copy}


@pytest.mark.parametrize("cap", [0, 2], ids=["exact", "bounded"])
def test_t6_chunk_filter_only_on_exact_scan(engine, cap):
    kept, copy = repeated(engine)
    filler = append(engine, "auxiliary graph", session="other")
    engine._config.embeddings_enabled = True
    engine._config.recall_scan_max_rows = cap
    _seed_chunk_vectors(engine, [(i, 0, 0, len(TEXT), [1.0, 0.0]) for i in (kept, copy)]
                        + [(filler, 0, 0, 15, [0.0, 1.0])])
    args = {"query": "concept", "include": "verbatim"}
    before = recall(engine, "off", **args)
    result = recall(engine, "all", **args)
    assert copy in ids(before)
    assert result["provenance"]["coverage"]["chunk"] == ("bounded" if cap else "full")
    if cap:
        assert ids(result) == ids(before)
        assert result["provenance"]["copy_filter"]["chunk"] == "skipped_bounded_scan"
    else:
        assert kept in ids(result) and copy not in ids(result)


@pytest.mark.parametrize(("value", "expected"), [
    (None, "off"), ("off", "off"), ("all", "all"),
    ("same_observed_at", "same_observed_at"), ("unknown", "off"),
])
def test_t7_config_loader(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("LCM_RECALL_HIDE_COPIES", raising=False)
    else:
        monkeypatch.setenv("LCM_RECALL_HIDE_COPIES", value)
    assert LCMConfig.from_env().recall_hide_copies == expected


def test_reference_strict_summary_filters_sources_and_keeps_leads(engine):
    kept, copy = repeated(engine)
    engine._config.embeddings_enabled = True
    node = _add_summary(engine, "Synthetic sketch", session_id="archive",
                        created_at=NOW, source_ids=[kept, copy])
    _seed_summary_vectors(engine, [(node, [1.0, 0.0])])
    args = {"include": "summaries", "detail": "answer_ready"}
    assert set(ids(recall(engine, "off", **args))) == {kept, copy}
    result = recall(engine, "all", **args)
    assert ids(result) == [kept]
    assert result["provenance"]["answer_ready"]["summary_leads"][0]["node_id"] == node
    snippets = recall(engine, "all", include="summaries")
    assert [hit["node_id"] for hit in snippets["hits"]] == [node]
    assert "copy_occurrences" not in snippets["hits"][0]
