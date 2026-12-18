"""Marked-copy recall through the normal tool, using only synthetic stores."""

import hashlib
import json
import sqlite3
import time
from types import SimpleNamespace

import pytest

from hermes_lcm import message_copy, retrieval_core, tokens, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.mcp_reader import StoreReader
from tests.test_lcm_recall import (
    MockProvider,
    _add_summary,
    _seed_chunk_vectors,
    _seed_summary_vectors,
    recall_engine,  # noqa: F401 - pytest fixture
)

NOW = 1_800_000_000.0
DAY = 86_400.0
ARCHIVE = "archive"
TEXT = "ceramic kiln calibration"


def append(engine, text=TEXT, *, session=ARCHIVE, stored_at=NOW, observed_at=None, sender=None):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(time, "time", lambda: stored_at)
        store_id = engine._store.append(
            session,
            {"role": "user", "content": text, "timestamp": observed_at},
            conversation_id=session,
        )
    if sender is not None:
        assert engine._store.set_sender_if_null(store_id, sender, "synthetic", [session]) == 1
    return store_id


def recall_raw(engine, mode, **args):
    engine._config.recall_hide_copies = mode
    return tools.lcm_recall({"query": TEXT, "scope_bias": 0, **args}, engine=engine)


def recall(engine, mode, **args):
    result = json.loads(recall_raw(engine, mode, **args))
    assert "error" not in result and "timeout" not in result, result
    return result


def assert_succeeded(raw):
    result = json.loads(raw)
    assert "error" not in result and result.get("timeout") is not True, result
    assert result["hits"], result
    return result


def ids(result):
    return [hit["store_id"] for hit in result["hits"]]


def occurrences(copy, timestamp=NOW):
    return {"count": 1, "latest_store_id": copy, "latest_timestamp": timestamp}


def assert_only_status(result, base, status=None, **fields):
    if status is None:
        assert result == base
        return
    response = json.loads(result)
    assert response["provenance"].pop("copy_filter", None) == {
        "mode": "all", "status": status, **fields,
    }
    assert response == json.loads(base)


def groups(result):
    return {
        frozenset([hit["store_id"], *hit.get("duplicate_store_ids", [])])
        for hit in result["hits"]
    }


@pytest.fixture
def engine(recall_engine, monkeypatch):  # noqa: F811 - imported fixture
    recall_engine._config.embeddings_enabled = False
    recall_engine._config.embedding_binary_prescreen = False
    monkeypatch.setattr(time, "time", lambda: NOW)
    monkeypatch.setattr(tools, "resolve_provider", lambda _config: MockProvider())
    return recall_engine


def repeated(engine, *, old=NOW - 90 * DAY, text=TEXT, copy_observed_at=NOW):
    kept = append(engine, text, stored_at=old, observed_at=old)
    copy = append(engine, text, observed_at=copy_observed_at)
    assert message_copy.mark_copies(engine._store)["copies_marked"] == 1
    return kept, copy


def test_g0_existing_stage_groups_only_one_known_host_time(engine):
    first = append(engine, observed_at=NOW - DAY)
    second = append(engine, observed_at=NOW - DAY)
    unstamped = append(engine)
    other_session = append(engine, session="other", observed_at=NOW - DAY)
    result = recall(engine, "off")
    group, = (hit for hit in result["hits"] if hit.get("duplicate_store_ids"))
    assert {group["store_id"], *group["duplicate_store_ids"], unstamped, other_session} == {
        first, second, unstamped, other_session,
    }
    assert len(result["hits"]) == 3
    assert "copy_filter" not in result["provenance"]


def test_marked_family_keeps_other_senders_independent_hit(engine):
    kept = append(engine, stored_at=NOW - DAY, observed_at=NOW - DAY, sender="A")
    copy = append(engine, observed_at=NOW, sender="A")
    independent = append(engine, observed_at=NOW, sender="B")
    assert message_copy.mark_copies(engine._store)["copies_marked"] == 1

    base = recall(engine, "off")
    assert groups(base) == {
        frozenset({store_id}) for store_id in (kept, copy, independent)
    }
    result = recall(engine, "all")
    assert groups(result) == {frozenset({kept, copy}), frozenset({independent})}
    assert next(hit for hit in result["hits"] if hit["store_id"] == independent) == next(
        hit for hit in base["hits"] if hit["store_id"] == independent
    )


def test_marked_families_of_two_senders_stay_separate_in_mixed_time_group(engine):
    first = append(engine, stored_at=NOW - DAY, observed_at=NOW - DAY, sender="A")
    second = append(engine, stored_at=NOW - 2 * DAY, observed_at=NOW - 2 * DAY, sender="B")
    first_copy = append(engine, observed_at=NOW, sender="A")
    second_copy = append(engine, observed_at=NOW, sender="B")
    assert message_copy.mark_copies(engine._store)["copies_marked"] == 2

    assert groups(recall(engine, "off")) == {
        frozenset({store_id}) for store_id in (first, second, first_copy, second_copy)
    }
    assert groups(recall(engine, "all")) == {
        frozenset({first, first_copy}), frozenset({second, second_copy}),
    }


def test_joined_marked_families_report_the_occurrence_with_the_latest_time(engine):
    observed_at = NOW - DAY
    first = append(engine, stored_at=observed_at, observed_at=observed_at, sender="A")
    second = append(engine, stored_at=observed_at, observed_at=observed_at, sender="B")
    first_copy = append(engine, observed_at=observed_at, sender="A")
    second_copy = append(engine, stored_at=NOW - 60, observed_at=observed_at, sender="B")
    assert message_copy.mark_copies(engine._store)["copies_marked"] == 2

    result = recall(engine, "all")
    assert groups(result) == {frozenset({first, first_copy, second, second_copy})}
    hit, = result["hits"]
    assert hit["copy_occurrences"] == {**occurrences(first_copy), "count": 2}


@pytest.mark.parametrize("replay_at", [NOW, NOW - 60], ids=["later", "tied-larger-id"])
def test_marked_family_reports_the_member_occurrence_that_ranked_it(engine, replay_at):
    observed_at = NOW - DAY
    kept = append(engine, stored_at=observed_at, observed_at=observed_at)
    append(engine, stored_at=NOW - 60, observed_at=observed_at)
    assert message_copy.mark_copies(engine._store)["copies_marked"] == 1
    replay = append(engine, stored_at=replay_at, observed_at=observed_at)
    engine._config.embeddings_enabled = True
    _seed_chunk_vectors(engine, [
        (kept, 0, 0, len(TEXT), [1.0, 0.0]),
        (replay, 0, 0, len(TEXT), [1.0, 0.2]),
    ])

    hit, = recall(engine, "all", query="concept", include="verbatim")["hits"]
    assert hit["store_id"] == kept
    assert hit["timestamp"] == observed_at
    assert hit["duplicate_store_ids"] == [replay]
    assert hit["copy_occurrences"] == occurrences(replay, replay_at)


@pytest.mark.parametrize("suffix", ["", " 🧪"], ids=["fts", "like"])
def test_t1_equal_relevance_keeps_the_only_candidate_from_a_family(engine, suffix):
    query = "kiln batch" + suffix
    text = query + " 1007"
    old = NOW - 60 * DAY
    kept = append(engine, text, stored_at=old, observed_at=old)
    for index in range(70):
        timestamp = NOW - (50 * DAY - index)
        append(engine, f"{query} {2000 + index}", session="intervening",
               stored_at=timestamp, observed_at=timestamp)
    copy = append(engine, text, observed_at=NOW)
    assert message_copy.mark_copies(engine._store)["copies_marked"] == 1
    base = recall(engine, "off", query=query)
    assert copy in ids(base) and kept not in ids(base)

    result = recall(engine, "all", query=query)
    family, = (hit for hit in result["hits"] if hit["store_id"] in {copy, kept})
    assert family["store_id"] == copy
    assert family.get("copy_occurrences") == occurrences(copy)
    assert result["provenance"]["copy_filter"]["grouped"] == 0


@pytest.mark.parametrize(("text", "query"), [
    (TEXT, TEXT),
    ("the ceramic kiln", "the"),
], ids=["fts-relevance", "keyword-recency"])
def test_t2_never_counts_a_copy_delivered_next_to_its_family(engine, text, query):
    kept, copy = repeated(engine, text=text)
    for index in range(4):
        append(engine, f"the ceramic records for shelf {index}", session="shelves",
               stored_at=NOW - (index + 1) * DAY)
    base = recall(engine, "off", query=query, limit=3)
    distinct = set(ids(base)) - {kept, copy}
    assert len(distinct) == 2

    result = recall(engine, "all", query=query, limit=3)
    assert distinct <= set(ids(result))
    texts = [engine._store.get(store_id)["content"] for store_id in ids(result)]
    assert len(texts) == len(set(texts))
    hit, = (hit for hit in result["hits"] if hit["store_id"] in {kept, copy})
    assert hit.get("copy_occurrences") == occurrences(copy)
    assert result["provenance"]["copy_filter"] == {"mode": "all", "status": "applied", "grouped": 1}


@pytest.mark.parametrize("limit", [3, 8])
def test_marked_family_includes_unmarked_same_host_time_replay(engine, limit):
    observed_at = NOW - DAY
    copy_stored_at = NOW - 60
    kept = append(engine, stored_at=observed_at, observed_at=observed_at)
    copy = append(engine, stored_at=copy_stored_at, observed_at=observed_at)
    assert message_copy.mark_copies(engine._store)["copies_marked"] == 1
    replay = append(engine, observed_at=observed_at)
    for index in range(4):
        append(engine, f"ceramic kiln shelf {index}", session="shelves",
               stored_at=NOW - (index + 1) * DAY)

    base = recall(engine, "off", limit=limit)
    base_hit, = (hit for hit in base["hits"] if hit["store_id"] in {kept, copy, replay})
    assert base_hit["store_id"] == replay
    assert set(base_hit["duplicate_store_ids"]) == {kept, copy}
    distinct = set(ids(base)) - {replay}
    assert len(distinct) == min(limit - 1, 4)

    result = recall(engine, "all", limit=limit)
    family = [hit for hit in result["hits"] if hit["store_id"] in {kept, copy, replay}]
    assert len(family) == 1
    hit = family[0]
    assert hit["store_id"] == replay
    assert set(hit["duplicate_store_ids"]) == {kept, copy}
    assert hit["copy_occurrences"] == occurrences(replay)
    assert distinct <= set(ids(result))


def test_unmarked_different_host_time_replay_stays_separate(engine):
    observed_at = NOW - DAY
    kept, copy = repeated(engine, old=observed_at, copy_observed_at=observed_at)
    replay = append(engine, observed_at=NOW)

    base = recall(engine, "off")
    assert set(ids(base)) == {kept, copy, replay}
    result = recall(engine, "all")
    assert len(result["hits"]) == 2
    unmarked, = (hit for hit in result["hits"] if hit["store_id"] == replay)
    assert "duplicate_store_ids" not in unmarked
    assert "copy_occurrences" not in unmarked
    family, = (hit for hit in result["hits"] if hit["store_id"] in {kept, copy})
    assert {family["store_id"], *family["duplicate_store_ids"]} == {kept, copy}
    assert family["copy_occurrences"] == occurrences(copy)


def test_unmarked_replay_stays_separate_in_mixed_time_group(engine):
    kept = append(engine, stored_at=NOW - DAY, observed_at=NOW - DAY)
    copy = append(engine, observed_at=NOW)
    other_kept = append(engine, session="other", stored_at=NOW - DAY, observed_at=NOW - DAY)
    other_copy = append(engine, session="other", observed_at=NOW)
    assert message_copy.mark_copies(engine._store)["copies_marked"] == 2
    replay = append(engine, observed_at=NOW)

    result = recall(engine, "all")
    assert groups(result) == {
        frozenset({kept, copy}), frozenset({other_kept, other_copy}), frozenset({replay}),
    }
    for hit in result["hits"]:
        if hit["store_id"] == replay:
            assert "copy_occurrences" not in hit
        else:
            latest = other_copy if hit["store_id"] in {other_kept, other_copy} else copy
            assert hit["copy_occurrences"] == occurrences(latest)


@pytest.mark.parametrize("original", [False, True], ids=["copy", "original"])
def test_t3_reference_strict_summary_keeps_its_only_source(engine, original):
    kept, copy = repeated(engine)
    source = kept if original else copy
    engine._config.embeddings_enabled = True
    node = _add_summary(engine, "Synthetic sketch", session_id=ARCHIVE,
                        created_at=NOW, source_ids=[source])
    _seed_summary_vectors(engine, [(node, [1.0, 0.0])])

    result = recall(engine, "all", query="concept", include="summaries", detail="answer_ready")
    assert result["provenance"]["coverage"]["summary"] == "full"
    assert result["provenance"]["answer_ready"]["summary_leads"][0]["node_id"] == node
    assert ids(result) == [source]
    assert result["hits"][0]["content"] == TEXT
    assert result["hits"][0].get("copy_occurrences") == occurrences(copy)

    summaries = recall(engine, "all", query="concept", include="summaries")
    assert [hit["node_id"] for hit in summaries["hits"]] == [node]
    assert "copy_occurrences" not in summaries["hits"][0]


def test_t4_only_the_copy_matches_the_semantic_arm(engine):
    _, copy = repeated(engine)
    engine._config.embeddings_enabled = True
    _seed_chunk_vectors(engine, [(copy, 0, 0, len(TEXT), [1.0, 0.0])])
    result = recall(engine, "all", query="concept", include="verbatim")
    assert ids(result) == [copy]
    assert result["hits"][0]["arms"] == ["chunk"]
    assert result["hits"][0].get("copy_occurrences") == occurrences(copy)
    assert "duplicate_store_ids" not in result["hits"][0]


def test_only_the_original_matches_the_semantic_arm(engine):
    kept, copy = repeated(engine)
    filler_text = "auxiliary graph"
    filler = append(engine, filler_text, session="other", stored_at=NOW - DAY)
    engine._config.embeddings_enabled = True
    _seed_chunk_vectors(engine, [
        (kept, 0, 0, len(TEXT), [1.0, 0.0]),
        (filler, 0, 0, len(filler_text), [1.0, 0.1]),
    ])

    base = recall(engine, "off", query="concept", include="verbatim")
    assert ids(base) == [filler, kept]
    result = recall(engine, "all", query="concept", include="verbatim")
    assert ids(result) == [kept, filler]
    hit = result["hits"][0]
    assert hit["arms"] == ["chunk"]
    assert hit["timestamp"] == NOW - 90 * DAY
    assert hit["copy_occurrences"] == occurrences(copy)
    assert "duplicate_store_ids" not in hit
    assert result["hits"][1] == base["hits"][0]


@pytest.mark.parametrize("copy_observed_at", [NOW, None], ids=["other-day", "unstamped"])
def test_t5_recency_lift_preserves_first_fused_members_timestamp(engine, copy_observed_at):
    kept, copy = repeated(engine, copy_observed_at=copy_observed_at)
    # The better chunk rank puts the old row first in fusion. Without the
    # group's recency lift the recent filler and copy both outrank that row.
    filler = append(engine, "auxiliary graph", session="other")
    engine._config.embeddings_enabled = True
    _seed_chunk_vectors(engine, [
        (kept, 0, 0, len(TEXT), [1.0, 0.0]),
        (filler, 0, 0, len("auxiliary graph"), [1.0, 0.1]),
        (copy, 0, 0, len(TEXT), [1.0, 0.2]),
    ])
    base = recall(engine, "off", query="concept", include="verbatim")
    assert ids(base) == [filler, copy, kept]
    result = recall(engine, "all", query="concept", include="verbatim")
    assert ids(result) == [kept, filler]
    hit = result["hits"][0]
    assert hit["timestamp"] == NOW - 90 * DAY
    assert hit["duplicate_store_ids"] == [copy]
    assert hit["copy_occurrences"] == occurrences(copy)
    assert hit["score"] > base["hits"][0]["score"]


@pytest.mark.parametrize("failure", ["sqlite", "os", "occurrences", "partial", "closed", "deadline"])
def test_t6_marker_failure_preserves_base_hits_and_provenance(engine, monkeypatch, failure):
    repeated(engine)
    # Failure must preserve ordinary same-host-time grouping as well.
    append(engine, "ceramic kiln handle", observed_at=NOW - DAY)
    append(engine, "ceramic kiln handle", observed_at=NOW - DAY)

    if failure == "closed":
        engine._store.close()
    base = recall_raw(engine, "off")
    if failure in ("sqlite", "os", "occurrences"):
        error = OSError if failure == "os" else sqlite3.DatabaseError

        def fail(*_args):
            raise error("marker read failed")

        method = "copy_occurrences" if failure == "occurrences" else "canonical_of"
        monkeypatch.setattr(message_copy, method, fail)
    elif failure == "partial":
        monkeypatch.setattr(message_copy, "copy_occurrences", lambda *_args: {})
    elif failure == "deadline":
        original = message_copy.canonical_of

        def expire(*args):
            result = original(*args)
            # Advance only the stage's clock after the marker read.
            monkeypatch.setattr(retrieval_core, "time", SimpleNamespace(monotonic=lambda: float("inf")))
            return result

        monkeypatch.setattr(message_copy, "canonical_of", expire)
    result = recall_raw(engine, "all")
    assert_succeeded(base)
    assert_succeeded(result)
    assert_only_status(result, base, "skipped_marker_unavailable")


@pytest.mark.parametrize("table_present", [False, True], ids=["missing-table", "no-marks"])
@pytest.mark.parametrize("detail", ["snippets", "answer_ready"])
def test_t6_empty_lookup_distinguishes_unavailable_table(engine, table_present, detail, monkeypatch):
    append(engine, TEXT + " 🧪", observed_at=NOW)
    if table_present:
        assert message_copy.mark_copies(engine._store)["copies_marked"] == 0
    base = recall_raw(engine, "off", detail=detail)
    assert json.loads(base)["hits"]
    status = "applied" if table_present else "skipped_marker_unavailable"
    assert_only_status(recall_raw(engine, "all", detail=detail), base, status,
                       **({"grouped": 0} if table_present else {}))

    monkeypatch.setattr(tools, "_LCM_RECALL_RESPONSE_CHAR_CAP", len(base))
    base = recall_raw(engine, "off", detail=detail)
    assert json.loads(base)["hits"]
    assert_only_status(recall_raw(engine, "all", detail=detail), base)


def test_lone_copy_receipt_does_not_consume_hit_budget(engine, monkeypatch):
    _, copy = repeated(engine)
    engine._config.embeddings_enabled = True
    _seed_chunk_vectors(engine, [(copy, 0, 0, len(TEXT), [1.0, 0.0])])
    args = {"query": "concept", "include": "verbatim"}
    base = recall(engine, "all", **args)
    assert base["hits"][0]["copy_occurrences"] == occurrences(copy)
    assert base["provenance"].pop("copy_filter") == {"mode": "all", "status": "applied", "grouped": 0}

    cap = len(json.dumps(base))
    monkeypatch.setattr(tools, "_LCM_RECALL_RESPONSE_CHAR_CAP", cap)
    result = recall_raw(engine, "all", **args)
    assert len(result) <= cap
    assert json.loads(result) == base


@pytest.mark.parametrize(("detail", "roomy_digest"), [
    ("snippets", "9122f0e64e20162830c4def9126ad69ed180b7f61197512c0214388443c3c69c"),
    ("answer_ready", "84e10dc23a1f9622b80b5d5cff068c0adbcdd5d0116672fd9391e8f12729ba41"),
], ids=["snippets", "answer_ready"])
def test_grouped_copy_receipt_preserves_fitted_hits_and_event_time(engine, monkeypatch, detail, roomy_digest):
    _, copy = repeated(engine, text=TEXT + " 🧪")
    append(engine, TEXT + " shelf", session="other", observed_at=NOW - DAY)
    roomy = recall_raw(engine, "all", detail=detail)
    # Pin the complete pre-fix bytes for an ordinary family with room to spare.
    assert hashlib.sha256(roomy.encode()).hexdigest() == roomy_digest
    expected = assert_succeeded(roomy)
    assert len(expected["hits"]) == 2
    assert all("event_time" in hit for hit in expected["hits"])
    assert [hit["copy_occurrences"] for hit in expected["hits"] if "copy_occurrences" in hit] == [
        occurrences(copy),
    ]
    assert expected["provenance"]["copy_filter"] == {"mode": "all", "status": "applied", "grouped": 1}
    without_receipt = json.loads(roomy)
    without_receipt["provenance"].pop("copy_filter")
    ensure_ascii = detail == "snippets"

    for response, spare in ((expected, 1), (without_receipt, 0)):
        # answer_ready reports its cap. Match its digit width before measuring.
        if detail == "answer_ready":
            response["provenance"]["answer_ready"]["response_char_cap"] = 1000
        encoded = json.dumps(response, ensure_ascii=ensure_ascii)
        cap = len(encoded) + spare
        if detail == "answer_ready":
            response["provenance"]["answer_ready"]["response_char_cap"] = cap
            encoded = json.dumps(response, ensure_ascii=ensure_ascii)
            assert len(encoded) + spare == cap
        monkeypatch.setattr(tools, "_LCM_RECALL_RESPONSE_CHAR_CAP", cap)
        assert recall_raw(engine, "all", detail=detail) == encoded


def test_t6_marker_deadline_leaves_time_for_normal_delivery(engine, monkeypatch):
    repeated(engine)
    engine._config.recall_query_timeout_s = 1.0
    clock = time.monotonic()
    scanning = False

    def monotonic():
        nonlocal clock
        if scanning:
            clock += 0.01
        return clock

    def slow_marker_read(conn, _ids):
        nonlocal scanning
        scanning = True
        try:
            # Use the real SQLite progress handler with a deterministic clock.
            conn.execute(
                "WITH RECURSIVE nums(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM nums WHERE n<100000)"
                " SELECT sum(n) FROM nums"
            ).fetchone()
        finally:
            scanning = False

    monkeypatch.setattr(time, "monotonic", monotonic)
    monkeypatch.setattr(message_copy, "canonical_of", slow_marker_read)
    base = recall_raw(engine, "off")
    assert "event_time" in assert_succeeded(base)["hits"][0]
    result = recall_raw(engine, "all")
    assert_succeeded(result)
    assert_only_status(result, base, "skipped_marker_unavailable")


@pytest.mark.parametrize(("config", "args"), [
    ({"recall_delivery_order": "time"}, {}),
    ({"recall_adjacent_reply": True}, {}),
    ({"recall_later_statements": 1}, {}),
    ({"recall_min_sessions": 2}, {}),
    ({}, {"min_sessions": 2}),
    ({}, {"detail": "answer_ready", "seen_refs": []}),
], ids=["time", "adjacent", "later", "session-floor-config", "session-floor-arg", "seen"])
def test_t7_excluded_delivery_adds_only_skip_status(engine, config, args, monkeypatch):
    # Keep the existing later-statements elapsed-ms receipt comparable.
    clock = time.monotonic()
    monkeypatch.setattr(tools, "time", SimpleNamespace(time=time.time, monotonic=lambda: clock))
    repeated(engine)
    for key, value in config.items():
        setattr(engine._config, key, value)
    base = recall_raw(engine, "off", **args)
    result = recall_raw(engine, "all", **args)
    assert_succeeded(base)
    assert_succeeded(result)
    assert_only_status(result, base, "skipped_delivery_mode")


@pytest.mark.parametrize("detail", ["snippets", "answer_ready"])
def test_session_delivery_preserves_bytes_and_reported_sizes(engine, detail, monkeypatch):
    monkeypatch.setattr(tokens, "_get_encoder", lambda: None)
    repeated(engine, text=TEXT + " 🧪")
    engine._config.recall_delivery_unit = "session"
    base = recall_raw(engine, "off", detail=detail)
    assert "🧪" in base and json.loads(base)["hits"]
    result = recall_raw(engine, "all", detail=detail)
    assert_only_status(result, base)
    delivery = json.loads(result)["provenance"]["delivery"]
    assert delivery["response_chars"] == len(result) <= delivery["char_budget"]
    actual_tokens = tokens.count_tokens_with_encoder(result, encoder=None)
    assert delivery["response_tokens"] == actual_tokens <= delivery["token_budget"]


def test_t8_read_only_reader_keeps_both_rows(engine):
    kept, copy = repeated(engine)
    reader = StoreReader(engine._store.db_path, engine._hermes_home, config=engine._config)
    base, error = reader.call("lcm_recall", {"query": TEXT})
    assert not error
    assert set(ids(json.loads(base))) == {kept, copy}
    reader.config.recall_hide_copies = "all"
    assert reader.call("lcm_recall", {"query": TEXT}) == (base, False)


def test_t9_handler_groups_only_the_agents_own_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(time, "time", lambda: NOW)
    engine = LCMEngine(
        config=LCMConfig(database_path=str(tmp_path / "recall.db"), embeddings_enabled=False),
        hermes_home=str(tmp_path / "home"),
    )
    args = {"query": TEXT}
    overrides = {"delivery_unit": "hits", "delivery_order": "time"}
    try:
        kept, copy = repeated(engine)
        base = engine.handle_tool_call("lcm_recall", args, **overrides)
        assert set(ids(json.loads(base))) == {kept, copy}
        engine._config.recall_hide_copies = "all"
        assert engine.handle_tool_call("lcm_recall", args, **overrides) == base
        result = json.loads(engine.handle_tool_call("lcm_recall", args))
        assert ids(result) == [copy]
        assert result["hits"][0]["duplicate_store_ids"] == [kept]
    finally:
        engine.shutdown()


@pytest.mark.parametrize(("value", "expected"), [
    (None, "off"), ("off", "off"), (" ALL ", "all"),
    ("same_observed_at", "off"), ("unknown", "off"),
])
def test_t10_config_loader(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("LCM_RECALL_HIDE_COPIES", raising=False)
    else:
        monkeypatch.setenv("LCM_RECALL_HIDE_COPIES", value)
    assert LCMConfig.from_env().recall_hide_copies == expected
