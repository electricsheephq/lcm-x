"""Exact copy markers and their opt-in candidate filters."""

from hashlib import sha256
import json

import pytest

from hermes_lcm import message_copy
from hermes_lcm.message_copy import content_hash, copy_census, mark_copies
from hermes_lcm.store import MessageStore, hidden_copy_clause, message_copy_table_exists
from hermes_lcm.vector_store import EmbeddingIdentity, VectorStore


@pytest.fixture
def store(tmp_path):
    instance = MessageStore(tmp_path / "messages.db")
    try:
        yield instance
    finally:
        instance.close()


def append(store, content="orchard 札幌", *, session="session", conversation="conversation", role="user",
           source="cli", timestamp=100, **fields):
    store_id = store.append(session, {"role": role, "content": content, **fields}, source=source,
                            conversation_id=conversation)
    with store.atomic():
        store.connection.execute("UPDATE messages SET timestamp=? WHERE store_id=?", (timestamp, store_id))
    return store_id


def markers(store):
    return list(store.connection.execute(
        "SELECT store_id, content_hash, copy_of, marked_at FROM lcm_message_copy ORDER BY store_id"
    ))


def test_content_hash_uses_exact_stored_values():
    fields = ("user", "café", None, '[{"id": "xyz"}]', "")
    expected = json.dumps(list(fields), ensure_ascii=False, separators=(",", ":")).encode()
    assert content_hash(*fields) == content_hash(*tuple(fields)) == sha256(expected).hexdigest()
    assert content_hash("user", "cafe", *fields[2:]) != content_hash(*fields)
    assert content_hash(*fields[:2], "", *fields[3:]) != content_hash(*fields)
    assert content_hash("user", b"caf", None, None, None) != content_hash("user", "caf", None, None, None)


def test_mark_copies_resumes_and_checks_live_identity(store, monkeypatch):
    assert not message_copy_table_exists(store.connection)
    assert hidden_copy_clause(store.connection) == ("", [])
    assert copy_census(store.connection) == dict(
        rows_total=0, rows_hashed=0, rows_unhashed=0, copies_marked=0,
        copies_by_role={}, stale_markers=0, table_present=False,
    )
    first, second, third = (append(store) for _ in range(3))
    distinct = [
        append(store, session="other session"), append(store, conversation="other conversation"),
        append(store, source="telegram"), append(store, role="assistant"),
        append(store, tool_call_id="call"), append(store, "orchard 札幌!"),
    ]
    assert not message_copy_table_exists(store.connection)
    # Force hash collisions to prove that the marker still requires actual column equality.
    monkeypatch.setattr(message_copy, "content_hash", lambda *fields: "same hash")
    monkeypatch.setattr(message_copy.time, "time", lambda: 12345.0)
    assert mark_copies(store, batch_rows=2, max_batches=1) == dict(
        rows_hashed=2, copies_marked=1, rows_remaining=7, batches=1, complete=False,
    )
    assert mark_copies(store, batch_rows=2) == dict(
        rows_hashed=7, copies_marked=1, rows_remaining=0, batches=4, complete=True,
    )
    resumed = markers(store)
    assert [(row[0], row[2]) for row in resumed] == [
        (first, None), (second, first), (third, first), *((store_id, None) for store_id in distinct),
    ]
    with store.atomic():
        store.connection.execute("DROP TABLE lcm_message_copy")
    mark_copies(store)
    assert markers(store) == resumed


@pytest.mark.parametrize("query", ["orchard", "札幌"], ids=["fts", "like"])
@pytest.mark.parametrize("mode", ["live", "time_from", "time_to", "deleted", "edited"])
def test_search_copy_filter_preserves_candidates(store, query, mode):
    first = append(store, timestamp=200 if mode == "time_to" else 100)
    second = append(store, timestamp=100 if mode == "time_to" else 200)
    append(store, session="other")
    append(store, conversation="other")
    append(store, role="assistant")
    filters = dict(session_id="session", conversation_id="conversation", role="user", source="cli", sort="relevance")
    without_table = store.search(query, hide_copies=False, **filters)
    mark_copies(store)
    assert [row["store_id"] for row in store.search(query, **filters)] == [
        row["store_id"] for row in without_table
    ]
    assert {row["store_id"] for row in without_table} == {first, second}

    if mode == "time_from":
        filters["time_from"] = 150
    elif mode == "time_to":
        filters["time_to"] = 150
    elif mode == "deleted":
        with store.atomic():
            store.connection.execute("DELETE FROM messages WHERE store_id = ?", (first,))
    elif mode == "edited":
        with store.atomic():
            store.connection.execute("UPDATE messages SET content='edited' WHERE store_id = ?", (first,))
    memory = {"rows": []}
    expected = [first if mode == "live" else second]
    assert [row["store_id"] for row in store.search(query, hide_copies=True, _memory=memory, **filters)] == expected
    assert [row["store_id"] for row in memory["rows"]] == expected
    assert memory.get("like", False) == (query == "札幌")


def test_copy_census_reports_stale_markers_and_unhashed_rows(store):
    first, _, _ = (append(store) for _ in range(3))
    append(store, role="assistant")
    assert copy_census(store.connection)["rows_unhashed"] == 4
    mark_copies(store)
    append(store, role="assistant")
    assert copy_census(store.connection) == dict(
        rows_total=5, rows_hashed=4, rows_unhashed=1, copies_marked=2,
        copies_by_role={"user": 2}, stale_markers=0, table_present=True,
    )
    with store.atomic():
        store.connection.execute("DELETE FROM messages WHERE store_id=?", (first,))
    assert copy_census(store.connection) == dict(
        rows_total=4, rows_hashed=3, rows_unhashed=1, copies_marked=0,
        copies_by_role={}, stale_markers=2, table_present=True,
    )


@pytest.mark.parametrize("binary", [False, True], ids=["exact", "binary"])
def test_knn_copy_filter_needs_live_canonical_chunk_under_same_identity(store, binary):
    pytest.importorskip("numpy")
    first = append(store)
    second = append(store, timestamp=200)
    mark_copies(store)
    vectors = VectorStore(store.db_path)
    try:
        identity = EmbeddingIdentity.canonical("test", "primary", "", 4, "int8", "little", "chunk")
        other = EmbeddingIdentity.canonical("test", "other", "", 4, "int8", "little", "chunk")
        for profile in (identity, other):
            vectors.register_profile(profile.model_name, "test", 4, dtype="int8", task="chunk")

        def write(store_id, index, profile):
            vectors.record_chunk_embedding(
                f"{store_id}:{index}", profile.model_name, [1, 0, 0, 0], store_id=store_id, chunk_index=index,
                char_start=index * 4, char_end=(index + 1) * 4, token_estimate=1, identity=profile,
            )

        def search(hide_copies, **filters):
            result = vectors.knn_chunks(
                [1, 0, 0, 0], model="primary", provider="test", k=10,
                full_scan=True, scan_max_rows=0 if binary else 10, hide_copies=hide_copies, **filters,
            )
            assert result.coverage == ("full_approx" if binary else "full")
            return {row[0] for row in result}

        write(first, 0, other)
        write(second, 0, identity)
        write(second, 1, identity)
        assert search(True) == {f"{second}:0", f"{second}:1"}
        write(first, 0, identity)
        assert search(True) == {f"{first}:0", f"{second}:1"}
        assert search(False) == {f"{first}:0", f"{second}:0", f"{second}:1"}
        assert search(True, since=150) == {f"{second}:0", f"{second}:1"}
        vectors.archive_chunks_for_messages([first])
        assert search(True) == {f"{second}:0", f"{second}:1"}
    finally:
        vectors.close()


@pytest.mark.parametrize("index", ["plain", "names"])
def test_hidden_copy_needs_canonical_in_the_queried_index(store, index):
    # Review r1 (#3259): an FTS index that lacks the canonical must not hide the copy that it does hold.
    first = append(store, "orchard keeper 札幌")
    second = append(store, "orchard keeper 札幌")
    mark_copies(store)
    with store.atomic():
        store.connection.execute(
            "INSERT INTO messages_fts(messages_fts, rowid, content) VALUES('delete', ?, ?)", (first, "orchard keeper 札幌"))
    kwargs = {"matching_names": ["keeper"]} if index == "names" else {}
    off = [row["store_id"] for row in store.search("orchard", **kwargs)]
    assert off == [second]
    assert [row["store_id"] for row in store.search("orchard", hide_copies=True, **kwargs)] == off
    if index == "names":
        # The LIKE path (CJK query) also re-applies the FTS-backed name filter to the canonical.
        like_off = [row["store_id"] for row in store.search("札幌", matching_names=["keeper"])]
        assert like_off == [second]
        assert [row["store_id"] for row in store.search("札幌", hide_copies=True, matching_names=["keeper"])] == like_off


def test_rows_from_different_senders_are_not_copies(store):
    first = append(store, sender_id=None)
    second = append(store)
    with store.atomic():
        store.connection.execute("UPDATE messages SET sender_id='alice', sender_source='test' WHERE store_id=?", (first,))
        store.connection.execute("UPDATE messages SET sender_id='bob', sender_source='test' WHERE store_id=?", (second,))
    mark_copies(store)
    assert [row[2] for row in markers(store)] == [None, None]
    assert {row["store_id"] for row in store.search("orchard", hide_copies=True)} == {first, second}


def test_census_ignores_markers_of_deleted_rows(store):
    first, second = append(store), append(store)
    mark_copies(store)
    with store.atomic():
        store.connection.execute("DELETE FROM messages WHERE store_id=?", (second,))
    census = copy_census(store.connection)
    assert census["rows_hashed"] == 1 and census["stale_markers"] == 0 and census["copies_marked"] == 0
    assert first


@pytest.mark.parametrize("head_copies", [None, {10**9}], ids=["no-head-copies", "head-copies"])
def test_fts_later_pages_keep_their_arguments_with_hide_copies(store, monkeypatch, head_copies):
    # Port review (#3264 onto release/v0.31.0): every pass of the FTS loop must bind the head-copy and hide
    # arguments in their own slots; a mixed-up pass fails or falls back to LIKE.
    import hermes_lcm.store as store_mod

    for i in range(60):
        append(store, f"orchard number {i}")
    append(store, "orchard number 0")  # one marked copy
    mark_copies(store)
    calls = []
    real = store_mod._fetch_ranked_search_rows

    def spy(conn, sql, args):
        calls.append((sql.count("?"), len(args), list(args)))
        return real(conn, sql, args)

    monkeypatch.setattr(store_mod, "_fetch_ranked_search_rows", spy)
    monkeypatch.setattr(store_mod, "should_apply_directness_rank_adjustment", lambda *a, **k: True)
    monkeypatch.setattr(store_mod, "compute_directness_rank_bonus_upper_bound", lambda *a, **k: 1e12)
    memory = {"rows": []}
    store._search_fts("orchard", limit=2, hide_copies=True, _memory=memory, _copy_ids=head_copies)
    assert len(calls) >= 2 and not memory.get("like")
    assert all(placeholders == bound for placeholders, bound, _ in calls)
    if head_copies:
        assert all(json.dumps(sorted(head_copies)) in args for _, _, args in calls)
