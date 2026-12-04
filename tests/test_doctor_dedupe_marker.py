"""`/lcm doctor dedupe` and `mark` (#3259), and the read helpers the recall filter uses."""

import re
from types import SimpleNamespace

import pytest

from hermes_lcm import doctor_dedupe, message_copy
from hermes_lcm.message_copy import canonical_of, copy_occurrences, hidden_copies, mark_copies
from hermes_lcm.store import MessageStore, message_copy_table_exists


@pytest.fixture
def store(tmp_path):
    instance = MessageStore(tmp_path / "messages.db")
    try:
        yield instance
    finally:
        instance.close()


def append(store, content="orchard 札幌", *, session="session", role="user", timestamp=100):
    store_id = store.append(session, {"role": role, "content": content}, source="cli", conversation_id="conversation")
    with store.atomic():
        store.connection.execute("UPDATE messages SET timestamp=? WHERE store_id=?", (timestamp, store_id))
    return store_id


def test_census_is_read_only_and_mark_resumes(store, monkeypatch):
    engine = SimpleNamespace(_store=store)
    first = append(store, timestamp=1)
    for i in range(4):
        append(store, timestamp=2 + i)
    text = doctor_dedupe._doctor_dedupe_text(engine)
    assert "table_present: false" in text and "rows_unhashed: 5" in text
    assert not message_copy_table_exists(store.connection)

    real = message_copy.mark_copies
    monkeypatch.setattr(doctor_dedupe, "mark_copies",
                        lambda store, time_budget_s: real(store, batch_rows=2, max_batches=1))
    partial = doctor_dedupe._doctor_dedupe_mark_text(engine)
    assert "complete: false" in partial and "Run /lcm doctor dedupe mark again to resume." in partial
    monkeypatch.setattr(doctor_dedupe, "mark_copies", real)
    done = doctor_dedupe._doctor_dedupe_mark_text(engine)
    assert "complete: true" in done
    text = doctor_dedupe._doctor_dedupe_text(engine)
    assert "copies_marked: 4" in text and 'copies_by_role: {"user": 4}' in text
    assert store.connection.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 5
    assert first


def test_copy_occurrences_counts_live_copies_with_the_latest(store):
    kept = append(store, timestamp=10)
    copies = [append(store, timestamp=t) for t in (20, 30, 40)]
    other = append(store, "different", timestamp=50)
    assert copy_occurrences(store.connection, [kept]) == {}  # no table yet
    mark_copies(store)
    assert copy_occurrences(store.connection, [kept, other, copies[0]]) == {kept: (3, copies[-1], 40.0)}
    # A copy whose text changed is no longer counted, so the latest moves back.
    with store.atomic():
        store.connection.execute("UPDATE messages SET content='edited' WHERE store_id=?", (copies[-1],))
    assert copy_occurrences(store.connection, [kept]) == {kept: (2, copies[1], 30.0)}
    assert store.connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='index' AND name='idx_lcm_message_copy_of'").fetchone()


def test_hidden_copies_applies_the_time_window_to_the_kept_row(store):
    kept = append(store, timestamp=10)
    copy = append(store, timestamp=20)
    lone = append(store, "lone", timestamp=30)
    assert hidden_copies(store.connection, [kept, copy, lone]) == set()  # no table yet
    mark_copies(store)
    assert hidden_copies(store.connection, [kept, copy, lone]) == {copy}
    # The kept row is outside the window: the copy stays visible.
    assert hidden_copies(store.connection, [copy], time_from=15) == set()
    assert hidden_copies(store.connection, [copy], time_to=15) == {copy}
    with store.atomic():
        store.connection.execute("DELETE FROM messages WHERE store_id=?", (kept,))
    assert hidden_copies(store.connection, [copy]) == set()


def test_kept_row_lookup_is_bounded_by_the_copy_key(store):
    # Review (#3259): the same text repeated many times in other sessions must not make each lookup walk it.
    for session in range(30):
        for _ in range(5):
            append(store, "continue", session=f"busy-{session}")
    kept = append(store, "continue", session="quiet")
    copy = append(store, "continue", session="quiet")
    mark_copies(store, batch_rows=7)
    conn = store.connection
    assert conn.execute("SELECT copy_of FROM lcm_message_copy WHERE store_id=?", (copy,)).fetchone() == (kept,)
    assert conn.execute("SELECT COUNT(*) FROM lcm_message_copy WHERE copy_of IS NULL").fetchone()[0] == 31
    key = conn.execute("SELECT copy_key FROM lcm_message_copy WHERE store_id=?", (copy,)).fetchone()[0]
    plan = " ".join(str(row[-1]) for row in conn.execute(
        "EXPLAIN QUERY PLAN SELECT store_id FROM lcm_message_copy WHERE copy_key = ? AND copy_of IS NULL "
        "ORDER BY store_id LIMIT 1", (key,)))
    assert "idx_lcm_message_copy_key" in plan


def test_session_delete_removes_its_markers(store):
    kept, copy = append(store), append(store)
    other = append(store, session="other")
    mark_copies(store)
    store.delete_session_messages("session")
    rows = {row[0] for row in store.connection.execute("SELECT store_id FROM lcm_message_copy")}
    assert rows == {other} and not {kept, copy} & rows


def test_mark_prunes_markers_of_rows_an_older_release_deleted(store):
    # Review (#3259): an older release deletes rows without their markers; mark drops those markers.
    kept, copy = append(store), append(store)
    mark_copies(store)
    with store.atomic():
        store.connection.execute("DELETE FROM messages WHERE store_id=?", (copy,))  # what an older release does
    mark_copies(store)
    assert {row[0] for row in store.connection.execute("SELECT store_id FROM lcm_message_copy")} == {kept}


@pytest.mark.parametrize(("kept_at", "copy_at", "hidden"), [
    (5.0, 5.0, True), (5.0, 6.0, False), (None, None, False), (5.0, None, False),
], ids=["same", "different", "both-unknown", "copy-unknown"])
def test_same_observed_at_option_hides_only_same_known_host_time(store, kept_at, copy_at, hidden):
    # her-fix request (#3259): an opt-in narrower filter, issue 1681's same-host-time rule.
    kept, copy = append(store, timestamp=10), append(store, timestamp=20)
    with store.atomic():
        store.connection.executemany("UPDATE messages SET observed_at=? WHERE store_id=?",
                                     [(kept_at, kept), (copy_at, copy)])
    mark_copies(store)
    assert hidden_copies(store.connection, [copy]) == {copy}
    assert hidden_copies(store.connection, [copy], same_observed_at=True) == ({copy} if hidden else set())
    found = {row["store_id"] for row in store.search("orchard", hide_copies=True, hide_copies_same_observed_at=True)}
    assert found == ({kept} if hidden else {kept, copy})
    like = {row["store_id"] for row in store.search("札幌", hide_copies=True, hide_copies_same_observed_at=True)}
    assert like == ({kept} if hidden else {kept, copy})


def test_mark_makes_progress_before_pruning(store, monkeypatch):
    # Review (#3259): the orphan scan runs only after marking completes, so it never stalls a resumable run.
    for _ in range(3):
        append(store)
    calls = []
    monkeypatch.setattr(message_copy, "_prune_orphan_markers", lambda store: calls.append(1))
    first = mark_copies(store, batch_rows=1, max_batches=1)
    assert first["rows_hashed"] == 1 and not first["complete"] and calls == []
    assert mark_copies(store)["complete"] and calls == [1]


def test_canonical_of_maps_live_copies_to_their_kept_row(store):
    # her-fix seam (#3259, PR 3277): recall folds copies after ranking and needs each copy's kept row.
    kept = append(store, timestamp=10)
    copies = [append(store, timestamp=t) for t in (20, 30)]
    other_kept = append(store, "different", timestamp=40)
    other_copy = append(store, "different", timestamp=50)
    lone = append(store, "lone", timestamp=60)
    everyone = [kept, *copies, other_kept, other_copy, lone]
    assert canonical_of(store.connection, everyone) == {}  # no table yet
    assert canonical_of(store.connection, []) == {}
    mark_copies(store)
    expected = {copies[0]: kept, copies[1]: kept, other_copy: other_kept}
    assert canonical_of(store.connection, everyone) == expected
    assert canonical_of(store.connection, [kept, lone, 10**9]) == {}
    assert set(canonical_of(store.connection, everyone)) == hidden_copies(store.connection, everyone)
    # No time window: a copy maps even where a windowed filter keeps it, because its kept row is out of scope.
    assert hidden_copies(store.connection, [copies[0]], time_from=15) == set()
    assert canonical_of(store.connection, [copies[0]]) == {copies[0]: kept}
    # Stale markers map nothing: an edited copy, and a copy whose kept row is gone.
    with store.atomic():
        store.connection.execute("UPDATE messages SET content='edited' WHERE store_id=?", (copies[1],))
        store.connection.execute("DELETE FROM messages WHERE store_id=?", (other_kept,))
    assert canonical_of(store.connection, everyone) == {copies[0]: kept}
    assert set(canonical_of(store.connection, everyone)) == hidden_copies(store.connection, everyone)


@pytest.mark.parametrize(("kept_at", "copy_at", "hidden"), [
    (5.0, 5.0, True), (5.0, 6.0, False), (None, None, False), (5.0, None, False), (None, 5.0, False),
], ids=["same", "different", "both-unknown", "copy-unknown", "kept-unknown"])
def test_canonical_of_and_occurrences_follow_same_observed_at(store, kept_at, copy_at, hidden):
    kept, copy = append(store, timestamp=10), append(store, timestamp=20)
    with store.atomic():
        store.connection.executemany("UPDATE messages SET observed_at=? WHERE store_id=?",
                                     [(kept_at, kept), (copy_at, copy)])
    mark_copies(store)
    conn = store.connection
    assert canonical_of(conn, [kept, copy]) == {copy: kept}
    assert canonical_of(conn, [kept, copy], same_observed_at=True) == ({copy: kept} if hidden else {})
    assert set(canonical_of(conn, [copy], same_observed_at=True)) == hidden_copies(conn, [copy], same_observed_at=True)
    assert copy_occurrences(conn, [kept]) == {kept: (1, copy, 20.0)}
    assert copy_occurrences(conn, [kept], same_observed_at=True) == ({kept: (1, copy, 20.0)} if hidden else {})


def test_canonical_of_is_one_indexed_lookup(store):
    # The helper's own query, on an analyzed store, where the planner would otherwise prefer the marker index.
    for session in range(10):
        for _ in range(3):
            append(store, session=f"s{session}")
    mark_copies(store)
    conn = store.connection
    conn.execute("ANALYZE")
    sql = []
    conn.set_trace_callback(sql.append)
    try:
        mapped = canonical_of(conn, [2, 3])
    finally:
        conn.set_trace_callback(None)
    query = next(statement for statement in sql if "json_each" in statement)
    plan = [str(row[-1]) for row in conn.execute("EXPLAIN QUERY PLAN " + query)]
    # Older SQLite spells a step "SCAN TABLE json_each AS wanted"; match the operation and alias, not the wording.
    assert re.match(r"SCAN (TABLE \S+ AS )?wanted\b", plan[0])
    for alias in ("c", "m", "k"):
        assert any(re.match(rf"SEARCH (TABLE \S+ AS )?{alias}\b", step) for step in plan[1:]), plan
    assert not any(step.startswith("SCAN") for step in plan[1:])
    assert mapped == {2: 1, 3: 1}
