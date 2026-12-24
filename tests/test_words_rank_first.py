"""The word search ranks inside the words index first (#3003): same answers as the full statement, fewer rows read."""
import random
import sqlite3

import pytest

from hermes_lcm import db_bootstrap, message_copy, store as sm

T0 = 1_780_000_000.0
LIMITS = (1, 2, 25, 50, 200, 700)
HEAD = "[Recent Summary (d0, node 7)]\nalpha filler summary\n[Expand for details: alpha]"  # looks like a stored summary


def _open(path, monkeypatch, rows):
    """A store of ``rows``: (session, source, conversation, role, content, timestamp, observed_at)."""
    monkeypatch.setattr(db_bootstrap, "dispatch_background_stem_backfill", lambda *a: None)
    store = sm.MessageStore(path)
    store.connection.executemany(
        "INSERT INTO messages(session_id,source,conversation_id,role,content,timestamp,observed_at) "
        "VALUES(?,?,?,?,?,?,?)", rows)
    store.connection.execute("INSERT INTO messages_fts_stem(messages_fts_stem) VALUES('rebuild')")
    store.connection.commit()
    return store


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    """3,000 equal texts and 2,500 different ones, with mixed roles, times, sessions, sources and conversations."""
    pick = random.Random(3)
    texts = ["alpha beta gamma delta"] * 3000 + [
        " ".join(pick.choices(["alpha", "beta", "gamma", "delta", "running", "runs", "filler"], k=pick.randint(1, 30)))
        for _ in range(2500)
    ] + ["rare zebra"] * 3 + [HEAD] * 40
    pick.shuffle(texts)
    rows = []
    for i, text in enumerate(texts):
        written = T0 + (i // 5) * 10
        # No event time, equal, long before, as late as trusted, a little too late, far in the future, before 2000.
        observed = (None, written, written - 20_000, written + 300, written + 301, written + 1e9, 5.0)[i % 7]
        rows.append((f"s{i % 7}" if i % 50 else "small", ("cli", "telegram", "", None)[i % 4], f"c{i % 3}",
                     pick.choice(["user", "assistant", "tool", "system"]), text, written, observed))
    with pytest.MonkeyPatch.context() as patch:
        result = _open(tmp_path_factory.mktemp("words") / "words.db", patch, rows)
    assert message_copy.mark_copies(result)["copies_marked"] > 1000
    yield result
    result.close()


def _both(store, monkeypatch, query, **options):
    """The full statement's answer, the new answer, and the rows of each rank-first try (None: not proven)."""
    options.setdefault("sort", "relevance")
    tries, rank_first = [], sm._fetch_rank_first_rows

    def recorded(*args, **kwargs):
        rows = rank_first(*args, **kwargs)
        tries.append(None if rows is None else len(rows))
        return rows

    with monkeypatch.context() as patch:
        patch.setattr(sm, "_fetch_rank_first_rows", lambda *a, **k: None)
        full = store.search(query, **options)
        patch.setattr(sm, "_fetch_rank_first_rows", recorded)
        actual = store.search(query, **options)
    return full, actual, tries


OR = {"allow_operators": True}
CASES = {
    "one word": ("alpha", {}),
    "all words": ("alpha gamma", {}),
    "many words": ("alpha OR beta OR filler OR zebra", OR),
    "quoted": ('"alpha beta"', {}),
    "quoted and a word": ('"alpha beta" OR running', OR),
    "agent operators": ("running OR filler NOT gamma", {"agent_operators": True}),
    "broken agent operators": ("alpha OR", {"agent_operators": True}),
    "a word that is nowhere": ("nowhere", {}),
    "fewer hits than the limit": ("zebra", {}),
    "stem index": ("run filler", {"stemmed": True}),
    "from": ("alpha beta", {"time_from": T0 + 9_000}),
    "until": ("alpha beta", {"time_to": T0 + 1_000}),
    "from and until": ("alpha OR filler", {"time_from": T0 + 4_000, "time_to": T0 + 4_500, **OR}),
    "from in the future": ("alpha", {"time_from": T0 + 1e8}),
    "one session": ("alpha OR filler", {"session_id": "s3", **OR}),
    "a small session": ("alpha OR filler", {"session_id": "small", **OR}),
    "a session that is nowhere": ("alpha", {"session_id": ""}),
    "one session from": ("alpha", {"session_id": "s3", "time_from": T0 + 9_000}),
    "left-out sessions": ("alpha OR filler", {"exclude_session_ids": {"s1", "s2"}, **OR}),
    "role": ("alpha filler", {"role": "tool"}),
    "source": ("alpha filler", {"source": "telegram"}),
    "unknown source": ("alpha filler", {"source": "unknown"}),
    "conversation": ("alpha filler", {"conversation_id": "c2"}),
    "names": ("alpha filler", {"matching_names": ["running", "zebra"]}),
    "no names": ("alpha filler", {"matching_names": []}),
    "copies hidden": ("alpha OR filler", {"hide_copies": True, **OR}),
    "copies hidden, same time, from": (
        "alpha OR filler", {"hide_copies": True, "hide_copies_same_observed_at": True, "time_from": T0 + 9_000, **OR}),
    "everything": ("alpha OR filler", {
        "session_id": "s3", "role": "user", "source": "cli", "conversation_id": "c1", "time_from": T0 + 100,
        "time_to": T0 + 9_000, "exclude_session_ids": {"s1"}, **OR}),
}


NO_HITS = {"a word that is nowhere", "from in the future", "a session that is nowhere", "no names"}


@pytest.mark.parametrize("keys", [20_000, 300])  # 300: the kept ids end long before the matches do.
@pytest.mark.parametrize("case", CASES)
def test_same_answers_as_the_full_statement(store, monkeypatch, case, keys):
    monkeypatch.setattr(sm, "_RANK_FIRST_KEYS", keys)
    monkeypatch.setattr(store, "_stem_state", lambda: "ready")
    query, options = CASES[case]
    for limit in LIMITS:
        full, actual, _ = _both(store, monkeypatch, query, limit=limit, **options)
        assert actual == full, limit
        assert bool(actual) is (case not in NO_HITS)


@pytest.mark.parametrize("keys", [20_000, 300])
def test_same_answers_without_event_time_dates(store, monkeypatch, keys):
    monkeypatch.setattr(sm, "_RANK_FIRST_KEYS", keys)
    monkeypatch.setattr(store, "_event_time_dates", False)
    for case in ("from", "until", "from and until", "one session from", "everything"):
        query, options = CASES[case]
        for limit in LIMITS:
            full, actual, _ = _both(store, monkeypatch, query, limit=limit, **options)
            assert actual == full, (case, limit)


@pytest.mark.parametrize("keys", [20_000, 300])
def test_same_answers_with_stored_head_copies(store, monkeypatch, keys):
    """A stored copy of a summary stays out, whether or not it is among the rows the new statement returns."""
    copies = {row[0] for row in store.connection.execute(
        "SELECT store_id FROM messages WHERE content = ? AND store_id % 2", (HEAD,))}
    monkeypatch.setattr(sm, "known_head_copy_ids", lambda *a: copies)
    monkeypatch.setattr(sm, "_RANK_FIRST_KEYS", keys)
    found = set()
    for query in ("summary alpha", "alpha filler", "summary"):
        for limit in LIMITS:
            full, actual, _ = _both(store, monkeypatch, query, limit=limit)
            assert actual == full, (query, limit)
            found |= {row["store_id"] for row in actual if row["content"] == HEAD}
    assert found and not found & copies


def test_which_statement_answers(store, monkeypatch):
    """Equal answers prove nothing for a case that always falls back, so pin which statement answered."""
    def tries(case, limit):
        full, actual, seen = _both(store, monkeypatch, CASES[case][0], limit=limit, **CASES[case][1])
        assert actual == full
        assert len(seen) == 1
        return seen[0]

    assert tries("many words", 50) >= 50
    assert tries("one session", 50) >= 50
    assert tries("from and until", 50) >= 50
    assert tries("everything", 50) > 0
    assert tries("fewer hits than the limit", 50) == 3
    assert tries("from in the future", 50) == 0
    # 3,000 equal texts: more ties than a first page holds, then all of them on one page.
    assert tries("quoted", 50) is None
    assert tries("quoted", 700) > 3000
    # With few kept ids: enough for the best hits of all, not for many hits behind a filter.
    monkeypatch.setattr(sm, "_RANK_FIRST_KEYS", 300)
    assert tries("many words", 50) >= 50
    assert tries("role", 200) is None
    # One small session has its own set of ids, so the other sessions cannot use up the kept ones.
    assert tries("a small session", 200) > 50
    monkeypatch.setattr(sm, "_RANK_FIRST_RANGE_IDS", 10)
    assert tries("a small session", 200) is None


def test_a_date_narrows_the_words_index_only_with_few_sessions(store, monkeypatch):
    """Without a session the range asks the index once per session, so their number is bounded too (#3829)."""
    sessions = store.connection.execute("SELECT count(DISTINCT session_id) FROM messages").fetchone()[0]
    newest = T0 + 10_000
    for limit, narrowed in ((sessions, True), (sessions - 1, False)):
        monkeypatch.setattr(sm, "_RANK_FIRST_RANGE_SESSIONS", limit)
        assert (sm._written_range_sql(store.connection, None, newest) is not None) is narrowed
        assert sm._written_range_sql(store.connection, "small", newest) is not None
        full, actual, _ = _both(store, monkeypatch, "alpha", limit=25, time_from=newest)
        assert actual == full != []


def test_the_walk_over_the_sessions_ends_at_its_bound(tmp_path, monkeypatch):
    store = _open(tmp_path / "many.db", monkeypatch, [(f"s{i:04d}", "cli", "c", "user", "alpha", T0 + i, None) for i in range(800)])
    steps = []
    monkeypatch.setattr(sm, "_RANK_FIRST_RANGE_SESSIONS", 5)
    store.connection.set_progress_handler(lambda: steps.append(1), 1)
    try:
        assert sm._written_range_sql(store.connection, None, T0 + 900) is None
        assert len(steps) < 800  # not even one step for every session
    finally:
        store.connection.set_progress_handler(None, 0)
        store.close()


@pytest.mark.parametrize("sort", ["recency", "hybrid", None])
def test_other_orders_keep_the_full_statement(store, monkeypatch, sort):
    assert _both(store, monkeypatch, "alpha", sort=sort, limit=5)[2] == []


def _varied(count, session="wide"):
    """Texts with different ranks, so that a page has no ties beyond it."""
    return [(session, "cli", "c", "user", "alpha beta " * (1 + i % 20) + "filler " * (i // 20 + i % 7), T0 + i, None)
            for i in range(count)]


def test_store_without_the_session_time_index(tmp_path, monkeypatch):
    store = _open(tmp_path / "old.db", monkeypatch, _varied(600) + _varied(40, "small"))
    try:
        store.connection.execute("DROP INDEX idx_msg_session_ts")
        for options in ({"session_id": "small"}, {"time_from": T0 + 500}, {}):
            for keys in (20_000, 100):
                monkeypatch.setattr(sm, "_RANK_FIRST_KEYS", keys)
                full, actual, tries = _both(store, monkeypatch, "alpha beta", limit=5, **options)
                assert len(actual) == 5 and actual == full
                assert len(tries) == 1
    finally:
        store.close()


def test_start_date_where_the_tolerance_rounds_up(tmp_path, monkeypatch):
    """Floats are coarser from 2**30 on: this written time plus 300 is this event time, but minus 300 it is not."""
    written, seen = 1073741524.0000004, 1073741824.0000005
    store = _open(tmp_path / "edge.db", monkeypatch, [("s", "cli", "c", "user", "alpha beta", written, seen)])
    try:
        assert written < seen - 300
        full, actual, _tries = _both(store, monkeypatch, "alpha beta", limit=5, time_from=seen)
        assert len(full) == 1 and actual == full
    finally:
        store.close()


def test_too_big_for_one_value(tmp_path, monkeypatch, caplog):
    store = _open(tmp_path / "big.db", monkeypatch, [
        ("s", "cli", "c", "user", "alpha beta " + "filler " * (1000 + i), T0 + i, None) for i in range(20)])
    try:
        expected = store.search("alpha beta", limit=10, sort="relevance")
        old = store.connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 16_384)  # one row fits, ten do not
        try:
            full, actual, tries = _both(store, monkeypatch, "alpha beta", limit=10)
        finally:
            store.connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, old)
        assert tries == [None]
        assert len(actual) == 10 and actual == full == expected
        assert sum("running the full statement" in r.getMessage() for r in caplog.records) == 1
    finally:
        store.close()


def test_interrupt_goes_up_and_nothing_runs_after_it(store, monkeypatch):
    conn, statements, stop = store.connection, [], []

    def trace(sql):
        if not sql.startswith("--"):  # FTS5's own reads
            statements.append(sql)
        if "best AS MATERIALIZED" in sql:
            stop.append(True)

    monkeypatch.setattr(store, "_search_like", lambda *a, **k: pytest.fail("LIKE ran after an interrupt"))
    conn.set_trace_callback(trace)
    conn.set_progress_handler(lambda: bool(stop), 100)
    try:
        with pytest.raises(sqlite3.OperationalError) as caught:
            store.search("alpha OR filler", limit=50, sort="relevance", allow_operators=True)
    finally:
        conn.set_progress_handler(None, 0)
        conn.set_trace_callback(None)
    assert caught.value.sqlite_errorcode == sqlite3.SQLITE_INTERRUPT
    assert len(statements) == 1


@pytest.mark.parametrize("options", [
    {}, {"exclude_session_ids": {"other"}}, {"session_id": "small"}, {"time_from": T0 + 1e6}], ids=str)
def test_message_rows_looked_up_do_not_grow_with_the_matches(tmp_path, monkeypatch, options):
    """Counted, not timed: a first filter that every row passes counts each message row the ranking looks up."""
    counts = []
    for matches in (300, 3000):
        late = [(*row[:5], T0 + 2e6, None) for row in _varied(40, "small")]
        store = _open(tmp_path / f"{matches}.db", monkeypatch, _varied(matches) + late)
        seen = []
        store.connection.create_function("looked_up", 1, lambda store_id: seen.append(store_id) or 1)
        monkeypatch.setattr(sm, "exclude_head_copies", lambda where, *a: where.append("looked_up(m.store_id)"))
        try:
            assert len(store.search("alpha beta", limit=5, sort="relevance", **options)) == 5
        finally:
            store.close()
        counts.append(len(seen))
    assert max(counts) <= 100, counts
