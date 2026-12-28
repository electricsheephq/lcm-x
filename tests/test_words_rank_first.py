"""The word search ranks inside the words index first (#3003): same answers as the full statement, fewer rows read."""
import random
import sqlite3
import time

import pytest

from hermes_lcm import db_bootstrap, engine as em, message_copy, store as sm
from hermes_lcm.config import LCMConfig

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
    store._ensure_identity_anchor_schema()  # As after the first turn with the host's times.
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
        rows.append((f"s{i % 7}" if i % 50 else "small", ("cli", "telegram", "", None)[i % 4], ("c0", "c1", "c2", None, "")[i % 5],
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


# -- Dates: the time indexes name the messages of the range ----------------------------------------------------------


def _in_range(store, session_id, time_from, time_to, event_time=True):
    """What the date filter of the full statement lets through."""
    date = sm._message_event_time_sql(enabled=event_time)
    return {row[0] for row in store.connection.execute(
        f"SELECT store_id FROM messages WHERE (? IS NULL OR session_id = ?) AND (? IS NULL OR {date} >= ?) "
        f"AND (? IS NULL OR {date} <= ?)", (session_id, session_id, time_from, time_from, time_to, time_to))}


ALPHA = {"event_time": True, "fts_table": "messages_fts", "match": "alpha"}


def _old_way(conn, session_id, time_from, _time_to, **_options):
    return sm._written_range_sql(conn, session_id, time_from)


def _listed(store, *args, event_time=True):
    found = sm._range_ids_sql(store.connection, *args, **{**ALPHA, "event_time": event_time})
    if found is None:
        return None
    return [row[0] for row in store.connection.execute(*found)]


@pytest.fixture
def always_a_list(monkeypatch):
    monkeypatch.setattr(sm, "_RANK_FIRST_FEW_MATCHES", 0)


@pytest.mark.usefixtures("always_a_list")
@pytest.mark.parametrize("seed", range(12))
def test_random_stores_and_ranges(tmp_path, monkeypatch, seed):
    """Sent and written times run apart in every way; no list may lack a message of the range."""
    pick, rows = random.Random(seed), []
    imported = seed % 3 == 0
    for i in range(700):
        written = T0 + (50_000 + i / 100 if imported and i < 500 else i * 100)
        observed = pick.choice((None, written, written - 5, written - pick.uniform(0, 60_000), written + 300, written + 301,
                                written + 1e6, 5.0, -1.0, sm._EVENT_TIME_FLOOR, sm._EVENT_TIME_FLOOR - 1))
        rows.append((f"s{pick.randrange(1 + seed)}", "cli", pick.choice(("c1", "c2", "", None)), "user",
                     " ".join(pick.choices(("alpha", "beta", "filler"), k=pick.randint(1, 8))), written, observed))
    store = _open(tmp_path / "random.db", monkeypatch, rows)
    times = [time_ for row in rows for time_ in (row[5], row[6]) if time_ is not None]
    try:
        for event_time in (True, False):
            monkeypatch.setattr(store, "_event_time_dates", event_time)
            for _ in range(40):
                time_from, time_to = sorted(pick.choice(times) + pick.choice((0, 0, -300, 1e-6)) for _ in range(2))
                session, ends = pick.choice((None, None, "s0")), pick.randrange(4)
                dates = (None if ends == 1 else time_from, None if ends == 2 else time_to)
                wanted = _in_range(store, session, *dates, event_time)
                # Each list alone must hold the range, not only the shortest one.
                for limit in (100_000, 400, 100, 20):
                    monkeypatch.setattr(sm, "_RANK_FIRST_RANGE_IDS", limit)
                    ids = _listed(store, session, *dates, event_time=event_time)
                    assert ids is None or wanted <= set(ids) and len(ids) <= limit, (session, dates, limit)
                    full, actual, _ = _both(store, monkeypatch, "alpha beta", session_id=session, time_from=dates[0],
                                            time_to=dates[1], limit=pick.choice((1, 10, 200)))
                    assert actual == full
    finally:
        store.close()


@pytest.mark.usefixtures("always_a_list")
def test_every_list_holds_the_range(tmp_path, monkeypatch):
    """The new lists one by one: with a start date both, with only an end date the one of both times."""
    pick, statements = random.Random(1), []
    rows = [("s", "cli", pick.choice(("c", None)), "user", "alpha", T0 + i, pick.choice(
        (None, T0 + i, T0 + i - pick.uniform(0, 500), T0 + i + 300, T0 + i + 301, 5.0))) for i in range(600)]
    store = _open(tmp_path / "lists.db", monkeypatch, rows)

    class Reader:
        def execute(self, sql, args=()):
            if sql.startswith("SELECT count(*) FROM (SELECT 1 FROM ("):
                statements.append((sql.split("(SELECT 1 FROM (", 1)[1].rsplit(") LIMIT ?)", 1)[0], args[:-1]))
            return store.connection.execute(sql, args)

    try:
        for dates, count in (((T0 + 200, T0 + 300), 2), ((T0 + 200, None), 2), ((None, T0 + 300), 1)):
            statements.clear()
            sm._range_ids_sql(Reader(), None, *dates, **ALPHA)
            assert len(statements) == count
            for sql, args in statements:
                plan = [row[3] for row in store.connection.execute("EXPLAIN QUERY PLAN " + sql, args)]
                reads = [step for step in plan if "idx_msg_" in step or "messages" in step]
                assert reads and all(step.startswith("SEARCH ") and "COVERING INDEX" in step for step in reads), plan
                assert _in_range(store, None, *dates) <= {row[0] for row in store.connection.execute(sql, args)}, sql
    finally:
        store.close()


def _dated(count, *, imported):
    """A history sent over ``count`` minutes, stored as it came or all at once later."""
    return [("s%d" % (i % 5), "cli", "c", "user", "alpha beta " * (1 + i % 20) + "filler " * (i // 20 % 7),
             T0 + (1e7 + i / 1000 if imported else i * 60 + 5), T0 + i * 60) for i in range(count)]


@pytest.mark.parametrize("imported", [False, True])
def test_the_list_is_as_short_as_the_range(tmp_path, monkeypatch, imported):
    store = _open(tmp_path / "dated.db", monkeypatch, _dated(4_000, imported=imported))
    day = 100 * 60.0
    try:
        for start in (0, 2_000, 3_900):
            begin = T0 + start * 60
            assert 100 <= len(set(_listed(store, None, begin, begin + day - 1))) <= 101, start
        assert len(set(_listed(store, None, T0 + 3_900 * 60, None))) == 100  # Also with the whole import written since.
        assert len(set(_listed(store, None, None, T0 + day))) == 101
        if imported:  # The day of the import lies in the range.
            assert len(_listed(store, None, T0 + 3_900 * 60, T0 + 2e7)) == 100
    finally:
        store.close()


@pytest.mark.parametrize("missing", ["idx_msg_conversation_observed", "idx_msg_session_ts"])
def test_without_one_of_the_indexes_every_statement_stays(tmp_path, monkeypatch, missing):
    store, statements = _open(tmp_path / "old.db", monkeypatch, _dated(600, imported=False)), {}
    try:
        store.connection.execute(f"DROP INDEX {missing}")
        assert missing not in {row[0] for row in store.connection.execute("SELECT name FROM sqlite_master")}
        for way in ("now", "before"):
            if way == "before":
                monkeypatch.setattr(sm, "_range_ids_sql", _old_way)
            log = statements[way] = []
            # Without FTS5's own reads: they depend on what it keeps in memory.
            store.connection.set_trace_callback(lambda sql, log=log: None if sql.startswith("--") else log.append(sql))
            for options in ({"time_from": T0 + 9_000}, {"time_to": T0 + 9_000}, {"time_from": T0 + 9_000, "time_to": T0 + 12_000},
                            {"session_id": "s1", "time_from": T0 + 9_000}, {}):
                assert store.search("alpha beta", limit=5, sort="relevance", **options)
            store.connection.set_trace_callback(None)
        assert statements["now"] == statements["before"] != []
    finally:
        store.close()


@pytest.mark.usefixtures("always_a_list")
@pytest.mark.parametrize("anchor", ["1", "0"])
def test_the_first_turn_with_the_hosts_times_makes_the_index(tmp_path, monkeypatch, anchor):
    """The search only uses the index: neither opening a store nor searching makes it."""
    monkeypatch.setenv("LCM_IDENTITY_ANCHOR", anchor)
    engine = em.LCMEngine(LCMConfig(database_path=str(tmp_path / "lcm.db")), hermes_home=str(tmp_path))
    try:
        engine.on_session_start("s1", platform="cli", conversation_id="c1")
        connection, sent = engine._store.connection, time.time() - 1000
        def found():
            return sm._range_ids_sql(connection, None, None, sent + 1, **{**ALPHA, "match": "roof"})
        assert found() is None
        engine._store.search("roof", sort="relevance", time_to=sent)
        assert not connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'idx_msg_conversation_observed'").fetchone()
        engine.ingest([{"role": role, "content": f"{role} on the roof", "timestamp": sent + i * 10}
                       for i, role in enumerate(("user", "assistant"))])
        assert (found() is not None) is (anchor == "1")
        assert [row["role"] for row in engine._store.search("roof", sort="relevance", time_to=sent + 1)] == ["user"]
    finally:
        engine.shutdown()


def test_without_dates_no_statement_is_added(store, monkeypatch):
    log = []
    monkeypatch.setattr(store, "_stem_state", lambda: "ready")
    store.connection.set_trace_callback(lambda sql: None if sql.startswith("--") else log.append(sql))
    try:
        store.search("alpha beta", limit=5, sort="relevance")
    finally:
        store.connection.set_trace_callback(None)
    assert len(log) == 1


@pytest.mark.usefixtures("always_a_list")
@pytest.mark.parametrize("column", ["session_id", "conversation_id"])
def test_many_sessions_or_conversations_keep_the_old_way(tmp_path, monkeypatch, column):
    def row(name, sent):
        return (name if column == "session_id" else "s", "cli", name if column == "conversation_id" else "c", "user", "alpha",
                T0 + 500, sent)
    store = _open(tmp_path / "many.db", monkeypatch, [row(f"n{i % 30}", T0 + i) for i in range(300)] + [
        ("s", "cli", None, "user", "alpha", T0 + 500, T0 + 5)])  # Found by its sent time alone, at the end of the walk.
    names = 30 if column == "conversation_id" else 31
    try:
        for limit, narrowed in ((names, True), (names - 1, False)):
            monkeypatch.setattr(sm, "_RANK_FIRST_RANGE_SESSIONS", limit)
            found = sm._range_ids_sql(store.connection, None, None, T0 + 9, **ALPHA)
            assert (found is not None) is narrowed
            if narrowed:  # Also with names that came after they were counted.
                for i in range(3):  # A session is found by the written time, a conversation by the sent one.
                    late = (T0 + 5, None) if column == "session_id" else (T0 + 500, T0 + 5)
                    store.connection.execute(
                        "INSERT INTO messages(session_id,source,conversation_id,role,content,timestamp,observed_at) "
                        "VALUES(?,?,?,?,?,?,?)", (*row(f"later{i}", None)[:5], *late))
                ids = [found_id for found_id, in store.connection.execute(*found)]
                assert sorted(ids) == sorted(_in_range(store, None, None, T0 + 9)) and len(ids) == 14
                store.connection.rollback()
        steps = []
        monkeypatch.setattr(sm, "_RANK_FIRST_RANGE_SESSIONS", 3)
        store.connection.set_progress_handler(lambda: steps.append(1), 1)
        assert sm._range_ids_sql(store.connection, None, None, T0 + 9, **ALPHA) is None
        assert len(steps) < 800  # Without the bound: about 1,200 for the 30 names.
    finally:
        store.connection.set_progress_handler(None, 0)
        store.close()


@pytest.mark.parametrize("matches", [999, 1_000, 1_001])
def test_a_word_in_few_messages_is_searched_the_old_way(tmp_path, monkeypatch, matches):
    """Up to 1,000 matches: one small count, then the old statements. Above: the list of the range."""
    store = _open(tmp_path / "few.db", monkeypatch, _varied(matches) + [
        ("s", "cli", "c", "user", "gamma", T0 + i, None) for i in range(500)])
    store._ensure_identity_anchor_schema()
    try:
        for dates in ({"time_from": T0 + 100, "time_to": T0 + 600}, {"time_from": T0 + 100}, {"time_to": T0 + 600}):
            full, actual, tries = _both(store, monkeypatch, "alpha beta", limit=50, **dates)
            assert actual == full and len(actual) == 50 and tries[0]
            now, before = [], []
            store.connection.set_trace_callback(lambda sql: None if sql.startswith("--") else now.append(sql))
            store.search("alpha beta", limit=50, sort="relevance", **dates)
            with monkeypatch.context() as patch:
                patch.setattr(sm, "_range_ids_sql", _old_way)
                store.connection.set_trace_callback(lambda sql: None if sql.startswith("--") else before.append(sql))
                store.search("alpha beta", limit=50, sort="relevance", **dates)
            store.connection.set_trace_callback(None)
            assert f"LIMIT {sm._RANK_FIRST_FEW_MATCHES + 1})" in now[0]
            assert (now[1:] == before) is (matches <= 1_000)
            assert any("talks" in sql for sql in now) is (matches > 1_000)
    finally:
        store.close()


@pytest.mark.usefixtures("always_a_list")
def test_two_long_lists_leave_the_old_one(tmp_path, monkeypatch):
    """300 messages say they were sent long after they were written, so both new lists hold them all."""
    store = _open(tmp_path / "late.db", monkeypatch, [
        ("s", "cli", "c", "user", "alpha", T0 + i, T0 + i + 1e6) for i in range(300)] + [
        ("s", "cli", "c", "user", "alpha", T0 + 5_000 + i, None) for i in range(20)])
    store._ensure_identity_anchor_schema()
    monkeypatch.setattr(sm, "_RANK_FIRST_RANGE_IDS", 100)
    try:
        assert len(_listed(store, None, T0 + 5_000, None)) == 20
    finally:
        store.close()


def test_one_session_keeps_its_own_list(store):
    """The index of the sent times does not know the sessions, so its list would hold those of all the others."""
    for start in (T0 + 4_000, None):
        own = sm._written_range_sql(store.connection, "s3", start)
        assert own and sm._range_ids_sql(store.connection, "s3", start, T0 + 4_100, **ALPHA) == own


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


@pytest.mark.parametrize("dates, step, count", [
    ({}, "best AS MATERIALIZED", 1), ({"time_to": T0 + 9_000}, "INDEXED BY idx_msg_session_ts)", 1),
    ({"time_to": T0 + 9_000}, "talks LIMIT", 2), ({"time_from": T0 + 9_000}, "observed_at IS NULL", 4)])
def test_interrupt_goes_up_and_nothing_runs_after_it(store, monkeypatch, dates, step, count):
    conn, statements, stop = store.connection, [], []

    def trace(sql):
        if not sql.startswith("--"):  # FTS5's own reads
            statements.append(sql)
        if step in sql:
            stop.append(True)

    monkeypatch.setattr(store, "_search_like", lambda *a, **k: pytest.fail("LIKE ran after an interrupt"))
    conn.set_trace_callback(trace)
    conn.set_progress_handler(lambda: bool(stop) and stop.pop(), 1)  # Once, as interrupt() does.
    try:
        with pytest.raises(sqlite3.OperationalError) as caught:
            store.search("alpha OR filler", limit=50, sort="relevance", allow_operators=True, **dates)
    finally:
        conn.set_progress_handler(None, 0)
        conn.set_trace_callback(None)
    assert caught.value.sqlite_errorcode == sqlite3.SQLITE_INTERRUPT
    assert len(statements) == count


@pytest.mark.parametrize("options", [
    {}, {"exclude_session_ids": {"other"}}, {"session_id": "small"}, {"time_from": T0 + 1e6},
    {"time_from": T0 + 100, "time_to": T0 + 130}, {"time_to": T0 + 30}], ids=str)
def test_message_rows_looked_up_do_not_grow_with_the_matches(tmp_path, monkeypatch, options):
    """Counted, not timed: a first filter that every row passes counts each message row the ranking looks up."""
    counts = []
    for matches in (1_100, 3_000):  # Both more than the few that need no list of the range.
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
