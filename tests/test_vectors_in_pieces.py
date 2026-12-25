"""A full scan reads many vectors per fetched row (#2748): same answers as row by row, at a cost that stays flat."""
import contextlib
import json
import logging
import random
import sqlite3
import threading
import time
from functools import partial
from types import SimpleNamespace

import pytest

from hermes_lcm import command, store as store_module
from hermes_lcm import vector_store as vsm
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG
from hermes_lcm.message_copy import mark_copies
from hermes_lcm.readonly_store import ReadOnlyVectorStore
from hermes_lcm.store import MessageStore
from hermes_lcm.vector_store import EmbeddingIdentity, VectorStore

np = pytest.importorskip("numpy")

DIM = 16
T0 = 1_780_000_000.0
SEARCHES = ("knn", "knn_chunks")
TABLES = {"knn": ("lcm_embedding_vectors", "embedded_id"), "knn_chunks": ("lcm_chunk_vectors", "chunk_id")}


def _identity(search, model="m", dim=DIM):
    task = "chunk" if search == "knn_chunks" else "summary"
    return EmbeddingIdentity.canonical("p", model, "", dim, "float32", "little", task).identity_hash


def _open(path, **config):
    messages, dag = MessageStore(path), SummaryDAG(path)
    store = VectorStore(path, config=LCMConfig(**config))
    store.ensure_chunk_schema()
    for model in ("m", "other"):
        store.register_profile(model, "p", DIM)
        store.register_profile(model, "p", DIM, task="chunk")
    store.connection.execute("ALTER TABLE summary_nodes ADD COLUMN suppressed_at REAL")
    dag.close()
    messages.close()
    return store


def _add(conn, number, vector, *, model="m", written=None, observed=None, session="s", archived=0, dim=DIM):
    """Message and summary ``number`` with the same vector."""
    written = T0 + number if written is None else written
    conn.execute("INSERT OR IGNORE INTO messages(store_id,session_id,role,content,timestamp,observed_at) "
                 "VALUES(?,?,'user','text',?,?)", (number, session, written, observed))
    conn.execute("INSERT OR IGNORE INTO summary_nodes(node_id,session_id,depth,summary,token_count,source_ids,"
                 "source_type,created_at) VALUES(?,?,0,'text',1,?,'messages',?)",
                 (number, session, json.dumps([number]), written))
    blob = vector if isinstance(vector, (bytes, str)) else np.asarray(vector, dtype="<f4").tobytes()
    for search, (table, _key) in TABLES.items():
        ident, identity = (f"{number}:0" if search == "knn_chunks" else str(number)), _identity(search, model, dim)
        conn.execute(f"INSERT INTO {table} VALUES(?,?,?)", (ident, identity, blob))
        if search == "knn_chunks":
            conn.execute("INSERT INTO lcm_chunk_meta VALUES(?,?,?,0,0,4,1,'t',?)", (ident, identity, number, archived))
        else:
            conn.execute("INSERT INTO lcm_embedding_meta VALUES(?,'summary',?,'t',1,?)", (ident, identity, archived))
        conn.execute("UPDATE lcm_embedding_profile SET data_version = data_version + 1 WHERE identity_hash = ?", (identity,))


def _drop(conn, number):
    for search, (table, key) in TABLES.items():
        ident = f"{number}:0" if search == "knn_chunks" else str(number)
        for name in (table, table.replace("_vectors", "_meta")):
            conn.execute(f"DELETE FROM {name} WHERE {key} = ?", (ident,))
    conn.execute("UPDATE lcm_embedding_profile SET data_version = data_version + 1")


def _unit(rng):
    vector = rng.normal(size=DIM)
    return (vector / np.linalg.norm(vector)).astype("<f4")


def _index_sent_times(conn):
    """As the first turn that carries the times of the host does."""
    conn.execute("CREATE INDEX idx_msg_conversation_observed ON messages(conversation_id, observed_at)")


@pytest.fixture(scope="module", params=[False, True], ids=["", "sent times indexed"])
def dated_corpus(request, tmp_path_factory):
    yield from _corpus(tmp_path_factory, request.param)


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    yield from _corpus(tmp_path_factory, False)


def _corpus(tmp_path_factory, sent_times):
    """1,500 rows: groups of equal vectors, two models, archived, suppressed and deleted sources, odd event times."""
    store = _open(tmp_path_factory.mktemp("pieces") / "lcm.db")
    rng, pick = np.random.default_rng(1), random.Random(1)
    shared = [_unit(rng) for _ in range(40)]
    conn = store.connection
    with store._write_transaction():
        for number in range(1, 1501):
            written = T0 + number
            observed = (None, written, written - 700, written + 300, written + 301, 5.0)[number % 6]
            vector = pick.choice(shared) if number % 3 else _unit(rng)
            _add(conn, number, vector, written=written, observed=observed, session=f"s{number % 7}",
                 archived=int(number % 11 == 0))
            if number % 2:
                _add(conn, number, _unit(rng), model="other")
        conn.execute("UPDATE summary_nodes SET suppressed_at = 1 WHERE node_id % 13 = 0")
        conn.execute("DELETE FROM messages WHERE store_id % 17 = 0")
        conn.execute("UPDATE messages SET source = 'cli' WHERE store_id % 4 = 1")
        conn.execute("DELETE FROM summary_nodes WHERE node_id % 17 = 0")
        for table, key in TABLES.values():  # Noted as stored, but the vector is gone.
            conn.execute(f"DELETE FROM {table} WHERE CAST({key} AS INTEGER) % 19 = 0")
        conn.execute("UPDATE messages SET conversation_id = 'c' || store_id % 3 WHERE store_id % 5")  # The others: NULL.
        if sent_times:
            _index_sent_times(conn)
    yield store
    store.close()


def _pieces(monkeypatch, rows, readers=1, dim=DIM):
    """Pieces of ``rows`` rows for ``readers`` readers."""
    monkeypatch.setattr(vsm, "_reading_plan", lambda *_args: (rows * dim * 4, readers))


def _search(store, search, query, k=10, **options):
    options.setdefault("full_scan", True)
    return getattr(store, search)(list(query), k=k, model=options.pop("model", "m"), provider="p", **options)


def _row_by_row(store, search, query, k=10, **options):
    """The answer of the scan that fetches every vector as its own row."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(VectorStore, "_reads_pieces", lambda *a: False)
        return _search(store, search, query, k, **options)


def _assert_same(actual, store, search, query, k, **options):
    """Equal coverage and hits; scores within the margin, and another order or edge only inside it."""
    expected = _row_by_row(store, search, query, k, **options)
    assert (actual.coverage, actual.reason, actual.scanned, actual.total, len(actual)) == (
        expected.coverage, expected.reason, expected.scanned, expected.total, len(expected))
    reference = {row[0]: row for row in _row_by_row(store, search, query, 10_000, **options)}
    for (ident, score, kind), old in zip(actual, expected):
        assert abs(score - reference[ident][1]) < 1e-6 and kind == reference[ident][2]
        assert abs(score - old[1]) < 1e-6
    assert [row[1] for row in actual] == sorted((row[1] for row in actual), reverse=True)
    if actual:
        left_out = set(reference) - {row[0] for row in actual}
        assert all(reference[ident][1] < actual[-1][1] + 1e-6 for ident in left_out)


@contextlib.contextmanager
def _no_leftovers(monkeypatch):
    """Every connection opened inside is closed and every thread has ended."""
    opened, connect, threads = [], sqlite3.connect, set(threading.enumerate())

    def recorded(*args, **kwargs):
        opened.append(connect(*args, **kwargs))
        return opened[-1]

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", recorded)
        yield opened
    for conn in opened:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            conn.execute("SELECT 1")
    assert set(threading.enumerate()) <= threads


FILTERS = {
    "everything": {},
    "other model": {"model": "other"},
    "from": {"since": T0 + 1_400},
    "from long ago": {"since": T0 - 1e6},
    "from in the future": {"since": T0 + 1e6},
    "until": {"until": T0 + 90},
    "from and until": {"since": T0 + 1_200, "until": T0 + 1_300},
    "one chat": {"conversation_ids": ["s3"]},
    "one chat from": {"conversation_ids": ["s3"], "since": T0 + 1_400},
    "no such chat": {"conversation_ids": ["nowhere"]},
    "source": {"source": "cli"},
}


@pytest.mark.parametrize("search", SEARCHES)
@pytest.mark.parametrize("case", FILTERS)
def test_same_answers_as_row_by_row(corpus, monkeypatch, search, case):
    used, in_pieces = [], VectorStore._search_in_pieces

    def recorded(*args, **kwargs):
        found = in_pieces(*args, **kwargs)
        if kwargs.get("dates") is None:  # With dates, a small store makes a list first.
            used.append(found)
        return found

    monkeypatch.setattr(VectorStore, "_search_in_pieces", recorded)
    rng = np.random.default_rng(2)
    query = _unit(rng)
    # The second question is itself stored several times.
    for question in (query, np.frombuffer(corpus.connection.execute(
            "SELECT vec FROM lcm_chunk_vectors WHERE chunk_id = '1:0'").fetchone()[0], dtype="<f4")):
        for k in (1, 10, 200, 5_000):
            answers = []
            for rows, readers in ((7, 1), (100, 2), (4_096, 1), (333, 2), (50, 4)):
                _pieces(monkeypatch, rows, readers)
                answers.append(_search(corpus, search, question, k, **FILTERS[case]))
                _assert_same(answers[-1], corpus, search, question, k, **FILTERS[case])
            # Not only close: the same bits and order, whatever the pieces were.
            assert all(list(answer) == list(answers[0]) for answer in answers)
    assert used and None not in used or case in ("no such chat", "from in the future")


@pytest.mark.parametrize("filters, shown", [
    ({}, 40), ({"conversation_ids": ["s3", "s4"]}, 2),
    ({"since": T0 + 351}, 50),  # The kept messages are older: all are shown.
], ids=str)
def test_hidden_copies_stay_hidden(tmp_path, monkeypatch, filters, shown):
    store, rng = _open(tmp_path / "lcm.db"), np.random.default_rng(5)
    with store._write_transaction():
        for number in range(1, 401):  # All messages of a chat have one text: the first is kept.
            _add(store.connection, number, _unit(rng), session=f"s{number % 40}")
    with contextlib.closing(MessageStore(tmp_path / "lcm.db")) as messages:
        assert mark_copies(messages)["copies_marked"] == 360
    _pieces(monkeypatch, 7, 2)
    query = _unit(rng)
    for hide in (False, True):
        result = _search(store, "knn_chunks", query, 400, hide_copies=hide, **filters)
        _assert_same(result, store, "knn_chunks", query, 400, hide_copies=hide, **filters)
    assert len(result) == shown
    store.close()


@pytest.mark.parametrize("search", SEARCHES)
def test_equal_vectors_tie_and_the_newest_comes_first(tmp_path, monkeypatch, search):
    store = _open(tmp_path / "lcm.db")
    vector = _unit(np.random.default_rng(3))
    with store._write_transaction():
        for number in range(1, 1_302):
            _add(store.connection, number, vector)
    for rows, readers in ((1, 2), (37, 1), (1_001, 2), (11, 4)):
        _pieces(monkeypatch, rows, readers)
        result = _search(store, search, _unit(np.random.default_rng(4)), 300)
        assert [int(row[0].partition(":")[0]) for row in result] == list(range(1_301, 1_001, -1))
        assert len({row[1] for row in result}) == 1
    store.close()


@pytest.mark.parametrize("search", SEARCHES)
def test_a_group_of_equal_vectors_at_the_edge_is_complete(tmp_path, monkeypatch, search):
    """The first scores of equal vectors can differ in their last bits: here the older ones look better."""
    store = _open(tmp_path / "lcm.db")
    with store._write_transaction():
        for number in range(1, 1_001):
            _add(store.connection, number, np.eye(DIM)[0])
    read = VectorStore._read_piece

    def rounded(numpy, conn, head, *args):
        heads, vectors = read(numpy, conn, head, *args)
        if head == "v.rowid":
            vectors = vectors * (1 - np.asarray(heads, dtype=np.float32)[:, None] * np.float32(9e-10))
        return heads, vectors

    monkeypatch.setattr(VectorStore, "_read_piece", staticmethod(rounded))
    result = _search(store, search, np.eye(DIM)[0], 5)
    assert [int(row[0].partition(":")[0]) for row in result] == [1_000, 999, 998, 997, 996]
    store.close()


@pytest.mark.parametrize("search", SEARCHES)
def test_hidden_sources_do_not_take_the_places_of_shown_ones(tmp_path, monkeypatch, search):
    """All but two of the best 200 are archived, deleted or suppressed: the search goes on behind them."""
    store = _open(tmp_path / "lcm.db")
    query = np.eye(DIM)[0]
    with store._write_transaction():
        for number in range(1, 2_001):
            angle = number / 2_000
            _add(store.connection, number, [np.cos(angle), np.sin(angle)] + [0.0] * (DIM - 2),
                 archived=int(number < 1_900 and number not in (10, 20) and number % 3 == 0))
        table, key = ("messages", "store_id") if search == "knn_chunks" else ("summary_nodes", "node_id")
        store.connection.execute(f"DELETE FROM {table} WHERE {key} < 1900 AND {key} NOT IN (10, 20) AND {key} % 3 = 1")
        if search == "knn":
            store.connection.execute("UPDATE summary_nodes SET suppressed_at = 1 "
                                     "WHERE node_id < 1900 AND node_id NOT IN (10, 20) AND node_id % 3 = 2")
        else:
            store.connection.execute("UPDATE lcm_chunk_meta SET archived = 1 "
                                     "WHERE store_id < 1900 AND store_id NOT IN (10, 20) AND store_id % 3 = 2")
    _pieces(monkeypatch, 100, 4)
    result = _search(store, search, query, 5)
    assert [int(row[0].partition(":")[0]) for row in result] == [10, 20, 1900, 1901, 1902]
    _assert_same(result, store, search, query, 5)
    store.close()


@pytest.mark.parametrize("search", SEARCHES)
def test_many_hidden_vectors_are_read_only_once(tmp_path, monkeypatch, search):
    """Three of 3,000 sources are left: after two looks the search asks which are left, not for more vectors."""
    store = _open(tmp_path / "lcm.db")
    rng = np.random.default_rng(8)
    with store._write_transaction():
        for number in range(1, 3_001):
            _add(store.connection, number, _unit(rng), archived=int(number not in (5, 1_500, 2_500)))
    _pieces(monkeypatch, 500, 4)
    read, rows = VectorStore._read_piece, []

    def counted(numpy, conn, head, source, args, dim):
        heads, vectors = read(numpy, conn, head, source, args, dim)
        rows.append(len(json.loads(args[0])) if source.startswith("json_each") else len(heads))
        return heads, vectors

    query = _unit(rng)
    with monkeypatch.context() as patch:
        patch.setattr(VectorStore, "_read_piece", staticmethod(counted))
        result = _search(store, search, query, 5)
    assert sum(rows) == 3_000 + 200 + 1_600 + 3, rows
    assert {int(row[0].partition(":")[0]) for row in result} == {5, 1_500, 2_500}
    _assert_same(result, store, search, query, 5)
    with store._write_transaction():
        for table in ("lcm_chunk_meta", "lcm_embedding_meta"):
            store.connection.execute(f"UPDATE {table} SET archived = 1")
    _assert_same(_search(store, search, query, 5), store, search, query, 5)
    store.close()


# -- Writes while the search reads -------------------------------------------


def _write_meanwhile(monkeypatch, path, write, *, after_pieces):
    """Run ``write`` on a second connection once ``after_pieces`` pieces have been read."""
    count, read = [0], VectorStore._read_piece

    def read_then_write(*args):
        result = read(*args)
        count[0] += 1
        if count[0] == after_pieces:
            with contextlib.closing(sqlite3.connect(path, isolation_level=None)) as other:
                other.execute("PRAGMA busy_timeout=5000")
                write(other)
        return result

    monkeypatch.setattr(VectorStore, "_read_piece", staticmethod(read_then_write))
    return count


def _number_given_again(conn):
    """The newest vector goes, and its row number is given to a vector of another message."""
    before = {t: conn.execute(f"SELECT max(rowid) FROM {t}").fetchone()[0] for t, _key in TABLES.values()}
    _drop(conn, 300)
    _add(conn, 900, -np.eye(DIM)[0])
    assert before == {t: conn.execute(f"SELECT max(rowid) FROM {t}").fetchone()[0] for t, _key in TABLES.values()}


def _replace(conn):
    _drop(conn, 150)
    _add(conn, 150, np.eye(DIM)[0])


def _vacuum(conn):
    for number in range(1, 40):
        _drop(conn, number)
    conn.execute("VACUUM")


@pytest.mark.parametrize("search", SEARCHES)
@pytest.mark.parametrize("readers", [1, 2, 4])
@pytest.mark.parametrize("write", [_number_given_again, _replace, _vacuum, lambda conn: _add(conn, 901, np.eye(DIM)[0])],
                         ids=["number given again", "replaced", "vacuum", "added"])
def test_a_write_between_two_pieces_changes_nothing(tmp_path, monkeypatch, search, readers, write):
    store = _open(tmp_path / "lcm.db")
    rng = np.random.default_rng(5)
    with store._write_transaction():
        for number in range(1, 300):
            _add(store.connection, number, _unit(rng))
        _add(store.connection, 300, np.eye(DIM)[0])
    query = np.eye(DIM)[0]
    _pieces(monkeypatch, 50, readers)
    before = _search(store, search, query, 20)
    assert before[0][0].partition(":")[0] == "300"
    with monkeypatch.context() as patch:
        count = _write_meanwhile(patch, store.db_path, write, after_pieces=2)
        assert list(_search(store, search, query, 20)) == list(before)
        assert count[0] > 2
    after = _search(store, search, query, 20)
    _assert_same(after, store, search, query, 20)
    if write is _number_given_again:
        assert "300" not in {row[0].partition(":")[0] for row in after}
    store.close()


@pytest.mark.parametrize("search", SEARCHES)
@pytest.mark.parametrize("readers, late", [(2, 2), (4, 2), (4, 4)])
def test_a_reader_that_sees_a_later_state_is_not_used(tmp_path, monkeypatch, search, readers, late):
    store = _open(tmp_path / "lcm.db")
    with store._write_transaction():
        for number in range(1, 301):
            _add(store.connection, number, np.eye(DIM)[0] if number == 300 else np.eye(DIM)[1])
    _pieces(monkeypatch, 50, readers)
    before = _search(store, search, np.eye(DIM)[0], 20)
    connect, private = sqlite3.connect, []

    def write_before_the_second(*args, **kwargs):
        if str(args[0]).endswith("?mode=ro"):
            private.append(1)
            if len(private) == late:
                with contextlib.closing(connect(store.db_path, isolation_level=None)) as other:
                    _number_given_again(other)
        return connect(*args, **kwargs)

    read, used = VectorStore._read_piece, set()

    def recorded(numpy, conn, *args):
        used.add(conn)
        time.sleep(0.02)  # So that each reader gets a piece.
        return read(numpy, conn, *args)

    monkeypatch.setattr(VectorStore, "_read_piece", staticmethod(recorded))
    monkeypatch.setattr(sqlite3, "connect", write_before_the_second)
    assert list(_search(store, search, np.eye(DIM)[0], 20)) == list(before)
    assert (len(private), len(used)) == (readers, late - 1)
    store.close()


# -- Cost, counted without a clock --------------------------------------------


@contextlib.contextmanager
def _counted(monkeypatch):
    """Rows that Python fetches, and hundreds of SQLite steps, on every connection opened inside."""
    connect, cost = sqlite3.connect, {"rows": 0, "steps": 0}

    class Rows:
        """What ``execute`` returned, counting every row that is handed to Python."""

        def __init__(self, cursor):
            self.cursor = cursor

        def __getattr__(self, name):
            return getattr(self.cursor, name)

        def __iter__(self):
            for row in self.cursor:
                cost["rows"] += 1
                yield row

        def fetchone(self):
            return next(iter(self), None)

        def fetchall(self):
            return list(self)

    def step():
        cost["steps"] += 1

    def counting(*args, **kwargs):
        base = kwargs.pop("factory", sqlite3.Connection)

        class Connection(base):
            def execute(self, *args):
                return Rows(super().execute(*args))

        conn = connect(*args, factory=Connection, **kwargs)
        conn.set_progress_handler(step, 100)
        return conn

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", counting)
        yield cost


@pytest.mark.parametrize("search", SEARCHES)
@pytest.mark.parametrize("options", [{}, {"since": T0}, {"conversation_ids": ["s"]}], ids=["everything", "from", "one chat"])
def test_fetched_rows_do_not_grow_with_the_vectors(tmp_path, monkeypatch, search, options):
    fetched = []
    for size in (300, 3_000):
        path = tmp_path / f"{size}.db"
        store = _open(path)
        with store._write_transaction():
            for number in range(1, size + 1):
                _add(store.connection, number, np.eye(DIM)[number % DIM])
        store.close()
        with _counted(monkeypatch) as cost:
            store = VectorStore(path)
            cost["rows"] = 0
            result = _search(store, search, np.eye(DIM)[0], 10, deadline=time.monotonic() + 60, **options)
            fetched.append(cost["rows"])
            store.close()
        assert (result.coverage, len(result)) == ("full", 10)
    assert fetched[1] <= fetched[0] + 5, fetched
    assert 10 < fetched[1] < 100, fetched


def _history(path, old):
    """``old`` messages of last year in 5 chats and 40 new ones; one summary over 20 old and 20 new messages."""
    store = _open(path)
    with store._write_transaction():
        for number in range(1, old + 1):
            _add(store.connection, number, np.eye(DIM)[1], written=T0 - 1e7 + number, session=f"s{number % 5}")
        for number in range(old + 1, old + 41):
            _add(store.connection, number, np.eye(DIM)[0], session="s1")
        store.connection.execute(
            "INSERT INTO summary_nodes(node_id,session_id,depth,summary,token_count,source_ids,source_type,created_at) "
            "VALUES(2000000,'s1',0,'text',1,?,'messages',?)",
            (json.dumps([*range(1, 21), *range(old + 1, old + 21)]), T0))
    store.close()


def test_a_dated_question_does_not_read_the_older_messages(tmp_path, monkeypatch):
    steps = {}
    for old in (1_000, 10_000):
        path = tmp_path / f"{old}.db"
        _history(path, old)
        with contextlib.closing(sqlite3.connect(path)) as conn:
            conn.execute("ANALYZE")  # With fresh statistics SQLite likes to scan all messages.
            conn.commit()
        with _counted(monkeypatch) as cost:
            store = VectorStore(path)
            cost["steps"] = 0
            result = _search(store, "knn_chunks", np.eye(DIM)[0], 50, since=T0, deadline=time.monotonic() + 60)
            steps[old, "chunks"] = cost["steps"]
            store.close()
            dag = SummaryDAG(path)
            cost["steps"] = 0
            sources = dag.source_message_ids(2_000_000, limit=4, since=T0)
            steps[old, "sources"] = cost["steps"]
            dag.close()
        assert len(result) == 40
        assert sources == [old + 1, old + 2, old + 3, old + 4]
    for part in ("chunks", "sources"):
        assert steps[10_000, part] <= steps[1_000, part] + 20, steps


@pytest.mark.parametrize("bounds", [{"since": T0}, {"until": T0 + 5}, {"since": T0 - 1e8, "until": T0 + 5}])
@pytest.mark.parametrize("analyzed", [False, True])
def test_the_walk_leads_the_dated_source_lookup(tmp_path, bounds, analyzed):
    """Each message is looked up by its key; SQLite never scans them, also with fresh statistics."""
    path = tmp_path / "lcm.db"
    _history(path, 3_000)
    dag = SummaryDAG(path)
    conn, statements = dag.connection, []
    if analyzed:
        conn.execute("ANALYZE")
        assert conn.execute("SELECT count(*) FROM sqlite_stat1").fetchone()[0]
    conn.set_trace_callback(statements.append)
    found = dag.source_message_ids(2_000_000, limit=100, **bounds)
    conn.set_trace_callback(None)
    everything = [*range(1, 21), *range(3_001, 3_021)]
    times = dict(conn.execute("SELECT store_id, timestamp FROM messages"))
    assert found == [i for i in everything
                     if bounds.get("since", 0) <= times[i] <= bounds.get("until", float("inf"))]
    walk, = (sql for sql in statements if "source_walk" in sql)
    plan = [row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + walk)]
    assert any(step.startswith("SEARCH m USING INTEGER PRIMARY KEY") for step in plan), plan
    assert not any(step.startswith("SCAN m") for step in plan), plan
    dag.close()


# -- Candidates of a dated question -------------------------------------------


@pytest.mark.parametrize("event_time_dates", [True, False])
@pytest.mark.parametrize("analyzed", [False, True])
@pytest.mark.parametrize("sessions_bound", [9, 8])
@pytest.mark.parametrize("sent_times", [False, True])
def test_recent_messages_lead_to_the_same_candidates(tmp_path, monkeypatch, event_time_dates, analyzed, sessions_bound, sent_times):
    store = _open(tmp_path / "lcm.db", event_time_dates=event_time_dates)
    conn = store.connection
    with store._write_transaction():
        for number in range(1, 2_001):
            written = T0 + number * 10 + 0.1
            observed = (None, written, written - 5_000, written + 300, written + 301, written + 1e6, 5.0)[number % 7]
            _add(conn, number, np.eye(DIM)[0], written=written, observed=observed, session=f"s{number % 9}")
            _add(conn, number, np.eye(DIM)[0], model="other")
    if sent_times:
        _index_sent_times(conn)
    if analyzed:
        conn.execute("ANALYZE")
    times = [row[0] for row in conn.execute("SELECT observed_at FROM messages WHERE store_id > 1900 AND observed_at > 1e9 "
                                          "ORDER BY store_id")]

    def led(since, until=None):
        """Whether the messages of the range, or those written since then, lead to their chunks."""
        statements = []
        conn.set_trace_callback(statements.append)
        store._bounded_chunk_candidate_ids(_identity("knn_chunks"), since=since, until=until, conversation_ids=None,
                                           source=None, limit=-1, one_row=True)
        conn.set_trace_callback(None)
        return any(") recent" in statement for statement in statements)

    dates = [T0 + 18_000, T0 + 19_999.5, T0 + 30_000, T0 - 5, T0 + 10_000, *times[::5]]
    assert [led(since) for since in dates] == [True, True, True, False, False] + [True] * len(times[::5])
    # With the index of the sent times also a short range anywhere, not a long one. Every seventh message has a sent
    # time from 1970: a range without a start holds them all, and those are too many here.
    assert [led(T0 + 5_000, T0 + 5_200), led(None, T0 + 200), led(T0 + 1_000, T0 + 15_000)] == [sent_times, False, False]
    monkeypatch.setattr(store_module, "_RANK_FIRST_RANGE_SESSIONS", sessions_bound)
    assert led(T0 + 18_000) is (sessions_bound >= 9)  # More chats than the bound: today's join.
    for since in (*dates, T0 + 5_000):
        for until in (None, since + 500):
            for sessions in (None, ["s1", "s2"]):
                for limit in (-1, 3):
                    options = dict(since=since, until=until, conversation_ids=sessions, source=None, limit=limit)
                    plain, packed = (store._bounded_chunk_candidate_ids(_identity("knn_chunks"), one_row=one_row, **options)
                                     for one_row in (False, True))
                    assert packed == plain
    conn.execute("DROP INDEX idx_msg_session_ts")
    assert not led(T0 + 19_000)
    store.close()


# -- Large stores: score the vectors first, then look up the messages of the best ----------


@contextlib.contextmanager
def _dated(monkeypatch, lookups=vsm._DATED_LOOKUPS, small_bytes=0, spoil=lambda _step, sql: sql,
           on_lookup=lambda count: None):
    """Every store above ``small_bytes`` counts as large. ``spoil`` may change a statement of a private connection;
    it gets the number of the lookup step, or None. Yields one entry per search: what it found (None: a list first,
    as before), how many vectors it scored, how many it looked up in each step, and how often it listed the range."""
    seen, pieces, rank, connect = [], VectorStore._search_in_pieces, VectorStore._rank_pieces, sqlite3.connect

    def in_pieces(*args, **kwargs):
        if kwargs.get("dates") is None:
            return pieces(*args, **kwargs)
        seen.append(SimpleNamespace(found=None, scored=0, looked_up=[], lists=0))
        seen[-1].found = pieces(*args, **kwargs)
        return seen[-1].found

    def ranked(self, numpy, conn, identity, dim, query, k, scored, *args, **kwargs):
        if kwargs["dates"] is not None:
            seen[-1].scored = sum(len(rowids) for rowids, _scores in scored) // 8
        return rank(self, numpy, conn, identity, dim, query, k, scored, *args, **kwargs)

    class Connection(sqlite3.Connection):
        def execute(self, sql, *args):
            if not seen:  # Another kind of search.
                return super().execute(sql, *args)
            step = len(seen[-1].looked_up) if "max(place)" in sql else None
            seen[-1].lists += "SELECT json_group_array(v.rowid) FROM lcm_chunk_meta" in sql
            if spoil(step, sql) != sql:
                return super().execute(spoil(step, sql))
            if step is not None:
                seen[-1].looked_up.append(len(json.loads(args[0][0])))
                on_lookup(step + 1)
            return super().execute(sql, *args)

    with monkeypatch.context() as patch:
        patch.setattr(vsm, "_TWO_READERS_BYTES", small_bytes)
        patch.setattr(vsm, "_DATED_LOOKUPS", lookups)
        patch.setattr(VectorStore, "_search_in_pieces", in_pieces)
        patch.setattr(VectorStore, "_rank_pieces", ranked)
        patch.setattr(sqlite3, "connect", lambda *args, **kwargs: connect(*args, **{"factory": Connection, **kwargs}))
        yield seen


DATES = {
    "from": {"since": T0 + 1_400}, "from the middle": {"since": T0 + 700}, "from long ago": {"since": T0 - 1e6},
    "from in the future": {"since": T0 + 1e6}, "until": {"until": T0 + 90}, "until the last": {"until": T0 + 1e6},
    "from and until": {"since": T0 + 1_200, "until": T0 + 1_300}, "nothing between": {"since": T0 + 1_300, "until": T0 + 1_200},
}


@pytest.mark.parametrize("case", DATES)
@pytest.mark.parametrize("lookups", [12_000, 201])
def test_a_large_store_answers_dates_as_row_by_row(dated_corpus, monkeypatch, case, lookups):
    corpus, rng = dated_corpus, np.random.default_rng(12)
    with _dated(monkeypatch, lookups) as seen:
        for question in (_unit(rng), _unit(rng)):
            for k in (1, 10, 200, 5_000):
                for rows, readers in ((100, 2), (4_096, 1)):
                    _pieces(monkeypatch, rows, readers)
                    result = _search(corpus, "knn_chunks", question, k, deadline=time.monotonic() + 60, **DATES[case])
                    _assert_same(result, corpus, "knn_chunks", question, k, **DATES[case])
    assert len(seen) == 16
    # No message was written since then, or the index of the sent times shows an empty range: no vector to read.
    indexed = corpus.connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'idx_msg_conversation_observed'").fetchone()
    assert all(one.found for one in seen) == (case != "from in the future" and not (indexed and case == "nothing between"))


@pytest.mark.parametrize("event_time_dates", [True, False])
@pytest.mark.parametrize("order", ["as written", "newest first", "mixed"])
def test_the_rows_read_hold_every_message_in_the_range(tmp_path, monkeypatch, event_time_dates, order):
    """Vectors stored in any order, messages stored long after they were sent, and an import of old chats."""
    store, rng = _open(tmp_path / "lcm.db", event_time_dates=event_time_dates), np.random.default_rng(13)
    count = 1_200
    times = T0 + 1_000.0 * np.arange(count)
    numbers = {"as written": np.arange(count), "newest first": np.arange(count)[::-1], "mixed": rng.permutation(count)}[order]
    with store._write_transaction():
        for number in numbers.tolist():
            written = times[number]
            observed = (written - 5, written + 300, written + 301, written - 400_000, None, T0 - 1e7)[number % 6]
            _add(store.connection, number + 1, _unit(rng), written=float(written), observed=observed, session=f"s{number % 5}")
    everything = store.connection.execute(
        "SELECT v.rowid, m.timestamp, m.observed_at FROM lcm_chunk_vectors v JOIN messages m ON m.store_id = v.chunk_id + 0")
    rows = [(row[0], row[2] if event_time_dates and row[2] and row[2] <= row[1] + 300 else row[1]) for row in everything]
    windows = {}
    with _dated(monkeypatch) as seen:
        _pieces(monkeypatch, 64, 2)
        for newest in (1, 3, 40, 200, 290, 600):
            for shift in (-301.5, -300, 0, 0.5):
                since = float(times[-newest] + shift)
                # Every message in the range is an answer.
                result = _search(store, "knn_chunks", _unit(rng), count, since=since, deadline=time.monotonic() + 60)
                assert len(result) == sum(time_ >= since for _rowid, time_ in rows)
                if seen[-1].found:
                    windows[newest] = seen[-1].scored
    if order == "mixed":  # The newest lie everywhere: all rows are read, or the list comes first.
        assert set(windows) == {1, 200, 290, 600} and windows[200] > count * 0.95, windows
    else:  # Whole pieces of 64 rows.
        assert windows[1] <= 64 and windows[40] <= 64 and windows[200] <= 256 and windows[600] == count, windows
    store.close()


@pytest.mark.parametrize("inside", [0, 3, 10, 400])
@pytest.mark.parametrize("one_day", [True, False])
def test_the_lookups_end_when_few_lie_in_the_range(tmp_path, monkeypatch, inside, one_day):
    """At most so many rows as the limit says and one list; with the time index, at most the messages written since."""
    store, rng = _open(tmp_path / "lcm.db"), np.random.default_rng(14)
    count, limit = 3_000, 500 if one_day else 300
    with store._write_transaction():
        for number in range(1, count + 1):
            late = number > count - 400
            written = T0 + (1e6 if one_day or late else 0) + number
            sent = T0 + 1e6 if number > count - inside else T0 - 1e6
            _add(store.connection, number, _unit(rng), written=written, observed=sent)
    question = _unit(rng)
    _pieces(monkeypatch, 256, 2)
    monkeypatch.setattr(vsm, "_LOOKUP_STEP", 150)
    fetched, fetch = [], VectorStore._bounded_chunk_candidate_ids
    monkeypatch.setattr(VectorStore, "_bounded_chunk_candidate_ids",
                        lambda self, *args, **kwargs: fetched.append(kwargs["limit"]) or fetch(self, *args, **kwargs))
    with _dated(monkeypatch, limit) as seen:
        result = _search(store, "knn_chunks", question, 20, since=T0 + 1e6, deadline=time.monotonic() + 60)
        # No second list of the range, only the look whether the store holds a vector at all.
        assert fetched == ([] if inside else [1])
        _assert_same(result, store, "knn_chunks", question, 20, since=T0 + 1e6)
    assert len(result) == min(inside, 20)
    one, = seen
    most = limit if one_day else 400
    # With 400 inside, one or two steps of 150 find enough.
    assert sum(one.looked_up) == (most if inside < 20 else 300 if one_day else 150)
    if one_day:
        assert (one.scored, one.lists) == (count, int(inside < 400))
    else:
        # Two whole pieces; all 400 written since the date, although that is above the limit.
        assert (one.scored, one.lists) == (512, 0)
    store.close()


@pytest.mark.parametrize("dates", [{"since": T0}, {"since": T0, "until": T0}], ids=["from", "from and until"])
@pytest.mark.parametrize("sent_times, gap, scored", [
    (True, 1_500, 1_600), (True, 1_501, 100), (False, 1_500, 1_600), (False, 1_501, None)])
def test_rows_far_apart_are_not_read_as_one_stretch(tmp_path, monkeypatch, dates, sent_times, gap, scored):
    """50 rows on both sides of ``gap`` old ones: read up to 16 times as many rows as lie in the range, else each by
    its number. Without the index of the sent times the list knows no end date: then (None) the path with a list."""
    store, rng = _open(tmp_path / "lcm.db"), np.random.default_rng(16)
    with store._write_transaction():
        for number in range(1, gap + 1_801):
            late = number <= 50 or gap + 50 < number <= gap + 100
            _add(store.connection, number, _unit(rng), written=T0 if late else T0 - 1e6)
        for number in range(5_000, 12_000):  # The time index is asked only when the message three quarters down is older.
            store.connection.execute("INSERT INTO messages(store_id,session_id,role,content,timestamp) VALUES(?,'s','user','',?)",
                                     (number, T0 - 1e6))
        if sent_times:
            _index_sent_times(store.connection)
    question = _unit(rng)
    _pieces(monkeypatch, 100, 2)
    with _dated(monkeypatch) as seen:
        result = _search(store, "knn_chunks", question, 7, deadline=time.monotonic() + 60, **dates)
        _assert_same(result, store, "knn_chunks", question, 7, **dates)
    assert len(result) == 7 and (seen[0].scored if seen[0].found else None) == scored
    store.close()


@pytest.mark.parametrize("sent_times, since_then, inside", [(False, 170, 1), (False, 100, 1), (True, 170, 150), (True, 120, 110)])
def test_a_list_without_an_end_date_does_not_lead_to_scattered_vectors(tmp_path, monkeypatch, sent_times, since_then, inside):
    """Only the vectors between both dates are read, also without the index of the sent times or when too many lie there."""
    store, rng, count = _open(tmp_path / "lcm.db"), np.random.default_rng(33), 3_200
    with store._write_transaction():
        for number in rng.permutation(np.arange(1, count + 1)).tolist():
            _add(store.connection, number, _unit(rng), written=T0 + 1_000 * number)
        if sent_times:
            _index_sent_times(store.connection)
    first = count - since_then + 1
    dates = {"since": T0 + 1_000 * first, "until": T0 + 1_000 * (first + inside - 1)}
    read, sizes = VectorStore._read_piece, []

    def noted(numpy, conn, head, source, args, dim):
        found = read(numpy, conn, head, source, args, dim)
        if head == "v.rowid":
            sizes.append(len(found[0]))
        return found

    monkeypatch.setattr(VectorStore, "_read_piece", staticmethod(noted))
    with _dated(monkeypatch):
        result = _search(store, "knn_chunks", np.eye(DIM)[0], 5, deadline=time.monotonic() + 60, **dates)
    assert sum(sizes) == inside
    _assert_same(result, store, "knn_chunks", np.eye(DIM)[0], 5, **dates)
    store.close()


def _sent_and_written(path, rng, order, *, imported, count=3_200, **config):
    """One message every 100 s with one vector; the vectors were stored in ``order``. Sent times as in the first tests."""
    store = _open(path, **config)
    numbers = {"as sent": np.arange(count), "newest first": np.arange(count)[::-1], "mixed": rng.permutation(count)}[order]
    with store._write_transaction():
        conn = store.connection
        for number in numbers.tolist():
            sent = T0 + 100.0 * number
            written = T0 + 1e7 + number / 100 if imported else sent + 5
            observed = sent if imported else (sent, None, written + 300, written + 301, sent - 4_000,
                                              5.0 if number % 180 == 5 else None)[number % 6]
            _add(conn, number + 1, _unit(rng), written=written, observed=observed, session=f"s{number % 5}")
            conn.execute("UPDATE messages SET conversation_id = ? WHERE store_id = ?",
                         ((None, "", "c1", "c2")[number % 4], number + 1))
        _index_sent_times(conn)
    return store


@pytest.mark.parametrize("imported", [False, True])
@pytest.mark.parametrize("order", ["as sent", "newest first", "mixed"])
def test_only_the_vectors_of_a_narrow_range_are_read(tmp_path, monkeypatch, order, imported):
    """Any place in the history, also when the vectors lie scattered; a wider range is read as before."""
    rng = np.random.default_rng(23)
    store = _sent_and_written(tmp_path / "lcm.db", rng, order, imported=imported)
    _pieces(monkeypatch, 64, 2)
    with _dated(monkeypatch) as seen:
        for first in (0, 1_600, 3_140):
            for last in (first + 59, None if first == 3_140 else first + 30):
                dates = {"since": T0 + 100.0 * first, "until": None if last is None else T0 + 100.0 * last + 50}
                question = _unit(rng)
                for k in (3, 5_000):
                    result = _search(store, "knn_chunks", question, k, deadline=time.monotonic() + 60, **dates)
                    _assert_same(result, store, "knn_chunks", question, k, **dates)
                    with monkeypatch.context() as patch:
                        patch.setattr(vsm, "_TWO_READERS_BYTES", 10**12)
                        small = _search(store, "knn_chunks", question, k, deadline=time.monotonic() + 60, **dates)
                        _assert_same(small, store, "knn_chunks", question, k, **dates)
                assert seen[-1].found is None and seen[-2].found and not seen[-2].lists
                # Up to 40 more were sent within the range, but reached the store later; whole pieces of 64.
                assert seen[-2].scored <= (150 if order == "mixed" else 256), (dates, seen[-2])
        result = _search(store, "knn_chunks", question, 5, until=T0 + 100.0 * 30, deadline=time.monotonic() + 60)
        _assert_same(result, store, "knn_chunks", question, 5, until=T0 + 100.0 * 30)
        assert seen[-1].scored <= 64
        wide = {"since": T0 + 100_000.0, "until": T0 + 140_000.0}  # 400 of 3,200, more than every sixteenth.
        _assert_same(_search(store, "knn_chunks", question, 5, deadline=time.monotonic() + 60, **wide),
                     store, "knn_chunks", question, 5, **wide)
        assert seen[-1].scored == 3_200
    store.close()


@pytest.mark.parametrize("order, inside, listed", [
    ("mixed", 40, True), ("mixed", 100, True), ("mixed", 101, False), ("as sent", 200, True), ("as sent", 201, False)])
def test_a_range_with_too_many_vectors_is_read_as_before(tmp_path, monkeypatch, order, inside, listed):
    """The limit is every sixteenth vector, and every 32nd when they lie scattered."""
    store = _sent_and_written(tmp_path / "lcm.db", np.random.default_rng(27), order, imported=True)
    dates = {"since": T0 + 100_000, "until": T0 + 100_000 + 100 * (inside - 1)}
    assert (store._few_messages_sql(store.connection, dates["since"], dates["until"]) is not None) == listed
    _pieces(monkeypatch, 50, 2)
    with _dated(monkeypatch) as seen:
        result = _search(store, "knn_chunks", np.eye(DIM)[0], 5, deadline=time.monotonic() + 60, **dates)
        _assert_same(result, store, "knn_chunks", np.eye(DIM)[0], 5, **dates)
        assert seen[-1].scored == (inside if listed else 3_200)
        # The other filters and the hidden copies keep their way.
        for options in ({"conversation_ids": ["s1"]}, {"source": "cli"}, {"hide_copies": True}):
            with monkeypatch.context() as patch:
                patch.setattr(VectorStore, "_few_messages_sql", None)
                _search(store, "knn_chunks", np.eye(DIM)[0], 5, deadline=time.monotonic() + 60, **options, **dates)
                _row_by_row(store, "knn_chunks", np.eye(DIM)[0], 5, **dates)
    store.close()


@pytest.mark.parametrize("last, listed", [(1_404, True), (1_405, False)])
def test_close_together_means_four_times_as_many_rows(tmp_path, last, listed):
    """101 vectors, one more than every 32nd: 100 side by side and one 303 or 304 rows behind them."""
    store = _sent_and_written(tmp_path / "lcm.db", np.random.default_rng(32), "as sent", imported=True)
    conn = store.connection
    conn.execute("INSERT INTO messages(store_id,session_id,role,content,timestamp) VALUES(10000,'s','user','',1)")
    conn.execute("DELETE FROM lcm_chunk_meta WHERE store_id BETWEEN 1101 AND 1500 AND store_id <> ?", (last,))
    assert (store._few_messages_sql(conn, T0 + 100_000, T0 + 145_000) is not None) == listed
    store.close()


@pytest.mark.parametrize("inside", [400, 401])
def test_a_list_of_more_than_every_eighth_message_is_not_counted_to_its_end(tmp_path, monkeypatch, inside):
    """Even when these messages have no vector. Here a list names each message once: none was sent on the day it was written."""
    store = _sent_and_written(tmp_path / "lcm.db", np.random.default_rng(31), "mixed", imported=True)
    store.connection.execute("DELETE FROM lcm_chunk_meta WHERE store_id BETWEEN 1001 AND 1401")
    dates = {"since": T0 + 100_000, "until": T0 + 100_000 + 100 * (inside - 1)}
    assert (store._few_messages_sql(store.connection, dates["since"], dates["until"]) is None) == (inside == 401)
    question = np.eye(DIM)[0]
    with _dated(monkeypatch):
        _assert_same(_search(store, "knn_chunks", question, 5, deadline=time.monotonic() + 60, **dates), store, "knn_chunks", question, 5, **dates)
    store.close()


def test_far_apart_vectors_are_shared_by_the_readers(tmp_path, monkeypatch):
    store = _sent_and_written(tmp_path / "lcm.db", np.random.default_rng(29), "mixed", imported=True)
    with store._write_transaction():
        for number in range(1_001, 1_021):  # A second model has vectors of the same messages: they are not read.
            _add(store.connection, number, np.eye(DIM)[0], model="other")
    read, sizes = VectorStore._read_piece, []

    def noted(numpy, conn, head, source, args, dim):
        found = read(numpy, conn, head, source, args, dim)
        if head == "v.rowid":
            sizes.append(len(found[0]))
        return found

    monkeypatch.setattr(VectorStore, "_read_piece", staticmethod(noted))
    # Four readers for the whole stretch, one for so few rows.
    monkeypatch.setattr(vsm, "_reading_plan", lambda total, _cpus: (2**20, 4 if total > 1_000 * DIM * 4 else 1))
    with _dated(monkeypatch), _no_leftovers(monkeypatch) as opened:
        assert _search(store, "knn_chunks", np.eye(DIM)[0], 5, since=T0 + 100_000, until=T0 + 104_100, deadline=time.monotonic() + 60)
    assert len(opened) == 4 and sorted(sizes) == [9, 11, 11, 11]
    store.close()


def test_the_written_time_alone_leads_when_sent_times_do_not_count(tmp_path, monkeypatch):
    """An import with event times switched off: no message was sent on that day, but all were written then."""
    store = _sent_and_written(tmp_path / "lcm.db", np.random.default_rng(30), "mixed", imported=True, event_time_dates=False)
    dates = {"since": T0 + 1e7 + 10, "until": T0 + 1e7 + 10.9}
    for small_bytes in (0, 10**12):
        with _dated(monkeypatch, small_bytes=small_bytes):
            result = _search(store, "knn_chunks", np.eye(DIM)[0], 500, deadline=time.monotonic() + 60, **dates)
            _assert_same(result, store, "knn_chunks", np.eye(DIM)[0], 500, **dates)
        assert len(result) == 91
    store.close()


@pytest.mark.parametrize("small_bytes", [0, 10**12], ids=["large", "small"])
@pytest.mark.parametrize("part", [
    "SELECT (SELECT count(id) FROM (SELECT id FROM talks", "SELECT count(*) FROM (SELECT 1 FROM (WITH",
    "SELECT max(rowid) FROM lcm_chunk_vectors", "SELECT count(*), min(id), max(id)", "json_group_array("])
def test_an_interrupt_while_the_range_is_listed_ends_the_search(tmp_path, monkeypatch, part, small_bytes):
    store = _sent_and_written(tmp_path / "lcm.db", np.random.default_rng(28), "mixed", imported=True)
    connect, stop = sqlite3.connect, [part]

    class Connection(sqlite3.Connection):
        def execute(self, sql, *args):
            if stop and stop[0] in sql:
                stop.pop()
                once = [1]
                self.set_progress_handler(lambda: once.pop() if once else 0, 1)
            return super().execute(sql, *args)

    monkeypatch.setattr(vsm, "_TWO_READERS_BYTES", small_bytes)
    monkeypatch.setattr(sqlite3, "connect", lambda *args, **kwargs: connect(*args, **{"factory": Connection, **kwargs}))
    result = _search(store, "knn_chunks", np.eye(DIM)[0], 5, since=T0 + 100_000, until=T0 + 104_000, deadline=time.monotonic() + 60)
    assert not stop and (list(result), result.coverage, result.scanned) == ([], "bounded", 0)
    store.close()


def test_the_steps_to_a_narrow_range_do_not_grow_with_the_store(tmp_path, monkeypatch):
    """Counted, not timed: every step on the way from the dates to the vectors is a seek."""
    steps, rng = {}, np.random.default_rng(24)
    for count in (2_000, 8_000):
        path = tmp_path / f"{count}.db"
        _sent_and_written(path, rng, "mixed", imported=False, count=count).close()
        with contextlib.closing(sqlite3.connect(path)) as conn:
            conn.execute("ANALYZE")
            conn.commit()
        for small_bytes in (0, 10**12):  # The large and the small store's way.
            with _dated(monkeypatch, small_bytes=small_bytes), _counted(monkeypatch) as cost:
                store = VectorStore(path)
                cost["steps"] = 0
                result = _search(store, "knn_chunks", _unit(rng), 5, since=T0 + 100_000, until=T0 + 104_000,
                                 deadline=time.monotonic() + 60)
                steps[count, small_bytes] = cost["steps"]
                store.close()
            assert len(result) == 5
    for small_bytes in (0, 10**12):
        assert steps[8_000, small_bytes] <= steps[2_000, small_bytes] + 20, steps


def test_time_over_while_reading_by_number_leaves_the_newest(tmp_path, monkeypatch):
    store = _sent_and_written(tmp_path / "lcm.db", np.random.default_rng(25), "mixed", imported=True)
    clock, now, read = time.monotonic, [0.0], VectorStore._read_piece
    monkeypatch.setattr(vsm, "_monotonic", lambda: clock() + now[0])
    pieces = []

    def slow(numpy, conn, head, source, args, dim):
        found = read(numpy, conn, head, source, args, dim)
        if head == "v.rowid":
            pieces.append(found[0])
            if len(pieces) == 2:
                now[0] = 59.0  # Into the reserve.
        return found

    monkeypatch.setattr(VectorStore, "_read_piece", staticmethod(slow))
    _pieces(monkeypatch, 20, 1)
    with _dated(monkeypatch) as seen:
        result = _search(store, "knn_chunks", np.eye(DIM)[0], 10, since=T0 + 100_000, until=T0 + 109_000, deadline=clock() + 60)
    assert (result.coverage, result.scanned, len(result), len(pieces)) == ("bounded", 40, 10, 2)
    rows = [row[0] for row in store.connection.execute(
        "SELECT v.rowid FROM lcm_chunk_vectors v JOIN messages m ON m.store_id = v.chunk_id + 0 "
        "WHERE m.observed_at BETWEEN ? AND ? ORDER BY v.rowid DESC", (T0 + 100_000, T0 + 109_000))]
    assert sorted(pieces[0] + pieces[1], reverse=True) == rows[:40] and seen[-1].found
    store.close()


def test_without_the_index_of_the_sent_times_every_statement_stays(tmp_path, monkeypatch):
    store = _sent_and_written(tmp_path / "lcm.db", np.random.default_rng(26), "as sent", imported=False)
    store.connection.execute("DROP INDEX idx_msg_conversation_observed")
    logs, connect = {}, sqlite3.connect

    def traced(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(log.append)
        return conn

    for small_bytes in (0, 10**12):
        for way in ("now", "before"):
            log = logs[way] = []
            with _dated(monkeypatch, small_bytes=small_bytes), monkeypatch.context() as patch:
                if way == "before":
                    patch.setattr(VectorStore, "_few_messages_sql", lambda *a: None)
                patch.setattr(sqlite3, "connect", traced)
                store.connection.set_trace_callback(log.append)
                for dates in ({"since": T0 + 310_000}, {"since": T0 + 1_000, "until": T0 + 5_000}, {"until": T0 + 5_000}):
                    assert _search(store, "knn_chunks", np.eye(DIM)[0], 5, deadline=time.monotonic() + 60, **dates)
                store.connection.set_trace_callback(None)
        assert logs["now"] == logs["before"] != []
    store.close()


def _replace_a_late_one(conn):
    _drop(conn, 290)
    _add(conn, 290, np.eye(DIM)[0])


@pytest.mark.parametrize("sent_times", [False, True])
@pytest.mark.parametrize("since", [T0 + 10_000, T0 + 230_000, T0 + 285_000], ids=["whole table", "window", "narrow"])
@pytest.mark.parametrize("write", [_number_given_again, _replace_a_late_one, lambda conn: conn.execute("DELETE FROM messages")],
                         ids=["number given again", "replaced", "messages deleted"])
def test_a_write_during_a_dated_search_changes_nothing(tmp_path, monkeypatch, since, write, sent_times):
    path = tmp_path / "lcm.db"
    store, rng = _open(path), np.random.default_rng(17)
    with store._write_transaction():
        for number in range(1, 301):
            _add(store.connection, number, np.eye(DIM)[0] if number == 300 else _unit(rng), written=T0 + 1_000 * number)
    question = np.eye(DIM)[0]
    _pieces(monkeypatch, 10, 2)
    with _dated(monkeypatch) as seen:
        def ask():
            return list(_search(store, "knn_chunks", question, 20, since=since, deadline=time.monotonic() + 60))

        before = ask()
        _write_meanwhile(monkeypatch, path, write, after_pieces=2)
        during, after = ask(), ask()
    assert during == before != after and before[0][0] == "300:0" and all(one.found for one in seen[:2])
    store.close()


@pytest.mark.parametrize("old_store", ["", "no index", "no event time", "sent times indexed"])
def test_a_large_store_with_several_chunks_and_equal_vectors(tmp_path, monkeypatch, old_store):
    """Three chunks per message, one of them without a vector, and equal vectors at the edge of ``k``."""
    path = tmp_path / "lcm.db"
    store, rng = _open(path), np.random.default_rng(18)
    shared, identity = [_unit(rng) for _ in range(6)], _identity("knn_chunks")
    with store._write_transaction():
        conn = store.connection
        for number in rng.permutation(np.arange(1, 901)).tolist():
            _add(conn, number, shared[number % 6], observed=T0 + number - 400 if number % 4 == 0 else None, archived=int(number % 7 == 0))
            conn.execute("INSERT INTO lcm_chunk_meta VALUES(?,?,?,1,4,8,1,'t',0)", (f"{number}:1", identity, number))
            conn.execute("INSERT INTO lcm_chunk_meta VALUES(?,?,?,2,8,9,1,'t',0)", (f"{number}:2", identity, number))
            conn.execute("INSERT INTO lcm_chunk_vectors VALUES(?,?,?)", (f"{number}:1", identity, shared[number % 5].tobytes()))
        if old_store == "no index":
            conn.execute("DROP INDEX idx_msg_session_ts")
        elif old_store == "no event time":
            conn.execute("ALTER TABLE messages DROP COLUMN observed_at")
        elif old_store:
            _index_sent_times(conn)
    writer, store = store, ReadOnlyVectorStore(path, config=LCMConfig()) if old_store else VectorStore(path)
    row = {ident: rowid for rowid, ident in store.connection.execute("SELECT rowid, chunk_id FROM lcm_chunk_vectors")}
    with _dated(monkeypatch) as seen:
        for dates in ({"since": T0 + 800}, {"since": T0 + 200}, {"since": T0 + 200, "until": T0 + 500}, {"until": T0 + 60},
                      {"since": T0 + 400, "until": T0 + 420}):
            for k in (5, 40, 170):
                result = _search(store, "knn_chunks", shared[2], k, deadline=time.monotonic() + 60, **dates)
                _assert_same(result, store, "knn_chunks", shared[2], k, **dates)
                assert [row[hit[0]] for hit in result] == [row[hit[0]] for hit in sorted(result, key=lambda hit: (-hit[1], -row[hit[0]]))]
                everything = _search(store, "knn_chunks", shared[2], 5_000, deadline=time.monotonic() + 60, **dates)
                assert list(result) == list(everything)[:k]
    assert all(one.found for one in seen)
    store.close()
    writer.close()


def test_a_cut_dated_search_shows_what_it_found_without_a_list(tmp_path, monkeypatch):
    store = _open(tmp_path / "lcm.db")
    with store._write_transaction():
        for number in range(1, 2_001):  # The newest three lie in the range.
            _add(store.connection, number, np.eye(DIM)[0], observed=T0 + 5_000 + number if number > 1_997 else T0, written=T0 + 7_000)
    _pieces(monkeypatch, 500, 1)
    late, clock, read = [0.0], time.monotonic, VectorStore._read_piece

    def slow(*args):
        late[0] = 99.5
        return read(*args)

    with _dated(monkeypatch, 400) as seen:
        monkeypatch.setattr(vsm, "_monotonic", lambda: clock() + late[0])
        monkeypatch.setattr(VectorStore, "_read_piece", staticmethod(slow))
        result = _search(store, "knn_chunks", np.eye(DIM)[0], 10, since=T0 + 5_000, deadline=clock() + 100)
    assert (result.coverage, result.scanned, seen[0].lists) == ("bounded", 500, 0)
    assert [row[0] for row in result] == ["2000:0", "1999:0", "1998:0"]
    store.close()


def test_a_list_that_takes_too_long_leaves_the_best_found_so_far(tmp_path, monkeypatch):
    """Eight of 2,000 lie in the range, and five of them among the 400 rows that were looked up."""
    store, inside = _open(tmp_path / "lcm.db"), (3, 90, 200, 201, 399, 700, 1_500, 1_999)
    with store._write_transaction():
        for number in range(1, 2_001):
            vector = np.eye(DIM)[0] * np.cos(number / 2_000) + np.eye(DIM)[1] * np.sin(number / 2_000)
            _add(store.connection, number, vector, written=T0 + 7_000,
                 observed=T0 + number / 200 if number in inside else T0 - 5_000)
    _pieces(monkeypatch, 500, 2)
    def list_as(statement):
        return lambda step, sql: statement if step is None and "json_group_array(v.rowid) FROM lcm_chunk_meta" in sql else sql

    endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT max(i) FROM n"
    with _dated(monkeypatch, 400, spoil=list_as(endless)) as seen, _no_leftovers(monkeypatch):
        started = time.monotonic()
        result = _search(store, "knn_chunks", np.eye(DIM)[0], 10, since=T0 - 1, deadline=started + 2)
        assert time.monotonic() - started < 2
    assert (result.coverage, result.scanned, seen[0].lists) == ("bounded", 2_000, 1)
    assert [row[0] for row in result] == [f"{number}:0" for number in inside[:5]]
    # Only 1,999 lies in this range: nothing found and not finished is not "nothing there".
    with _dated(monkeypatch, 400, spoil=list_as(endless)):
        result = _search(store, "knn_chunks", np.eye(DIM)[0], 10, since=T0 + 9, deadline=time.monotonic() + 2)
    assert (list(result), result.coverage, result.scanned) == ([], "bounded", 2_000)
    # Another fault of that statement: the way with a list first answers.
    with _dated(monkeypatch, 400, spoil=list_as("SELECT * FROM nowhere")) as seen, _no_leftovers(monkeypatch):
        result = _search(store, "knn_chunks", np.eye(DIM)[0], 10, since=T0 - 1, deadline=time.monotonic() + 60)
    assert [row[0] for row in result] == [f"{number}:0" for number in inside] and seen[0].found is None
    # The time ends between two steps of the lookups.
    late, clock = [0.0], time.monotonic
    monkeypatch.setattr(vsm, "_LOOKUP_STEP", 100)
    monkeypatch.setattr(vsm, "_monotonic", lambda: clock() + late[0])
    with _dated(monkeypatch, on_lookup=lambda count: late.__setitem__(0, 99.9 if count == 2 else 0.0)) as seen:
        result = _search(store, "knn_chunks", np.eye(DIM)[0], 10, since=T0 - 1, deadline=clock() + 100)
    assert (result.coverage, result.scanned, seen[0].looked_up, seen[0].lists) == ("bounded", 2_000, [100, 100], 0)
    assert [row[0] for row in result] == ["3:0", "90:0", "200:0"]
    # The time ends inside the third step.
    monkeypatch.setattr(vsm, "_monotonic", clock)
    with _dated(monkeypatch, spoil=lambda step, sql: endless if step == 2 else sql), _no_leftovers(monkeypatch):
        end = clock() + 4
        result = _search(store, "knn_chunks", np.eye(DIM)[0], 10, since=T0 - 1, deadline=end)
        assert clock() < end
    assert (result.coverage, [row[0] for row in result]) == ("bounded", ["3:0", "90:0", "200:0"])
    store.close()


@pytest.mark.parametrize("k, lookups, steps", [(3, 12_000, 1), (10, 12_000, 2), (4, 250, 1)],
                         ids=["enough found", "all looked up", "list"])
def test_time_over_in_the_second_scoring_keeps_the_hits_in_the_range(tmp_path, monkeypatch, k, lookups, steps):
    """The rows between the best three lie outside the range, so the second scoring reads more than ``k`` rows."""
    store, inside = _open(tmp_path / "lcm.db"), (3, 90, 200, 400, 450, 700, 1_500)
    with store._write_transaction():
        for number in range(1, 2_001):
            vector = np.eye(DIM)[0] * np.cos(number / 2_000) + np.eye(DIM)[1] * np.sin(number / 2_000)
            _add(store.connection, number, vector, written=T0 + 7_000, observed=T0 if number in inside else T0 - 5_000)
    _pieces(monkeypatch, 500, 2)
    dates = {"since": T0 - 1, "until": T0 + 1}
    whole = _row_by_row(store, "knn_chunks", np.eye(DIM)[0], k, **dates)
    endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT max(i), 1, 0 FROM n"
    late, clock, scorings = [0.0], time.monotonic, []

    def no_time_left():
        late[0] = 94.0

    def first_is(statement, _step, sql):
        if "SELECT json_group_array(v.rowid) FROM lcm_chunk_meta" in sql:
            no_time_left()
        if "'chunk')), CAST" not in sql:
            return sql
        scorings.append(sql)
        return statement if len(scorings) <= 2 else sql  # ``_dated`` asks twice for a statement it changes.

    # Of 100 s the last 40 are the reserve. After the lookups or the list 6 s are left, and 5 of them must stay.
    monkeypatch.setattr(vsm, "_PIECE_RESERVE_S", 40.0)
    monkeypatch.setattr(vsm, "_monotonic", lambda: clock() + late[0])
    with _dated(monkeypatch, lookups, spoil=partial(first_is, endless),
                on_lookup=lambda count: no_time_left() if count == steps and lookups > 250 else None) as seen, _no_leftovers(monkeypatch):
        end = clock() + 100
        result = _search(store, "knn_chunks", np.eye(DIM)[0], k, deadline=end, **dates)
        assert vsm._monotonic() < end - 1
    assert (result.coverage, len(seen[0].looked_up), seen[0].lists, len(scorings)) == ("bounded", steps, int(lookups == 250), 3)
    assert [row[0] for row in result] == [f"{number}:0" for number in inside[:k]] == [row[0] for row in whole]
    assert [row[1] for row in result] == pytest.approx([row[1] for row in whole], abs=1e-6)
    # Another fault of that statement: the way with a list first answers.
    late[0] = 0.0
    scorings.clear()
    with _dated(monkeypatch, lookups, spoil=partial(first_is, "SELECT * FROM nowhere")) as seen:
        result = _search(store, "knn_chunks", np.eye(DIM)[0], k, deadline=clock() + 200, **dates)
    assert (list(result), result.coverage, seen[0].found) == (list(whole), "full", None)
    store.close()


def test_the_first_vector_written_during_a_dated_search_is_found(tmp_path, monkeypatch):
    """Only archived vectors, and a second connection stores the first live one before the candidates are listed."""
    path = tmp_path / "lcm.db"
    store, rng = _open(path), np.random.default_rng(19)
    with store._write_transaction():
        for number in range(1, 301):
            _add(store.connection, number, _unit(rng), archived=1)
    question, dates, whole_corpus = _unit(rng), {"until": T0 + 5_000}, VectorStore._search_whole_corpus
    writes = []

    def then_write(self, *args, **kwargs):
        found = whole_corpus(self, *args, **kwargs)
        if writes:
            with contextlib.closing(sqlite3.connect(path)) as conn, conn:
                writes.pop()(conn)
        return found

    monkeypatch.setattr(VectorStore, "_search_whole_corpus", then_write)
    with _dated(monkeypatch) as seen:
        result = _search(store, "knn_chunks", question, **dates)
        assert (list(result), result.coverage, result.reason) == ([], "none", None)
        writes.append(lambda conn: _add(conn, 301, question))
        result = _search(store, "knn_chunks", question, **dates)
    assert ([row[0] for row in result], result.coverage) == (["301:0"], "full")
    assert [one.found for one in seen] == [None, None]
    store.close()


def test_a_list_comes_first_for_other_filters_and_in_a_small_store(corpus, monkeypatch):
    with _dated(monkeypatch) as seen:
        for options in ({"conversation_ids": ["s3"]}, {"source": "cli"}, {"hide_copies": True}):
            _assert_same(_search(corpus, "knn_chunks", np.eye(DIM)[0], since=T0 + 700, **options),
                         corpus, "knn_chunks", np.eye(DIM)[0], 10, since=T0 + 700, **options)
        assert not seen
    for small_bytes, opened in ((5_000 * DIM * 4, 1), (10**9, 0)):  # The vectors, or the whole file, are small.
        with _dated(monkeypatch, small_bytes=small_bytes) as seen, _no_leftovers(monkeypatch) as connections:
            corpus._search_whole_corpus(np, _identity("knn_chunks"), DIM, np.eye(DIM)[0], 10, chunk=True,
                                        deadline=None, dates=(T0 + 700, None))
        assert [one.found for one in seen] == [None] and len(connections) == opened


@pytest.mark.parametrize("own, read", [(200, False), (201, True)])
def test_only_the_vectors_of_the_searched_model_make_a_store_large(tmp_path, monkeypatch, own, read):
    """An older model left 1,000 vectors below those of the new one."""
    store, rng = _open(tmp_path / "lcm.db"), np.random.default_rng(20)
    with store._write_transaction():
        for number in range(1, 1_001):
            _add(store.connection, number, _unit(rng), model="other")
        for number in range(1, own + 1):
            _add(store.connection, number, _unit(rng))
    question, dates = _unit(rng), {"since": T0 + 50, "until": T0 + 150}
    with _dated(monkeypatch, small_bytes=200 * DIM * 4) as seen:
        result = _search(store, "knn_chunks", question, deadline=time.monotonic() + 60, **dates)
        _assert_same(result, store, "knn_chunks", question, 10, **dates)
    assert len(result) == 10 and (seen[0].found is not None) == read
    store.close()


def test_a_damaged_vector_outside_the_range_does_not_change_a_dated_answer(tmp_path, monkeypatch, caplog):
    store, rng = _open(tmp_path / "lcm.db"), np.random.default_rng(15)
    with store._write_transaction():
        for number in range(1, 601):
            _add(store.connection, number, _unit(rng))
    _damage(b"1234")(store, monkeypatch)
    question = _unit(rng)
    with _dated(monkeypatch) as seen, caplog.at_level(logging.WARNING, logger=vsm.logger.name):
        result = _search(store, "knn_chunks", question, since=T0 + 100, deadline=time.monotonic() + 60)
        _assert_same(result, store, "knn_chunks", question, 10, since=T0 + 100)
    assert len(result) == 10 and seen[0].found is None and "row 7 " in caplog.text
    store.close()


def test_ids_that_do_not_fit_in_one_row_are_fetched_row_by_row(corpus):
    sql, args = "SELECT value || ? FROM json_each('[\"b\", \"a\", \"c\"]')", ("x" * 300,)
    corpus._fetch_ids(sql, args, one_row=True)  # The schema is read before the limit holds.
    old = corpus.connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 500)
    try:
        assert corpus._fetch_ids(sql, args, one_row=True) == [letter + "x" * 300 for letter in "bac"]
    finally:
        corpus.connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, old)
    assert corpus._fetch_ids("SELECT x'00ff' UNION ALL SELECT 'a'", (), one_row=True) == [str(b"\x00\xff"), "a"]


# -- The time limit ------------------------------------------------------------

# Far longer than any time limit here, but it ends: a reader that is not interrupted fails its test.
ENDLESS = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 1e8) SELECT count(*) FROM c"


@pytest.mark.parametrize("search", SEARCHES)
@pytest.mark.parametrize("options", [{}, {"conversation_ids": ["s1", "s2"]}], ids=["everything", "two chats"])
def test_time_over_before_the_reading(corpus, monkeypatch, search, options):
    with _no_leftovers(monkeypatch):
        result = _search(corpus, search, np.eye(DIM)[0], deadline=time.monotonic() - 1, **options)
    assert (list(result), result.coverage, result.scanned, result.total) == ([], "bounded", 0, None)


@pytest.mark.parametrize("search", SEARCHES)
@pytest.mark.parametrize("options", [{}, {"since": T0}], ids=["everything", "from"])
@pytest.mark.parametrize("readers", [1, 2, 4])
def test_time_over_while_reading_returns_the_best_so_far(tmp_path, monkeypatch, search, options, readers):
    """The newest vectors were read, so they are what a cut-off search returns; the oldest and best is missing."""
    store = _open(tmp_path / "lcm.db")
    with store._write_transaction():
        for number in range(1, 1_001):
            _add(store.connection, number, np.eye(DIM)[0] * np.cos(number / 1_000) + np.eye(DIM)[1] * np.sin(number / 1_000))
    _pieces(monkeypatch, 100, readers)
    late, count = [0.0], [0]
    read, clock = VectorStore._read_piece, time.monotonic

    def slow(*args):
        count[0] += 1
        if count[0] == 3:
            late[0] = 99.5  # Inside the reserve of 1.2 s, before the deadline.
        return read(*args)

    monkeypatch.setattr(vsm, "_monotonic", lambda: clock() + late[0])
    monkeypatch.setattr(VectorStore, "_read_piece", staticmethod(slow))
    with _no_leftovers(monkeypatch):
        result = _search(store, search, np.eye(DIM)[0], 5, deadline=clock() + 100, **options)
    assert result.coverage == "bounded" and result.total is None
    assert result.scanned in range(300, 300 + 100 * readers, 100)
    oldest = 1_000 - result.scanned + 1
    assert [int(row[0].partition(":")[0]) for row in result] == list(range(oldest, oldest + 5))
    store.close()


@pytest.mark.parametrize("search", SEARCHES)
@pytest.mark.parametrize("before, after", [(0, 0), (40, 0), (0, 7)])
def test_a_cut_search_has_seen_the_newest_after_a_backfill(tmp_path, monkeypatch, search, before, after):
    """``/lcm embed backfill`` stores the newest first: the vector stored last belongs to the oldest history.

    Newer messages are stored one after the other, before or after that history: then one piece spans the seam,
    and only its first or only its last vector is a new one.
    """
    path = tmp_path / "lcm.db"
    config = LCMConfig(database_path=str(path), embeddings_enabled=True, embedding_provider="ollama", embedding_model="m")
    engine = SimpleNamespace(_config=config, _store=SimpleNamespace(db_path=path))

    def embed(texts):  # The newer, the closer to the question.
        angles = [1 - int(text.split()[1]) / 240 for text in texts]
        return [[float(np.cos(angle)), float(np.sin(angle))] for angle in angles]

    provider = SimpleNamespace(provider_id="ollama", model_id="m", last_skipped_documents=[], embed_documents=embed)
    monkeypatch.setattr(command, "resolve_provider", lambda *_args, **_options: provider)
    messages, dag, store = MessageStore(path), SummaryDAG(path), VectorStore(path, config=config)
    store.ensure_chunk_schema()
    store.register_profile("m", "ollama", 2)
    store.register_profile("m", "ollama", 2, task="chunk")
    newest = 200 + before + after
    live = [range(number, number + 1) for number in range(201, newest + 1)]
    for numbers in [*live[:before], range(1, 201), *live[before:]]:
        with store._write_transaction():
            for number in numbers:
                store.connection.execute(
                    "INSERT INTO messages(store_id,session_id,role,content,timestamp) VALUES(?,'s','user',?,?)",
                    (number, f"message {number} about boats", T0 + number))
                store.connection.execute(
                    "INSERT INTO summary_nodes(node_id,session_id,depth,summary,token_count,source_ids,source_type,created_at)"
                    " VALUES(?,'s',0,?,1,?,'messages',?)", (number, f"summary {number}", json.dumps([number]), T0 + number))
        command.handle_lcm_command(f"embed backfill{' --corpus chunks' * (search == 'knn_chunks')} --apply", engine)
    table, key = TABLES[search]
    stored = [int(row[0]) for row in store.connection.execute(f"SELECT CAST({key} AS INTEGER) FROM {table} ORDER BY rowid")]
    assert stored == [*range(201, 201 + before), *range(200, 0, -1), *range(201 + before, newest + 1)]
    _pieces(monkeypatch, 15, dim=2)
    read, clock, late, count = VectorStore._read_piece, time.monotonic, [0.0], [0]

    def slow(*args):
        count[0] += 1
        if count[0] == 2:
            late[0] = 99.5
        return read(*args)

    with monkeypatch.context() as patch:
        patch.setattr(vsm, "_monotonic", lambda: clock() + late[0])
        patch.setattr(VectorStore, "_read_piece", staticmethod(slow))
        cut = getattr(store, search)([1.0, 0.0], k=5, model="m", provider="ollama", full_scan=True, deadline=clock() + 100)
    assert cut.coverage == "bounded" and cut.scanned <= 30  # Two pieces; the one at the end of the table can be short.
    assert [int(row[0].partition(":")[0]) for row in cut] == list(range(newest, newest - 5, -1))
    for closing in (store, dag, messages):
        closing.close()


@pytest.mark.parametrize("search", SEARCHES)
@pytest.mark.parametrize("stage", ["reading", "ranking"])
@pytest.mark.parametrize("readers", [2, 4])
def test_the_interrupt_reaches_every_reader(corpus, monkeypatch, search, stage, readers):
    read, stopped = VectorStore._read_piece, []
    together = threading.Barrier(readers)

    def endless(numpy, conn, head, *args):
        if (stage == "ranking") != head.startswith("json_array"):
            return read(numpy, conn, head, *args)
        if stage == "reading":
            together.wait(10)  # All readers are inside a statement.
        try:
            conn.execute(ENDLESS).fetchone()
        except sqlite3.OperationalError as exc:
            stopped.append(exc.sqlite_errorcode)
            raise

    _pieces(monkeypatch, 100, readers)
    monkeypatch.setattr(VectorStore, "_read_piece", staticmethod(endless))
    started = time.monotonic()
    with _no_leftovers(monkeypatch) as opened:
        result = _search(corpus, search, np.eye(DIM)[0], deadline=time.monotonic() + 0.7)
    assert time.monotonic() - started < 10
    assert stopped == [sqlite3.SQLITE_INTERRUPT] * (readers if stage == "reading" else 1)
    assert len(opened) == readers
    assert (list(result), result.coverage) == ([], "bounded")
    assert (result.scanned > 0) is (stage == "ranking")


@pytest.mark.parametrize("search", SEARCHES)
def test_an_interrupt_in_the_last_piece_is_not_a_full_scan(corpus, monkeypatch, search):
    read, count = VectorStore._read_piece, [0]

    def endless_at_the_end(numpy, conn, *args):
        count[0] += 1
        if count[0] == 2:
            conn.execute(ENDLESS).fetchone()
        return read(numpy, conn, *args)

    _pieces(monkeypatch, 1_600)  # Two models: 1,600 row numbers a piece are two pieces.
    monkeypatch.setattr(VectorStore, "_read_piece", staticmethod(endless_at_the_end))
    result = _search(corpus, search, np.eye(DIM)[0], deadline=time.monotonic() + 0.7)
    assert count[0] == 3  # The second piece was given up; the third read looks up the best of the first.
    assert result.coverage == "bounded" and len(result) == 10 and 0 < result.scanned < 1_500


@pytest.mark.parametrize("search", SEARCHES)
@pytest.mark.parametrize("readers", [1, 4])
def test_a_cut_scan_leaves_time_to_show_what_it_found(tmp_path, monkeypatch, search, readers):
    """Slow pieces fill the time, and the second scoring is slow too, as beside a busy thread."""
    store = _open(tmp_path / "lcm.db")
    with store._write_transaction():
        for number in range(1, 6_001):
            angle = 1 - number / 6_000
            _add(store.connection, number, np.eye(DIM)[0] * np.cos(angle) + np.eye(DIM)[1] * np.sin(angle))
    _pieces(monkeypatch, 50, readers)
    read = VectorStore._read_piece

    def slow(*args):
        time.sleep(0.1)
        return read(*args)

    monkeypatch.setattr(VectorStore, "_read_piece", staticmethod(slow))
    deadline = time.monotonic() + 3
    result = _search(store, search, np.eye(DIM)[0], 5, deadline=deadline)
    assert deadline - time.monotonic() > 0.1  # Time is left to look the hits up.
    assert result.coverage == "bounded" and 0 < result.scanned < 6_000
    assert [int(row[0].partition(":")[0]) for row in result] == [6_000, 5_999, 5_998, 5_997, 5_996]
    store.close()


# -- Piece size and number of readers ------------------------------------------


MB = 2**20


@pytest.mark.parametrize("total, piece, readers", [
    (0, 2 * MB, 1), (MB, 2 * MB, 1), (16 * MB, 2 * MB, 1), (17 * MB, 2 * MB, 2), (128 * MB, 2 * MB, 2),
    (129 * MB, 129 * MB // 64, 4), (307 * MB, 307 * MB // 64, 4), (1_080 * MB, 15 * MB, 4), (10_240 * MB, 15 * MB, 4),
])
def test_piece_size_and_readers_follow_the_total(total, piece, readers):
    for cpus in (0.5, 1, 2, 3.9, 16):
        assert vsm._reading_plan(total, cpus) == (piece, min(readers, max(1, int(cpus))))


@pytest.mark.parametrize("search", SEARCHES)
@pytest.mark.parametrize("options", [{}, {"conversation_ids": ["s1"]}], ids=["everything", "one chat"])
def test_a_search_uses_that_rule(tmp_path, monkeypatch, search, options):
    store = _open(tmp_path / "lcm.db")
    with store._write_transaction():
        for number in range(1, 201):
            _add(store.connection, number, np.eye(DIM)[0], session=f"s{number % 2}")
    asked = []
    monkeypatch.setattr(vsm, "effective_cpus", lambda: 3.5)
    monkeypatch.setattr(vsm, "_reading_plan", lambda *args: asked.append(args) or (20 * DIM * 4, 3))
    with _no_leftovers(monkeypatch) as opened:
        _search(store, search, np.eye(DIM)[0], **options)
    assert asked == [((100 if options else 200) * DIM * 4, 3.5)]
    assert len(opened) == 3
    store.close()


# -- What large pieces cannot read ---------------------------------------------


def _damage(vector):
    def write(store, _patch):
        for table, key in TABLES.values():
            store.connection.execute(f"UPDATE {table} SET vec = ? WHERE {key} IN ('7', '7:0')", (vector,))
    return write


def _too_big(_store, patch):
    connect = sqlite3.connect

    def small(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 3_000)
        return conn
    patch.setattr(sqlite3, "connect", small)


def _raising(name, error):
    def install(_store, patch):
        def fail(*_args, **_kwargs):
            raise error
        patch.setattr(*name, fail)
    return install


FAULTS = {
    "not a number": _damage(np.full(DIM, np.nan, dtype="<f4").tobytes()),
    "infinite": _damage(np.full(DIM, np.inf, dtype="<f4").tobytes()),
    "too short": _damage(b"1234"),
    "text": _damage("a" * DIM * 4),
    "value too big": _too_big,
    "no memory": _raising((VectorStore, "_read_piece"), MemoryError()),
    "damaged page": _raising((VectorStore, "_read_piece"), sqlite3.DatabaseError("database disk image is malformed")),
    "no thread": _raising((threading.Thread, "start"), RuntimeError("can't start new thread")),
}


@pytest.mark.parametrize("search", SEARCHES)
@pytest.mark.parametrize("fault", FAULTS)
def test_a_fault_gives_one_warning_and_the_row_by_row_answer(tmp_path, monkeypatch, caplog, search, fault):
    store = _open(tmp_path / "lcm.db")
    rng = np.random.default_rng(6)
    with store._write_transaction():
        for number in range(1, 301):
            _add(store.connection, number, _unit(rng))
    _pieces(monkeypatch, 50, 4)
    query = _unit(rng)
    with caplog.at_level(logging.WARNING, logger=vsm.logger.name), monkeypatch.context() as patch:
        FAULTS[fault](store, patch)
        for options in ({}, {"conversation_ids": ["s"]}):
            with _no_leftovers(patch):
                actual = _search(store, search, query, 20, **options)
            expected = _row_by_row(store, search, query, 20, **options)
            assert repr(list(actual)) == repr(list(expected)) and actual.coverage == expected.coverage
            assert len(actual) == 20
    warnings = [record.getMessage() for record in caplog.records if "large pieces" in record.getMessage()]
    assert len(warnings) == 1, warnings
    assert SAID.get(fault, "row 7 ") in warnings[0] and TABLES[search][0] in warnings[0]
    store.close()


SAID = {"value too big": "DataError", "no memory": "MemoryError()", "damaged page": "DatabaseError", "no thread": "new thread"}


def test_a_passing_fault_does_not_hide_a_damaged_vector(tmp_path, monkeypatch, caplog):
    store = _open(tmp_path / "lcm.db")
    with store._write_transaction():
        for number in range(1, 11):
            _add(store.connection, number, np.eye(DIM)[0])
    with monkeypatch.context() as patch:
        FAULTS["no memory"](store, patch)
        _search(store, "knn", np.eye(DIM)[0])
    FAULTS["too short"](store, monkeypatch)
    for _ in range(2):
        _search(store, "knn", np.eye(DIM)[0])
    memory, damaged = [text for text in caplog.messages if "large pieces" in text]
    assert "MemoryError()" in memory and "row 7 has a wrong length" in damaged
    store.close()


def test_no_reader_goes_on_when_another_cannot_start(tmp_path, monkeypatch):
    """The first of four reads one piece of twelve, not all of them for nothing."""
    store = _open(tmp_path / "lcm.db")
    with store._write_transaction():
        for number in range(1, 601):
            _add(store.connection, number, np.eye(DIM)[0])
    _pieces(monkeypatch, 50, 4)
    read, start, begun, failed, pieces = VectorStore._read_piece, threading.Thread.start, [], threading.Event(), []

    def slow(*args):
        pieces.append(args)
        failed.wait(5)
        time.sleep(0.05)
        return read(*args)

    def only_one(thread):
        begun.extend([thread] if thread.name.startswith("lcm-vector-read") else [])
        if begun and thread is not begun[0]:
            failed.set()
            raise RuntimeError("can't start new thread")
        start(thread)

    monkeypatch.setattr(VectorStore, "_read_piece", staticmethod(slow))
    monkeypatch.setattr(threading.Thread, "start", only_one)
    with _no_leftovers(monkeypatch):
        result = _search(store, "knn_chunks", np.eye(DIM)[0])
    assert (result.coverage, len(result), len(pieces)) == ("full", 10, 1)
    store.close()


def _forbid_pieces(monkeypatch):
    def fail(*_args, **_kwargs):
        raise AssertionError("must take the row-by-row path")
    monkeypatch.setattr(VectorStore, "_search_in_pieces", fail)
    monkeypatch.setattr(vsm, "_written_range_sql", fail)


@pytest.mark.parametrize("search", SEARCHES)
@pytest.mark.parametrize("case", ["int8", "compact copy", "half a compact copy", "in memory", "UTF-16", "open write", "bounded",
                                  "row limit", "time budget"])
def test_these_searches_keep_todays_path(tmp_path, monkeypatch, search, case):
    path = tmp_path / "lcm.db"
    if case == "UTF-16":
        with contextlib.closing(sqlite3.connect(path)) as conn:
            conn.execute("PRAGMA encoding = 'UTF-16le'")
            conn.execute("CREATE TABLE first(x)")
    if case == "in memory":
        monkeypatch.chdir(tmp_path)
        store = VectorStore(":memory:")
        store.connection.executescript("""
            CREATE TABLE messages(store_id INTEGER PRIMARY KEY, session_id TEXT, source TEXT, role TEXT, content TEXT,
                                  timestamp REAL, observed_at REAL);
            CREATE TABLE summary_nodes(node_id INTEGER PRIMARY KEY, session_id TEXT, depth INTEGER, summary TEXT,
                token_count INTEGER, source_ids TEXT, source_type TEXT, created_at REAL, earliest_at REAL, latest_at REAL);
        """)
        store.ensure_chunk_schema()
        store.register_profile("m", "p", DIM)
        store.register_profile("m", "p", DIM, task="chunk")
    else:
        store = _open(path)
    dtype = "int8" if case == "int8" else "float32"
    if dtype == "int8":
        store.register_profile("m", "p", DIM, dtype="int8")
        store.register_profile("m", "p", DIM, dtype="int8", task="chunk")
    with store._write_transaction():
        for number in range(1, 30):
            vector = np.eye(DIM)[number % 3]
            _add(store.connection, number, vector)
            if case == "int8":
                blob = vsm._encode_int8_vector(vector.tolist())
                for task, table, ident in (("summary", "lcm_embedding", str(number)), ("chunk", "lcm_chunk", f"{number}:0")):
                    identity = store._resolve_profile("m", "p") if task == "summary" else store._resolve_chunk_profile("m", provider="p")
                    key, columns = ("embedded_id", "?,'summary',?,'t',1,0") if task == "summary" else ("chunk_id", f"?,?,{number},0,0,4,1,'t',0")
                    store.connection.execute(f"INSERT INTO {table}_vectors VALUES(?,?,?)", (ident, identity["identity_hash"], blob))
                    store.connection.execute(f"INSERT INTO {table}_meta VALUES({columns})", (ident, identity["identity_hash"]))
            if case == "compact copy" or case == "half a compact copy" and number > 20:
                for table, ident, name in (("lcm_embedding_binary", str(number), "knn"), ("lcm_chunk_binary", f"{number}:0", "knn_chunks")):
                    store.connection.execute(f"INSERT INTO {table} VALUES(?,?,?)", (ident, _identity(name), vsm._pack_sign_bits(vector)))
    _forbid_pieces(monkeypatch)
    if case == "open write":
        store.connection.execute("BEGIN")
    for options in ({}, {"since": T0 + 1}):
        if case == "bounded":
            options["full_scan"] = False
        elif case == "row limit":
            options["scan_max_rows"] = 29
        elif case == "time budget":
            options["scan_budget_s"] = 60
        result = _search(store, search, np.eye(DIM)[1], 5, **options)
        assert result[0][1] == pytest.approx(1.0, abs=1e-5)
        assert result.coverage == ("full_approx" if case == "compact copy" else "full")
    store.close()


@pytest.mark.parametrize("search", SEARCHES)
def test_a_read_only_store_of_an_older_version(tmp_path, monkeypatch, caplog, search):
    """Without the columns, the tables and the index that came later: same answers, and no warning."""
    store, rng = _open(tmp_path / "lcm.db"), np.random.default_rng(9)
    with store._write_transaction():
        for number in range(1, 401):
            _add(store.connection, number, _unit(rng), session=f"s{number % 5}")
    store.connection.executescript("""
        DROP INDEX idx_msg_session_ts;
        ALTER TABLE messages DROP COLUMN observed_at;
        ALTER TABLE summary_nodes DROP COLUMN suppressed_at;
        DROP TABLE lcm_embedding_binary;
        DROP TABLE lcm_chunk_binary;
    """)
    _pieces(monkeypatch, 50, 2)
    with contextlib.closing(ReadOnlyVectorStore(tmp_path / "lcm.db", config=LCMConfig())) as reader, \
            caplog.at_level(logging.WARNING, logger=vsm.logger.name):
        query = _unit(rng)
        for options in ({}, {"since": T0 + 390}, {"until": T0 + 90}, {"conversation_ids": ["s3"]}):
            with _no_leftovers(monkeypatch):
                result = _search(reader, search, query, 20, **options)
            assert len(result) == (11 if options.get("since") else 20)
            _assert_same(result, reader, search, query, 20, **options)
    assert not [record for record in caplog.records if record.name == vsm.logger.name]
    store.close()


def test_an_empty_store_and_a_store_without_the_tables(tmp_path):
    store = _open(tmp_path / "lcm.db")
    for search in SEARCHES:  # nothing to search is no missing vector (#3430)
        assert _search(store, search, np.eye(DIM)[0]).coverage == "full"
    store.connection.execute("DROP TABLE lcm_chunk_meta")
    assert _search(store, "knn_chunks", np.eye(DIM)[0]).coverage == "none"
    store.close()
