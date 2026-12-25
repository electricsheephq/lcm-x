"""#2854: a compaction pass asked after every leaf which stored rows a summary already covers, and each question unpacked
every summary of the whole store (6 of 12 seconds in a store of 650,000 rows). The pass now unpacks them once and then
only newer ones. The answer must stay the one the store gives at that moment, above all after a deletion: a row whose
summary is gone is summarized again, never stepped over."""

import json
import sqlite3

import pytest

import hermes_lcm.engine as lcm_engine
from hermes_lcm import store_complete
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine
from tests.test_issue_1162_retained_escape import _engine, _frontier, _rows, _turn

ASKED = range(0, 400)


def _today(engine, ids):
    """The statement the pass asked before this change."""
    return {int(row[0]) for row in engine._store.connection.execute(
        "SELECT DISTINCT source.value FROM summary_nodes AS node, json_each(node.source_ids) AS source "
        "WHERE node.source_type = 'messages' AND source.value IN (SELECT value FROM json_each(?))",
        (json.dumps(sorted(ids)),))}


def _node(engine, ids, session="other", kind="messages"):
    return engine._dag.add_node(SummaryNode(session_id=session, summary="s", source_ids=list(ids), source_type=kind))


def _raw(engine, statement, *args):
    """Another process: a connection of its own."""
    with sqlite3.connect(engine._store.db_path) as conn:
        conn.execute(statement, args)
    conn.close()


def _delete_here(engine, node):
    engine._dag.delete_session_nodes("other")


def _delete_elsewhere(engine, node):
    _raw(engine, "DELETE FROM summary_nodes WHERE node_id = ?", node)


def _delete_and_write_elsewhere(engine, node):
    """The number of summaries is the same again."""
    _raw(engine, "DELETE FROM summary_nodes WHERE node_id = ?", node)
    _raw(engine, "INSERT INTO summary_nodes (session_id, depth, summary, token_count, source_token_count, source_ids, "
                 "source_type, created_at) VALUES ('third', 0, 's', 1, 1, '[399]', 'messages', 1.0)")


DELETIONS = [_delete_here, _delete_elsewhere, _delete_and_write_elsewhere]


@pytest.fixture
def engine(tmp_path):
    """As inside one pass."""
    engine, scope = _engine(tmp_path, True), store_complete._COVERED_ROWS.set({})
    yield engine
    store_complete._COVERED_ROWS.reset(scope)
    engine.shutdown()


@pytest.mark.parametrize("delete", DELETIONS)
def test_a_deleted_summary_covers_nothing_at_the_next_question(engine, delete):
    kept, gone = _node(engine, [3, 4, 5]), _node(engine, [7, 8])
    _raw(engine, "UPDATE summary_nodes SET session_id = 'kept' WHERE node_id = ?", kept)
    assert engine._store_complete_node_covered(ASKED) == {3, 4, 5, 7, 8}
    delete(engine, gone)
    answer = engine._store_complete_node_covered(ASKED)
    assert answer == _today(engine, ASKED) and answer & {3, 4, 5, 7, 8} == {3, 4, 5}


def test_a_new_summary_covers_at_the_next_question(engine):
    assert engine._store_complete_node_covered(ASKED) == set()
    _node(engine, [3, 4])
    assert engine._store_complete_node_covered(ASKED) == {3, 4}
    _node(engine, [1, 2], kind="nodes")  # a merged summary lists summaries, not rows
    assert engine._store_complete_node_covered(ASKED) == {3, 4}
    _raw(engine, "INSERT INTO summary_nodes (session_id, depth, summary, token_count, source_token_count, source_ids, "
                 "source_type, created_at) VALUES ('third', 0, 's', 1, 1, '[9]', 'messages', 1.0)")
    assert engine._store_complete_node_covered(ASKED) == {3, 4, 9} == _today(engine, ASKED)


def test_an_uncommitted_summary_leaves_no_trace(engine):
    _node(engine, [3])
    conn = engine._store.connection
    insert = ("INSERT INTO summary_nodes (session_id, depth, summary, token_count, source_token_count, source_ids, "
              "source_type, created_at) VALUES ('third', 0, 's', 1, 1, '[{}]', 'messages', 1.0)")
    conn.execute("BEGIN IMMEDIATE")
    conn.execute(insert.format(5))
    assert engine._store_complete_node_covered(ASKED) == {3, 5}
    conn.rollback()
    _raw(engine, insert.format(6))  # gets the number of the one rolled back
    assert engine._store_complete_node_covered(ASKED) == {3, 6} == _today(engine, ASKED)


@pytest.mark.parametrize("source_ids", ["[4, 5,]", "[4.0, 5]", '["4", 5]', '{"a": 4}', "[-2, 4]", "[4, 99999999999]"])
def test_unusual_source_ids_are_asked_in_the_store(engine, source_ids):
    _raw(engine, "INSERT INTO summary_nodes (session_id, depth, summary, token_count, source_token_count, source_ids, "
                 "source_type, created_at) VALUES ('third', 0, 's', 1, 1, ?, 'messages', 1.0)", source_ids)
    try:
        expected = _today(engine, ASKED)
    except sqlite3.OperationalError:  # an SQLite before JSON5
        with pytest.raises(sqlite3.OperationalError):
            engine._store_complete_node_covered(ASKED)
    else:
        assert engine._store_complete_node_covered(ASKED) == expected


def test_a_list_read_halfway_leaves_no_trace(engine):
    _node(engine, [3])
    assert engine._store_complete_node_covered(ASKED) == {3}
    odd = _node(engine, [5, 4.0])
    assert engine._store_complete_node_covered(ASKED) == {3, 4, 5}
    _delete_elsewhere(engine, odd)
    assert engine._store_complete_node_covered(ASKED) == {3}


def test_a_summary_number_below_one_is_asked_in_the_store(engine):
    _raw(engine, "INSERT INTO summary_nodes (node_id, session_id, depth, summary, token_count, source_token_count, "
                 "source_ids, source_type, created_at) VALUES (-5, 'third', 0, 's', 1, 1, '[4]', 'messages', 1.0)")
    assert engine._store_complete_node_covered(ASKED) == {4}


def test_a_failed_look_is_an_error_and_not_an_empty_answer(engine):
    _node(engine, [3])
    engine._store_complete_node_covered(ASKED)
    _raw(engine, "ALTER TABLE summary_nodes RENAME TO away")
    with pytest.raises(sqlite3.OperationalError):
        engine._store_complete_node_covered(ASKED)


def _play(engine, monkeypatch, during=None, pieces=()):
    """24 turns; the host no longer shows turns 6 to 11, whose rows a summary of another session covers. One pass with
    several leaves; ``during`` runs while the model writes the first one."""
    view = [message for n in range(24) for message in _turn(f"t{n}", 100.0 + n)]
    engine.ingest(view)
    ids = [int(row["store_id"]) for row in _rows(engine)]
    hidden = ids[12:24]
    node = _node(engine, hidden)
    view = view[:12] + view[24:]
    engine._ingest_cursor = len(view)
    calls = []

    def summarize(**kwargs):
        calls.append(kwargs["text"])
        if len(calls) == 1 and during is not None:
            during(engine, node)
        return "Earlier turns.\nExpand for details about: turns", 1

    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", summarize)
    out = engine.compress(view, current_tokens=10_000)
    nodes = [(n.depth, n.source_type, n.source_ids) for n in engine._dag.get_session_nodes("S")]
    return hidden, len(calls), nodes, _frontier(engine), out


@pytest.mark.parametrize("delete", [None, *DELETIONS])
def test_a_pass_summarizes_the_rows_of_a_summary_deleted_meanwhile(tmp_path, monkeypatch, delete):
    results = []
    for name in ("before", "now"):
        (tmp_path / name).mkdir()
        engine = _engine(tmp_path / name, True)
        statements = []
        with monkeypatch.context() as patch:
            if name == "before":
                patch.setattr(LCMEngine, "_store_complete_node_covered", lambda self, ids: _today(self, ids) if ids else set())
            else:
                engine._store.connection.set_trace_callback(statements.append)
            results.append(_play(engine, patch, delete))
        assert store_complete._COVERED_ROWS.get() is None  # nothing stays in memory after the pass
        engine.shutdown()
    assert results[0] == results[1]
    hidden, calls, nodes, frontier, _ = results[1]
    covered = {sid for depth, kind, ids in nodes if kind == "messages" for sid in ids}
    assert calls > 3 and frontier > hidden[-1]
    assert covered & set(hidden) == (set(hidden) if delete else set())
    assert not [s for s in statements if s.startswith("SELECT DISTINCT source.value")]


def test_a_pass_unpacks_each_summary_once(engine, monkeypatch):
    for n in range(50):
        _node(engine, [10_000 + n])
    _node(engine, [1, 2], kind="nodes")
    unpacked = []

    class Json:
        dumps = staticmethod(json.dumps)

        @staticmethod
        def loads(text, *args, **kwargs):
            unpacked.append(text)
            return json.loads(text, *args, **kwargs)

    monkeypatch.setattr(store_complete, "json", Json)
    _, calls, _, _, _ = _play(engine, monkeypatch)
    old = [text for text in unpacked if text.startswith("[100")]
    assert calls > 3 and len(old) == 50
