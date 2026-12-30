"""#4025: an emergency cut leaves a stored prefix that a background leaf can cover (I2, I14)."""

import json
import sqlite3
import subprocess
import sys
import threading
import time
from copy import deepcopy

import pytest

from hermes_lcm import leaf_prep
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LeafPrepUnavailable
from hermes_lcm.rollup_store import RollupStore
from hermes_lcm.survival_fit import survival_fit_notice
from tests import test_787_slice1_background_leaf_prep as prep_cases
from tests.test_787_slice1_background_leaf_prep import (
    _engine,
    _frontier,
    _leaf_sources,
    _turn_end,
    _view,
)
from tests.invariants import test_prepared_piece_ends as end_cases
from tests.test_issue_581_582_store_complete_survival import _conflicted, _rows


_isolated, provider = prep_cases._isolated, prep_cases.provider
prepare = end_cases.prepare


def _emergency_fit(engine, history):
    engine.ingest(history)
    publish = engine._lifecycle.stage_compaction_publication
    _conflicted(engine)
    try:
        return engine.compress(history, current_tokens=engine._survival_measure(history))
    finally:
        engine._lifecycle.stage_compaction_publication = publish


def _cut(engine, system=True):
    history = _view(72)[0 if system else 1:]
    fitted = _emergency_fit(engine, history)
    assert fitted and fitted[-2:] == history[-2:] and len(fitted) < len(history)
    hidden = [row["store_id"] for row in _rows(engine) if row["role"] != "system"
              and row["content"] not in {m["content"] for m in fitted}]
    assert hidden and not _leaf_sources(engine)
    return history, fitted, hidden


@pytest.mark.parametrize("system", [False, True])
def test_hidden_prefix_publishes_off_turn_and_replays_once_after_restart(tmp_path, provider, system):
    engine = _engine(tmp_path)
    try:
        _, fitted, hidden = _cut(engine, system)
        original = deepcopy(fitted)
        before = _rows(engine)
        provider.calls.clear()
        _turn_end(engine, fitted, tokens_now=49000)
        assert [x for leaf in _leaf_sources(engine) for x in leaf] == hidden
        assert _frontier(engine) == engine._last_compacted_store_id == hidden[-1]
        assert provider.calls and set(provider.calls) == {"lcm-leaf-prep"}
        assert fitted == original and _rows(engine) == before
        # The notice follows the shown nodes. A publication alone has yet to put them on screen.
        if system:
            assert survival_fit_notice(engine, fitted, set()) in fitted[0]["content"]
        assert all(engine._dag.connection.execute(
            "SELECT 1 FROM summary_node_provenance WHERE node_id = ?", (node.node_id,)
        ).fetchone() for node in engine._dag.get_session_nodes("S"))
    finally:
        engine.shutdown()
    cold = _engine(tmp_path)
    try:
        cold.ingest(original)
        assert _rows(cold) == before
        assert _frontier(cold) == hidden[-1]
        assembled = cold._assemble_context(original[0] if system else None, original[int(system):])
        shown = {n.node_id for n in cold._dag.get_session_nodes("S")}
        assert shown and all(f"node {node})" in str(assembled) for node in shown)
        assert not survival_fit_notice(cold, original, shown)
        assert original[-1]["content"] in str(assembled) and original[-2]["content"] in str(assembled)
    finally:
        cold.shutdown()


@pytest.mark.parametrize("reason", ["visible", "unknown", "changed", "split", "turn", "compress", "new", "claimed"])
def test_worker_leaves_uncertain_prefix_alone(tmp_path, provider, reason):
    engine = _engine(tmp_path)
    prep = leaf_prep._LEAF_PREP
    release, started = threading.Event(), threading.Event()

    def hold():
        started.set()
        assert release.wait(10)

    try:
        history, fitted, hidden = _cut(engine)
        if reason in ("visible", "unknown"):
            restored = history if reason == "visible" else [*fitted, {"role": "user", "content": "unknown form"}]
            engine.last_prompt_tokens = 49000
            engine._prepare_leaves_after_turn(restored)
            assert prep.wait_idle(10) and not _leaf_sources(engine)
            return
        if reason == "split":
            # A result arriving later must not let the call publish by itself.
            call = dict(id="late", type="function", function=dict(name="f", arguments="{}"))
            engine._store.connection.execute("UPDATE messages SET tool_calls = ? WHERE store_id = ?",
                                             (json.dumps([call]), hidden[1]))
            engine._store.connection.commit()
        provider.hook = hold
        engine.last_prompt_tokens = 49000
        engine._prepare_leaves_after_turn(fitted)
        assert started.wait(10)
        if reason == "changed":
            engine._store.connection.execute("UPDATE messages SET content='edited' WHERE store_id=?", (hidden[0],))
            engine._store.connection.commit()
        if reason == "new":
            engine.on_session_end("S", fitted)
            engine.on_session_reset()
            engine.bind_session_state(session_id="N")
            engine.ingest(_view(2))
        if reason == "claimed":
            engine._dag.add_node(SummaryNode(session_id="S", source_ids=hidden[:2], summary="competitor"))
        if reason == "turn":
            prep.mark_turn("S", active=True)
        with leaf_prep.compress_in_flight(engine._config if reason == "compress" else None):
            release.set()
            assert prep.wait_idle(10)
            assert _leaf_sources(engine) == ([hidden[:2]] if reason == "claimed" else [])
            assert not engine._dag.get_session_nodes("N")
    finally:
        release.set()
        engine.shutdown()
        prep.mark_turn("S")


def test_two_chats_do_not_share_cut_or_frontier(tmp_path, provider):
    engines = [_engine(tmp_path / chat) for chat in ("one", "two")]
    prep = leaf_prep._LEAF_PREP
    try:
        views = [_cut(e, bool(i)) for i, e in enumerate(engines)]
        prep.mark_turn("other", active=True)
        for e, (_, fitted, _) in zip(engines, views):
            e.last_prompt_tokens = 49000
            e._prepare_leaves_after_turn(fitted)
        prep.mark_turn("other")
        assert prep.wait_idle(10)
        for e, (_, _, hidden) in zip(engines, views):
            assert [x for leaf in _leaf_sources(e) for x in leaf] == hidden
    finally:
        prep.mark_turn("other")
        for e in engines:
            e.shutdown()


def test_new_after_publication_preserves_rows_and_respects_reset_retention(tmp_path, provider):
    engine = _engine(tmp_path)
    try:
        _, fitted, hidden = _cut(engine, system=False)
        _turn_end(engine, fitted, tokens_now=49000)
        assert _frontier(engine) == hidden[-1]
        assert [x for leaf in _leaf_sources(engine) for x in leaf] == hidden
        stored = _rows(engine)
        engine.on_session_end("S", fitted)
        engine.on_session_reset()
        engine.bind_session_state(session_id="N")
        new = _view(3)[1:]
        engine.ingest(new)
        assert engine._session_id == "N"
        assert not engine._dag.get_session_nodes("N")
        assert [r["content"] for r in _rows(engine)] == [m["content"] for m in new]
        assert engine._store.get_session_messages("S", limit=100_000) == stored
        assert not _leaf_sources(engine)  # /new keeps depth two and above by default
    finally:
        engine.shutdown()


def _prepare(engine, view, tokens=49000):
    engine.last_prompt_tokens = tokens
    engine._prepare_leaves_after_turn(view)
    assert leaf_prep._LEAF_PREP.wait_idle(10)


def _hidden(engine, history, count):
    engine.ingest(history)
    ids = [row["store_id"] for row in _rows(engine)]
    assert len(ids) == len(history)
    # Pin the cut between specific rows, with the same empty copy proof a plain compaction leaves.
    engine._store_complete_copy_exclusion_proofs = {}
    engine._prep_cut = engine._emission_binding(), ids[count - 1]
    return ids[:count], history[count:]


@pytest.mark.parametrize("next_role", ["user", "assistant"])
def test_three_turns_pay_only_for_the_complete_prefix(tmp_path, provider, next_role):
    engine = _engine(tmp_path, leaf_chunk_tokens=6000 if next_role == "user" else 2000)
    try:
        history = _view(12)[1:]
        if next_role == "user":
            history.insert(3, {"role": "user", "content": "Another question"})
        hidden, view = _hidden(engine, history, 3)
        for turn in range(3):
            view = [*view, {"role": "user", "content": f"more {turn}"}, {"role": "assistant", "content": f"ok {turn}"}]
            engine.ingest(history[:3] + view)
            _prepare(engine, view)
        assert len(provider.calls) == 1
        assert _leaf_sources(engine) == [hidden[:2]]
    finally:
        engine.shutdown()


@pytest.mark.parametrize(("cut", "pieces"), [
    (3, [(0, 2)]),  # inside the long question's turn: only the turn before it
    (4, [(0, 4)]),  # right behind it: one longer piece
    (6, [(0, 4), (4, 6)]),  # further back: the longer piece, then the short rest
])
def test_a_longer_piece_never_crosses_the_cut(prepare, cut, pieces):
    engine = prepare("cut")
    rows = [end_cases._long("user", 1_000, "one"), end_cases._long("assistant", 150, "first"),
            end_cases._long("user", 19_500, "two"), end_cases._long("assistant", 150, "second")]
    hidden, view = _hidden(engine, end_cases._number([*rows, *end_cases._turns(40)]), cut)
    _prepare(engine, view, tokens=end_cases.NOW)
    assert _leaf_sources(engine) == [hidden[start:end] for start, end in pieces]


def test_joined_question_keeps_both_sender_sources(tmp_path, provider):
    engine = _engine(tmp_path, summary_input_stamps=True, summary_prompt_version=5)
    try:
        history = _view(12)[1:]
        history.insert(1, {"role": "user", "content": history[0]["content"] + "\n\nOne more detail"})
        hidden, view = _hidden(engine, history, 3)
        with engine._store.connection as conn:
            conn.execute("UPDATE messages SET sender_source='gateway_principal', sender_id='local:synthetic' "
                         "WHERE store_id=?", (hidden[0],))
        _prepare(engine, view)
        assert _leaf_sources(engine) == [hidden]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("backfill", [False, True])
def test_binding_change_keeps_the_piece_until_its_stamp_changes(tmp_path, provider, monkeypatch, backfill):
    engine = _engine(tmp_path, summary_input_stamps=True, summary_prompt_version=5)
    try:
        history = _view(12)[1:]
        del history[0]["timestamp"]
        hidden, view = _hidden(engine, history, 2)
        validate = engine._prepared_leaf_revalidation

        def move_cut(leaf):
            # Same rows, but a new cut while verify is running.
            engine._prep_cut = (*engine._prep_cut,)
            return validate(leaf)

        with monkeypatch.context() as patch:
            patch.setattr(engine, "_prepared_leaf_revalidation", move_cut)
            _prepare(engine, view, tokens=36000)
        assert not _leaf_sources(engine) and len(provider.calls) == 1
        assert leaf_prep.ready_chain(engine._store.db_path, "conv", 0)
        if backfill:
            assert engine._store.backfill_observed_at(hidden[0], 1795500000)
        _prepare(engine, view, tokens=36000)
        if backfill:
            assert not _leaf_sources(engine)
        _prepare(engine, view, tokens=36000)
        assert _leaf_sources(engine) == [hidden]
        assert len(provider.calls) == 1 + backfill
    finally:
        engine.shutdown()


def test_one_job_resumes_after_each_published_piece(tmp_path, provider, monkeypatch):
    engine = _engine(tmp_path)
    prep = leaf_prep._LEAF_PREP
    promoted = prep.promoted

    def interrupt(*args):
        promoted(*args)
        prep._job.interrupted = True  # the dispatcher resumes the same job with a shorter chain

    monkeypatch.setattr(prep, "promoted", interrupt)
    try:
        hidden, view = _hidden(engine, _view(24)[1:], 20)
        _prepare(engine, view, tokens=36000)
        pieces = _leaf_sources(engine)
        assert len(pieces) >= 4
        assert [i for piece in pieces for i in piece] == hidden
        assert len(provider.calls) == len(pieces)
    finally:
        engine.shutdown()


def test_only_asked_calls_count_toward_two_tries(tmp_path, provider, monkeypatch):
    engine = _engine(tmp_path)
    prep = leaf_prep._LEAF_PREP
    record = leaf_prep._PrepCall.try_record_call
    attempts = []

    def interrupt(call):
        attempts.append(call)
        if len(attempts) <= 2:
            with monkeypatch.context() as patch:
                patch.setattr(prep, "_foreground_active", lambda: True)
                return record(call)
        return record(call)

    def fail():
        prep._job.interrupted = len(provider.calls) < 3
        raise LeafPrepUnavailable("interrupted call")

    monkeypatch.setattr(leaf_prep._PrepCall, "try_record_call", interrupt)
    provider.hook = fail
    try:
        # The system anchor makes the first store ID different from the leaf number in the log.
        _, view = _hidden(engine, _view(12), 3)
        _prepare(engine, view, tokens=36000)
        assert len(provider.calls) == 2 and not _leaf_sources(engine)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("action", ["new", "unload"])
def test_rollup_writer_after_commit_leaves_engine_free(tmp_path, provider, monkeypatch, action):
    scheduled = []
    monkeypatch.setattr(prep_cases.LCMEngine, "_schedule_rollup_maintenance", lambda e, scope: scheduled.append(scope))
    engine = _engine(tmp_path, temporal_rollups_enabled=True, new_session_retain_depth=-1)
    path = engine._store.db_path
    writer = sqlite3.connect(path, check_same_thread=False)
    locked = threading.Event()
    prep = leaf_prep._LEAF_PREP
    promoted = prep.promoted

    def take_writer(*args):
        writer.execute("BEGIN IMMEDIATE")
        locked.set()
        promoted(*args)

    try:
        _, view = _hidden(engine, _view(12)[1:], 2)
        scheduled.clear()
        monkeypatch.setattr(prep, "promoted", take_writer)
        engine.last_prompt_tokens = 36000
        engine._prepare_leaves_after_turn(view)
        assert locked.wait(3)
        assert engine._run_stably(lambda e: e.note_turn_started(), timeout=0.25).used
        assert engine._run_stably(lambda e: e.note_turn_complete(), timeout=0.25).used
        assert prep.wait_idle(1) and scheduled == ["S"]
        if action == "new":
            reset = engine._lifecycle.record_reset

            def write_reset(conversation):
                writer.rollback()  # /new has the engine lock now and needs its own SQLite write
                return reset(conversation)

            monkeypatch.setattr(engine._lifecycle, "record_reset", write_reset)
            engine.on_session_reset()
            engine.on_session_start("N", platform="telegram", conversation_id="next", context_length=prep_cases.WINDOW)
            assert engine._session_id == "N"
        else:
            deadline = time.monotonic() + 0.5
            engine._begin_plugin_unload(deadline=deadline)
            assert engine._unload_release_connections(deadline=deadline)
    finally:
        writer.close()
        engine.shutdown()
    # Even losing the scheduled pass leaves the original chat's event for the next opener.
    store = RollupStore(path)
    try:
        assert store.drain_invalidations() == 1
        assert store.connection.execute(
            "SELECT status FROM lcm_rollups WHERE scope='S' AND period_kind='day'"
        ).fetchone()[0] == "stale"
    finally:
        store.close()


def test_busy_writer_yields_to_turn_and_reuses_leaf(tmp_path, provider, caplog):
    engine = _engine(tmp_path)
    try:
        hidden, view = _hidden(engine, _view(12)[1:], 2)
        conn = engine._dag.connection
        timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        attempt = threading.Event()
        conn.set_trace_callback(lambda sql: attempt.set() if sql == "BEGIN IMMEDIATE" else None)
        writer = ("import sqlite3, sys, time; db = sqlite3.connect(sys.argv[1]); "
                  "db.execute('BEGIN IMMEDIATE'); print('locked', flush=True); time.sleep(10)")
        with subprocess.Popen([sys.executable, "-c", writer, str(engine._store.db_path)],
                              stdout=subprocess.PIPE, text=True) as process:
            assert process.stdout.readline().strip() == "locked"
            caplog.clear()
            engine.last_prompt_tokens = 49000
            engine._prepare_leaves_after_turn(view)
            assert attempt.wait(3)
            start = time.monotonic()
            engine._run_stably(lambda e: e.note_turn_started())
            engine._run_stably(lambda e: e.note_turn_complete(), timeout=None)
            elapsed = time.monotonic() - start
            print(f"turn waited {elapsed:.6f}s")
            assert elapsed < 0.05
            assert leaf_prep._LEAF_PREP.wait_idle(1) and not _leaf_sources(engine)
            assert not [r.message for r in caplog.records
                        if r.levelno >= 30 and r.name.endswith(("leaf_prep", "sqlite_util"))]
            assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == timeout
            assert process.wait(timeout=12) == 0
        conn.set_trace_callback(None)
        paid = leaf_prep.ready_chain(engine._store.db_path, "conv", 0)[0]
        assert list(paid.covered_store_ids) == hidden
        provider.calls.clear()
        _prepare(engine, view, tokens=36000)
        assert _leaf_sources(engine) == [hidden] and not provider.calls
    finally:
        engine.shutdown()


@pytest.mark.parametrize("published", [False, True])
def test_second_cut_covers_each_hidden_row_once(tmp_path, provider, published):
    engine = _engine(tmp_path)
    try:
        _, view, first = _cut(engine, system=False)
        if published:
            _prepare(engine, view, tokens=36000)
            assert _frontier(engine) == first[-1]
            assert _leaf_sources(engine)
        history = [*view, *_view(110)[145:]]
        fitted = _emergency_fit(engine, history)
        assert fitted and fitted[-2:] == history[-2:]
        end = engine._prep_cut[1]
        assert end > first[-1], (len(history), len(fitted), engine._last_survival_fit)
        if published:
            assert "node " in str(engine._assemble_context(None, fitted))
        before = _rows(engine)
        _prepare(engine, fitted)
        assert _frontier(engine) == end
        covered = [i for ids in _leaf_sources(engine) for i in ids]
        assert sorted(covered) == [r["store_id"] for r in before if r["store_id"] <= end]
        assert _rows(engine) == before
    finally:
        engine.shutdown()


def test_projected_cut_does_not_authorize_publication(tmp_path, provider):
    engine = _engine(tmp_path)
    try:
        history = _view(12)[1:]
        history[-2]["content"] = "Newest question " + "word " * 70000
        fitted = _emergency_fit(engine, history)
        assert fitted and fitted[-1] == history[-1] and "LCM survival fit" in str(fitted[-2])
        assert not getattr(engine, "_prep_cut", None)
        _turn_end(engine, fitted, tokens_now=49000)
        assert not _leaf_sources(engine)
        assert [r["content"] for r in _rows(engine)] == [m["content"] for m in history]
    finally:
        engine.shutdown()


def test_a_backlog_the_worker_cannot_read_is_not_hydrated_on_the_turn(tmp_path, provider, monkeypatch):
    engine = _engine(tmp_path)
    try:
        _, view = _hidden(engine, _view(12)[1:], 2)
        with engine._store.connection as conn:
            conn.executemany("INSERT INTO messages(session_id,conversation_id,role,content,timestamp) "
                             "VALUES ('S','conv','user','extra',?)", ((n,) for n in range(2000)))
        fetched, read = [], engine._store.get_session_messages_after

        def watch(*args, **kwargs):
            rows = read(*args, **kwargs)
            if threading.current_thread() is threading.main_thread():
                fetched.extend(rows)
            return rows

        monkeypatch.setattr(engine._store, "get_session_messages_after", watch)
        _prepare(engine, view)
        assert len(fetched) == 0 and not provider.calls
    finally:
        engine.shutdown()


def test_a_late_result_allows_the_next_cut_to_publish_the_complete_group(tmp_path, provider):
    engine = _engine(tmp_path, leaf_chunk_tokens=16000)
    try:
        history = _view(12)[1:]
        history[1]["tool_calls"] = [dict(id="late", type="function", function=dict(name="f", arguments="{}"))]
        hidden, view = _hidden(engine, history, 2)
        _prepare(engine, view)
        assert not _leaf_sources(engine)
        assert leaf_prep.ready_chain(engine._store.db_path, 'conv', 0)[0].covered_end == hidden[-1]
        more = [{"role": "tool", "content": "found", "tool_call_id": "late"}, *_view(18)[25:]]
        engine.ingest(history + more)
        rows = _rows(engine)
        result = next(row["store_id"] for row in rows if row["role"] == "tool")
        engine._prep_cut = engine._emission_binding(), result
        _prepare(engine, more[1:])
        assert _frontier(engine) == result and hidden[1] in _leaf_sources(engine)[0]
        assert _rows(engine) == rows
    finally:
        engine.shutdown()


@pytest.mark.parametrize("cached", [False, True])
def test_published_rows_do_not_pay_for_preparing_the_visible_prefix(tmp_path, provider, cached):
    engine = _engine(tmp_path)
    try:
        history = _view(45)[1:]
        if cached:
            _turn_end(engine, history, tokens_now=49000)
        hidden, view = _hidden(engine, history, 42)
        before = _rows(engine)
        _prepare(engine, view)
        assert _frontier(engine) == hidden[-1] and _rows(engine) == before
        assert leaf_prep.ready_chain(engine._store.db_path, "conv", hidden[-1])
    finally:
        engine.shutdown()
