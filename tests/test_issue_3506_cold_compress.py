"""Cold /compress follows Hermes' clone, bind, compress, commit and end order."""

from collections import Counter
import copy
import logging
import sqlite3

import pytest

from hermes_lcm import engine as engine_module, host_row_recovery, survival_fit, tokens, unended_catchup
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.stuck_window import command
from hermes_lcm.tokens import count_messages_tokens

SESSION, CONVERSATION, PLATFORM = "s1", "agent:main:telegram:1", "telegram"
SUMMARY = "Earlier turns.\nExpand for details about: turns"


def make_engine(home, **overrides):
    options = dict(
        database_path=str(home / "lcm.db"), fresh_tail_count=8, fresh_tail_max_tokens=0,
        leaf_chunk_tokens=1000, dynamic_leaf_chunk_max=1000, dynamic_leaf_chunk_enabled=False,
        threshold_full_sweep_enabled=False, incremental_max_depth=0, l3_truncate_tokens=50,
        fresh_tail_pressure_yield_enabled=False, embeddings_enabled=False, temporal_rollups_enabled=False,
        empty_lifecycle_gc_enabled=False,
    )
    return LCMEngine(config=LCMConfig(**(options | overrides)), hermes_home=str(home))


def stub_summary(monkeypatch):
    monkeypatch.setattr(survival_fit, "_host_estimate", lambda messages: None)
    monkeypatch.setattr(tokens, "count_tokens", lambda text: len(text) // 4 if text else 0)
    monkeypatch.setattr(engine_module, "summarize_with_escalation", lambda *a, **k: (SUMMARY, 1))


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("LCM_INGEST_LEDGER", "shadow")
    stub_summary(monkeypatch)
    engines = []

    def factory(*, clone=False, **options):
        engine = make_engine(tmp_path, **options)
        engines.append(engine)
        if clone:
            engine = engine.clone_for_agent()
            engines.append(engine)
        return engine

    yield factory
    for engine in reversed(engines):
        engine.shutdown()


def turns(count, tag, start):
    return [
        {"role": role, "content": f"{tag}-{i}-{role} " + pad * 300,
         "message_uid": f"{tag}-{i}-{role}", "timestamp": start + 2 * i + offset}
        for i in range(count) for offset, (role, pad) in enumerate((
            ("user", " one"), ("assistant", " two"),
        ))
    ]


def start(engine, session=SESSION, **kwargs):
    engine.on_session_start(session, conversation_id=CONVERSATION, platform=PLATFORM, **kwargs)


def force(engine, view):
    return engine.compress(view, current_tokens=count_messages_tokens(view), force=True)


def bind_cold(cold, session=SESSION, session_db=None):
    cold.update_model(model="test/model", context_length=128_000)
    cold.bind_session_state(session_db=session_db, session_id=session)


def seed(engine):
    initial = turns(12, "first", 1_700_000_000)
    later = turns(20, "later", 1_700_100_000)
    start(engine, context_length=128_000)
    view = engine.compress(initial, current_tokens=90_000, force=True)
    view = [
        {**row, "message_uid": row.get("message_uid") or f"head-{i}",
         "timestamp": row.get("timestamp") or 1_700_050_000 + i}
        for i, row in enumerate(view)
    ] + later
    engine.ingest(view)
    assert_summary(view)
    return view, initial + later


def assert_summary(view):
    assert view[0]["content"].startswith("[Recent Summary ")
    assert SUMMARY.splitlines()[0] in view[0]["content"]


def rows(engine, table, columns="*"):
    return engine._store.connection.execute(f"SELECT {columns} FROM {table} ORDER BY 1").fetchall()


def test_cold_compress_publishes_to_the_existing_conversation(make):
    live = make()
    view, _ = seed(live)
    # A same-process worker can still own the chat while the gateway makes its clone.
    assert engine_module._ACTIVE_ENGINES_BY_SESSION_ID[SESSION] is live
    frontier = live._store_complete_frontier()
    leaves = rows(live, "summary_nodes")
    cold = make(clone=True)
    bind_cold(cold)
    assert not cold._session_id

    result = force(cold, copy.deepcopy(view))
    assert_summary(result)
    assert len(result) < len(view)
    assert len(rows(cold, "summary_nodes")) > len(leaves)
    state = cold._lifecycle.get_by_session(SESSION)
    assert state.conversation_id == CONVERSATION
    assert state.current_frontier_store_id > frontier
    assert cold._lifecycle.row_count() == 1
    assert engine_module._ACTIVE_ENGINES_BY_SESSION_ID.get(SESSION) is live
    assert engine_module._ACTIVE_ENGINES_BY_CONVERSATION_ID.get(CONVERSATION) is live


@pytest.mark.parametrize("route", ["in-place", "rotated", "no-commit", "late-refusal"])
@pytest.mark.parametrize("identity", ["uid-and-time", "uid-only", "bare"])
def test_cold_compress_then_a_normal_turn(make, route, identity):
    live = make()
    view, originals = seed(live)
    live.shutdown()
    if identity != "uid-and-time":
        omit = {"timestamp", "message_uid"} if identity == "bare" else {"timestamp"}
        view = [{k: v for k, v in row.items() if k not in omit} for row in view]
    cold = make(clone=True)
    bind_cold(cold)
    result = force(cold, copy.deepcopy(view))

    session = SESSION
    if route in {"no-commit", "late-refusal"}:
        host_view = view
    else:
        if route == "rotated":
            session = "s2"
        host_view = result
        start(cold, session, boundary_reason="compression", old_session_id=SESSION)
    # A refused commit ends with the prepared output, but the host keeps the original.
    end_view = result if route == "late-refusal" else host_view
    cold.on_session_end(session, copy.deepcopy(end_view))
    registered = (engine_module._ACTIVE_ENGINES_BY_SESSION_ID.get(session),
                  engine_module._ACTIVE_ENGINES_BY_CONVERSATION_ID.get(CONVERSATION))
    ended = cold._lifecycle.get_by_conversation(CONVERSATION)

    resumed = make()
    bind_cold(resumed, session)
    start(resumed, session)
    new = turns(1, "new", 1_700_200_000)[:1]
    next_view = [*copy.deepcopy(host_view), *new]
    resumed.ingest(next_view)
    output = force(resumed, next_view)
    stored = Counter(row[0] for row in rows(resumed, "messages", "content"))
    expected = Counter(row["content"] for row in [*originals, *new])
    duplicates = sum(stored[content] - 1 for content in expected if stored[content])
    print(f"{route} {identity}: originals={len(expected)} stored={sum(stored.values())} "
          f"distinct={len(stored)} repeated originals={duplicates}")
    assert_summary(result)
    assert registered == (None, None)
    assert ended.current_session_id is None
    assert ended.last_finalized_session_id == session
    assert expected.keys() <= stored.keys()
    if identity == "uid-and-time":
        assert stored == expected
    else:
        # Base excess in this replay fixture, in addition to the 65 originals.
        max_extra = {"in-place": 120 if identity == "bare" else 60, "rotated": 60, "no-commit": 0, "late-refusal": 0}
        assert sum(stored.values()) - len(expected) <= max_extra[route]
    assert_summary(output)


@pytest.mark.parametrize(
    ("case", "reason"),
    [("unknown", "session has no stored messages"), ("empty", "session has no stored messages"),
     ("no-position", "session has no compaction position"),
     ("rotated", "another session holds the compaction position"), ("locked", "could not bind the session (OperationalError)"),
     ("auxiliary", "session is auxiliary")],
)
def test_refused_cold_bind_preserves_the_input_and_store(make, case, reason, monkeypatch, caplog):
    live = make()
    view, _ = seed(live)
    live.shutdown()
    cold = make(clone=True)
    session = SESSION
    if case == "unknown":
        session = "unknown"
    elif case == "empty":
        session = "empty"
        cold._lifecycle.bind_session(session, conversation_id="empty-chat")
    elif case == "no-position":
        cold._lifecycle._conn.execute("DELETE FROM lcm_lifecycle_state")
        cold._lifecycle._conn.commit()
    elif case == "rotated":
        cold._lifecycle.finalize_session(CONVERSATION, SESSION)
        cold._lifecycle.bind_session("s2", conversation_id=CONVERSATION)
    elif case == "locked":
        def locked(*args, **kwargs):
            raise sqlite3.OperationalError("database is locked")
        monkeypatch.setattr(cold._lifecycle, "bind_session", locked)
    else:
        monkeypatch.setattr(cold, "_thread_context_has_auxiliary_session", lambda sid: sid == session)
    tables = ("messages", "summary_nodes", "lcm_lifecycle_state", "metadata")
    before = [rows(cold, table) for table in tables]
    bind_cold(cold, session)
    with caplog.at_level(logging.INFO):
        assert force(cold, view) is view
    assert cold._last_compression_status == "noop"
    assert cold._last_compression_noop_reason == reason
    lines = [line for line in caplog.messages if line.startswith("LCM compaction stop:")]
    assert len(lines) == 1
    assert lines[0].startswith("LCM compaction stop: reason=noop leaves=0 ")
    assert lines[0].endswith(f'refused="{reason}"')
    assert [rows(cold, table) for table in tables] == before


def test_cold_compress_respects_the_stored_platform(make, monkeypatch):
    live = make()
    view, _ = seed(live)
    live.shutdown()
    cold = make(clone=True, ignore_session_patterns=["telegram:*"])
    bypassed = []
    monkeypatch.setattr(cold, "_compress_lcm_bypassed_session",
                        lambda messages, **kwargs: bypassed.append(cold._session_platform) or messages)
    before = rows(cold, "messages"), rows(cold, "summary_nodes")
    bind_cold(cold)
    force(cold, view)
    assert bypassed == [PLATFORM]
    assert before == (rows(cold, "messages"), rows(cold, "summary_nodes"))
    cold.on_session_end(SESSION, view)
    assert engine_module._ACTIVE_ENGINES_BY_SESSION_ID.get(SESSION) is None


def test_background_recovery_waits_for_a_normal_start(make, monkeypatch):
    live = make()
    view, _ = seed(live)
    live.shutdown()
    calls = []
    scheduled = []
    monkeypatch.setattr(host_row_recovery, "_SEEN", set())
    monkeypatch.setattr(unended_catchup, "_SEEN", {})
    monkeypatch.setattr(host_row_recovery._HOST_ROW_RECOVERY_SCHEDULER, "schedule",
                        lambda keys, callback: scheduled.append(keys[0].split(":")[0]) or True)
    for name in ("_enqueue_host_row_recovery", "_enqueue_unended_catchup"):
        original = getattr(LCMEngine, name)

        def record(self, session, kwargs, *, method=original, name=name):
            calls.append((self, name))
            return method(self, session, kwargs)

        monkeypatch.setattr(LCMEngine, name, record)

    cold = make(clone=True, host_row_recovery_enabled=True)
    bind_cold(cold, session_db=object())
    result = force(cold, view)
    start(cold, boundary_reason="compression", old_session_id=SESSION)
    cold.on_session_end(SESSION, result)
    assert not calls
    assert not scheduled

    live = make(host_row_recovery_enabled=True)
    bind_cold(live, session_db=object())
    assert not live._session_id
    start(live)
    assert calls == [(live, "_enqueue_host_row_recovery"), (live, "_enqueue_unended_catchup")]
    assert scheduled == ["host-row-recovery-db", "unended-catchup"]


@pytest.mark.parametrize("action", ["start", "end", "reset", "shutdown"])
def test_lifecycle_clears_the_remembered_session(make, action):
    engine = make()
    bind_cold(engine)
    remembered = engine._pending_host_session_id
    if action == "start":
        start(engine)
    elif action == "end":
        engine.on_session_end(SESSION, [])
    elif action == "reset":
        engine.on_session_reset()
    else:
        engine.shutdown()
    assert remembered == SESSION
    assert not engine._pending_host_session_id


def test_unaffected_compress_paths_and_cold_repair_answer(make):
    live = make()
    view, _ = seed(live)
    never_bound = make()
    unchanged_route = force(never_bound, copy.deepcopy(view))
    assert not never_bound._session_id
    assert never_bound._last_compression_status == "sanitized"
    assert not unchanged_route[0]["content"].startswith("[Recent Summary ")
    bind_cold(live, "unused")
    assert live._session_id == SESSION
    assert_summary(force(live, view))
    assert command(live).startswith("Nothing to reset.")
    assert command(never_bound) == "No session is loaded for this chat. Send one message, then run this again."
