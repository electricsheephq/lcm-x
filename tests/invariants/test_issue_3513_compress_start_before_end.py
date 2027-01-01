"""I1: the gateway's /compress announces the compacted list before it ends the loaded agent's session (#3513)."""

from collections import Counter
from contextlib import closing
import copy
import sqlite3
import time

import pytest

from hermes_lcm import db_bootstrap, engine as engine_module
from tests.test_issue_3506_cold_compress import (  # noqa: F401
    SESSION, assert_summary, force, make, rows, start, turns,
)


def held_by_the_agent(view):
    """A loaded agent's own list: of its replies only the newest carries a time."""
    return [{k: v for k, v in row.items() if k != "timestamp" or row["role"] != "assistant" or i == len(view) - 1}
            for i, row in enumerate(view)]


def committed(view, tag):
    """The compacted list as Hermes stores it: every row has an id and a time."""
    return [{**row, "message_uid": row.get("message_uid") or f"{tag}-{i}",
             "timestamp": row.get("timestamp") or 1_700_050_000 + i} for i, row in enumerate(view)]


def chat(engine, view, new, typed=""):
    """Hermes passes the whole list after every turn. It trims a question only in the lists after that turn."""
    for end in range(2, len(new) + 1, 2):
        question = {**new[end - 2], "content": new[end - 2]["content"] + (typed if end == 4 else "")}
        engine.ingest(copy.deepcopy(held_by_the_agent([*view, *new[:end - 2], question, new[end - 1]])))
    return [*view, *new]


def trimmed_turns(count, tag, at):
    return [{**row, "content": row["content"].strip()} for row in turns(count, tag, at)]


def compress(engine, view, session, target, order, *, end_view=None):
    """One committed /compress with a loaded agent: the calls in the order of the gateway or of an automatic pass."""
    result = force(engine, copy.deepcopy(view))
    assert_summary(result)

    def end():
        engine.on_session_end(session, copy.deepcopy(held_by_the_agent(end_view or view)))

    if order == "automatic":
        end()
    start(engine, target, boundary_reason="compression", old_session_id=session)
    if order == "gateway":
        end()
    return committed(result, target)


def stored(engine):
    return Counter(row[0].strip() for row in rows(engine, "messages", "content"))


@pytest.mark.parametrize("typed", ["", " ", "\n"], ids=["plain", "space", "newline"])
@pytest.mark.parametrize("order", ["gateway", "automatic"])
@pytest.mark.parametrize("rotated", [False, True], ids=["in-place", "rotated"])
def test_each_message_is_stored_once(make, caplog, rotated, order, typed):  # noqa: F811
    """One question that was typed with a space at its end was enough to store all earlier replies again."""
    targets = ("s2", "s3") if rotated else (SESSION, SESSION)
    sent, view, session = [], [], SESSION
    engine = make()
    start(engine, context_length=128_000)
    for number, target in enumerate(targets):
        new = trimmed_turns(12, f"part-{number}", 1_700_000_000 + 100_000 * number)
        view, sent = chat(engine, view, new, typed), [*sent, *new]
        caplog.clear()
        with caplog.at_level("INFO"):
            view = compress(engine, view, session, target, order)
        if order == "gateway" and not rotated:
            assert "as a compaction commit" in caplog.text
        assert stored(engine) == Counter(row["content"] for row in sent), "after /compress"
        engine.shutdown()  # Hermes drops the agent; the next turn builds one
        engine, session = make(), target
        start(engine, session)
    new = trimmed_turns(1, "last", 1_700_900_000)
    chat(engine, view, new)
    assert stored(engine) == Counter(row["content"] for row in [*sent, *new])


@pytest.mark.parametrize("rotated", [False, True], ids=["in-place", "rotated"])
def test_a_turn_that_only_the_end_brings_is_stored(make, rotated):  # noqa: F811
    engine = make()
    start(engine, context_length=128_000)
    view = chat(engine, [], turns(12, "first", 1_700_000_000))
    late = turns(1, "late", 1_700_100_000)
    compress(engine, view, SESSION, "s2" if rotated else SESSION, "gateway", end_view=[*view, *late])
    assert {row["content"] for row in [*view, *late]} <= stored(engine).keys()


def test_the_replaced_list_is_known_only_until_the_next_one(make, caplog):  # noqa: F811
    """In place: the end right after the start is recognised; after another list it takes the normal way."""
    engine = make()
    start(engine, context_length=128_000)
    view = chat(engine, [], turns(12, "first", 1_700_000_000))
    result = force(engine, copy.deepcopy(view))
    start(engine, boundary_reason="compression", old_session_id=SESSION)
    assert engine._replaced_list_proof and engine._compress_commit_proof is None
    engine.ingest(committed(result, SESSION))
    assert engine._replaced_list_proof is None
    with caplog.at_level("INFO"):
        engine.on_session_end(SESSION, copy.deepcopy(held_by_the_agent(view)))
    assert "as a compaction commit" not in caplog.text


def test_a_rotation_takes_only_the_record_of_the_latest_pass(make):  # noqa: F811
    engine = make()
    start(engine, context_length=128_000)
    view = chat(engine, [], turns(12, "first", 1_700_000_000))
    assert_summary(force(engine, copy.deepcopy(view)))
    engine._compress_calls += 1  # a pass that left no record of its own
    start(engine, "s2", boundary_reason="compression", old_session_id=SESSION)
    assert engine._compress_commit_proof is None and engine._ingest_cursor_needs_reconcile


def continued(make, **config):  # noqa: F811
    """A chat whose compaction was continued in place and whose old list has not ended yet."""
    engine = make(**config)
    start(engine, context_length=128_000)
    view = chat(engine, [], trimmed_turns(12, "first", 1_700_000_000))
    assert_summary(force(engine, copy.deepcopy(view)))
    start(engine, boundary_reason="compression", old_session_id=SESSION)
    assert engine._replaced_list_proof
    return engine, held_by_the_agent(view)


@pytest.mark.parametrize("by", ["this engine", "another engine"])
def test_a_reset_ends_the_kept_record(make, caplog, by):  # noqa: F811
    engine, old_list = continued(make)
    resetting = engine if by == "this engine" else make()
    if resetting is not engine:
        start(resetting)
    resetting.on_session_reset()
    with caplog.at_level("INFO"):
        engine.on_session_end(SESSION, copy.deepcopy(old_list))
    assert "as a compaction commit" not in caplog.text


def test_the_kept_record_does_not_count_for_another_store(make, tmp_path):  # noqa: F811
    """The same ids in another profile, whose store is empty: the end must store its list."""
    engine, old_list = continued(make, database_path="")  # the store follows the profile
    record = engine._replaced_list_proof
    start(engine, hermes_home=str(tmp_path / "other-profile"))
    assert not stored(engine)
    engine._replaced_list_proof = record  # also when something forgot to drop it
    engine.on_session_end(SESSION, copy.deepcopy(old_list))
    assert stored(engine) == Counter(row["content"] for row in old_list)


@pytest.mark.parametrize("changed_rows", [1, 2], ids=["another-reply", "another-turn"])
def test_an_end_of_the_same_length_with_another_text_is_stored(make, caplog, changed_rows):  # noqa: F811
    engine, old_list = continued(make)
    new = [{**row, "content": row["content"] + " and one thing more", "message_uid": f"new-{row['role']}",
            "timestamp": 1_700_090_000 + i} for i, row in enumerate(old_list[-changed_rows:])]
    with caplog.at_level("INFO"):
        engine.on_session_end(SESSION, copy.deepcopy([*old_list[:-changed_rows], *new]))
    assert "as a compaction commit" not in caplog.text
    assert not {row["content"] for row in new} - set(stored(engine))


def test_a_new_message_with_an_old_text_takes_the_ordinary_path(make, caplog):  # noqa: F811
    """Same length, same texts, but the last reply is another message: it has its own id and its own time."""
    engine = make()
    start(engine, context_length=128_000)
    view = chat(engine, [], trimmed_turns(12, "first", 1_700_000_000), " ")
    assert_summary(force(engine, copy.deepcopy(view)))
    start(engine, boundary_reason="compression", old_session_id=SESSION)
    old_list, before = held_by_the_agent(view), stored(engine)
    new = {**old_list[-1], "timestamp": 1_700_090_000, "message_uid": "new-reply"}
    with caplog.at_level("INFO"):
        engine.on_session_end(SESSION, copy.deepcopy([*old_list[:-1], new]))
    assert "as a compaction commit" not in caplog.text
    assert stored(engine)[new["content"].strip()] == before[new["content"].strip()] + 1


def test_a_reply_saved_after_compress_is_still_the_old_one(make, caplog):  # noqa: F811
    """Hermes writes a message's id and time into it when it saves it: that does not make it a new message."""
    engine = make()
    start(engine, context_length=128_000)
    view = chat(engine, [], trimmed_turns(12, "first", 1_700_000_000), " ")
    unsaved = {key: value for key, value in view[-1].items() if key not in ("timestamp", "message_uid")}
    assert_summary(force(engine, copy.deepcopy([*view[:-1], unsaved])))
    start(engine, boundary_reason="compression", old_session_id=SESSION)
    before = stored(engine)
    with caplog.at_level("INFO"):
        engine.on_session_end(SESSION, held_by_the_agent(view))
    assert "as a compaction commit" in caplog.text
    assert stored(engine) == before


def test_a_locked_binding_read_uses_the_bounded_end_and_saves_sidecars(make, monkeypatch):  # noqa: F811
    # A rollback journal lets the writer block the binding SELECT itself.
    monkeypatch.setattr(db_bootstrap, "_execute_wal_conversion_with_lock_retry", lambda conn: None)
    engine, old_list = continued(make)
    monkeypatch.setattr(engine_module, "_SESSION_END_BUSY_TIMEOUT_MS", 10)
    block = "[OUT-OF-BAND USER MESSAGE]\nSynthetic steer\n[/OUT-OF-BAND USER MESSAGE]"
    old_list[0]["api_content"] = block
    before = stored(engine)
    # Keep the failing run short while leaving the unbounded read above the test's limit.
    lifecycle = engine._lifecycle.connection
    lifecycle.execute("PRAGMA busy_timeout=1200")
    with closing(sqlite3.connect(engine._store.db_path, timeout=0, isolation_level=None)) as writer:
        writer.execute("BEGIN EXCLUSIVE")
        started = time.monotonic()
        engine.on_session_end(SESSION, old_list)
        elapsed = time.monotonic() - started

    assert elapsed < engine_module._SESSION_END_BUSY_TIMEOUT_MS / 1000 + 1
    assert lifecycle.execute("PRAGMA busy_timeout").fetchone()[0] == 1200
    engine._retry_session_end_tails(deadline=time.monotonic() + 30)  # the 10 ms above are for the locked read only
    sidecars = engine._store.get_session_messages(f"lcm-sidecar:{SESSION}")
    assert [row["content"] for row in sidecars] == [block]
    assert stored(engine) == before + Counter([block])


def adopt(engine, child, handle_kw="session_db"):
    """Hermes moves an agent onto a child that another agent made (``_adopt_live_compression_child``)."""
    start(engine, child, boundary_reason="compression", old_session_id=SESSION, **{handle_kw: object()})


@pytest.mark.parametrize("ended", [False, True], ids=["not-ended", "ended"])
@pytest.mark.parametrize("order", ["gateway", "automatic"])
@pytest.mark.parametrize("handle_kw", ["session_db", "persistence"])
def test_a_dropped_compaction_does_not_claim_a_child_of_another_agent(make, order, ended, handle_kw):  # noqa: F811
    """Two agents on one chat: Hermes dropped this one's compaction, and the other one's made the new session."""
    engine, other = make(), make()
    start(engine, context_length=128_000)
    view = chat(engine, [], trimmed_turns(12, "first", 1_700_000_000))
    assert_summary(force(engine, copy.deepcopy(view)))
    if ended:
        engine.on_session_end(SESSION, copy.deepcopy(held_by_the_agent(view)))
    start(other)
    view = chat(other, view, trimmed_turns(2, "later", 1_700_100_000))
    child = compress(other, view, SESSION, "s2", order)
    adopt(engine, "s2", handle_kw)
    assert engine._compress_commit_proof is None
    last = trimmed_turns(1, "last", 1_700_900_000)
    chat(engine, child, last)
    assert stored(engine) == Counter(row["content"] for row in [*view, *last])


@pytest.mark.parametrize("order", ["gateway", "automatic"])
def test_the_other_agent_adopts_before_the_winner_is_told(make, order):  # noqa: F811
    """The new session is visible in Hermes before the agent that made it gets its start call."""
    loser, winner = make(), make()
    start(loser, context_length=128_000)
    view = chat(loser, [], trimmed_turns(12, "first", 1_700_000_000), typed=" ")
    assert_summary(force(loser, copy.deepcopy(view)))
    start(winner)
    view = chat(winner, view, trimmed_turns(2, "later", 1_700_100_000), typed=" ")
    result, old_list = force(winner, copy.deepcopy(view)), copy.deepcopy(held_by_the_agent(view))
    assert_summary(result)
    if order == "automatic":
        winner.on_session_end(SESSION, old_list)
    adopt(loser, "s2")
    start(winner, "s2", boundary_reason="compression", old_session_id=SESSION)
    if order == "gateway":
        winner.on_session_end(SESSION, old_list)
    last = trimmed_turns(1, "last", 1_700_900_000)
    chat(winner, committed(result, "s2"), last)
    assert stored(winner) == Counter(row["content"] for row in [*view, *last])


@pytest.mark.parametrize("restart", [False, True], ids=["same-engine", "new-engine"])
def test_another_agent_that_only_opened_the_child_does_not_spoil_the_record(make, restart):  # noqa: F811
    engine, other = make(), make()
    start(engine, context_length=128_000)
    view = chat(engine, [], trimmed_turns(12, "first", 1_700_000_000), typed=" ")
    result = force(engine, copy.deepcopy(view))
    assert_summary(result)
    start(other, "s2")
    start(engine, "s2", boundary_reason="compression", old_session_id=SESSION)
    engine.on_session_end(SESSION, copy.deepcopy(held_by_the_agent(view)))
    if restart:
        engine.shutdown()
        engine = make()
        start(engine, "s2")
    last = trimmed_turns(1, "last", 1_700_900_000)
    chat(engine, committed(result, "s2"), last)
    assert stored(engine) == Counter(row["content"] for row in [*view, *last])


def test_a_failed_store_check_costs_no_message(make, monkeypatch):  # noqa: F811
    """The check of the kept record reads the store; an end with a turn nobody saw must not depend on it."""
    engine, old_list = continued(make)

    def busy(*_args):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(engine, "_emission_binding", busy)
    late = trimmed_turns(1, "late", 1_700_100_000)
    engine.on_session_end(SESSION, copy.deepcopy(held_by_the_agent([*old_list, *late])))
    monkeypatch.undo()
    assert not {row["content"] for row in late} - set(stored(engine))


def test_a_refused_compaction_does_not_make_the_one_before_it_the_latest(make):  # noqa: F811
    engine = make()
    start(engine, context_length=128_000)
    view = chat(engine, [], trimmed_turns(12, "first", 1_700_000_000))
    assert_summary(force(engine, copy.deepcopy(view)))
    first = copy.deepcopy(engine._compress_commit_proof["output"])
    assert engine._compress_commit_call == engine._compress_calls
    force(engine, copy.deepcopy(view))
    engine.record_rejected_compaction()
    assert engine._compress_commit_proof["output"] == first
    assert engine._compress_commit_call != engine._compress_calls
