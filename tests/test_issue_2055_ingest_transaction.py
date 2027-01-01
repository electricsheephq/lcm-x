"""P1b-1: fault production evidence helpers without replacing row decisions."""

import contextvars
import copy
import gc
import json
import sqlite3
import threading
from collections import Counter
from contextlib import contextmanager, nullcontext

import pytest

from hermes_lcm.sqlite_util import _SqliteSavepointError
from tests.p1_gate import expect_from_view, install_former_commit_faults, record, store_outcome
from tests.test_host_uid_shadow import _engine, _m, _state_db


@pytest.fixture(autouse=True)
def _no_background_maintenance(monkeypatch):
    # Rollup and embedding passes write on their own connections. A faked busy first attempt
    # leaves only the 0 ms admission recheck, which such a write can fail at random.
    import hermes_lcm.engine as engine_module

    for name in ("_schedule_rollup_maintenance", "_schedule_embedding_maintenance"):
        monkeypatch.setattr(engine_module.LCMEngine, name, lambda *args: None)


@pytest.fixture
def ingest_case(tmp_path, monkeypatch):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "shadow")
    monkeypatch.setenv("LCM_IDENTITY_ANCHOR", "on")
    _state_db(tmp_path, [("S", None, None)])
    engine = _engine(tmp_path)
    # A real two-row prefix permits replay proof; direct append leaves reconciliation off.
    prefix = [_m("user", "seed", uid="seed-uid"), _m("assistant", "seed reply", 11., "reply-uid")]
    engine.ingest(prefix)
    assert engine._ingest_failure_count == 0
    seed = engine._store.get_session_messages("S")[0]["store_id"]
    engine.on_session_start("S", platform="cli", context_length=200_000, conversation_id="conv")
    host = [{**prefix[0], "timestamp": 10.}, prefix[1], _m("user", "fresh", 20., "fresh-uid")]
    yield engine, seed, host
    engine.shutdown()


def durable(engine, conn=None):
    """Exact SQL values, including timestamps, relations, evidence and uid tables."""
    conn = conn or engine._store._conn
    tables = [row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' "
        "AND (name IN ('messages', 'message_relations', 'metadata') OR name LIKE 'host_uid%') ORDER BY name")]
    return {table: [tuple(row) for row in conn.execute(f'SELECT * FROM "{table}" ORDER BY rowid')]
            for table in tables}


class Crash(BaseException):
    """Escapes each writer's Exception handler, like a process exit before COMMIT."""


@pytest.mark.parametrize("boundary,fault", [
    *((boundary, fault) for boundary in ("b", "c", "d", "e", "f", "INSERT", "h", "i", "j", "k", "l", "m")
      for fault in ("error", "crash") if (boundary, fault) != ("m", "crash")),
    pytest.param("m", "crash", id="m-crash"),  # #2305: the re-bound copies are linked (visible), never silent
])
def test_fault_at_each_former_commit(ingest_case, monkeypatch, caplog, boundary, fault):
    caplog.set_level("DEBUG")
    engine, seed, host = ingest_case
    if boundary == "m":
        _rekey_fault_case(engine, monkeypatch, caplog, fault)
        return
    store = engine._store
    before = durable(engine)
    frontier = copy.deepcopy(engine._frontier)
    receipt = {"blocked": False, "used": False, "stamp": None, "row": host[0],
               "content": "seed", "keys": engine._identity_anchor_occurrence_keys(host[0]),
               "store": store, "home": str(engine._hermes_home), "conversation": "conv",
               "session": "S", "index": 0, "max_store_id": seed}
    engine._identity_anchor_recoveries = [receipt]
    engine._identity_anchor_recovery = receipt
    previous_receipt = dict(receipt)
    fired = []

    def fail(point):
        if point == boundary and not fired:
            store.write_metadata_json(["transaction-probe:" + point], "true")
            fired.append(point)
            raise (Crash if fault == "crash" else sqlite3.OperationalError)("injected former commit " + point)

    install_former_commit_faults(engine, monkeypatch.setattr, boundary, fail)
    # l is unguarded: a non-busy error aborts the entire transaction.
    aborts = fault == "crash" or boundary in {"INSERT", "l"}
    if fault == "crash":
        with pytest.raises(Crash):
            engine._ingest_messages(host)
    else:
        engine.ingest(host)
    assert fired == [boundary]
    assert not store._conn.in_transaction
    assert store.read_metadata_json("transaction-probe:" + boundary) is None
    if aborts:
        assert durable(engine) == before
        assert engine._frontier.cursor == frontier.cursor
        assert engine._frontier.commit_proof == frontier.commit_proof
        assert engine._frontier.needs_reconcile
        assert receipt == previous_receipt
        assert not getattr(engine, "_host_rewrite_overrides", {})
    else:
        assert [row["content"] for row in store.get_session_messages("S")] == ["seed", "seed reply", "fresh"]
        assert engine._ingest_cursor == len(host)
        assert engine._ingest_failure_count == 0
        assert any("failed" in record.getMessage() for record in caplog.records)
        if boundary in {"h", "j", "k"}:
            newest = store.get_session_tail("S", limit=1)[0]["store_id"]
            assert bool(store.get_message_relations([newest], "carried_stamp")) == (boundary != "h")
            assert bool(store.get_message_relations([newest], "supersedes")) == (boundary != "j")
        if boundary == "k":
            assert engine._host_uid_counters["errors"] == 1
    engine.ingest(host)
    rows = store.get_session_messages("S")
    assert [row["content"] for row in rows] == ["seed", "seed reply", "fresh"]
    assert len(store._conn.execute("SELECT * FROM host_uid_bindings WHERE uid='fresh-uid'").fetchall()) == (
        0 if boundary == "k" and not aborts else 1)
    engine.ingest(host)
    assert [row["content"] for row in store.get_session_messages("S")] == ["seed", "seed reply", "fresh"]
    outcome = store_outcome(store._conn, expect_from_view(host, "conv"))
    record(dict(family="former_commit", boundary=boundary, fault=fault), outcome, engine)
    assert outcome["loss"] == outcome["silent"] == 0, outcome



@pytest.mark.parametrize("load_fails", [False, True])
def test_encoder_warmup_precedes_begin_and_runs_once_across_retry(ingest_case, monkeypatch, load_fails):
    import hermes_lcm.engine as engine_module

    engine, _seed, host = ingest_case
    store, events, attempts = engine._store, [], []
    reserve = store.ingest_atomic

    def encoder_load():
        events.append(("encoder", store._conn.in_transaction))
        if load_fails:
            raise RuntimeError("encoder unavailable")

    @contextmanager
    def admission(**kwargs):
        attempts.append(True)
        if len(attempts) == 1:
            raise sqlite3.OperationalError("database is locked")
        with reserve(**kwargs):
            yield

    monkeypatch.setattr(engine_module, "_get_encoder", encoder_load)
    monkeypatch.setattr(store, "ingest_atomic", admission)
    store._conn.set_trace_callback(lambda sql: events.append(("begin", True)) if sql == "BEGIN IMMEDIATE" else None)
    try:
        engine._ingest_messages(host)
    finally:
        store._conn.set_trace_callback(None)
    assert events == [("encoder", False), ("begin", True)] and len(attempts) == 2
    assert [row["content"] for row in store.get_session_messages("S")] == ["seed", "seed reply", "fresh"]


@pytest.mark.parametrize("boundary", ["SAVEPOINT", "INSERT", "LEDGER", "COMMIT", "COMMIT-off"])
def test_lost_ingest_transaction_aborts_instead_of_reopening(ingest_case, monkeypatch, boundary):
    engine, seed, host = ingest_case
    if boundary == "COMMIT-off":
        # With the ledger off (the rollback switch), the last owned statement is the transaction body again.
        monkeypatch.setenv("LCM_INGEST_LEDGER", "off")
    store, lost = engine._store, []
    before, failures = durable(engine), engine._ingest_failure_count

    def read():
        assert store._transaction_owner.owns_connection(store._conn)
        store.write_metadata_json(["lost-owner-evidence"], "true")
        store._conn.execute("SELECT 1").fetchone()
        if not lost:
            lost.append(True)
            store._conn.execute("ROLLBACK")
            raise sqlite3.OperationalError("simulated transaction-aborting read")

    if boundary == "SAVEPOINT":
        original = engine._durable_commit_proof_payload

        def proof(*args, **kwargs):
            if store._transaction_owner.owns_connection(store._conn) and not engine._ingest_cursor_needs_reconcile:
                read()  # The classifier catches this read failure before its next evidence scope.
            return original(*args, **kwargs)

        monkeypatch.setattr(engine, "_durable_commit_proof_payload", proof)
    elif boundary == "INSERT":
        original = store._append_protected_batch

        def append(*args, **kwargs):
            try:
                read()
            except sqlite3.Error:
                pass  # Model a swallowed read error immediately before the owned INSERT.
            return original(*args, **kwargs)

        monkeypatch.setattr(store, "_append_protected_batch", append)
    else:
        # LEDGER: lost after the last row write, caught by the shadow ledger's savepoint (#2055).
        # COMMIT: lost after the ledger writes, caught at COMMIT.
        name = "_write_ingest_ledger" if boundary == "COMMIT" else "_ingest_messages_transaction"
        original = getattr(engine, name)

        def transaction(*args, **kwargs):
            result = original(*args, **kwargs)
            try:
                read()
            except sqlite3.Error:
                pass  # Model a swallowed read error after the last owned statement.
            return result

        monkeypatch.setattr(engine, name, transaction)
    engine.ingest(host)
    assert lost == [True] and engine._ingest_failure_count == failures + 1
    expected = {"LEDGER": "SAVEPOINT", "COMMIT-off": "COMMIT"}.get(boundary, boundary)
    assert engine._last_ingest_error == "_SqliteSavepointError: Foreground ingest transaction lost before " + expected
    assert durable(engine) == before and not store._conn.in_transaction
    engine.ingest(host)
    assert [row["content"] for row in store.get_session_messages("S")] == ["seed", "seed reply", "fresh"]
    assert engine._ingest_failure_count == failures + 1
    assert store.read_metadata_json("lost-owner-evidence") is True
    assert store.get(seed)["observed_at"] == 10.
    assert len(store._conn.execute("SELECT 1 FROM host_uid_bindings WHERE uid='fresh-uid'").fetchall()) == 1
    engine.ingest(host)
    assert [row["content"] for row in store.get_session_messages("S")] == ["seed", "seed reply", "fresh"]


@pytest.mark.parametrize("session_end", [False, True])
def test_busy_context_does_not_swallow_keyboard_interrupt(ingest_case, monkeypatch, session_end):
    engine, _seed, host = ingest_case
    before, frontier = durable(engine), copy.deepcopy(vars(engine._frontier))
    transaction, calls = engine._ingest_messages_transaction, []

    def interrupted(*args, **kwargs):
        calls.append(True)
        transaction(*args, **kwargs)
        try:
            raise sqlite3.OperationalError("database is locked")
        except sqlite3.OperationalError:
            raise KeyboardInterrupt

    monkeypatch.setattr(engine, "_ingest_messages_transaction", interrupted)
    engine._session_end_flush_active = session_end
    try:
        with pytest.raises(KeyboardInterrupt):
            if session_end:
                engine._ingest_messages(host, allow_session_end_replay_proof=True)
            else:
                engine.ingest(host)
    finally:
        engine._session_end_flush_active = False
    assert calls == [True]
    assert durable(engine) == before and vars(engine._frontier) == frontier
    assert not engine._store._conn.in_transaction
    assert getattr(engine, "_ingest_read_only", None) is None
    assert engine._pending_session_tails == []


def test_crash_after_savepoint_release_rolls_back_whole_ingest(ingest_case, monkeypatch):
    engine, seed, host = ingest_case
    before, released = durable(engine), []
    original = engine._ingest_evidence

    @contextmanager
    def evidence():
        with original():
            yield
        if not released:
            released.append(True)
            raise Crash("after RELEASE")

    monkeypatch.setattr(engine, "_ingest_evidence", evidence)
    with pytest.raises(Crash):
        engine._ingest_messages(host)
    assert released and durable(engine) == before
    engine.ingest(host)
    assert [row["content"] for row in engine._store.get_session_messages("S")] == ["seed", "seed reply", "fresh"]


def test_begin_precedes_classification_and_reads_see_own_evidence(ingest_case, monkeypatch):
    engine, seed, host = ingest_case
    store, trace, observed = engine._store, [], []
    store._conn.set_trace_callback(trace.append)
    prematch = engine._identity_anchor_prematch

    def matched(*args, **kwargs):
        assert store._conn.in_transaction
        assert store.get(seed)["observed_at"] == 10.  # prefix backfill -> anchor
        result = prematch(*args, **kwargs)
        engine._record_ws_host_rewrite(store.get(seed), host[0])
        assert engine._host_rewrite_override_content(store.get(seed)) == "seed"
        assert store.read_metadata_json(f"host_rewrite_identity:{seed}")["content"] == "seed"
        observed.append(True)
        return result

    monkeypatch.setattr(engine, "_identity_anchor_prematch", matched)
    try:
        engine._ingest_messages(host)
    finally:
        store._conn.set_trace_callback(None)
    assert observed == [True]
    # #2293 M5: BEGIN IMMEDIATE moves from the attempt's start to its first write (here the prefix backfill), which
    # still precedes the pre-match, so the pre-match reads see the attempt's own evidence inside its transaction.
    begin = trace.index("BEGIN IMMEDIATE")
    assert not any(sql.lstrip().upper().startswith(("INSERT", "UPDATE", "DELETE", "REPLACE")) for sql in trace[:begin])
    assert [sql for sql in trace if sql in ("BEGIN IMMEDIATE", "COMMIT")] == ["BEGIN IMMEDIATE", "COMMIT"]
    assert [row["content"] for row in store.get_session_messages("S")] == ["seed", "seed reply", "fresh"]
    assert engine._last_ingest_attribution["rows_written"] == 1
    assert engine._last_ingest_attribution["bytes_written"] > 0
    assert engine._last_ingest_attribution["lock_hold_ms"] >= 0
    assert engine._last_ingest_attribution["busy_snapshot_retry"] is False


def test_c2_reads_uncommitted_rows_relations_carry_and_uid_evidence(ingest_case, monkeypatch):
    engine, seed, host = ingest_case
    store, seen = engine._store, []
    marker = engine._identity_anchor_mark_carried

    def marked(messages, stored_at, plan):
        result = marker(messages, stored_at, plan)
        newest = stored_at[2]
        # C2 sees C1 and INSERT; another connection sees none.
        assert store.get(newest)["content"] == "fresh"
        store.add_message_relations([[(newest, "supersedes", seed, None, 20.)]])
        assert store.get_message_relations([newest], "supersedes")[0]["related_store_id"] == seed
        key = engine._identity_anchor_carry_key()
        store.write_metadata_json([key], json.dumps([["S", seed - 1, seed]]))
        assert store.read_metadata_json(key) == [["S", seed - 1, seed]]
        lineage = engine._host_uid_lineage_key()[0]
        store.add_host_uid_bindings(lineage, [(newest, "fresh-uid", "canonical", "stored_new")])
        assert (newest, "canonical") in store.host_uid_bindings_for(lineage, ["fresh-uid"])["fresh-uid"]
        with sqlite3.connect(store.db_path) as reader:
            assert reader.execute("SELECT content FROM messages WHERE store_id=?", (newest,)).fetchone() is None
        seen.append(True)
        return result

    monkeypatch.setattr(engine, "_identity_anchor_mark_carried", marked)
    engine.ingest(host)
    assert seen == [True]
    assert [row["content"] for row in store.get_session_messages("S")] == ["seed", "seed reply", "fresh"]


def test_second_writer_waits_and_reader_observes_whole_commit(ingest_case, monkeypatch):
    engine, seed, host = ingest_case
    ready, done = threading.Event(), threading.Event()
    observations, errors, threads = [], [], []
    append = engine._store._append_protected_batch
    before = durable(engine)

    def writer():
        try:
            with sqlite3.connect(engine._store.db_path, timeout=5) as conn:
                ready.set()
                conn.execute("BEGIN IMMEDIATE")
                observations.append(durable(engine, conn))
                conn.execute("INSERT INTO metadata(key, value) VALUES ('second-writer', 'true')")
        except BaseException as exc:
            errors.append(exc)
        finally:
            done.set()

    def appended(*args, **kwargs):
        result = append(*args, **kwargs)
        with sqlite3.connect(engine._store.db_path) as reader:
            assert durable(engine, reader) == before
        thread = threading.Thread(target=writer)
        threads.append(thread)
        thread.start()
        assert ready.wait(2)
        assert not done.wait(.05)
        return result

    monkeypatch.setattr(engine._store, "_append_protected_batch", appended)
    try:
        engine._ingest_messages(host)
    finally:
        for thread in threads:
            thread.join(6)
    assert done.is_set() and not errors
    assert len(observations) == 1
    after = durable(engine)
    after["metadata"] = [row for row in after["metadata"] if row[0] != "second-writer"]
    assert observations[0] == after
    assert engine._ingest_failure_count == 0
    assert [row["content"] for row in engine._store.get_session_messages("S")].count("fresh") == 1
    assert after != before


@pytest.mark.parametrize("cache", ["_watch_stored_user_rows", "_identity_anchor_remember",
                                  "_remember_active_replay_messages"])
def test_post_commit_cache_failure_never_restores_old_cursor(ingest_case, monkeypatch, cache):
    engine, seed, host = ingest_case

    def fail(*args, **kwargs):
        assert not engine._store._conn.in_transaction
        raise RuntimeError("injected cache failure")

    with monkeypatch.context() as patch:
        patch.setattr(engine, cache, fail)
        engine.ingest(host)
    assert engine._ingest_cursor == len(host)
    assert engine._ingest_failure_count == 1
    engine.ingest(host)
    assert [row["content"] for row in engine._store.get_session_messages("S")] == ["seed", "seed reply", "fresh"]
    assert engine._last_ingest_attribution["rows_written"] == 0


@pytest.mark.parametrize("failures", [0, 1, 2])
def test_busy_snapshot_restarts_classification_once(ingest_case, monkeypatch, tmp_path, failures):
    from tests.harness import make_engine

    engine, seed, host = ingest_case
    append, classify = engine._store._append_protected_batch, engine._capture_host_rewrites
    classifications, inserts = [], []
    before = durable(engine)
    # A7 lock-in: an independent fresh connection starts from exactly the same seed.
    clean_path = tmp_path / "clean"
    clean_path.mkdir()
    with sqlite3.connect(clean_path / "lcm.db") as conn:
        engine._store._conn.backup(conn)
    clean = make_engine(clean_path, fresh_tail_count=2, leaf_chunk_tokens=1)
    clean._hermes_home = engine._hermes_home  # Keep the home-scoped lineage identical.
    clean._store._hermes_home = engine._hermes_home
    try:
        clean.on_session_start("S", platform="cli", context_length=200_000, conversation_id="conv")
        monkeypatch.setattr("hermes_lcm.store.time.time", lambda: 1_700_000_000.)
        clean.ingest(copy.deepcopy(host))
        expected = durable(clean)
    finally:
        clean.shutdown()

    def classified(messages):
        classifications.append(True)
        return classify(messages)

    def appended(*args, **kwargs):
        inserts.append(True)
        result = append(*args, **kwargs)
        if len(inserts) <= failures:
            engine._store.write_metadata_json(["retry-probe"], "true")
            error = sqlite3.OperationalError("injected busy snapshot")
            error.sqlite_errorcode = sqlite3.SQLITE_BUSY_SNAPSHOT
            raise error
        return result

    monkeypatch.setattr(engine, "_capture_host_rewrites", classified)
    monkeypatch.setattr(engine._store, "_append_protected_batch", appended)
    engine.ingest(host)
    assert len(classifications) == len(inserts) == (2 if failures else 1)
    assert engine._last_ingest_attribution["busy_snapshot_retry"] is bool(failures)
    assert not engine._store._conn.in_transaction
    if failures == 2:
        assert durable(engine) == before
        assert engine._ingest_failure_count == 1
        assert engine._ingest_cursor_needs_reconcile
        engine.ingest(host)
    assert [row["content"] for row in engine._store.get_session_messages("S")] == ["seed", "seed reply", "fresh"]
    actual = durable(engine)
    actual["metadata"] = [row for row in actual["metadata"] if row[0] != "retry-probe"]
    assert actual == expected
    assert engine._store.read_metadata_json("retry-probe") is None
    engine.ingest(host)
    assert [row["content"] for row in engine._store.get_session_messages("S")] == ["seed", "seed reply", "fresh"]


@pytest.mark.parametrize("code", [None, sqlite3.SQLITE_BUSY, sqlite3.SQLITE_BUSY_SNAPSHOT])
@pytest.mark.parametrize("writer", ["marker", "uid", "placeholder_count", "placeholder_ordinal"])
def test_fail_open_handlers_isolate_io_and_never_swallow_busy(ingest_case, monkeypatch, writer, code):
    engine, seed, host = ingest_case
    prefix = ("ignored_active_replay_placeholder_hash_counts:" if writer.endswith("count") else
              "ignored_active_replay_placeholder_hash_ordinals:")
    before = {key: engine._store.read_metadata_json(key) for key in (
        engine._ignored_placeholder_count_metadata_keys() if writer.endswith("count")
        else engine._ignored_placeholder_ordinal_metadata_keys())}
    target, name = ((engine, "_identity_anchor_mark_carried") if writer == "marker" else
                    (engine._store, "add_host_uid_bindings" if writer == "uid" else "write_metadata_json"))
    original, fired = getattr(target, name), []

    def written(*args, **kwargs):
        result = original(*args, **kwargs)
        selected = writer in {"marker", "uid"} or any(key.startswith(prefix) for key in args[0])
        if selected and not fired:
            fired.append(True)
            error = sqlite3.OperationalError("injected I/O error" if code is None else "injected contention")
            if code is not None:
                error.sqlite_errorcode = code
            raise error
        return result

    monkeypatch.setattr(target, name, written)
    engine.ingest(host)
    assert fired == [True] and engine._ingest_failure_count == 0
    assert engine._last_ingest_attribution["busy_snapshot_retry"] is (code is not None)
    assert [row["content"] for row in engine._store.get_session_messages("S")] == ["seed", "seed reply", "fresh"]
    if code is None and writer.startswith("placeholder"):
        assert {key: engine._store.read_metadata_json(key) for key in before} == before
    engine.ingest(host)
    assert [row["content"] for row in engine._store.get_session_messages("S")] == ["seed", "seed reply", "fresh"]


def replay_fields(rows):
    return [(row.get("role"), row.get("content"), row.get("message_uid")) for row in rows]


@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.parametrize("shape", ["snapshot", "write"])
def test_ingest_ends_only_unowned_transactions(ingest_case, owned, shape):
    engine, seed, host = ingest_case
    store, trace = engine._store, []
    cursor, proof = engine._frontier.cursor, copy.deepcopy(engine._frontier.commit_proof)
    with store.atomic() if owned else nullcontext():
        if shape == "snapshot":
            store._conn.execute("BEGIN")
            store._conn.execute("SELECT COUNT(*) FROM messages").fetchone()
            with sqlite3.connect(store.db_path) as publisher:
                publisher.execute("INSERT INTO metadata VALUES ('publisher', 'true')")
        else:
            store._conn.execute("INSERT INTO metadata VALUES ('dangling', 'true')")
        store._conn.set_trace_callback(trace.append)
        try:
            if owned:
                with pytest.raises(_SqliteSavepointError, match="cannot join an enclosing transaction"):
                    engine._ingest_messages(host)
                assert not any(sql.lstrip().upper().startswith(("BEGIN", "SAVEPOINT", "INSERT INTO MESSAGES"))
                               for sql in trace)
                assert engine._frontier.cursor == cursor and engine._frontier.commit_proof == proof
                assert store._transaction_owner.owns_connection(store._conn)
            else:
                assert replay_fields(engine._ingest_messages(host)) == replay_fields(host)
        finally:
            store._conn.set_trace_callback(None)
        # One read by key comes before it: which home the ids belong to. From an old snapshot it is only asked again.
        trace = [sql for sql in trace if "'host_uid:origin:" not in sql]
        # #2293 M5: the unowned transaction still ends first; BEGIN IMMEDIATE now comes at the attempt's first write.
        assert ("COMMIT" not in trace) if owned else (
            trace[0] == "COMMIT" and "BEGIN IMMEDIATE" in trace and "COMMIT" not in trace[1:trace.index("BEGIN IMMEDIATE")])
        with sqlite3.connect(store.db_path) as reader:
            assert reader.execute("SELECT COUNT(*) FROM messages WHERE content='fresh'").fetchone()[0] == int(not owned)
            if shape == "write":
                assert bool(reader.execute("SELECT 1 FROM metadata WHERE key='dangling'").fetchone()) == (not owned)
        assert store._conn.in_transaction == owned
        assert len(store.get_session_messages("S")) == (2 if owned else 3)
        if owned and shape == "write":
            assert store._conn.execute("SELECT 1 FROM metadata WHERE key='dangling'").fetchone()
    if owned:
        assert replay_fields(engine._ingest_messages(host)) == replay_fields(host)
    assert [row["content"] for row in store.get_session_messages("S")] == ["seed", "seed reply", "fresh"]
    engine._ingest_messages(host)
    assert [row["content"] for row in store.get_session_messages("S")] == ["seed", "seed reply", "fresh"]


def test_enclosing_rollback_cannot_lose_rows(ingest_case):
    engine, _seed, host = ingest_case
    store, cursor, failures = engine._store, engine._frontier.cursor, engine._ingest_failure_count
    with pytest.raises(RuntimeError, match="outer rollback"):
        with store.atomic():
            engine.ingest(host)  # The public entry records the refusal without raising.
            raise RuntimeError("outer rollback")
    assert [row["content"] for row in store.get_session_messages("S")] == ["seed", "seed reply"]
    assert engine._frontier.cursor == cursor
    assert engine._ingest_failure_count == failures + 1
    engine.ingest(host)
    assert [row["content"] for row in store.get_session_messages("S")] == ["seed", "seed reply", "fresh"]


def test_copied_context_cannot_join_enclosing_transaction(ingest_case):
    engine, _seed, host = ingest_case
    store = engine._store
    cursor, proof = engine._frontier.cursor, copy.deepcopy(engine._frontier.commit_proof)
    ctx = contextvars.copy_context()
    with pytest.raises(RuntimeError, match="outer rollback"):
        with store.atomic():
            with pytest.raises(_SqliteSavepointError, match="cannot join an enclosing transaction"):
                ctx.run(engine._ingest_messages, host)
            assert engine._frontier.cursor == cursor and engine._frontier.commit_proof == proof
            assert [row["content"] for row in store.get_session_messages("S")] == ["seed", "seed reply"]
            assert store._transaction_owner.owns(store._conn)
            assert store._transaction_owner.owns_connection(store._conn)
            raise RuntimeError("outer rollback")
    engine._ingest_messages(host)
    assert [row["content"] for row in store.get_session_messages("S")] == ["seed", "seed reply", "fresh"]


def test_foreign_lineage_lock_counts_error_and_commits_rows(ingest_case, monkeypatch, caplog):
    engine, _seed, host = ingest_case
    engine._host_uid_lineage_cache = {}
    previous = engine._host_uid_counters.get("errors", 0)

    def locked(*args):
        error = sqlite3.OperationalError("database is locked")
        error.sqlite_errorcode = sqlite3.SQLITE_BUSY
        raise error

    monkeypatch.setattr(engine, "_host_uid_read_lineage", locked)
    engine._ingest_messages(host)
    assert [row["content"] for row in engine._store.get_session_messages("S")] == ["seed", "seed reply", "fresh"]
    assert engine._host_uid_counters.get("errors", 0) == previous + 1
    assert sum("LCM host-uid shadow failed" in record.getMessage() for record in caplog.records) == 1
    assert engine._ingest_failure_count == 0 and not engine._last_ingest_attribution["busy_snapshot_retry"]


def test_oob_positive_after_insert_does_not_survive_a_crash(ingest_case, monkeypatch):
    engine, _seed, host = ingest_case
    call = {"role": "assistant", "content": "", "tool_calls": [{"id": "oob-call", "type": "function",
            "function": {"name": "read", "arguments": "{}"}}]}
    result = {"role": "tool", "content": "R", "tool_call_id": "oob-call"}
    view = [*host, call, result]
    engine._ingest_messages(view)
    enriched = {**result, "content": "R\n\n[OUT-OF-BAND USER MESSAGE]keep this[/OUT-OF-BAND USER MESSAGE]"}
    view = [*view[:-1], enriched]
    engine._ingest_cursor_needs_reconcile = True
    before, memo = durable(engine), set(getattr(engine, "_out_of_band_durable_rows", ()))
    original = engine._identity_anchor_mark_carried

    def crash(*args):
        original(*args)
        assert any(row["content"] == enriched["content"] for row in engine._store.get_session_messages("S"))
        engine._message_replay_identity(enriched, strip_carrier=False)
        assert engine._pending_ingest_frontier.oob_rows - memo
        assert set(getattr(engine, "_out_of_band_durable_rows", ())) == memo
        raise Crash()

    with monkeypatch.context() as patch:
        patch.setattr(engine, "_identity_anchor_mark_carried", crash)
        with pytest.raises(Crash):
            engine._ingest_messages(view)
    assert durable(engine) == before and set(getattr(engine, "_out_of_band_durable_rows", ())) == memo
    engine._ingest_messages(view)
    engine._ingest_messages(view)
    assert [row["content"] for row in engine._store.get_session_messages("S")].count(enriched["content"]) == 1


def test_j_failure_consumes_an_unstamped_version_after_commit(ingest_case, monkeypatch):
    engine, _seed, host = ingest_case
    message = _m("user", "M")
    view = [*host, message]
    engine._ingest_messages(view)
    message["content"] = "M rewritten"
    original, failed = engine._store.add_message_relations, []

    def relations(groups):
        result = original(groups)
        if not failed and any(row[1] == "supersedes" for group in groups for row in group):
            failed.append(True)
            raise OSError("injected j failure")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(engine._store, "add_message_relations", relations)
        engine._ingest_messages(view)
    assert failed == [True]
    assert all(entry[0] is not message for entry in engine._identity_anchor_versions)
    engine._ingest_messages(view)
    assert [row["content"] for row in engine._store.get_session_messages("S")].count("M rewritten") == 1


@pytest.mark.parametrize("busy", [False, True])
def test_begin_retry_preserves_the_post_compaction_proof(ingest_case, monkeypatch, busy):
    engine, _seed, host = ingest_case
    prefix = host[:2]
    identities = [engine._proof_replay_identity(row, strip_carrier=False) for row in prefix]
    engine._ingest_cursor, engine._ingest_cursor_needs_reconcile = 2, False
    engine._compress_commit_proof = {"session_id": "S", "conversation_id": "conv", "durable": False,
        "output": identities, "input": identities, "output_metadata": copy.deepcopy(prefix), "consulted": False}
    reserve, classify = engine._store.ingest_atomic, engine._ingest_messages_transaction
    attempts, states = [], []

    @contextmanager
    def admission(**kwargs):
        attempts.append(True)
        if busy and len(attempts) == 1:
            error = sqlite3.OperationalError("database is locked")
            error.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise error
        with reserve(**kwargs):
            yield

    def classified(*args, **kwargs):
        states.append(engine._ingest_cursor_needs_reconcile)
        return classify(*args, **kwargs)

    monkeypatch.setattr(engine._store, "ingest_atomic", admission)
    monkeypatch.setattr(engine, "_ingest_messages_transaction", classified)
    engine._ingest_messages(host)
    assert states == [False] and len(attempts) == 1 + int(busy)
    assert engine._compress_commit_proof is None
    assert [row["content"] for row in engine._store.get_session_messages("S")] == ["seed", "seed reply", "fresh"]


def test_committed_lazy_schema_invalidates_a_batched_negative(tmp_path, monkeypatch):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "shadow")
    monkeypatch.setenv("LCM_IDENTITY_ANCHOR", "on")
    _state_db(tmp_path, [("S", None, None)])
    engine = _engine(tmp_path)
    store = engine._store
    try:
        assert store.get_carried_stamp_ids([1], batched=True) == set()
        assert store._memory_relation_connections[store._conn] is False
        original = engine._identity_anchor_mark_carried

        def marked(messages, stored_at, plan):
            original(messages, stored_at, plan)
            store.add_message_relations([[(stored_at[0], "carried_stamp", None, None, 10.)]])

        monkeypatch.setattr(engine, "_identity_anchor_mark_carried", marked)
        engine._ingest_messages([_m("user", "carried", 10., "carried-uid")])
        assert store._identity_anchor_schema_ready and store._host_uid_schema_ready
        assert store._conn in store._carried_relation_connections
        assert store._conn not in store._memory_relation_connections
        assert store.get_carried_stamp_ids([1], batched=True) == {1}
    finally:
        engine.shutdown()


def test_a_rolled_back_session_end_attempt_leaves_no_queued_tail(ingest_case, monkeypatch):
    engine, _seed, host = ingest_case
    append, attempts = engine._append_ingest_batch, []

    def busy_once(batch):
        attempts.append(True)
        if len(attempts) == 1:
            error = sqlite3.OperationalError("database is locked")
            error.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise error
        return append(batch)

    monkeypatch.setattr(engine, "_append_ingest_batch", busy_once)
    engine._session_end_flush_active = True
    try:
        engine._ingest_messages(host)
    finally:
        engine._session_end_flush_active = False
    assert len(attempts) == 2 and engine._pending_session_tails == []
    assert [row["content"] for row in engine._store.get_session_messages("S")].count("fresh") == 1


def test_transaction_ownership_is_not_inherited_by_another_thread(ingest_case):
    engine, _seed, _host = ingest_case
    store, seen = engine._store, []
    with store.atomic():
        assert store._transaction_owner.owns_connection(store._conn)
        thread = threading.Thread(target=lambda: seen.append(store._transaction_owner.owns_connection(store._conn)))
        thread.start()
        thread.join(2)
        assert not thread.is_alive()
    assert seen == [False]
    assert not store._transaction_owner.owns_connection(store._conn)


def test_session_end_classifies_read_only_and_freezes_once(ingest_case, monkeypatch):
    engine, _seed, host = ingest_case
    classify, statements, fallback = engine._ingest_messages_transaction, [], []

    def classified(*args, **kwargs):
        if getattr(engine, "_ingest_read_only", None) is not None:
            fallback.append(True)
            assert not engine._store._conn.in_transaction
            assert engine._host_rewrite_store is engine._store
            engine._store._conn.set_trace_callback(statements.append)
        return classify(*args, **kwargs)

    monkeypatch.setattr(engine, "_ingest_messages_transaction", classified)
    locker = sqlite3.connect(engine._store.db_path)
    locker.execute("BEGIN IMMEDIATE")
    try:
        engine.on_session_end("S", host)
    finally:
        engine._store._conn.set_trace_callback(None)
        locker.rollback()
        locker.close()
    gc.collect()
    assert engine._store._conn.execute("SELECT 1").fetchone()[0] == 1
    assert fallback == [True] and len(engine._pending_session_tails) == 1
    assert engine._pending_session_tails[0]["messages"][-1]["content"] == "fresh"
    assert all(sql.lstrip().upper().startswith(("SELECT", "WITH", "PRAGMA")) for sql in statements)
    engine.on_session_start("other", platform="cli", context_length=200_000, conversation_id="other")
    assert [row["content"] for row in engine._store.get_session_messages("S")] == ["seed", "seed reply", "fresh"]


@pytest.mark.parametrize("prelock", [False, True], ids=["eager", "lazy"])
def test_session_end_read_only_shadow_keeps_tally_in_memory(ingest_case, monkeypatch, caplog, prelock):
    from hermes_lcm.host_uid import HOST_UID_COUNTER_KEY

    engine, _seed, host = ingest_case
    monkeypatch.setattr(engine._store, "_ingest_prelock", prelock)
    host = host[:2]  # An already stored view reaches shadow counting without appending a tail.
    engine.ingest(host)
    store = engine._store
    counters_before = dict(engine._host_uid_counters)
    before = store.read_metadata_json(HOST_UID_COUNTER_KEY)
    assert before is not None
    classify, count = engine._ingest_messages_transaction, engine._host_uid_count
    statements, writes, counted, fallback = [], [], [], []

    def classified(*args, **kwargs):
        if getattr(engine, "_ingest_read_only", None) is not None:
            fallback.append(True)
            store._conn.set_trace_callback(statements.append)
        return classify(*args, **kwargs)

    def counted_delta(delta, error=None):
        previous = dict(engine._host_uid_counters)
        result = count(delta, error)
        if getattr(engine, "_ingest_read_only", None) is not None:
            # Observe attempt-local counters before fallback cleanup restores memory.
            counted.append((dict(delta), previous, dict(engine._host_uid_counters)))
        return result

    def tracked(name):
        original = getattr(store, name)

        def write(*args, **kwargs):
            if getattr(engine, "_ingest_read_only", None) is not None:
                writes.append(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(store, name, write)

    monkeypatch.setattr(engine, "_ingest_messages_transaction", classified)
    monkeypatch.setattr(engine, "_host_uid_count", counted_delta)
    tracked("update_metadata_json")
    tracked("write_metadata_json")
    locker = sqlite3.connect(store.db_path)
    locker.execute("BEGIN IMMEDIATE")
    try:
        engine.on_session_end("S", host)
    finally:
        store._conn.set_trace_callback(None)
        locker.rollback()
        locker.close()
    if not store._ingest_prelock:
        assert fallback == [True] and len(counted) == 1
    else:
        # #2293: an already stored view needs no write, so the lazy attempt never meets the held lock and never
        # falls back; nothing below may differ from the eager shadow's outcome.
        assert fallback == [] and counted == []
        counted = [({}, {}, {})]
    delta, previous, current = counted[0]
    assert delta.get("errors", 0) == 0
    assert current.get("errors", 0) == previous.get("errors", 0)
    assert not any("LCM host-uid shadow failed" in record.getMessage() for record in caplog.records)
    assert not writes and not any(sql.lstrip().upper().startswith("BEGIN") for sql in statements)
    assert store.read_metadata_json(HOST_UID_COUNTER_KEY) == before
    assert engine._pending_session_tails == []
    assert [row["content"] for row in store.get_session_messages("S")] == ["seed", "seed reply"]
    assert dict(engine._host_uid_counters) == counters_before  # the same in both modes


def test_read_only_backfill_plan_falls_back_to_anchor_disabled_tail(ingest_case, monkeypatch):
    """A2: a frozen decision cannot rely on a backfill the pass cannot persist."""
    engine, seed, host = ingest_case
    store, plans, backfills, observations = engine._store, [], [], []
    prematch, capture = engine._identity_anchor_prematch, engine._host_uid_capture
    observe = engine._identity_anchor_observe_recovery

    def needs_backfill(*args, **kwargs):
        plan = prematch(*args, **kwargs)
        assert store.get(seed)["observed_at"] is None
        assert not any(plan.get(key) for key in ("relations", "ws", "carry"))
        plan["backfill"].append((seed, 10.))
        backfills.append(list(plan["backfill"]))
        return plan

    def captured(*args, **kwargs):
        if getattr(engine, "_ingest_read_only", None) is not None:
            plans.append(args[4])
        return capture(*args, **kwargs)

    def observed():
        if getattr(engine, "_ingest_read_only", None) is not None:
            observations.append(True)
        return observe()

    monkeypatch.setattr(engine, "_identity_anchor_prematch", needs_backfill)
    monkeypatch.setattr(engine, "_host_uid_capture", captured)
    monkeypatch.setattr(engine, "_identity_anchor_observe_recovery", observed)
    locker = sqlite3.connect(store.db_path)
    locker.execute("BEGIN IMMEDIATE")
    try:
        # The same fixture/view without the anchor is the ordered-prefix baseline.
        with monkeypatch.context() as patch:
            patch.setenv("LCM_IDENTITY_ANCHOR", "off")
            engine.on_session_end("S", copy.deepcopy(host))
        assert len(engine._pending_session_tails) == 1
        expected = copy.deepcopy(engine._pending_session_tails[0]["messages"])
        engine._pending_session_tails.clear()
        plans.clear()
        observations.clear()
        engine.on_session_end("S", copy.deepcopy(host))
        assert backfills == [[(seed, 10.)]]
        assert plans == [None]
        assert observations == [True]
        assert len(engine._pending_session_tails) == 1
        assert engine._pending_session_tails[0]["messages"] == expected
    finally:
        locker.rollback()
        locker.close()


@pytest.mark.parametrize("backfill", [False, True])
@pytest.mark.parametrize("fresh_ts", [10.5, 13.0])
def test_read_only_replay_plan_keeps_its_replayed_rows(tmp_path, monkeypatch, fresh_ts, backfill):
    """#2082: a plan that replays tail rows keeps main's frozen tail; dropping it froze them as new."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "shadow")
    monkeypatch.setenv("LCM_IDENTITY_ANCHOR", "on")
    _state_db(tmp_path, [("S", None, None)])
    engine = _engine(tmp_path)
    plans, prematch = [], engine._identity_anchor_prematch

    def spy(*args, **kwargs):
        plan = prematch(*args, **kwargs)
        if getattr(engine, "_ingest_read_only", None) is not None:
            assert not plan["relations"] and not plan.get("ws")
            if backfill:  # A real backfill plan usually replays tail rows too.
                plan["backfill"].append((engine._store.get_session_messages("S")[0]["store_id"], 10.))
            plans.append((bool(plan["carry"]), bool(plan["backfill"])))
        return plan

    monkeypatch.setattr(engine, "_identity_anchor_prematch", spy)
    try:
        rows = [_m("user", "alpha", 10., "a-uid"), _m("assistant", "beta", 11., "b-uid"), _m("user", "gamma", 12., "c-uid")]
        engine.ingest(rows)
        engine.on_session_start("S", platform="cli", context_length=200_000, conversation_id="conv")
        view = copy.deepcopy(rows)
        view.insert(1, _m("user", "fresh", fresh_ts, "fresh-uid"))
        locker = sqlite3.connect(engine._store.db_path)
        locker.execute("BEGIN IMMEDIATE")
        try:
            engine.on_session_end("S", view)
        finally:
            locker.rollback()
            locker.close()
        assert plans == [(True, backfill)]
        assert [m["content"] for tail in engine._pending_session_tails for m in tail["messages"]] == ["fresh"]
        engine.on_session_start("other", platform="cli", context_length=200_000, conversation_id="other")
        assert sorted(row["content"] for row in engine._store.get_session_messages("S")) == ["alpha", "beta", "fresh", "gamma"]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("backfill", [False, True])
def test_read_only_version_rewind_keeps_an_in_place_edit(tmp_path, monkeypatch, backfill):
    """#2082: a plan the R6 version rewind moves back is kept; dropping it lost the host's in-place edit."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "shadow")
    monkeypatch.setenv("LCM_IDENTITY_ANCHOR", "on")
    _state_db(tmp_path, [("S", None, None)])
    engine = _engine(tmp_path)
    rewinds, prematch, rewind = [], engine._identity_anchor_prematch, engine._identity_anchor_version_rewind

    def spy(*args, **kwargs):
        plan = prematch(*args, **kwargs)
        if backfill and getattr(engine, "_ingest_read_only", None) is not None:
            # A placeholder pair (alpha is stamped already): the deferral check reads only that backfill is non-empty.
            plan["backfill"].append((engine._store.get_session_messages("S")[0]["store_id"], 10.))
        return plan

    def rewind_spy(messages, plan):
        cursor = plan["cursor"]
        rewind(messages, plan)
        if getattr(engine, "_ingest_read_only", None) is not None:
            rewinds.append((cursor, plan["cursor"]))

    monkeypatch.setattr(engine, "_identity_anchor_prematch", spy)
    monkeypatch.setattr(engine, "_identity_anchor_version_rewind", rewind_spy)
    try:
        rows = [_m("user", "alpha", 10., "a-uid"), _m("assistant", "beta", 11., "b-uid"), _m("user", "gamma")]
        engine.ingest(rows)
        rows[2]["content"] = "gamma edited"  # The host rewrites the stored, unstamped user row in place.
        locker = sqlite3.connect(engine._store.db_path)
        locker.execute("BEGIN IMMEDIATE")
        try:
            engine.on_session_end("S", rows)
        finally:
            locker.rollback()
            locker.close()
        assert rewinds == [(3, 2)]
        assert [m["content"] for tail in engine._pending_session_tails for m in tail["messages"]] == ["gamma edited"]
        engine.on_session_start("other", platform="cli", context_length=200_000, conversation_id="other")
        stored = sorted(row["content"] for row in engine._store.get_session_messages("S"))
        assert stored == ["alpha", "beta", "gamma", "gamma edited"]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("fail_committing_attempt", [False, True])
def test_prematch_failure_is_counted_only_after_commit(ingest_case, monkeypatch, fail_committing_attempt):
    """A3: the callback of the BUSY-aborted attempt must never be published."""
    engine, _seed, host = ingest_case
    engine.ingest(host[:2])
    host = [{**host[0], "content": "changed seed"}, *host[1:]]
    prematch, append = engine._identity_anchor_prematch, engine._store._append_protected_batch
    matches, inserts, recorded = [], [], []
    record = engine._record_ingest_failure

    def matched(messages, identities, cursor, audit_from, **kwargs):
        assert audit_from is not None  # This is the failure-recording audit path.
        matches.append(True)
        if len(matches) == 1 or fail_committing_attempt:
            raise RuntimeError("injected pre-match failure")
        return prematch(messages, identities, cursor, audit_from, **kwargs)

    def appended(*args, **kwargs):
        inserts.append(True)
        result = append(*args, **kwargs)
        if len(inserts) == 1:
            error = sqlite3.OperationalError("injected busy snapshot")
            error.sqlite_errorcode = sqlite3.SQLITE_BUSY_SNAPSHOT
            raise error
        return result

    def recorded_failure(where, error):
        assert not engine._store._conn.in_transaction
        recorded.append(where)
        return record(where, error)

    monkeypatch.setattr(engine, "_identity_anchor_prematch", matched)
    monkeypatch.setattr(engine._store, "_append_protected_batch", appended)
    monkeypatch.setattr(engine, "_record_ingest_failure", recorded_failure)
    engine._ingest_messages(host)
    # #1815: the first attempt's pre-match fault rolls back and classifies again before any insert, so three
    # pre-matches run for the two attempts that insert (the second of which is BUSY-aborted).
    assert (len(matches), len(inserts)) == (3, 2)
    assert recorded == (["identity-anchor pre-match"] if fail_committing_attempt else [])
    assert engine._ingest_failure_count == int(fail_committing_attempt)


@pytest.mark.parametrize("rollback", [False, True])
def test_other_thread_evidence_never_joins_foreground_owner(ingest_case, rollback):
    """A5 lock-in: B has neither A's context ownership nor A's savepoint name."""
    engine, _seed, _host = ingest_case
    store, attempted, done = engine._store, threading.Event(), threading.Event()
    statements, errors, ownership, refused = [], [], [], []

    def writer():
        try:
            ownership.append(store._transaction_owner.owns_connection(store._conn))
            engine._host_uid_count(Counter(errors=1))
            ownership.append(store._transaction_owner.owns_connection(store._conn))
            attempted.set()
            with engine._ingest_evidence():
                store.write_metadata_json(["other-thread-evidence"], "true")
        except sqlite3.Error:
            refused.append(True)  # Refusal is also safe; no write may join A's transaction.
        except BaseException as exc:
            errors.append(exc)
        finally:
            done.set()

    thread = threading.Thread(target=writer)
    store._conn.set_trace_callback(lambda sql: statements.append((threading.get_ident(), sql)))
    try:
        with pytest.raises(Crash) if rollback else nullcontext():
            with store.ingest_atomic():
                store.write_metadata_json(["foreground-owner-probe"], "true")
                thread.start()
                assert attempted.wait(2)
                assert not done.wait(.05) or refused
                assert store._conn.execute("SELECT 1 FROM metadata WHERE key='other-thread-evidence'").fetchone() is None
                if rollback:
                    raise Crash()
    finally:
        thread.join(6)
        store._conn.set_trace_callback(None)
    assert done.is_set() and not thread.is_alive() and not errors
    assert ownership == [False, False]
    worker_sql = [sql for ident, sql in statements if ident == thread.ident]
    assert not any(sql.startswith("SAVEPOINT lcm_ingest") for sql in worker_sql)
    writes = [index for index, (ident, sql) in enumerate(statements)
              if ident == thread.ident and "INSERT INTO metadata" in sql]
    terminal = next(index for index, (_ident, sql) in enumerate(statements)
                    if sql == ("ROLLBACK" if rollback else "COMMIT"))
    assert all(index > terminal for index in writes)
    assert store.read_metadata_json("other-thread-evidence") is True or not writes


def test_nested_snapshot_retry_runs_once_per_classification(ingest_case, monkeypatch):
    """A6 lock-in: the append helper delegates BUSY_SNAPSHOT to the outer owner."""
    import hermes_lcm.store as store_module

    engine, _seed, host = ingest_case
    retry, classify = store_module._run_sqlite_write_with_snapshot_retry, engine._capture_host_rewrites
    classifications, runs = [], []

    def classified(messages):
        classifications.append(True)
        return classify(messages)

    def nested_retry(conn, operation, **kwargs):
        def busy_once():
            runs.append(len(classifications))
            if len(runs) == 1:
                error = sqlite3.OperationalError("injected busy snapshot")
                error.sqlite_errorcode = sqlite3.SQLITE_BUSY_SNAPSHOT
                raise error
            return operation()
        return retry(conn, busy_once, **kwargs)

    monkeypatch.setattr(engine, "_capture_host_rewrites", classified)
    monkeypatch.setattr(store_module, "_run_sqlite_write_with_snapshot_retry", nested_retry)
    engine._ingest_messages(host)
    assert len(classifications) == 2 and runs == [1, 2]
    assert [row["content"] for row in engine._store.get_session_messages("S")] == ["seed", "seed reply", "fresh"]


def test_refused_nested_ingest_preserves_outer_attempt_state(ingest_case, monkeypatch):
    """A11: enter through the classifier while the real foreground owner is open."""
    engine, _seed, host = ingest_case
    classify, seen = engine._capture_host_rewrites, []

    def classified(messages):
        pending = engine._pending_ingest_frontier
        published = copy.deepcopy(vars(engine._frontier))
        memory = dict(engine.__dict__)
        assert engine._store._transaction_owner.owns_connection(engine._store._conn)
        with pytest.raises(_SqliteSavepointError, match="Foreground ingest cannot join an enclosing transaction"):
            engine._ingest_messages([_m("user", "nested", 30.)])
        assert engine._pending_ingest_frontier is pending
        assert vars(engine._frontier) == published
        assert engine.__dict__.keys() == memory.keys()
        assert all(engine.__dict__[name] is value for name, value in memory.items())
        seen.append(True)
        return classify(messages)

    monkeypatch.setattr(engine, "_capture_host_rewrites", classified)
    engine._ingest_messages(host)
    assert seen == [True]
    assert [row["content"] for row in engine._store.get_session_messages("S")] == ["seed", "seed reply", "fresh"]


def test_batched_negative_relation_probe_is_cached_inside_a_transaction(tmp_path):
    engine = _engine(tmp_path)
    store, statements = engine._store, []
    try:
        with store.atomic(immediate=True):
            store._conn.set_trace_callback(statements.append)
            try:
                assert store.get_carried_stamp_ids([1], batched=True) == set()
                assert store.get_carried_stamp_ids([1], batched=True) == set()
                assert store._memory_relation_connections[store._conn] is False
            finally:
                store._conn.set_trace_callback(None)
        assert sum("sqlite_master" in sql for sql in statements) == 1
    finally:
        engine.shutdown()


def test_profiled_assembly_scenarios_persist_placeholder_counts_back_to_back(tmp_path, monkeypatch):
    from tests.behaviour import assembly_trace_harness as harness

    setup, databases = harness.setup, []

    def without_prior_counts(engine, *args):
        result = setup(engine, *args)
        keys = engine._ignored_placeholder_count_metadata_keys()
        databases.append((engine._store.db_path, keys))
        engine._store._conn.executemany("DELETE FROM metadata WHERE key=?", [(key,) for key in keys])
        engine._store._conn.commit()
        return result

    monkeypatch.setattr(harness, "setup", without_prior_counts)
    for name in ("stub-first", "compress-scaffold"):
        case = next(case for case in harness.SCENARIOS if case.name == name)
        events = harness.observe(case, tmp_path / name)
        assert not any("ignored placeholder count metadata write failed" in event for event in events)
        database, keys = databases[-1]
        assert keys
        with sqlite3.connect(database) as reader:
            for key in keys:
                row = reader.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
                assert row is not None and isinstance(json.loads(row[0]), dict)


def test_ingest_outcome_snapshot_excludes_diagnostic_attribution(ingest_case, tmp_path):
    from tests.behaviour import ingest_trace_harness as harness

    engine, _seed, host = ingest_case
    canonical = harness.IngestCanonical(tmp_path, host)
    before = harness.snapshot(engine, canonical)
    assert "_last_ingest_attribution" not in before
    engine._last_ingest_attribution = dict(lock_hold_ms=999, rows_written=999, bytes_written=999, busy_snapshot_retry=True)
    assert harness.snapshot(engine, canonical) == before


def test_begin_waits_for_a_writer_within_the_existing_budget(ingest_case):
    engine, seed, host = ingest_case
    store, ready, attempted, released, errors = engine._store, threading.Event(), threading.Event(), threading.Event(), []
    assert store._conn.execute("PRAGMA busy_timeout").fetchone()[0] == 30_000

    def writer():
        try:
            with sqlite3.connect(store.db_path) as holder:
                holder.execute("BEGIN IMMEDIATE")
                ready.set()
                assert attempted.wait(2)
                released.wait(.05)  # Hold through BEGIN's admission, well below the 30s budget.
        except BaseException as exc:
            errors.append(exc)
        finally:
            released.set()

    thread = threading.Thread(target=writer)
    thread.start()
    assert ready.wait(2)
    store._conn.set_trace_callback(lambda sql: attempted.set() if sql == "BEGIN IMMEDIATE" else None)
    try:
        assert replay_fields(engine._ingest_messages(host)) == replay_fields(host)
    finally:
        store._conn.set_trace_callback(None)
        thread.join(3)
    assert released.is_set() and not errors and engine._ingest_failure_count == 0
    assert engine._last_ingest_attribution["busy_snapshot_retry"] is False
    assert [row["content"] for row in store.get_session_messages("S")] == ["seed", "seed reply", "fresh"]


def _rekey_fault_case(fixture_engine, monkeypatch, caplog, fault):
    from pathlib import Path
    from tests.p1_gate import prepare_rekey_case

    root = Path(fixture_engine._hermes_home) / "rekey"
    root.mkdir()
    host, view, expected = prepare_rekey_case(root, "field_chain_replace")
    engine = host.engine
    before = durable(engine)
    fired = []

    def fire(point):
        if not fired:
            fired.append(point)
            raise (Crash if fault == "crash" else sqlite3.OperationalError)("injected re-key fault")

    try:
        with monkeypatch.context() as patch:
            install_former_commit_faults(engine, patch.setattr, "m", fire)
            if fault == "crash":
                with pytest.raises(Crash):
                    engine._ingest_messages(view)
                assert durable(engine) == before
            else:
                engine.ingest(view)
                assert engine._ingest_failure_count == 0
                assert "re-key failed" in caplog.text
        assert fired == ["m"]
        engine.ingest(view)
        engine.ingest(view)
        outcome = store_outcome(engine._store._conn, expected)
        record(dict(family="former_commit", boundary="m", fault=fault), outcome, engine)
        assert outcome["loss"] == outcome["silent"] == 0, outcome
    finally:
        host.close()


def test_overlapping_ingests_on_one_engine_isolate_pending_frontier(ingest_case, monkeypatch):
    """#2073: a second thread entering _ingest_messages waits for the write lock before touching _pending_ingest_frontier."""
    engine, _seed, host = ingest_case
    later = [*host, _m("assistant", "fresh reply", 21., "fresh-reply-uid")]
    append = engine._store._append_protected_batch
    first_in_append = threading.Event()
    second_started = threading.Event()
    errors = []

    def second_ingest():
        try:
            second_started.set()
            engine._ingest_messages(later)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=second_ingest)

    def slow_append(*args, **kwargs):
        result = append(*args, **kwargs)
        if not first_in_append.is_set():
            first_in_append.set()
            thread.start()
            assert second_started.wait(2)
            # Give the second thread a window to reach _ingest_messages while the first still holds the transaction.
            threading.Event().wait(0.05)
        return result

    monkeypatch.setattr(engine._store, "_append_protected_batch", slow_append)
    try:
        engine._ingest_messages(host)
    finally:
        thread.join(5)
    assert not thread.is_alive() and not errors
    assert [row["content"] for row in engine._store.get_session_messages("S")] == [
        "seed", "seed reply", "fresh", "fresh reply"
    ]
    assert engine._ingest_cursor == len(later)
    assert engine._frontier.cursor == len(later)
    assert getattr(engine, "_pending_ingest_frontier", None) is None
