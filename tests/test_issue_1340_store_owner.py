"""#1340: engine bindings respect storage ownership before SQLite writes."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sqlite3
import sys
from types import ModuleType, SimpleNamespace

import pytest

from hermes_lcm import db_bootstrap, store, store_owner, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.store_owner import STAMP_KEY, StoreOwnerRefused, StoreOwnerUnverified, read_stamp
from tests.invariants.test_issue_2152_lazy_storage import preflight  # noqa: F401
from tests.timing_helpers import ContentionProbe


@pytest.fixture
def profiles(tmp_path, monkeypatch):
    constants = ModuleType("hermes_constants")
    constants.profile_name_for_home = lambda home: Path(home).name
    monkeypatch.setitem(sys.modules, "hermes_constants", constants)
    active = SimpleNamespace(name="default")
    host = ModuleType("hermes_cli.profiles")
    host.current_profile_name = lambda *, default: active.name or default
    monkeypatch.setitem(sys.modules, "hermes_cli.profiles", host)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LCM_FTS_INTEGRITY_CHECK_INTERVAL_HOURS", "-1")
    return active


@pytest.fixture
def bind(tmp_path, profiles):
    engines = []

    def make(home="owner", db=None, shared=False):
        engine = LCMEngine(
            config=LCMConfig(database_path=str(db) if db else "", allow_shared_database=shared,
                             embeddings_enabled=False),
            hermes_home=str(tmp_path / home) if home else "",
        )
        engines.append(engine)
        return engine

    yield make
    for engine in reversed(engines):
        engine.shutdown()


def stamped_file(path, stamp=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT)")
        if stamp is not None:
            connection.execute("INSERT INTO metadata VALUES(?, ?)", (STAMP_KEY, stamp))
    return path


def trace_open(monkeypatch):
    connect, put, hold = sqlite3.connect, store.put_store_on_host_list, store.hold_store_locks
    calls = SimpleNamespace(connect=[], put=[], hold=[])

    def record(target, events):
        def spy(*args, **kwargs):
            events.append((args, kwargs))
            return target(*args, **kwargs)
        return spy

    monkeypatch.setattr(sqlite3, "connect", record(connect, calls.connect))
    monkeypatch.setattr(store, "put_store_on_host_list", record(put, calls.put))
    monkeypatch.setattr(store, "hold_store_locks", record(hold, calls.hold))
    return calls


@pytest.mark.parametrize(("kind", "existing", "stamp", "shared", "decision", "new_stamp"), [
    ("home", True, "previous", False, "own-path", "owner"),  # D1
    ("own-explicit", True, "previous", True, "own-path", "owner"),
    ("explicit", True, "previous", True, "shared", "previous"),  # D2
    ("explicit", False, None, True, "shared", None),
    ("explicit", False, None, False, "new", None),  # D4
    ("fallback", False, None, False, "new", None),
    ("explicit", True, None, False, "unstamped", None),  # D5
    ("explicit", True, "owner", False, "stamp-match", "owner"),  # D6
])
def test_accepted_table(tmp_path, bind, monkeypatch, caplog, kind, existing, stamp, shared, decision, new_stamp):
    folder = {"home": "owner", "own-explicit": "owner", "explicit": "outside", "fallback": ".hermes"}[kind]
    path = tmp_path / folder / "lcm.db"
    if existing:
        stamped_file(path, stamp)
    calls = trace_open(monkeypatch)
    engine = bind("" if kind == "fallback" else "owner", path if "explicit" in kind else None, shared)
    identity = engine.get_runtime_identity()["database_owner"]
    assert identity["decision"] == decision
    assert identity["stamp_status"] == ("written" if stamp != new_stamp else "none")
    assert read_stamp(engine._store.connection) == new_stamp
    if new_stamp:
        assert tuple(engine._store.connection.execute(
            "SELECT value, typeof(value) FROM metadata WHERE key = ?", (STAMP_KEY,),
        ).fetchone()) == (new_stamp, "text")
    assert len(calls.put) == 2 and len(calls.hold) == 1
    probes = [args[0] for args, _ in calls.connect if str(args[0]).endswith("?mode=ro")]
    assert probes == ([path.as_uri() + "?mode=ro"] if decision in {"unstamped", "stamp-match"} else [])
    assert ("re-stamped" in caplog.text) == (decision == "own-path" and stamp is not None and stamp != new_stamp)
    warnings = [record for record in caplog.records if "will not claim it" in record.message]
    assert [record.levelname for record in warnings] == (["WARNING"] if decision == "unstamped" else [])


def test_cold_foreign_refusal_is_cached_before_registration(tmp_path, bind, monkeypatch, caplog):
    path = stamped_file(tmp_path / "foreign #?.db", "other")
    calls = trace_open(monkeypatch)
    engine = bind(db=path)
    with pytest.raises(StoreOwnerRefused, match="foreign") as error:
        engine.on_session_start("s")
    assert calls.connect == [((path.as_uri() + "?mode=ro",), {"uri": True, "timeout": 5.0})]
    assert not calls.put and not calls.hold
    assert engine.ingest([{"role": "user", "content": "refused"}]) is None
    assert engine.should_compress(10_000) is False
    with pytest.raises(StoreOwnerRefused):
        engine.compress([{"role": "user", "content": "refused"}])
    identity = engine.get_runtime_identity()["database_owner"]
    assert identity == {"decision": "foreign", "stamp": "other", "stamp_status": "none", "profile": "owner",
                        "path_owner": False, "shared_allowed": False, "refusal": str(error.value)}
    assert len(calls.connect) == 1
    assert sum("refused database" in record.message for record in caplog.records) == 1


@pytest.mark.parametrize("stage", ["stat", "read"])
def test_unverified_is_retryable(tmp_path, bind, monkeypatch, caplog, stage):
    path = stamped_file(tmp_path / "external.db", "owner")
    calls = trace_open(monkeypatch)
    engine = bind(db=path)
    real_stat, real_read = store_owner.os.stat, store_owner.read_stamp

    def stat(name, *args, **kwargs):
        if name == str(path):
            raise PermissionError("stat failure")
        return real_stat(name, *args, **kwargs)

    def fail_read(connection):
        raise sqlite3.OperationalError("read failure")

    with monkeypatch.context() as inject:
        if stage == "stat":
            inject.setattr(store_owner.os, "stat", stat)
        else:
            inject.setattr(store_owner, "read_stamp", fail_read)
        with pytest.raises(StoreOwnerUnverified):
            engine._ensure_storage()
        assert engine.get_runtime_identity()["database_owner"]["decision"] == "unverified"
        assert len(calls.connect) == (0 if stage == "stat" else 2)
        assert not calls.put and not calls.hold
    assert engine.get_runtime_identity()["database_owner"]["decision"] == "stamp-match"
    assert sum("refused database" in record.message for record in caplog.records) == 1
    assert store_owner.read_stamp is real_read


def test_refusal_warning_once_per_decision(tmp_path, bind, monkeypatch, caplog):
    path = stamped_file(tmp_path / "external.db", "other")
    engine = bind(db=path)

    def fail_read(connection):
        raise sqlite3.OperationalError("read failure")

    with monkeypatch.context() as inject:
        inject.setattr(store_owner, "read_stamp", fail_read)
        with pytest.raises(StoreOwnerUnverified):
            engine._ensure_storage()
    key = engine._storage_owner.key

    with pytest.raises(StoreOwnerRefused, match="foreign ownership"):
        engine._ensure_storage()
    assert engine._storage_owner.key == key
    with pytest.raises(StoreOwnerRefused, match="foreign ownership"):
        engine._ensure_storage()
    first, second = [record.message for record in caplog.records if "refused database" in record.message]
    assert "unverified ownership" in first
    assert "foreign ownership" in second


def test_legacy_warning_once_and_no_claim(tmp_path, bind, caplog):
    path = tmp_path / "outside.db"
    with closing(sqlite3.connect(path)):
        pass  # Existing store with no metadata table is also unstamped.
    for home in ("visitor", "owner"):
        engine = bind(home, path)
        assert engine.get_runtime_identity()["database_owner"]["decision"] == "unstamped"
        assert read_stamp(engine._store.connection) is None
        engine.shutdown()
    assert caplog.text.count("will not claim it") == 1


def test_visitor_opens_new_explicit_store_before_creator_finishes(tmp_path, bind, monkeypatch):
    path = tmp_path / "outside" / "lcm.db"
    path.parent.mkdir()
    creator, visitor = bind("owner", path), bind("visitor", path)
    init_db = store.MessageStore._init_db

    def interleave(message_store):
        init_db(message_store)
        if message_store._hermes_home == str(tmp_path / "owner"):
            # The creator has committed its schema and has yet to call finish.
            visitor.on_session_start("visitor-session")
            visitor.ingest([{"role": "user", "content": "visitor row"}])

    monkeypatch.setattr(store.MessageStore, "_init_db", interleave)
    creator.on_session_start("creator-session")
    creator.ingest([{"role": "user", "content": "creator row"}])

    for engine, decision in ((creator, "new"), (visitor, "unstamped")):
        assert engine._storage_ready
        ownership = engine.get_runtime_identity()["database_owner"]
        assert ownership["decision"] == decision
        assert not ownership["refusal"]
    connection = creator._store.connection
    rows = connection.execute("SELECT session_id, content FROM messages ORDER BY store_id").fetchall()
    assert [tuple(row) for row in rows] == [("visitor-session", "visitor row"), ("creator-session", "creator row")]
    assert read_stamp(connection) is None


def test_warm_recheck_of_new_explicit_store_warns_once(tmp_path, bind, caplog):
    engine = bind(db=tmp_path / "external.db")
    engine.on_session_start("first")
    assert engine.get_runtime_identity()["database_owner"]["decision"] == "new"
    original = engine._store

    engine.on_session_start("second", hermes_home=str(tmp_path / "owner"))

    assert engine._store is original
    assert engine.get_runtime_identity()["database_owner"]["decision"] == "unstamped"
    assert caplog.text.count("will not claim it") == 1


def test_finish_keeps_non_owner_store_open_with_stamp_faults(tmp_path, monkeypatch, profiles):
    def busy(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    for existing, decision in ((False, "new"), (True, "unstamped")):
        path = tmp_path / f"{decision}.db"
        if existing:
            stamped_file(path)
        guard = store_owner.StoreGuard(str(path), str(tmp_path / "owner"), False)
        guard(str(path))
        assert guard.decision == decision
        message_store = store.MessageStore(path)
        try:
            connection = message_store.connection
            with monkeypatch.context() as inject:
                inject.setattr(store_owner, "read_stamp", busy)
                inject.setattr(store_owner, "_write_stamp", busy)
                guard.finish(message_store)
            assert message_store.connection is connection
            assert connection.execute("SELECT value FROM metadata WHERE key = ?", (STAMP_KEY,)).fetchone() is None
            assert not guard.refusal
            assert guard.stamp_status == "none"
        finally:
            message_store.close()


@pytest.mark.parametrize("pending", [False, True])
def test_warm_rebind_detaches_old_store_and_preserves_pending_tail(tmp_path, bind, monkeypatch, pending):
    path = stamped_file(tmp_path / "external.db", "owner")
    engine = bind(db=path)
    engine.on_session_start("old", hermes_home=str(tmp_path / "owner"))
    original = engine._store
    lock_record = original._file_locks
    if pending:
        engine._pending_session_tails.append({"store": original, "session_id": "old", "messages": []})

        def busy(_tail):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(engine, "_match_pending_tail", busy)
    calls = trace_open(monkeypatch)
    with pytest.raises(StoreOwnerRefused):
        engine.on_session_start("foreign", hermes_home=str(tmp_path / "visitor"))
    assert not any(str(args[0]).endswith("?mode=ro") for args, _ in calls.connect)
    assert not calls.put and not calls.hold
    assert all(engine.__dict__[name] is None for name in (*engine._CLOSING_ORDER, "_assertion_extractor"))
    assert not engine._storage_ready and not engine.current_session_id
    assert (original.connection is not None) == pending
    if pending:
        assert engine._pending_session_tails[0]["store"] is original
        monkeypatch.setattr(engine, "_match_pending_tail", lambda _tail: (0, 0, None, "no_ledger", "end", 0))
        engine._retry_session_end_tails()
        assert not engine._pending_session_tails
    assert original.connection is None
    assert not any(held is lock_record for held in db_bootstrap._store_locks)
    engine.on_session_start("back", hermes_home=str(tmp_path / "owner"))
    engine.ingest([{"role": "user", "content": "owner returned"}])
    assert engine._store is not original and engine._store.get_session_count("back") == 1


@pytest.mark.parametrize("first", ["default", "visitor"])
def test_empty_home_is_rechecked_when_host_routes_again(tmp_path, bind, profiles, monkeypatch, first):
    stamped_file(tmp_path / ".hermes" / "lcm.db", "default")
    engine = bind("")
    profiles.name = first
    if first == "default":
        engine.on_session_start("owner")
        calls = trace_open(monkeypatch)
        profiles.name = "visitor"
        with pytest.raises(StoreOwnerRefused):
            engine.on_session_start("visitor", hermes_home="")
        assert not any(str(args[0]).endswith("?mode=ro") for args, _ in calls.connect)
        assert not calls.put and not calls.hold
    else:
        with pytest.raises(StoreOwnerRefused):
            engine.on_session_start("visitor")
    profiles.name = "default"
    engine.on_session_start("owner-return", hermes_home="")
    assert engine._hermes_home == ""
    assert engine.get_runtime_identity()["database_owner"]["decision"] == "stamp-match"
    profiles.name = None
    with pytest.raises(StoreOwnerRefused, match="opener profile: unknown"):
        engine.on_session_start("unknown")


def test_empty_session_home_does_not_replace_captured_home(tmp_path, bind):
    engine = bind()
    engine.on_session_start("first")
    prior_store = engine._store
    engine.on_session_start("second", hermes_home="")
    assert engine._hermes_home == str(tmp_path / "owner")
    assert engine._store is prior_store


def test_warm_rebind_does_not_block_lazy_reads_while_waiting_for_store_writer(tmp_path, bind):
    engine = bind(db=tmp_path / "shared.db", shared=True)
    original = engine._store
    writer = ContentionProbe(original._write_lock)
    original._write_lock = writer
    with ThreadPoolExecutor(max_workers=1) as pool:
        with writer:
            future = pool.submit(engine._rebind_storage_for_home, str(tmp_path / "visitor"))
            assert writer.contended.wait(5)
            can_read = engine._storage_lock.acquire(timeout=1)
            if can_read:
                try:
                    assert engine._store is original
                finally:
                    engine._storage_lock.release()
        assert future.result(timeout=5)
    assert can_read, "the rebind held the storage lock while waiting for the active writer"


@pytest.mark.parametrize("foreign", [True, False])
def test_default_path_symlink_is_decided_by_stamp(tmp_path, bind, foreign):
    target = stamped_file(tmp_path / "external.db", "visitor" if foreign else "owner")
    home = tmp_path / "owner"
    home.mkdir()
    (home / "lcm.db").symlink_to(target)
    engine = bind()
    identity = engine.get_runtime_identity()["database_owner"]
    assert not identity["path_owner"]
    assert identity["decision"] == ("foreign" if foreign else "stamp-match")


def test_failed_path_owner_stamp_write_is_best_effort_and_retries(bind, monkeypatch):
    engine = bind()
    write = store_owner._write_stamp

    def denied(connection, profile):
        connection.set_authorizer(lambda action, *_: sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_INSERT
                                  else sqlite3.SQLITE_OK)
        try:
            return write(connection, profile)
        finally:
            connection.set_authorizer(None)

    with monkeypatch.context() as inject:
        inject.setattr(store_owner, "_write_stamp", denied)
        first = engine.get_runtime_identity()["database_owner"]
        assert first["decision"] == "own-path"
        assert first["stamp_status"] == "pending" and first["stamp"] is None
        assert not engine._store.connection.in_transaction
        engine.on_session_start("progress")
        engine.ingest([{"role": "user", "content": "store remains writable"}])
        assert engine._store.get_session_count("progress") == 1
    engine.shutdown()
    engine = bind()
    owner = engine.get_runtime_identity()["database_owner"]
    assert owner["stamp"] == "owner" and owner["stamp_status"] == "written"


@pytest.mark.usefixtures("preflight")
def test_registered_diagnostics_report_refusal_after_command_authorization(tmp_path, monkeypatch, profiles, request):
    import hermes_lcm

    registration = request.getfixturevalue("preflight")
    path = stamped_file(tmp_path / "explicit.db", "owner")
    monkeypatch.setenv("LCM_DATABASE_PATH", str(path))
    context = {"HERMES_SESSION_ID": "unresolved", "HERMES_SESSION_PROFILE": "foreign"}
    monkeypatch.setattr(hermes_lcm, "_session_context_value", lambda name: context.get(name, ""))
    registration.connects.clear()  # Exclude fixture setup from the dispatch trace.
    engine, registered = registration.register()
    # The tool descriptions name the store's own day (#3280): one read-only look, before any owner is checked.
    read_only = path.resolve().as_uri() + "?mode=ro"
    assert registration.connects == [read_only + "&immutable=1"]
    assert not engine._config.embeddings_enabled
    for command in ("status", "doctor"):
        assert "refused database" in registered.commands["lcm"](command)
    tool_result = json.loads(registered.tools["lcm_status"]({}))
    assert "refused database" in tool_result["error"]
    assert json.loads(tools.lcm_status({}, engine=engine))["error"] == tool_result["error"]
    context["HERMES_SESSION_PROFILE"] = "different"
    for command in ("status", "doctor"):
        assert "run it from a process launched for this profile" in registered.commands["lcm"](command)
    assert registration.connects == [read_only + "&immutable=1", read_only]
