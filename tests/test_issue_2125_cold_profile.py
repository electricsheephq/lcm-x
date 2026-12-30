"""Registered slash commands in a second profile before its first turn (#2125, @ReqX #3979)."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
from pathlib import Path
import sqlite3
import sys
import threading
import types

import pytest

import hermes_lcm
from hermes_lcm import leaf_prep
from hermes_lcm.command_auth import Decision
from tests.invariants.test_issue_2230_plugin_unload import unload_lab  # noqa: F401


def _install_profile_helper(monkeypatch, root):
    fake_profiles = types.ModuleType("hermes_cli.profiles")
    fake_profiles.get_profile_dir = lambda name: root / name
    monkeypatch.setitem(sys.modules, "hermes_cli.profiles", fake_profiles)
    host = types.ModuleType("hermes_constants")
    host.profile_name_for_home = lambda home: Path(home).name
    monkeypatch.setitem(sys.modules, "hermes_constants", host)


@pytest.fixture
def chat(unload_lab, monkeypatch, request):  # noqa: F811 - pytest injects the imported fixture
    root = unload_lab.home.parent
    _install_profile_helper(monkeypatch, root)
    if getattr(request, "param", "") == "public":
        monkeypatch.delenv("LCM_ENABLE_SLASH_COMMAND")
    monkeypatch.setenv("LCM_DATABASE_PATH", str(unload_lab.home / "launch.db"))
    prototype, ctx = unload_lab.register(profile_scoped=False)
    prototype.on_session_start("launch-session", platform="cli")
    prototype._store.append("fresh-session", {"role": "user", "content": "launch only"})
    context = {"HERMES_SESSION_ID": "fresh-session", "HERMES_SESSION_PROFILE": "session"}
    monkeypatch.setattr(hermes_lcm, "_session_context_value", lambda key: context.get(key, ""))
    home = root / "session"
    home.mkdir()
    return types.SimpleNamespace(home=home, prototype=prototype, ctx=ctx, handler=ctx.commands["lcm"],
                                 lab=unload_lab, context=context, public=getattr(request, "param", "") == "public")


def _seed(path, owner="session"):
    # The v0.34.3 tables used by the reader (store.py, dag.py, db_bootstrap.py at cb808c27).
    # In particular no optional indexes, lifecycle helper, or provenance tables are needed.
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT);
            INSERT INTO metadata VALUES('schema_version', '5');
            CREATE TABLE lcm_migration_state(step_name TEXT PRIMARY KEY, completed_at REAL NOT NULL);
            CREATE TABLE messages(
                store_id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, source TEXT DEFAULT '',
                conversation_id TEXT DEFAULT '', role TEXT NOT NULL, content TEXT, tool_call_id TEXT,
                tool_calls TEXT, tool_name TEXT, timestamp REAL NOT NULL, token_estimate INTEGER DEFAULT 0,
                pinned INTEGER DEFAULT 0, ingested_at REAL, observed_at REAL, observed_at_source TEXT,
                sender_id TEXT, sender_source TEXT);
            CREATE TABLE summary_nodes(
                node_id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, depth INTEGER NOT NULL DEFAULT 0,
                summary TEXT NOT NULL, token_count INTEGER DEFAULT 0, source_token_count INTEGER DEFAULT 0,
                source_ids TEXT NOT NULL DEFAULT '[]', source_type TEXT NOT NULL DEFAULT 'messages',
                created_at REAL NOT NULL, earliest_at REAL, latest_at REAL, expand_hint TEXT DEFAULT '');
            INSERT INTO messages(session_id, role, content, timestamp) VALUES
                ('fresh-session','user','private question',1), ('fresh-session','assistant','private answer',2),
                ('other','user','unrelated text marker',3);
            INSERT INTO summary_nodes(session_id, summary, created_at) VALUES ('fresh-session','private summary',3);
        """)
        if owner:
            db.execute("INSERT INTO metadata VALUES('profile:owner', ?)", (owner,))
        db.commit()


def _snapshot(home):
    return {p.relative_to(home): (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()) if p.is_file()
            else None for p in home.rglob("*")}


def _tables(conn):
    return conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()


@pytest.mark.parametrize("chat", ["public", "unlocked"], indirect=True)
def test_different_profile_cold_read_uses_session_store(chat):
    path = chat.home / "lcm.db"
    _seed(path, owner=None)
    before = _snapshot(chat.home)
    with closing(sqlite3.connect(path)) as db:
        tables = _tables(db)
        status = chat.handler(" STATUS ")
        doctor = chat.handler("doctor")
        assert _tables(db) == tables
    assert _snapshot(chat.home) == before
    assert "store_messages: 2" in status and "dag_nodes: 1" in status
    assert "messages_total: 3" in doctor and "partial" in doctor
    assert "unavailable" in status and "compression_count: 0" not in status
    hidden = ("launch only", "private", "unrelated text marker", "fresh-session")
    assert not any(word in status + doctor for word in hidden)
    if chat.public:
        assert str(chat.home) not in status + doctor
        assert "remaining checks" in doctor
    else:
        assert status.endswith(f"\nstore: {path}")


@pytest.mark.parametrize("chat", ["public", "unlocked"], indirect=True)
def test_no_database_creates_nothing(chat):
    assert chat.handler("status") == "This profile has no LCM-X database yet."
    assert list(chat.home.iterdir()) == []
    (chat.home / ".env").write_text("LCM_DATABASE_PATH=" + str(chat.home / "missing" / "data.db"))
    before = _snapshot(chat.home)
    assert chat.handler("") == "This profile has no LCM-X database yet."
    assert _snapshot(chat.home) == before


def test_cold_read_uses_target_dotenv_and_leaves_sibling_preparation(chat, monkeypatch):
    path = chat.home.parent.parent / "custom store" / "mine.db"
    _seed(path)
    (chat.home / ".env").write_text(f'export LCM_DATABASE_PATH="{path}" # target\n')
    _seed(chat.home / "lcm.db", owner="foreign")
    prototype = chat.prototype
    prototype._config.query_views_enabled = True
    prototype._config.assertions_enabled = True
    db_path = str(prototype._store.db_path)
    prep = leaf_prep._LEAF_PREP
    generation_before = prep.generation(db_path)
    merge = leaf_prep.PreparedMerge((1, 2), 0, "digest", "route", "prepared", 1, "model")
    assert prep.cache_merge(db_path, "sibling", generation_before, merge)
    monkeypatch.setattr(prototype, "clone_for_agent", lambda: pytest.fail("cold read cloned the engine"))
    before = _snapshot(chat.home.parent.parent)
    assert "store_messages: 2" in chat.handler("status")
    assert _snapshot(chat.home.parent.parent) == before
    assert prep.generation(db_path) == generation_before and prep.has_cached_merge(db_path, "sibling")


@pytest.mark.parametrize("raw_args", [
    "backup", "doctor retention", "rollups", "clean", "doctor clean", "doctor clean apply",
    "map", "future-command", "status extra",
])
def test_different_profile_cold_write_refuses_without_fallback(chat, monkeypatch, raw_args):
    _seed(chat.home / "lcm.db")
    assert "store_messages: 2" in chat.handler("status")
    before = _snapshot(chat.home)
    monkeypatch.setattr(sys.modules["hermes_cli.profiles"], "get_profile_dir", lambda _: pytest.fail("looked up home"))
    monkeypatch.setattr(chat.prototype, "clone_for_agent", lambda: pytest.fail("cloned engine"))
    assert chat.handler(raw_args) == Decision.PROFILE_MISMATCH.value
    assert _snapshot(chat.home) == before


def test_wrong_owner_scope_and_unload_cannot_read(chat):
    _seed(chat.home / "lcm.db")
    assert "store_messages: 2" in chat.handler("status")
    chat.context["HERMES_SESSION_ID"] = "launch-session"
    assert chat.handler("status") == Decision.PROFILE_MISMATCH.value
    chat.context["HERMES_SESSION_ID"] = "fresh-session"
    chat.ctx._manager.home_path = chat.lab.home
    assert chat.handler("status") == Decision.PROFILE_MISMATCH.value
    chat.ctx._manager.home_path = chat.home
    assert chat.handler("status") == Decision.PROFILE_MISMATCH.value
    chat.ctx._manager.home_path = None
    chat.ctx.unload_callbacks[0]()
    assert chat.handler("status") == Decision.PROFILE_MISMATCH.value


@pytest.mark.parametrize("kind", ["foreign", "unverified", "launch", "relative", "symlink"])
def test_unproven_database_never_discloses_counts(chat, kind):
    path = chat.home / "lcm.db"
    _seed(path)
    assert "store_messages: 2" in chat.handler("status")
    selected = chat.home.parent / "other.db"
    if kind == "launch":
        selected = chat.prototype._store.db_path
    elif kind == "relative":
        selected = "relative.db"
    else:
        _seed(selected, owner="other" if kind == "foreign" else None)
        if kind == "symlink":
            (chat.home / "linked.db").symlink_to(selected)
            selected = chat.home / "linked.db"
    (chat.home / ".env").write_text(f"LCM_DATABASE_PATH={selected}\nLCM_ALLOW_SHARED_DATABASE=true")
    assert chat.handler("status") == Decision.PROFILE_MISMATCH.value


def test_concurrent_reads_leave_live_wal_unchanged_then_real_engine_takes_over(chat, monkeypatch):
    path = chat.home / "lcm.db"
    _seed(path)
    with closing(sqlite3.connect(path)) as writer:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        writer.execute("INSERT INTO messages(session_id,role,timestamp) VALUES('fresh-session','user',4)")
        writer.commit()
        writer.execute("BEGIN IMMEDIATE")
        tables = _tables(writer)
        before = _snapshot(chat.home)
        assert Path("lcm.db-wal") in before and Path("lcm.db-shm") in before
        opened = threading.Barrier(2)
        profiles = sys.modules["hermes_cli.profiles"]
        original = profiles.get_profile_dir

        def simultaneous(*args, **kwargs):
            opened.wait(timeout=5)
            return original(*args, **kwargs)

        with monkeypatch.context() as mp, ThreadPoolExecutor(max_workers=2) as pool:
            mp.setattr(profiles, "get_profile_dir", simultaneous)
            answers = list(pool.map(chat.handler, ["", "status"]))
        assert all("store_messages: 3" in answer for answer in answers), answers
        assert _snapshot(chat.home) == before
        assert _tables(writer) == tables
        writer.rollback()
    stopped = _snapshot(chat.home)
    assert "Open this profile in Hermes" in chat.handler("status")
    assert _snapshot(chat.home) == stopped
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: chat.home)
    monkeypatch.delenv("LCM_DATABASE_PATH")
    engine, _ = chat.lab.register(manager=chat.ctx._manager, profile_scoped=False)
    engine.on_session_start("fresh-session", platform="cli")
    assert "store_messages: 3" in chat.handler("status")
    assert "compression_count:" in chat.handler("status")


def test_status_after_writer_commit_leaves_wal_files_unchanged(chat):
    path = chat.home / "lcm.db"
    _seed(path)
    with closing(sqlite3.connect(path)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("INSERT INTO messages(session_id,role,timestamp) VALUES('fresh-session','user',4)")
        writer.commit()
        before = _snapshot(chat.home)
        assert "store_messages: 3" in chat.handler("status")
        assert _snapshot(chat.home) == before


def test_key_only_chat_reports_missing_session_counts(chat):
    _seed(chat.home / "lcm.db")
    chat.context.pop("HERMES_SESSION_ID")
    chat.context["HERMES_SESSION_KEY"] = "fresh-conversation"
    status = chat.handler("status")
    assert "store_messages: unavailable" in status and "dag_nodes: unavailable" in status


def test_routed_profile_uses_its_own_host_settings(chat, monkeypatch):
    import agent

    path = chat.home / "custom.db"
    _seed(path, owner=None)
    (chat.home / "config.yaml").write_text("lcm:\n  database_path: ignored.db\n")
    scope = types.SimpleNamespace(
        serves_routed_profile=lambda: True, current_secret_scope_home=lambda: str(chat.lab.home),
        current_secret_scope=lambda: {"LCM_DATABASE_PATH": str(chat.prototype._store.db_path)},
        build_profile_secret_scope=lambda home: {"LCM_DATABASE_PATH": str(home / "custom.db")},
    )
    monkeypatch.setattr(agent, "secret_scope", scope, raising=False)
    assert "store_messages: 2" in chat.handler("status")
    scope.build_profile_secret_scope = lambda home: None
    assert chat.handler("status") == Decision.PROFILE_MISMATCH.value


def test_cold_read_does_not_initialize_optional_storage(chat, monkeypatch):
    from hermes_lcm import db_bootstrap, readonly_store
    from hermes_lcm.dag import SummaryDAG
    from hermes_lcm.store import MessageStore

    path = chat.home / "lcm.db"
    with closing(MessageStore(path)) as store, closing(SummaryDAG(path)):
        store.append("fresh-session", {"role": "user", "content": "first"})
        store.append("fresh-session", {"role": "assistant", "content": "second"})
        db_bootstrap.join_background_db_workers_for_paths([path], 2.0)
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=DELETE")
        tables = _tables(db)
        before = _snapshot(chat.home)
        prototype = chat.prototype
        prototype._config.query_views_enabled = True
        prototype._config.adaptive_retrieval_enabled = True
        prototype._config.assertions_enabled = True
        prototype._config.entities_enabled = True
        opened = []
        original = readonly_store.open_readonly_connection

        def observe(*args, **kwargs):
            conn = original(*args, **kwargs)
            opened.append(conn)
            return conn

        monkeypatch.setattr(readonly_store, "open_readonly_connection", observe)
        assert "store_messages: 2" in chat.handler("status")
        assert "messages_total: 2" in chat.handler("doctor")
        assert len(opened) == 2
        for conn in opened:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                conn.execute("SELECT 1")
        assert _tables(db) == tables
        assert _snapshot(chat.home) == before


def test_unsupported_schema_explains_how_to_open_it_without_migration(chat):
    path = chat.home / "lcm.db"
    _seed(path)
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE metadata SET value='4' WHERE key='schema_version'")
        db.commit()
    before = _snapshot(chat.home)
    assert "Open this profile in Hermes" in chat.handler("doctor")
    assert _snapshot(chat.home) == before
