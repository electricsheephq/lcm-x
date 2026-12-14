"""#3536: a damaged store tells the user what to do, and the page it names works.

On some damaged stores nothing opens, so `/lcm doctor` and the tools failed with SQLite's bare message. Hermes logs the
error of a plugin command and shows nothing. On others the doctor opened and listed "issues: none" under the damage.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sqlite3
import sys
from pathlib import Path

import pytest

from hermes_lcm.command import handle_lcm_command
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG
from hermes_lcm.diagnostics import doctor_guidance_for_check
from hermes_lcm.engine import LCMEngine
from hermes_lcm.mcp_reader import StoreReader
from hermes_lcm.store import MessageStore
from hermes_lcm.vector_store import VectorStore

PAGE = Path(__file__).resolve().parents[1] / "docs/operations/recover-damaged-store.md"
NAME = "docs/operations/recover-damaged-store.md"


def _store(path: Path, rows: int = 120) -> Path:
    store = MessageStore(path)
    for i in range(rows):
        store.append("S", {"role": "user", "content": f"garden message {i} " + "word " * 60})
    store.close()
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()
    return path


def _overwrite(path: Path, offset: int, data: bytes) -> None:
    with open(path, "r+b") as file:
        file.seek(offset)
        file.write(data)


def _unreadable(path: Path, table: str = "metadata") -> None:
    """Overwrite the first page of a table. Every opening reads ``metadata``."""
    conn = sqlite3.connect(path)
    page = conn.execute("SELECT rootpage FROM sqlite_master WHERE name = ?", (table,)).fetchone()[0]
    size = conn.execute("PRAGMA page_size").fetchone()[0]
    conn.close()
    _overwrite(path, (page - 1) * size, b"\xff" * size)


def _lost_page(path: Path) -> None:
    """One page more than the database uses: everything still works, only the integrity check finds it."""
    size = path.stat().st_size
    page = int.from_bytes(path.read_bytes()[16:18], "big")
    _overwrite(path, size, b"\0" * page)
    _overwrite(path, 28, (size // page + 1).to_bytes(4, "big"))


def _engine(path: Path) -> LCMEngine:
    return LCMEngine(config=LCMConfig(database_path=str(path), embeddings_enabled=False), hermes_home=str(path.parent))


@pytest.fixture(scope="module")
def plugin():
    """The plugin's entry file, as Hermes loads it: its handler is what runs for ``/lcm``."""
    root = PAGE.parents[2]
    spec = importlib.util.spec_from_file_location("issue_3536_plugin", root / "__init__.py", submodule_search_locations=[str(root)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    for name in [name for name in sys.modules if name.split(".")[0] == spec.name]:
        del sys.modules[name]


def _command(plugin, engine: LCMEngine):
    return plugin._make_command_handler(handle_lcm_command, engine, lambda **_kwargs: engine)


@pytest.mark.parametrize("command", ["doctor", "status", "", "backup"])
def test_a_command_on_an_unreadable_store_names_the_way_out(plugin, tmp_path, caplog, command):
    _unreadable(_store(tmp_path / "lcm.db"))
    engine = _engine(tmp_path / "lcm.db")
    try:
        answer = _command(plugin, engine)(command)
    finally:
        engine.shutdown()
    assert "malformed" in answer and str(tmp_path / "lcm.db") in answer and NAME in answer, answer
    assert "LCM-X cannot read its store" in caplog.text  # the page sends the user to the log


@pytest.mark.parametrize("tool", ["lcm_doctor", "lcm_grep"])
def test_a_tool_on_an_unreadable_store_names_the_way_out(tmp_path, caplog, tool):
    _unreadable(_store(tmp_path / "lcm.db"))
    engine = _engine(tmp_path / "lcm.db")
    try:
        answer = json.loads(engine.handle_tool_call(tool, {"query": "garden"}))["error"]
    finally:
        engine.shutdown()
    assert "malformed" in answer and NAME in answer, answer
    assert "LCM-X cannot read its store" in caplog.text


@pytest.mark.parametrize("tool", ["lcm_recall", "lcm_grep"])
def test_a_search_names_the_way_out_when_the_store_breaks_while_hermes_runs(tmp_path, monkeypatch, caplog, tool):
    """The search goes on with what it can still read, so no error reaches the engine."""
    engine = _engine(_store(tmp_path / "lcm.db", rows=3))
    engine.on_session_start("S", platform="cli", context_length=200_000)
    assert json.loads(engine.handle_tool_call(tool, {"query": "garden"}))["total_results"] > 0
    with sqlite3.connect(tmp_path / "lcm.db") as conn:
        page = conn.execute("SELECT rootpage FROM sqlite_master WHERE name = 'messages'").fetchone()[0]
        size = conn.execute("PRAGMA page_size").fetchone()[0]
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()
    _overwrite(tmp_path / "lcm.db", (page - 1) * size, b"\xff" * size)
    try:
        answer = json.loads(engine.handle_tool_call(tool, {"query": "garden"}))
    finally:
        engine.shutdown()
    said = answer["degraded_reason"] if tool == "lcm_recall" else answer["message_search_error"]
    assert "malformed" in said and NAME in said, answer
    assert "LCM-X cannot read its store" in caplog.text


def test_a_search_of_the_claude_code_reader_names_the_way_out(tmp_path):
    """Its engine is a class of its own, with only the attributes that the tools read."""
    path = _store(tmp_path / "lcm.db", rows=3)
    SummaryDAG(path).close()
    _unreadable(path, "messages")
    with sqlite3.connect(path) as writer:
        writer.execute("CREATE TABLE a_writer_has_the_store_open(x)")  # without one the reader stays offline
    reader = StoreReader(path, tmp_path, config=LCMConfig(embeddings_enabled=False))
    answer = json.loads(reader.call("lcm_grep", {"query": "garden"})[0])
    writer.close()
    assert "malformed" in answer["message_search_error"] and NAME in answer["message_search_error"], answer
    assert str(path) in answer["message_search_error"]


def test_other_database_errors_still_raise(plugin, tmp_path, monkeypatch):
    engine = _engine(_store(tmp_path / "lcm.db", rows=1))

    def locked(*_args, **_kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(engine, "_bind_storage", locked)
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        _command(plugin, engine)("doctor")
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        engine.handle_tool_call("lcm_doctor", {})


def test_the_doctor_lists_the_damage_as_an_issue(plugin, tmp_path):
    _lost_page(_store(tmp_path / "lcm.db"))
    engine = _engine(tmp_path / "lcm.db")
    try:
        text = _command(plugin, engine)("doctor")
    finally:
        engine.shutdown()
    lines = dict(line.split(": ", 1) for line in text.splitlines() if ": " in line)
    assert lines["status"] == "issues-found" and lines["sqlite_integrity"] != "ok", text
    assert "sqlite_integrity" in lines["issues"] and NAME in lines["- database_integrity"], text


@pytest.mark.parametrize("detail,expected", [
    ("*** in database main ***\nTree 6 page 1605 cell 15: Rowid 18 out of order", NAME),
    ('fts5: corruption found reading blob 2199023255553 from table "messages_fts_stem"', "/lcm doctor repair apply"),
])
def test_a_damaged_search_index_needs_only_the_repair(detail, expected):
    """Newer SQLite versions report a damaged search index in the integrity check too, after all tables."""
    for check in ({"check": "database_integrity", "detail": detail}, {"check": "sqlite_storage", "detail": {"quick_check": detail}}):
        guidance = doctor_guidance_for_check({"status": "fail", **check})
        assert expected in guidance["operator_action"], guidance
        assert (NAME in guidance["operator_action"]) == (expected == NAME), guidance


def test_the_pages_statements_rebuild_what_the_recovery_leaves_open(tmp_path):
    """Run the page's own SQL on a store with a stale index and an embedding entry without its vector."""
    path = _store(tmp_path / "lcm.db", rows=5)
    SummaryDAG(path).close()
    vectors = VectorStore(path)
    vectors.ensure_chunk_schema()
    vectors.close()
    conn = sqlite3.connect(path, isolation_level=None)
    for chunk in ("1:0", "2:0"):
        conn.execute("INSERT INTO lcm_chunk_meta(chunk_id, identity_hash, store_id) VALUES(?, 'h', 1)", (chunk,))
        conn.execute("INSERT INTO lcm_embedding_meta(embedded_id, embedded_kind, identity_hash) VALUES(?, 'summary', 'h')",
                     (chunk,))
    conn.execute("INSERT INTO lcm_chunk_vectors VALUES('1:0', 'h', x'00')")
    conn.execute("INSERT INTO lcm_embedding_vectors VALUES('1:0', 'h', x'00')")
    conn.execute("DELETE FROM messages WHERE store_id = 5")  # the newest message is lost: the counter still knows its number
    conn.execute("INSERT INTO messages_fts(messages_fts) VALUES('delete-all')")
    found = "SELECT count(*) FROM messages_fts WHERE messages_fts MATCH 'garden'"
    assert conn.execute(found).fetchone()[0] == 0
    conn.execute("CREATE TABLE lost_and_found(rootpgno, pgno, nfield, id, c0)")  # .recover makes it when something is left over
    conn.execute("INSERT INTO lost_and_found VALUES(1, 1, 1, 1, 'x')")
    conn.execute("PRAGMA writable_schema = ON")  # the second index is lost, but its inner tables came back
    assert conn.execute("DELETE FROM sqlite_master WHERE name = 'messages_fts_stem'").rowcount == 1
    conn.execute("PRAGMA writable_schema = RESET")

    statements = re.search(r"<<'SQL'\n(.*?)^SQL$", PAGE.read_text(), re.S | re.M).group(1)
    results = [conn.execute(one).fetchall() for one in statements.split(";\n") if one.strip()]

    assert results[-3:] == [[("ok",)], [("4 messages, the last number given out was 5",)], [("1 rows without a table",)]]
    assert conn.execute(found).fetchone()[0] == 4
    for table in ("lcm_chunk_meta", "lcm_embedding_meta"):
        assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 1
    conn.close()
    store = MessageStore(path)  # with those left over it would not open
    assert store.search("garden")
    assert store.connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'messages_fts_stem'").fetchone()
    store.close()


@pytest.mark.parametrize("kind", ["chunk", "embedding"])
def test_a_lost_vector_table_is_embedded_again(tmp_path, kind):
    """SQLite names the list first. So an error about the vectors says that the list is there, and the page empties it."""
    path = _store(tmp_path / "lcm.db", rows=2)
    vectors = VectorStore(path)
    vectors.ensure_chunk_schema()
    vectors.close()
    line = next(one for one in PAGE.read_text().split(";\n") if one.lstrip().startswith(f"DELETE FROM lcm_{kind}_meta"))
    conn = sqlite3.connect(path, isolation_level=None)
    conn.execute(f"DROP TABLE lcm_{kind}_vectors")
    with pytest.raises(sqlite3.OperationalError, match=f"no such table: lcm_{kind}_vectors"):
        conn.execute(line)
    conn.execute(f"DROP TABLE lcm_{kind}_meta")
    with pytest.raises(sqlite3.OperationalError, match=f"no such table: lcm_{kind}_meta"):
        conn.execute(line)
    conn.close()
    assert f'"DELETE FROM lcm_{kind}_meta;"' in PAGE.read_text()
    vectors = VectorStore(path)  # the next start makes both tables again
    vectors.ensure_chunk_schema()
    assert vectors.connection.execute(f"SELECT count(*) FROM lcm_{kind}_vectors").fetchone()[0] == 0
    vectors.close()
