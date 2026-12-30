"""I1, I5, I12. A relocated pair keeps its canonical bindings without sharing a namespace across stores."""
from contextlib import closing
from copy import deepcopy
import hashlib
import os
import shutil
import sqlite3

import pytest

from hermes_lcm import host_uid_emit
from tests.test_host_uid_emit_carry import _call
from tests.test_issue_581_582_store_complete_survival import summaries as summaries
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_3925_home_path_change import _backup_sqlite, _make_dir_link, _opened, _turn


def _home(home, view):
    home.mkdir()
    _state_db(home, [("S", None, "compression"), ("next", "S"), ("tool", "S", None, "tool"),
                     ("branch", "S", None, "cli", '{"_branched_from":"S"}'),
                     ("delegate", "S", None, "cli", '{"_delegate_from":"S"}')])
    with closing(sqlite3.connect(home / "state.db")) as db:
        db.execute("CREATE TABLE state_meta(key TEXT PRIMARY KEY, value TEXT)")
        db.execute("INSERT INTO state_meta VALUES ('store_instance_id', ?)", ("instance-" + home.name,))
        db.execute("CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id, message_uid, role, content, tool_calls)")
        db.executemany("INSERT INTO messages(session_id, message_uid, role, content) VALUES ('S',?,?,?)",
                       [(m["message_uid"], m["role"], m["content"]) for m in view])
        db.commit()


def _bindings(engine):
    return engine._store.connection.execute(
        "SELECT store_id, uid, lineage_key, kind FROM host_uid_bindings ORDER BY rowid").fetchall()


def _path_tag(home):
    return hashlib.sha256(str((home / "state.db").resolve()).encode()).hexdigest()[:16]


def _continue_chat(home, view, index, original, *, edited=False):
    """Reopen cold. Every old binding survives and only the new words may be added."""
    with _opened(home) as reader:
        key = original[0][2]
        assert reader._host_uid_lineage_key() == (key, None)
        assert reader._host_uid_lineage_key("next", require_complete=True) == (key, None)
        assert _bindings(reader) == original
        prior = reader._store.get_session_messages("S")
        extra = _turn(index, with_meta=True)
        if edited:
            assert not reader._host_uid_resolve(view[:1])
        reader.ingest(deepcopy(view + extra))
        after = reader._store.get_session_messages("S")
        assert after[:len(prior)] == prior
        added = view[:1] + extra if edited else extra
        assert [row["content"] for row in after[len(prior):]] == [row["content"] for row in added]
        bindings = _bindings(reader)
        assert bindings[:len(original)] == original
        expected = [(m["message_uid"], key, "canonical") for m in extra]
        if edited:
            expected.insert(0, (view[0]["message_uid"], key, "version"))
        assert [tuple(row[1:]) for row in bindings[len(original):]] == expected
        return bindings


@pytest.mark.parametrize("mode", ["shadow", "on"])
@pytest.mark.parametrize("instance", [False, True])
@pytest.mark.parametrize("moved", [False, True])
@pytest.mark.parametrize("repair", ["edit", "delete", "rewrite", "replace", "empty"])
def test_recognised_home_keeps_bindings_after_repair(tmp_path, monkeypatch, mode, instance, moved, repair):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    home = tmp_path / "home"
    view = _turn(1, with_meta=True) + _turn(2, with_meta=True)
    _home(home, view)
    if not instance:
        with closing(sqlite3.connect(home / "state.db")) as db:
            db.execute("DELETE FROM state_meta")
            db.commit()
    with _opened(home) as writer:
        writer.ingest(deepcopy(view))
        original = _bindings(writer)
        assert len(original) == len(view)
    if moved:
        home = home.rename(tmp_path / "moved")
        original = _continue_chat(home, view, 3, original)
        view += _turn(3, with_meta=True)

    state = home / "state.db"
    if repair == "replace":
        _backup_sqlite(state, home / "repaired")
        (home / "repaired").replace(state)
    with closing(sqlite3.connect(state)) as db:
        if repair == "edit":
            db.execute("UPDATE messages SET content='edited' WHERE id=1")
            view[0]["content"] = "edited"
        elif repair == "delete":
            db.execute("DELETE FROM messages WHERE id=1")
            view.pop(0)
        elif repair == "empty":
            db.execute("DELETE FROM messages WHERE session_id='S'")
            view.clear()
        elif repair == "rewrite":
            db.execute("DELETE FROM messages WHERE session_id='S'")
            db.executemany("INSERT INTO messages(id, session_id, message_uid, role, content) VALUES (?, 'S', ?, ?, ?)",
                           [(i, m["message_uid"], m["role"], m["content"]) for i, m in enumerate(view, 100)])
        else:
            db.execute("INSERT OR REPLACE INTO state_meta VALUES ('store_instance_id', 'repaired')")
        db.commit()
    latest = _continue_chat(home, view, 4, original, edited=repair == "edit")
    if repair == "edit" and not instance:
        # At the original path a stale record looks fine until the next move needs the renewed evidence.
        _continue_chat(home.rename(tmp_path / "after-edit"), view + _turn(4, with_meta=True), 5, latest)
    if repair == "empty" and not instance:
        # Two missing identities cannot prove a move.
        destination = home.rename(tmp_path / "after-empty")
        with _opened(destination) as reader:
            assert reader._host_uid_lineage_key() == (f"{_path_tag(destination)}:S", None)


@pytest.mark.parametrize("mode", ["shadow", "on"])
@pytest.mark.parametrize("route", ["twice", "back", "copies"])
def test_next_binding_records_each_move(tmp_path, monkeypatch, mode, route):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    first, second, third = (tmp_path / name for name in ("first", "second", "third"))
    view = _turn(1, with_meta=True)
    _home(first, view)
    with _opened(first) as writer:
        writer.ingest(deepcopy(view))
        original = _bindings(writer)
        before = writer._store.read_metadata_json("host_uid:origin:S")
    if route == "copies":
        for name in ("state.db", "lcm.db"):
            _backup_sqlite(first / name, second / name)
        other = _continue_chat(first, view, 2, original)
    else:
        first.rename(second)
    with _opened(second) as reader:
        assert reader._host_uid_lineage_key() == (original[0][2], None)
        reader.ingest(deepcopy(view))
        assert reader._store.read_metadata_json("host_uid:origin:S") == before
    latest = _continue_chat(second, view, 3, original)
    view += _turn(3, with_meta=True)
    # A repair after the first move must renew the evidence for the next one.
    with closing(sqlite3.connect(second / "state.db")) as db:
        db.execute("UPDATE state_meta SET value='repaired'")
        db.commit()
    latest = _continue_chat(second, view, 4, latest)
    destination = second.rename(first if route == "back" else third)
    _continue_chat(destination, view + _turn(4, with_meta=True), 5, latest)
    with _opened(destination) as reader:
        saved = reader._store.read_metadata_json("host_uid:origin:S")
        assert saved["at"] == _path_tag(destination)
        assert saved["tag"] == original[0][2].split(":")[0]
    if route == "copies":
        _continue_chat(first, _turn(1, with_meta=True) + _turn(2, with_meta=True), 6, other)


@pytest.mark.parametrize("mode", ["shadow", "on"])
@pytest.mark.parametrize("how", ["restart", "rename", "move", "link", "copy", "ledger-off", "older-host"])
def test_moved_home_finds_original_bindings(tmp_path, monkeypatch, mode, how):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    if how == "ledger-off":
        monkeypatch.setenv("LCM_INGEST_LEDGER", "off")
    old, new = tmp_path / "home", tmp_path / "restored"
    view = _turn(1, with_meta=True)
    _home(old, view)
    if how == "older-host":
        with closing(sqlite3.connect(old / "state.db")) as db:
            db.execute("DELETE FROM state_meta")
            db.commit()
    with _opened(old) as writer:
        writer.ingest(deepcopy(view))
        key, error = writer._host_uid_lineage_key()
        original = _bindings(writer)
        assert not error and len(original) == 2

    if how == "restart":
        new = old
    elif how == "link":
        if not _make_dir_link(new, old):
            pytest.skip("directory links unavailable")
    elif how in ("move", "rename"):
        if how == "move":
            new.mkdir()
            new = new / old.name
        old.rename(new)
    else:
        for name in ("lcm.db", "state.db"):
            _backup_sqlite(old / name, new / name)

    with _opened(new) as reader:
        assert reader._host_uid_lineage_key() == (key, None)
        assert reader._host_uid_lineage_key("next", require_complete=True) == (key, None)
        for sid in ("tool", "branch", "delegate"):
            assert reader._host_uid_lineage_key(sid)[0].endswith(":" + sid)
        assert reader._host_uid_lineage_key("S", hermes_home=str(new), store=reader._store) == (key, None)
        assert _bindings(reader) == original
        if mode == "on":
            assert reader._host_uid_resolve([dict(view[0], content="different words")]) == {}
        reader.ingest(view + _turn(2, with_meta=True))
        assert _bindings(reader)[:2] == original
        assert {row[2] for row in _bindings(reader)} == {key}
        assert reader._store.get_session_count("S") == 4
        saved = reader._store.read_metadata_json("host_uid:origin:S")
        assert saved["at"] == _path_tag(new)
        if how == "copy":
            with _opened(old) as other:
                other.ingest(view + _turn(3, with_meta=True))
                assert _bindings(other)[-1][1] == "uid-a-3"
                assert _bindings(reader)[-1][1] == "uid-a-2"


@pytest.mark.parametrize("case", ["shared", "external", "wrong-ids", "wrong-words", "no-instance"])
def test_same_session_name_does_not_claim_a_foreign_home(tmp_path, monkeypatch, case):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    old, new = tmp_path / "one", tmp_path / "two"
    view = _turn(1, with_meta=True)
    _home(old, view)
    with _opened(old) as writer:
        writer.ingest(deepcopy(view))
        key, _ = writer._host_uid_lineage_key()
    host = deepcopy(view)
    for row in host:
        if case == "wrong-ids":
            row["message_uid"] += "-other"
        if case == "wrong-words":
            row["content"] += " changed"
    if case in ("shared", "external"):
        _backup_sqlite(old / "state.db", new / "state.db")
    else:
        _home(new, host)
        if case == "no-instance":
            with closing(sqlite3.connect(new / "state.db")) as db:
                db.execute("DELETE FROM state_meta")
                db.execute("DELETE FROM messages")
                db.commit()
    if case != "external":
        _backup_sqlite(old / "lcm.db", new / "lcm.db")
    with _opened(new, allow_shared_database=case == "shared",
                 database_path=str(old / "lcm.db") if case == "external" else "") as reader:
        fresh, error = reader._host_uid_lineage_key()
        assert not error and fresh == f"{_path_tag(new)}:S" and fresh != key
        assert not reader._host_uid_resolve(view)


def test_moved_home_can_finish_an_off_current_session(tmp_path, monkeypatch):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    old, new = tmp_path / "home", tmp_path / "moved"
    view = _turn(1, with_meta=True)
    _home(old, view)
    with _opened(old) as writer:
        writer.ingest(deepcopy(view))
    old.rename(new)
    with _opened(new, session_id="other", conversation_id="other") as reader:
        reader.on_session_end("S", view + [dict(role="assistant", content="final reply", message_uid="last",
                                                timestamp=view[-1]["timestamp"] + 1)])
        assert [m["content"] for m in reader._store.get_session_messages("S")] == [
            *(m["content"] for m in view), "final reply"]


def test_guest_cannot_seed_the_owners_namespace(tmp_path, monkeypatch):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    owner, guest = tmp_path / "owner", tmp_path / "guest"
    view = _turn(1, with_meta=True)
    for home in (owner, guest):
        _home(home, view)
    with _opened(guest, database_path=str(owner / "lcm.db")) as writer:
        writer.ingest(deepcopy(view))
        key, _ = writer._host_uid_lineage_key()
    with _opened(owner) as reader:
        assert reader._host_uid_lineage_key()[0] != key
        assert not reader._host_uid_resolve(view)


@pytest.mark.parametrize("mode", ["shadow", "on"])
@pytest.mark.parametrize("system", [False, True])
def test_restore_across_compaction_keeps_each_occurrence_once(tmp_path, monkeypatch, summaries, mode, system):
    """The store was backed up before the host compacted. The new view still carries 59 unstamped rows."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    source, target = tmp_path / "home", tmp_path / "restore"
    view = [row for i in range(249) for row in _turn(i, with_meta=True)]
    call = _call("tool-1")
    view[-57].update(tool_calls=[call])
    view[-56].update(role="tool", tool_call_id=call["id"], tool_name="read_file")
    for row in view[-59:]:
        row.pop("timestamp")
    _home(source, view)
    if system:
        view.insert(0, dict(role="system", content="System", message_uid="sys"))
    with _opened(source) as writer:
        writer._config.fresh_tail_count = 68
        writer._config.leaf_chunk_tokens = 6000
        writer.ingest(deepcopy(view))
        _backup_sqlite(source / "lcm.db", target / "lcm.db")
        output = writer.compress(deepcopy(view), current_tokens=40_000, force=True)
        text = " ".join(row["content"] for row in output)
        assert writer._last_compression_status == "compacted"
        assert output and summaries and all(word in text for word in ("Earlier turns.", "user turn 248:", "reply 248:"))
        assert [c["id"] for m in output for c in m.get("tool_calls") or []] == [
            m["tool_call_id"] for m in output if m["role"] == "tool"] == ["tool-1"]
        assert writer._store.get_session_count("S") == len(view)
    with closing(sqlite3.connect(source / "state.db")) as db:
        db.execute("INSERT INTO messages(session_id,message_uid,role,content) VALUES ('S','new','user','new prompt')")
        db.commit()
    _backup_sqlite(source / "state.db", target / "state.db")
    assert not (target / "lcm.db.prepared").exists()
    for i, row in enumerate(output):
        row.setdefault("timestamp", 1_790_050_000.0 + i)
    with _opened(target) as reader:
        prior = reader._store.get_session_messages("S")
        incoming = output + [dict(role="user", message_uid="new", content="new prompt")]
        reader.ingest(deepcopy(incoming))
        after = reader._store.get_session_messages("S")
        assert after[:len(prior)] == prior and after[-1]["content"] == "new prompt"
        previous = {row["content"] for row in prior}
        assert sum(row["content"] in previous for row in after[len(prior):]) == 0


@pytest.mark.parametrize("case", ["own", "foreign", "went-on"])
def test_pre_marker_compaction_needs_an_own_store_and_matching_host_row(tmp_path, monkeypatch, summaries, case):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    source, target = tmp_path / "source", tmp_path / "restore"
    view = [m for i in range(10) for m in _turn(i, with_meta=True)]
    _home(source, view)
    with _opened(source) as writer:
        writer.ingest(deepcopy(view))
        key, _ = writer._host_uid_lineage_key()
        output = writer.compress(deepcopy(view), current_tokens=40_000, force=True)
        assert summaries and output and writer._last_compression_status == "compacted"
        text = " ".join(row["content"] for row in output)
        assert all(word in text for word in ("Earlier turns.", "user turn 9:", "reply 9:"))
        assert writer._store.get_session_count("S") == len(view)
        assert writer._durable_commit_proof_payload()["own_store"]
    _backup_sqlite(source / "lcm.db", target / "lcm.db")
    _backup_sqlite(source / "state.db", target / "state.db")
    with closing(sqlite3.connect(target / "lcm.db")) as db:
        db.execute("DELETE FROM metadata WHERE key='host_uid:origin:S'")
        if case == "went-on":  # the version before stored new ids at the new place
            db.execute("UPDATE host_uid_bindings SET lineage_key=? WHERE rowid=(SELECT max(rowid) FROM host_uid_bindings "
                       "WHERE kind='canonical')", (_path_tag(target) + ":S",))
        db.commit()
    if case == "foreign":
        with closing(sqlite3.connect(target / "state.db")) as db:
            db.execute("UPDATE messages SET content='other words'")
            db.commit()
    with _opened(target) as reader:
        assert reader._host_uid_lineage_key()[0] == (key if case == "own" else _path_tag(target) + ":S")


@pytest.mark.parametrize("shared", [False, True])
def test_the_host_database_is_read_once_while_no_id_is_stored(tmp_path, monkeypatch, shared):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    home = tmp_path / "home"
    _home(home, _turn(1, with_meta=True))
    with _opened(home) as engine:
        engine._config.allow_shared_database = shared
        reads, read = [], engine._host_uid_read_lineage
        monkeypatch.setattr(engine, "_host_uid_read_lineage", lambda *a, **k: reads.append(a) or read(*a, **k))
        engine.__dict__.pop("_host_uid_lineage_cache", None)
        assert len({engine._host_uid_lineage_key()[0] for _ in range(5)}) == 1
        assert engine._host_uid_lineage_key("branch")[0].endswith(":branch")
        assert len(reads) == 2


@pytest.mark.parametrize("mode", ["shadow", "on"])
@pytest.mark.parametrize("copy_outputs", [True, False])
def test_restore_needs_the_filed_words_to_skip_a_tool_result(tmp_path, monkeypatch, mode, copy_outputs):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    source, target = tmp_path / "home", tmp_path / "restored"
    question, answer = _turn(1, with_meta=True)
    view = [question, dict(role="assistant", content="Checking", message_uid="call", tool_calls=[_call("c")]),
            dict(role="tool", tool_call_id="c", tool_name="read_file", message_uid="result",
                 content="Original words. " * 1200), answer]
    _home(source, view)
    with _opened(source) as writer:
        writer.ingest(deepcopy(view))
        key, _ = writer._host_uid_lineage_key()
        original = _bindings(writer)
        filed = writer._store.get_session_messages("S")[2]["content"]
        assert writer._host_uid_pointed_text(filed, "c") == view[2]["content"]
    _backup_sqlite(source / "lcm.db", target / "lcm.db")
    _backup_sqlite(source / "state.db", target / "state.db")
    stamp = (target / "state.db").stat().st_mtime - 60
    os.utime(target / "lcm.db", (stamp, stamp))
    if copy_outputs:
        shutil.copytree(source / "lcm-large-outputs", target / "lcm-large-outputs")
    with _opened(target) as reader:
        assert reader._host_uid_lineage_key() == (key, None)
        assert _bindings(reader) == original
        if not copy_outputs:
            assert reader._host_uid_pointed_text(filed, "c") is None
            view[2]["content"] = "Different words. " * 1200
        reader.ingest(view + _turn(2, with_meta=True))
        rows = reader._store.get_session_messages("S")
        if copy_outputs:
            assert len(rows) == 6
        assert any(reader._host_uid_pointed_text(row["content"], "c") == view[2]["content"]
                   for row in rows if row["role"] == "tool")


def test_a_save_that_failed_once_still_leaves_the_note(tmp_path, monkeypatch):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    monkeypatch.setenv("LCM_INGEST_LEDGER", "off")
    home, view = tmp_path / "home", _turn(1, with_meta=True) + _turn(2, with_meta=True)
    _home(home, view)
    with _opened(home) as engine:
        write, failed = engine._store.write_metadata_json, []

        def once(keys, value):
            if keys == ["host_uid:origin:S"] and not failed:
                failed.append(1)
                raise sqlite3.OperationalError("disk I/O error")
            return write(keys, value)

        monkeypatch.setattr(engine._store, "write_metadata_json", once)
        engine.ingest(deepcopy(view[:2]))
        assert failed
        engine.ingest(deepcopy(view))
        assert {row[1] for row in _bindings(engine)} >= {m["message_uid"] for m in view[2:]}
        assert engine._store.read_metadata_json("host_uid:origin:S")["at"] == _path_tag(home)


def test_a_busy_host_database_does_not_change_whose_it_is(tmp_path, monkeypatch):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    home, view = tmp_path / "home", _turn(1, with_meta=True)
    _home(home, view)
    with closing(sqlite3.connect(home / "state.db")) as db:
        db.execute("DELETE FROM state_meta")  # an older host: the first question stands in for its id
        db.commit()
    with _opened(home) as engine:
        engine.ingest(deepcopy(view))
        key, note = engine._host_uid_lineage_key(), engine._store.read_metadata_json("host_uid:origin:S")
        assert note["instance"]
        connect = sqlite3.connect

        class Busy(sqlite3.Connection):
            def execute(self, sql, *args):
                if "SELECT message_uid, content" in sql:
                    raise sqlite3.OperationalError("database is locked")
                return super().execute(sql, *args)

        engine.__dict__.pop("_host_uid_lineage_cache", None)
        with monkeypatch.context() as busy:
            busy.setattr(sqlite3, "connect", lambda *args, **kwargs: connect(*args, **{**kwargs, "factory": Busy}))
            assert engine._host_uid_lineage_key() == (None, "read_error")
        assert engine._host_uid_lineage_key() == key
        assert engine._store.read_metadata_json("host_uid:origin:S") == note


@pytest.mark.parametrize("damaged", ["{", '{"tag": 7, "at": "x", "instance": "y"}', "[1]"])
def test_a_damaged_note_changes_nothing_in_place(tmp_path, monkeypatch, damaged):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    home, view = tmp_path / "home", _turn(1, with_meta=True)
    _home(home, view)
    with _opened(home) as engine:
        engine.ingest(deepcopy(view))
        key, bound = engine._host_uid_lineage_key(), _bindings(engine)
    with closing(sqlite3.connect(home / "lcm.db")) as db:
        db.execute("UPDATE metadata SET value=? WHERE key='host_uid:origin:S'", (damaged,))
        db.commit()
    with _opened(home) as engine:
        engine.ingest(deepcopy(view))
        assert (engine._host_uid_lineage_key(), _bindings(engine)) == (key, bound)
