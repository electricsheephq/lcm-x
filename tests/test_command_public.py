"""/lcm without a setting: four reading commands answer, also in a group chat; everything else is locked."""

from __future__ import annotations

import contextlib
import importlib.util
import inspect
import json
from pathlib import Path
import sqlite3
import sys
import threading
import types

import pytest

from hermes_lcm import command, command_doctor, command_public, db_bootstrap, tools
from hermes_lcm.command_auth import Decision
from hermes_lcm.command_router import ROUTES
from hermes_lcm.config import LCMConfig
from hermes_lcm.diagnostics import DAMAGED_STORE
from hermes_lcm.engine import LCMEngine

GROUP_KEY = "agent:main:telegram:group:-100777:15551234567"
OTHER_CHAT = "20261201_other_private_chat"
SECRET = "the surprise party is on Friday"


@pytest.fixture
def plugin(monkeypatch):
    host = types.ModuleType("hermes_constants")
    host.profile_name_for_home = lambda home: "default"
    monkeypatch.setitem(sys.modules, "hermes_constants", host)
    path = Path(__file__).resolve().parents[1] / "__init__.py"
    spec = importlib.util.spec_from_file_location("lcm_public_command", path, submodule_search_locations=[str(path.parent)])
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    # Hermes loads one copy of the package; the commands below come from hermes_lcm, so the lock must too.
    monkeypatch.setitem(sys.modules, f"{spec.name}.command_public", command_public)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def engine(tmp_path):
    home = tmp_path / "Users" / "real.name" / "hermes"
    home.mkdir(parents=True)
    e = LCMEngine(config=LCMConfig(database_path=str(home / "lcm.db"), embeddings_enabled=False), hermes_home=str(home))
    e._store.append(OTHER_CHAT, {"role": "user", "content": SECRET + " " + "x" * 5000}, source="whatsapp")
    e.on_session_start("group-session", platform="telegram", conversation_id=GROUP_KEY, context_length=200_000)
    e.ingest([{"role": "user", "content": "hello group"}])
    yield e
    e.shutdown()


def typed(answer):
    """Call *answer* as Hermes does: it gets the platform only when it names one."""
    named = "platform" in inspect.signature(answer).parameters
    return lambda raw, platform="": answer(raw, platform=platform) if named else answer(raw)


def handler(plugin, monkeypatch, engine, *, resolved=True, unlocked=False, profile=""):
    context = {"HERMES_SESSION_ID": "group-session", "HERMES_SESSION_KEY": GROUP_KEY, "HERMES_SESSION_PROFILE": profile}
    monkeypatch.setattr(plugin, "_session_context_value", lambda key: context.get(key, ""))
    return typed(plugin._make_command_handler(command.handle_lcm_command, engine, lambda **_: engine if resolved else None,
                                              unlocked=unlocked))


def rows(engine):
    with sqlite3.connect(engine._store.db_path) as db:
        return {name: db.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0]
                for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()}


PRIVATE = ("/", "real.name", "group-session", GROUP_KEY, "15551234567", OTHER_CHAT, "whatsapp", SECRET)


@pytest.mark.parametrize("platform", ["telegram", "slack", "discord", "whatsapp", "signal", "bot_room", "api_server", "webhook", "", None])
@pytest.mark.parametrize("raw", ["", "status", "STATUS", "map", "map json", "doctor"])
def test_a_shared_chat_sees_no_folder_no_chat_key_and_no_other_chat(plugin, monkeypatch, engine, platform, raw):
    said = handler(plugin, monkeypatch, engine)(raw, platform=platform)
    if raw.startswith("map"):  # "map" prints no path, but its words hold a slash
        assert not [word for word in PRIVATE[1:] if word in said]
        assert "threshold" in said.lower() or "trigger" in said.lower()
        return
    body, _, last = said.rpartition("\n")
    assert last == command_public._SHORT
    body = body.replace(command_public._WHAT_TO_DO, "")  # its "/lcm" is no folder
    assert not [word for word in PRIVATE if word in body], body
    assert body.startswith("LCM doctor\nstatus: " if raw == "doctor" else "LCM status\n")
    assert ("issues: " if raw == "doctor" else "store_messages: 1") in body


@pytest.mark.parametrize("raw", ["status", "doctor"])
def test_the_full_answer_does_hold_what_the_short_one_leaves_out(plugin, monkeypatch, engine, raw):
    """The control for the test above, and what a local window shows."""
    full = handler(plugin, monkeypatch, engine, unlocked=True)(raw, platform="telegram")
    assert "real.name" in full and (OTHER_CHAT if raw == "doctor" else GROUP_KEY) in full
    for window in ("cli", "tui", "desktop", "local"):
        local = handler(plugin, monkeypatch, engine)(raw, platform=window)
        assert "real.name" in local and command_public._SHORT not in local


@pytest.mark.parametrize("raw", sorted(
    {" ".join(route.path) for route in ROUTES} - command_public.READING - {"help"} | {
        "doctor repair apply now", "embed backfill --apply", "rollups rebuild all apply", "status please", "nonsense",
        "preset show", "assertions rebuild --apply", "doctor repair event-index apply"}))
@pytest.mark.parametrize("platform", ["telegram", "cli"])
def test_every_other_command_is_locked_and_never_starts(plugin, monkeypatch, engine, raw, platform):
    before = rows(engine)
    monkeypatch.setattr(command, "route", lambda *a, **k: pytest.fail("a locked command ran"))
    said = handler(plugin, monkeypatch, engine)(raw, platform=platform)
    assert said.startswith(command_public._UNKNOWN) and "LCM_ENABLE_SLASH_COMMAND 1" in said
    assert rows(engine) == before


def test_reading_leaves_every_row_alone(plugin, monkeypatch, engine):
    ask, before = handler(plugin, monkeypatch, engine), rows(engine)
    for raw in ("status", "map", "map json", "doctor", "help"):
        ask(raw, platform="telegram")
    assert rows(engine) == before


@pytest.mark.parametrize("profile", ["", "default"])
@pytest.mark.parametrize("resident", [False, True])
def test_the_first_thing_in_a_new_chat(plugin, monkeypatch, engine, tmp_path, profile, resident):
    """Hermes has built no agent for this chat yet; *resident*: it has one for another chat."""
    fresh = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "new" / "lcm.db"), embeddings_enabled=False))
    monkeypatch.setattr(command, "has_resident_lcm_engine", lambda: resident)
    try:
        ask = handler(plugin, monkeypatch, fresh, resolved=False, profile=profile)
        assert ask("status", platform="telegram").startswith("LCM status\n")
        doctor = ask("doctor", platform="telegram")
        assert doctor.startswith("LCM doctor\nstatus: ") and str(tmp_path) not in doctor
        said = ask("map", platform="telegram")
        assert said.startswith("Prompt") or said == command_public._NOT_LOADED
        assert str(tmp_path) not in said
    finally:
        fresh.shutdown()


def test_a_store_newer_than_the_plugin(plugin, monkeypatch, tmp_path, caplog):
    """After going back to an older LCM-X the store does not open; Hermes calls a command that raises unknown."""
    path = tmp_path / "new" / "lcm.db"
    path.parent.mkdir()
    with contextlib.closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)")
        db.execute("INSERT INTO metadata VALUES ('schema_version', '99999')")
    fresh = LCMEngine(config=LCMConfig(database_path=str(path), embeddings_enabled=False))
    monkeypatch.setattr(command, "has_resident_lcm_engine", lambda: False)
    try:
        ask = handler(plugin, monkeypatch, fresh, resolved=False)
        for raw in ("status", "doctor", "doctor"):  # twice: the first failure gives the lock back
            caplog.clear()
            assert ask(raw, platform="telegram") == command_public._FAILED
            warned = [record for record in caplog.records if record.name == command_public.__name__]
            assert len(warned) == 1 and warned[0].exc_info[0] is db_bootstrap.SchemaVersionTooNewError
            with pytest.raises(db_bootstrap.SchemaVersionTooNewError):
                ask(raw, platform="cli")
    finally:
        fresh.shutdown()


def test_another_profiles_chat_is_refused_in_plain_words(plugin, monkeypatch, engine):
    ask = handler(plugin, monkeypatch, engine, resolved=False, profile="work")
    for raw in ("status", "map", "doctor"):
        assert ask(raw, platform="telegram") == command_public._NOT_LOADED
        for window in ("cli", "desktop"):  # a message to the agent would not help there
            assert ask(raw, platform=window) == Decision.PROFILE_MISMATCH.value
    for window in ("telegram", "cli"):
        assert command_public.answer("map", window, lambda: Decision.OWNERSHIP_UNPROVEN.value) == command_public._NOT_LOADED


@pytest.mark.parametrize("text", [
    f"{DAMAGED_STORE}: malformed\ndatabase_path: /Users/real.name/lcm.db", "/Users/real.name/lcm.db belongs to work", ""])
@pytest.mark.parametrize("raw", ["status", "map", "map json", "doctor"])
def test_an_error_text_stays_out_of_a_shared_chat(raw, text):
    said = command_public.answer(raw, "telegram", lambda: text)
    assert command_public._FAILED in said and "real.name" not in said
    assert command_public.answer(raw, "cli", lambda: text) == text


@pytest.mark.parametrize("raw,line,said", [
    ("doctor", "messages_total: error: disk I/O error", "messages_total: could not be read"),
    ("status", "embedding_backlog_chunks: (unavailable: database is locked)", "embedding_backlog_chunks: could not be read"),
    ("status", "embedding_backlog_chunks: (no profile)", "embedding_backlog_chunks: (no profile)"),
    ("status", "last_compression_status: error", "last_compression_status: error")])
def test_sqlites_own_words_stay_out_of_a_shared_chat(raw, line, said):
    assert command_public.answer(raw, "telegram", lambda: f"LCM {raw}\n{line}").splitlines()[1] == said
    assert line in command_public.answer(raw, "cli", lambda: f"LCM {raw}\n{line}")


def test_a_recommended_action_names_the_way_to_it():
    def ask(status, window):
        return command_public.answer("doctor", window, lambda: f"LCM doctor\nstatus: {status}")

    assert command_public._WHAT_TO_DO in ask("action-recommended", "telegram")
    assert command_public._WHAT_TO_DO not in ask("ok", "telegram") + ask("action-recommended", "cli")


@pytest.mark.parametrize("advice, locked", [
    ("run `/lcm embed warmup` if preparation fails", True), ("run /lcm backup before `/lcm doctor repair apply`", True),
    ("`/lcm embed backfill --corpus chunks --apply`", True), ("inspect candidate sessions with `/lcm doctor clean`", True),
    ("rerun `/lcm doctor` with read-write SQLite access", False), ("/lcm doctor reports why", False), ("nothing to do", False)])
def test_advice_that_names_a_locked_command_says_how_to_unlock_it(advice, locked):
    text = f"LCM doctor\n- {advice}"
    said = command_public.answer("doctor", "cli", lambda: text)
    assert said.startswith(text) and ("LCM_ENABLE_SLASH_COMMAND 1" in said) is locked and (said == text) is not locked


def test_the_doctor_of_a_store_with_a_broken_word_index_names_the_way(plugin, monkeypatch, engine):
    engine._store.connection.execute("DELETE FROM messages_fts_docsize WHERE id = (SELECT max(id) FROM messages_fts_docsize)")
    engine._store.connection.commit()
    ask = handler(plugin, monkeypatch, engine)
    assert "/lcm doctor repair apply" in (said := ask("doctor", platform="cli")) and "LCM_ENABLE_SLASH_COMMAND 1" in said
    unlocked = handler(plugin, monkeypatch, engine, unlocked=True)("doctor", platform="cli")
    assert "/lcm doctor repair apply" in unlocked and "LCM_ENABLE_SLASH_COMMAND 1" not in unlocked


def test_the_map_of_a_shared_chat_names_no_store():
    assert command_public.answer("map", "telegram", lambda: "Prompt\nstore: /Users/real.name/lcm.db") == "Prompt"


def test_the_doctor_in_a_chat_never_takes_the_write_lock(plugin, monkeypatch, engine):
    """The deep check of the word index holds SQLite's only write lock while it reads: other chats would wait."""
    ask, ran = handler(plugin, monkeypatch, engine), []
    for connection in {engine._store.connection, engine._dag.connection}:
        connection.set_trace_callback(ran.append)
    writes = ("INSERT", "UPDATE", "DELETE", "REPLACE", "BEGIN IMMEDIATE", "BEGIN EXCLUSIVE")

    def wrote():
        return [sql for sql in ran if sql.lstrip().upper().startswith(writes)]

    said = ask("doctor", platform="telegram")
    assert ran and not wrote(), wrote()
    assert "issues: none" in said and command_public._LEFT_OUT in said
    full = ask("doctor", platform="cli")  # the control: a local window still runs it
    assert [sql for sql in wrote() if "integrity-check" in sql] and command_public._LEFT_OUT not in full


@pytest.mark.parametrize("asked", ["telegram", "cli", "the agent's lcm_doctor"])
def test_a_message_stored_during_the_doctor_is_no_broken_index(plugin, monkeypatch, engine, asked):
    """Another chat stores a message between counting the messages and counting the index."""
    ask, stored = handler(plugin, monkeypatch, engine), []

    def between(sql):
        if sql.startswith("SELECT COUNT(*)") and "messages_fts_docsize" in sql and not stored:
            stored.append(sql)
            with sqlite3.connect(engine._store.db_path) as other:
                other.execute("INSERT INTO messages (session_id, role, content, timestamp) VALUES ('other', 'user', 'hi', 1)")

    engine._store.connection.set_trace_callback(between)
    if asked == "the agent's lcm_doctor":
        checks = {check["check"]: check["status"] for check in json.loads(tools.lcm_doctor({}, engine=engine))["checks"]}
        assert stored and checks["messages_fts_integrity"] == "pass", checks
        return
    said = ask("doctor", platform=asked)
    assert stored and "messages_total: 3" in said and "issues: none" in said, said


def test_the_doctor_in_a_chat_leaves_sqlites_full_checks_out(plugin, monkeypatch, engine):
    """At 650,000 messages they take most of a minute, and the chat that asked waits for them."""
    ask, ran, real = handler(plugin, monkeypatch, engine), [], command_doctor.fresh_sqlite_check
    monkeypatch.setattr(command_doctor, "fresh_sqlite_check", lambda e, pragma: ran.append(pragma) or real(e, pragma))
    said = ask("doctor", platform="telegram")
    assert not ran and "issues: none" in said and command_public._LEFT_OUT in said
    assert "sqlite_integrity: ok" in ask("doctor", platform="cli") and ran == ["integrity_check", "quick_check"]


@pytest.mark.parametrize("damage", ["found in the background", "a row is missing"])
def test_the_doctor_in_a_chat_still_reports_a_broken_word_index(plugin, monkeypatch, engine, damage):
    connection, spec = engine._store.connection, command.build_message_fts_spec()
    if damage == "found in the background":
        db_bootstrap._record_integrity_failed(connection, spec, detail="malformed in /Users/real.name", now=1.0)
    else:
        connection.execute("DELETE FROM messages_fts_docsize WHERE id = (SELECT max(id) FROM messages_fts_docsize)")
    connection.commit()
    said = handler(plugin, monkeypatch, engine)("doctor", platform="telegram")
    issues = next(line for line in said.splitlines() if line.startswith("issues: "))
    assert "messages_fts" in issues and "issues-found" in said and "real.name" not in said


def test_the_doctor_reports_why_as_the_warning_in_the_chat_says(plugin, monkeypatch, engine):
    """survival_fit.py ends that warning with "/lcm doctor reports why" or "reports it", and sends it into this chat."""
    ask = handler(plugin, monkeypatch, engine)
    assert "survival_fit" not in ask("doctor", platform="telegram")
    for summary_failure, cause in (("", "raw store lineage is missing"), ("summary call timed out", "")):
        engine._survival_record("window_overflow", 3, [1, 2, 3], 900, 100, 500, 0, None,
                                summary_failure=summary_failure, fit_cause=cause)
        warning = engine.get_automatic_compaction_status_message(phase="compress", default_message="")
        engine._survival_fit_warned.clear()
        assert "/lcm doctor reports " in warning and ("in time" in warning) is bool(summary_failure)
        answer = ask("doctor", platform="telegram")
        assert f" time(s); last reason window_overflow; last cause {summary_failure or cause}\n" in answer, answer
        assert answer.count("survival_fit") == 1 and "survival_fit (all chats in this store): applied " in answer
        assert "rollback" not in answer and "lcm.db" not in answer
    for count, private in ((3, "in /Users/real.name"), (4, "chat 20261201 refused")):
        engine._survival_record("window_overflow", 3, [1, 2, 3], 900, 100, 500, 0, None, fit_cause=private)
        answer = ask("doctor", platform="telegram")
        assert f"applied {count} time(s); the reason stands in the full answer\n" in answer and private not in answer


def test_a_line_that_a_later_version_adds_stays_out():
    text = "LCM status\nplugin_version: 1\nnew_line: /Users/real.name\n- new item"
    assert command_public.answer("status", "slack", lambda: text) == f"LCM status\nplugin_version: 1\n{command_public._SHORT}"


def test_one_database_check_at_a_time():
    started, go = threading.Event(), threading.Event()

    def slow():
        started.set()
        assert go.wait(10)
        return "LCM doctor\nstatus: ok"

    said = []
    first = threading.Thread(target=lambda: said.append(command_public.answer("doctor", "telegram", slow)))
    first.start()
    try:
        assert started.wait(10)
        busy = command_public.answer("doctor", "telegram", lambda: pytest.fail("a second check ran"))
        assert busy == command_public._BUSY
        assert command_public.answer("status", "telegram", lambda: "LCM status").startswith("LCM status")
    finally:
        go.set()
        first.join(10)
    assert said[0].startswith("LCM doctor\nstatus: ok")
    for window in ("telegram", "cli"):
        with pytest.raises(RuntimeError) if window == "cli" else contextlib.nullcontext():
            assert command_public.answer("doctor", window, lambda: (_ for _ in ()).throw(RuntimeError())) == command_public._FAILED
        assert command_doctor.WHOLE_STORE_CHECKS.get()
    assert command_public.answer("doctor", "telegram", lambda: "LCM doctor").startswith("LCM doctor")  # and it is free again


@pytest.mark.parametrize("value,there,unlocked", [
    (None, True, False), ("1", True, True), ("true", True, True), ("0", False, False), ("false", False, False),
    ("", False, False), ("flase", False, False)])
def test_the_setting_unlocks_or_takes_away(plugin, monkeypatch, tmp_path, value, there, unlocked):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("LCM_ENABLE_SLASH_COMMAND", raising=False)
    if value is not None:
        monkeypatch.setenv("LCM_ENABLE_SLASH_COMMAND", value)
    commands = {}

    class Ctx:
        def register_context_engine(self, engine):
            self.engine = engine

        def register_command(self, name, handler, description="", args_hint=""):
            commands[name] = (handler, args_hint)

    ctx = Ctx()
    plugin.register(ctx)
    assert ("lcm" in commands) is there
    if there:
        ask, hint = typed(commands["lcm"][0]), commands["lcm"][1]
        assert ("doctor" in hint) and not hint.startswith("<")  # Telegram leaves a command with a needed argument off its menu
        monkeypatch.setattr(plugin, "_session_context_value", lambda key: "")
        assert ("- /lcm backup" in ask("help", platform="telegram")) is unlocked
        assert (command_public._UNKNOWN in ask("preset show", platform="telegram")) is not unlocked


def test_shared_chat_explains_overflow_recovery(plugin, monkeypatch, engine):
    engine._set_overflow_recovery_failed(True)
    run = handler(plugin, monkeypatch, engine)
    status = run("status", platform="telegram")
    assert "overflow_recovery_failed: yes" in status.splitlines()
    assert "overflow_recovery_failed_at: " in status
    doctor = run("doctor", platform="telegram")
    assert "status: action-recommended" in doctor.splitlines()
    assert doctor.count("overflow_recovery: warn") == 1
    assert "Nothing stored is lost." in doctor
