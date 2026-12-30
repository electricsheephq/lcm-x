"""#3439: prepared summaries are kept in a small file beside the database, checked at the next start, and used."""

import errno
import json
import os
import sqlite3
import stat
import threading
from datetime import date
from types import SimpleNamespace

import pytest

from hermes_lcm import leaf_prep, prep_file, store, tokens
from hermes_lcm.command import _delete_clean_candidates_atomically
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.summary_stamps import DateAudit
from tests.test_787_slice1_background_leaf_prep import SUMMARY, _crossing_view, _turn_end
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider
from tests.test_promote_before_condensation import clock as clock
from tests.test_promote_before_condensation import sweep as sweep


def _state(engine):
    key = (str(engine._store.db_path), "conv")
    return list(leaf_prep._LEAF_PREP._cache.get(key, ())), list(leaf_prep._LEAF_PREP._merges.get(key, {}).values())


@pytest.fixture
def prepared(sweep, provider):
    """A chat above its threshold with eight leaves and two merges ready, and what a new process makes of it."""
    engines = []

    def ready(**config):
        engine = sweep(leaves=128, background_merge_prep_enabled=True, depth_target_ratio=0.3, proactive_recall_enabled=False,
                       **config)
        engine._config.summary_prefix_target_tokens = 200
        view = _crossing_view(engine)
        _turn_end(engine, view, tokens_now=55_000)
        leaves, merges = _state(engine)
        assert len(leaves) >= 8 and merges
        return engine, view

    def restart(engine, monkeypatch, **changes):
        engine.shutdown()
        monkeypatch.setattr(leaf_prep, "_LEAF_PREP", leaf_prep._LeafPrep())
        config = LCMConfig(**{**vars(engine._config), **changes}) if changes else engine._config
        new = LCMEngine(config=config)
        engines.append(new)
        new.on_session_start("S", platform="telegram", context_length=60_000, conversation_id="conv")
        return new

    yield ready, restart
    for engine in engines:
        engine.shutdown()


def _file(engine):
    return prep_file._file(engine._store.db_path, "conv")


def test_what_was_prepared_is_used_after_a_restart(prepared, monkeypatch, provider):
    ready, restart = prepared
    engine, view = ready()
    before, path = _state(engine), _file(engine)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    engine = restart(engine, monkeypatch)
    assert _state(engine) == before
    calls = len(provider.calls)
    engine.compress(view, current_tokens=tokens.count_messages_tokens(view))
    assert len(provider.calls) == calls
    assert leaf_prep.status()["promoted"] and leaf_prep.status()["published_merges"]
    leaves, merges = _state(engine)
    saved = json.loads(path.read_text()) if path.exists() else {"leaves": [], "merges": []}
    assert (len(saved["leaves"]), len(saved["merges"])) == (len(leaves), len(merges))  # used ones are gone from it


def test_old_focused_leaves_and_merges_still_publish_after_a_restart(prepared, monkeypatch, provider):
    ready, restart = prepared
    enqueue = leaf_prep._LEAF_PREP.enqueue
    prompts = []

    def old_enqueue(job):
        job.focus_topic = "orchard budget"
        return enqueue(job)

    # Reproduce the old worker's input, then let the new process read its format-1 file.
    monkeypatch.setattr(leaf_prep._LEAF_PREP, "enqueue", old_enqueue)
    provider.result = lambda prompt: prompts.append(prompt) or SUMMARY
    engine, view = ready()
    assert prompts and all("Primary focus: orchard budget" in prompt for prompt in prompts)
    assert json.loads(_file(engine).read_text())["format"] == 1
    before = _state(engine)
    engine = restart(engine, monkeypatch)
    assert _state(engine) == before
    prompts.clear()
    engine.compress(view, current_tokens=tokens.count_messages_tokens(view))
    assert not prompts
    assert leaf_prep.status()["promoted"] and leaf_prep.status()["published_merges"]


@pytest.mark.parametrize(("change", "kept"), [
    ("text", 2), ("tool call", 2), ("row gone", 2), ("frontier", 0), ("foreign fields", 0), ("model", 0), ("other session", 0), ("later format", 0), ("half a file", 0),
    ("not a file of ours", 0), ("no file", 0), ("nothing", 8),
])
def test_what_no_longer_fits_is_dropped_at_the_start(prepared, monkeypatch, change, kept):
    ready, restart = prepared
    engine, view = ready()
    (leaves, _), path, changes = _state(engine), _file(engine), {}
    row, connection = leaves[2].covered_store_ids[0], sqlite3.connect(engine._store.db_path)
    engine.shutdown()
    if change == "text":
        connection.execute("UPDATE messages SET content = 'changed' WHERE store_id = ?", (row,))
    elif change == "tool call":  # the content of such a message is empty, whatever it calls
        calls = json.dumps([{"id": "c", "type": "function", "function": {"name": "write", "arguments": "{}"}}])
        connection.execute("UPDATE messages SET tool_calls = ? WHERE store_id = ?", (calls, row))
    elif change == "row gone":
        connection.execute("DELETE FROM messages WHERE store_id = ?", (row,))
    elif change == "frontier":  # another process used the first leaf
        connection.execute("UPDATE lcm_lifecycle_state SET current_frontier_store_id = ?", (leaves[0].covered_end + 1,))
    elif change == "model":
        changes = {"summary_model": "another/model"}
    elif change == "no file":
        path.unlink()
    else:
        saved = json.loads(path.read_text())
        if change == "other session":
            saved["leaves"] = [{**leaf, "session_id": "T"} for leaf in saved["leaves"]]
        if change == "foreign fields":
            saved["leaves"][0]["colour"] = "blue"
        saved["format"] += change == "later format"
        text = json.dumps(saved)
        path.write_text({"half a file": text[:len(text) // 2], "not a file of ours": "[]"}.get(change, text))
    connection.commit()
    connection.close()
    engine = restart(engine, monkeypatch, **changes)
    found = _state(engine)[0]
    assert found == leaves[:len(found)] and (len(found) == kept if kept < 8 else found == leaves)
    if change in ("text", "frontier", "model"):  # the first turn prepares again, no compaction has to find it out
        _turn_end(engine, view, tokens_now=55_000)
        assert len(_state(engine)[0]) > kept
        assert len(json.loads(path.read_text())["leaves"]) == len(_state(engine)[0])


def test_leaves_that_were_used_before_the_end_are_skipped(prepared, monkeypatch):
    """The process ended after it had stored three of them and before it wrote the file again."""
    ready, restart = prepared
    engine, view = ready()
    leaves, _ = _state(engine)
    engine.shutdown()
    with sqlite3.connect(engine._store.db_path) as connection:
        connection.execute("UPDATE lcm_lifecycle_state SET current_frontier_store_id = ?", (leaves[2].covered_end,))
    engine = restart(engine, monkeypatch)
    assert _state(engine)[0] == leaves[3:]


def test_a_failed_look_is_not_taken_for_a_misfit(prepared, monkeypatch):
    ready, restart = prepared
    engine, view = ready()
    before, real = _state(engine), leaf_prep.committed_coverage_digest

    def locked(*_):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(leaf_prep, "committed_coverage_digest", locked)
    engine = restart(engine, monkeypatch)
    saved = _file(engine).read_text()
    _turn_end(engine, view, tokens_now=55_000)  # still busy: nothing is prepared over the file
    assert _state(engine) == ([], []) and _file(engine).read_text() == saved
    monkeypatch.setattr(leaf_prep, "committed_coverage_digest", real)
    leaf_prep.restore(engine)
    assert _state(engine) == before


def test_a_write_that_fails_leaves_the_last_whole_file(prepared, monkeypatch, caplog):
    ready, _ = prepared
    engine, _ = ready()
    path = _file(engine)
    before = path.read_text()

    def full(*_):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", full)
    leaf_prep.reject(engine._store.db_path, "conv", _state(engine)[0][3:], "host_unit_split")
    leaf_prep._LEAF_PREP.save_changed()
    assert len(_state(engine)[0]) == 3 and path.read_text() == before
    assert "could not keep its prepared summaries" in caplog.text


def test_another_process_deletes_the_session_while_the_file_is_written(prepared, monkeypatch):
    ready, _ = prepared
    engine, _ = ready()
    path, replace = _file(engine), os.replace

    def deleted_meanwhile(source, target):
        with sqlite3.connect(engine._store.db_path) as other:
            other.execute("DELETE FROM messages")
        prep_file.clear(engine._store.db_path)
        temporary.write_text("the text of the chat")
        replace(temporary, target)

    temporary = path.with_name("written.tmp")
    monkeypatch.setattr(os, "replace", deleted_meanwhile)
    leaf_prep.reject(engine._store.db_path, "conv", _state(engine)[0][3:], "host_unit_split")
    leaf_prep._LEAF_PREP.save_changed()
    assert _state(engine)[0] and not list(path.parent.iterdir())


@pytest.mark.parametrize("deletion", ["store", "doctor"])
def test_another_process_writes_the_file_before_the_deletion_is_stored(prepared, monkeypatch, deletion):
    """Until the commit it still sees the messages, so it has no reason to take its file back."""
    ready, _ = prepared
    engine, _ = ready()
    path = _file(engine)
    saved = path.read_text()
    monkeypatch.setitem(store._SESSION_PURGES, "written meanwhile", lambda *_: path.write_text(saved))
    if deletion == "store":
        engine._store.delete_session_messages("another session")
    else:
        _delete_clean_candidates_atomically(engine, {"another session"})
    assert not list(path.parent.iterdir()) and _state(engine) == ([], [])


def test_a_deletion_ends_the_preparation_that_is_running(sweep, provider):
    """Also when it is the first one, so that the chat has nothing ready yet."""
    engine = sweep(leaves=64, background_merge_prep_enabled=False)
    engine.ingest(view := _crossing_view(engine))
    engine.last_prompt_tokens = 55_000
    started, go_on = threading.Event(), threading.Event()

    def held(_prompt):
        started.set()
        assert go_on.wait(10)
        return SUMMARY

    provider.result = held
    engine._prepare_leaves_after_turn(view)
    assert started.wait(10)
    engine._store.delete_session_messages("another session")
    go_on.set()
    assert leaf_prep._LEAF_PREP.wait_idle(60)
    assert len(provider.calls) == 1 and _state(engine) == ([], [])


CALL = [{"id": "c", "type": "function", "function": {"name": "write", "arguments": "{}"}}]


@pytest.mark.parametrize("stored", [
    json.dumps(CALL), json.dumps(json.dumps(CALL)), "[]", "{}", "null", '""', "", None, "[broken", '"[broken"', '"a word"', "0", "false",
], ids=["calls", "calls as text", "empty list", "empty object", "null", "empty text in text", "empty text", "none", "broken",
        "broken in text", "text", "zero", "false"])
def test_an_unchanged_message_never_counts_as_changed(prepared, monkeypatch, stored):
    """The worker reads the message decoded, the check at the start and before the use reads the stored text."""
    ready, restart = prepared
    engine, view = ready()
    connection, row = engine._store.connection, _state(engine)[0][2].covered_store_ids[0]
    leaf_prep.reject(engine._store.db_path, "conv", _state(engine)[0], "host_unit_split")
    connection.execute("UPDATE messages SET tool_calls = ? WHERE store_id = ?", (stored, row))
    connection.commit()
    engine.last_prompt_tokens = 55_000
    engine._prepare_leaves_after_turn(view)
    assert leaf_prep._LEAF_PREP.wait_idle(60)
    leaves = _state(engine)[0]
    assert any(row in leaf.covered_store_ids for leaf in leaves)
    for leaf in leaves:
        assert leaf_prep.committed_coverage_digest(connection, leaf.covered_store_ids) == leaf.coverage_digest
    assert _state(restart(engine, monkeypatch))[0] == leaves


def test_the_text_goes_with_the_chat_and_with_the_setting(prepared, monkeypatch):
    ready, restart = prepared
    engine, view = ready()
    path = _file(engine)
    engine._store.delete_session_messages("another session")
    assert not list(path.parent.iterdir()) and _state(engine) == ([], [])  # any deletion drops them all
    leaf_prep._LEAF_PREP.save_changed()
    assert not list(path.parent.iterdir())
    _turn_end(engine, view, tokens_now=55_000)
    another = prep_file._file(engine._store.db_path, "another chat")
    another.write_text("{}")
    assert path.exists()
    engine = restart(engine, monkeypatch, background_leaf_prep_enabled=False)
    assert not path.exists() and not another.exists() and _state(engine) == ([], [])


def test_a_linked_database_and_a_write_that_a_crash_cut_off(tmp_path):
    (tmp_path / "real").mkdir()
    real, link = tmp_path / "real" / "lcm.db", tmp_path / "lcm.db"
    link.symlink_to(real)
    with sqlite3.connect(link) as connection:
        connection.execute("CREATE TABLE t (x)")
        merge = leaf_prep.PreparedMerge((1, 2), 0, "s", "r", "text", 1, "m")
        prep_file.save(link, "c", [], [merge])
        path = prep_file._file(link, "c")
        assert path.exists() and path == prep_file._file(real, "c") and path.parent.parent == real.parent
        old, new, foreign = (path.with_suffix(f".{name}.tmp") for name in ("1", "2", "notes"))
        for file in (old, new, foreign):
            file.write_text("half")
        os.utime(old, (1, 1)), os.utime(foreign, (1, 1))
        prep_file.load(link, "c")
        assert not old.exists() and new.exists()  # another process may just be writing the new one
        assert foreign.exists()
        foreign.unlink()
        prep_file._purge(connection, "SELECT ?", ("S",))
        assert not list(path.parent.iterdir())


def test_the_end_of_another_engine_costs_nothing(prepared, provider):
    """Hermes closes the short-lived agent of a /compress, or another chat's, while this chat has summaries ready."""
    ready, _ = prepared
    engine, view = ready()
    before = _state(engine)
    other = LCMEngine(config=engine._config)
    other.on_session_start("T", platform="telegram", context_length=60_000, conversation_id="another chat")
    assert _state(engine) == before
    other.shutdown()
    assert _state(engine) == before
    calls = len(provider.calls)
    engine.compress(view, current_tokens=tokens.count_messages_tokens(view))
    assert len(provider.calls) == calls and leaf_prep.status()["promoted"]


@pytest.mark.parametrize("moment", ["session start", "compaction", "deletion"])
@pytest.mark.parametrize("on", [False, True], ids=["off", "on"])
def test_foreign_files_in_the_folder_stay(sweep, provider, moment, on):
    """The folder's name comes from the database's alone, so it can be somebody's own."""
    engine = sweep(leaves=3, background_merge_prep_enabled=on)
    engine._config.background_leaf_prep_enabled = on
    view, folder = _crossing_view(engine), prep_file.folder(engine._store.db_path)
    engine.ingest(view)
    own = prep_file._file(engine._store.db_path, "another chat")
    foreign = [folder / name for name in ("letter.txt", "another-chat.json", "a" * 31 + ".json", "a" * 32 + ".json.bak", own.stem + ".x.tmp")]
    (folder / "a folder").mkdir(parents=True)
    for file in (own, own.with_suffix(".77.tmp"), *foreign):
        file.write_text("{}")
    if moment == "session start":
        engine.on_session_start("S", platform="telegram", context_length=60_000, conversation_id="conv")
    elif moment == "compaction":
        engine.compress(view, current_tokens=tokens.count_messages_tokens(view))
    else:
        engine._store.delete_session_messages("another session")
    assert all(file.read_text() == "{}" for file in foreign) and (folder / "a folder").is_dir()
    assert own.exists() is (on and moment != "deletion")


@pytest.mark.parametrize(("prompt", "kept"), [(5, False), (3, True)], ids=["with sender tags", "without them"])
def test_leaves_made_for_other_sender_platforms_are_dropped_at_the_start(prepared, monkeypatch, prompt, kept):
    """Their input names who wrote what, so the setting is part of them. Otherwise only the compaction finds it out."""
    ready, restart = prepared
    engine, _ = ready(summary_input_stamps=True, summary_prompt_version=prompt)
    leaves, _ = _state(engine)
    assert _state(restart(engine, monkeypatch, summary_sender_platforms="slack"))[0] == (leaves if kept else [])


def test_a_chat_that_leaves_the_memory_keeps_its_file(prepared, monkeypatch, provider):
    """The room is for the whole process. The oldest chat reads its file again at its next turn or compaction."""
    ready, restart = prepared
    engine, view = ready()
    before, saved = _state(engine), _file(engine).read_text()
    leaf_prep.restore(engine)  # it has looked for its file once already
    monkeypatch.setattr(leaf_prep, "_LEAVES_PER_PROCESS", len(before[0]) + 4)
    other = LCMEngine(config=engine._config)
    try:
        other.on_session_start("T", platform="telegram", context_length=60_000, conversation_id="other")
        _turn_end(other, view, tokens_now=55_000)
        assert leaf_prep.status()["cached_leaves"] <= len(before[0]) + 4 and _state(engine) == ([], [])
        assert _file(engine).read_text() == saved
        calls = len(provider.calls)
        engine._prepare_leaves_after_turn(view)
        assert leaf_prep._LEAF_PREP.wait_idle(60)
        assert _state(engine) == before and len(provider.calls) == calls
        assert leaf_prep.status()["cached_leaves"] <= len(before[0]) + 4  # reading obeys the limit, too
    finally:
        other.shutdown()


def test_a_chat_with_unsaved_changes_or_a_job_stays_in_the_memory(prepared, monkeypatch):
    ready, _ = prepared
    engine, _ = ready()
    prep, key = leaf_prep._LEAF_PREP, (str(engine._store.db_path), "conv")
    monkeypatch.setattr(leaf_prep, "_LEAVES_PER_PROCESS", 1)
    for waiting in (prep._changed, prep._jobs):
        with prep._condition:
            waiting[key] = True
            prep._make_room_locked((key[0], "another"))
            assert key in prep._cache
            del waiting[key]
    with prep._condition:  # the job runs: its first leaf goes behind those in the memory, and both into the file
        monkeypatch.setattr(prep, "_job", SimpleNamespace(key=key))
        prep._make_room_locked((key[0], "another"))
        assert key in prep._cache
        monkeypatch.setattr(prep, "_job", None)
        prep._make_room_locked((key[0], "another"))
    assert _state(engine) == ([], []) and _file(engine).exists()


def test_a_chat_whose_turn_ends_stays_until_its_job_waits(prepared, monkeypatch, provider):
    """Another chat needs room just between the look and the new job, which counts on what is in the memory."""
    ready, _ = prepared
    engine, view = ready()
    prep, key = leaf_prep._LEAF_PREP, (str(engine._store.db_path), "conv")
    before, calls, enqueue = _state(engine), len(provider.calls), prep.enqueue
    prep._cache[key[0], "another"] = list(before[0])  # a chat that was prepared after this one
    monkeypatch.setattr(leaf_prep, "_LEAVES_PER_PROCESS", 1)

    def after_another(job):
        with prep._condition:
            prep._make_room_locked((key[0], "a third"))
        return enqueue(job)

    monkeypatch.setattr(prep, "enqueue", after_another)
    engine._prepare_leaves_after_turn(view)
    assert prep.wait_idle(60)
    assert _state(engine) == before and len(provider.calls) == calls and (key[0], "another") not in prep._cache
    with prep._condition:
        prep._make_room_locked((key[0], "a third"))
    assert key not in prep._cache  # its job is done


@pytest.mark.parametrize(("failure", "read_again"), [
    (OSError(errno.EMFILE, "too many open files"), True), (PermissionError(errno.EACCES, "closed"), False),
    (NotADirectoryError(errno.ENOTDIR, "a file has the name of the folder"), False)], ids=["for a moment", "closed", "no folder"])
def test_a_file_that_cannot_be_read(prepared, monkeypatch, provider, failure, read_again):
    """For a moment: it is left alone and read at the next turn. For good: it is replaced, or this chat never prepares again."""
    ready, restart = prepared
    engine, view = ready()
    before, saved, read, calls = _state(engine), _file(engine).read_text(), prep_file.Path.read_text, len(provider.calls)

    def fails(path, *args, **kwargs):
        if path.suffix == ".json":
            raise failure
        return read(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(prep_file.Path, "read_text", fails)
        new = restart(engine, monkeypatch)
        _turn_end(new, view, tokens_now=55_000)
        assert (len(provider.calls) == calls) is read_again
    if read_again:
        assert _file(new).read_text() == saved
        _turn_end(new, view, tokens_now=55_000)
        assert _state(new) == before and len(provider.calls) == calls


def test_what_could_not_be_saved_stays_and_is_saved_later(prepared, monkeypatch):
    ready, restart = prepared
    engine, view = ready()
    prep, key, replace = leaf_prep._LEAF_PREP, (str(engine._store.db_path), "conv"), os.replace

    def full(*_args):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(prep_file.os, "replace", full)
        with prep._condition:
            del prep._cache[key][-1]
            prep._changed[key] = True
        prep.save_changed()
        patch.setattr(leaf_prep, "_LEAVES_PER_PROCESS", len(prep._cache[key]))
        with prep._condition:
            prep._cache[key[0], "another"] = prep._cache[key][:1]  # younger, but its file is up to date
            prep._make_room_locked((key[0], "a third"))
        assert list(prep._cache) == [key]
        engine_state = _state(engine)
    prep.save_changed()
    assert len(json.loads(_file(engine).read_text())["leaves"]) == len(engine_state[0]) and not prep._changed
    with monkeypatch.context() as patch:  # the engine ends while the write fails: its file stays as it is
        patch.setattr(prep_file.os, "replace", lambda *args: prep.discard(key[0]) or full())
        with prep._condition:
            prep._changed[key] = True
        prep.save_changed()
    prep.save_changed()
    assert replace is os.replace and _state(restart(engine, monkeypatch)) == engine_state


def test_a_refused_leaf_does_not_come_back_from_a_file_that_stays(prepared, monkeypatch):
    """The compaction's end can't delete the file, and the chat's next turn looks for prepared leaves."""
    ready, _ = prepared
    engine, view = ready()
    leaves, _ = _state(engine)

    def stays(*_args, **_kwargs):
        raise PermissionError("no")

    with monkeypatch.context() as patch:
        patch.setattr(prep_file.Path, "unlink", stays)
        patch.setattr(prep_file.os, "replace", stays)
        with leaf_prep.compress_in_flight(engine._config):
            leaf_prep.reject(str(engine._store.db_path), "conv", leaves, "host_unit_split")
        assert _file(engine).exists()
        leaf_prep.restore(engine)
        assert not _state(engine)[0]


@pytest.mark.parametrize("unsaved", [False, True])
def test_a_chat_whose_merges_left_the_memory_reads_its_file_again(prepared, unsaved):
    """The 65th chat with merges pushes the oldest one out. What this one has used or refused meanwhile stays gone."""
    ready, _ = prepared
    engine, _ = ready()
    prep, key = leaf_prep._LEAF_PREP, (str(engine._store.db_path), "conv")
    with prep._condition:
        del prep._cache[key]
        prep._changed[key] = True
    prep.save_changed()
    leaf_prep.restore(engine)
    _, merges = _state(engine)
    with prep._condition:
        if unsaved:
            del prep._merges[key][merges[0].source_ids]
            prep._changed[key] = True
        for number in range(64):
            prep._touch_merge_state_locked((key[0], f"chat {number}"))
    assert merges and _state(engine) == ([], [])
    leaf_prep.restore(engine)
    assert _state(engine) == ([], [] if unsaved else merges)


def test_a_disk_that_stays_full_does_not_fill_the_memory(prepared, monkeypatch, caplog):
    """A chat that can't be saved stays as long as another one can go. It gives way before the limit is broken for good."""
    ready, _ = prepared
    engine, _ = ready()
    prep, key = leaf_prep._LEAF_PREP, (str(engine._store.db_path), "conv")
    leaves, _ = _state(engine)
    others = [(key[0], f"chat {number}") for number in range(3)]
    prep_file.save(*others[0], leaves, [])

    def full(*_args):
        raise OSError(errno.ENOSPC, "disk full")

    monkeypatch.setattr(leaf_prep, "_LEAVES_PER_PROCESS", 3 * len(leaves))
    with monkeypatch.context() as patch:
        patch.setattr(prep_file.os, "replace", full)
        caplog.clear()
        prep._jobs[key] = None  # the oldest one's job waits
        for other in (key, *others):
            with prep._condition:
                prep._cache[other] = list(leaves)
                prep._changed[other] = True
                prep._make_room_locked(other)
            prep.save_changed()
        del prep._jobs[key]
    assert list(prep._cache) == [key, *others[1:]] and others[0] not in prep._changed
    assert len([line for line in caplog.messages if "could not keep" in line]) == 1
    prep.save_changed()
    assert not prep._changed and not prep._unsaved and prep_file._file(*others[2]).exists()
    assert prep_file._file(*others[0]).exists()  # what still fits in it is there after a restart


def test_a_second_try_replaces_no_newer_file(prepared, monkeypatch):
    """Another process prepared more for the same chat while this one could not write."""
    ready, _ = prepared
    engine, _ = ready()
    prep, key = leaf_prep._LEAF_PREP, (str(engine._store.db_path), "conv")
    path, newer = _file(engine), _file(engine).read_text().replace(SUMMARY[:5], "Newer")

    def full(*_args):
        raise OSError(errno.ENOSPC, "disk full")

    with monkeypatch.context() as patch:
        patch.setattr(prep_file.os, "replace", full)
        with prep._condition:
            prep._changed[key] = True
        prep.save_changed()
    path.write_text(newer)
    os.utime(path, (2_000_000_000, 2_000_000_000))
    prep.save_changed()
    assert path.read_text() == newer and not prep._changed and not prep._unsaved


def test_a_file_is_read_after_the_write_that_has_begun(prepared, monkeypatch):
    """A leaf is refused, and the chat leaves the memory while the file still holds the old state."""
    ready, _ = prepared
    engine, _ = ready()
    prep, key, save = leaf_prep._LEAF_PREP, (str(engine._store.db_path), "conv"), prep_file.save
    leaves, _ = _state(engine)
    readers = []

    def slow(*args, **kwargs):
        with prep._condition:  # the mark is gone, the file is not written yet
            prep._make_room_locked((key[0], "another"))
        readers.append(threading.Thread(target=leaf_prep.restore, args=(engine,)))
        readers[0].start()
        readers[0].join(0.5)
        return save(*args, **kwargs)

    monkeypatch.setattr(leaf_prep, "_LEAVES_PER_PROCESS", 1)
    monkeypatch.setattr(prep_file, "save", slow)
    with prep._condition:
        prep._remove_locked(key, leaves[4:], "fence_conflict")
    prep.save_changed()
    monkeypatch.setattr(prep_file, "save", save)
    readers[0].join(10)
    assert _state(engine)[0] == leaves[:4]


def test_no_file_without_preparation(sweep, provider):
    engine = sweep(leaves=3)
    engine._config.background_leaf_prep_enabled = False
    view = _crossing_view(engine)
    engine.ingest(view)
    engine.last_prompt_tokens = 55_000
    engine._prepare_leaves_after_turn(view)
    engine.compress(view, current_tokens=tokens.count_messages_tokens(view))
    assert not prep_file.folder(engine._store.db_path).exists()


def test_every_field_comes_back(tmp_path):
    leaf = leaf_prep._AnnotatedPreparedLeaf(
        session_id="S", conversation_id="c", start_frontier=3, covered_store_ids=(4, 5), coverage_digest="d",
        route_fingerprint="r", summary="日本語 \ud83d " + SUMMARY, level=1, model="m", source_tokens=9, summary_tokens=2,
        excluded_store_ids=(1,), date_audit=DateAudit(2, (date(2026, 12, 25),)), user_origins=(((4, 5), True),),
        stamp_times=((4, 1.5, None), (5, None, "x")),
    )
    merge = leaf_prep.PreparedMerge((1, 2), 0, "s", "r", "text", 1, "m")
    prep_file.save(tmp_path / "lcm.db", "c", [leaf], [merge])
    leaves, merges = prep_file.load(tmp_path / "lcm.db", "c")
    assert leaf_prep._AnnotatedPreparedLeaf(**leaves[0]) == leaf and leaf_prep.PreparedMerge(**merges[0]) == merge
