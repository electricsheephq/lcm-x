"""A broken sidecar is no replay evidence. Keep the mark and the rest of the chat (I1, I2, I4, I8, I9, I11)."""

import io
import json
import os
from copy import deepcopy
from pathlib import Path

import pytest

from hermes_lcm import command, externalize, tools
from hermes_lcm.diagnostics import doctor_guidance_for_check
from tests.harness import (
    ScriptedSummarizer, assistant, call, engine_context, pin_char_counter, prose, stored_rows, tool, user,
)

DAMAGE = {
    "empty": b"",
    "list": b"[]",
    "null": b"null",
    "number": b"42",
    "no-content": b'{"session_id":"S"}',
    "wrong-content": b'{"content":[]}',
    "utf8": b'{"session_id":"S","content":"cut \xe2\x82',
    "json": b'{"session_id":"S","content":"cut',
    "folder": None,
    "denied": None,
}
OPTIONS = dict(window=16_000, fresh_tail_count=6, leaf_chunk_tokens=3000, embeddings_enabled=False)
OUTPUT = "original result " * 400


def save(engine, text, call_id):
    return externalize.maybe_externalize_tool_output(
        text, tool_call_id=call_id, session_id="S", tool_name="probe", force=True,
        config=engine._config, hermes_home=engine._hermes_home,
    )


@pytest.fixture(params=DAMAGE)
def damaged(request, tmp_path, monkeypatch):
    pin_char_counter(monkeypatch)
    ScriptedSummarizer().install(monkeypatch)
    with engine_context(tmp_path, **OPTIONS) as engine:
        saved = save(engine, OUTPUT, "read")
        path = saved["path"]
        if request.param == "folder":
            path.rename(tmp_path / "intact")
            path.mkdir()
        elif request.param == "denied":
            # The worker may run as root. Deny both Path.read_text and the bounded search's os.open.
            def deny(original):
                def checked(file, *args, **kwargs):
                    if not isinstance(file, int) and Path(file) == path:
                        raise PermissionError("test denial")
                    return original(file, *args, **kwargs)
                return checked

            monkeypatch.setattr(io, "open", deny(io.open))
            monkeypatch.setattr(os, "open", deny(os.open))
        else:
            path.write_bytes(DAMAGE[request.param])
        before = path.stat()
        yield engine, path.name, saved["placeholder"]
        after = path.stat()
        assert (after.st_ino, after.st_mtime_ns, after.st_size) == (before.st_ino, before.st_mtime_ns, before.st_size)


@pytest.mark.parametrize("cold", [False, True], ids=["warm", "cold"])
@pytest.mark.parametrize("system", [False, True], ids=["bare", "system"])
def test_compaction_keeps_the_mark_and_covers_every_cut(damaged, tmp_path, cold, system):
    engine, _, mark = damaged
    history = [row for i in range(24) for row in (user(prose(960, i)), assistant(prose(960, 100 + i)))]
    history += [
        user("last question"), assistant("looking", [call("read")]), tool("read", mark), assistant("last answer"),
    ]
    view = ([{"role": "system", "content": "instructions"}] if system else []) + history
    engine.ingest(view)
    if cold:
        engine.shutdown()
        with engine_context(tmp_path, **OPTIONS) as restarted:
            check_compaction(restarted, view, mark)
    else:
        check_compaction(engine, view, mark)


def check_compaction(engine, view, mark):
    expected = [(m["role"], m["content"]) for m in view]
    result = engine.compress(view, current_tokens=15_000)
    assert result and len(result) < len(view)
    text = "\n".join(str(m["content"]) for m in result)
    assert "Earlier turns." in text and "last question" in text and result[-1]["content"] == "last answer"
    assert [c["id"] for m in result for c in m.get("tool_calls", [])] == ["read"]
    assert [(m["tool_call_id"], m["content"]) for m in result if m["role"] == "tool"] == [("read", mark)]
    rows = stored_rows(engine)
    assert [(r["role"], r["content"]) for r in rows] == expected
    # A summary left on disk cannot cover a cut unless it reaches the model.
    covered = set()
    for node in engine._dag.get_session_nodes("S"):
        assert f"node {node.node_id})]" in text
        covered.update(engine._dag.source_message_ids(node.node_id, limit=len(rows)))
    assert covered and all(r["store_id"] in covered or r["content"] in text for r in rows)
    engine.ingest(result)
    assert [r["store_id"] for r in stored_rows(engine)] == [r["store_id"] for r in rows]


@pytest.mark.parametrize("kind", [None, *(kind for kind, data in DAMAGE.items() if data is not None)])
def test_new_messages_are_stored_after_a_restart_beside_a_damaged_file(tmp_path, kind):
    """Hermes sends the raw result again. Its damaged file must not end the storing of the turns behind it."""
    log = "".join(f"line {i} of a log file\n" for i in range(2000))
    chat = [user("look at the log"), assistant("looking", [call("read")]), tool("read", log), assistant("done")]
    later = [user("and now?"), assistant("still done"), user("thanks"), assistant("welcome")]
    chat, later = ([dict(row, timestamp=1_790_000_000.0 + start + i) for i, row in enumerate(rows)]
                   for start, rows in ((0, chat), (10, later)))
    options = dict(window=200_000, embeddings_enabled=False)
    with engine_context(tmp_path, **options) as engine:
        engine.ingest(deepcopy(chat))
        before = [(r["role"], r["content"]) for r in stored_rows(engine)]
        folder = externalize.get_large_output_storage_dir(engine._config, hermes_home=engine._hermes_home, create=False)
        saved, = folder.glob("*.json")
        if kind:
            saved.write_bytes(DAMAGE[kind])
    for turns in (2, 4):
        with engine_context(tmp_path, **options) as engine:
            engine.ingest(deepcopy(chat + later[:turns]))
            assert [(r["role"], r["content"]) for r in stored_rows(engine)] == before + [
                (r["role"], r["content"]) for r in later[:turns]]


def test_a_chat_is_stored_after_a_kill_while_its_large_result_was_written(tmp_path):
    """The cut lies inside a character, and no message names the file yet. The same result comes again at the start."""
    log = "".join(f"Zeile {i}: sch\u00f6nes Wetter\n" for i in range(2000))
    chat = [dict(row, timestamp=1_790_000_000.0 + i) for i, row in enumerate(
        [user("look at the log"), assistant("looking", [call("read")]), tool("read", log), assistant("done")])]
    options = dict(window=200_000, embeddings_enabled=False)
    for home in ("whole", "killed"):
        (tmp_path / home).mkdir()
    with engine_context(tmp_path / "whole", **options) as engine:
        engine.ingest(deepcopy(chat))
        folder = externalize.get_large_output_storage_dir(engine._config, hermes_home=engine._hermes_home, create=False)
        whole, = folder.glob("*.json")
        data = whole.read_bytes()
    with engine_context(tmp_path / "killed", **options) as engine:
        folder = externalize.get_large_output_storage_dir(engine._config, hermes_home=engine._hermes_home, create=True)
        (folder / whole.name).write_bytes(data[:data.index("\u00f6".encode(), 20_000) + 1])
        engine.ingest(deepcopy(chat))
        rows = stored_rows(engine)
        assert [r["role"] for r in rows] == [r["role"] for r in chat]
        result = json.loads(engine.handle_tool_call("lcm_expand", {
            "externalized_ref": externalize.extract_externalized_ref(rows[2]["content"])}))
        assert result["content"].startswith("Zeile 0")


def test_expand_explains_damage(damaged):
    engine, ref, _ = damaged
    for extra in ({}, {"session_id": "S"}):
        result = json.loads(engine.handle_tool_call("lcm_expand", {"externalized_ref": ref, **extra}))
        assert "damaged" in result["error"] and "content" not in result


def test_search_still_finds_intact_result(damaged):
    engine, ref, _ = damaged
    intact = save(engine, "needle in good file", "other")
    args = {"query": "needle", "content_scope": "externalized"}
    result = json.loads(engine.handle_tool_call("lcm_grep", args))
    assert [hit["ref"] for hit in result["results"]] == [intact["path"].name]
    named = json.loads(engine.handle_tool_call("lcm_grep", {**args, "externalized_refs": [ref]}))
    assert "not readable" in named["error"]


def test_doctor_counts_damage(damaged):
    engine, _, mark = damaged
    engine.ingest([user("look"), assistant("looking", [call("read")]), tool("read", mark)])
    report = json.loads(tools.lcm_doctor({}, engine=engine))
    check = next(c for c in report["checks"] if c["check"] == "payload_storage")
    assert check["detail"].get("externalized_payload_damaged") == 1, check["status"]
    assert check["status"] == "warn"
    for damaged_files, harmless in ((0, True), (1, False)):
        detail = {"heartbeat_noise_rows": [1], "externalized_payload_damaged": damaged_files}
        assert ("safe to ignore" in str(doctor_guidance_for_check({**check, "detail": detail}))) is harmless
    text = command._doctor_text(engine)
    assert "externalized_payload_damaged: 1" in text and "payload_storage: 1 saved file(s) damaged" in text
    assert "status: ok" not in text and "issues: none" not in text


def test_damage_supplies_no_identity_or_reuse_evidence(damaged):
    engine, ref, mark = damaged
    opts = dict(config=engine._config, hermes_home=engine._hermes_home)
    assert engine._message_replay_identity(tool("read", mark))[1] == mark
    assert externalize.load_externalized_payload(ref, **opts) is None
    assert externalize.find_externalized_payload_for_message(OUTPUT, tool_call_id="read", **opts) is None
    assert externalize.find_externalized_tool_result_content_for_call(tool_call_id="read", **opts) is None
    assert not externalize.externalized_tool_result_has_persisted_output_marker(ref, **opts)
    assert externalize.reassign_externalized_payloads("S", "other", **opts) == 0
