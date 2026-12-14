"""#3560: Hermes v0.23.4 and newer show the saved output of a command or of the code tool as its start and its end. Its
full text is still taken into the store, and a restart stores nothing twice."""
import tempfile
from copy import deepcopy

import pytest

from hermes_lcm import host_uid_emit, ingest_persisted
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.externalize import extract_externalized_ref, load_externalized_payload
from hermes_lcm.ingest_protection import recover_hermes_persisted_output
from tests import test_issue_1674_known_ids as known_ids
from tests import test_issue_2539_child_marker_compare as child_end
from tests.invariants import test_issue_2539_offcurrent_marker_end as older_end
from tests.test_issue_1931_delegate_children import host  # noqa: F401
from tests.test_issue_2055_ingest_ledger_writes import engines  # noqa: F401

OUTPUT = "\n".join(f"build line {i}: value {i * 37 % 1009} checked" for i in range(2_000)) + "\nFAILED the last test"
LEAD = '<tool-result-metadata>\n{\n "exit_code": 1,\n "text_field": "output"\n}\n</tool-result-metadata>\n\n'
TRAIL = '\n\n<tool-result-metadata>\n{\n "files": [\n  "a.txt"\n ]\n}\n</tool-result-metadata>\n'


def _note(path, full, preview):
    """tools/results.py: _build_persisted_message."""
    return (f"<persisted-output>\nThis tool result was too large ({len(full):,} characters, {len(full) / 1024:.1f} KB).\n"
            f"Full output saved to: {path}\n"
            "Use the read_file tool with offset and limit to access specific sections of this output.\n\n"
            f"Preview (first {len(preview)} chars):\n{preview}\n...\n</persisted-output>")


def _saved(home, output=OUTPUT, *, trail="", newline="\n", path=None):
    """The file, its text and the note, as Hermes v1.0.2 writes them for a result with an exit code (tools/results.py:
    _head_tail_preview)."""
    path = path or home / "cache" / "spillover" / "call_1.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    full = LEAD + output + trail
    path.write_bytes(full.replace("\n", newline).encode("utf-8"))
    tail = output[-400:]
    tail = tail[tail.index("\n") + 1:]
    head = output[:1_500 - len(LEAD) - len(tail) - 96]
    head = head[:head.rfind("\n") + 1]
    hidden = len(output) - len(head) - len(tail)
    return path, full, _note(path, full, f"{LEAD}{head}\n[... {hidden:,} chars elided ...]\n{tail}")


@pytest.mark.parametrize("output, trail, newline", [
    (OUTPUT, "", "\n"),
    (OUTPUT, TRAIL, "\n"),
    (OUTPUT, "", "\r\n"),
    (OUTPUT + "\n\n", TRAIL, "\n"),
    (OUTPUT, TRAIL.replace('"a.txt"', '"a.txt </tool-result-metadata> quoted"'), "\n"),
    ("a log that quotes the line:\n[... 12 chars elided ...]\nnext\n" + OUTPUT, "", "\n"),
    (OUTPUT + "\n[... 1,234 chars elided ...]\nend of the log", "", "\n"),
], ids=["command", "more fields behind the output", "Windows file", "line breaks at the end", "a quoted closing tag in the fields", "quoted at the start",
        "quoted at the end"])
def test_the_full_output_is_recovered(tmp_path, output, trail, newline):
    _, full, note = _saved(tmp_path, output, trail=trail, newline=newline)
    assert recover_hermes_persisted_output(note, hermes_home=tmp_path) == full


@pytest.mark.parametrize("change", ["end", "start", "count", "shifted"])
def test_a_file_that_the_note_does_not_show_is_refused(tmp_path, change):
    path, full, note = _saved(tmp_path)
    if change == "end":
        path.write_text(full[:-4] + "TEST", encoding="utf-8")
    elif change == "start":
        path.write_text(full.replace("build line 3:", "build line 4:", 1), encoding="utf-8")
    elif change == "count":
        hidden = note.split("[... ")[1].split(" chars")[0]
        note = note.replace(hidden, f"{int(hidden.replace(',', '')) - 1:,}")
    else:  # the same length, the end one character further on
        path.write_text(full[:5_000] + "x" + full[5_000:-1], encoding="utf-8")
    assert len(path.read_text(encoding="utf-8")) == len(full)
    assert recover_hermes_persisted_output(note, hermes_home=tmp_path) is None


@pytest.mark.parametrize("trail", [TRAIL + "more of the log\n" + TRAIL, TRAIL + "more of the log"],
                         ids=["two blocks with text between", "text behind the block"])
def test_behind_the_shown_end_the_file_holds_one_block_of_fields_at_most(tmp_path, trail):
    _, full, note = _saved(tmp_path, trail=trail)
    assert recover_hermes_persisted_output(note, hermes_home=tmp_path) is None


@pytest.mark.parametrize("lead", ["", LEAD], ids=["plain text", "a copied command log"])
def test_a_quoted_gap_line_in_a_note_without_a_gap_is_text(tmp_path, lead):
    """Every other result is shown by its start only. Such a line then stands in the file as it stands in the note."""
    path, quoted = tmp_path / "cache" / "spillover" / "call_1.txt", "\n[... 27 chars elided ...]\n"
    path.parent.mkdir(parents=True)
    full = f"{lead}a report{quoted}its next line\n" + "more\n" * 5_000
    note = _note(path, full, full[:len(lead) + 1_000])
    path.write_text(full, encoding="utf-8")
    assert recover_hermes_persisted_output(note, hermes_home=tmp_path) == full
    path.write_text(full.replace(quoted, "x" * 27), encoding="utf-8")
    assert recover_hermes_persisted_output(note, hermes_home=tmp_path) is None


def test_a_quoted_gap_line_with_a_number_too_long_to_read_is_text():
    shown = f"{LEAD}start\n[... {'9' * 5_000} chars elided ...]\nend"
    assert not ingest_persisted._starts_with_persisted_preview(f"{LEAD}start and something else", shown)


def _chat(note, stamped, turns=2):
    call = {"id": "call_1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
    rows = [{"role": "user", "content": "run the build"}, {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_1", "content": note}, {"role": "assistant", "content": "one test fails"}]
    for turn in range(1, turns):
        rows += [{"role": "user", "content": f"question {turn}"}, {"role": "assistant", "content": f"answer {turn}"}]
    return [dict(row, timestamp=1_000.0 + i) if stamped else row for i, row in enumerate(rows)]


def _store_after(tmp_path, *starts):
    """The plugin starts once for each entry and gets its lists in turn. Returns the number of stored rows and the saved
    texts of the stored tool results."""
    for lists in starts:
        engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db")), hermes_home=str(tmp_path))
        try:
            engine.on_session_start("S", platform="telegram", context_length=200_000, conversation_id="conv")
            for rows in lists:
                engine.ingest(deepcopy(rows))
            stored = engine._store.get_session_messages("S", limit=100)
            refs = [extract_externalized_ref(row["content"]) for row in stored if row["role"] == "tool"]
            texts = [(load_externalized_payload(ref, config=engine._config, hermes_home=str(tmp_path)) or {}).get("content")
                     if ref else None for ref in refs]
        finally:
            engine.shutdown()
    return len(stored), texts


@pytest.mark.parametrize("stamped", [True, False], ids=["message times", "no message times"])
def test_the_store_holds_the_full_output_and_a_restart_adds_nothing(tmp_path, stamped):
    """Without message times every restart stored the note and all that follows it once more, with the file in place."""
    _, full, note = _saved(tmp_path)
    chat = [_chat(note, stamped, turns) for turns in range(5)]
    assert _store_after(tmp_path, [chat[1], chat[2]], [chat[2]], [chat[3]], [chat[3]], [chat[4]]) == (len(chat[4]), [full])


@pytest.mark.parametrize("stamped", [True, False], ids=["message times", "no message times"])
def test_an_update_in_the_middle_of_a_chat_adds_nothing(tmp_path, monkeypatch, stamped):
    """A store from before this fix holds the note itself. It stays as it is; what comes later is saved whole."""
    _, _, note = _saved(tmp_path)
    chat = [_chat(note, stamped, turns) for turns in range(5)]
    with monkeypatch.context() as before:
        before.setattr(ingest_persisted, "_starts_with_persisted_preview", str.startswith)
        assert _store_after(tmp_path, [chat[1], chat[2]]) == (len(chat[2]), [None])
    assert _store_after(tmp_path, [chat[2]], [chat[3]], [chat[3]], [chat[4]]) == (len(chat[4]), [None])


@pytest.mark.parametrize("scenario", [
    older_end.test_offcurrent_end_stores_final_reply, older_end.test_offcurrent_busy_cold_tail_retry_stores_final_reply,
], ids=["at once", "after a busy store"])
@pytest.mark.parametrize("kind", ["spillover", "tempdir", "pruned"])
def test_the_end_of_an_older_session_keeps_the_last_reply(engines, monkeypatch, tmp_path, kind, scenario):  # noqa: F811
    """#2539's scenarios with the note's current form. Its compare must take the note and the stored output for the same
    row; otherwise the reply behind them is never stored."""
    monkeypatch.setattr(older_end, "_write_output", lambda path: _saved(tmp_path, path=path)[2])
    scenario(engines, monkeypatch, tmp_path, kind)


@pytest.mark.parametrize("grows", [False, True], ids=["same list", "one more row each time"])
def test_a_delegated_child_stores_the_result_once(host, monkeypatch, tmp_path, grows):  # noqa: F811
    monkeypatch.setattr(child_end, "_write_output", lambda path: _saved(tmp_path, path=path)[2])
    child_end.test_three_handovers_and_child_end_store_once(host, "spillover", grows)


@pytest.mark.parametrize("changed", [False, True], ids=["same", "changed"])
def test_a_result_sent_again_behind_a_new_message_is_stored_once(tmp_path, monkeypatch, changed):
    """#1674's scenario with the note's current form: the message id names the stored row, and Hermes' file holds its text."""
    monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    monkeypatch.setattr(known_ids, "_in_hermes_file", lambda path, text: _saved(path, text)[2])
    known_ids.test_a_large_result_that_is_stored_in_a_file(tmp_path, True, changed)


@pytest.mark.parametrize("stamped", [True, False], ids=["message times", "no message times"])
@pytest.mark.parametrize("folder", ["spillover", "tempdir"])
@pytest.mark.parametrize("line", [0, 900, 1_999], ids=["secret in the start", "in the gap", "in the end"])
def test_redaction_that_cuts_the_shown_text_keeps_the_note(tmp_path, monkeypatch, line, folder, stamped):
    """As before this fix. The redacted text would no longer be the one that the host's note shows, and the compare at the
    end of an older session would miss the row and the replies behind it."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    secret, path = "synthetic1234567890abcdef0123456789", tmp_path / "hermes-results" / "call_1.txt"
    _, _, note = _saved(tmp_path, OUTPUT.replace(f"build line {line}:", f"build line {line}: api_key={secret}"),
                        path=path if folder == "tempdir" else None)
    chat = _chat(note, stamped)
    config = LCMConfig(database_path=str(tmp_path / "lcm.db"), sensitive_patterns_enabled=True, sensitive_patterns=["all"])
    late = [{"role": "assistant", "content": text} for text in ("a late reply", "one more")]
    for start in range(1 + stamped):  # without message times a restart can store the note again (#2941), as before
        engine = LCMEngine(config=config, hermes_home=str(tmp_path))
        try:
            engine.on_session_start("S", platform="telegram", context_length=200_000, conversation_id="conv")
            engine.ingest(deepcopy(chat))
            if start == stamped:
                engine.on_session_start("S2", platform="telegram", context_length=200_000, conversation_id="conv2")
                engine.on_session_end("S", deepcopy(chat + late[:1]))
                engine.on_session_end("S", deepcopy(chat + late))
            stored = [row["content"] or "" for row in engine._store.get_session_messages("S", limit=100)]
        finally:
            engine.shutdown()
    assert stored[2].startswith("<persisted-output>") and not any(secret in text for text in stored)
    assert stored[len(chat):] == ["a late reply", "one more"]
