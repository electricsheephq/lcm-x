"""#3073: a compaction puts a pointer to a file in place of an older large tool result. Hermes keeps the message's id and
saves the short form. When the chat then comes back to a new engine and the list as a whole does not match the store (a
question was taken back, or a stopped tool call left the chat), each message is looked up by its id. The pointer stands for
the stored result: neither the call nor the result is stored again, and nothing else changes."""
import json
from copy import deepcopy

import pytest

from hermes_lcm.externalize import get_large_output_storage_dir
from tests.test_issue_1674_known_ids import (
    Chat, default_mode, keys, lived, loaded, open_call_dropped, opened, question_taken_back, started, stored, summaries)

pytestmark = pytest.mark.issue(3073)
__all__ = ["default_mode", "summaries"]  # fixtures of the imported module: ids on as shipped, a stand-in summary model


def shortened(path, rows, at):
    """The list as Hermes saves it after LCM-X shortened the result at ``at``; the file with the whole result."""
    with opened(path) as engine:
        short = engine._maybe_stub_active_tool_result(rows[at], is_recovery_tool_result=False, threshold_tokens=1)
        folder = get_large_output_storage_dir(engine._config, hermes_home=engine._hermes_home, create=False)
    assert short["content"].startswith("[Externalized tool output:") and short["message_uid"] == rows[at]["message_uid"]
    out = deepcopy(rows)
    out[at] = short
    name = short["content"].rsplit("ref=", 1)[1].rstrip("]").split(";")[0].strip()
    return out, folder / name


def results(rows):
    return [at for at, row in enumerate(rows) if row["role"] == "tool"]


def cut_compaction(path, chat, rows):
    """A compaction whose list the host never takes over (the person stopped the turn). Its summary stays stored."""
    question = chat.row("cut-question", "user")
    with opened(path) as engine:
        engine.compress([*deepcopy(rows), deepcopy(question)], current_tokens=40_000, force=True)
        assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
        return [*rows, question], stored(engine)


@pytest.mark.parametrize("which", ["first", "last", "all"])
@pytest.mark.parametrize("sent", [open_call_dropped, question_taken_back])
def test_a_shortened_result_is_not_stored_again(tmp_path, summaries, sent, which):
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    rows = sent(chat)
    ats = results(rows)
    for at in {"first": ats[:1], "last": ats[-1:], "all": ats}[which]:
        rows, _file = shortened(path, rows, at)
    rows, before = cut_compaction(path, chat, rows)
    for number in range(3):  # three cold starts, each with one more question
        new = chat.row(f"after-{number}", "user")
        rows = [*rows, new]
        assert [row[:3] for row in started(path, rows)] == keys([new])
    with opened(path) as engine:
        assert stored(engine)[:len(before)] == before, "a stored row changed"


@pytest.mark.parametrize("damage", ["file gone", "another text", "another call", "words behind the pointer"])
def test_a_pointer_that_proves_nothing_is_stored_as_before(tmp_path, summaries, damage):
    """The call and what the list says are stored. Nothing is taken for known on the pointer's word alone."""
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    rows = question_taken_back(chat)
    at = results(rows)[0]
    rows, file = shortened(path, rows, at)
    rows, _before = cut_compaction(path, chat, rows)
    if damage == "file gone":
        file.unlink()
    elif damage == "words behind the pointer":
        rows[at]["content"] += "\n\n[OUT-OF-BAND USER MESSAGE: sent while you worked]\nand one more thing\n[/OUT-OF-BAND USER MESSAGE]"
    else:
        payload = json.loads(file.read_text(encoding="utf-8"))
        payload["content" if damage == "another text" else "tool_call_id"] = "something else"
        file.write_text(json.dumps(payload), encoding="utf-8")
    new = chat.row("after", "user")
    assert [row[:3] for row in started(path, [*rows, new])] == keys([*rows[at - 1:at + 1], new])


STOPPED = '{"output": "[Command interrupted]", "exit_code": 130, "error": null}'
NOTICES = {  # what Hermes 1.0.3 to 1.1.0 show in place of a stopped or unanswered call's result
    "side effect": ("[Orphan recovery: interrupted side-effecting tool may have executed; its effect is UNKNOWN. "
                    "Inspect state before retrying.]"),
    "read only": "[Orphan recovery: interrupted read-only tool did not complete.]",
    "dangling": ("[Orphan recovery: this tool may have executed before Hermes stopped; its effect is UNKNOWN. "
                 "Inspect current state before retrying.]"),
    "dangling read only": "[Orphan recovery: this read-only tool did not complete and had no effect.]",
}


@pytest.mark.parametrize("shown,known", [*((text, True) for text in NOTICES.values()),
                                         (NOTICES["read only"] + "\n\nand one more thing", False),
                                         ("[Orphan recovery: read [this] first]", False),
                                         ("[Orphan recovery: the export lost 14 rows]", False)],
                         ids=[*NOTICES, "words behind it", "another text", "other words"])
def test_a_stopped_tool_shown_as_a_notice_is_not_stored_again(tmp_path, shown, known):
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    ask, result = chat.call("stopped-ask", "stopped-call"), chat.result("stopped-result", "stopped-call", STOPPED)
    rows = [*question_taken_back(chat), chat.row("stopped-question", "user"), ask, result, chat.row("stopped-close", "assistant")]
    started(path, rows)
    rows = loaded(rows)
    rows[-2]["content"] = shown
    group = [] if known else rows[-3:-1]
    for number in range(3):
        new = chat.row(f"after-{number}", "user")
        rows = [*rows, new]
        assert [row[:3] for row in started(path, rows)] == keys([*(group if number == 0 else []), new])


@pytest.mark.parametrize("changed", [None, 1, 2])
def test_a_call_with_three_results_stays_whole(tmp_path, changed):
    """One of three results is shortened. Is another one really different, the whole group is stored, never a part."""
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    ids = [f"three-{at}" for at in range(3)]
    ask = chat.row("three-ask", "assistant", "", tool_calls=[
        {"id": one, "type": "function", "function": {"name": "read_file", "arguments": "{}"}} for one in ids])
    group = [ask, *(chat.result(f"three-result-{at}", one) for at, one in enumerate(ids))]
    rows = [*question_taken_back(chat), chat.row("three-question", "user"), *group, chat.row("three-answer", "assistant")]
    started(path, rows)
    started(path, [*loaded(rows), chat.row("taken-again", "user")])
    rows, _file = shortened(path, loaded(rows), len(rows) - 4)
    if changed is not None:
        rows[-4 + changed]["content"] = "cleared"
    new = chat.row("after", "user")
    expected = keys([*(rows[-5:-1] if changed is not None else []), new])
    assert [row[:3] for row in started(path, [*rows, new])] == expected
