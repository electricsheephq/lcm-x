"""I1 with a host that shows the send time before user rows (#3774, Hermes ``gateway.message_timestamps``).

One chat, lived twice: with the times and without. The agent is built anew at every turn and the chat is compacted twice,
the first time with a question glued behind LCM's own block. The time is how the host shows a row, not a new row: both
must end with the same rows in the store, and no summary may be written from LCM's own block.
"""
from itertools import count
import re
from shutil import copytree

import pytest

from hermes_lcm import host_uid_emit
from hermes_lcm.engine import LCMEngine

from tests.invariants import test_issue_3211_stuck_window_reset as stuck
from tests.test_host_time_prefix_summary import an_older_version, hermes as hermes, loaded, stamped
from tests.test_issue_1162_retained_escape import lines as lines
from tests.test_issue_1674_known_ids import PAD, Chat, deepcopy, opened, started, stored
from tests.test_issue_581_582_store_complete_survival import summaries as summaries

pytestmark = pytest.mark.issue(3774)
TIME = re.compile(r"\[[A-Z][a-z]{2} \d{4}-\d\d-\d\d \d\d:\d\d:\d\d UTC\] ")


def without_time(rows):
    return [{**row, "content": TIME.sub("", row["content"], count=1)} if TIME.match(str(row["content"])) else row
            for row in rows]


def saved(chat, rows, returned):
    """The host's record after a compaction: its own rows with their clean text, and LCM's block as LCM returned it."""
    own = {row["message_uid"]: row for row in rows}
    return [own[row["message_uid"]] if "Summary (d" not in str(row["content"]) and row.get("message_uid") in own
            else chat.row(f"block-{next(chat.clock)}", row["role"], row["content"]) for row in returned]


def talked(path, show, turns, compacted, said=None):
    """The chat, and the host's rows after it. ``said``: what the person wrote in a turn, by its number."""
    chat, rows, glued = Chat(), [], 0
    said = {**dict.fromkeys((3, 4, 11, 15), "yes"), **(said or {})}
    path.mkdir()
    for number in range(turns):
        turn = chat.turn(f"t{number}", texts=(said.get(number), None, None))
        with opened(path) as engine:
            live = show([*loaded(rows), turn[0]])
            engine.ingest(deepcopy(live))
            live, rows = [*live, *turn[1:]], [*rows, *turn]
            engine.ingest(deepcopy(live))
            if number in compacted:
                live = engine.compress(deepcopy(live), current_tokens=40_000, force=True)
                assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
                rows = saved(chat, rows, live)
                glued += not rows[0]["content"].endswith("]")
                engine.ingest(deepcopy(live))
    assert glued, "the shape under test: a question behind LCM's own block in one row"
    return chat, loaded(rows)


@pytest.mark.parametrize("edges", ["{}", "{}\n", "\n {}"], ids=["words", "a line", "blanks in front"])
def test_the_store_is_the_same_with_and_without_the_hosts_times(tmp_path, summaries, edges):
    said = {number: edges.format(f"and lamp {number}?") for number in (2, 7, 8, 12, 17)}

    def lived(path, show):
        """(stored rows, rows behind the summaries), each as role and text without the host's time."""
        _chat, rows = talked(path, show, 18, (8, 14), said)
        with opened(path) as engine:
            engine.ingest(deepcopy(show(rows)))
            kept = {row["store_id"]: (row["role"], TIME.sub("", str(row["content"])))
                    for row in engine._store.get_session_messages("S", limit=100_000)}
            leaves = [node for node in engine._dag.get_session_nodes("S") if node.source_type == "messages"]
            return list(kept.values()), [[kept[at] for at in node.source_ids] for node in leaves]

    rows, sources = lived(tmp_path / "plain", list)
    assert len(rows) == 18 * 4 and len(sources) == 2
    assert lived(tmp_path / "times", stamped) == (rows, sources)


@pytest.mark.parametrize("host_ids", [True, False], ids=["host ids", "no host ids"])
@pytest.mark.parametrize("case", ["times from the start", "times turned on later", "a pasted time"])
def test_a_question_glued_behind_our_block_is_known_again(tmp_path, summaries, monkeypatch, host_ids, case):
    """The question keeps the time the host showed before it, and the row it stands in has the block's own time. Opened
    from a copy (a restored backup, a moved home) the chat is known by its rows alone, and none may be stored twice."""
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", host_ids)
    turns = count()

    def times(rows):  # turned on later: the question is in the store without its time when it is glued with it
        return list(rows) if case == "times turned on later" and next(turns) < 8 else stamped(rows)

    line = "disk full" + PAD
    said = {2: line, 7: "[Mon 2026-09-21 10:00:00 UTC] " + line} if case == "a pasted time" else {}

    def added(name, show):
        chat, rows = talked(tmp_path / name, show, 9, (8,), said)
        for number, role in enumerate(("user", "assistant") * 4):
            rows += loaded([chat.row(f"short-{number}", role)])
            started(tmp_path / name, show(rows))
        rows.append(chat.row("after", "user"))
        copytree(tmp_path / name, tmp_path / f"{name}-copy")
        return [len(started(tmp_path / f"{name}-copy", show(rows))) for _load in range(3)]

    assert added("times", times) == added("plain", list) == [1, 0, 0]


@pytest.mark.parametrize("turns, compacted", [(10, (8,)), (13, (8,)), (11, (8, 9, 10))], ids=str)
@pytest.mark.parametrize("show", [stamped, list], ids=["times still on", "times turned off"])
def test_a_store_from_an_older_version_takes_only_the_new_row(tmp_path, summaries, monkeypatch, show, turns, compacted):
    """An older version stored LCM's own block behind the time, with a question glued to it. The block is in the chat the
    host sends after the upgrade too, and every row of it must be known again, with the times or without. With 10 and 11
    turns the proof of the compaction still speaks for the chat, and the older version wrote it with the times in it."""
    with an_older_version(monkeypatch):
        chat, rows = talked(tmp_path / "home", stamped, turns, compacted)
        with opened(tmp_path / "home") as engine:
            assert any(r[0] == "user" and TIME.match(r[1]) and "Summary (d" in r[1] for r in stored(engine))
    rows.append(chat.row("after", "user"))
    assert [len(started(tmp_path / "home", show(rows))) for _load in range(3)] == [1, 0, 0]


@pytest.mark.parametrize("later", [False, True], ids=["times from the start", "times turned on later"])
def test_a_stuck_window_is_reset_behind_the_times_too(tmp_path, summaries, lines, monkeypatch, later):
    """#3211's repair proves every copy in the window by its literal text. The time the host shows before it is no part
    of that: not before a row, not before LCM's block, and not before the question glued behind the block."""
    shown, ingest, compress = [not later], LCMEngine.ingest, LCMEngine.compress

    def show(rows):  # every row the host keeps has its clock, LCM's block too, whether the host shows it or not
        return stamped(rows) if shown[0] else without_time(stamped(rows))

    def compacted(self, rows, *args, **kwargs):  # the host keeps the clean text of its rows
        return without_time(compress(self, show(rows), *args, **kwargs))

    monkeypatch.setattr(LCMEngine, "_retained_escape_enabled", True)
    monkeypatch.setattr(LCMEngine, "ingest", lambda self, rows, *args, **kwargs: ingest(self, show(rows), *args, **kwargs))
    monkeypatch.setattr(LCMEngine, "compress", compacted)
    engine, view, _trace = stuck._stalled(tmp_path, lines)
    shown[0] = True
    view, step = stuck._pass(engine, view, lines)
    rows = stuck._rows(engine)
    assert step["reason"] == stuck.LINEAGE
    assert "707 matched copies" in stuck._dry(engine)
    stuck._arm(engine)
    _view, reset = stuck._pass(engine, view, lines)
    assert reset["frontier"] > step["frontier"]
    assert stuck._rows(engine) == rows
    engine.shutdown()
