"""#3556: Hermes v0.23.6 and newer closes its task list with a line of its own. What the host joins behind it is a new
message: a turn broke off after a compaction, and the user wrote again."""
from copy import deepcopy

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.reconcile import _strip_volatile_host_scaffolding

HEADER = "[Your active task list was preserved across context compression]"
CLOSING = "[End of preserved task list]"
NOTICE = "[Skills pruned during compression — reload before acting on these tasks]\nreload them first."
LISTS = {
    "one entry": "- [ ] 1. check the logs (pending)",
    "entries and a subtask": "- [x] 1. collect (completed)\n  - [>] 2. sort (in_progress)\n- [ ] 3. send (pending)",
    "entry over several lines": "- [ ] 1. first line\n\nsecond line (pending)",
    "closing line inside an entry": f"- [ ] 1. write\n  {CLOSING}\nbelow it (pending)",
    "notice about skills": "- [ ] 1. check the logs (pending)\n\n" + NOTICE,
}
NEXT = "please delete nothing, only list the files"


def _engine(tmp_path):
    engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db")), hermes_home=str(tmp_path / "home"))
    engine.on_session_start("S", context_length=200000, conversation_id="conv")
    return engine


@pytest.mark.parametrize("restart", [False, True], ids=["same process", "after a restart"])
@pytest.mark.parametrize("closed", [True, False], ids=["closed", "without the line"])
@pytest.mark.parametrize("entries", LISTS.values(), ids=LISTS)
def test_the_message_behind_the_list_is_stored_once(tmp_path, entries, closed, restart):
    if CLOSING in entries and not closed:
        pytest.skip("only a Hermes that writes the line indents it")
    rows = [{"role": "user", "content": "first question", "timestamp": 1.0},
            {"role": "assistant", "content": "first answer", "timestamp": 2.0},
            {"role": "user", "content": "second question", "timestamp": 3.0}]
    engine = _engine(tmp_path)
    try:
        engine.ingest(deepcopy(rows))
        rows[-1]["content"] += "\n\n" + "\n".join([HEADER, entries, *([CLOSING] if closed else [])])
        engine.ingest(deepcopy(rows))
        if restart:
            engine.shutdown()
            engine = _engine(tmp_path)
        rows[-1]["content"] += "\n\n" + NEXT
        engine.ingest(deepcopy(rows))
        rows.append({"role": "assistant", "content": "second answer", "timestamp": 5.0})
        engine.ingest(deepcopy(rows))
        stored = [row["content"] for row in engine._store.get_session_messages("S", limit=100)]
    finally:
        engine.shutdown()
    assert sum(NEXT in text for text in stored) == 1, stored
    assert len(stored) == 5 and stored[-1] == "second answer", stored


@pytest.mark.parametrize("entries", LISTS.values(), ids=LISTS)
def test_only_the_list_is_cut(entries):
    block = "\n".join([HEADER, entries, CLOSING])
    assert _strip_volatile_host_scaffolding(f"question\n\n{block}") == "question"
    assert _strip_volatile_host_scaffolding(f"question\n\n{block}\n\n{NEXT}\n\nmore") == f"question\n\n{NEXT}\n\nmore"


def test_an_older_hermes_prints_the_line_inside_an_entry_as_it_is():
    """Every version that writes the closing line indents one inside an entry. An older one does not."""
    block = f"{HEADER}\n- [ ] 1. write\n{CLOSING}\nbelow it\n\nand more (pending)"
    assert _strip_volatile_host_scaffolding(f"question\n\n{block}") == "question"
    assert _strip_volatile_host_scaffolding(f"question\n\n{block}\n\n{NEXT}") == f"question\n\n{NEXT}"


def test_a_closing_line_that_the_user_quotes_is_the_users():
    """The list has none of its own; the one in the user's text behind it ends nothing."""
    behind = f"why is there a line\n{CLOSING}\nin my chat"
    block = f"{HEADER}\n- [ ] 1. check the logs (pending)"
    assert _strip_volatile_host_scaffolding(f"question\n\n{block}\n\n{behind}") == f"question\n\n{behind}"
