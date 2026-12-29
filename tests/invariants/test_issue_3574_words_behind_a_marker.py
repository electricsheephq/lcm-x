"""#3574: LCM-X keeps a long message in a file and shows a marker for it. Words that are joined to that marker later are the
person's own: they get a stored row, and a summary reads them or they stay in the list (I1, I2)."""

import pytest

from hermes_lcm import externalize
from tests.invariants.test_issue_3802_cut_after_undo import SID, chat  # noqa: F401


@pytest.mark.parametrize("ids", [True, False], ids=["ids", "no-ids"])
@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
@pytest.mark.parametrize("late", [False, True], ids=["", "a message was stored late"])
def test_words_joined_to_the_marker_of_a_summarised_message(chat, late, mode, ids, monkeypatch):  # noqa: F811
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    chat = chat(6, ids=ids)
    if late:
        chat.say("user")
        chat.rows.insert(5, chat.rows.pop())
    chat.dropped_compaction("stop")
    assert any(3 in call for call in chat.paid), "a summary covers the message before the words come"
    marker = externalize.maybe_externalize_payload(
        chat.rows[2]["content"], role="user", session_id=SID, config=chat.engine._config,
        hermes_home=chat.engine._hermes_home, force=True)["placeholder"]
    chat.rows[2] = {**chat.rows[2], "content": marker + "\n\n[m9001] new words"}
    chat.go_on()
    assert any("[m9001]" in str(row["content"]) for row in chat.stored)
    assert any(9001 in call for call in chat.paid) or any("[m9001]" in str(row["content"]) for row in chat.rows)
