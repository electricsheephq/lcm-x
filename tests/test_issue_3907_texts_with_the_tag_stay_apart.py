"""#3907: Hermes takes its memory tags, and the text between two of them, out of a text when it loads the chat. Whatever LCM-X
makes of that, it may not take two different texts for one: every word a person wrote keeps its row."""
import sys
from types import ModuleType

import pytest

from hermes_lcm import host_uid_emit
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_2989_picture_message_once import ANSWER, OPENING, _sanitize, opened, row, stored, turn

pytestmark = pytest.mark.issue(3907)


@pytest.fixture(autouse=True, params=["off", "shadow", "on"])
def id_mode(request, monkeypatch, tmp_path):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", request.param)
    _state_db(tmp_path, [("S", None, None)])
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    package, turns = ModuleType("session_rules"), ModuleType("session_rules.turns")
    package.turns, turns.sanitize_context = turns, _sanitize
    monkeypatch.setitem(sys.modules, "session_rules", package)
    monkeypatch.setitem(sys.modules, "session_rules.turns", turns)


def test_a_message_that_is_only_a_tagged_text_behind_an_unanswered_one(tmp_path):
    joined = row(3, "look\n\n<memory-context>remember the blue door</memory-context>")
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, "look"))
        turn(engine, OPENING, joined, ANSWER)
        assert sum("blue door" in content for content in stored(engine)) == 1
    with opened(tmp_path) as engine:
        turn(engine, OPENING, joined, ANSWER, row(5, "and now?"))
        assert sum("blue door" in content for content in stored(engine)) == 1


@pytest.mark.parametrize("timed", [True, False], ids=["with times", "without times"])
def test_words_between_two_tags_that_are_changed_in_place(tmp_path, timed):
    messages = [{k: v for k, v in m.items() if k == "role" or k == "content" or timed and k == "timestamp"}
                for m in [*OPENING, row(3, "Use <memory-context>Paris</memory-context> please")]]
    with opened(tmp_path) as engine:
        engine._ingest_messages(messages)
        messages[2]["content"] = messages[2]["content"].replace("Paris", "London")
        messages.append({"role": "assistant", "content": "done"})
        engine._ingest_messages(messages)
        assert [sum(word in content for content in stored(engine)) for word in ("Paris", "London")] == [1, 1]


def test_a_question_about_the_tag_behind_an_unanswered_one(tmp_path):
    question = "What does <memory-context> mean?"
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, "look"))
        turn(engine, OPENING, {**row(3, f"look\n\n{question}"), "_merged_turn_prefix": "look"}, ANSWER)
        assert sorted(stored(engine)) == sorted(["hello", "hi", "look", question, "two cats"])
