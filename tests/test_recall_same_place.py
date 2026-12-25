"""All chats a person had in one place (one messenger chat, one topic) weigh the same in lcm_recall.

Hermes gives every chat after /new, /resume or a reset the same key, and LCM-X stores it as the conversation. Only the running
chat and the one closed last used to get the weight of "this conversation", so an older decision from the chat closed last
stood above a newer one from any other chat."""

import json
import time

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

HERE, ELSEWHERE = "agent:main:telegram:dm:777", "agent:main:telegram:group:9"
OLD = "About the summer party: we hold it in the courtyard of the old mill. Please keep that in mind."
NEW = "About the summer party: we changed our mind. We hold it in the boathouse at the lake."
QUESTION = "Where is the summer party?"


@pytest.fixture
def engine(tmp_path):
    made = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db"), embeddings_enabled=False))
    yield made
    made.shutdown()


def say(engine, chat, text, days_ago, place=HERE):
    row = engine._store.append(chat, {"role": "user", "content": text}, conversation_id=place)
    engine._store.connection.execute(
        "UPDATE messages SET timestamp = ? WHERE store_id = ?", (time.time() - days_ago * 86_400, row))
    engine._store.connection.commit()


def open_chat(engine, chat, place=HERE):
    engine.on_session_start(chat, conversation_id=place, context_length=200_000)


def found(engine, **args):
    result = json.loads(engine.handle_tool_call("lcm_recall", {"query": QUESTION, **args}))
    assert "error" not in result and not result.get("timeout"), result
    return [(hit["session_id"], hit["score"]) for hit in result["hits"]]


def the_garden_chat_was_closed_last(engine, party=HERE):
    """Monday the mill, Thursday the lake in a chat of its own, then back to Monday's chat. Today a new chat."""
    open_chat(engine, "garden")
    say(engine, "garden", OLD, 6)
    say(engine, "party", NEW, 3, party)
    engine._lifecycle.finalize_session(HERE, "garden")
    open_chat(engine, "today")


def test_the_newer_decision_stands_first_whichever_chat_was_closed_last(engine):
    the_garden_chat_was_closed_last(engine)
    assert [chat for chat, _ in found(engine)][:2] == ["party", "garden"]


def test_another_place_still_weighs_less(engine):
    the_garden_chat_was_closed_last(engine, party=ELSEWHERE)
    assert [chat for chat, _ in found(engine)][:2] == ["garden", "party"]


def test_without_the_preference_only_words_and_age_count(engine):
    the_garden_chat_was_closed_last(engine, party=ELSEWHERE)
    assert [chat for chat, _ in found(engine, scope_bias=0)][:2] == ["party", "garden"]
