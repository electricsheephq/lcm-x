"""In one messenger place a changed decision stands above the old one in lcm_recall, whichever chat was closed last.

Hermes gives every chat after /new, /resume or a reset the same key, and LCM-X stores it as the conversation. The running chat
and the one closed last are preferred. That preference may lift a hit above older ones and above other places, but not above a
newer one from the same place that stands higher without it."""

import json
import time

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.retrieval_core import apply_prior

HERE, ELSEWHERE = "agent:main:telegram:dm:777", "agent:main:telegram:group:9"
MILL = "About the summer party: we hold it in the courtyard of the old mill. Please keep that in mind."
LAKE = "About the summer party: we changed our mind. We hold it in the boathouse at the lake."
QUESTION = "Where is the summer party?"


@pytest.fixture
def engine(tmp_path):
    made = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db"), embeddings_enabled=False))
    yield made
    made.shutdown()


def say(engine, chat, text, days_ago, place=HERE, **fields):
    row = engine._store.append(chat, {"role": "user", "content": text, **fields}, conversation_id=place)
    engine._store.connection.execute(
        "UPDATE messages SET timestamp = ? WHERE store_id = ?", (time.time() - days_ago * 86_400, row))
    engine._store.connection.commit()


def ask_in(engine, chat, *, closed_last=None, **args):
    """The chats with a hit, best first, asked from ``chat``."""
    if closed_last:
        engine.on_session_start(closed_last, conversation_id=HERE, context_length=200_000)
        engine._lifecycle.finalize_session(HERE, closed_last)
    engine.on_session_start(chat, conversation_id=HERE, context_length=200_000)
    result = json.loads(engine.handle_tool_call("lcm_recall", {"query": QUESTION, **args}))
    assert "error" not in result and not result.get("timeout"), result
    return [hit["session_id"] for hit in result["hits"]]


def test_the_newer_decision_stands_first_when_the_old_chat_was_closed_last(engine):
    say(engine, "garden", MILL, 6)
    say(engine, "party", LAKE, 3)
    assert ask_in(engine, "today", closed_last="garden") == ["party", "garden"]


@pytest.mark.parametrize("closed_last, asked_in", [("another", "party"), ("party", "today")])
def test_a_decision_of_the_running_or_the_last_chat_keeps_its_preference(engine, closed_last, asked_in):
    say(engine, "garden", f"{MILL} The summer party, yes, the summer party.", 1.5)  # the better match by its words
    say(engine, "party", LAKE, 1)
    assert ask_in(engine, asked_in, closed_last=closed_last) == ["party", "garden"]
    assert ask_in(engine, asked_in, scope_bias=0) == ["garden", "party"]


def test_another_place_does_not_count(engine):
    say(engine, "garden", MILL, 6)
    say(engine, "group", LAKE, 3, place=ELSEWHERE)
    assert ask_in(engine, "today", closed_last="garden") == ["garden", "group"]
    assert ask_in(engine, "today", scope_bias=0) == ["group", "garden"]


def test_only_the_message_itself_tells_the_place(engine):
    """A chat that was handed over from the terminal holds messages of two places."""
    say(engine, "garden", MILL, 6)
    say(engine, "handed over", LAKE, 3, place="terminal")
    say(engine, "handed over", "Good morning.", 2)
    assert ask_in(engine, "today", closed_last="garden")[:2] == ["garden", "handed over"]


def test_an_own_earlier_answer_is_no_newer_word(engine):
    """It goes behind all other hits later, so the decision must not be held back by it."""
    say(engine, "garden", MILL, 6)
    say(engine, "group", f"{LAKE} The summer party!", 1, place=ELSEWHERE)
    say(engine, "party", f"{LAKE} The summer party, the summer party!", 3, role="tool", tool_name="lcm_recall", tool_call_id="c1")
    assert ask_in(engine, "today", closed_last="garden") == ["garden", "group", "party"]


def entry(chat, score, days_ago):
    stamp = 1e9 - days_ago * 86_400 if days_ago is not None else None
    return {"hit": {"session_id": chat, "store_id": int(score * 1000), "timestamp": stamp}, "rrf_score": score}


def order(*entries, **options):
    ranked = apply_prior(list(entries), {"here"}, 1e9, 0.5, **options)
    return [(found["hit"]["session_id"], round(found["_final_score"], 4)) for found in ranked]


def test_an_older_preferred_hit_stands_behind_every_newer_one_that_is_higher_by_itself_and_no_lower():
    hits = entry("here", 0.030, 6), entry("a", 0.034, 3), entry("b", 0.033, 2), entry("c", 0.040, 9), entry("d", 0.020, 1)
    assert [chat for chat, _ in order(*hits)] == ["here", "c", "a", "b", "d"]  # as it was: 1.5 lifts it above everything
    behind = order(*hits, same_place={34, 33, 40, 20})
    assert [chat for chat, _ in behind] == ["c", "a", "b", "here", "d"]
    assert order(*hits, same_place={40}) == order(*hits)  # c is older: nothing to put right


def test_a_newer_hit_that_stands_lower_by_itself_changes_nothing():
    hits = entry("here", 0.034, 6), entry("a", 0.026, 3)
    assert order(*hits, same_place={26}) == order(*hits)


def test_preferred_hits_keep_their_order_among_themselves():
    """The old decision and its change, both in the running chat, and today's question in another one."""
    old, new, asked = entry("here", 0.0300, 6), entry("here", 0.0295, 3), entry("a", 0.0310, 0)
    old["hit"]["store_id"], new["hit"]["store_id"] = 1, 2
    ranked = apply_prior([old, new, asked], {"here"}, 1e9, 0.5, same_place={31})
    assert [found["hit"]["store_id"] for found in ranked] == [31, 2, 1]


def test_a_hit_without_a_time_is_not_held_back():
    hits = entry("here", 0.030, None), entry("a", 0.034, 3)
    assert order(*hits, same_place={34}) == order(*hits)
