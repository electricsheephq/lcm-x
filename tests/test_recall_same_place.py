"""In one messenger place a changed decision stands above the old one in lcm_recall, whichever chat was closed last.

Hermes gives every chat after /new, /resume or a reset the same key, and LCM-X stores it as the conversation. The running chat
and the one closed last are preferred. A newer message from the same place that stands higher without that preference goes
before them; everything else keeps its order."""

import json
import random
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
    """It goes behind all other hits later."""
    say(engine, "garden", MILL, 6)
    say(engine, "party", f"{LAKE} The summer party, the summer party!", 3, role="tool", tool_name="lcm_recall", tool_call_id="c1")
    assert ask_in(engine, "today", closed_last="garden") == ["garden", "party"]


def test_a_newer_remark_does_not_bring_the_old_decision_back(engine):
    """The change was made in the chat closed last; the remark goes before it, but the old decision stays behind it."""
    say(engine, "garden", f"{MILL} The summer party, yes, the summer party.", 1.5)
    say(engine, "party", LAKE, 1)
    say(engine, "remark", "Is the summer party on Sunday? The summer party needs lamps.", 0.5)
    order = ask_in(engine, "today", closed_last="party")
    assert order.index("party") < order.index("garden"), order


def entry(chat, score, days_ago, store_id=None, **fields):
    stamp = 1e9 - days_ago * 86_400 if days_ago is not None else None
    hit = {"session_id": chat, "store_id": store_id or int(score * 1000), "timestamp": stamp, **fields}
    return {"hit": hit, "rrf_score": score}


def order(*entries, bias=0.5, **options):
    return [found["hit"]["store_id"] for found in apply_prior(list(entries), {"here"}, 1e9, bias, **options)]


def test_only_newer_and_better_messages_of_the_place_go_before_a_preferred_hit():
    hits = (entry("here", 0.030, 6), entry("a", 0.034, 3), entry("b", 0.033, 2), entry("c", 0.040, 9), entry("d", 0.020, 1),
            entry("elsewhere", 0.035, 1))
    assert order(*hits) == [30, 35, 40, 34, 33, 20]
    # 40 is older than the preferred hit, 20 is worse by itself, 35 is from another place
    assert order(*hits, same_place={34, 33, 40, 20}) == [34, 33, 30, 35, 40, 20]


def test_a_summary_and_a_hit_without_a_time_change_nothing():
    summary = entry("here", 0.030, 6), entry("a", 0.034, 3, node_id=7)
    assert order(*summary, same_place={34}) == order(*summary) == [30, 34]
    undated = entry("here", 0.050, None), entry("a", 0.034, 3)
    assert order(*undated, same_place={34}) == order(*undated) == [50, 34]


def test_all_other_hits_keep_their_order():
    draw = random.Random(3880)
    lifted_in = 0
    for _ in range(400):
        hits = [entry(draw.choice(["here", "a", "b"]), draw.randint(10, 60) / 1000, draw.randint(0, 40), store_id=n)
                for n in range(1, draw.randint(3, 9))]
        place = {n for n in range(1, 9) if draw.random() < 0.6}
        by_id = {hit["hit"]["store_id"]: hit for hit in hits}
        plain = {n: found["_final_score"] for n, found in ((f["hit"]["store_id"], f) for f in apply_prior(hits, set(), 1e9, 0))}
        before, after = order(*hits), order(*hits, same_place=place)
        lifted = {o for o in by_id if o in place and by_id[o]["hit"]["session_id"] != "here" and any(
            by_id[p]["hit"]["session_id"] == "here" and by_id[p]["hit"]["timestamp"] < by_id[o]["hit"]["timestamp"]
            and plain[p] < plain[o] and after.index(o) > after.index(p) for p in by_id)}
        assert not lifted, "a newer and better message still stands behind a preferred hit"
        moved = {o for o in by_id if by_id[o]["hit"]["session_id"] != "here" and o in place}
        assert [n for n in before if n not in moved] == [n for n in after if n not in moved]
        lifted_in += before != after
        assert order(*hits, bias=0, same_place=place) == order(*hits, bias=0)
    assert lifted_in > 50
