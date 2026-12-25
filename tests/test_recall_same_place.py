"""In one messenger place a changed decision stands above the old one in lcm_recall, whichever chat was closed last.

Hermes gives every chat after /new, /resume or a reset the same key, and LCM-X stores it as the conversation. The running chat
and the one closed last are preferred. A message from the same place that was sent later and stands higher without that
preference goes before them; everything else keeps its order."""

import json
import math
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


def say(engine, chat, text, days_ago, place=HERE, *, sent="then", **fields):
    """Store a message ``days_ago``; it was sent ``then``, that many days ago, or nobody knows when (None)."""
    row = engine._store.append(chat, {"role": "user", "content": text, **fields}, conversation_id=place)
    stored = time.time() - days_ago * 86_400
    sent = stored if sent == "then" else sent and time.time() - sent * 86_400
    engine._store.connection.execute("UPDATE messages SET timestamp = ?, observed_at = ? WHERE store_id = ?", (stored, sent, row))
    engine._store.connection.commit()


def ask_in(engine, chat, *, closed_last=None, seen=None, **args):
    """The chats with a hit, best first, asked from ``chat``; ``seen`` are the messages the model still reads."""
    if closed_last:
        engine.on_session_start(closed_last, conversation_id=HERE, context_length=200_000)
        engine._lifecycle.finalize_session(HERE, closed_last)
    if engine.current_session_id != chat:
        engine.on_session_start(chat, conversation_id=HERE, context_length=200_000)
    live = {} if seen is None else {"messages": [{"role": "user", "content": text} for text in seen]}
    result = json.loads(engine.handle_tool_call("lcm_recall", {"query": QUESTION, **args}, **live))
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


@pytest.mark.parametrize("sent", [90, None])
def test_an_old_chat_that_is_stored_late_does_not_look_new(engine, sent):
    """It is from before the install and was resumed today; then the person closed the chat with the change."""
    say(engine, "party", LAKE, 3)
    say(engine, "garden", MILL, 0, sent=sent)
    say(engine, "garden", f"Good, the summer party is at the old mill then. {MILL}", 0, sent=None, role="assistant")
    assert ask_in(engine, "today", closed_last="party")[0] == "party"


def test_an_old_chat_closed_last_does_not_look_new_either(engine):
    """Resumed today and closed last, so it is preferred; it is known to be older than the change."""
    say(engine, "party", LAKE, 1)
    say(engine, "garden", MILL, 0, sent=90)
    assert ask_in(engine, "today", closed_last="garden")[0] == "party"


@pytest.mark.parametrize("why", ["not given", "later than it was stored", "switched off"])
def test_without_a_sent_time_to_trust_nothing_changes(engine, why):
    say(engine, "garden", MILL, 6)
    say(engine, "party", LAKE, 3, sent={"not given": None, "later than it was stored": 1}.get(why, "then"))
    engine._config.event_time_dates = why != "switched off"
    assert ask_in(engine, "today", closed_last="garden") == ["garden", "party"]


@pytest.mark.parametrize("room", [0, 1, 2])
def test_a_raised_message_never_reaches_the_newer_preferred_hit(room):
    """Two preferred hits with ``room`` free scores between them, and two messages that would like to go there."""
    low = high = 0.030
    for _ in range(room + 1):
        high = math.nextafter(high, 1)
    hits = [entry("here", low, 6, 1), entry("here", high, 1, 2), entry("a", 0.040, 4, 3), entry("b", 0.035, 3, 4)]
    # A preference of 1 doubles a score exactly, and without a factor for age neighbours stay neighbours.
    assert order(*hits, bias=1, recency_floor=1, same_place={3, 4}) == {0: [2, 1, 3, 4], 1: [2, 4, 1, 3], 2: [2, 3, 4, 1]}[room]


@pytest.mark.parametrize("kind", ["still in the window", "an own answer"])
def test_what_goes_last_anyway_lifts_nothing_above_the_newest_decision(engine, kind):
    """The newest decision was made in a group, the one before it in another chat of this place."""
    own = {"role": "tool", "tool_name": "lcm_recall", "tool_call_id": "c1"} if kind == "an own answer" else {}
    if own:
        say(engine, "today", MILL, 6, **own)
    else:  # Hermes hands it over with every call, so the engine has stored it itself.
        engine.on_session_start("today", conversation_id=HERE, context_length=200_000)
        engine.handle_tool_call("lcm_status", {}, messages=[{"role": "user", "content": MILL}])
        engine._store.connection.execute("UPDATE messages SET timestamp = timestamp - ?1, observed_at = timestamp - ?1", (6 * 86_400,))
        engine._store.connection.commit()
    say(engine, "party", LAKE, 3)
    say(engine, "group", "The summer party is in the barn. The summer party!", 1, place=ELSEWHERE)
    assert ask_in(engine, "today", seen=[] if own else [MILL]) == ["group", "party", "today"]


def entry(chat, score, days_ago, store_id=None, **fields):
    stamp = 1e9 - days_ago * 86_400 if days_ago is not None else None
    hit = {"session_id": chat, "store_id": store_id or int(score * 1000), "timestamp": stamp, **fields}
    return {"hit": hit, "rrf_score": score}


def order(*entries, bias=0.5, **options):
    options.setdefault("sent", {found["hit"]["store_id"]: found["hit"]["timestamp"] for found in entries if found["hit"]["timestamp"]})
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


def test_a_message_never_passes_a_preferred_hit_that_is_newer_still():
    """Party mentioned here, then the old decision in another chat, then the change here."""
    mention, mill, lake = entry("here", 0.030, 9), entry("a", 0.032, 6), entry("here", 0.026, 3)
    assert order(mention, mill, lake) == order(mention, mill, lake, same_place={32}) == [30, 26, 32]


def test_a_hit_that_goes_last_anyway_raises_nothing():
    in_window, lake, elsewhere = entry("here", 0.030, 6), entry("a", 0.032, 3), entry("b", 0.034, 1)
    assert order(in_window, lake, elsewhere, same_place={32}) == [32, 30, 34]
    assert order(in_window, lake, elsewhere, same_place={32}, last={30}) == [30, 34, 32]


def test_all_other_hits_keep_their_order():
    draw = random.Random(3880)
    changed = 0
    for _ in range(400):
        hits = {n: entry(draw.choice(["here", "a", "b"]), draw.randint(10, 60) / 1000, draw.randint(0, 40), store_id=n)
                for n in range(1, draw.randint(3, 9))}
        place = {n for n in hits if draw.random() < 0.6 and hits[n]["hit"]["session_id"] != "here"}
        here = {n for n in hits if hits[n]["hit"]["session_id"] == "here"}
        when = {n: hit["hit"]["timestamp"] for n, hit in hits.items()}
        plain = {f["hit"]["store_id"]: f["_final_score"] for f in apply_prior(list(hits.values()), set(), 1e9, 0)}
        before, after = order(*hits.values()), order(*hits.values(), same_place=place)
        assert [n for n in before if n not in place] == [n for n in after if n not in place]
        for message in place:
            above = set(after[:after.index(message)]) & here
            newer = {n for n in here if when[n] > when[message]}
            assert newer & set(before[:before.index(message)]) <= above, "it passed a preferred hit that is newer still"
            if any(when[n] < when[message] and plain[n] < plain[message] for n in above):
                assert newer & above, "a newer and better message still stands behind an old preferred hit"
        changed += before != after
        assert order(*hits.values(), bias=0, same_place=place) == order(*hits.values(), bias=0)
    assert changed > 50
