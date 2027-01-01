"""Recall's score bonus follows compression rotations within the running chat."""

import json
import sqlite3

import pytest

from hermes_lcm import tools
from tests.engine_helpers import engine as chat  # noqa: F401 - pytest fixture
from tests.test_recall_partial_index import (
    SAME_MEANING, ask, index, record, say, shown,
)
from tests.test_recall_partial_index import engine as partial_engine  # noqa: F401 - pytest fixture


@pytest.mark.parametrize("ended", [True, False], ids=["end-and-reset", "reset-only"])
def test_new_chat_only_boosts_the_running_session(chat, ended):  # noqa: F811
    chat._config.recall_arm_weights = {"fts": 0.61}  # rank one scores exactly 0.01 before the bonus
    chat._config.recall_recency_floor = 1
    chat.on_session_start("before", conversation_id="messenger", context_length=200_000)
    old_message = {"role": "user", "content": "The kiln fires at 1240 degrees."}
    if ended:
        chat.on_session_end("before", [old_message])
    else:
        chat._store.append("before", old_message, conversation_id="messenger")
    chat.on_session_reset()
    chat.on_session_start("now", conversation_id="messenger", context_length=200_000)
    current = chat._store.append("now", {"role": "user", "content": "The kiln door needs a new hinge."},
                                 conversation_id="messenger")
    args = {"query": old_message["content"]}
    neutral = json.loads(tools.lcm_recall({**args, "scope_bias": 0}, engine=chat))["hits"]
    biased = json.loads(tools.lcm_recall(args, engine=chat))["hits"]
    assert [hit["session_id"] for hit in neutral] == ["before", "now"]
    old = neutral[0]["store_id"]
    scores = {hit["store_id"]: hit["score"] for hit in biased}
    assert scores[old] == neutral[0]["score"]
    assert scores[current] == pytest.approx(1.5 * neutral[1]["score"], abs=1.25e-6)


@pytest.mark.parametrize("read_error", [False, True], ids=["rotation", "read-error"])
def test_compression_predecessor_keeps_the_bonus(chat, read_error):  # noqa: F811
    chat.on_session_start("before", conversation_id="messenger", context_length=200_000)
    old = chat._store.append("before", {"role": "user", "content": "Kiln temperature: 1240 degrees."},
                             conversation_id="messenger")
    chat.rollover_session("before", "now", previous_messages=[], boundary_reason="compression",
                          conversation_id="messenger", context_length=200_000)
    current = chat._store.append("now", {"role": "user", "content": "The kiln door needs a new hinge."},
                                 conversation_id="messenger")
    args = {"query": "kiln"}
    neutral = json.loads(tools.lcm_recall({**args, "scope_bias": 0}, engine=chat))["hits"]
    conn = chat._store.connection
    if read_error:
        # SQLite refuses the predecessor SELECT while message reads still work.
        conn.set_authorizer(lambda action, table, column, *_: sqlite3.SQLITE_DENY
                            if (action, table, column) == (sqlite3.SQLITE_READ, "metadata", "value")
                            else sqlite3.SQLITE_OK)
    try:
        biased = json.loads(tools.lcm_recall(args, engine=chat))["hits"]
    finally:
        conn.set_authorizer(None)
    scores = {hit["store_id"]: hit["score"] for hit in neutral}
    boosted = {hit["store_id"]: hit["score"] for hit in biased}
    assert boosted[current] == pytest.approx(1.5 * scores[current], abs=1.25e-6)
    if read_error:
        assert boosted[old] == scores[old]
    else:
        assert boosted[old] == pytest.approx(1.5 * scores[old], abs=1.25e-6)


def test_every_earlier_part_keeps_the_bonus_after_several_compactions(chat):  # noqa: F811
    parts = ["part-1", "part-2", "part-3", "now"]
    chat.on_session_start(parts[0], conversation_id="messenger", context_length=200_000)
    rows = []
    for number, part in enumerate(parts):
        if number:
            chat.rollover_session(parts[number - 1], part, previous_messages=[], boundary_reason="compression",
                                  conversation_id="messenger", context_length=200_000)
        rows.append(chat._store.append(part, {"role": "user", "content": f"The kiln, note {number}."}, conversation_id="messenger"))
    args = {"query": "kiln"}
    neutral = {hit["store_id"]: hit["score"] for hit in json.loads(tools.lcm_recall({**args, "scope_bias": 0}, engine=chat))["hits"]}
    boosted = {hit["store_id"]: hit["score"] for hit in json.loads(tools.lcm_recall(args, engine=chat))["hits"]}
    assert {row: boosted[row] for row in rows} == pytest.approx({row: 1.5 * neutral[row] for row in rows}, abs=1.25e-6)


def test_delegated_subagent_keeps_the_bonus(chat):  # noqa: F811
    chat.on_session_start("before", conversation_id="messenger", context_length=200_000)
    chat._store.record_session_lineage("delegate", "before", source="subagent")
    delegated = chat._store.append("delegate", {"role": "user", "content": "Measure the kiln door."}, source="subagent")
    args = {"query": "kiln"}
    neutral, = json.loads(tools.lcm_recall({**args, "scope_bias": 0}, engine=chat))["hits"]
    biased, = json.loads(tools.lcm_recall(args, engine=chat))["hits"]
    assert neutral["store_id"] == biased["store_id"] == delegated
    assert biased["score"] == pytest.approx(1.5 * neutral["score"], abs=1.25e-6)


def test_previous_chat_hit_in_the_live_window_still_goes_last(chat):  # noqa: F811
    chat.on_session_start("before", conversation_id="messenger", context_length=200_000)
    live = {"role": "user", "content": "The kiln fires at 1240 degrees."}
    previous = chat._store.append("before", live, conversation_id="messenger")
    chat.on_session_reset()
    chat.on_session_start("now", conversation_id="messenger", context_length=200_000)
    other = chat._store.append("elsewhere", {"role": "user", "content": "The kiln door needs a new hinge."})
    args = {"query": live["content"]}
    without_window = json.loads(tools.lcm_recall({**args, "scope_bias": 0}, engine=chat))["hits"]
    with_window = json.loads(tools.lcm_recall(args, engine=chat, live_messages=[live]))["hits"]
    assert [hit["store_id"] for hit in without_window] == [previous, other]
    assert [hit["store_id"] for hit in with_window] == [other, previous]
    assert with_window[-1]["score"] == without_window[0]["score"]


def test_late_word_hits_from_the_previous_chat_keep_half_the_page(partial_engine):  # noqa: F811
    engine = partial_engine
    engine.on_session_start("before", conversation_id="messenger", context_length=200_000)
    say(engine, "elsewhere", *(f"{SAME_MEANING} Day {number}." for number in range(20)), age_days=1)
    index(engine)
    late = say(engine, "before", *(f"The kiln did fire, try {number}." for number in range(8)))
    engine.on_session_reset()
    engine.on_session_start("now", conversation_id="messenger", context_length=200_000)
    record(engine, remaining=True)
    neutral = ask(engine, scope_bias=0)
    biased = ask(engine)
    assert neutral["provenance"]["arms_run"] == biased["provenance"]["arms_run"] == ["fts", "chunk"]
    assert len(set(shown(neutral)) & set(late)) == len(set(shown(biased)) & set(late)) == 4
    assert biased["hits"] == neutral["hits"]
