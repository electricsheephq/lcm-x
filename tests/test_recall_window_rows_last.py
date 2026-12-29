"""Messages the model still reads stand behind every other hit of its own lcm_recall call."""

import json
import time
from copy import deepcopy

import pytest

from hermes_lcm import tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.retrieval_core import rows_in_window, window_rows_last
from tests.test_lcm_recall import CURRENT, MockProvider, _seed_chunk_vectors, recall_engine  # noqa: F401 - pytest fixture

QUERY = "kiln"
OLD = "The kiln fires at 1240 degrees."
COMPACTED = "The kiln door needs a new hinge."
LIVE = [{"role": "user", "content": "What was the kiln about again?"},
        {"role": "assistant", "content": "Your kiln, the one in the shed."}]


@pytest.fixture
def engine(tmp_path):
    made = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db"), embeddings_enabled=False))
    made._store.append("older", {"role": "user", "content": OLD}, conversation_id="older")
    made.on_session_start("now", conversation_id="now", context_length=200_000)
    made._store.append("now", {"role": "user", "content": COMPACTED}, conversation_id="now")
    yield made
    made.shutdown()


def recall(engine, messages, **args):
    kwargs = {} if messages is None else {"messages": deepcopy(messages)}
    result = json.loads(engine.handle_tool_call("lcm_recall", {"query": QUERY, **args}, **kwargs))
    assert "error" not in result and not result.get("timeout"), result
    return result["hits"]


def plain(hit):
    return hit["snippet"].replace(">>>", "").replace("<<<", "")


def texts(hits):
    return [plain(hit) for hit in hits]


def test_messages_in_the_window_stand_behind_every_other_hit(engine):
    engine.handle_tool_call("lcm_status", {}, messages=deepcopy(LIVE))
    window = {row["content"] for row in LIVE}
    before = recall(engine, None)
    assert set(texts(before)) == {OLD, COMPACTED} | window
    assert texts(before)[-1] == OLD  # the boost of the current chat put all three of its rows first

    after = recall(engine, LIVE)

    assert texts(after)[:2] == [COMPACTED, OLD]  # the compacted row keeps its boost
    assert set(texts(after)[2:]) == window
    assert [text for text in texts(after) if text in window] == [text for text in texts(before) if text in window]
    scores = {hit["store_id"]: hit["score"] for hit in before}
    assert {hit["store_id"]: hit["score"] for hit in after} == pytest.approx(scores, rel=1e-3)


def test_a_full_page_shows_the_older_fact_instead_of_the_window(engine):
    live = [{"role": "user", "content": f"kiln remark number {number}"} for number in range(12)]
    engine.handle_tool_call("lcm_status", {}, messages=deepcopy(live))
    assert OLD not in texts(recall(engine, None))
    assert texts(recall(engine, live))[:2] == [COMPACTED, OLD]


def test_a_row_the_host_dropped_or_shortened_keeps_its_place(engine):
    engine.handle_tool_call("lcm_status", {}, messages=deepcopy(LIVE))
    shown = [LIVE[0], {"role": "assistant", "content": "[shortened]"}]
    assert set(texts(recall(engine, shown))[-1:]) == {LIVE[0]["content"]}
    assert texts(recall(engine, shown)).index(LIVE[1]["content"]) < texts(recall(engine, shown)).index(OLD)


def test_the_same_words_in_another_chat_keep_their_place(engine):
    engine._store.append("older", {"role": "user", "content": LIVE[0]["content"]}, conversation_id="older")
    hits = recall(engine, LIVE)
    assert [hit["session_id"] for hit in hits if plain(hit) == LIVE[0]["content"]] == ["older", "now"]
    assert {plain(hit) for hit in hits[-2:]} == {row["content"] for row in LIVE}


def test_nothing_moves_while_openai_hides_a_part_of_the_list(engine):
    # Hermes sends almost nothing from before such an item, so the list does not show what the model reads.
    item = {"type": "compaction", "encrypted_content": "sealed"}
    live = [*LIVE, {"role": "assistant", "content": "Noted.", "codex_reasoning_items": [item]}]
    engine.handle_tool_call("lcm_status", {}, messages=deepcopy(live))
    assert texts(recall(engine, live)) == texts(recall(engine, None))
    assert texts(recall(engine, LIVE)) != texts(recall(engine, None))


def test_what_stands_behind_openais_item_is_read(engine):
    item = {"type": "compaction", "encrypted_content": "sealed"}
    sealed = {"role": "assistant", "content": "Noted.", "codex_reasoning_items": [item]}
    live = [LIVE[0], sealed, {"role": "user", "content": "Go on."}, sealed, LIVE[1]]
    engine.handle_tool_call("lcm_status", {}, messages=deepcopy(live))
    after = texts(recall(engine, live))
    assert after[-1] == LIVE[1]["content"] and after[:-1] == [text for text in texts(recall(engine, None)) if text != after[-1]]


def test_other_callers_keep_their_order(engine, monkeypatch):
    engine.handle_tool_call("lcm_status", {}, messages=deepcopy(LIVE))
    seen = []
    real = tools.rows_in_window
    monkeypatch.setattr(tools, "rows_in_window", lambda *args: seen.append(args[2]) or real(*args))
    direct = json.loads(tools.lcm_recall({"query": QUERY}, engine=engine))["hits"]
    assert texts(direct) == texts(recall(engine, None)) and seen == [None, None]


def by_meaning(engine, monkeypatch, live, old, *unseen):
    """Ask twice, without and with the ``live`` texts in the model's list. By meaning the ``live`` texts stand
    nearest to the question, then the ``old`` ones; ``unseen`` older texts have no vector."""
    ids = [engine._store.append(CURRENT, {"role": "user", "content": text}) for text in live]
    ids += [engine._store.append("older", {"role": "user", "content": text}) for text in old]
    _seed_chunk_vectors(engine, [(store_id, 0, 0, 5, [1.0, place / 100]) for place, store_id in enumerate(ids)])
    ids += [engine._store.append("older", {"role": "user", "content": text}) for text in unseen]
    monkeypatch.setattr(tools, "resolve_provider", lambda *a, **k: MockProvider())
    answers = []
    for messages in (None, [{"role": "user", "content": text} for text in live]):
        result = json.loads(tools.lcm_recall({"query": QUERY}, engine=engine, live_messages=messages))
        assert "chunk" in result["provenance"]["arms_run"] and not result.get("timeout"), result
        answers.append(([hit["store_id"] for hit in result["hits"]], result["provenance"].get("fts_anchor")))
    return ids, answers


def test_window_messages_found_by_meaning_make_room_for_older_ones(recall_engine, monkeypatch):  # noqa: F811
    live = [f"remark {number}" for number in range(6)]
    ids, ((before, _), (after, _)) = by_meaning(recall_engine, monkeypatch, live, [f"fact {number}" for number in range(6)])
    assert before == ids[:8]
    assert after == ids[6:] + ids[:2]


def test_a_window_message_stored_before_a_rotation_goes_last_too(recall_engine, monkeypatch):  # noqa: F811
    monkeypatch.setattr(tools._recent, "_recent_conversation_scope_session_ids",
                        lambda engine, deadline: {CURRENT, "before"})
    kept = recall_engine._store.append("before", {"role": "user", "content": "kiln, said before the rotation"})
    old = recall_engine._store.append("older", {"role": "user", "content": "kiln, said in an older chat"})
    live = [{"role": "user", "content": "kiln, said before the rotation"}]
    for messages, order in ((None, [kept, old]), (live, [old, kept])):
        hits = json.loads(tools.lcm_recall({"query": QUERY, "include": "verbatim"}, engine=recall_engine, live_messages=messages))["hits"]
        assert [hit["store_id"] for hit in hits] == order


def test_the_word_anchor_does_not_bring_a_window_message_back(recall_engine, monkeypatch):  # noqa: F811
    ids, ((before, _), (after, anchor)) = by_meaning(
        recall_engine, monkeypatch, [QUERY], [f"fact {number}" for number in range(12)])
    assert before == ids[:8]
    assert after == ids[1:9]
    assert anchor["fired"] is False


def test_the_word_anchor_takes_the_best_word_hit_the_model_does_not_read(recall_engine, monkeypatch):  # noqa: F811
    unseen = "The kiln in the older chat fires at 1240 degrees, says a long message with many other words."
    ids, ((before, first), (after, anchor)) = by_meaning(
        recall_engine, monkeypatch, [QUERY], [f"fact {number}" for number in range(12)], unseen)
    assert before == ids[:8] and first["fired"] is False
    assert after == [*ids[1:8], ids[-1]]
    assert anchor == {"fired": True, "position": 8, "delivered": True}


def entry(store_id, session="now", **hit):
    return {"hit": {"store_id": store_id, "session_id": session, **hit}, "_final_score": 1.0 / store_id}


def test_summaries_unread_rows_and_the_chat_before_a_rotation():
    rows = {1: ("now", "text 1"), 2: ("before", "text 2"), 4: ("other", "text 4"), 5: ("now", '[{"text": "a", "type": "text"}]'),
            7: ("now", "text 7"), 8: ("now", "")}
    rows = {store_id: {"session_id": session, "content": content} for store_id, (session, content) in rows.items()}
    live = [{"content": "text 1"}, {"content": "text 2"}, {"content": "text 4"}, {"content": [{"type": "text", "text": "a"}]},
            {"content": None}, {"content": ""}, "not a message"]

    window = rows_in_window(rows, {"now", "before"}, live)

    assert window == {1, 2, 5}
    assert rows_in_window(rows, {"now", "before"}, None) == set()
    entries = [entry(1), entry(2, "before"), entry(3), entry(4, "other"), entry(5), entry(1, node_id=7), entry(6)]
    kept = deepcopy(entries)
    assert window_rows_last(entries, window) == [entries[index] for index in (2, 3, 5, 6, 0, 1, 4)]
    assert entries == kept


def test_the_assistants_words_of_today_do_not_push_back_what_the_person_said_yesterday(engine):
    """The live list holds the same text, but as the assistant's repetition: the person's own message is not in it."""
    said, now = "Deploy the kiln on Friday", time.time()
    mine = engine._store.append("now", {"role": "user", "content": said}, conversation_id="now")
    weaker = [engine._store.append("now", {"role": "user", "content": f"Note {number}: the kiln was mentioned in passing, "
                                           "in a much longer message about the garden, the shed and the weather."},
                                   conversation_id="now") for number in range(8)]
    with engine._store._conn as conn:
        conn.execute("UPDATE messages SET timestamp = ?", (now - 86_400,))
    live = [*LIVE, {"role": "assistant", "content": said}]
    engine.handle_tool_call("lcm_status", {}, messages=deepcopy(live))
    ids = lambda messages: [hit["store_id"] for hit in recall(engine, messages, query=said, time_to=now - 3600)]  # noqa: E731
    before = ids(None)
    assert before[0] == mine and len(before) == 8 and set(before[1:]) < {*weaker, 1, 2}
    assert ids(live) == before
    assert mine not in ids([*LIVE, {"role": "user", "content": said}])[:7], "her own message in the list still stands last"
