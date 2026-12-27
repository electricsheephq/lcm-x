"""#3907: a picture that a tool returned (a screenshot) comes back from Hermes' database as text. The stored row stays the one
row for it, together with its whole step: a call and its results are recognised together, or stored again together."""
import json
from collections import Counter

import pytest

from tests.test_issue_2116_joined_delivery import SENT, Chat, delivered, loaded
from tests.test_issue_2989_picture_message_once import OPENING, id_mode as id_mode, opened, picture, row, stored, turn
from tests.test_issue_581_582_store_complete_survival import _covered, _frontier, summaries as summaries

pytestmark = pytest.mark.issue(3907)
SAVED = "Screenshot\n[screenshot]"


def shot(at, call_id, content):
    return {**row(at, content, "tool"), "tool_call_id": call_id, "tool_name": "look_at_screen"}


def shot_call(at, *ids):
    return {**row(at, "", "assistant"), "tool_calls": [
        {"id": i, "type": "function", "function": {"name": "look_at_screen", "arguments": "{}"}} for i in ids]}


def parts(number, size=40):
    return [{"type": "text", "text": "Screenshot"}, picture(number, size)]


def without_times(messages, *roles):
    return [{k: v for k, v in m.items() if k != "timestamp"} if m["role"] in roles else m for m in messages]


@pytest.mark.parametrize("timeless", [(), ("assistant", "tool")], ids=["times on every row", "times on user rows"])
@pytest.mark.parametrize("restart", [False, True], ids=["next turn", "after a restart"])
@pytest.mark.parametrize("size", [40, 30_000])
def test_a_picture_from_a_tool_is_one_row(tmp_path, size, restart, timeless):
    """Two pictures with the same words in one step: the id of the call tells them apart."""
    first = [*OPENING, row(3, "look at the screen"), shot_call(4, "c1", "c2"), shot(5, "c1", parts(1, size)),
             shot(6, "c2", parts(2, size)), row(7, "two cats", "assistant")]
    later = without_times([{**m, "content": SAVED} if m["role"] == "tool" else m for m in first], *timeless)
    with opened(tmp_path) as engine:
        turn(engine, first)
        before = stored(engine)
        if not restart:
            turn(engine, later, row(8, "and now?"))
            turn(engine, later, row(8, "and now?"), row(9, "a dog", "assistant"))
    with opened(tmp_path) as engine:
        messages = turn(engine, later, row(8, "and now?"), row(9, "a dog", "assistant"))
        assert stored(engine) == [*before, "and now?", "a dog"]
        ids = engine._get_store_id_map_for_messages(messages)
        assert [ids.get(id(m)) for m in messages] == list(range(1, 10))


def links(engine):
    """The rows of each call and of each result in the store, by call id."""
    calls, results = Counter(), Counter()
    for r in engine._store.get_session_messages("S"):
        value = r.get("tool_calls") or []
        calls.update(c["id"] for c in (json.loads(value) if isinstance(value, str) else value))
        results.update([r["tool_call_id"]] if r["role"] == "tool" else [])
    return calls, results


class MissingDelivery(AssertionError):
    """Only the absence of the joined text may satisfy the ids-off xfail."""


@pytest.mark.parametrize("system", [False, True])
def test_a_stamped_call_with_a_joined_delivery_and_a_screenshot_is_stored_once(
        tmp_path, summaries, system, id_mode, request):
    """Hermes joins a delivery into the call and saves its result as text at the same time."""
    if id_mode == "off":
        request.applymarker(pytest.mark.xfail(strict=True, raises=MissingDelivery, reason=(
            "Known on main: #2116 needs Hermes ids to recognise a delivery joined into a tool call"
        )))
    chat = Chat()
    prefix = [chat.row("instructions", "system")] if system else []
    earlier = [*chat.turn("a"), *chat.turn("b"), *chat.turn("c")]
    seen, saved = delivered(chat, "in-tool", SENT)
    seen[1]["tool_calls"][0]["function"]["name"] = seen[2]["tool_name"] = "look_at_screen"
    seen[2]["content"] = parts(1)
    with opened(tmp_path, fresh_tail_count=6, leaf_chunk_tokens=200, dynamic_leaf_chunk_enabled=False,
                threshold_full_sweep_enabled=False, survival_fit=True) as engine:
        turn(engine, prefix, *earlier, *seen)
        before = stored(engine)
        saved[-2]["content"] = SAVED
        last = chat.turn("last")
        messages = turn(engine, prefix, *loaded([*earlier, *saved], timed=True), *last)
        turn(engine, messages)
        assert links(engine) == (Counter({"t-send-id": 1}), Counter({"t-send-id": 1}))
        after = stored(engine)
        engine.note_turn_complete()
        out = engine.compress(messages, current_tokens=engine.threshold_tokens + 1, force=True)
        assert engine._last_compression_status == "compacted" and _frontier(engine) > 0
        assert any("Earlier turns." in m["content"] for m in out)
        assert [m["content"] for m in out[-2:]] == [m["content"] for m in last]
        assert [c["id"] for m in out for c in m.get("tool_calls") or []] == ["t-send-id"]
        assert sum(SENT in m["content"] for m in out) == 1
        assert [m.get("tool_call_id") for m in out if m["role"] == "tool"] == ["t-send-id"]
        # A leading system message stays in the list, outside the summary.
        if system:
            assert out[0]["content"].startswith(prefix[0]["content"])
        assert sorted(_covered(engine)) == list(range(len(prefix) + 1, _frontier(engine) + 1))
        assert stored(engine) == after
        if after == [*before, *(m["content"] for m in last)]:
            raise MissingDelivery("The call and its result were stored without the delivery")
        assert sum(SENT in text for text in after) == 1
        assert after == [*before, SENT, *(m["content"] for m in last)]


@pytest.mark.parametrize("again", ["another question", "the same question"])
@pytest.mark.parametrize("timeless", [(), ("assistant", "tool"), ("user", "assistant", "tool")],
                         ids=["times on every row", "times on user rows", "no times"])
def test_a_new_picture_under_a_used_call_id_is_stored(tmp_path, timeless, again):
    """A local model counts its calls from 0 again, and LCM-X was away while the second picture was new."""
    first = [*OPENING, row(3, "look at the screen"), shot_call(4, "call_0"), shot(5, "call_0", parts(1)), row(6, "a cat", "assistant")]
    second = [row(7, "look again" if again == "another question" else "look at the screen"), shot_call(8, "call_0"),
              shot(9, "call_0", SAVED), row(10, "a dog", "assistant")]
    with opened(tmp_path) as engine:
        turn(engine, without_times(first, *timeless))
    with opened(tmp_path) as engine:
        turn(engine, without_times(first[-1:], *timeless), *without_times(second, *timeless))
        assert links(engine) == (Counter(call_0=2), Counter(call_0=2))
        assert stored(engine)[-1] == "a dog"


@pytest.mark.parametrize("timeless", [("assistant", "tool"), ()], ids=["times on user rows", "times on every row"])
@pytest.mark.parametrize("shown", ["the picture", "its saved text"])
def test_a_new_picture_beside_the_old_one_under_one_call_id_is_stored(tmp_path, shown, timeless):
    """Both steps are in the list, in one turn and in the same second. The second one is new."""
    old = shot(5, "call_0", parts(1))
    first = [*OPENING, row(3, "look at the screen"), shot_call(4, "call_0"), old]
    with opened(tmp_path) as engine:
        turn(engine, first)
    with opened(tmp_path) as engine:
        turn(engine, without_times([*first[:-1], old if shown == "the picture" else {**old, "content": SAVED}, shot_call(4, "call_0"),
                                    shot(5, "call_0", SAVED), row(8, "a cat", "assistant")], *timeless))
        calls, results = links(engine)
        assert calls == results and calls["call_0"] >= 2


def test_a_running_chat_finds_the_row_of_a_picture(tmp_path, monkeypatch):
    """A gateway reads its list from the database at each turn: without its row, a prepared summary of it is refused."""
    first = [*OPENING, row(3, "look at the screen"), shot_call(4, "c1", "c2"), shot(5, "c1", parts(1)), shot(6, "c2", "a page"),
             row(7, "a cat", "assistant")]
    later = without_times([{**m, "content": SAVED} if m.get("tool_call_id") == "c1" else m for m in first], "assistant", "tool")
    with opened(tmp_path) as engine:
        turn(engine, first)
        messages = turn(engine, later, row(8, "and now?"))
        ids = engine._get_store_id_map_for_messages(messages)
        assert [ids.get(id(m)) for m in messages] == list(range(1, 9))
        asked = []
        monkeypatch.setattr(type(engine._store), "find_session_tool_rows", lambda *a, **k: asked.append(a) or [])
        turn(engine, messages, row(9, "a dog", "assistant"), row(10, "thanks"))
        assert not asked and len(stored(engine)) == 10  # each picture is looked up once


@pytest.mark.parametrize("id_mode", ["shadow"], indirect=True)
def test_a_stored_text_version_of_a_screenshot_stops_further_copies(tmp_path, id_mode):
    """With a different opening on each restart the cursor stays at zero. Shadow can still use the stored text."""
    step = [shot_call(4, "c1", "c2"), shot(5, "c1", parts(1)), shot(6, "c2", "a page")]
    answer = row(7, "a cat", "assistant")
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, "look"), *step, answer)
    step[1]["content"] = SAVED
    later = without_times([*step, answer], "assistant", "tool")
    for n in range(3):
        with opened(tmp_path) as engine:
            turn(engine, [row(1, f"new opening {n}", uid=f"new-{n}"), *later], row(12 + n, "and now?"))
            assert engine._last_ingest_reconciliation["cursor"] == 0
            calls, results = links(engine)
            assert calls == results and 1 <= calls["c1"] == calls["c2"] <= 2


def test_a_store_that_holds_the_step_twice_stays_as_it_was(tmp_path, monkeypatch, id_mode):
    """An older version stored the step again as text. The copies stay. With ids off each start adds one, as before: the whole
    list is stored again there, and a step left out of it would leave a gap that no summary crosses."""
    first = [*OPENING, row(3, "look at the screen"), shot_call(4, "c1", "c2"), shot(5, "c1", parts(1)), shot(6, "c2", "a page"),
             row(7, "a cat", "assistant")]
    later = without_times([{**m, "content": SAVED} if m.get("tool_call_id") == "c1" else m for m in first], "assistant", "tool")
    with opened(tmp_path) as engine:
        turn(engine, first)
    with monkeypatch.context() as older:
        older.setattr("hermes_lcm.engine.LCMEngine._identity_anchor_note_tool_media", lambda *a, **k: {})
        with opened(tmp_path) as engine:
            turn(engine, later, row(8, "and now?"))
            kept = engine._store.get_session_messages("S")
    for n in range(2):
        with opened(tmp_path) as engine:
            turn(engine, later, row(8, "and now?"), *[row(9 + k, f"more {k}") for k in range(n + 1)])
            rows = engine._store.get_session_messages("S")
            assert [r["content"] for r in rows[:len(kept)]] == [r["content"] for r in kept]
            calls, results = links(engine)
            copies = len([r for r in kept if r["tool_call_id"] == "c1"])
            assert calls == results and calls["c1"] == copies + (n + 1 if id_mode == "off" else 0)


def test_only_the_id_of_hermes_tells_a_new_step_from_an_equal_one(tmp_path, id_mode):
    """The same call id, times and words, but another step, and LCM-X was away while it was new. With ids off nothing says so:
    it counts as the stored one. `shadow` and `on` read the id and store it."""
    first = [*OPENING, row(3, "look at the screen"), shot_call(4, "call_0"), shot(5, "call_0", parts(1)), row(6, "a cat", "assistant")]
    again = [{**shot_call(4, "call_0"), "message_uid": "uid-new-call"}, {**shot(5, "call_0", SAVED), "message_uid": "uid-new-result"}]
    with opened(tmp_path) as engine:
        turn(engine, first)
    with opened(tmp_path) as engine:
        turn(engine, first[-1:], row(7, "look again"), *again, row(10, "a dog", "assistant"))
        steps = 1 if id_mode == "off" else 2
        assert links(engine) == (Counter(call_0=steps), Counter(call_0=steps))
        assert stored(engine)[-1] == "a dog"


@pytest.mark.parametrize("old_ids,new_ids", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("count", [1, 2])
def test_the_same_question_without_a_time_does_not_prove_a_screenshot_replay(tmp_path, old_ids, new_ids, count):
    """#3466 also when neither question has a time. Even the answers are the same."""
    def repeat(n, ids):
        messages = [row(n, "look"), shot_call(n + 1, "call_0"), shot(n + 2, "call_0", SAVED if n else parts(1)),
                    row(n + 3, "a cat", "assistant")]
        return [{k: v for k, v in m.items() if k != "timestamp" and (ids or k != "message_uid")} for m in messages]

    with opened(tmp_path) as engine:
        turn(engine, repeat(0, old_ids))
        before = stored(engine)
    with opened(tmp_path) as engine:
        later = [m for n in range(1, count + 1) for m in repeat(4 * n, new_ids)]
        turn(engine, later)
        assert stored(engine) == [*before, *(m["content"] for m in later)]
        assert links(engine) == (Counter(call_0=count + 1), Counter(call_0=count + 1))
