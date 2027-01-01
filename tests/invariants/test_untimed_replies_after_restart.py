"""#1674, #3761: a restart drops the time on replies. Compaction must still publish the rows it read (I2, I3, I11)."""

import re
from collections import Counter
from copy import deepcopy

import pytest

from hermes_lcm import host_uid_emit, tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_581_582_store_complete_survival import _covered, _frontier, _rows, summaries as summaries
from tests.test_issue_2989_picture_message_once import START, asked, row, saved

PAD = " alpha beta gamma delta epsilon" * 160


def _turn(k, mark):
    at = k * 10
    question = f"[Q{k}] user{PAD}"
    if k % 4 == 1:
        question = asked(f"[Q{k}] look", k)
    if k % 4 == 2:
        question = f"what is {mark} there? [Q{k}]"
    yield row(at, question)
    if k % 4 == 3:
        call = {"id": f"call{k}", "type": "function", "function": {"name": "read", "arguments": "{}"}}
        yield dict(row(at + 1, "", "assistant"), tool_calls=[call])
        line = f"line {k} of a log {mark} "
        yield dict(row(at + 2, line * (49_000 // len(line)), "tool"), tool_call_id=call["id"], tool_name="read")
    yield row(at + 5, f"[A{k}] reply" + (f" see {mark}" if k % 4 == 2 else PAD), "assistant")


def _label(message):
    if message.get("tool_calls"):
        return "ask-" + message["tool_calls"][0]["id"]
    if message["role"] == "tool":
        return "got-" + message["tool_call_id"]
    match = re.search(r"\[([QA]\d+)\]", str(message["content"]))
    if match:
        return match[1]
    # The picture itself can be stored as just a file mark. Its question has a unique host time.
    if message["role"] == "user" and message.get("observed_at"):
        return "Q" + str(int((message["observed_at"] - START) / 10))


def _check(engine, view, sent, before, caplog):
    assert not any("publication_invariant_conflict" in line for line in caplog.messages)
    assert _frontier(engine) > before, engine._last_compression_noop_reason
    assert view and view[-1]["role"] == "assistant"
    assert _label(view[-1]) == sent[-1]
    question = next(m for m in reversed(view) if m["role"] == "user")
    assert _label(question) == next(x for x in reversed(sent) if x.startswith("Q"))
    frontier = engine._summary_frontier_nodes()
    headers = re.findall(r"\(d\d+, node (\d+)\)", str(view))
    assert frontier and list(map(int, headers)) == [node.node_id for node in frontier]
    rows = [m for m in _rows(engine) if m["role"] != "system"]
    covered = _covered(engine)
    assert Counter(map(_label, rows)) == Counter(sent)
    assert len(covered) == len(set(covered))
    shown = [label for m in view if (label := _label(m))]
    under = {_label(m) for m in rows if m["store_id"] in covered}
    assert set(sent) == set(shown) | under
    assert len(shown) == len(set(shown))
    for i, label in enumerate(shown):
        if label.startswith("ask-"):
            assert shown[i + 1] == "got-" + label[4:]
        if label.startswith("got-"):
            assert i and shown[i - 1] == "ask-" + label[4:]


@pytest.mark.parametrize("mode", ["missing", "off"])
@pytest.mark.parametrize("system", [False, True])
def test_untimed_replies_do_not_stop_compaction(tmp_path, monkeypatch, caplog, summaries, mode, system):
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    if mode == "off":
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "off")
    else:
        monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    _state_db(tmp_path, [("S", None, None)])
    view = [{"role": "system", "content": "system prompt"}] if system else []
    sent, mark = [], ""
    for start, end in ((1, 30), (31, 39)):
        # A rebuilt gateway agent gets only the user times. In off mode the host still supplies the ids.
        for message in view:
            if message["role"] in ("assistant", "tool"):
                message.pop("timestamp", None)
                if mode == "missing":
                    message.pop("message_uid", None)
        engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db")), hermes_home=str(tmp_path))
        try:
            engine.on_session_start("S", platform="telegram", context_length=60_000, conversation_id="conv")
            for k in range(start, end + 1):
                turn = list(_turn(k, mark))
                sent.extend(map(_label, turn))
                view.extend(turn)
                engine.ingest(deepcopy(view))
                if k % 4 == 1:
                    turn[0]["content"] = saved(f"[Q{k}] look", k)
                if k == 1:
                    mark = re.search(r"\[Externalized[^\]]*ref=[^\]]*\]", str(_rows(engine)[-2]["content"]))[0]
                if k in (14, 22, 31, 39):
                    before = _frontier(engine)
                    size = max(46_000, tokens.count_messages_tokens(view))
                    view = engine.compress(deepcopy(view), current_tokens=size)
                    _check(engine, view, sent, before, caplog)
                    for message in view:
                        if message["role"] == "user" and not message.get("timestamp"):
                            message["timestamp"] = START + k * 10 + 7
            engine.ingest(deepcopy(view))
        finally:
            engine.shutdown()
