"""#3006: random chats in which a leaf without any stored message counts as empty. None ends worse than before.

A chat writes 6 to 12 turns, some of them short repeated texts. Then it goes on for seven passes of 1 to 4 turns.
In some chats the host shows early messages again: at the end, or in the middle before passes 2 and 4. Of the first
600 seeds these 31 changed with the fix. The table holds what they did without it. 27 of them threw paid summaries
away; the other four (166, 175, 241, 252) only take the same messages in other steps."""

import random
from collections import Counter

import pytest

from hermes_lcm import message_patterns
from tests.invariants.test_issue_2819_escape_memo_eviction import _pass
from tests.test_host_uid_shadow import _TimeoutRegex, _state_db
from tests.test_issue_1162_retained_escape import _engine, _frontier, _rows, lines as _shared_lines, summaries as _shared_summaries

lines = _shared_lines
summaries = _shared_summaries
SHORT = ["continue", "ok", "yes", "go on", "thanks"]
PAD = " alpha beta gamma delta" * 20
REFUSED = "selected leaf chunk lacks raw store lineage"
# seed: (summaries paid for and thrown away, stored messages under a summary at the end, the last pass was refused)
BEFORE = {
    0: (5, 9, True), 7: (6, 6, True), 11: (6, 4, True), 13: (4, 11, True), 39: (4, 19, True), 42: (4, 9, True),
    57: (5, 25, True), 79: (6, 4, True), 112: (6, 8, True), 165: (1, 11, True), 166: (0, 64, False),
    175: (0, 46, False), 209: (6, 2, True), 241: (0, 75, False), 252: (0, 44, False), 268: (5, 11, True),
    299: (6, 8, True), 338: (6, 6, True), 339: (4, 7, True), 341: (4, 5, True), 374: (6, 2, True), 376: (6, 3, True),
    413: (4, 7, True), 449: (6, 2, True), 458: (6, 2, True), 459: (3, 13, True), 461: (6, 4, True),
    469: (6, 6, True), 500: (4, 42, True), 519: (5, 13, True), 537: (4, 7, True),
}


def _turn(rng, chat):
    out = []

    def message(role, content, **extra):
        chat["n"] += 1
        chat["time"] += 1
        row = {"role": role, "content": content, **extra}
        if role == "user" and chat["timed"]:
            row["timestamp"] = chat["time"]
        if chat["ids"]:
            row["message_uid"] = f"u{chat['n']}"
        out.append(row)
        chat["sent"].append((role, content))

    message("user", rng.choice(SHORT) if rng.random() < .4 else f"[q{chat['n']}]" + PAD)
    if rng.random() < .3:
        call = f"c{chat['n']}"
        message("assistant", "", tool_calls=[{"id": call, "type": "function", "function": {"name": "f", "arguments": "{}"}}])
        message("tool", rng.choice(["done", f"res {chat['n']}" + PAD]), tool_call_id=call)
    message("assistant", "done" if rng.random() < .25 else f"[a{chat['n']}]" + PAD)
    return out


@pytest.mark.parametrize("seed", BEFORE)
def test_random_chat_does_not_end_worse(tmp_path, lines, summaries, seed, monkeypatch):
    monkeypatch.setattr(message_patterns, "_regex_engine", _TimeoutRegex)
    rng = random.Random(seed)
    ids = rng.random() < .6
    chat = {"n": 0, "time": 100.0, "timed": rng.random() < .8, "ids": ids, "sent": []}
    if ids:
        _state_db(tmp_path, [("S", None, None)])
    settings = dict(fresh_tail_count=rng.choice([4, 6, 8]), leaf_chunk_tokens=rng.choice([300, 1000, 2500]))
    settings["dynamic_leaf_chunk_max"] = settings["leaf_chunk_tokens"]
    ignores = rng.random() < .2
    if ignores:
        settings["ignore_message_patterns"] = ["^thanks$"]
    engine = _engine(tmp_path, rng.random() < .5, **settings)
    try:
        view = [row for _ in range(rng.randint(6, 12)) for row in _turn(rng, chat)]
        engine.ingest(view)
        shape = rng.choice(["healthy", "end", "end", "front", "mid"])
        early = [row for row in view[:len(view) // 2] if row["role"] == "user"]
        again = rng.sample(early, min(len(early), rng.randint(1, 4)))
        if shape == "end":
            view = [row for row in view if not any(row is kept for kept in again)] + [dict(row) for row in again]
        refused, wasted = False, 0
        for number in range(7):
            new = [row for _ in range(rng.randint(1, 4)) for row in _turn(rng, chat)]
            if shape in ("front", "mid") and number in (1, 3):
                at = 1 if shape == "front" else rng.randint(1, max(1, len(view) // 2))
                view = [*view[:at], *(dict(row) for row in again), *view[at:]]
            view = [*view, *new]
            engine._ingest_cursor = len(view) - len(new)
            engine.ingest(view)
            engine._ingest_cursor = len(view)
            paid, frontier = len(summaries), _frontier(engine)
            view, seen = _pass(engine, view, lines)
            refused = seen["reason"].startswith(REFUSED)
            wasted += len(summaries) - paid if refused and seen["frontier"] == frontier else 0
        covered = [sid for node in engine._dag.get_session_nodes("S") if node.source_type == "messages" for sid in node.source_ids]
        assert len(covered) == len(set(covered))
        sent = Counter(row for row in chat["sent"] if not (ignores and row[1] == "thanks"))
        assert not sent - Counter((row["role"], row["content"] or "") for row in _rows(engine))
        wasted_before, covered_before, refused_before = BEFORE[seed]
        assert wasted < wasted_before or wasted == wasted_before == 0
        assert len(covered) >= covered_before and refused <= refused_before
    finally:
        engine.shutdown()
