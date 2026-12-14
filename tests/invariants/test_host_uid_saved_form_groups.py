"""I1: screenshot replay must preserve complete tool groups across cold ingests."""

import json
from collections import Counter
from copy import deepcopy

import pytest

from tests.invariants.host_uid_fixtures import non_uid_host  # noqa: F401
from tests.invariants.test_issue_2781_placeholder_walk import PRUNED, _group, _msg, _open
from tests.invariants.test_host_uid_saved_form import PARTS, SAVED, _rows, configure, talk

SHOT, CLEARED, CHANGED, SAME = "shot as text", "cleared", "changed", "same"
GROUPS = {
    "one shot": [SHOT],
    "shot, same": [SHOT, SAME],
    "same, shot, same": [SAME, SHOT, SAME],
    "two shots": [SHOT, SHOT],
    "shot, changed": [SHOT, CHANGED],
    "changed, shot": [CHANGED, SHOT],
    "shot, cleared": [SHOT, CLEARED],
    "cleared, changed, shot": [CLEARED, CHANGED, SHOT],
}


def rows_for(kinds, tag):
    live = _group(tag, len(kinds), payload=None)
    sent = deepcopy(live)
    for i, kind in enumerate(kinds, start=1):
        live[i]["content"] = deepcopy(PARTS) if kind == SHOT else f"plain output {tag} {i} " * 8
        sent[i]["content"] = {SHOT: SAVED, CLEARED: PRUNED, CHANGED: "another text", SAME: live[i]["content"]}[kind]
    return live, sent


@pytest.mark.parametrize("bound", ["all rows have an id binding", "older rows have none"])
@pytest.mark.parametrize("times", ["no times", "times on user rows", "times on every row"])
@pytest.mark.parametrize("shape", list(GROUPS))
def test_cold_ingest_keeps_groups_whole(tmp_path, monkeypatch, shape, times, bound):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    path, clock = tmp_path / "store", iter(range(1_700_000_000, 1_700_100_000, 7))

    def live_times(rows):
        return [dict(r, timestamp=float(next(clock))) for r in rows]

    def sent_times(rows):
        keep = {"no times": (), "times on user rows": ("user",), "times on every row": ("user", "assistant", "tool")}[times]
        return [r if r["role"] in keep else {k: v for k, v in r.items() if k != "timestamp"} for r in rows]

    live, sent = [], []
    for part in range(2):
        before = live_times(talk(f"talk{part}", 6))
        a, b = rows_for(GROUPS[shape], f"g{part}")
        a = live_times(a)
        live += [*before, *a]
        sent += [*before, *(dict(x, timestamp=y["timestamp"]) for x, y in zip(b, a))]
    tail = live_times(talk("tail", 4))
    live, sent = [*live, *tail], sent_times([*sent, *tail])
    if bound == "older rows have none":
        live = [{k: v for k, v in row.items() if k != "message_uid"} if i < 6 else row
                for i, row in enumerate(live)]
    with _open(path) as engine:
        configure(engine, path)
        engine.ingest(deepcopy(live))
    for turn in range(3):
        new = live_times([_msg(f"new{turn}-q", "user"), _msg(f"new{turn}-a")])
        sent = [*sent, *sent_times(new)]
        with _open(path, restart=True) as engine:
            configure(engine, path)
            known = {r["store_id"] for r in _rows(engine)}
            engine.ingest(deepcopy(sent))
            fresh = [r for r in _rows(engine) if r["store_id"] not in known]
        calls = Counter(c["id"] for r in fresh if r.get("tool_calls") for c in (
            json.loads(r["tool_calls"]) if isinstance(r["tool_calls"], str) else r["tool_calls"]))
        results = Counter(r["tool_call_id"] for r in fresh if r["role"] == "tool")
        assert calls == results, (turn + 1, calls, results)
        if turn:
            assert len(fresh) == len(new), (turn + 1, fresh)


@pytest.mark.parametrize("old_bindings", [True, False], ids=["with-older-bindings", "without-older-bindings"])
@pytest.mark.parametrize("time_roles", [("user",), ("user", "assistant", "tool")], ids=["gateway", "all-times"])
def test_five_restarts_of_conversation(tmp_path, monkeypatch, old_bindings, time_roles):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    path = tmp_path / "store"
    clock = iter(range(1_800_000_000, 1_800_001_000))
    live = [
        _msg(f"older-{i}", "user" if i % 2 == 0 else "assistant")
        for i in range(8)
    ]
    for row in live:
        if row["role"] in time_roles:
            row["timestamp"] = next(clock)
    saved = deepcopy(live)
    for i in range(10):
        call, result = _group(f"capture-{i}", 1, payload=PARTS)
        turn = [_msg(f"request-{i}", "user"), call, result, _msg(f"response-{i}")]
        for row in turn:
            if row["role"] in time_roles:
                row["timestamp"] = next(clock)
        live.extend(turn)
        saved.extend([turn[0], call, dict(result, content=SAVED), turn[3]])
    if not old_bindings:
        live = [{k: v for k, v in row.items() if k != "message_uid"} if i < 8 else row
                for i, row in enumerate(live)]

    with _open(path) as engine:
        configure(engine, path)
        engine.ingest(deepcopy(live))
        assert len(_rows(engine)) == len(live)
    for restart in range(1, 6):
        saved.append(_msg(f"new-{restart}", "user", timestamp=next(clock)))
        with _open(path, restart=True) as engine:
            configure(engine, path)
            before = len(_rows(engine))
            engine.ingest(deepcopy(saved))
            added = _rows(engine)[before:]
            expected = [saved[-1]["content"]]
            if restart == 1 and not old_bindings and time_roles == ("user",):
                # The base also copies the four old replies when they first get UIDs.
                expected[:0] = [row["content"] for row in saved[:8] if row["role"] == "assistant"]
            assert [row["content"] for row in added] == expected, restart
