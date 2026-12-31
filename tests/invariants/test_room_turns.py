"""#2879: running tool turns keep the existing three-attempt policy, including its window refusals."""

import pytest

from tests import test_issue_3448_long_turn as turns
from tests.harness import ScriptedSummarizer, engine_context, pin_char_counter
from tests.old_form import without_spans


@pytest.mark.parametrize("fixed,burst", [(24_000, False), (24_000, True), (23_000, False), (40_000, False)])
@pytest.mark.parametrize("system", [False, True], ids=["no-system", "system"])
def test_running_tools_keep_the_ordinary_compaction_policy(tmp_path, monkeypatch, fixed, burst, system):
    pin_char_counter(monkeypatch)
    monkeypatch.setattr(turns, "WINDOW", 64_000)
    ScriptedSummarizer().install(monkeypatch)
    with engine_context(tmp_path, window=64_000) as engine:
        host = turns.Host(engine, system=system, fixed=fixed)
        # Both builds exhaust this turn. Compare its stop at the old price, keeping real rows for replay.
        if not system and fixed == 23_000:
            host.size = lambda: turns.count_messages_tokens(without_spans(host.view)) + fixed
        host.attempts, host.changed = 0, False
        question = "Question 1: please check every file. " + turns.prose(300, seed=1)
        host.add(turns.user(question))
        # On main these no-system turns can fill the window before step 90.
        stops = {(24_000, False): 50, (24_000, True): 76, (23_000, False): 75}
        minimum = 90 if system else stops.get((fixed, burst), 90)
        for i in range(90):
            if not host.request():
                assert i >= minimum, (i, host.size(), host.attempts)
                break
            parallel = burst and i % 5 == 4
            ids = [f"t1-s{i}-c{j}" for j in range(2 if parallel else 1)]
            size = 20_000 if parallel else 6_000 if burst else 8_000
            host.add(turns.assistant(f"Turn 1, step {i}.", calls=[turns.call(x) for x in ids]),
                     *(turns.tool(x, turns.prose(size, seed=1000 + 10 * i + j)) for j, x in enumerate(ids)))
            host.compact()
        else:
            assert host.request(), (host.size(), host.attempts)
            host.add(turns.assistant("Answer 1."))
        # The host can stop between two compactions with the last rows still only in its view.
        engine.ingest(host.view)
        turns.assert_nothing_lost(engine, host)
        assert not hasattr(engine, "_last_room_load")
        assert host.passes
        for entry in host.passes:
            view = entry["after"]
            assert view and any(row["role"] == "user" and question in row["content"] for row in view)
            calls, results = turns.pairs(view)
            assert calls == results and set(calls.values()) == {1}
            assert view[-1]["tool_call_id"] == entry["before"][-1]["tool_call_id"]
