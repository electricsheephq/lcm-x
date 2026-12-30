"""#2879: three attempts per turn, given back only below the trigger. Keep the question and newest whole step."""

import pytest

from tests import test_issue_3448_long_turn as turns
from tests.harness import ScriptedSummarizer, engine_context, pin_char_counter


@pytest.mark.parametrize("fixed,burst", [(24_000, False), (24_000, True), (23_000, False), (40_000, False)])
@pytest.mark.parametrize("system", [False, True], ids=["no-system", "system"])
def test_a_long_tool_turn_gets_an_answer(tmp_path, monkeypatch, fixed, burst, system):
    pin_char_counter(monkeypatch)
    monkeypatch.setattr(turns, "WINDOW", 64_000)
    ScriptedSummarizer().install(monkeypatch)
    with engine_context(tmp_path, window=64_000) as engine:
        host = turns.Host(engine, system=system, fixed=fixed)
        host.attempts, host.changed = 0, False
        question = "Question 1: please check every file. " + turns.prose(300, seed=1)
        host.add(turns.user(question))
        for i in range(90):
            assert host.request(), (i, host.size(), host.attempts)
            parallel = burst and i % 5 == 4
            ids = [f"t1-s{i}-c{j}" for j in range(2 if parallel else 1)]
            size = 20_000 if parallel else 6_000 if burst else 8_000
            host.add(turns.assistant(f"Turn 1, step {i}.", calls=[turns.call(x) for x in ids]),
                     *(turns.tool(x, turns.prose(size, seed=1000 + 10 * i + j)) for j, x in enumerate(ids)))
            host.compact()
        assert host.request(), (host.size(), host.attempts)
        host.add(turns.assistant("Answer 1."))
        engine.ingest(host.view)
        turns.assert_nothing_lost(engine, host)
        assert host.passes
        for entry in host.passes:
            view = entry["after"]
            assert view and any(row["content"] == question for row in view)
            calls, results = turns.pairs(view)
            assert calls == results and set(calls.values()) == {1}
            assert view[-1]["tool_call_id"] == entry["before"][-1]["tool_call_id"]
