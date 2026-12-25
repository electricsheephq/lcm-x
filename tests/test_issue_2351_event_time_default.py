"""A summary hit says when its messages were written, at default settings (#2351), and a live chat's answer stays the same."""

from __future__ import annotations

import json
import time

import pytest

from hermes_lcm import engine as engine_module
from hermes_lcm import tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

DAY = 86_400
WORDS = "copper kettle garden ladder violin harbor lantern meadow " * 12
SPAN = ("event_time_start", "event_time_end")


def text(when):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(when))


def chat(tmp_path, monkeypatch, times):
    """One chat at shipped settings, stored in one go as Hermes hands an existing chat over, then compacted for real."""
    monkeypatch.setattr(engine_module, "summarize_with_escalation",
                        lambda **kwargs: ("They planned the lighthouse trip and compared the ferries.", 1))
    config = LCMConfig(database_path=str(tmp_path / "lcm.db"))
    engine = LCMEngine(config=config)
    engine.on_session_start("chat", platform="telegram", conversation_id="conv", context_length=32_000)
    messages = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"[{i}] lighthouse {WORDS}", "timestamp": when}
                for i, when in enumerate(times)]
    engine.compress(messages, current_tokens=200_000)
    return engine


def recall(engine, monkeypatch, now, **options):
    monkeypatch.setattr(tools.time, "time", lambda: now)  # a hit's age counts in its score
    payload = json.loads(tools.lcm_recall({"query": "lighthouse trip ferries", "include": "all", "limit": 25}, engine=engine, **options))
    payload["provenance"].pop("elapsed_ms", None)
    return payload


def summaries(payload):
    return [hit for hit in payload["hits"] if hit["kind"] == "summary"]


def test_two_years_of_old_messages(tmp_path, monkeypatch):
    began = time.time()
    first = began - 730 * DAY
    engine = chat(tmp_path, monkeypatch, [first + 5 * DAY * i for i in range(146)])
    try:
        before, after = recall(engine, monkeypatch, began + 60, summary_event_time=False), recall(engine, monkeypatch, began + 60)
        found = summaries(after)
        assert found and len(found) == len(summaries(before))
        with engine._store._write_lock:
            times = dict(engine._store.connection.execute("SELECT store_id, observed_at FROM messages").fetchall())
        for hit in found:
            assert hit["timestamp"] >= began  # today's only time of a summary: the day it was stored
            sources = engine._dag.source_message_ids(hit["node_id"], limit=10_000)
            assert sources
            assert (hit["event_time_start"], hit["event_time_end"]) == (
                text(min(times[i] for i in sources)), text(max(times[i] for i in sources)))
        assert not [hit for hit in summaries(before) if set(SPAN) & set(hit)]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("stamped", [True, False])
def test_a_live_chat_gets_the_same_answer_plus_the_two_times(tmp_path, monkeypatch, stamped):
    now = time.time()
    engine = chat(tmp_path, monkeypatch, [now - 146 + i if stamped else None for i in range(146)])
    try:
        before, after = recall(engine, monkeypatch, now + 60, summary_event_time=False), recall(engine, monkeypatch, now + 60)
        assert summaries(after)
        for hit in summaries(after):
            assert (set(SPAN) <= set(hit)) is stamped
            for key in SPAN:
                hit.pop(key, None)
        assert after == before  # the same hits in the same order with the same words
    finally:
        engine.shutdown()
