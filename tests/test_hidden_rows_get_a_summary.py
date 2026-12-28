"""Rows that a survival fit cut before any summary covered them get their summary in the next compaction.

With a large fixed load (system prompt, tools) the summaries and the fresh tail fill the prompt. The survival fit then takes
the oldest messages out of it, and the next list holds only the summaries and the fresh tail. Such a compaction stopped with
"selected leaf chunk lacks raw store lineage", although every row was stored, and no later one wrote a summary.
"""

import json
import re
import time

import pytest

import hermes_lcm.escalation as escalation
import hermes_lcm.survival_fit as survival_fit
import hermes_lcm.tokens as tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

NOTHING_LEFT = "no eligible raw backlog outside fresh tail"


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    monkeypatch.setattr(survival_fit, "_host_estimate", lambda messages: None)
    monkeypatch.setattr(tokens, "count_tokens", lambda text: 0 if not text else (
        tokens._fallback_token_estimate(text) if isinstance(text, str) else len(text) // 4 + 1))

    def provide(prompt, max_tokens, model="", timeout=None, reasoning_effort=""):
        size = int(max(120, min(1900, 0.35 * max(0, len(str(prompt)) // 4 - 600))))
        return "Earlier turns, shortened." + " kept fact" * int(size * 0.4) + "\nExpand for details about: turns"

    monkeypatch.setattr(escalation, "_invoke_summary_llm", provide)
    engines, clock = [], [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    def build(window):
        engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db")), hermes_home=str(tmp_path / "hermes"))
        engine.test_clock = clock  # a minute a turn: the limit for summary calls counts them per time
        engines.append(engine)
        engine.on_session_start("S", context_length=window, conversation_id="conv")
        return engine

    yield build
    for engine in engines:
        engine.shutdown()


def _compress(engine, rows, fixed, **options):
    prompt = tokens.count_messages_tokens(rows) + fixed  # as the host counts it: afresh for every compaction
    rows = [dict(row) for row in engine.compress(rows, current_tokens=prompt, **options)]
    engine.on_session_start("S", boundary_reason="compression", old_session_id="S",
                            context_length=engine.context_length, conversation_id="conv")
    return rows


def _talk(engine, *, turns, fixed, turn_tokens):
    """Yield the list and whether this turn compacted, after every turn."""
    rows = [{"role": "system", "content": "You are a helpful assistant."}]
    for turn in range(1, turns + 1):
        def body(size):
            return " ".join(f"w{turn}x{number % 9973}" for number in range(turn * 7919, turn * 7919 + int(size * 4 / 9)))
        rows += [
            {"role": "user", "content": f"[user turn {turn}] {body(turn_tokens * 0.2)}", "timestamp": 60.0 * turn},
            {"role": "assistant", "content": f"[reply {turn}] {body(turn_tokens * 0.8)}", "timestamp": 60.0 * turn + 1},
        ]
        engine.ingest(rows)
        engine.test_clock[0] += 60
        prompt = tokens.count_messages_tokens(rows) + fixed
        compacts = engine.should_compress(prompt) and not engine._automatic_compression_blocked()
        if compacts:
            rows = _compress(engine, rows, fixed)
        yield rows, compacts


def _sources(engine):
    return [store_id for (ids,) in engine._store.connection.execute(
        "SELECT source_ids FROM summary_nodes WHERE source_type = 'messages'") for store_id in json.loads(ids)]


def _out_of_view(engine, rows):
    """The stored messages that stand neither in the list nor under a summary."""
    shown, covered = " ".join(str(row.get("content")) for row in rows), set(_sources(engine))
    return [store_id for store_id, content in engine._store.connection.execute("SELECT store_id, content FROM messages")
            if (tag := re.match(r"\[(?:user turn|reply) \d+\]", str(content)))
            and tag.group() not in shown and store_id not in covered]


@pytest.mark.parametrize(("window", "fixed", "turn_tokens", "limit"), [(128_000, 75_000, 3_000, 10), (32_000, 14_000, 800, 20)])
def test_rows_cut_from_a_full_prompt_get_their_summary(make_engine, window, fixed, turn_tokens, limit):
    engine = make_engine(window)
    most, reasons, summaries = 0, set(), []

    for rows, compacts in _talk(engine, turns=80, fixed=fixed, turn_tokens=turn_tokens):
        most = max(most, len(_out_of_view(engine, rows)))
        summaries.append(len(_sources(engine)))
        if compacts:
            reasons.add(engine._last_threshold_full_sweep["stop_reason"])

    assert 0 < most <= limit  # some wait for the next compaction; more than 90 when none took them
    assert summaries[-1] > summaries[-10]  # it goes on writing them
    assert "selected leaf chunk lacks raw store lineage" not in reasons
    assert len(_sources(engine)) == len(set(_sources(engine)))  # no row under two summaries


def test_a_second_manual_compaction_says_that_nothing_is_left(make_engine):
    engine = make_engine(128_000)
    for rows, _compacts in _talk(engine, turns=20, fixed=30_000, turn_tokens=3_000):
        pass
    rows = _compress(engine, rows, 30_000, force=True)
    assert engine._last_compression_status == "compacted"
    summaries = _sources(engine)

    for _again in range(3):
        assert _compress(engine, rows, 30_000, force=True) == rows
        assert engine._last_compression_noop_reason == NOTHING_LEFT

    assert _sources(engine) == summaries
    # Nothing was refused, so no refusal is counted either.
    assert not engine._store.connection.execute(
        "SELECT key FROM metadata WHERE key LIKE 'stuck_window_candidate:%'").fetchall()


@pytest.mark.parametrize(("window", "fixed", "turn_tokens", "turns"), [(128_000, 60_000, 3_000, 45), (32_000, 14_000, 800, 24)])
def test_manual_compactions_of_a_full_prompt_keep_the_newest_messages_whole(make_engine, window, fixed, turn_tokens, turns):
    """Looking for waiting rows must not go through the rule that shrinks the fresh tail of a blocked chat."""
    engine = make_engine(window)
    for rows, _compacts in _talk(engine, turns=turns, fixed=fixed, turn_tokens=turn_tokens):
        pass
    rows = _compress(engine, rows, fixed, force=True)
    whole = [row for row in rows if re.match(r"\[(?:user turn|reply) \d+\]", row["content"])]
    assert len(whole) >= 12

    for _again in range(5):
        assert tokens.count_messages_tokens(rows) + fixed > engine.threshold_tokens
        rows = _compress(engine, rows, fixed, force=True)
        assert [row for row in rows if row in whole] == whole

    assert _out_of_view(engine, rows) == []
