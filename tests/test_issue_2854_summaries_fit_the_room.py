"""#2854: a large fixed load (system prompt, tools) leaves the summaries less room.

The merged summaries at the head could take 24,000 tokens whatever was left under the compaction threshold. With 75,000
fixed tokens in a window of 128,000 they filled the 21,000 that remained, and almost every turn compacted for a few
hundred tokens. The summary model here only moves a fake clock.
"""

import json
import random
import threading
import time

import pytest

import hermes_lcm.escalation as escalation
import hermes_lcm.survival_fit as survival_fit
import hermes_lcm.tokens as tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

SUMMARY_SECONDS = 27


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    monkeypatch.setattr(survival_fit, "_host_estimate", lambda messages: None)
    monkeypatch.setattr(tokens, "count_tokens", lambda text: 0 if not text else (
        tokens._fallback_token_estimate(text) if isinstance(text, str) else len(text) // 4 + 1))
    engines = []

    def build(window=128_000, **settings):
        engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db"), **settings),
                           hermes_home=str(tmp_path / "hermes"))
        engines.append(engine)
        engine.on_session_start("S", context_length=window, conversation_id="conv")
        return engine

    yield build
    for engine in engines:
        engine.shutdown()


@pytest.mark.parametrize(("window", "fixed", "limit"), [
    # As before while the fixed load takes at most half of the threshold (three quarters of the window).
    (128_000, 0, 24_000), (128_000, 30_000, 24_000), (128_000, 48_000, 24_000),
    (32_000, 0, 6_000), (32_000, 12_000, 6_000),
    (200_000, 30_000, 24_000), (200_000, 75_000, 24_000), (1_000_000, 30_000, 24_000),
    # Above that a quarter of the rest, and at least a twelfth of the threshold.
    (128_000, 48_001, 11_999), (128_000, 60_000, 9_000), (128_000, 75_000, 8_000), (128_000, 95_999, 8_000),
    (200_000, 90_000, 15_000), (200_000, 110_000, 12_500), (32_000, 20_000, 2_000),
    # Never more than before: the room of a large window is not a reason for a longer head.
    (1_000_000, 400_000, 24_000), (1_000_000, 700_000, 24_000),
    # A fixed load that leaves nothing under the threshold is no usable observation.
    (128_000, 96_000, 24_000), (128_000, 300_000, 24_000),
])
def test_limit_follows_the_room_under_the_threshold(make_engine, window, fixed, limit):
    engine = make_engine(window)
    engine._survival_overhead_observation = ("conv", fixed)
    assert engine._summary_sweep_target_tokens() == limit


def test_limit_is_as_before_without_an_observation_of_this_chat(make_engine):
    engine = make_engine()
    assert engine._survival_overhead_observation is None  # first turns, or after a restart
    assert engine._summary_sweep_target_tokens() == 24_000
    engine._survival_overhead_observation = ("another chat", 75_000)
    assert engine._summary_sweep_target_tokens() == 24_000


@pytest.mark.parametrize(("settings", "limit"), [
    ({"summary_prefix_target_tokens": 20_000}, 20_000), ({"summary_prefix_target_ratio": 0.15}, 19_200),
])
def test_explicit_settings_keep_their_meaning(make_engine, settings, limit):
    engine = make_engine(**settings)
    engine._survival_overhead_observation = ("conv", 75_000)
    assert engine._summary_sweep_target_tokens() == limit


def _talk(engine, monkeypatch, *, turns, fixed, turn_tokens):
    """Return the token counts before and after each compaction, the limits used and the turns nothing covers."""
    clock, words, seconds = [0.0], random.Random(99), random.Random(0)
    monkeypatch.setattr(time, "monotonic", lambda: 1000.0 + clock[0])

    def provide(prompt, max_tokens, model="", timeout=None, reasoning_effort=""):
        if threading.current_thread() is threading.main_thread():
            spent = SUMMARY_SECONDS * seconds.uniform(0.6, 1.7)
            clock[0] += min(spent, timeout or spent)
            if timeout is not None and spent > timeout:
                raise TimeoutError("provider timed out")
        size = int(max(120, min(1900, 0.35 * max(0, len(str(prompt)) // 4 - 600))))
        return "Earlier turns, shortened." + " kept fact" * int(size * 0.4) + "\nExpand for details about: turns"

    monkeypatch.setattr(escalation, "_invoke_summary_llm", provide)

    def body(size):
        return " ".join(f"w{turn}x{words.randrange(9999)}" for _ in range(int(size * 4 / 9)))

    rows, passes, limits = [], [], []
    for turn in range(1, turns + 1):
        rows += [
            {"role": "user", "content": f"[user turn {turn}] {body(turn_tokens * 0.2)}", "timestamp": 60.0 * turn},
            {"role": "assistant", "content": f"[reply {turn}] {body(turn_tokens * 0.8)}", "timestamp": 60.0 * turn + 1},
        ]
        engine.ingest(rows)
        clock[0] += 60
        prompt = tokens.count_messages_tokens(rows) + fixed
        if not engine.should_compress(prompt) or engine._automatic_compression_blocked():
            continue
        rows = [dict(row) for row in engine.compress(rows, current_tokens=prompt)]
        engine.on_session_start("S", boundary_reason="compression", old_session_id="S",
                                context_length=engine.context_length, conversation_id="conv")
        passes.append((prompt, tokens.count_messages_tokens(rows) + fixed))
        limits.append(engine._last_threshold_full_sweep["summary_prefix_target_tokens"])

    connection = engine._store.connection
    shown = " ".join(str(row.get("content")) for row in rows)
    covered = {store_id for (ids,) in connection.execute(
        "SELECT source_ids FROM summary_nodes WHERE source_type = 'messages'") for store_id in json.loads(ids)}
    unseen = []
    for turn in range(1, turns + 1):
        for tag in (f"[user turn {turn}]", f"[reply {turn}]"):
            stored = {row[0] for row in connection.execute(
                "SELECT store_id FROM messages WHERE content LIKE ?", (f"%{tag} %",))}
            assert stored, f"{tag} is not stored"
            if tag not in shown and not stored & covered:
                unseen.append(tag)
    return passes, limits, unseen


def test_a_chat_with_a_large_fixed_load_does_not_compact_on_almost_every_turn(make_engine, monkeypatch):
    engine = make_engine()  # shipped settings

    passes, limits, unseen = _talk(engine, monkeypatch, turns=200, fixed=75_000, turn_tokens=800)

    assert set(limits) == {8_000}
    assert 0 < len(passes) <= 40  # 139 while the summaries could take 24,000 of the 21,000 that are left
    assert unseen == []


@pytest.mark.parametrize("fixed", [75_000, 82_000])
def test_heavy_turns_with_almost_no_room_are_still_summarised(make_engine, monkeypatch, fixed):
    """The newest messages alone fill the room here, so every turn compacts and waits. Before, the summaries pushed
    messages out of the prompt that no summary covered, and later compactions no longer wrote any."""
    engine = make_engine()

    passes, limits, unseen = _talk(engine, monkeypatch, turns=100, fixed=fixed, turn_tokens=3_000)

    assert unseen == []
    assert len(passes) > 50 and set(limits) == {8_000}


def test_an_ordinary_chat_keeps_its_limit(make_engine, monkeypatch):
    engine = make_engine()

    passes, limits, unseen = _talk(engine, monkeypatch, turns=60, fixed=30_000, turn_tokens=3_000)

    assert passes and set(limits) == {24_000}
    assert unseen == []
