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


@pytest.mark.parametrize(("window", "fixed", "tail", "limit"), [
    # As before while the fixed load takes at most half of the threshold (three quarters of the window).
    (128_000, 0, 24_000, 24_000), (128_000, 30_000, 24_000, 24_000), (128_000, 48_000, 24_000, 24_000),
    (32_000, 12_000, 6_000, 6_000), (200_000, 30_000, 24_000, 24_000), (1_000_000, 30_000, 24_000, 24_000),
    # As before while these summaries and the fresh tail both fit into the rest.
    (128_000, 55_000, 9_600, 24_000), (128_000, 55_000, 17_000, 24_000), (200_000, 90_000, 24_000, 24_000),
    (1_000_000, 700_000, 24_000, 24_000),
    # Otherwise a quarter of the rest, and at least a twelfth of the threshold.
    (128_000, 48_001, 24_000, 11_999), (128_000, 55_000, 17_001, 10_250), (128_000, 60_000, 24_000, 9_000),
    (128_000, 75_000, 9_600, 8_000), (128_000, 75_000, 13_000, 8_000), (200_000, 110_000, 24_000, 12_500),
    (32_000, 20_000, 2_000, 2_000),
    # As before if the fresh tail does not fit beside the shorter summaries either.
    (128_000, 75_000, 13_001, 24_000), (128_000, 75_000, 24_000, 24_000), (128_000, 82_000, 9_600, 24_000),
    (32_000, 20_000, 2_001, 6_000),
    # A fixed load that leaves nothing under the threshold is no usable observation.
    (128_000, 96_000, 9_600, 24_000), (128_000, 300_000, 9_600, 24_000),
])
def test_limit_follows_the_room_beside_the_fresh_tail(make_engine, window, fixed, tail, limit):
    engine = make_engine(window)
    engine._survival_overhead_observation = ("conv", fixed)
    engine._largest_fresh_tail = ("conv", tail, 0)
    assert engine._summary_sweep_target_tokens() == limit


@pytest.mark.parametrize(("turn", "limit"), [(1_700, 8_000), (1_701, 24_000)])
def test_limit_needs_room_for_two_more_turns(make_engine, turn, limit):
    """A compaction can cost a merge then. It pays only if turns follow that need none."""
    engine = make_engine()
    engine._survival_overhead_observation = ("conv", 75_000)
    engine._largest_fresh_tail = ("conv", 9_600, turn)
    assert engine._summary_sweep_target_tokens() == limit


def test_the_size_of_a_turn_is_read_from_the_newest_messages(make_engine):
    engine = make_engine()
    rows = [{"role": role, "content": "x" * 1_200} for _ in range(5) for role in ("user", "assistant", "assistant")]
    tail, turn = engine._largest_fresh_tail_tokens(rows)
    assert tail == engine._fresh_tail_boundary(rows).tokens and turn == tail // 5
    assert engine._largest_fresh_tail_tokens(rows[-2:])[1] == turn  # a tail without a question is one turn; the largest stays


def test_limit_is_as_before_without_an_observation_of_this_chat(make_engine):
    engine = make_engine()
    engine._largest_fresh_tail = ("conv", 9_600, 800)
    assert engine._survival_overhead_observation is None  # first turns, or after a restart
    assert engine._summary_sweep_target_tokens() == 24_000
    engine._survival_overhead_observation = ("another chat", 75_000)
    assert engine._summary_sweep_target_tokens() == 24_000


def test_limit_does_not_go_back_and_forth_with_the_size_of_the_newest_messages(make_engine):
    engine = make_engine()
    engine._survival_overhead_observation = ("conv", 75_000)

    def newest(size):
        rows = [{"role": role, "content": "x" * 4 * size} for _ in range(12) for role in ("user", "assistant")]
        assert engine._fresh_tail_boundary(rows).tokens >= 24 * size
        return rows

    assert engine._summary_sweep_target_tokens() == 24_000  # no compaction has met a fresh tail yet
    assert engine._summary_sweep_target_tokens(newest(300)) == 8_000
    assert engine._summary_sweep_target_tokens() == 8_000  # merges prepared in the background follow the same limit
    assert engine._summary_sweep_target_tokens(newest(700)) == 24_000
    assert engine._summary_sweep_target_tokens(newest(300)) == 24_000
    engine._largest_fresh_tail = ("another chat", 20_000, 4_000)
    assert engine._summary_sweep_target_tokens(newest(300)) == 8_000


@pytest.mark.parametrize(("settings", "limit"), [
    ({"summary_prefix_target_tokens": 20_000}, 20_000), ({"summary_prefix_target_ratio": 0.15}, 19_200),
])
def test_explicit_settings_keep_their_meaning(make_engine, settings, limit):
    engine = make_engine(**settings)
    engine._survival_overhead_observation = ("conv", 75_000)
    engine._largest_fresh_tail = ("conv", 9_600, 800)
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


def test_long_turns_gain_too_while_the_newest_messages_fit(make_engine, monkeypatch):
    engine = make_engine()

    passes, limits, unseen = _talk(engine, monkeypatch, turns=100, fixed=50_000, turn_tokens=3_000)

    assert set(limits) == {11_500}
    assert 0 < len(passes) <= 30  # more than 50 while the summaries could take 24,000
    assert unseen == []


@pytest.mark.parametrize(("fixed", "turn_tokens"), [(75_000, 3_000), (82_000, 800), (64_000, 2_000)])
def test_limit_stays_where_the_newest_messages_fill_the_room(make_engine, monkeypatch, fixed, turn_tokens):
    """Almost every turn compacts here whatever the summaries take, so the limit stays as it was."""
    engine = make_engine()

    passes, limits, _unseen = _talk(engine, monkeypatch, turns=60, fixed=fixed, turn_tokens=turn_tokens)

    assert passes and set(limits) == {24_000}


def test_an_ordinary_chat_keeps_its_limit(make_engine, monkeypatch):
    engine = make_engine()

    passes, limits, unseen = _talk(engine, monkeypatch, turns=60, fixed=30_000, turn_tokens=3_000)

    assert passes and set(limits) == {24_000}
    assert unseen == []
