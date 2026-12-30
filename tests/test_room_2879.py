"""When tools and instructions fill the window, count what is left for the conversation (#2879, #1123)."""

import pytest

from hermes_lcm.tokens import count_messages_tokens
from tests.test_hidden_rows_get_a_summary import _out_of_view, _sources, _talk, make_engine  # noqa: F401


@pytest.mark.parametrize("fixed", [60_000, 75_000])
def test_long_replies_leave_room_for_several_more_turns(make_engine, fixed):  # noqa: F811
    engine = make_engine(128_000)
    passes = []
    for turn, (rows, compacted) in enumerate(_talk(engine, turns=40, fixed=fixed, turn_tokens=3_000), 1):
        if compacted:
            passes.append(turn)
            assert f"[user turn {turn}]" in str(rows) and f"[reply {turn}]" in str(rows)
            assert count_messages_tokens(rows) + fixed < engine.threshold_tokens
            assert not _out_of_view(engine, rows)
    assert 0 < len(passes) <= 11
    sources = _sources(engine)
    assert sources and len(sources) == len(set(sources))


def test_a_large_last_exchange_can_exceed_its_share_of_the_room(make_engine):  # noqa: F811
    engine = make_engine(64_000)
    for turn, (rows, compacted) in enumerate(_talk(engine, turns=8, fixed=28_800, turn_tokens=8_000), 1):
        if compacted:
            assert f"[user turn {turn}]" in rows[-2]["content"]
            assert rows[-1]["content"].startswith(f"[reply {turn}]")
            # A scaffold can repeat the question even after a cut between it and its answer.
            sources = set(_sources(engine))
            newest = [r for r in engine._store.get_session_messages("S")
                      if r["content"].startswith((f"[user turn {turn}]", f"[reply {turn}]"))]
            assert len(newest) == 2 and all(r["store_id"] not in sources for r in newest)


def test_fixed_text_over_half_the_window_does_not_buy_a_free_exit(make_engine):  # noqa: F811
    engine = make_engine(1_048_576)
    fixed = 629_145
    for rows, compacted in _talk(engine, turns=54, fixed=fixed, turn_tokens=3_000):
        if compacted:
            assert count_messages_tokens(rows) + fixed < engine.threshold_tokens
            assert _sources(engine)
            return
    pytest.fail("the chat never reached the trigger")
