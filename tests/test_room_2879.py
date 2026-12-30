"""When tools and instructions fill the window, count what is left for the conversation (#2879, #1123)."""

import pytest

from hermes_lcm.tokens import count_messages_tokens
from tests.harness import assistant, call, prose, tool, user
from tests.test_hidden_rows_get_a_summary import _compress, _out_of_view, _sources, _talk, make_engine  # noqa: F401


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


@pytest.mark.parametrize("rounds", [1, 12])
@pytest.mark.parametrize("system", [False, True])
def test_preflight_keeps_the_finished_tool_exchange_and_new_question(make_engine, system, rounds):  # noqa: F811
    engine = make_engine(64_000)
    rows = [dict(role="system", content="Check files.")] if system else []
    for i in range(5):
        rows.extend([user(f"Check file {i}"), assistant(prose(14_000, i))])
    last = [user("Check the last file")]
    for i in range(rounds):
        last.extend([assistant("Checking", calls=[call(str(i))]), tool(str(i), prose(8_000 // rounds, i))])
    last.extend([assistant(prose(24_000, 7)), user("Change point three of that.")])
    rows.extend(last)
    engine.ingest(rows)
    out = _compress(engine, rows, 26_000)
    assert _sources(engine)
    assert len(out) >= len(last)
    assert out[-len(last)]["content"].endswith(last[0]["content"])  # Hermes can join a summary to the first user row.
    assert out[1 - len(last):] == last[1:]


@pytest.mark.parametrize("system", [False, True])
def test_running_question_keeps_its_picture_and_latest_round(make_engine, system):  # noqa: F811
    engine = make_engine(64_000)
    rows = [dict(role="system", content="Check files.")] if system else []
    rows.extend([user("Earlier history"), assistant(prose(28_000))])
    last = [user("First question"), assistant(prose(4_000))]
    rows.extend(last)
    question = user([{"type": "text", "text": "Rebuild this page"},
                     {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 3000}}])
    rows.append(question)
    for i in range(5):
        rows.extend([assistant(f"Step {i}", calls=[call(str(i))]), tool(str(i), prose(10_000, i))])
    engine.ingest(rows)
    out = _compress(engine, rows, 28_000)
    assert _sources(engine)
    assert question in out
    assert last[-1] in out
    assert any(r["content"].endswith(last[0]["content"]) for r in out if isinstance(r["content"], str))
    assert not _out_of_view(engine, out)
    assert out[-2:] == rows[-2:]


def test_short_chat_needs_a_second_high_count(make_engine):  # noqa: F811
    engine = make_engine(128_000)
    rows = [m for i in range(6) for m in (user(f"Question {i}"), assistant(prose(7_800, i)))]
    rows.append(user("Go on"))
    engine.ingest(rows)
    fixed = 97_000 - count_messages_tokens(rows)
    rows = _compress(engine, rows, fixed)
    assert not _sources(engine)
    rows.append(assistant("Next answer"))
    engine.ingest(rows)
    engine.note_turn_complete()
    engine.test_clock[0] += 60
    rows.append(user("Another question"))
    engine.ingest(rows)
    _compress(engine, rows, fixed)
    assert _sources(engine)
