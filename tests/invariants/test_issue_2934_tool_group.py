"""#2934. A leaf must leave a live tool result with its call."""
from copy import deepcopy
from random import Random

import pytest

from hermes_lcm import host_uid_emit, tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine, _summary_part_text
from hermes_lcm.tool_pairs import repair_tool_pairs
from tests.invariants.test_issue_2781_placeholder_walk import (
    _frontier, _group, _mode, _msg, _open, _opening, _pass, _present_node_sources, _rows,
)
from tests.test_787_slice1_background_leaf_prep import _engine, _turn_end
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_2116_joined_delivery import Chat, PAD, loaded

pytestmark = pytest.mark.issue(2934)


@pytest.mark.parametrize("mode", ["off", "shadow", "on"])
@pytest.mark.parametrize("prep", [False, True])
@pytest.mark.parametrize("parallel", [False, True])
def test_the_last_leaf_leaves_the_joined_call_with_its_results(tmp_path, monkeypatch, mode, prep, parallel, provider):
    _mode(monkeypatch, mode)
    # End the pass at this leaf. A further leaf can hide the loss by taking the result.
    monkeypatch.setattr("hermes_lcm.compaction._THRESHOLD_FULL_SWEEP_MAX_PASSES", 1)
    _state_db(tmp_path, [("S", None, None)])
    engine = _engine(tmp_path, window=6000, background_leaf_prep_enabled=prep,
                     leaf_chunk_tokens=2000 if parallel else 1500, fresh_tail_count=4)
    chat = Chat()
    try:
        for name in ("t0", "t1"):
            turn = [{**row, "content": row["message_uid"] + PAD * (4 if row.get("tool_calls") else 7)}
                    for row in chat.turn(name, "a", "b")]
            if name == "t0" and parallel:
                turn[1]["tool_calls"] += turn.pop(3)["tool_calls"]
            engine.ingest([*loaded(chat.rows), *deepcopy(turn)])
            if name == "t0":
                turn.insert(1, chat.row("sent", "assistant", "the parcel has arrived"))
            chat.rows += turn
        view = loaded(chat.rows)
        if prep:
            _turn_end(engine, deepcopy(view))
        out = engine.compress(deepcopy(view), current_tokens=tokens.count_messages_tokens(view))
        _check(engine, view, out, 0)
    finally:
        engine.shutdown()


def _visible_sources(engine, view):
    # A prepared pass can condense leaves. Only walk parents actually shown to the host.
    covered = _present_node_sources(engine, view)
    for node in engine._dag.get_session_nodes("S"):
        if node.depth and any(_summary_part_text(node) in row["content"] for row in view):
            covered.update(engine._dag.source_message_ids(node.node_id, limit=2**63 - 1))
    return covered


def _check(engine, before, after, frontier):
    """I1, I2, I4, I8 and I11. Only a summary visible in this list can account for an absent row."""
    assert after and _frontier(engine) > frontier, engine._last_compression_noop_reason
    listed = "\n".join(row["content"] for row in after)
    for role in ("user", "assistant"):
        assert next(row for row in reversed(before) if row["role"] == role)["content"] in listed
    covered = _visible_sources(engine, after)
    assert covered
    repaired = repair_tool_pairs(after, stub=lambda call: {})
    assert not repaired.dropped and not repaired.inserted
    results = {row["tool_call_id"]: row["content"] for row in after if row["role"] == "tool"}
    calls = {call["id"] for row in after for call in row.get("tool_calls", ())}
    seen = set()
    for row in _rows(engine):
        if row["role"] == "system":
            continue
        text = row["content"].strip()
        assert text not in seen, ("stored twice", text[:30])
        seen.add(text)
        if row["store_id"] in covered:
            continue
        assert text in listed, ("lost", row["store_id"], text[:30])
        if row["role"] == "tool":
            assert results.get(row["tool_call_id"]) == row["content"]
        for call in row.get("tool_calls") or ():
            assert call["id"] in calls


def test_five_compactions_keep_the_results_and_keep_moving(tmp_path, monkeypatch, provider, _isolated):
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    for seed in range(60):
        draw, chat = Random(seed), Chat()
        mode, prep = ("off", "shadow", "on")[seed % 3], bool(seed // 3 % 2)
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
        home = tmp_path / str(seed)
        home.mkdir()
        _state_db(home, [("S", None, None)])
        engine = _engine(home, window=8000, background_leaf_prep_enabled=prep,
                         leaf_chunk_tokens=draw.randrange(1400, 2601, 50), fresh_tail_count=4)
        if seed // 6 % 2:
            chat.rows.append(chat.row("system", "system"))
        try:
            for step in range(5):
                for turn in range(3):
                    name = f"t{step}-{turn}"
                    rows = chat.turn(name, "a", "b")
                    for row in rows:
                        row["content"] = row["message_uid"] + PAD * draw.randint(3, 7)
                    engine.ingest([*loaded(chat.rows), *deepcopy(rows)])
                    if turn == 0:
                        rows.insert(draw.choice([1, 3]), chat.row(name + "-sent", "assistant"))
                    chat.rows.extend(rows)
                view = loaded(chat.rows)
                if prep:
                    _turn_end(engine, deepcopy(view))
                frontier = _frontier(engine)
                out = engine.compress(deepcopy(view), current_tokens=tokens.count_messages_tokens(view))
                _check(engine, view, out, frontier)
                chat.rows = out
                engine.on_session_start("S", boundary_reason="compression", old_session_id="S", platform="telegram",
                                        context_length=8000, conversation_id="conv")
        finally:
            engine.shutdown()
    # Same draws at f1adb9ce, counting both foreground and background calls.
    print("summary calls over 60 chats", len(provider.calls))
    assert len(provider.calls) * 100 <= 1688 * 102


@pytest.mark.parametrize("mode", ["off", "shadow", "on"])
@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("late", [True, False], ids=["after a later row", "behind a retained row"])
def test_a_stored_row_between_call_and_result_does_not_split_the_group(
    tmp_path, monkeypatch, mode, first, late, provider,
):
    _mode(monkeypatch, mode)
    with _open(tmp_path / "store") as engine:
        prefix, summary = _opening(engine, [])
        prior = [] if first else [_msg("prior", "user")]
        call, one, two = _group("read")
        call["content"] = "Read these files." + PAD
        between, question, answer = _msg("between", "user"), _msg("question", "user"), _msg("answer")
        suffix = [question, answer, two] if late else [two, question, answer]
        engine.ingest([*prefix, *prior, call, one, between, *suffix])
        view = [summary, *prior, call, one, two, between, question, answer]
        engine._config.leaf_chunk_tokens = tokens.count_messages_tokens([*prior, call, one, two])
        frontier = _frontier(engine)
        out = _pass(engine, deepcopy(view))
        _check(engine, view, out, frontier)
        group = {r["store_id"] for r in _rows(engine) if r.get("tool_calls") or r["role"] == "tool"}
        assert all(row in out for row in [call, one, two]) or any(
            group <= set(node.source_ids) for node in engine._dag.get_session_nodes("S"))

        # If the first leaf covered just the caller and one result, keeping them visible must
        # not leave the next pass waiting at the same row once the rest of the turn is eligible.
        # Leave a full leaf outside the two fresh rows even if the group already went.
        following = [*out, _msg("more", "user", "more" + PAD * 8), _msg("reply"),
                     _msg("next-question", "user"), _msg("next-answer")]
        engine.ingest(deepcopy(following))
        frontier = _frontier(engine)
        _check(engine, following, _pass(engine, deepcopy(following)), frontier)


@pytest.fixture
def shipped(tmp_path, monkeypatch, _isolated, provider):
    _mode(monkeypatch, "unset")
    _state_db(tmp_path, [("S", None, None)])
    engines = []

    def start(**options):
        config = LCMConfig(database_path=str(tmp_path / "lcm.db"), **options)
        engine = LCMEngine(config=config, hermes_home=str(tmp_path))
        engines.append(engine)
        engine.on_session_start("S", platform="telegram", context_length=96_000, conversation_id="conv")
        return engine

    yield start
    for engine in engines:
        engine.shutdown()


def _pad(name, size):
    return name + " abc" * size


def _turns(start, count):
    return [_msg(str(i), "user" if i % 2 == 0 else "assistant", _pad(str(i), 1000))
            for i in range(start, start + 2 * count)]


def _joined(engine, system, *, leading=0, turns=27):
    # The host's 24k selection fits both pairs. Counting the stored caller as well
    # stops the store walk just after the join. The first result is sent as a preview.
    chat = Chat()
    if system:
        chat.rows.append(chat.row("system", "system"))
    chat.rows += _turns(500, leading)
    rows = chat.turn("t", "earlier", "target")
    rows[2]["content"] = _pad("before", 8000)
    rows[3]["content"] = _pad("caller", 4800)
    rows[4]["content"] = _pad("target", 10_000)
    engine.ingest([*chat.rows, *deepcopy(rows)])
    rows.insert(3, chat.row("sent", "assistant", "the parcel has arrived"))
    view = loaded([*chat.rows, *rows]) + _turns(0, turns)
    engine.ingest(deepcopy(view))
    return view


def _compact(engine, view):
    engine.note_turn_complete()
    frontier = _frontier(engine)
    out = engine.compress(deepcopy(view), current_tokens=tokens.count_messages_tokens(view))
    _check(engine, view, out, frontier)
    return out


def _three_compactions(engine, view, sizes):
    progress = []
    for step in range(3):
        if step:
            engine.on_session_start("S", boundary_reason="compression", old_session_id="S", platform="telegram",
                                    context_length=96_000, conversation_id="conv")
            for turn in range(40):
                view += _turns(100 * step + 2 * turn, 1)
                if tokens.count_messages_tokens(view) >= engine.threshold_tokens:
                    break
            engine.ingest(deepcopy(view))
        assert tokens.count_messages_tokens(view) >= engine.threshold_tokens
        start = len(sizes)
        view = _compact(engine, view)
        progress.append((_frontier(engine), len(sizes) - start))
        yield view, progress


@pytest.mark.parametrize("system", [False, True])
@pytest.mark.parametrize("limit", [9000, 7500])
@pytest.mark.parametrize("mode", ["unset", "off", "shadow", "on"])
@pytest.mark.parametrize("sweep", [True, False])
def test_size_refusal_still_covers_the_joined_call_and_result(shipped, provider, system, limit, mode, sweep, monkeypatch):
    _mode(monkeypatch, mode)
    engine = shipped(threshold_full_sweep_enabled=sweep)
    sizes, refused, accepted = [], [], []

    def reply(prompt):
        sizes.append(tokens.count_tokens(prompt))
        if sizes[-1] > limit:
            if "target abc" in prompt:
                refused.append(sizes[-1])
            raise RuntimeError("maximum context length exceeded")
        if "caller abc" in prompt and ("target abc" in prompt or (not sweep and "TOOL RESULT t-target-id" in prompt)):
            accepted.append(sizes[-1])
        return f"Summary number {len(sizes)}.\nExpand for details about: turns"

    provider.result = reply
    view = _joined(engine, system)
    caller, result = [row["store_id"] for row in _rows(engine)
                      if row.get("tool_calls") or row["role"] == "tool"][-2:]
    for view, progress in _three_compactions(engine, view, sizes):
        if sweep:
            assert {caller, result} <= _visible_sources(engine, view)
    assert _frontier(engine) >= result
    print("frontier and provider calls", limit, system, progress)
    # Between single-leaf passes the result can already have been replaced by its saved reference.
    assert refused and accepted
    assert any({caller, result} <= set(node.source_ids) for node in engine._dag.get_session_nodes("S")
               if node.source_type == "messages")


@pytest.mark.parametrize("gap", [None, 1, 20], ids=["cost", "one-between", "twenty-between"])
@pytest.mark.parametrize("mode", ["unset", "off", "shadow", "on"])
@pytest.mark.parametrize("sweep", [True, False])
def test_sweep_cost_with_twenty_rows_between_results(shipped, provider, gap, mode, sweep, monkeypatch):
    _mode(monkeypatch, mode)
    engine = shipped(threshold_full_sweep_enabled=sweep)
    sizes, accepted = [], {}

    def reply(prompt):
        sizes.append(tokens.count_tokens(prompt))
        if gap and sizes[-1] > 9000:
            raise RuntimeError("maximum context length exceeded")
        title = f"Summary number {len(sizes)}."
        accepted[title] = prompt
        return title + "\nExpand for details about: turns"

    provider.result = reply
    call, one, two = _group("read")
    call["content"] = _pad("caller", 4000)
    one["content"], two["content"] = _pad("one", 18_500), _pad("two", 1000)
    between, tail = _turns(0, 10), _turns(20, 17)
    if gap == 1:
        between, tail = between[:1], _turns(20, 27)
    if gap:
        between[0]["content"] = _pad("between", 5500)
    engine.ingest(deepcopy([call, one, *between, two, *tail]))
    view = [call, one, two, *between, *tail]
    engine.ingest(deepcopy(view))
    late = 3 + len(between)
    assert [row["store_id"] for row in _rows(engine) if row["role"] == "tool"] == [2, late]
    if gap:
        for view, progress in _three_compactions(engine, view, sizes):
            print("frontier and provider calls", progress)
        assert max(sizes) > 9000
        assert _frontier(engine) > 3
        for node in engine._dag.get_session_nodes("S"):
            if node.source_type != "messages":
                continue
            for sid, marker in ((3, "between abc"), (late, "two abc")):
                if sid in node.source_ids:
                    assert any(title in node.summary and marker in prompt for title, prompt in accepted.items())
        return
    _compact(engine, view)
    print("sweep calls and prompt tokens", len(sizes), sum(sizes))
    if sweep:
        assert engine._last_threshold_full_sweep["leaf_passes"] == len(sizes)
    assert len(_rows(engine)) == len(view)


@pytest.mark.parametrize("system", [False, True])
@pytest.mark.parametrize("mode", ["unset", "off", "shadow", "on"])
@pytest.mark.parametrize("sweep", [True, False])
def test_prepared_piece_promotes_before_the_joined_group(shipped, _isolated, provider, system, mode, sweep, monkeypatch):
    _mode(monkeypatch, mode)
    engine = shipped(background_leaf_prep_enabled=True, threshold_full_sweep_enabled=sweep)
    view = _joined(engine, system, leading=11, turns=19)
    _turn_end(engine, deepcopy(view))
    sizes = []

    def reply(prompt):
        sizes.append(tokens.count_tokens(prompt))
        if sizes[-1] > 9000:
            raise RuntimeError("maximum context length exceeded")
        return f"Summary number {len(sizes)}.\nExpand for details about: turns"

    if mode == "unset":
        out = _compact(engine, view)
    else:
        provider.result = reply
        for out, progress in _three_compactions(engine, view, sizes):
            print("prepared frontier and provider calls", progress)
        assert max(sizes) > 9000
    assert provider.on("lcm-leaf-prep") and _isolated.counters["promoted"] > 0
    assert provider.on("MainThread")
    assert {row["store_id"] for row in _rows(engine) if row["role"] == "tool"} <= _visible_sources(engine, out)


@pytest.mark.parametrize("system", [False, True])
def test_cold_restart_with_a_kept_group_stores_nothing_twice(shipped, provider, system):
    def once(prompt):
        if len(provider.calls) > 1:
            raise RuntimeError("model not found")
        return "First summary.\nExpand for details about: turns"

    provider.result = once
    engine = shipped()
    view = _joined(engine, system)
    before = [(r["store_id"], r["content"]) for r in _rows(engine)]
    out = _compact(engine, view)
    assert any(row.get("tool_call_id") == "t-target-id" for row in out)
    result, = [r["store_id"] for r in _rows(engine) if r.get("tool_call_id") == "t-target-id"]
    assert _frontier(engine) < result
    engine.shutdown()

    provider.result = "Next summary.\nExpand for details about: turns"
    engine = shipped()
    engine.ingest(deepcopy(out))
    assert [(r["store_id"], r["content"]) for r in _rows(engine)] == before
    following = out + _turns(100, 8)
    engine.ingest(deepcopy(following))
    assert result in _visible_sources(engine, _compact(engine, following))
    assert len(_rows(engine)) == len(before) + 16


@pytest.mark.parametrize("system", [False, True])
def test_stopped_tool_does_not_hold_its_group_forever(shipped, system):
    engine = shipped()
    call, one, _ = _group("read")  # Hermes stopped before the second result arrived.
    view = ([_msg("system", "system")] if system else []) + [call, one, *_turns(0, 37)]
    engine.ingest(deepcopy(view))
    out = _compact(engine, view)
    assert not any(row.get("tool_calls") or row["role"] == "tool" for row in out)
    assert len(_rows(engine)) == len(view)
