"""A typed /compress without a topic takes the prepared leaves down to the depth target, also under the trigger."""

import json
import threading
from types import SimpleNamespace

import pytest

from hermes_lcm import leaf_prep, tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine
from tests.date_settings import PLAIN_SUMMARIES
from tests.test_787_slice1_background_leaf_prep import CHUNK, SUMMARY, WINDOW, _turn_end, _view
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider
from tests.test_prepared_merges_pass_side import _seed
from tests.test_prepared_pass_stops import ON, _compress, _rows
from tests.test_promote_before_condensation import _trace
from tests.test_promote_before_condensation import clock as clock
from tests.test_promote_before_condensation import sweep as sweep


def _chat(engine, share):
    """A list of this share of the window."""
    turns = 1
    while tokens.count_messages_tokens(_view(turns)) < share * WINDOW:
        turns += 1
    return _view(turns)


@pytest.fixture
def quiet_chat(sweep, monkeypatch, provider, clock):
    """At 60 % of the window, under the trigger of 75 %, after a pause in which the worker prepared what it wanted."""
    def make(share=0.6, prepared=True, block=1, **settings):
        engine = sweep(leaves=64, **{**ON, "dynamic_leaf_chunk_max": 2 * CHUNK, **settings})
        engine._config.summary_prefix_target_tokens = engine._summary_frontier_tokens() // block
        view = _chat(engine, share)
        if prepared:
            _turn_end(engine, view, tokens_now=55_000)
        else:
            engine.ingest(view)
        events = _trace(monkeypatch, provider, clock, seconds=1)
        asked = provider.result  # nobody waits for what the worker asks for afterwards
        provider.result = lambda prompt: SUMMARY if threading.current_thread().name == "lcm-leaf-prep" else asked(prompt)
        return engine, view, events
    return make


def test_after_a_quiet_pause_it_makes_no_call_and_reaches_the_target(quiet_chat):
    engine, view, events = quiet_chat()
    assert tokens.count_messages_tokens(view) < engine.threshold_tokens
    before = _rows(engine)
    result = _compress(engine, view, force=True)
    assert events and set(events) == {"promote"}
    assert tokens.count_messages_tokens(result) <= 0.3 * WINDOW + CHUNK
    assert result[-2:] == view[-2:] and _rows(engine) == before
    assert engine._last_threshold_full_sweep["stop_reason"] in ("prepared_leaves_promoted", "depth_target_reached")


def _keep_ready(engine, count):
    prep, key = leaf_prep._LEAF_PREP, (str(engine._store.db_path), "conv")
    del prep._cache[key][count:]
    prep._changed[key] = True
    prep.save_changed()  # otherwise the file brings them back


@pytest.mark.parametrize("settings", [
    {}, {"dynamic_leaf_chunk_max": 5 * CHUNK}, {"dynamic_leaf_chunk_enabled": True}, {"deferred_maintenance_enabled": True},
    {"dynamic_leaf_chunk_enabled": True, "deferred_maintenance_enabled": True}, {"depth_target_ratio": 0.7},
], ids=["one call", "a larger call", "dynamic", "deferred", "several calls", "a high target"])
@pytest.mark.parametrize("ready", [0, 1, 3, 4, 8, 99])
@pytest.mark.parametrize("share", [0.6, 0.67, 0.72, 0.9], ids=["under the low water", "over it", "under the trigger", "over the trigger"])
def test_without_due_merges_never_longer_than_without_preparation(quiet_chat, monkeypatch, clock, share, ready, settings):
    """The ready leaves go first. Under the low water of 39,000 a call is made if they cover less than its calls would; over
    it the chat is content once it is down to the low water, also if the calls would have gone deeper."""
    seen = {}
    for on in (False, True):
        clock.offset = 0
        engine, view, events = quiet_chat(share=share, prepared=on, **settings, **(
            {} if on else {"background_leaf_prep_enabled": False, "background_merge_prep_enabled": False}))
        if on:
            _keep_ready(engine, ready)
        with monkeypatch.context() as patch:
            if "deferred_maintenance_enabled" in settings:
                patch.setattr(engine, "_should_run_deferred_maintenance", lambda *_a, **_k: True)
            result = _compress(engine, view, force=True)
        seen[on] = len(events) - events.count("promote"), tokens.count_messages_tokens(result), list(events), result
    assert seen[True][0] <= seen[False][0]
    more_summaries = 100  # the same messages under more of them
    assert seen[True][1] <= max(seen[False][1] + more_summaries, 0 if share == 0.6 else 39_000)
    target = settings.get("depth_target_ratio", 0.3) * WINDOW + 2 * CHUNK
    if ready == 0:
        assert seen[True] == seen[False]
    elif ready == 99:
        assert set(seen[True][2]) == {"promote"}
        assert seen[True][1] <= target or share == 0.9  # there the room for 32 small leaves ends first
    elif share == 0.6:  # as many of them as there are, or down to the target; then the calls
        used = seen[True][2].count("promote")
        assert seen[True][2] == ["promote"] * used + ["leaf"] * seen[True][0]
        assert used == ready or seen[True][1] <= target


@pytest.mark.parametrize("merge_ready", [False, True])
def test_a_merge_that_only_the_ready_leaf_made_due_is_not_asked_for(quiet_chat, monkeypatch, clock, merge_ready):
    """Six old summaries, merges of eight: the call's leaf makes seven, the ready leaf before it makes eight."""
    seen = []
    for rule in (False, True):
        clock.offset = 0
        engine, view, events = quiet_chat(incremental_max_depth=3, dynamic_leaf_chunk_max=CHUNK)
        engine._config.condensation_fanin = 8
        engine._config.summary_prefix_target_tokens = 1
        _keep_ready(engine, 1)
        if merge_ready:
            _seed(engine, engine._summary_frontier_nodes()[:4])
        with monkeypatch.context() as patch:
            if not rule:
                patch.setattr(engine, "_typed_compress_uses_prepared", lambda *_: False)
            _compress(engine, view, force=True)
        seen.append((list(events), leaf_prep.status()["published_merges"]))
    assert seen[0][0] == ["leaf"]
    assert seen[1] == (["promote", "leaf"], int(merge_ready))


def _sized(sizes, first=0):
    """Turns that have about these many tokens, or these for the question and the answer."""
    rows = []
    for number, size in enumerate(sizes, first):
        asked, said = (" alpha beta gamma delta epsilon" * max(1, round(part / 7.7) - 2)
                       for part in (size if isinstance(size, tuple) else (size / 2, size / 2)))
        rows += [{"role": "user", "content": f"[T{number}] user turn{asked}", "timestamp": 1.7e9 + 60 * number},
                 {"role": "assistant", "content": f"reply to T{number}{said}", "timestamp": 1.7e9 + 60 * number + 30}]
    return rows


def _covered_contents(engine):
    rows = {row: node for node in engine._dag.get_session_nodes("S", limit=1000) if node.source_type == "messages"
            for row in node.source_ids}
    return {row[4] for row in _rows(engine) if row[0] in rows}


def _with_and_without_preparation(sweep, provider, sizes, ready, *, earlier=(), late=(), told=36_000, several=False, patch=None, longest=0, **settings):
    """The same chat and the same typed /compress twice, without and with ready leaves: the calls, the messages it
    summarised, the tokens of the list afterwards; at last the messages that the ready leaves held.

    ``earlier``: the turns of earlier compactions, which leave their summary in the list. ``late``: turns after the
    preparation, which push the fresh tail on. ``longest``: the model refuses longer texts."""
    seen, held, long_summary = [], set(), SUMMARY + " It went on about alpha and beta, then about gamma." * 100
    for on in (False, True):
        in_front, number = [], 0

        def answer(prompt, in_front=in_front):
            if threading.current_thread().name != "lcm-leaf-prep":
                in_front.append(1)
            if longest and tokens.count_tokens(prompt) > longest:
                raise RuntimeError("prompt is too long: 210000 tokens > 200000 maximum")
            return SUMMARY if number is None else long_summary

        provider.result = answer
        engine = sweep(leaves=64, **{**ON, "background_leaf_prep_enabled": False, "background_merge_prep_enabled": False, **settings})
        view = [{"role": "system", "content": "system prompt"}]
        for turns in earlier:
            view, number = [*view, *_sized(turns, number)], number + len(turns)
            engine.ingest(view)
            view = engine.compress(view, current_tokens=told, force=True)
        engine._config.background_leaf_prep_enabled = engine._config.background_merge_prep_enabled = on
        view, view_late, number = [*view, *_sized(sizes, number)], _sized(late, number + len(sizes)), None
        _turn_end(engine, view, tokens_now=told)
        if on and leaf_prep.has_cached_leaf(str(engine._store.db_path), "conv"):
            _keep_ready(engine, ready)
            rows = {row for leaf in leaf_prep._LEAF_PREP._cache[str(engine._store.db_path), "conv"] for row in leaf.covered_store_ids}
            held = {row[4] for row in _rows(engine) if row[0] in rows}
        view = [*view, *view_late]
        engine.ingest(view)
        before = _covered_contents(engine)
        in_front.clear()
        if patch:
            patch(engine)
        if several:
            engine._should_run_deferred_maintenance = lambda *_a, **_k: True
        result = engine.compress(view, current_tokens=told, force=True)
        seen.append((len(in_front), _covered_contents(engine) - before, tokens.count_messages_tokens(result)))
        engine.shutdown()
    return *seen, held


@pytest.mark.parametrize("ready", [1, 2, 99])
@pytest.mark.parametrize(("sizes", "largest"), [
    ([1000] * 3, 4000), ([1000] * 4, 4000), ([1000] * 5, 4000), ([1000] * 6, 4000), ([1900] + [300] * 12, 2000),
    ([1900] * 2, 4000), ([700] * 5, 4000), ([700] * 9, 4000), ([2500, 700, 700], 4000), ([300] * 40, 4000), ([5000, 500], 4000),
], ids=str)
@pytest.mark.parametrize("settings", [
    {}, {"summary_input_stamps": True}, {"dynamic_leaf_chunk_enabled": True}, {"earlier": ([1500] * 4,)},
    {"dynamic_leaf_chunk_enabled": True, "deferred_maintenance_enabled": True, "several": True},
    {"dynamic_leaf_chunk_enabled": True, "deferred_maintenance_enabled": True, "several": True, "critical_budget_pressure_ratio": 0.4},
], ids=["", "with time stamps", "dynamic", "a summary in the list", "several calls", "under pressure a small one too"])
def test_under_the_low_water_never_less_than_without_preparation(sweep, provider, sizes, largest, ready, settings):
    """Under the low water. The rest behind the ready leaves can be smaller than a leaf usually has to be, and a ready leaf
    can end just where the call would have ended."""
    (calls, ordinary, before), (now, covered, after), held = _with_and_without_preparation(
        sweep, provider, [*sizes, 200], ready, dynamic_leaf_chunk_max=largest, **settings)
    assert ordinary and covered >= ordinary and now <= calls and after <= before + tokens.count_tokens(SUMMARY) + 100
    if ordinary <= held:
        assert now == 0


@pytest.mark.parametrize("share", [0.6, 0.8], ids=["under the trigger", "over it"])
def test_it_stops_at_the_target_although_more_is_ready(quiet_chat, share):
    engine, view, events = quiet_chat(share=share)
    engine._config.depth_target_ratio = 0.5  # raised since
    result = _compress(engine, view, force=True)
    assert set(events) == {"promote"} and leaf_prep.has_cached_leaf(str(engine._store.db_path), "conv")
    assert 0.5 * WINDOW - 2 * CHUNK < tokens.count_messages_tokens(result) <= 0.5 * WINDOW


def _tool_turns(view, until, first):
    """Turns with tool calls until the list has this many tokens, and a reply behind them."""
    number, filler = first, " alpha beta gamma delta epsilon" * 100
    while tokens.count_messages_tokens(view) < until:
        call = {"id": f"c{number}", "type": "function", "function": {"name": "read", "arguments": "{}"}}
        view = [*view, *([{"role": "user", "content": f"[T{number}] user turn."}] if number % 12 == 0 else []),
                {"role": "assistant", "content": f"step {number}", "tool_calls": [call]},
                {"role": "tool", "content": f"result {number}{filler}", "tool_call_id": f"c{number}"}]
        number += 1
    return [*view, {"role": "assistant", "content": f"done {number}"}], number


def test_a_large_block_of_summaries_is_not_counted_as_messages(tmp_path, provider):
    """Eight typed commands left about 22,000 tokens of summaries in the list, with a reply behind them. One leaf is ready."""
    seen = []
    for on in (False, True):
        front = []

        def answer(_prompt, front=front):
            if threading.current_thread().name != "lcm-leaf-prep":
                front.append(1)
            return "Earlier turns. " + "detail word here " * 640 + "\nExpand for details about: turns"

        provider.result = answer
        engine = LCMEngine(config=LCMConfig(
            database_path=str(tmp_path / f"{on}.db"), embeddings_enabled=False, incremental_max_depth=0))
        try:
            engine.on_session_start("S", platform="telegram", context_length=200_000, conversation_id="conv")
            view, number = [{"role": "system", "content": "system prompt"}], 0
            for _ in range(8):
                view, number = _tool_turns(view, 95_000, number)
                view = _compress(engine, view, force=True)
            assert engine._summary_frontier_tokens() > 18_000
            view, number = _tool_turns(view, 95_000, number)
            engine._config.background_leaf_prep_enabled = engine._config.background_merge_prep_enabled = on
            engine._config.depth_target_ratio = 0.33
            _turn_end(engine, view)
            if on:
                _keep_ready(engine, 1)
            before = _covered_contents(engine)
            front.clear()
            _compress(engine, view, force=True)
            seen.append((len(front), _covered_contents(engine) - before))
        finally:
            engine.shutdown()
    (calls, ordinary), (now, covered) = seen
    assert calls == 1 and now <= calls and covered >= ordinary


@pytest.mark.parametrize("why", ["force_overflow", "recovery_attempt"])
def test_not_when_a_too_large_prompt_has_to_be_rescued(quiet_chat, why):
    """Such a pass has to get far below the depth target, with calls."""
    engine, _view, _events = quiet_chat()

    def uses(**options):
        state = SimpleNamespace(forced=True, focus_topic=None, force_overflow=options.get("force_overflow", False))
        return engine._typed_compress_uses_prepared(state, options.get("recovery_attempt", False))

    assert uses() and not uses(**{why: True})


def test_the_rest_goes_although_the_chunk_got_smaller(sweep, provider):
    """The call would have had 4,000 tokens for more than 4,000 waiting; behind the ready leaf fewer wait, so 2,000."""
    (calls, ordinary, _), (now, covered, _), _held = _with_and_without_preparation(
        sweep, provider, [1500, (700, 1600), 150], 1, late=[900, 200], dynamic_leaf_chunk_enabled=True, dynamic_leaf_chunk_max=4000)
    assert calls == now == 1 and covered >= ordinary


@pytest.mark.parametrize("longest", [4300, 5000])
@pytest.mark.parametrize("late", [12, 20, 28])
@pytest.mark.parametrize("several", [False, True], ids=["one call", "several calls"])
def test_no_more_calls_when_the_model_refuses_long_texts(sweep, provider, several, late, longest):
    """The ready leaf was made while little was waiting, so the command chooses more than that leaf and a shortened call take.
    What is left of it waits for the next command."""
    (calls, _, _), (now, covered, _), held = _with_and_without_preparation(
        sweep, provider, [500] * 6, 1, late=[500] * late, longest=longest, several=several,
        dynamic_leaf_chunk_enabled=True, dynamic_leaf_chunk_max=8000, deferred_maintenance_enabled=several)
    assert held and held <= covered and 0 < now <= calls


@pytest.mark.parametrize("late", [12, 20, 28])
@pytest.mark.parametrize("size", [200, 300, 500])
def test_dates_count_when_more_is_left_than_a_leaf_would_take_now(sweep, provider, size, late):
    """Less is waiting behind the ready leaves, so an ordinary leaf would be smaller than what the command has chosen."""
    (calls, ordinary, _), (now, covered, _), held = _with_and_without_preparation(
        sweep, provider, [500] * 6, 1, late=[size] * late, summary_input_stamps=True, dynamic_leaf_chunk_enabled=True,
        dynamic_leaf_chunk_max=8000)
    assert held and covered >= ordinary and now <= calls


def test_when_no_ready_leaf_fits_it_makes_as_many_calls_as_before(sweep, provider):
    def other_route(engine):
        engine._config.custom_instructions = "Write in French."

    without, now, held = _with_and_without_preparation(
        sweep, provider, [1000] * 12, 99, patch=other_route, several=True, dynamic_leaf_chunk_enabled=True, deferred_maintenance_enabled=True)
    assert held and now == without and without[0] > 1


def test_dates_count_when_little_is_waiting(sweep, provider):
    """With the original prompt, a chunk large enough only with its dates gets its call."""
    calls = {}
    for stamps in (False, True):
        settings = {**PLAIN_SUMMARIES, "summary_input_stamps": stamps}
        calls[stamps] = [_with_and_without_preparation(sweep, provider, [260] * turns, 0, **settings)[0][0]
                         for turns in range(6, 11)]
    assert calls[False] != calls[True] and all(now >= plain for plain, now in zip(calls[False], calls[True]))


def test_default_dates_do_not_trigger_an_extra_call_when_little_is_waiting(sweep, provider):
    for turns in range(6, 11):
        plain = _with_and_without_preparation(sweep, provider, [260] * turns, 0, summary_input_stamps=False)
        dated = _with_and_without_preparation(sweep, provider, [260] * turns, 0)
        assert [row[0] for row in dated[:2]] == [row[0] for row in plain[:2]]


def test_a_call_that_has_to_take_a_row_more_does_so_here_too(sweep, provider):
    """#563: some rows can't be the first of the next chunk, so the chunk of the call takes them."""
    def takes_two_more(engine):
        engine._identity_anchor_extend_chunk = lambda chunk, candidates: candidates[:len(chunk) + 2]

    (calls, ordinary, _), (now, covered, _), held = _with_and_without_preparation(
        sweep, provider, [1000] * 9, 1, patch=takes_two_more, dynamic_leaf_chunk_max=CHUNK)
    assert calls == now == 1 and covered >= ordinary > held


@pytest.mark.parametrize("size", range(180, 420, 20))
def test_dates_count_when_a_ready_leaf_is_all_that_the_call_would_take(sweep, provider, size):
    (calls, ordinary, _), (now, covered, _), held = _with_and_without_preparation(
        sweep, provider, [size] * 24, 1, summary_input_stamps=True, dynamic_leaf_chunk_max=CHUNK)
    assert covered >= ordinary and (calls, now) == (1, 0 if ordinary <= held else 1)


@pytest.mark.parametrize("told", [0, 50_000])
def test_a_sweep_goes_on_when_no_leaf_fits_and_the_host_gave_no_count(quiet_chat, told):
    """Over the trigger. The host's 0 counts as unknown on the way in, so it does on the way back."""
    seen = []
    for on in (False, True):
        engine, view, events = quiet_chat(share=0.85, background_leaf_prep_enabled=on, background_merge_prep_enabled=on)
        if on:
            engine._config.custom_instructions = "Write in French."  # no ready leaf fits any more
            assert leaf_prep.has_cached_leaf(str(engine._store.db_path), "conv")
        engine.compress(view, current_tokens=told, force=True)
        seen.append((events.count("leaf"), engine._last_threshold_full_sweep["leaf_passes"]))
    assert seen[0][0] > 1 and seen[1] == seen[0]


@pytest.mark.parametrize("deferred", [False, True])
def test_no_call_below_the_line_that_a_call_reaches(quiet_chat, monkeypatch, deferred):
    """One call takes two chunks here; three ready leaves are more, so nothing is made although the target is far.
    Deferred maintenance changes nothing: with a fixed leaf size such a /compress ends after one leaf."""
    engine, view, events = quiet_chat(deferred_maintenance_enabled=deferred)
    monkeypatch.setattr(engine, "_should_run_deferred_maintenance", lambda *_a, **_k: deferred)
    chain = leaf_prep.ready_chain(engine._store.db_path, "conv", 0)
    enough = next(count for count in range(1, 9) if sum(leaf.source_tokens for leaf in chain[:count]) >= 2 * CHUNK)
    _keep_ready(engine, enough)
    result = _compress(engine, view, force=True)
    assert events == ["promote"] * enough and tokens.count_messages_tokens(result) > 0.3 * WINDOW + CHUNK


def test_typed_again_after_another_pause(quiet_chat, clock):
    """Three leaves are ready, then the background prepares the rest: the second one reaches the target, no call at all."""
    engine, view, events = quiet_chat(dynamic_leaf_chunk_max=CHUNK)
    _keep_ready(engine, 3)
    clock.offset += 700
    view = _compress(engine, view, force=True)
    assert events == ["promote"] * 3
    engine.last_prompt_tokens = 55_000
    engine._prepare_leaves_after_turn(view)
    assert leaf_prep._LEAF_PREP.wait_idle(60)
    events.clear()
    result = _compress(engine, view, force=True)
    assert events and set(events) == {"promote"}
    assert tokens.count_messages_tokens(result) <= 0.3 * WINDOW + CHUNK


@pytest.mark.parametrize("prompt", [30_000, 42_000, 50_000, 60_000], ids=[
    "under the low water", "over it", "over the trigger", "still over the low water afterwards"])
def test_the_last_ready_leaf_takes_everything_and_no_merge_is_asked_for(sweep, monkeypatch, provider, clock, prompt):
    """Seven summaries, merges of eight, and the block far over its target: a full sweep would merge a part of a group."""
    seen, view = [], _view(2)
    view[1]["content"] *= 5  # the first turn is one whole leaf, the second one the fresh tail
    events = _trace(monkeypatch, provider, clock, seconds=1)
    for rule in (False, True):
        engine = sweep(leaves=64, **{**ON, "dynamic_leaf_chunk_max": 2 * CHUNK})
        engine._config.condensation_fanin = 8
        _turn_end(engine, view, tokens_now=55_000)
        assert leaf_prep.has_cached_leaf(str(engine._store.db_path), "conv")
        leaf_prep._LEAF_PREP._merges.clear()  # no merge is ready
        clock.offset = 0
        events.clear()
        with monkeypatch.context() as patch:
            if not rule:
                patch.setattr(engine, "_typed_compress_uses_prepared", lambda *_: False)
            engine.compress(view, current_tokens=prompt, force=True)
        seen.append(list(events))
    assert seen[1] == ["promote"], seen


@pytest.fixture
def leaves_a_merge(quiet_chat, provider):
    """Six summaries and three ready leaves, merges of nine, the block under its target: the /compress makes a merge due."""
    engine, view, events = quiet_chat(incremental_max_depth=3, dynamic_leaf_chunk_max=CHUNK)
    engine._config.condensation_fanin, engine._config.summary_prefix_target_tokens = 9, 10_000
    _keep_ready(engine, 3)

    def named(prompt):  # a topic from the last turns stands in both prompts, an old summary only in that of a merge
        events.append("merge" if "Earlier turns" in prompt else "leaf")
        return SUMMARY

    provider.result = named
    return engine, view, events


@pytest.mark.parametrize("between", ["nothing", "a short turn", "another chat's turn", "a restart"])
@pytest.mark.parametrize("deeper", [0, 8], ids=["one level", "two levels"])
def test_the_next_one_asks_for_no_merge_that_this_one_left(leaves_a_merge, monkeypatch, clock, between, deeper):
    """Ready leaves make more small summaries than a call would. As long as they are under their target, nobody merges them."""
    engine, view, events = leaves_a_merge
    for part in range(deeper):
        engine._dag.add_node(SummaryNode(session_id="S", depth=1, summary=f"Earlier turns, part {part}", token_count=20,
                                         source_token_count=2000, source_ids=[], source_type="nodes", created_at=1.0))
    if between == "another chat's turn":
        leaf_prep._LEAF_PREP.mark_turn("B", "t", active=True)
    view = _compress(engine, view, force=True)
    assert events == ["promote"] * 3
    new = engine
    if between == "a restart":
        engine.on_session_end("S", view)
        engine.shutdown()
        monkeypatch.setattr(leaf_prep, "_LEAF_PREP", leaf_prep._LeafPrep())
        new = LCMEngine(config=engine._config)
        new.on_session_start("S", platform="telegram", context_length=WINDOW, conversation_id="conv")
    try:
        if between == "a short turn":
            view = view + [{"role": "user", "content": "a short question"}, {"role": "assistant", "content": "a short answer"}]
            _turn_end(new, view, tokens_now=15_000)
        leaf_prep._LEAF_PREP.mark_turn("B", "t")
        assert leaf_prep._LEAF_PREP.wait_idle(60)
        clock.offset += 300
        events.clear()
        _compress(new, view, force=True)
        assert events == ["leaf"]
    finally:
        if new is not engine:
            new.shutdown()


@pytest.mark.parametrize(("times", "fanin", "depth", "calls"), [
    (1.9, 2, 3, ["leaf"]), (2.1, 2, 3, ["leaf", "merge"]), (2.1, 8, 3, ["leaf"]), (2.1, 2, 0, ["leaf"]),
], ids=["under twice the target", "over it", "over it, no full group", "over it, merging is off"])
def test_at_most_one_merge_and_only_over_twice_the_target(quiet_chat, provider, times, fanin, depth, calls):
    """Nobody else merges in a chat that is only compacted by hand and never comes near its preparation line."""
    engine, view, _ = quiet_chat(prepared=False, incremental_max_depth=depth)
    first = engine._summary_frontier_nodes()[0]  # and a deeper one, which could go into a second merge
    engine._dag.add_node(SummaryNode(session_id="S", depth=1, summary="Earlier turns, part 0", token_count=20, source_token_count=2000,
                                     source_ids=[], source_type="nodes", created_at=first.created_at))
    block = engine._summary_frontier_tokens() + tokens.count_tokens(SUMMARY)  # with the leaf that it makes
    engine._config.condensation_fanin, engine._config.summary_prefix_target_tokens = fanin, int(block / times)
    events = []

    def named(prompt):
        events.append("merge" if "group 0" in prompt or "Earlier" in prompt else "leaf")
        return SUMMARY

    provider.result = named
    _compress(engine, view, force=True)
    assert events == calls
    if len(calls) == 1:
        assert engine._summary_frontier_tokens() == block


def test_an_earlier_refusal_is_not_reported_again(quiet_chat, caplog):
    engine, view, _ = quiet_chat()
    engine._last_condensation_suppressed_reason = "summary_result_rejected"  # by the pass before
    _compress(engine, view, force=True)
    assert engine._last_condensation_suppressed_reason == "" and "summary result rejected" not in caplog.text


@pytest.mark.parametrize("prepared", [False, True])
def test_an_earlier_refusal_is_not_reported_again_after_a_call(quiet_chat, caplog, prepared):
    engine, view, events = quiet_chat(prepared=prepared, incremental_max_depth=3)
    if prepared:
        _keep_ready(engine, 1)
    engine._last_condensation_suppressed_reason = "summary_result_rejected"
    _compress(engine, view, force=True)
    assert "leaf" in events
    assert engine._last_condensation_suppressed_reason == "" and "summary result rejected" not in caplog.text


@pytest.mark.parametrize("ends_first", [False, True])
def test_the_short_lived_agent_of_a_typed_compress_finds_them(quiet_chat, ends_first):
    """Hermes gives a /compress in Telegram or Desktop an engine of its own for the same session."""
    engine, view, events = quiet_chat()
    if ends_first:
        engine.shutdown()
    short_lived = LCMEngine(config=engine._config)
    try:
        short_lived.on_session_start("S", platform="telegram", context_length=WINDOW, conversation_id="conv")
        result = _compress(short_lived, view[1:], force=True)
        assert events and set(events) == {"promote"}
        assert tokens.count_messages_tokens(result) <= 0.3 * WINDOW + CHUNK
    finally:
        short_lived.shutdown()


@pytest.mark.parametrize("case", ["topic", "nothing prepared", "other route", "no target", "no merge prep"])
@pytest.mark.parametrize(("dynamic", "block"), [(False, 1), (True, 1), (False, 6)])
def test_otherwise_it_works_as_before(quiet_chat, monkeypatch, clock, case, dynamic, block):
    """The same chat with the rule and without it: calls, list, stored rows and summaries, status."""
    seen = []
    for rule in (True, False):
        clock.offset = 0
        engine, view, events = quiet_chat(
            prepared=case != "nothing prepared", block=block, dynamic_leaf_chunk_enabled=dynamic,
            **({"depth_target_ratio": 0.0} if case == "no target" else {}),
            **({"background_merge_prep_enabled": False} if case == "no merge prep" else {}))
        if case == "other route":
            engine._config.custom_instructions = "Write in French."
        with monkeypatch.context() as patch:
            if not rule:
                patch.setattr(engine, "_typed_compress_uses_prepared", lambda *_: False)
            result = _compress(engine, view, force=True, **({"focus_topic": "alpha"} if case == "topic" else {}))
        nodes = [(node.node_id, node.depth, node.summary, node.source_ids) for node in engine._summary_frontier_nodes()]
        seen.append((list(events), result, _rows(engine), nodes, engine._last_threshold_full_sweep.get("status"),
                     engine._last_compression_status))
    assert seen[0] == seen[1]
    assert "leaf" in seen[0][0]


def test_room_from_the_trigger_to_a_low_target(sweep):
    engine = sweep(leaves=64, **{**ON, "depth_target_ratio": 0.1})
    _turn_end(engine, _chat(engine, 1.6), tokens_now=5 * WINDOW)
    assert leaf_prep.status()["cached_leaves"] == 32


@pytest.mark.parametrize("restart", [False, True], ids=["", "a restart in the quiet time"])
@pytest.mark.parametrize("window", [200_000, 1_000_000])
def test_from_a_quiet_pause_to_the_next_question(tmp_path, monkeypatch, provider, clock, window, restart):
    """Shipped settings with both preparations and a depth target. A chat grows to 60 % of its window, five minutes pass, the
    person types /compress: no call. The next question finds a detail of what is a summary now."""
    config = LCMConfig(database_path=str(tmp_path / "lcm.db"), background_leaf_prep_enabled=True, background_merge_prep_enabled=True,
                       depth_target_ratio=0.33, embeddings_enabled=False)
    in_front = []

    def answer(_prompt):
        if threading.current_thread().name != "lcm-leaf-prep":
            in_front.append(1)
        return SUMMARY

    def start():
        engine = LCMEngine(config=config)
        engine.on_session_start("S", platform="telegram", context_length=window, conversation_id="conv")
        return engine

    provider.result = answer
    engine, view = start(), [{"role": "system", "content": "system prompt"}]
    engines, filler = [engine], " alpha beta gamma delta epsilon" * (window // 500)
    try:
        while tokens.count_messages_tokens(view) < 0.6 * window:
            number = len(view) // 2
            detail = " The gate code is heron-4711." if number == 3 else ""
            view = view + [{"role": "user", "content": f"[T{number}] user turn.{detail}", "timestamp": float(number + 1)},
                           {"role": "assistant", "content": f"reply to T{number}{filler}", "timestamp": float(number + 1)}]
            _turn_end(engine, view)
            clock.offset += 120
        clock.offset += 300
        if restart:
            engine.shutdown()
            monkeypatch.setattr(leaf_prep, "_LEAF_PREP", leaf_prep._LeafPrep())
            engine = start()
            engines.append(engine)
        assert "heron-4711" in json.dumps(view)
        before = tokens.count_messages_tokens(view)
        view = _compress(engine, view, force=True)
        assert not in_front and tokens.count_messages_tokens(view) <= 0.33 * window + 24_000 < before
        assert "heron-4711" not in json.dumps(view)
        question = view + [{"role": "user", "content": "What was the code of the gate?"}]
        engine.ingest(question)
        found = json.loads(engine.handle_tool_call("lcm_grep", {"query": "gate code"}, messages=question))
        assert "heron-4711" in json.dumps(found) and not in_front
    finally:
        for engine in engines:
            engine.shutdown()


@pytest.mark.parametrize("topic", [None, "travel"])
@pytest.mark.parametrize("stamps", [False, True])
@pytest.mark.parametrize("explicit", [None, 40_000, 18_000])
def test_typed_call_keeps_its_input_budget_with_larger_prepared_pieces(
        tmp_path, monkeypatch, provider, shipped_defaults, topic, stamps, explicit):
    from tests.test_787_slice1_background_leaf_prep import _engine

    monkeypatch.setattr("hermes_lcm.config._load_hermes_config_yaml", lambda *args: {
        "model": {"provider": "openai-codex"},
    })
    if explicit:
        monkeypatch.setenv("LCM_LEAF_CHUNK_TOKENS", str(explicit))
    view = _view(18)
    for row in view[1:]:
        row["content"] *= 4
    outcomes = []
    for enabled in (False, True):
        monkeypatch.setenv("LCM_BACKGROUND_LEAF_PREP_ENABLED", str(enabled))
        config = LCMConfig.from_env()
        assert config.leaf_chunk_tokens == (explicit or (40_000 if enabled else 24_000))
        engine = _engine(tmp_path / str(enabled), window=128_000, summary_input_stamps=stamps,
                         leaf_chunk_tokens=config.leaf_chunk_tokens, config_sources=config.config_sources,
                         background_leaf_prep_enabled=enabled, background_merge_prep_enabled=enabled,
                         depth_target_ratio=config.depth_target_ratio)
        try:
            engine.ingest(view)
            before = _rows(engine)
            sizes = []
            provider.result = lambda prompt: sizes.append(tokens.count_tokens(prompt)) or SUMMARY
            result = _compress(engine, view, force=True, focus_topic=topic)
            assert result[-2:] == view[-2:] and _rows(engine) == before
            assert len(sizes) == 1 and _covered_contents(engine)
            outcomes.append((sizes, result))
        finally:
            engine.shutdown()
    assert outcomes[0][0][0] > (explicit or 24_000) - 5_000
    assert outcomes[1][0] == outcomes[0][0]
    assert outcomes[1][1] == outcomes[0][1]
