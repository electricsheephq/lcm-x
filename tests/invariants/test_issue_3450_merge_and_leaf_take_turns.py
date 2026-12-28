"""#3450: on a slow summary route the merge of old summaries and the new leaf take turns.

The merge runs before the leaf and leaves the time of one call for it (#909). When one call needs more than half of
the pass, the merge was cut in the rest that it got. That counted as a hang, the route closed, and the leaf was never
asked for, in every pass. The provider here only moves a fake clock.
"""

import time
from types import SimpleNamespace

import pytest

import hermes_lcm.engine as engine_module
import hermes_lcm.escalation as escalation
import hermes_lcm.survival_fit as survival_fit
import hermes_lcm.tokens as tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import _PRESERVED_OBJECTIVE_CONTEXT_PREFIX, LCMEngine
from tests.test_prepared_merges_pass_side import _seed

TEXT = " alpha beta gamma delta" * 45
TARGET = 1500  # the old summaries may take this much before they are merged
SUMMARY = "Earlier turns, shortened." + " kept fact" * 150 + "\nExpand for details about: turns"


@pytest.fixture
def clock(monkeypatch):
    class Clock:
        offset = 0.0

        def __call__(self):
            return 1000.0 + self.offset

    fake = Clock()
    monkeypatch.setattr(time, "monotonic", fake)
    return fake


@pytest.fixture
def chat(tmp_path, monkeypatch, clock):
    monkeypatch.setattr(survival_fit, "_host_estimate", lambda messages: None)
    monkeypatch.setattr(tokens, "count_tokens", lambda text: 0 if not text else (
        tokens._fallback_token_estimate(text) if isinstance(text, str) else len(text) // 4 + 1))
    engines = []

    class Chat:
        """One engine, one growing list, and a summary model that takes ``seconds`` per answer."""

        def __init__(self, seconds, known=True, **settings):
            self.seconds, self.calls, self.rows, self.turn = seconds, [], [], 0
            self.answer = lambda merge: SUMMARY
            self.engine = LCMEngine(config=LCMConfig(**{**dict(
                database_path=str(tmp_path / "lcm.db"), fresh_tail_count=2, leaf_chunk_tokens=1200,
                context_threshold=0.01, max_assembly_tokens=100_000, condensation_fanin=2,
                summary_prefix_target_tokens=TARGET, survival_fit=False, l3_truncate_tokens=50,
                large_output_externalization_enabled=False, temporal_rollups_enabled=False,
                embeddings_enabled=False), **settings}), hermes_home=str(tmp_path / "hermes"))
            engines.append(self.engine)
            self.engine.on_session_start("S", context_length=200_000, conversation_id="conv")
            if known:  # earlier calls of this route took as long
                self.engine._foreground_estimates.record_call(self.engine._primary_summary_route(), seconds)
            monkeypatch.setattr(escalation, "_invoke_summary_llm", self.provide)

        def provide(self, prompt, max_tokens, model="", timeout=None, reasoning_effort=""):
            merge, seconds = "[user turn" not in prompt, self.seconds
            answer = self.answer(merge)
            if isinstance(answer, tuple):
                answer, seconds = answer
            cut = timeout is not None and seconds > timeout
            clock.offset += timeout if cut else seconds
            self.calls.append(("merge" if merge else "leaf", "cut" if cut else "ok", timeout))
            if cut:
                raise TimeoutError("provider timed out")
            return answer

        def write(self, turns):
            for _ in range(turns):
                self.turn += 1
                n = self.turn
                self.rows += [{"role": "user", "content": f"[user turn {n}]{TEXT}", "timestamp": 10.0 * (n + 1)},
                              {"role": "assistant", "content": f"reply {n}{TEXT}", "timestamp": 10.0 * (n + 1) + 1}]
            self.engine.ingest(self.rows)

        def compact(self, tokens=None):
            """One pass as the host runs it; returns what the model was asked for."""
            start = len(self.calls)
            clock.offset += 60
            self.rows = [dict(row) for row in self.engine.compress(
                self.rows, current_tokens=tokens or self.engine.threshold_tokens + 1)]
            self.engine.on_session_start("S", boundary_reason="compression", old_session_id="S",
                                         context_length=200_000, conversation_id="conv")
            return self.calls[start:]

        def nodes(self, depth):
            return self.engine._dag.get_session_nodes("S", depth=depth)

    yield Chat
    for engine in engines:
        engine.shutdown()


def _kinds(calls):
    return [kind for kind, _end, _timeout in calls]


def _grow_past_target(c):
    """Fast passes until the old summaries need a merge at the start of the next pass; then the route is slow."""
    seconds, c.seconds = c.seconds, 1.0
    c.engine._config.summary_prefix_target_tokens = 100_000
    while c.engine._summary_frontier_tokens() <= TARGET:
        c.write(3)
        c.compact()
    c.engine._config.summary_prefix_target_tokens, c.seconds = TARGET, seconds
    c.engine._foreground_estimates.calls.clear()
    c.engine._foreground_estimates.record_call(c.engine._primary_summary_route(), seconds)
    c.calls.clear()


@pytest.mark.parametrize("seconds", [58.0, 65.0, 99.0, 110.0])
def test_a_slow_route_keeps_summarising_and_merging(chat, seconds):
    """Main: from 58 to 100 s every merge is cut and no leaf is made again; above, no merge ever starts."""
    c = chat(seconds)
    _grow_past_target(c)
    kinds, areas, cut = [], [], []
    for n in range(12):
        c.write(3)
        calls = c.compact()
        cut += [(n, kind) for kind, end, _timeout in calls if end == "cut"]
        kinds += _kinds(calls)
        areas.append(c.engine._summary_frontier_tokens())
    assert cut == ([(0, "merge")] if seconds <= 100 else []), cut  # one try shows that it does not fit
    assert kinds.count("leaf") >= 6 and kinds.count("merge") >= 3, kinds
    assert max(areas) <= 4 * TARGET, areas
    assert not c.engine._summary_circuit_breaker._open_until


@pytest.mark.parametrize("last_slow_merge", [0.0, 110.0])
def test_a_fast_route_still_does_both_in_one_pass(chat, last_slow_merge):
    """57 s: both calls fit, and the merge leaves one call's time for the leaf, as before (#909). What a merge took in
    an earlier slow phase does not matter any more."""
    c = chat(57.0, foreground_soft_seconds=0)
    _grow_past_target(c)
    c.engine._foreground_estimates.merge_wall = last_slow_merge
    c.write(3)
    calls = c.compact()
    assert _kinds(calls) == ["merge", "leaf"], calls
    assert calls[0][2] == pytest.approx(115 - 57, abs=1)


def test_a_merge_that_fits_beside_a_slow_leaf_keeps_running_there(chat):
    """65 s for a leaf, 16 s for a merge: nothing is ever cut, so every pass makes both, as before."""
    c = chat(65.0, foreground_soft_seconds=0)
    _grow_past_target(c)
    c.answer = lambda merge: (SUMMARY, 16.0 if merge else 65.0)
    for _ in range(6):
        c.write(3)
        assert _kinds(c.compact(tokens=c.engine.threshold_tokens + 1200)) == ["merge", "leaf"]
    assert c.engine._summary_frontier_tokens() <= 1.5 * TARGET


def test_the_leaf_follows_a_cut_merge_and_then_the_two_take_turns(chat):
    c = chat(65.0)
    _grow_past_target(c)
    c.write(3)
    calls = c.compact()
    assert [(kind, end) for kind, end, _timeout in calls] == [("merge", "cut"), ("leaf", "ok")], calls
    assert calls[0][2] == pytest.approx(50, abs=1) and calls[1][2] == pytest.approx(65, abs=1)
    c.write(3)
    calls = c.compact()
    assert _kinds(calls) == ["leaf"] and calls[0][2] == pytest.approx(115, abs=1)
    c.write(3)
    calls = c.compact()
    assert _kinds(calls) == ["merge"] and calls[0][2] == pytest.approx(115, abs=1)
    c.write(3)
    assert _kinds(c.compact()) == ["leaf"]


def test_a_merge_that_fits_again_ends_the_turns(chat):
    """A leaf leaves 50 s of a pass. The first merge that has a pass of its own takes 40 s."""
    c = chat(65.0, foreground_soft_seconds=0)
    _take_turns(c)
    c.answer = lambda merge: (SUMMARY, 40.0 if merge else 65.0)
    kinds = []
    for _ in range(4):
        c.write(3)
        kinds.append(_kinds(c.compact()))
    assert set(kinds[0]) == {"merge"} and kinds[1:] == [["merge", "leaf"]] * 3, kinds


@pytest.mark.parametrize("other_work", [0.0, 4.0])
def test_a_merge_that_other_work_cut_short_is_no_hang(chat, clock, monkeypatch, other_work):
    """57 s per call: the merge gets 58 s, or 54 when the pass has done something else before."""
    c = chat(57.0, foreground_soft_seconds=0)
    _grow_past_target(c)
    prepare = c.engine._prepare_compression_sweep

    def prepare_slowly(*args, **kwargs):
        clock.offset += other_work
        return prepare(*args, **kwargs)

    monkeypatch.setattr(c.engine, "_prepare_compression_sweep", prepare_slowly)
    c.write(3)
    assert [(kind, end) for kind, end, _timeout in c.compact()] == [
        ("merge", "cut" if other_work else "ok"), ("leaf", "ok")]
    assert not c.engine._summary_circuit_breaker._open_until


def _take_turns(c):
    """The first slow pass: the merge is cut beside the leaf. The second one gives its time to the leaf."""
    _grow_past_target(c)
    for expected in (["merge", "leaf"], ["leaf"]):
        c.write(3)
        assert _kinds(c.compact()) == expected


@pytest.mark.parametrize("later", [65.0, 16.0])
def test_far_above_the_threshold_a_full_leaf_goes_first(chat, later):
    """A full leaf frees several times as much as a merge, so a merge waits until half a leaf would be enough. Every
    sixth pass tries it in the time that the leaf leaves, because merges may have become faster."""
    c = chat(65.0, foreground_soft_seconds=0)
    _take_turns(c)
    c.answer = lambda merge: (SUMMARY, later if merge else 65.0)
    half, kinds = c.engine._config.leaf_chunk_tokens // 2, []
    for _ in range(10):
        c.write(3)
        kinds.append(_kinds(c.compact(tokens=c.engine.threshold_tokens + half)))
    assert all(kind.count("leaf") == 1 for kind in kinds), kinds
    assert [n for n, kind in enumerate(kinds) if "merge" in kind] == ([4] if later == 65.0 else [4, 5, 6, 7, 8, 9])
    if later == 65.0:
        c.write(3)
        assert _kinds(c.compact(tokens=c.engine.threshold_tokens + half - 1)) == ["merge"]


def test_a_large_fixed_load_does_not_keep_the_merge_away(chat):
    """Tools and instructions alone hold this chat far over its threshold, and less than a full leaf waits."""
    c = chat(65.0)
    _take_turns(c)
    far, kinds, areas = c.engine.threshold_tokens + 10 * c.engine._config.leaf_chunk_tokens, [], []
    for _ in range(16):
        c.write(1)
        kinds += _kinds(c.compact(tokens=far))
        areas.append(c.engine._summary_frontier_tokens())
    assert kinds.count("merge") >= 5 and kinds.count("leaf") >= 5, kinds
    assert areas[-1] <= areas[7], areas  # the old summaries do not pile up


@pytest.mark.parametrize("head, due", [("summaries", True), ("task", True), ("joined", False), ("gone", False)])
def test_only_text_that_a_leaf_can_take_counts_as_waiting(chat, head, due):
    """Four short messages wait, less than a full leaf. The row with the old summaries can also hold LCM-X's copy of a
    long task, which no leaf takes, or a long message that the host joined to it. Without it, eight messages wait."""
    c = chat(65.0)
    _take_turns(c)
    old = c.rows[0]["content"]
    old, long_text = old[:c.engine._verified_lcm_summary_prefix_end(old)], "a long text" + TEXT * 8
    c.write(5)
    rows = c.rows[-6:]
    if head == "gone":
        rows = c.rows[-10:]
    else:
        text = {"summaries": old, "joined": old + "\n\n" + long_text,
                "task": _PRESERVED_OBJECTIVE_CONTEXT_PREFIX + "\n" + long_text + "\n\n---\n\n" + old}[head]
        rows = [{"role": "user", "content": text}, *rows]
    state = SimpleNamespace(
        working_messages=rows, estimated_active_tokens=c.engine.threshold_tokens + 10 * c.engine._config.leaf_chunk_tokens)
    assert c.engine._merge_is_due(state) is due


@pytest.mark.parametrize("merge_seconds, waiting", [(16.0, 0), (65.0, 0), (65.0, 1_000_000)])
def test_a_pass_without_a_leaf_goes_to_the_merge(chat, monkeypatch, merge_seconds, waiting):
    """No leaf can be made, because every message that is left is recent or, in the last case, for another reason
    although much text waits: the merge does not wait for one."""
    c = chat(65.0)
    _take_turns(c)
    c.answer = lambda merge: (SUMMARY, merge_seconds if merge else 65.0)
    c.engine._config.fresh_tail_count = 10_000
    if waiting:
        monkeypatch.setattr(c.engine, "_merge_is_due", lambda state: False)
    c.engine._foreground_estimates.merges_waiting.clear()
    far = c.engine.threshold_tokens + 10 * c.engine._config.leaf_chunk_tokens
    calls = c.compact(tokens=far)
    assert calls and set(_kinds(calls)) == {"merge"} and calls[0][2] == pytest.approx(115, abs=1), calls


def test_after_a_failed_leaf_the_merge_waits_for_the_next_pass(chat):
    """The leaf took part of the time and brought nothing: a merge would be cut now."""
    c = chat(65.0)
    _take_turns(c)
    c.answer = lambda merge: (SUMMARY, 65.0) if merge else ("", 5.0)
    c.write(12)
    calls = c.compact(tokens=c.engine.threshold_tokens + 4000)
    assert set(_kinds(calls)) == {"leaf"}, calls


def test_every_chat_has_its_own_turn(chat):
    """Two chats on one engine: the merge of the one that waits gives the other no turn, and loses none to it."""
    c = chat(65.0)
    _take_turns(c)
    waiting, own = c.engine._foreground_estimates.merges_waiting, c.engine._hold_conversation_key()
    assert waiting.pop(own) == 1
    waiting["another chat"] = 1
    c.write(3)
    assert _kinds(c.compact()) == ["leaf"] and waiting == {"another chat": 1, own: 1}
    c.write(3)
    assert _kinds(c.compact()) == ["merge"] and waiting == {"another chat": 1}


def test_a_prepared_merge_still_counts_when_no_leaf_follows(chat):
    """It is published without a call, and no leaf can be made after it: the pass reports the merge."""
    c = chat(110.0)
    _grow_past_target(c)
    e = c.engine
    e._config.background_merge_prep_enabled, e._config.fresh_tail_count = True, 10_000
    _seed(e, e._select_threshold_sweep_condensation_group())
    before = len(c.nodes(1))
    assert c.compact() == [] and len(c.nodes(1)) == before + 1
    status = e.get_status()["threshold_full_sweep"]
    assert (status["condensation_passes"], status["stop_reason"]) == (1, "raw_prefix_drained"), status
    assert not e._sweep_budget_hold_active()


@pytest.mark.parametrize("answer", ["no-answer", "never-answers"])
def test_a_merge_that_always_fails_does_not_keep_the_leaf_away(chat, clock, answer):
    """#909's case on a slow route: the merge fails in its own turn, and the leaf still gets every other pass."""
    c = chat(65.0)
    _take_turns(c)
    c.answer = lambda merge: SUMMARY if not merge else ("", 75.0 if answer == "no-answer" else 10_000.0)
    leaves = []
    for _ in range(8):
        c.write(3)
        if answer == "never-answers":
            clock.offset += 600  # longer than the closed route stays closed
        leaves.append(_kinds(c.compact()).count("leaf"))
    assert sum(leaves) >= 4 and all(a + b for a, b in zip(leaves, leaves[1:])), leaves


@pytest.mark.parametrize("hard, both", [(160, True), (120, False)])
def test_the_operators_advice_for_a_slow_route(chat, hard, both):
    """docs/operator-guide.md: the hard bound alone lets a merge and a leaf of 65 seconds run in one pass."""
    c = chat(65.0, foreground_hard_seconds=hard)
    _grow_past_target(c)
    passes = []
    for _ in range(4):
        c.write(3)
        passes.append(_kinds(c.compact()))
    assert passes == ([["merge", "leaf"]] * 4 if both else [["merge", "leaf"], ["leaf"], ["merge"], ["leaf"]])
    assert [end for _kind, end, _timeout in c.calls].count("cut") == (0 if both else 1)


def test_a_dead_route_is_still_closed(chat):
    """A call that is cut before the usual time of a call proves nothing, so the next pass may ask at once. There the
    leaf gets a whole pass, and its silence closes the route."""
    c = chat(65.0)
    _grow_past_target(c)
    c.answer = lambda merge: (SUMMARY, 10_000.0)
    c.write(3)
    assert [end for _kind, end, _timeout in c.compact()] == ["cut", "cut"]
    assert not c.engine._summary_circuit_breaker._open_until
    c.write(3)
    calls = c.compact()
    assert _kinds(calls) == ["leaf"] and calls[0][2] == pytest.approx(115, abs=1)
    assert c.engine._summary_circuit_breaker._open_until


def test_an_unknown_route_that_hangs_on_the_merge_is_closed_as_before(chat):
    c = chat(65.0)
    _grow_past_target(c)
    c.engine._foreground_estimates.calls.clear()  # a new process: a call is taken to need 30 s
    c.answer = lambda merge: (SUMMARY, 10_000.0)
    c.write(3)
    assert [(kind, end) for kind, end, _timeout in c.compact()] == [("merge", "cut")]
    assert c.engine._summary_circuit_breaker._open_until


@pytest.mark.parametrize("leaf_seconds", [60.0, 80.0])
@pytest.mark.parametrize("fallback", [False, True], ids=["no-fallback", "failed-fallback"])
def test_the_field_sequence_of_a_69_and_then_a_43_second_cut(chat, clock, monkeypatch, leaf_seconds, fallback):
    """The report of 16 December (v0.32.0): a call usually takes 45.5 s, a merge now needs more. Its cut after 69.1 s
    may close the route. The next one, after 43.2 s, is shorter than the usual call and must not close it again, so a
    leaf follows in that pass (60 s) or in the next one (80 s). The model's error came 2.3 s after each limit."""
    c = chat(45.5, summary_fallback_models=["fb/second"] if fallback else [])
    _grow_past_target(c)
    c.answer = lambda merge: (SUMMARY, 80.0 if merge else leaf_seconds)
    prepare, asked_fallback = c.engine._prepare_compression_sweep, []

    def prepare_in_400_ms(*args, **kwargs):
        clock.offset += 0.4
        return prepare(*args, **kwargs)

    def provide(prompt, max_tokens, model="", **kwargs):
        if model == "fb/second":
            asked_fallback.append(len(c.calls))
            raise ConnectionError("Connection error.")
        try:
            return c.provide(prompt, max_tokens, model=model, **kwargs)
        except TimeoutError:
            clock.offset += 2.3
            raise

    monkeypatch.setattr(c.engine, "_prepare_compression_sweep", prepare_in_400_ms)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", provide)
    breaker, route = c.engine._summary_circuit_breaker, c.engine._primary_summary_route()

    c.write(3)
    calls = c.compact()
    assert [(kind, end) for kind, end, _timeout in calls] == [("merge", "cut")], calls
    assert calls[0][2] == pytest.approx(69.1, abs=0.05) and not breaker.allows(route, prune=False)
    assert bool(asked_fallback) is fallback

    clock.offset += 300  # until the route is open again
    leaves = len(c.nodes(0))
    c.write(3)
    calls = c.compact()
    assert calls[0][:2] == ("merge", "cut") and calls[0][2] == pytest.approx(43.2, abs=0.05), calls
    assert _kinds(calls) == ["merge", "leaf"] and breaker.allows(route, prune=False), calls
    if leaf_seconds == 80.0:
        assert calls[1][1] == "cut" and len(c.nodes(0)) == leaves, calls
        c.write(3)
        calls = c.compact()
    assert calls[-1][:2] == ("leaf", "ok") and len(c.nodes(0)) > leaves, calls
    assert breaker.allows(route, prune=False)


def test_a_list_over_the_window_gets_a_leaf_in_every_pass(chat, clock):
    """The provider refused the request: there every pass makes a leaf, which frees more than a merge."""
    c = chat(65.0)
    _take_turns(c)
    for _ in range(3):
        c.write(3)
        clock.offset += 400
        assert _kinds(c.compact(tokens=210_000)) == ["leaf"]


# #2955: the soft target (60 s) ends a pass that can stop. A pass that only merged cannot: no message has left the prompt.


@pytest.mark.parametrize("merge_seconds, leaf_seconds, settings", [
    (31.0, 31.0, {}), (43.0, 43.0, {}), (57.0, 57.0, {}),
    (37.7, 25.0, {"foreground_hard_seconds": 90}),  # a user's report
    (75.0, 75.0, {"foreground_soft_seconds": 100, "foreground_hard_seconds": 200}),
])
def test_a_merge_before_the_leaf_does_not_cost_the_leaf(chat, merge_seconds, leaf_seconds, settings):
    """Main: the merge ends, the leaf would end after the soft target, and the pass returns the same messages."""
    c = chat(leaf_seconds, **settings)
    _grow_past_target(c)
    c.answer = lambda merge: (SUMMARY, merge_seconds if merge else leaf_seconds)
    c.write(3)
    before = len(c.rows)
    assert [(kind, end) for kind, end, _timeout in c.compact()] == [("merge", "ok"), ("leaf", "ok")]
    assert len(c.rows) < before


def test_only_the_first_leaf_passes_the_soft_target(chat):
    """20 s per call and much text: three merges, one leaf after 60 s, and no second one."""
    c = chat(20.0)
    _grow_past_target(c)
    c.engine._config.summary_prefix_target_tokens = 100_000
    while len(c.engine._summary_frontier_nodes()) < 8:
        c.write(3)
        c.compact()
    c.engine._config.summary_prefix_target_tokens = 1
    c.write(40)
    c.calls.clear()
    c.compact()
    assert _kinds(c.calls) == ["merge"] * 3 + ["leaf"]
    assert c.engine.get_status()["threshold_full_sweep"]["stop_reason"] == "soft_target_reached"


@pytest.mark.parametrize("seconds, merges", [(25.0, 1), (20.0, 2)])
def test_a_merge_after_the_first_leaf_keeps_to_the_soft_target(chat, seconds, merges):
    """The leaf takes every message that waits, and the old summaries are over their size again."""
    c = chat(seconds)
    _grow_past_target(c)
    c.write(3)
    c.engine._config.leaf_chunk_tokens = 100_000
    c.engine._config.summary_prefix_target_tokens = c.engine._summary_frontier_tokens() - 1
    c.compact()
    status = c.engine.get_status()["threshold_full_sweep"]
    assert (status["leaf_passes"], status["condensation_passes"], len(c.calls)) == (1, merges, 1 + merges), status


@pytest.mark.parametrize("note", [False, True])
def test_merges_without_a_leaf_keep_to_the_soft_target(chat, note):
    """No message is left to summarise. The merges that follow are not the first leaf, also not after a cover note."""
    c = chat(43.0, cover_notes_enabled=note)
    _grow_past_target(c)
    if note:
        c.write(30)
        c.rows = c.rows[-14:]
        c.write(3)
    c.engine._config.fresh_tail_count = 10_000
    c.engine._config.summary_prefix_target_tokens = 1
    assert _kinds(c.compact()) == ["merge"]


def test_a_leaf_that_the_hard_bound_refuses_still_waits(chat):
    c = chat(43.0)
    _grow_past_target(c)
    c.answer = lambda merge: (SUMMARY, 80.0)  # twice as slow as the route has ever been
    c.write(3)
    assert _kinds(c.compact()) == ["merge"]
    assert c.engine.get_status()["threshold_full_sweep"]["stop_reason"] == "time_budget_exhausted"


@pytest.mark.parametrize("seconds", [20.0, 30.0, 43.0, 57.0])
def test_every_pass_of_a_long_chat_stores_a_leaf(chat, seconds):
    c = chat(seconds)
    _grow_past_target(c)
    areas = []
    for _ in range(25):
        c.write(3)
        assert "leaf" in _kinds(c.compact())
        areas.append(c.engine._summary_frontier_tokens())
    assert max(areas) <= 3 * TARGET, areas  # and the old summaries do not pile up


def test_a_cover_note_is_not_the_first_leaf(chat):
    """The note about messages that Hermes no longer shows asks no model and takes nothing out of the prompt."""
    c = chat(31.0, cover_notes_enabled=True)
    _grow_past_target(c)
    c.write(30)
    c.rows = c.rows[-14:]
    c.write(3)
    before = len(c.rows)
    assert _kinds(c.compact()) == ["merge", "leaf"]
    assert len(c.rows) < before


def test_the_first_leaf_keeps_the_longer_time_of_the_depth_catch_up(chat):
    """With a depth target the pass may go on past the hard bound, so a leaf of 100 s after a merge of 43 s fits."""
    c = chat(43.0, depth_target_ratio=0.004)
    _grow_past_target(c)
    c.answer = lambda merge: (SUMMARY, 43.0 if merge else 100.0)
    for _ in range(5):
        c.write(3)
        calls = c.compact(tokens=c.engine.threshold_tokens + 3000)
        assert calls[-1][:2] == ("leaf", "ok"), calls


def test_no_leaf_without_its_extraction_after_a_merge(chat, clock, monkeypatch):
    """Extraction reads the messages before they leave the prompt. After a merge there is no time for both inside the
    soft target, so with extraction on the pass ends there, as before."""
    c = chat(43.0, extraction_enabled=True)
    _grow_past_target(c)
    read = []

    def extract(**call):
        clock.offset += 10
        read.append(call["serialized_messages"])

    monkeypatch.setattr(engine_module, "extract_before_compaction", extract)
    for _ in range(8):
        c.write(3)
        already = len(read)
        calls = _kinds(c.compact())
        assert calls.count("leaf") == len(read) - already, calls
