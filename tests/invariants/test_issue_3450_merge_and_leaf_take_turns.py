"""#3450: on a slow summary route the merge of old summaries and the new leaf take turns.

The merge runs before the leaf and leaves the time of one call for it (#909). When one call needs more than half of
the pass, the merge was started in a rest that it could not use: it was cut, counted as a hang, the route closed,
and the leaf was never asked for, in every pass. The provider here only moves a fake clock.
"""

import time

import pytest

import hermes_lcm.escalation as escalation
import hermes_lcm.survival_fit as survival_fit
import hermes_lcm.tokens as tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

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
            return [n for n in self.engine._dag.get_session_nodes("S", limit=None) if n.depth == depth]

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
    kinds, areas = [], []
    for _ in range(12):
        c.write(3)
        calls = c.compact()
        assert all(end == "ok" for _kind, end, _timeout in calls), calls
        kinds += _kinds(calls)
        areas.append(c.engine._summary_frontier_tokens())
    assert kinds.count("leaf") >= 5 and kinds.count("merge") >= 2, kinds
    assert max(areas) <= 4 * TARGET, areas
    assert not c.engine._summary_circuit_breaker._open_until


def test_a_fast_route_still_does_both_in_one_pass(chat):
    """57 s: both calls fit, and the merge leaves one call's time for the leaf, as before (#909)."""
    c = chat(57.0, foreground_soft_seconds=0)
    _grow_past_target(c)
    c.write(3)
    calls = c.compact()
    assert _kinds(calls) == ["merge", "leaf"], calls
    assert calls[0][2] == pytest.approx(115 - 57, abs=1)


def test_the_leaf_goes_first_and_the_merge_gets_the_whole_next_pass(chat):
    c = chat(65.0)
    _grow_past_target(c)
    c.write(3)
    assert _kinds(c.compact()) == ["leaf"]
    assert c.engine.get_status()["threshold_full_sweep"]["pre_leaf_condensation_stop_reason"] == "time_budget_exhausted"
    c.write(3)
    calls = c.compact()
    assert _kinds(calls) == ["merge"] and calls[0][2] == pytest.approx(115, abs=1)
    c.write(3)
    assert _kinds(c.compact())[0] == "leaf" or c.engine._summary_frontier_tokens() <= TARGET


def test_far_above_the_threshold_every_pass_is_the_leafs(chat):
    """A leaf frees several times as much as a merge, so a merge waits until half a leaf would be enough."""
    c = chat(65.0)
    _grow_past_target(c)
    half = c.engine._config.leaf_chunk_tokens // 2
    for _ in range(4):
        c.write(3)
        assert _kinds(c.compact(tokens=c.engine.threshold_tokens + half)) == ["leaf"]
    c.write(3)
    assert _kinds(c.compact(tokens=c.engine.threshold_tokens + half - 1)) == ["merge"]


@pytest.mark.parametrize("answer", ["", TimeoutError], ids=["no-answer", "never-answers"])
def test_a_merge_that_always_fails_does_not_keep_the_leaf_away(chat, clock, answer):
    """#909's case on a slow route: the merge fails in its own turn, and the leaf still gets every other pass."""
    c = chat(65.0)
    _grow_past_target(c)
    c.answer = lambda merge: (SUMMARY if not merge else ("", 5.0) if answer == "" else ("", 10_000.0))
    leaves = []
    for _ in range(8):
        c.write(3)
        clock.offset += 600  # longer than a closed route or a hold lasts
        leaves.append(_kinds(c.compact()).count("leaf"))
    assert sum(leaves) >= 4 and all(a + b for a, b in zip(leaves, leaves[1:])), leaves


def test_nothing_to_summarise_still_lets_the_merge_have_its_turn(chat, clock):
    """The waiting pass is no proof that nothing can be done: after the usual pause the merge runs."""
    c = chat(65.0)
    _grow_past_target(c)
    c.engine._config.fresh_tail_count = 10_000  # every message that is left is recent
    assert c.compact() == [] and not c.engine._no_progress_proof_complete
    clock.offset += 600
    assert _kinds(c.compact()) == ["merge"]


def test_a_list_over_the_window_gets_a_leaf_in_every_pass(chat, clock):
    """The provider refused the request: there every pass makes a leaf, which frees more than a merge."""
    c = chat(65.0)
    _grow_past_target(c)
    for _ in range(3):
        c.write(3)
        clock.offset += 400
        assert _kinds(c.compact(tokens=210_000)) == ["leaf"]
