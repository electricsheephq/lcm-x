"""The prompt after promotion must fit without cutting any unsummarized rows (#3439)."""

import pytest

from hermes_lcm.compaction import _CompressionState
from tests.test_787_slice1_background_leaf_prep import _engine, _isolated as _isolated


@pytest.mark.parametrize("overhead, recall, ceiling, fits", [
    (0, 0, 850_000, True),
    (10_000, 1_414, 850_000, True),
    (10_000, 1_415, 850_000, False),
    (0, 0, 688_585, False),
])
def test_three_ready_pieces_and_thirteen_shortened_results(tmp_path, monkeypatch, overhead, recall, ceiling, fits):
    engine = _engine(tmp_path, window=1_000_000, context_threshold=.80, leaf_chunk_tokens=24_000,
                     background_merge_prep_enabled=True, proactive_recall_enabled=bool(recall),
                     proactive_recall_budget_tokens=recall)
    try:
        # The running estimate credits the three pieces but still charges for the old tool results.
        state = _CompressionState(prep_enabled=True, promoted_leaves=3, leaf_passes=3, depth_target_tokens=330_000,
                                  estimated_active_tokens=800_740 - 55_758, observed_prompt_tokens=800_740,
                                  working_messages=[{"role": "user", "content": "keep this"}])
        monkeypatch.setattr(engine, "_survival_host_overhead", lambda *_, **kw: overhead)
        monkeypatch.setattr(engine, "_survival_fit_budget", lambda *_: ceiling)
        monkeypatch.setattr(engine, "_survival_measure", lambda rows: 800_740 - 55_758 - 56_396)
        assert engine._prepared_work_is_enough(state) is fits
        if fits:
            assert state.prep_stop_line == 700_000
            assert engine._due_merge_waits(state)
    finally:
        engine.shutdown()


def test_a_missed_trial_writes_nothing_and_is_not_repeated(tmp_path, monkeypatch):
    engine = _engine(tmp_path, background_merge_prep_enabled=True, proactive_recall_enabled=False)
    try:
        state = _CompressionState(prep_enabled=True, promoted_leaves=1, leaf_passes=1, depth_target_tokens=20_000,
                                  estimated_active_tokens=45_000, observed_prompt_tokens=45_000)
        attempts = []

        def assemble(*args, persist=True, **kwargs):
            attempts.append((state.leaf_passes, persist))
            return []

        monkeypatch.setattr(engine, "_assemble_committed_compaction_context", assemble)
        # Condensation and leaf admission see the same miss. After a paid leaf the pass goes on to its ordinary end.
        for state.leaf_passes in (1, 1, 2):
            assert not engine._prepared_work_is_enough(state)
        assert attempts == [(1, False)]
    finally:
        engine.shutdown()
