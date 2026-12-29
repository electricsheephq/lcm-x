"""One log line says what a compaction took from the background and what it made itself. Merges stood in no line before."""

from hermes_lcm import tokens
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import _turn_end
from tests.test_787_slice1_background_leaf_prep import provider as provider
from tests.test_a_piece_refused_in_the_middle import _grow
from tests.test_a_piece_refused_in_the_middle import play as play
from tests.test_prepared_pass_stops import ON
from tests.test_promote_before_condensation import clock as clock
from tests.test_promote_before_condensation import sweep as sweep

LINE = "LCM compaction work: "


def _lines(caplog):
    return [message for message in caplog.messages if message.startswith(LINE)]


def test_it_counts_prepared_leaves_and_calls(play, caplog):
    seen = play(places=[12], rounds=2)
    first, second = _lines(caplog)
    assert first.startswith(f"{LINE}merges_made=0 merges_ready=0 pieces_used=12 pieces_refused={seen[0][2]} calls=1 summary_tokens=")
    assert second.startswith(f"{LINE}merges_made=0 merges_ready=0 pieces_used={seen[1][1]} pieces_refused=0 calls=0 summary_tokens=")


def _compress(engine):
    view = _grow([{"role": "system", "content": "system prompt"}], 0.8)
    _turn_end(engine, view)
    engine.compress(view, current_tokens=tokens.count_messages_tokens(view))


def test_it_counts_merges_made_while_waiting(sweep, provider, caplog):
    engine = sweep(leaves=64, **{**ON, "background_merge_prep_enabled": False})
    engine._config.summary_prefix_target_tokens = 100
    _compress(engine)
    merges = sum(node.depth > 0 for node in engine._dag.get_session_nodes("S", limit=1000))
    line, = _lines(caplog)
    assert merges and f"merges_made={merges} merges_ready=0 " in line
    assert line.endswith(f" summary_tokens={engine._summary_frontier_tokens()}")


def test_a_compaction_without_either_writes_no_such_line(sweep, provider, caplog):
    engine = sweep(leaves=64, background_leaf_prep_enabled=False)
    engine._config.summary_prefix_target_tokens = 10**6
    _compress(engine)
    assert any("LCM compaction stop: " in message for message in caplog.messages) and not _lines(caplog)
