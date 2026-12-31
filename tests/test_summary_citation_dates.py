"""Citation dates derived from synthetic source rows and fake provider replies."""

from datetime import datetime, timezone

import pytest

from hermes_lcm import escalation, leaf_prep
from hermes_lcm.summary_stamps import without_span
from hermes_lcm.tokens import count_tokens
from tests.test_787_slice1_background_leaf_prep import _crossing_view, _engine, _turn_end
from tests.test_summary_coverage_line import (
    _assert_replay, _compress, _nodes, _stored_row_signature,
)

FIRST = datetime(2026, 11, 24, 23, 0, tzinfo=timezone.utc).timestamp()
SECOND = FIRST + 86400
SETTINGS = dict(summary_coverage_line=True, summary_input_stamps=True, summary_prompt_version=4, embeddings_enabled=False)
HINT = "\nExpand for details about: synthetic turns"


def _dated_view(instance):
    view = _crossing_view(instance)
    for index, row in enumerate(view[1:]):
        row["timestamp"] = FIRST if index == 0 else SECOND
    return view


def _assert_stored(node, expected, messages=None):
    messages = messages or node.source_ids
    expected = expected.removesuffix(HINT) + f"\n#{min(messages)}-{max(messages)}, 2026-11-24/25" + HINT
    assert node.summary == expected
    assert node.token_count == count_tokens(expected)


@pytest.mark.parametrize(("enabled", "version"), [(True, 4), (False, 4), (True, 5)], ids=["on", "off", "prompt-v5"])
def test_leaf_preserves_citations_and_replays_warm_and_cold(tmp_path, monkeypatch, enabled, version):
    settings = dict(SETTINGS, summary_citation_dates=enabled, summary_prompt_version=version,
                    background_leaf_prep_enabled=False)
    instance = _engine(tmp_path, **settings)
    try:
        view = _dated_view(instance)[:32]
        instance.ingest(view)
        first, second = (row[0] for row in instance._store.connection.execute(
            "SELECT store_id FROM messages WHERE role='user' ORDER BY store_id LIMIT 2"
        ))
        reply = f"- Ring (#{first}).\n- Knock (#{second})." + HINT
        monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: reply)
        out = _compress(instance, view)
        leaf = _nodes(instance)[0]
        assert {first, second} <= set(leaf.source_ids)
        _assert_stored(leaf, reply)
        assert leaf.expand_hint == "synthetic turns"
        rows = _stored_row_signature(instance)
        _assert_replay(instance, out, leaf.node_id)
        assert _stored_row_signature(instance) == rows
    finally:
        instance.shutdown()

    restarted = _engine(tmp_path, **settings)
    try:
        _assert_replay(restarted, out, leaf.node_id)
        assert _stored_row_signature(restarted) == rows
    finally:
        restarted.shutdown()


def test_missing_input_labels_do_not_turn_a_number_into_a_message_date(tmp_path, monkeypatch):
    instance = _engine(tmp_path, **SETTINGS, background_leaf_prep_enabled=False)
    try:
        view = _dated_view(instance)[:32]
        instance.ingest(view)
        first = instance._store.connection.execute("SELECT MIN(store_id) FROM messages WHERE role='user'").fetchone()[0]
        reply = f"- Ring (#{first})." + HINT
        monkeypatch.setattr(instance, "_selected_leaf_stamps", lambda *a, **k: {})
        monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: reply)
        _compress(instance, view)
        leaf = _nodes(instance)[0]
        assert first in leaf.source_ids
        _assert_stored(leaf, reply)
    finally:
        instance.shutdown()


def test_prepared_ticket_number_keeps_the_writers_text(tmp_path, monkeypatch):
    reply = "Merged the date fix (#2).\nPaid on 2026-11-19 (#3 on 11-19)." + HINT
    monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: reply)
    monkeypatch.setattr(leaf_prep, "_LEAF_PREP", leaf_prep._LeafPrep())
    instance = _engine(tmp_path, **SETTINGS, summary_citation_dates=True)
    try:
        view = _dated_view(instance)
        _turn_end(instance, view)
        out = _compress(instance, view)
        assert leaf_prep.status()["promoted"]
        leaf = _nodes(instance)[0]
        assert 2 in leaf.source_ids
        _assert_stored(leaf, reply)
        _assert_replay(instance, out, leaf.node_id)
    finally:
        instance.shutdown()


@pytest.mark.parametrize("copied", [False, True], ids=["ticket", "coverage"])
def test_merge_keeps_old_citations_and_omits_copied_coverage(tmp_path, monkeypatch, copied):
    cover = "Covers: 2026-11-24 23:00Z to 2026-11-25 23:00Z (#1 to #12)."
    old = cover + "\nMerged the date fix (#2). " + "The ferry was late. " * 12 + HINT
    instance = _engine(tmp_path, **SETTINGS, summary_citation_dates=False, background_leaf_prep_enabled=False)
    try:
        view = _dated_view(instance)[:32]
        monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: old)
        instance.ingest(view)
        out = _compress(instance, view)
        _compress(instance, out + _crossing_view(instance)[33:38])
        leaves = _nodes(instance)
        assert len(leaves) >= 2 and 2 in leaves[0].source_ids
        expected = "Covers: invoices only.\n" + ("Ferry delayed." if copied else "Merged the date fix (#2).") + HINT
        reply = expected.replace("\n", "\n" + cover + "\n", 1) if copied else expected
        monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: reply)
        instance._config.summary_citation_dates = True
        instance._condense_summary_nodes(leaves[:2])
        assert all(without_span(instance._dag.get_node(n.node_id).summary) == old for n in leaves)
        # A merged summary names the messages below its sources, once.
        _assert_stored(_nodes(instance)[-1], expected, [sid for n in leaves[:2] for sid in n.source_ids])
    finally:
        instance.shutdown()
