"""Regression tests for the opt-in cover note's selection and lifecycle."""

import re


from tests.test_issue_3081_cover_note import (
    _append,
    _compact,
    _notes,
    _text,
)
from tests.test_issue_671_stub_first_exit import make_engine as make_engine
from tests.test_issue_904_hidden_only_no_growth import _history, engine as engine


def test_survival_notice_does_not_name_sources_with_a_shown_note(engine):
    instance, _ = engine
    instance._config.cover_notes_enabled = True
    system = _text("Synthetic system instruction.", "system")
    history = _history(124)
    _append(instance, [system, *history])
    view = [system, *history[-98:]]
    instance._ingest_cursor = len(view)
    output = _compact(instance, view)

    note, = _notes(instance)
    assert output[0]["role"] == "system"
    mapped = instance._get_store_id_map_for_messages(output)
    fitted, dropped, _, _, notice = instance._survival_cut(
        output, 2, 6000, True, "synthetic overflow", mapped, whole_turns=True,
    )

    assert dropped > 0
    assert any(note.summary in row["content"] for row in fitted)
    assert notice in fitted[0]["content"]
    ids = {sid for lo, hi in re.findall(r"(\d+)\.\.(\d+)", notice)
           for sid in range(int(lo), int(hi) + 1)}
    assert ids and ids.isdisjoint(note.source_ids)
