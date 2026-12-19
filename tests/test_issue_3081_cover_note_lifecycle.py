"""Regression tests for the opt-in cover note's selection and lifecycle."""

from contextlib import contextmanager
from copy import deepcopy
import re

import pytest

from hermes_lcm.engine import LCMEngine
from hermes_lcm.tokens import count_messages_tokens
from tests.test_issue_3081_cover_note import (
    _append,
    _compact,
    _notes,
    _text,
    _view,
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


@contextmanager
def _bind(config, home, session, conversation, window=128_000):
    instance = LCMEngine(config=config, hermes_home=str(home))
    try:
        instance.on_session_start(session, conversation_id=conversation, context_length=window)
        yield instance
    finally:
        instance.shutdown()


@pytest.mark.parametrize("kind", ["unknown", "fit-off", "forced"])
def test_route_refusal_preserves_setting_off_nodes(engine, tmp_path, monkeypatch, kind):
    template, _ = engine

    def rejected(chunk, **kwargs):
        return chunk[:1], count_messages_tokens(chunk[:1]), "Synthetic emergency leaf", 3, 0

    def run(enabled):
        config = deepcopy(template._config)
        config.database_path = str(tmp_path / f"route-{enabled}.db")
        config.cover_notes_enabled = enabled
        config.survival_fit = kind != "fit-off"
        if kind == "forced":
            config.max_assembly_tokens = 20_000
        with _bind(config, tmp_path, "route", "route") as instance:
            if kind == "unknown":
                instance.context_length = 0
            monkeypatch.setattr(instance, "_summary_route_available", lambda: False)
            monkeypatch.setattr(instance, "_summarize_leaf_chunk_with_rescue", rejected)
            view = _view(instance, 150)
            assert instance._should_force_overflow_recovery(messages=view) is (kind == "forced")
            _compact(instance, view, bypass_cooldown=kind == "forced")
            assert not _notes(instance)
            nodes = instance._dag.get_session_nodes(instance._session_id)
            return [(node.summary, node.source_ids, node.depth, node.source_token_count) for node in nodes]

    expected = run(False)
    assert expected and expected[0][1] == [1]
    assert run(True) == expected
