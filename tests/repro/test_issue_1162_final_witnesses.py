"""A transformed occurrence never replaces its escaped source's summary."""

import pytest

from hermes_lcm.externalize import extract_externalized_ref
from hermes_lcm.survival_codec import project_message, projection_mark_candidates
from hermes_lcm.tokens import count_message_tokens
from tests.differential.cases import call
from tests.harness import make_engine
from tests.repro.test_issue_1162_review_probes import SYSTEM, _leaf, _text
from tests.old_joined_row import old_joined_rows  # noqa: F401  (a fixture, asked for by name)


SUMMARY = "The escaped source explained the synthetic task."
LATEST = {"role": "user", "content": "Newest request.", "timestamp": 20.0}


def record_escape(engine, rows, source):
    engine.ingest(rows)
    stored = engine._store.get_session_messages("S")
    row = next(item for item in stored if item["content"] == source["content"])
    _leaf(engine, SUMMARY, [row["store_id"]])
    engine._record_retained_escape([(row["store_id"], source["role"], "shown")])
    return row, stored


@pytest.mark.parametrize("shape", ["projection", "active-stub"])
def test_witness_was_transformed_before_selection(shape, tmp_path):
    engine = make_engine(
        tmp_path, window=16_000, conversation_id="conv", temporal_rollups_enabled=False,
        fresh_tail_count=2, large_output_externalization_enabled=True,
        large_output_externalization_threshold_chars=1_000_000,
        large_output_active_replay_stubbing_enabled=shape == "active-stub",
        large_output_active_replay_stub_threshold_tokens=10_000,
        large_output_active_replay_stub_aged_threshold_tokens=60,
    )
    try:
        ask = {"role": "user", "content": "Read the file.", "timestamp": 8.0}
        request = {"role": "assistant", "content": "", "tool_calls": [call("large")]}
        output = {"role": "tool", "content": "FILE-BODY " + "many rows in the file\n" * 210,
                  "tool_name": "probe", "tool_call_id": "large", "timestamp": 10.0}
        reply = {"role": "assistant", "content": "Done reading.", "timestamp": 11.0}
        after = [reply, {"role": "user", "content": "A later question.", "timestamp": 12.0},
                 {"role": "assistant", "content": "A later answer."}, LATEST]
        source, stored = record_escape(engine, [ask, request, output, *after], output)
        shown = output
        if shape == "projection":
            shown = project_message(output, source, count_message_tokens(output))
            assert engine._survival_projection_source(shown, "tool", shown["content"]) == source
        prompt = engine._assemble_context(SYSTEM, [ask, request, shown, *after], include_lcm_note=False)
        returned = next(row for row in prompt if row.get("tool_call_id") == "large")
        if shape == "active-stub":
            assert extract_externalized_ref(returned["content"])
        else:
            assert projection_mark_candidates(returned["content"], None)
        assert output["content"] not in _text(prompt) and SUMMARY in _text(prompt)
        assert engine._store.get_session_messages("S") == stored
    finally:
        engine.shutdown()


@pytest.mark.usefixtures("old_joined_rows")
@pytest.mark.parametrize("shape", ["coalesce", "carrier", "fold", "splice"])
def test_witness_was_transformed_after_selection(shape, tmp_path):
    engine = make_engine(tmp_path, window=16_000, conversation_id="conv", temporal_rollups_enabled=False)
    try:
        ask = {"role": "user", "content": "Earlier request.", "timestamp": 8.0}
        source = {"role": "assistant", "content": "Escaped reply.", "timestamp": 10.0}
        extra = {"role": "assistant", "content": "Another reply.", "timestamp": 12.0}
        if shape in {"carrier", "splice"}:
            source = {"role": "user", "content": "Escaped request.", "timestamp": 10.0}
        _, stored = record_escape(engine, [ask, source, extra, LATEST], source)
        system = SYSTEM
        options = {}
        tail = [ask, source, extra, LATEST]
        if shape in {"carrier", "fold"}:
            _leaf(engine, "The hidden prerequisite.", [stored[0 if shape == "carrier" else 2]["store_id"]])
            tail = [source, LATEST]
            if shape == "carrier":
                system = None
            else:
                options["retained_user_message"] = ask
        elif shape == "splice":
            options["_choose_stub_replay"] = lambda rows, *_: [row for row in rows if row is not source]
        prompt = engine._assemble_context(system, tail, include_lcm_note=False, **options)
        assert all(row.get("content") != source["content"] for row in prompt)
        assert SUMMARY in _text(prompt)
        assert engine._store.get_session_messages("S") == stored
    finally:
        engine.shutdown()


def test_survival_fit_cancels_omission_before_return(tmp_path, monkeypatch):
    engine = make_engine(
        tmp_path, window=16_000, conversation_id="conv", temporal_rollups_enabled=False, fresh_tail_count=2,
    )
    try:
        source = {"role": "user", "content": "escaped source words " * 900, "timestamp": 10.0}
        old_reply = {"role": "assistant", "content": "Reply to the escaped request.", "timestamp": 11.0}
        recent = {"role": "user", "content": "Recent request.", "timestamp": 12.0}
        recent_reply = {"role": "assistant", "content": "Recent reply.", "timestamp": 13.0}
        tail = [source, old_reply, recent, recent_reply, LATEST]
        _, stored = record_escape(engine, tail, source)

        def assemble(*_args, **_kwargs):
            result = engine._assemble_context(SYSTEM, tail, include_lcm_note=False)
            engine._ingest_cursor = len(result)
            return result

        applied = []
        apply_fit = engine._apply_survival_fit

        def apply(rows, *args, **kwargs):
            applied.append(_text(rows))
            return apply_fit(rows, *args, **kwargs)

        monkeypatch.setattr(engine, "_apply_survival_fit", apply)
        monkeypatch.setattr(engine, "_compress_impl", assemble)
        monkeypatch.setattr(engine, "_survival_fit_args", lambda *_args, **_kwargs: {
            "reason": "synthetic fit", "request_cap": 450,
        })
        result = engine.compress([SYSTEM, *tail], current_tokens=2_800)
        assert all(row.get("content") != source["content"] for row in result)
        assert SUMMARY in _text(result)
        assert len(applied) == 1 and SUMMARY in applied[0]
        assert result[-1] == LATEST
        assert engine._store.get_session_messages("S") == stored
    finally:
        engine.shutdown()


def test_tool_pair_reorder_keeps_raw_witnesses(tmp_path):
    engine = make_engine(tmp_path, window=16_000, conversation_id="conv", temporal_rollups_enabled=False)
    try:
        ask = {"role": "user", "content": "Read both files.", "timestamp": 8.0}
        request = {"role": "assistant", "content": "", "tool_calls": [call("first"), call("second")]}
        first = {"role": "tool", "content": "First file.", "tool_name": "probe", "tool_call_id": "first"}
        second = {"role": "tool", "content": "Second file.", "tool_name": "probe", "tool_call_id": "second"}
        _, stored = record_escape(engine, [ask, request, first, second, LATEST], second)
        prompt = engine._assemble_context(SYSTEM, [ask, request, second, first, LATEST], include_lcm_note=False)
        assert [row for row in prompt if row.get("role") == "tool"] == [first, second]
        assert engine._store.get_session_messages("S") == stored
    finally:
        engine.shutdown()


def test_host_return_restoration_cancels_omission(tmp_path, monkeypatch):
    engine = make_engine(tmp_path, window=16_000, conversation_id="conv", temporal_rollups_enabled=False)
    try:
        source = {"role": "user", "content": "Escaped request.", "timestamp": 10.0}
        rewritten = {**source, "content": "Host-restored request."}
        tail = [source, LATEST]
        _, stored = record_escape(engine, tail, source)

        def assemble(*_args, **_kwargs):
            result = engine._assemble_context(SYSTEM, tail, include_lcm_note=False)
            engine._ingest_cursor = len(result)
            return result

        monkeypatch.setattr(engine, "_compress_impl", assemble)
        result = engine.compress([SYSTEM, rewritten, LATEST])
        assert rewritten in result and source not in result and SUMMARY in _text(result)
        assert engine._store.get_session_messages("S") == stored
    finally:
        engine.shutdown()


def test_witnesses_are_rechecked_on_kept_reply_reentry(tmp_path, monkeypatch):
    engine = make_engine(tmp_path, window=16_000, conversation_id="conv", temporal_rollups_enabled=False)
    try:
        source = {"role": "user", "content": "Escaped request.", "timestamp": 10.0}
        tail = [source, LATEST]
        _, stored = record_escape(engine, tail, source)

        def select(_tail, _anchor, _selection, kept, room, rejected):
            if rejected:
                return [LATEST], room, None
            return kept, room, {"objective": False, "step": 1, "rejected": (), "tokens": 0}

        monkeypatch.setattr(engine, "_keep_newest_reply", select)
        monkeypatch.setattr(engine, "_kept_reply_rejection", lambda *_args: "synthetic rejection")
        result = engine._assemble_context(SYSTEM, tail, assembly_cap_override=2000, include_lcm_note=False)
        assert source not in result and SUMMARY in _text(result)
        assert engine._store.get_session_messages("S") == stored
    finally:
        engine.shutdown()


def test_fold_lineage_recovery_preserves_raw_witness(tmp_path, monkeypatch):
    engine = make_engine(tmp_path, window=16_000, conversation_id="conv", temporal_rollups_enabled=False)
    try:
        anchor = {"role": "user", "content": "Retained leading request.", "timestamp": 8.0}
        hidden = {"role": "assistant", "content": "Hidden notes.", "timestamp": 10.0}
        first = {"role": "assistant", "content": "The original tail reply.", "timestamp": 12.0}
        _, stored = record_escape(engine, [anchor, hidden, first, LATEST], LATEST)
        _leaf(engine, "The hidden prerequisite.", [stored[1]["store_id"]])
        attempts = []
        monkeypatch.setattr(engine, "_write_folded_tail_lineage", lambda row, sid: attempts.append((row, sid)) or False)
        result = engine._assemble_context(SYSTEM, [first, LATEST], retained_user_message=anchor,
                                          include_lcm_note=False)
        assert [sid for _, sid in attempts] == [stored[2]["store_id"]]
        assert first in result and result.count(LATEST) == 1
        assert engine._store.get_session_messages("S") == stored
    finally:
        engine.shutdown()
