"""#1409: saved tool output in the background leaf prompt."""
from __future__ import annotations

import json
import threading

import pytest

from hermes_lcm import escalation, leaf_prep, summary_input_clip, tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine, LeafPrepUnavailable, _serialize_leaf_input
from hermes_lcm.externalize import (
    build_transcript_gc_placeholder,
    extract_externalized_ref,
    get_large_output_storage_dir,
    maybe_externalize_tool_output,
)
from hermes_lcm.summary_input_clip import CLIP_MARKER, clip_to_budget, externalized_preview
from tests.test_787_slice1_background_leaf_prep import (
    PAD,
    _engine,
    _frontier,
    _isolated,  # noqa: F401 (pytest fixture)
    _leaf_sources,
    _turn_end,
)

IMAGE_BYTES = "xY4z" * 4_000


def _picture(caption, data):
    return [{"type": "text", "text": caption},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}]


def _large(index):
    return f"start-result-{index} " + PAD * 10 + f" end-result-{index}"


def _group(index, content, user="Read the fixture"):
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c{index}", "type": "function", "function": {"name": "read", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": f"c{index}", "content": content},
    ]


@pytest.fixture
def engine(tmp_path):
    instance = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "store.db")),
                         hermes_home=str(tmp_path))
    instance.on_session_start("S", platform="telegram", context_length=60_000, conversation_id="conv")
    try:
        yield instance
    finally:
        instance.shutdown()


def _stored(engine):
    return engine._store.get_session_messages("S")


def _serialize(engine, rows, *, saved=False, budget=None):
    if saved:
        rows = leaf_prep._summary_input(rows, engine._config, engine._hermes_home, "S")
    return _serialize_leaf_input(rows, config=engine._config, hermes_home=engine._hermes_home,
                                 session_id="S", externalize_write=not saved, budget_tokens=budget)


RESULTS = {
    "plain": _large(0),
    "lines": "".join(f"line {i:04d} result\n" for i in range(1_500)),
    "json": json.dumps({"result": _large(0)}, sort_keys=True),
    "small": "a small result",
    "small_picture": _picture("small landscape", "xY4z" * 15),
    "large_picture": _picture("large landscape", IMAGE_BYTES),
}


@pytest.mark.parametrize("names", [[name] for name in RESULTS] + [list(RESULTS) + list(RESULTS)[:4]],
                         ids=[*RESULTS, "mixed_ten"])
def test_same_text_from_host_and_store(engine, names):
    host = [row for i, name in enumerate(names) for row in _group(i, RESULTS[name], user=f"Read {i}")]
    engine.ingest(host)
    turn = _serialize(engine, host)
    background = _serialize(engine, _stored(engine), saved=True)
    for serialized, _ in (turn, background):
        for caption in ("small landscape", "large landscape"):
            if caption.replace(" landscape", "_picture") in names:
                assert caption in serialized and "xY4z" not in serialized
    assert background == turn


def test_user_picture_keeps_caption(engine):
    rows = [{"role": "user", "content": _picture("user landscape", IMAGE_BYTES)}]
    engine.ingest(rows)
    for serialized, _ in (_serialize(engine, rows), _serialize(engine, _stored(engine), saved=True)):
        assert "user landscape" in serialized and "xY4z" not in serialized


def _payload(engine, call="c0", session="S"):
    return maybe_externalize_tool_output(_large(900), tool_call_id=call, session_id=session,
                                         config=engine._config, hermes_home=engine._hermes_home)


@pytest.mark.parametrize(("call", "session"), [("other", "S"), ("c0", "foreign")],
                         ids=["other_call", "other_session_same_call"])
def test_foreign_payload_is_literal(engine, call, session):
    placeholder = _payload(engine, call, session)["placeholder"]
    host = _group(0, placeholder)
    engine.ingest(host)
    turn = _serialize(engine, host)
    assert f"[TOOL RESULT c0]: {placeholder}" in turn[0] and "[preview:" not in turn[0]
    assert _serialize(engine, _stored(engine), saved=True) == turn


def test_two_calls_keep_both_previews(engine):
    host = _group(0, _large(10)) + _group(1, _large(10), user="Read again")
    engine.ingest(host)
    background = _serialize(engine, _stored(engine), saved=True)
    assert background[0].count("start-result-10") == background[0].count("end-result-10") == 2
    assert background == _serialize(engine, host)


def test_gc_placeholder_is_literal(engine):
    payload = _payload(engine)
    gc = build_transcript_gc_placeholder(payload["payload"])
    payload["path"].replace(payload["path"].with_suffix(".absent"))
    host = _group(0, gc)
    engine.ingest(host)
    assert _serialize(engine, _stored(engine), saved=True) == _serialize(engine, host)
    assert gc in _serialize(engine, host)[0]


def test_turn_placeholder_has_no_preview(engine):
    placeholder = _payload(engine)["placeholder"]
    serialized, clipped = _serialize(engine, _group(0, placeholder))
    assert serialized.endswith(f"[TOOL RESULT c0]: {placeholder}") and not clipped


@pytest.mark.parametrize("unreadable", [False, True], ids=["absent", "unreadable"])
def test_missing_payload_refuses_serialization(engine, unreadable):
    payload = _payload(engine)
    host = _group(0, payload["placeholder"])
    engine.ingest(host)
    if unreadable:
        payload["path"].write_bytes(b"\xff")
    else:
        payload["path"].replace(payload["path"].with_suffix(".absent"))
    with pytest.raises(LeafPrepUnavailable):
        _serialize(engine, _stored(engine), saved=True)


def test_full_leaf_budget_does_not_change_other_texts_or_clipped(engine, monkeypatch):
    monkeypatch.setattr(summary_input_clip, "count_tokens", len)
    engine.ingest(_group(0, _large(0), user="u" * 3_900))
    rows = _stored(engine)
    without = _serialize(engine, rows, saved=True, budget=3_902)
    partial = _serialize(engine, rows, saved=True, budget=4_300)
    roomy = _serialize(engine, rows, saved=True, budget=5_000)
    assert not any(result[1] for result in (without, partial, roomy))
    assert without[0] + externalized_preview(_large(0)) == roomy[0]
    assert partial[0].startswith(without[0]) and CLIP_MARKER in partial[0]


def test_saved_previews_get_only_the_remaining_room(monkeypatch):
    monkeypatch.setattr(summary_input_clip, "count_tokens", len)
    ordinary = ["u" * 3_000, "a" * 300, "p" * 400]
    kinds = ["message", "arguments", "preview"]
    previews = ["h" * 600 + "t" * 300, "i" * 600 + "j" * 300]
    all_texts, all_kinds = ordinary + previews, kinds + ["saved_preview"] * 2
    assert clip_to_budget(all_texts, 5_500, all_kinds) == all_texts
    assert clip_to_budget(ordinary, 3_300, kinds) == ordinary[:2] + ["p" * 254 + CLIP_MARKER + "p" * 102]
    assert clip_to_budget(all_texts, 3_300, all_kinds) == clip_to_budget(ordinary, 3_300, kinds) + ["", ""]
    assert clip_to_budget(all_texts, 4_000, all_kinds) == ordinary + ["", ""]
    kept = clip_to_budget(all_texts, 4_500, all_kinds)
    assert kept[:3] == ordinary
    assert kept[3:] == [preview[:259] + CLIP_MARKER + preview[-130:] for preview in previews]
    assert sum(map(len, kept[3:])) <= 800 * 1.02


def test_saved_preview_token_density_stays_in_budget(monkeypatch):
    monkeypatch.setattr(summary_input_clip, "count_tokens", lambda text: len(text) + text.count("漢") * 3)
    preview = "漢" * 240 + "x" * 540 + "漢" * 120
    kept, = clip_to_budget([preview], 900, ["saved_preview"])
    retained = kept.replace(CLIP_MARKER, "")
    assert len(retained) >= 200
    assert len(kept) + kept.count("漢") * 3 <= 918


@pytest.fixture
def worker_engine(tmp_path):
    instance = _engine(tmp_path, large_output_externalization_enabled=True)
    try:
        yield instance
    finally:
        instance.shutdown()


def _worker_case(monkeypatch, results):
    prompts = []

    def capture(prompt, *_args, **_kwargs):
        prompts.append((threading.current_thread().name, prompt))
        return "Earlier fixture results.\nExpand for details about: fixtures"

    monkeypatch.setattr(escalation, "_invoke_summary_llm", capture)
    rows = [{"role": "system", "content": "System prompt"}]
    for i in range(47):
        rows += _group(i, results.get(i, f"small result {i}"), user=f"fixture {i}{PAD * 2}")
    return rows, prompts


def test_worker_stops_at_missing_file_and_turn_finishes(worker_engine, monkeypatch):
    engine = worker_engine
    view, prompts = _worker_case(monkeypatch, {3: _large(3)})
    engine.ingest(view)
    row = next(row for row in _stored(engine) if row.get("tool_call_id") == "c3")
    directory = get_large_output_storage_dir(engine._config, engine._hermes_home, create=False)
    path = directory / extract_externalized_ref(row["content"])
    path.replace(path.with_suffix(".absent"))
    _turn_end(engine, view)
    prepared = leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))
    assert prepared and all(row["store_id"] not in leaf.covered_store_ids for leaf in prepared)
    assert max(prepared[-1].covered_store_ids) < row["store_id"]
    assert [thread for thread, _ in prompts] == ["lcm-leaf-prep"] * len(prepared)
    engine.compress(view, current_tokens=tokens.count_messages_tokens(view))
    assert any(thread != "lcm-leaf-prep" and "start-result-3" in prompt for thread, prompt in prompts)
    assert any(row["store_id"] in sources for sources in _leaf_sources(engine))


def test_worker_previews_are_promoted_without_turn_call(worker_engine, monkeypatch):
    engine = worker_engine
    view, prompts = _worker_case(monkeypatch, {0: _large(0), 1: _large(1), 2: RESULTS["large_picture"]})
    engine.ingest(view)
    before = _stored(engine)
    _turn_end(engine, view)
    prepared = leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))
    covered = {row_id for leaf in prepared for row_id in leaf.covered_store_ids}
    assert [row["tool_call_id"] for row in before if row["store_id"] in covered and row["role"] == "tool"][:3] == [
        "c0", "c1", "c2",
    ]
    text = "\n".join(prompt for thread, prompt in prompts if thread == "lcm-leaf-prep")
    for marker in ("start-result-0", "end-result-0", "start-result-1", "end-result-1", "large landscape"):
        assert marker in text
    assert "xY4z" not in text
    engine.compress(view, current_tokens=tokens.count_messages_tokens(view))
    assert all(thread == "lcm-leaf-prep" for thread, _ in prompts)
    published = [list(leaf.covered_store_ids) for leaf in prepared if leaf.covered_store_ids[-1] <= _frontier(engine)]
    assert published and _leaf_sources(engine) == published
    assert _stored(engine) == before
