"""#1409: saved tool output in the background leaf prompt."""
from __future__ import annotations

import json
import threading
from dataclasses import replace

import pytest

from hermes_lcm import engine as engine_module
from hermes_lcm import escalation, leaf_prep, message_content, prep_file, summary_input_clip, tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine, LeafPrepUnavailable, _serialize_leaf_input, restore_saved_media
from hermes_lcm.externalize import (
    build_transcript_gc_placeholder,
    extract_externalized_ref,
    get_large_output_storage_dir,
    load_externalized_payload,
    maybe_externalize_payload,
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
    _use_up_the_calls,
)

IMAGE_BYTES = "xY4z" * 4_000


def _picture(caption, data):
    return [{"type": "text", "text": caption},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}]


SMALL_PICTURE = _picture("", "xY4z" * 15)[1]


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
    saved_tools = {}
    if saved:
        rows = leaf_prep._summary_input(rows, engine._config, engine._hermes_home, "S")
        rows = [restore_saved_media(row, config=engine._config, hermes_home=engine._hermes_home,
                                    session_id="S", saved_tool_payloads=saved_tools) for row in rows]
    return _serialize_leaf_input(rows, config=engine._config, hermes_home=engine._hermes_home,
                                 session_id="S", externalize_write=not saved, budget_tokens=budget,
                                 saved_tool_payloads=saved_tools)


RESULTS = {
    "plain": _large(0),
    "lines": "".join(f"line {i:04d} result\n" for i in range(1_500)),
    "json": json.dumps({"result": _large(0)}, sort_keys=True),
    "small": "a small result",
}


@pytest.mark.parametrize("names", [[name] for name in RESULTS] + [list(RESULTS) * 3], ids=[*RESULTS, "mixed"])
def test_same_text_from_host_and_store(engine, names):
    host = [row for i, name in enumerate(names) for row in _group(i, RESULTS[name], user=f"Read {i}")]
    engine.ingest(host)
    turn = _serialize(engine, host)
    background = _serialize(engine, _stored(engine), saved=True)
    assert background == turn


ROLES = ("user", "assistant", "tool")


def _host(role, value):
    return _group(0, value) if role == "tool" else [{"role": role, "content": value}]


def _payload_files(engine):
    return get_large_output_storage_dir(engine._config, engine._hermes_home, create=False).glob("*.json")


def _form_value(form, large):
    body = " ".join(f"fixture-line-{i:04d} records a distinct observation." for i in range(2_100)) if (
        large and form in {"text", "parts"}
    ) else ""
    text = f"first words {body} last words"
    data = IMAGE_BYTES if large else "aW1h"
    picture = _picture(text, data)
    if form == "text":
        return text
    if form in {"pasted", "sorted"}:
        return json.dumps(picture, sort_keys=form == "sorted")
    if form == "picture":
        return picture
    if form == "file":
        return [picture[0], {"type": "file", "file": {"filename": "fixture.pdf",
                "file_data": "data:application/pdf;base64," + data}}]
    if form == "audio":
        return [picture[0], {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}]
    if form == "envelope":
        return {"_multimodal": True, "content": picture, "text_summary": text}
    return [{"type": "text", "text": text}, {"type": "text", "text": "more words"}]


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("form", ("text", "pasted", "sorted", "picture", "file", "audio", "parts", "envelope"))
@pytest.mark.parametrize("large", (False, True), ids=("inline", "saved"))
def test_content_form_same_as_turn_or_inline_json(engine, role, form, large):
    content = _form_value(form, large)
    host = _host(role, content)
    engine.ingest(host)
    rows = _stored(engine)
    assert bool(extract_externalized_ref(rows[-1]["content"])) == large
    if not large and isinstance(content, (dict, list)):
        inline = message_content.normalize_content_value(content)
        assert rows[-1]["content"] == inline
        assert _serialize(engine, rows, saved=True) == _serialize(engine, _host(role, inline))
        assert "first words" in inline and "last words" in inline
        assert inline in _serialize(engine, rows, saved=True)[0]
    elif large and role != "tool" and form == "sorted":
        with pytest.raises(LeafPrepUnavailable, match="media payload has unknown content form"):
            _serialize(engine, rows, saved=True, budget=200_000)
    else:
        assert _serialize(engine, rows, saved=True, budget=200_000) == _serialize(engine, host, budget=200_000)


@pytest.mark.parametrize("role", ROLES)
def test_legacy_picture_file_without_form(engine, role):
    pasted = _form_value("sorted", True)
    host = _host(role, pasted)
    engine.ingest(host)
    rows = _stored(engine)
    path, = _payload_files(engine)
    assert "structured" not in json.loads(path.read_bytes())
    if role == "tool":
        assert _serialize(engine, rows, saved=True) == _serialize(engine, host)
    else:
        with pytest.raises(LeafPrepUnavailable, match="media payload has unknown content form"):
            _serialize(engine, rows, saved=True)


def test_legacy_media_object_without_form_is_deferred(engine):
    engine.ingest(_host("user", _form_value("envelope", True)))
    path, = _payload_files(engine)
    payload = json.loads(path.read_bytes())
    assert payload.pop("structured") is True
    path.write_text(json.dumps(payload))
    with pytest.raises(LeafPrepUnavailable, match="media payload has unknown content form"):
        _serialize(engine, _stored(engine), saved=True)


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("list_first", (True, False), ids=("list_first", "text_first"))
def test_reusing_identical_json_keeps_one_file_and_the_text(engine, role, list_first):
    parts = _form_value("picture", True)
    pasted = message_content.normalize_content_value(parts)
    first, second = (parts, pasted) if list_first else (pasted, parts)
    host = _host(role, first)
    engine.ingest(host)
    before = _stored(engine)
    path, = _payload_files(engine)
    mtime = path.stat().st_mtime_ns
    assert json.loads(path.read_bytes()).get("structured") is (True if list_first else None)
    if role == "tool":
        next_turn = _group(0, second, user="Read it in the next turn")
    else:
        other_role = "assistant" if role == "user" else "user"
        next_turn = [{"role": other_role, "content": "Read it in the next turn"}, *_host(role, second)]
    engine.ingest(host + next_turn)
    after = _stored(engine)
    assert len(after) == len(before) + len(next_turn) and after[:len(before)] == before
    assert after[-1]["content"] == before[-1]["content"]
    engine.ingest(host + next_turn)
    assert list(_payload_files(engine)) == [path]
    assert _stored(engine) == after
    assert "structured" not in json.loads(path.read_bytes())
    if not list_first:
        assert path.stat().st_mtime_ns == mtime
    assert json.loads(path.read_bytes())["content"] == pasted
    pasted_turn = [*next_turn[:-1], {**next_turn[-1], "content": pasted}]
    if role == "tool":
        assert _serialize(engine, before, saved=True) == _serialize(engine, _host(role, pasted))
        assert _serialize(engine, after[-len(host):], saved=True) == _serialize(engine, pasted_turn[-len(host):])
    else:
        for rows in (before, after[-len(host):]):
            with pytest.raises(LeafPrepUnavailable, match="media payload has unknown content form"):
                _serialize(engine, rows, saved=True)


def test_restart_replays_same_list_and_keeps_note(engine):
    config = engine._config
    config.large_output_active_replay_stubbing_enabled = True
    host = _group(0, _form_value("parts", True))
    stub = engine._maybe_stub_active_tool_result(host[-1], is_recovery_tool_result=False, tool_name="read")
    assert stub is not None
    path, = _payload_files(engine)
    saved = path.read_bytes()
    assert json.loads(saved)["structured"] is True
    engine.ingest(host)
    before = _stored(engine)
    assert extract_externalized_ref(before[-1]["content"]) == path.name
    engine.shutdown()

    restarted = LCMEngine(config=config, hermes_home=engine._hermes_home)
    try:
        restarted.on_session_start("S", platform="telegram", context_length=60_000, conversation_id="conv")
        restarted.ingest(host)
        assert _stored(restarted) == before
        assert restarted._maybe_stub_active_tool_result(
            host[-1], is_recovery_tool_result=False, tool_name="read",
        ) == stub
        _serialize(restarted, host)
        # The serializer has no authoritative form when it is handed normalized text.
        _serialize(restarted, _group(0, message_content.normalize_content_value(host[-1]["content"])))
        assert list(_payload_files(restarted)) == [path]
        assert path.read_bytes() == saved
    finally:
        restarted.shutdown()


def test_dry_run_does_not_create_file_or_remove_form_note(engine):
    raw = _form_value("sorted", True)
    kwargs = dict(config=engine._config, hermes_home=engine._hermes_home, session_id="S", tool_call_id="c0")
    maybe_externalize_tool_output(raw, write=False, create_storage=False, **kwargs)
    assert not list(_payload_files(engine))
    engine.ingest(_group(0, _form_value("picture", True)))
    path, = _payload_files(engine)
    before = path.read_bytes(), path.stat().st_mtime_ns
    assert json.loads(before[0])["structured"] is True
    preview = maybe_externalize_tool_output(raw, structured=False, write=False, create_storage=False, **kwargs)
    assert preview["path"] == path
    assert list(_payload_files(engine)) == [path]
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before


def test_saved_form_field_and_legacy_loader(engine):
    parts = _form_value("picture", True)
    engine.ingest(_group(0, parts) + _group(1, _form_value("pasted", True), user="Read pasted JSON"))
    paths = {path.name: path for path in _payload_files(engine)}
    refs = [extract_externalized_ref(row["content"]) for row in _stored(engine) if row["role"] == "tool"]
    marked, literal = (json.loads(paths[ref].read_bytes()) for ref in refs)
    assert set(literal) == {"kind", "tool_call_id", "role", "session_id", "content", "content_chars",
                            "content_bytes", "created_at", "tool_name"}
    assert set(marked) == set(literal) | {"structured"} and marked["structured"] is True
    loaded = load_externalized_payload(refs[0], config=engine._config, hermes_home=engine._hermes_home)
    assert loaded["content"] == message_content.normalize_content_value(parts)
    assert loaded["structured"] is True


@pytest.mark.parametrize("lookup", ("reference", "matching-content"))
def test_expand_keeps_saved_form_internal(engine, monkeypatch, lookup):
    parts = _form_value("picture" if lookup == "reference" else "parts", True)
    engine.ingest(_group(0, parts))
    row = _stored(engine)[-1]
    ref = extract_externalized_ref(row["content"])
    if lookup == "reference":
        store_id = row["store_id"]
        response = json.loads(engine.handle_tool_call("lcm_expand", {"store_id": store_id}))
        assert response["externalized"]["ref"] == ref
        assert "structured" not in response["externalized"]
    else:
        inline = message_content.normalize_content_value(parts)
        with monkeypatch.context() as settings:
            settings.setattr(engine._store._ingest_protection_config, "large_output_externalization_enabled", False)
            store_id = engine._store.append("S", {"role": "tool", "tool_call_id": "c0", "content": inline})
        assert _stored(engine)[-1]["content"] == inline
    node_id = engine._dag.add_node(SummaryNode(
        session_id="S", depth=0, summary="Fixture screenshot", token_count=4,
        source_token_count=1_500, source_ids=[store_id], source_type="messages", created_at=0,
    ))
    response = json.loads(engine.handle_tool_call("lcm_expand", {"node_id": node_id}))
    externalized = response["expanded"][0]["externalized"]
    assert externalized["ref"] == ref
    assert "structured" not in externalized


@pytest.mark.parametrize("role", ("user", "tool"))
def test_undecodable_saved_form_falls_back_to_text(engine, role):
    raw = "first words and last words"
    payload = maybe_externalize_payload(
        raw, kind="tool_result" if role == "tool" else "media_payload",
        role=role, session_id="S", tool_call_id="c0" if role == "tool" else "",
        config=engine._config, hermes_home=engine._hermes_home, structured=True, force=True,
    )
    engine.ingest(_host(role, payload["placeholder"]))
    serialized, _ = _serialize(engine, _stored(engine), saved=True)
    if role == "tool":
        assert serialized.endswith(payload["placeholder"] + externalized_preview(raw))
    else:
        assert serialized == f"[USER]: {raw}"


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


@pytest.mark.parametrize("mismatch", ["session", "role", "tool_call"])
def test_noted_payload_requires_matching_owner(engine, mismatch):
    picture = _form_value("picture", True)
    owner_role = "tool" if mismatch == "tool_call" else ("assistant" if mismatch == "role" else "user")
    owner_session = "foreign" if mismatch == "session" else "S"
    payload = maybe_externalize_payload(
        message_content.normalize_content_value(picture),
        kind="tool_result" if owner_role == "tool" else "media_payload",
        role=owner_role, session_id=owner_session, tool_call_id="other" if owner_role == "tool" else "",
        config=engine._config, hermes_home=engine._hermes_home, structured=True,
    )
    assert load_externalized_payload(
        extract_externalized_ref(payload["placeholder"]), config=engine._config, hermes_home=engine._hermes_home,
    )["structured"] is True
    host = _host("tool" if owner_role == "tool" else "user", payload["placeholder"])
    engine.ingest(host)
    turn = _serialize(engine, host)
    assert payload["placeholder"] in turn[0]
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


def _damage(path, damage):
    if damage == "absent":
        path.replace(path.with_suffix(".absent"))
    elif damage == "unreadable":
        path.write_bytes(b"\xff")
    else:
        saved = json.loads(path.read_text(encoding="utf-8"))
        del saved["content"]
        path.write_text(json.dumps(saved), encoding="utf-8")


DAMAGES = ["absent", "unreadable", "no_content"]


@pytest.mark.parametrize("damage", DAMAGES)
def test_missing_payload_refuses_serialization(engine, damage):
    payload = _payload(engine)
    host = _group(0, payload["placeholder"])
    engine.ingest(host)
    _damage(payload["path"], damage)
    with pytest.raises(LeafPrepUnavailable):
        _serialize(engine, _stored(engine), saved=True)


def _one_stored_chunk(engine, *, many_large):
    large = _large(0)
    host = []
    for i in range(340 if many_large else 120):
        group = _group(i, large if many_large or i % 5 == 0 else PAD, user=f"Read {i}")
        host.extend(group[1:] if many_large and i else group)
    engine.ingest(host)
    stored = _stored(engine)
    chunk, end, size = [], 0, 0
    for i, row in enumerate(stored):
        if row["role"] != "tool":
            continue
        group = stored[end:i + 1]
        size += tokens.count_messages_tokens(group)
        if size > 24_000:
            break
        chunk.extend(group)
        end = i + 1
    assert 23_000 <= tokens.count_messages_tokens(chunk) <= 24_000
    return chunk, externalized_preview(large)


def test_ordinary_chunk_keeps_every_whole_saved_preview(engine):
    rows, preview = _one_stored_chunk(engine, many_large=False)
    expected_ids = [row["tool_call_id"] for row in rows if row["role"] == "tool"
                    and int(row["tool_call_id"][1:]) % 5 == 0]
    assert len(expected_ids) > 1
    serialized, _ = _serialize(engine, rows, saved=True)
    preview_parts = [part for part in serialized.split("\n\n") if "\n[preview:" in part]
    assert [part.split("]: ", 1)[0] for part in preview_parts] == [f"[TOOL RESULT {i}" for i in expected_ids]
    assert all(part.endswith(preview) for part in preview_parts)


def test_many_large_results_cap_whole_previews_newest_first(engine, monkeypatch):
    engine._config.leaf_chunk_tokens = 24_000  # The fixture builds a 24k chunk with a 3k preview allowance.
    rows, preview = _one_stored_chunk(engine, many_large=True)
    tool_ids = [row["tool_call_id"] for row in rows if row["role"] == "tool"]
    # The worker fixture patches message sizing, while preview clipping keeps its own counter.
    count_preview_tokens = summary_input_clip.count_tokens
    count = 3_000 // count_preview_tokens(preview)
    assert 0 < count < len(tool_ids)
    serialized, clipped = _serialize(engine, rows, saved=True)
    assert not clipped  # a preview without room leaves its placeholder, which still names the file
    monkeypatch.setattr(engine_module, "externalized_preview", lambda _: "")
    without, _ = _serialize(engine, rows, saved=True)
    preview_parts = [part for part in serialized.split("\n\n") if "\n[preview:" in part]
    assert sum(count_preview_tokens(part[part.index("\n[preview:"):]) for part in preview_parts) <= 3_000
    assert serialized.replace(preview, "") == without
    assert [part.split("]: ", 1)[0] for part in preview_parts] == [f"[TOOL RESULT {i}" for i in tool_ids[-count:]]
    assert count_preview_tokens(serialized) <= count_preview_tokens(without) + 3_100


def test_long_message_clips_other_texts_the_same_with_saved_previews(engine, monkeypatch):
    monkeypatch.setattr(summary_input_clip, "count_tokens", len)
    large = _large(0)
    engine.ingest(_group(0, large, user="u" * 9_000) + _group(1, large))
    rows = _stored(engine)
    serialized, clipped = _serialize(engine, rows, saved=True, budget=8_000)
    monkeypatch.setattr(engine_module, "externalized_preview", lambda _: "")
    without, clipped_without = _serialize(engine, rows, saved=True, budget=8_000)
    assert clipped == clipped_without is True
    assert serialized == without + externalized_preview(large)


def test_clip_to_budget_keeps_whole_saved_previews_within_retry_eighth(monkeypatch):
    monkeypatch.setattr(summary_input_clip, "count_tokens", len)
    kinds = ["message", "arguments", "preview"]
    today = ["u" * 3_000, "a" * 300, "p" * 400]
    assert clip_to_budget(today, 3_300, kinds) == today[:2] + ["p" * 254 + CLIP_MARKER + "p" * 102]
    ordinary = ["u" * 7_000, "a" * 300, "p" * 400]
    short, older, newest = "s" * 100, "o" * 900, "n" * 900
    texts = [short, *ordinary, older, newest]
    mixed_kinds = ["saved_preview", *kinds, "saved_preview", "saved_preview"]
    assert clip_to_budget(texts, 15_200, mixed_kinds) == texts
    assert clip_to_budget(texts, 8_000, mixed_kinds) == [short, *ordinary, "", newest]
    assert clip_to_budget(texts, 7_999, mixed_kinds) == ["", *ordinary, "", newest]
    assert clip_to_budget(texts, 7_199, mixed_kinds) == [short, *clip_to_budget(ordinary, 7_199, kinds), "", ""]
    assert clip_to_budget(texts, 799, mixed_kinds) == ["", *clip_to_budget(ordinary, 799, kinds), "", ""]


@pytest.mark.parametrize(("value", "markers"), [
    ([{"path": "a.png", "type": "image"}, {"path": "notes.txt", "type": "text"},
      {"path": "src", "type": "directory"}], ("a.png", "notes.txt", "src")),
    ([{"title": "Hilltop", "url": "https://example.test/hill.png", "type": "image"},
      {"title": "Riverbank", "url": "https://example.test/river.png", "type": "image"}],
     ("Hilltop", "Riverbank", "hill.png", "river.png")),
    ([{"type": "image_url", "image_url": {"url": "https://example.test/fixture.png"}},
      {"path": "src", "type": "directory"}], ("fixture.png", "src")),
    ([{"title": "Hilltop", "source": "example.test", "url": "https://example.test/hill.png", "type": "image"}],
     ("Hilltop", "hill.png")),
    ([{"source": "https://example.test/hill.png", "type": "image"}], ("hill.png",)),
    ([{"title": "Hilltop", "type": "image_url", "image_url": {"url": "https://example.test/hill.png"}}],
     ("Hilltop", "hill.png")),
    ([{"title": "Hilltop", "type": "text", "text": "A view"}, SMALL_PICTURE], ("Hilltop", "A view")),
    (["Image index", {"data": "The path is closed after rain", "source": "https://example.test/hill", "type": "image"}],
     ("Image index", "The path is closed after rain", "example.test/hill")),
    ([{"data": {"title": "Hilltop"}, "type": "image"}], ("Hilltop",)),
    ([{"source": {"name": "Hilltop", "type": "base64"}, "type": "image"}], ("Hilltop",)),
    ([{"image_url": {"url": SMALL_PICTURE["image_url"]["url"], "alt": "Hilltop"}, "type": "image_url"}], ("Hilltop",)),
    ([{**SMALL_PICTURE, "detail": "Hilltop over the sea"}], ("Hilltop over the sea",)),
    ([{"image_url": {"url": SMALL_PICTURE["image_url"]["url"], "detail": "Hilltop"}, "type": "image_url"}], ("Hilltop",)),
    ([{"type": "text", "text": "A view", "content": "Hilltop"}, SMALL_PICTURE], ("A view", "Hilltop")),
    ([{"type": "text", "text": "A view", "annotations": ["Hilltop"]}, SMALL_PICTURE], ("A view", "Hilltop")),
    ([{"type": "text", "text": {"title": "Hilltop"}}, SMALL_PICTURE], ("Hilltop",)),
    ([{"image_url": {"url": "https://example.test/hill.png"}, "type": "image_url"}], ("hill.png",)),
    ({"_multimodal": True, "content": [SMALL_PICTURE], "note": "Hilltop", "text_summary": "A view"}, ("Hilltop", "A view")),
], ids=["listing", "image_search", "image_with_directory", "search_with_source", "source_address", "titled_picture",
        "titled_text", "words_as_data", "data_object", "source_name", "alt_text", "words_as_detail", "word_as_detail",
        "text_and_content", "annotations", "text_object", "linked_picture", "envelope_with_note"])
@pytest.mark.parametrize("large", [False, True], ids=["small", "large"])
def test_tool_json_stays_literal_text(engine, value, markers, large):
    if large and isinstance(value, dict):
        value = {**value, "text_summary": value["text_summary"] * 3_000}
    elif large:
        value = value * 400
    _check_literal(engine, value, markers[:1 if large else None], large)


def _check_literal(engine, value, markers, large):
    host = _group(0, json.dumps(value, ensure_ascii=False, sort_keys=True))
    engine.ingest(host)
    rows = _stored(engine)
    assert bool(extract_externalized_ref(rows[-1]["content"])) == large
    turn, _ = _serialize(engine, host)
    background, _ = _serialize(engine, rows, saved=True)
    assert background == turn
    assert all(marker in background for marker in markers)


def _at(address):
    return [A_VIEW, {"type": "image_url", "image_url": {"url": address}}]


def _envelope(*parts, summary="A view", mark=True):
    return {"_multimodal": mark, "content": [A_VIEW, *parts], "text_summary": summary}


A_VIEW = {"type": "text", "text": "A view"}
STAND_IN = ("[Externalized LCM ingest payload: kind=ingest_payload; field=content-1-.image_url.url; chars=6022; bytes=6022; "
            "ref=20261212_214003_ingest_payload_content-1-.image_url.url_abc5bd07309b_18f09f7b53247d50.json]")
# A tool's JSON about pictures is text: nothing in it is read as a picture, so every word stays.
PICTURE_LOOKALIKES = {
    "letters_as_data": ([A_VIEW, {"type": "image", "mimeType": "image/png", "data": "RestartTheBackupAfterTheThirdBell"}],
                        "RestartTheBackupAfterTheThirdBell"),
    "sentence_as_data": ([A_VIEW, {"type": "image", "mimeType": "image/png", "data": "The path is closed"}], "The path is closed"),
    "data_form": ([A_VIEW, {"type": "image", "mimeType": "image/png", "data": "xY4z" * 15}], "mimeType"),
    "source_form": ([A_VIEW, {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "xY4z" * 15}}],
                    "media_type"),
    "input_image_form": ([A_VIEW, {"type": "input_image", "image_url": SMALL_PICTURE["image_url"]["url"]}], "input_image"),
    "other_type_name": ([A_VIEW, {**SMALL_PICTURE, "type": "image_url_of_the_closed_path"}], "image_url_of_the_closed_path"),
    "media_type": (_at("data:image/the-path-is-closed;base64,xY4zxY4z"), "the-path-is-closed"),
    "stand_in_size": (_at(STAND_IN.replace("chars=6022", "The path is closed")), "The path is closed"),
    "stand_in_place": (_at(STAND_IN.replace("-1-", "-the-path-is-closed-")), "the-path-is-closed"),
    "stand_in_file": (_at(STAND_IN.replace("abc5bd07309b", "the-path-is-closed")), "the-path-is-closed"),
    "envelope_mark": (_envelope(SMALL_PICTURE, mark="The path is closed"), "The path is closed"),
    "envelope_summary": (_envelope(SMALL_PICTURE, summary="The path is closed"), "The path is closed"),
    "envelope_note": ({**_envelope(SMALL_PICTURE), "note": "The path is closed"}, "The path is closed"),
    "envelope_titled_part": (_envelope({**SMALL_PICTURE, "title": "The path is closed"}), "The path is closed"),
    "envelope_data": (_envelope({"type": "image", "data": 'Barrage fermé\n"Rive nord"'}), "Barrage fermé"),
}


@pytest.mark.parametrize("name", PICTURE_LOOKALIKES)
@pytest.mark.parametrize("large", [False, True], ids=["small", "large"])
def test_words_in_the_place_of_a_picture_stay(engine, name, large):
    value, words = PICTURE_LOOKALIKES[name]
    if large and isinstance(value, dict):
        value = {**value, "content": [A_VIEW, *value["content"][1:], *[SMALL_PICTURE] * 400]}
    elif large:
        value = value * 400
    _check_literal(engine, value, () if large else (words,), large)  # a large result shows its start and end


def test_json_that_cannot_be_encoded_again_stays_text(monkeypatch):
    def too_deep(_value):
        raise RecursionError

    text = json.dumps([SMALL_PICTURE], sort_keys=True)
    assert message_content.decode_canonical_content(text) == [SMALL_PICTURE]
    monkeypatch.setattr(message_content, "normalize_content_value", too_deep)
    assert message_content.decode_canonical_content(text) is None


@pytest.mark.parametrize(("role", "form"), [
    (role, form) for role in ("tool", "user", "assistant")
    for form in ("image_url", "detail", "upper_case", "plain_string", "envelope") if role == "tool" or form != "envelope"
])
@pytest.mark.parametrize("size", [60, 6_000, 16_000], ids=["inline", "middle", "large"])
@pytest.mark.parametrize("saving", [True, False], ids=["saving_on", "saving_off"])
def test_every_stored_picture_keeps_its_caption(engine, monkeypatch, role, form, size, saving):
    """The store keeps a host's picture and a tool's text about pictures as the same JSON, so it is not read as a
    picture. The input then holds that JSON: the caption is there, the bytes are not."""
    monkeypatch.setattr(engine._config, "large_output_externalization_enabled", saving)
    caption = "A caption for this picture"
    url = {"url": f"data:image/{'PNG' if form == 'upper_case' else 'png'};base64," + "xY4z" * (size // 4)}
    if form == "detail":
        url["detail"] = "high"
    parts = [caption if form == "plain_string" else {"type": "text", "text": caption}, {"type": "image_url", "image_url": url}]
    content = {"_multimodal": True, "text_summary": caption, "content": parts} if form == "envelope" else parts
    host = _group(0, content) if role == "tool" else [{"role": role, "content": content}]
    engine.ingest(host)
    rows = _stored(engine)
    whole = saving and size == 16_000
    assert rows[-1]["content"].startswith("[Externalized ") == whole
    background, _ = _serialize(engine, rows, saved=True)
    assert caption in background and "xY4zxY4z" not in background
    if whole and role != "tool":
        assert background == _serialize(engine, host)[0]


# A tool's text in exactly the form of a host's list or envelope.
PICTURE_STRINGS = {
    "list": ([A_VIEW, SMALL_PICTURE], ["A view"]),
    "middle_picture": (_picture("A view", "xY4z" * 1_500), ["A view"]),
    "letters_in_address": (_at("data:image/png;base64,RestartTheBackupAfterTheThirdBell"),
                           ["A view", "RestartTheBackupAfterTheThirdBell"]),
    "whole_groups_in_address": (_at("data:image/png;base64,RestartTheBackupAfterTheThirdBel"),
                                ["A view", "RestartTheBackupAfterTheThirdBel"]),
    "envelope_second_text": (_envelope({"type": "text", "text": "Second words"}, SMALL_PICTURE), ["A view", "Second words"]),
    "envelope_plain_string": (_envelope("Third words", SMALL_PICTURE), ["A view", "Third words"]),
}


@pytest.mark.parametrize("name", PICTURE_STRINGS)
@pytest.mark.parametrize("large", [False, True], ids=["small", "large"])
def test_tool_text_in_picture_form_keeps_every_word_of_the_turn(engine, name, large):
    value, words = PICTURE_STRINGS[name]
    if large:
        value = {**value, "content": value["content"] + [SMALL_PICTURE] * 400} if isinstance(value, dict) else value * 400
    host = _group(0, message_content.normalize_content_value(value))
    engine.ingest(host)
    turn, _ = _serialize(engine, host)
    background, _ = _serialize(engine, _stored(engine), saved=True)
    assert [word for word in words if word in turn and word not in background] == []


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


def test_screenshot_tool_leaves_are_prepared_and_reused(worker_engine, monkeypatch):
    engine = worker_engine
    view, prompts = _worker_case(monkeypatch, {
        i: _picture(f"Screenshot caption {i}", IMAGE_BYTES) for i in range(32)
    })
    view = view[:1 + 3 * 32]
    for row in view:
        if row["role"] == "user":
            row["content"] = row["content"][:250]
    engine._config.leaf_chunk_tokens = 8_000
    engine.ingest(view)
    rows = _stored(engine)
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in _payload_files(engine)}
    assert len(before) == 32
    _turn_end(engine, view)
    prepared = leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))
    assert prepared
    assert [thread for thread, _ in prompts] == ["lcm-leaf-prep"] * len(prepared)
    assert "Screenshot caption 0" in prompts[0][1] and "xY4z" not in prompts[0][1]
    assert {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in _payload_files(engine)} == before
    engine.compress(view, current_tokens=tokens.count_messages_tokens(view))
    assert len(prompts) == len(prepared)
    published = [list(leaf.covered_store_ids) for leaf in prepared if leaf.covered_store_ids[-1] <= _frontier(engine)]
    assert published and _leaf_sources(engine) == published
    assert _stored(engine) == rows


def test_saved_tool_cache_keeps_only_the_preview(engine):
    large = _large(0)
    engine.ingest(_group(0, large))
    tool = _stored(engine)[-1]
    previews = {}
    restored = restore_saved_media(tool, config=engine._config, hermes_home=engine._hermes_home,
                                   session_id="S", saved_tool_payloads=previews)
    assert restored is tool
    assert previews == {id(tool): externalized_preview(large)}


def test_held_worker_counts_cached_media_without_opening_files(worker_engine, monkeypatch):
    engine = worker_engine
    view, prompts = _worker_case(monkeypatch, {
        i: _picture(f"Screenshot caption {i}", IMAGE_BYTES) for i in range(5)
    })
    view = view[:16]
    for row in view:
        if row["role"] == "user":
            row["content"] = row["content"][:120]
    engine._config.leaf_chunk_tokens = 20_000
    reads = _record_payload_reads(monkeypatch)
    _turn_end(engine, view, tokens_now=50_000)
    assert reads and not prompts
    reads.clear()
    engine._config.leaf_chunk_tokens = 4_000
    _use_up_the_calls(engine)
    _turn_end(engine, view, tokens_now=50_000)
    assert leaf_prep._LEAF_PREP.counters["held_by_spend_guard"] == 1
    assert not reads and not prompts


@pytest.mark.parametrize("lookahead", [False, True])
def test_worker_stops_at_missing_file_and_turn_finishes(worker_engine, monkeypatch, lookahead):
    engine = worker_engine
    index = 1 if lookahead else 3
    view, prompts = _worker_case(monkeypatch, {index: _large(index)})
    if lookahead:
        engine._config.leaf_chunk_tokens = tokens.count_messages_tokens(view[1:6]) + 1
    engine.ingest(view)
    row = next(row for row in _stored(engine) if row.get("tool_call_id") == f"c{index}")
    directory = get_large_output_storage_dir(engine._config, engine._hermes_home, create=False)
    path = directory / extract_externalized_ref(row["content"])
    path.replace(path.with_suffix(".absent"))
    _turn_end(engine, view)
    prepared = leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))
    assert prepared and all(row["store_id"] not in leaf.covered_store_ids for leaf in prepared)
    assert max(prepared[-1].covered_store_ids) < row["store_id"]
    assert [thread for thread, _ in prompts] == ["lcm-leaf-prep"] * len(prepared)
    engine.compress(view, current_tokens=tokens.count_messages_tokens(view))
    assert any(thread != "lcm-leaf-prep" and f"start-result-{index}" in prompt for thread, prompt in prompts)
    assert any(row["store_id"] in sources for sources in _leaf_sources(engine))


@pytest.mark.parametrize("role", ["user", "assistant"])
@pytest.mark.parametrize("form", ["legacy", "noted", "pasted", "list_then_pasted", "pasted_then_list"])
@pytest.mark.usefixtures("fixed_summary_time")
def test_worker_defers_unknown_media_to_turn(worker_engine, tmp_path, monkeypatch, role, form):
    engine = worker_engine
    view, prompts = _worker_case(monkeypatch, {})
    caption = "The lighthouse still signals after midnight"
    closing = "The keeper checks the lens each morning"
    picture = _picture(caption, IMAGE_BYTES)
    if form in {"legacy", "noted"}:
        picture[1] = {"type": "image", "source": {"type": "base64", "data": IMAGE_BYTES}}
    picture.append({"type": "text", "text": closing})
    pasted = message_content.normalize_content_value(picture)
    first = 13 if role == "user" else 14
    view[first]["content"] = pasted if form.startswith("pasted") else picture
    indices = [first]
    if "then" in form:
        indices.append(first + 3)
        view[indices[-1]]["content"] = pasted if form == "list_then_pasted" else picture
    engine.ingest(view)
    rows = _stored(engine)
    targets = {rows[i]["store_id"] for i in indices}
    assert all(rows[i]["content"].startswith("[Externalized payload: kind=media_payload;") for i in indices)
    path, = _payload_files(engine)
    payload = json.loads(path.read_bytes())
    if form == "legacy":
        assert payload.pop("structured") is True
        path.write_text(json.dumps(payload))
    assert payload.get("structured") is (True if form == "noted" else None)

    measured = []
    count = leaf_prep.count_message_tokens

    def measure(message):
        content = message.get("content")
        if isinstance(content, str) and IMAGE_BYTES in content:
            measured.append(content)
        return count(message)

    monkeypatch.setattr(leaf_prep, "count_message_tokens", measure)
    _turn_end(engine, view, tokens_now=50_000)
    prepared = leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))
    covered = {row_id for leaf in prepared for row_id in leaf.covered_store_ids}
    assert covered and not measured
    assert all(thread == "lcm-leaf-prep" and "xY4z" not in prompt for thread, prompt in prompts)
    if form == "noted":
        assert targets <= covered
        assert any(caption in prompt and closing in prompt for _, prompt in prompts)
    else:
        assert max(covered) < min(targets)

    engine.compress(view, current_tokens=50_000)
    sources = _leaf_sources(engine)
    assert targets <= {row_id for source in sources for row_id in source}
    if form != "noted":
        foreground = [prompt for thread, prompt in prompts if thread != "lcm-leaf-prep"]
        assert sum(prompt.count(caption) for prompt in foreground) == len(indices)
        assert sum(prompt.count(closing) for prompt in foreground) == len(indices)
        baseline = LCMEngine(
            config=replace(engine._config, database_path=str(tmp_path / "foreground.db"),
                           background_leaf_prep_enabled=False),
            hermes_home=str(tmp_path / "foreground"),
        )
        try:
            baseline_start = len(prompts)
            baseline.on_session_start("S", platform="telegram", context_length=60_000, conversation_id="conv")
            _turn_end(baseline, view, tokens_now=50_000)
            baseline.compress(view, current_tokens=50_000)
            baseline_sources = _leaf_sources(baseline)
            assert targets <= {row_id for source in baseline_sources for row_id in source}
            assert sources[:len(baseline_sources)] == baseline_sources
            baseline_prompts = [prompt for _, prompt in prompts[baseline_start:]]
            assert [prompt for prompt in foreground if caption in prompt] == [
                prompt for prompt in baseline_prompts if caption in prompt
            ]
        finally:
            baseline.shutdown()


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("role", ["user", "assistant"])
def test_worker_restores_a_large_raw_text_in_full(worker_engine, tmp_path, monkeypatch, role, restart):
    """A turn shows a user's large text as its placeholder until the engine restarts, then in full. Both are cut later."""
    engine = worker_engine
    view, _ = _worker_case(monkeypatch, {})
    raw = "".join(f"raw-line-{i:04d} records a distinct observation.\n" for i in range(2_300))
    assert len(raw) > 100_000
    view[1:1] = [{"role": "user", "content": "Review the long report." + PAD},
                 {"role": "assistant", "content": "The report has been reviewed."}]
    index = 1 if role == "user" else 2
    view[index]["content"] = raw
    engine._config.leaf_chunk_tokens = 8_000
    engine.ingest(view)
    placeholder = _stored(engine)[index]["content"]
    assert placeholder.startswith("[Externalized payload: kind=raw_payload;")
    inputs = {False: set(), True: set()}
    serialize = engine_module._serialize_leaf_input

    def capture(messages, **kwargs):
        for message in messages:
            content = message.get("content")
            if message["role"] == role and isinstance(content, str) and "raw-line-0000" in content:
                inputs[kwargs.get("externalize_write", True)].add(content)
        return serialize(messages, **kwargs)

    monkeypatch.setattr(engine_module, "_serialize_leaf_input", capture)
    _turn_end(engine, view, tokens_now=50_000)
    assert inputs[False] == {raw}
    if restart:
        engine.shutdown()
        engine = _engine(tmp_path, large_output_externalization_enabled=True)
        engine._config.leaf_chunk_tokens = 8_000
    engine._config.background_leaf_prep_enabled = False  # exercise the actual foreground serializer
    try:
        engine.compress(view, current_tokens=50_000)
        assert inputs[True] == ({placeholder} if role == "user" and not restart else {raw})
    finally:
        engine.shutdown()


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_large_json_text_without_a_picture_is_read_as_text(engine, role):
    raw = json.dumps([{"reading": i, "text": "ordinary words " * 8} for i in range(1_200)])
    payload = maybe_externalize_payload(raw, role=role, session_id="S",
                                        config=engine._config, hermes_home=engine._hermes_home)
    assert payload["placeholder"].startswith("[Externalized payload: kind=raw_payload;")
    assert _serialize(engine, _host(role, payload["placeholder"]), saved=True, budget=200_000) == _serialize(
        engine, _host(role, raw), budget=200_000)


def test_worker_previews_are_promoted_without_turn_call(worker_engine, monkeypatch):
    engine = worker_engine
    view, prompts = _worker_case(monkeypatch, {0: _large(0), 1: _large(1), 2: _picture("large landscape", IMAGE_BYTES)})
    engine.ingest(view)
    before = _stored(engine)
    reads = _record_payload_reads(monkeypatch)
    _turn_end(engine, view)
    assert len(reads) == len(set(reads)) == 3  # each saved file once per job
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


MEDIA_WORDS = [f"word{i}" for i in range(1_500)]
MEDIA_CAPTION = " ".join(MEDIA_WORDS)
MEDIA_TEXT = {"type": "text", "text": MEDIA_CAPTION}
MEDIA_URI = "data:image/png;base64," + IMAGE_BYTES
MEDIA_PICTURE = {"type": "image_url", "image_url": {"url": MEDIA_URI}}
MEDIA_SHAPES = {
    "picture_first": [MEDIA_PICTURE, MEDIA_TEXT],
    "text_first": [MEDIA_TEXT, MEDIA_PICTURE],
    "two_pictures": [{"type": "text", "text": " ".join(MEDIA_WORDS[:800])}, MEDIA_PICTURE,
                     {"type": "text", "text": " ".join(MEDIA_WORDS[800:])}, MEDIA_PICTURE],
    "image_source": [MEDIA_TEXT, {"type": "image", "source": {"type": "base64", "data": IMAGE_BYTES}}],
    "file": [{"type": "file", "file": {"filename": "fixture.pdf",
              "file_data": "data:application/pdf;base64," + IMAGE_BYTES}}, MEDIA_TEXT],
    "audio": [{"type": "input_audio", "input_audio": {"data": IMAGE_BYTES, "format": "wav"}}, MEDIA_TEXT],
    "inline_uri": f"Before ![shot]({MEDIA_URI}) after {MEDIA_CAPTION}",
}


@pytest.mark.parametrize("role", ["user", "assistant"])
@pytest.mark.parametrize("shape", MEDIA_SHAPES)
def test_large_media_matches_turn(engine, role, shape):
    host = [{"role": role, "content": MEDIA_SHAPES[shape]}]
    engine.ingest(host)
    rows = _stored(engine)
    assert rows[-1]["content"].startswith("[Externalized payload: kind=media_payload;")
    background = _serialize(engine, rows, saved=True)
    assert background == _serialize(engine, host)
    assert set(MEDIA_WORDS) <= set(background[0].split())
    assert "xY4z" not in background[0]


@pytest.mark.parametrize(("role", "session", "kind"), [
    ("assistant", "S", "media_payload"), ("user", "foreign", "media_payload"), ("user", "S", "raw_payload"),
], ids=["other_role", "other_session", "other_kind"])
def test_foreign_media_is_literal(engine, role, session, kind):
    payload = maybe_externalize_payload(MEDIA_SHAPES["inline_uri"], kind=kind, role=role,
                                        session_id=session, config=engine._config, hermes_home=engine._hermes_home)
    placeholder = payload["placeholder"].replace("kind=raw_payload;", "kind=media_payload;")
    engine.ingest([{"role": "user", "content": placeholder}])
    assert _serialize(engine, _stored(engine), saved=True) == (f"[USER]: {placeholder}", False)


def _remove_payload_file(engine, row):
    directory = get_large_output_storage_dir(engine._config, engine._hermes_home, create=False)
    path = directory / extract_externalized_ref(row["content"])
    path.replace(path.with_suffix(".absent"))
    return path


@pytest.mark.parametrize("damage", DAMAGES)
def test_missing_media_refuses_serialization(engine, damage):
    engine.ingest([{"role": "user", "content": MEDIA_SHAPES["text_first"]}])
    directory = get_large_output_storage_dir(engine._config, engine._hermes_home, create=False)
    _damage(directory / extract_externalized_ref(_stored(engine)[0]["content"]), damage)
    with pytest.raises(LeafPrepUnavailable):
        _serialize(engine, _stored(engine), saved=True)


def test_turn_media_placeholder_is_literal(engine):
    engine.ingest([{"role": "user", "content": MEDIA_SHAPES["text_first"]}])
    placeholder = _stored(engine)[0]["content"]
    assert _serialize(engine, [{"role": "user", "content": placeholder}]) == (f"[USER]: {placeholder}", False)


def test_raw_payload_stays_literal_even_without_file(engine):
    raw = "ordinary text " * 1_000
    payload = maybe_externalize_payload(raw, role="user", session_id="S",
                                        config=engine._config, hermes_home=engine._hermes_home)
    engine.ingest([{"role": "user", "content": payload["placeholder"]}])
    rows = _stored(engine)
    placeholder = rows[0]["content"]
    assert placeholder.startswith("[Externalized payload: kind=raw_payload;")
    assert _serialize(engine, rows, saved=True) == (f"[USER]: {raw}", False)
    _remove_payload_file(engine, rows[0])
    assert _serialize(engine, rows, saved=True) == (f"[USER]: {placeholder}", False)


def test_worker_stops_at_missing_first_media(worker_engine, monkeypatch):
    view, prompts = _worker_case(monkeypatch, {})
    view[1]["content"] = MEDIA_SHAPES["text_first"]
    worker_engine.ingest(view)
    _remove_payload_file(worker_engine, _stored(worker_engine)[1])
    _turn_end(worker_engine, view)
    assert not prompts
    assert not leaf_prep.ready_chain(worker_engine._store.db_path, "conv", _frontier(worker_engine))


def test_worker_media_is_promoted_without_turn_call(worker_engine, monkeypatch):
    engine = worker_engine
    view, prompts = _worker_case(monkeypatch, {})
    caption = " ".join(MEDIA_WORDS[:300])
    view[1]["content"] = _picture(caption, IMAGE_BYTES)
    engine.ingest(view)
    before = _stored(engine)
    assert before[1]["content"].startswith("[Externalized payload: kind=media_payload;")
    _turn_end(engine, view)
    assert any(thread == "lcm-leaf-prep" and caption in prompt and "xY4z" not in prompt
               for thread, prompt in prompts)
    prepared = leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))
    engine.compress(view, current_tokens=tokens.count_messages_tokens(view))
    assert all(thread == "lcm-leaf-prep" for thread, _ in prompts)
    published = [list(leaf.covered_store_ids) for leaf in prepared if leaf.covered_store_ids[-1] <= _frontier(engine)]
    assert published and before[1]["store_id"] in published[0] and _leaf_sources(engine) == published
    assert _stored(engine) == before


def _record_payload_reads(monkeypatch):
    reads = []
    load = engine_module.load_externalized_payload

    def record(ref, **kwargs):
        reads.append(ref)
        return load(ref, **kwargs)

    monkeypatch.setattr(engine_module, "load_externalized_payload", record)
    return reads


@pytest.mark.parametrize("role", ["user", "plain"])
def test_worker_chooses_chunks_on_restored_media(worker_engine, monkeypatch, role):
    engine = worker_engine
    budget = engine._config.leaf_chunk_tokens = 8_000
    view, prompts = _worker_case(monkeypatch, {})
    if role != "plain":
        rows = [msg for msg in view if msg["role"] == role]
        for i in range(0, len(rows), 4):
            rows[i]["content"] = _picture(f"picture-{i} {MEDIA_CAPTION} end-{i}", IMAGE_BYTES)
    reads = _record_payload_reads(monkeypatch)
    at_call = []
    summarize = escalation._invoke_summary_llm

    def record(*args, **kwargs):
        at_call.append(tuple(reads))
        return summarize(*args, **kwargs)

    monkeypatch.setattr(escalation, "_invoke_summary_llm", record)
    _turn_end(engine, view)
    prepared = leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))
    assert len(prepared) == len(prompts) >= 2
    stored = _stored(engine)
    assert len(stored) == len(view)
    host = {row["store_id"]: msg for row, msg in zip(stored, view)}
    if role == "plain":
        assert [leaf.covered_store_ids for leaf in prepared] == [tuple(range(i, i + 21)) for i in (2, 23, 44, 65)]
        return
    refs = {row["store_id"]: extract_externalized_ref(row["content"]) for row in stored}
    covered_refs = set()
    for leaf, (thread, prompt), loaded in zip(prepared, prompts, at_call):
        chunk = [host[id_] for id_ in leaf.covered_store_ids]
        assert thread == "lcm-leaf-prep"
        for msg in chunk:
            if isinstance(msg["content"], list):
                caption = msg["content"][0]["text"]
                words = set(caption.split())
                missing = words - set(prompt.split())
                assert not missing, f"{len(missing)} of {len(words)} caption words missing in {role} chunk"
                assert caption in prompt
        assert tokens.count_messages_tokens(chunk) <= budget
        covered_refs.update(refs[id_] for id_ in leaf.covered_store_ids if refs[id_])
        assert covered_refs <= set(loaded) and len(loaded) <= len(covered_refs) + 1
    assert len(reads) == len(set(reads))


def test_worker_restores_media_at_extended_unit_end(worker_engine, monkeypatch):
    engine = worker_engine
    budget = engine._config.leaf_chunk_tokens = 8_000
    view, prompts = _worker_case(monkeypatch, {})
    view[1:4] = [
        {"role": "user", "content": [MEDIA_PICTURE] * 5},
        {"role": "assistant", "content": _picture("First part of reply", IMAGE_BYTES)},
        {"role": "assistant", "content": _picture("Picture at the unit end", IMAGE_BYTES)},
    ]
    assert tokens.count_messages_tokens(view[1:2]) <= budget < tokens.count_messages_tokens(view[1:3])
    _turn_end(engine, view)
    first, *_ = leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))
    assert first.covered_store_ids == tuple(row["store_id"] for row in _stored(engine)[1:4])
    assert first.source_tokens == tokens.count_messages_tokens(view[1:4])
    assert "Picture at the unit end" in prompts[0][1]


def test_held_worker_reads_no_payload(worker_engine, monkeypatch):
    view, prompts = _worker_case(monkeypatch, {0: _picture("large landscape", IMAGE_BYTES)})
    view[1]["content"] = MEDIA_SHAPES["text_first"]
    reads = _record_payload_reads(monkeypatch)
    _use_up_the_calls(worker_engine)
    _turn_end(worker_engine, view[:4], tokens_now=50_000)  # no full chunk yet, so nothing is held
    assert leaf_prep._LEAF_PREP.counters["held_by_spend_guard"] == 0
    _turn_end(worker_engine, view, tokens_now=50_000)
    assert leaf_prep._LEAF_PREP.counters["held_by_spend_guard"] == 1
    assert not reads and not prompts


def test_worker_takes_a_chunk_that_is_exactly_full(worker_engine, monkeypatch):
    view, _ = _worker_case(monkeypatch, {})
    worker_engine._config.leaf_chunk_tokens = sum(tokens.count_message_tokens(row) for row in view[1:7])
    _turn_end(worker_engine, view, tokens_now=37_000)
    prepared = leaf_prep.ready_chain(worker_engine._store.db_path, "conv", _frontier(worker_engine))
    assert prepared and len(prepared[0].covered_store_ids) == 6


@pytest.mark.parametrize("role", ["tool", "user"])
def test_worker_reads_saved_files_once_for_sizing(worker_engine, monkeypatch, role):
    engine = worker_engine
    view, prompts = _worker_case(monkeypatch, {i: _large(i) for i in range(3)} if role == "tool" else {})
    if role == "user":
        for i in (1, 4, 7):
            view[i]["content"] = _picture(f"saved user picture {i}", IMAGE_BYTES)
    engine._config.leaf_chunk_tokens = 8_000
    reads = _record_payload_reads(monkeypatch)
    loads = []
    for turns in (2, 3, 4, 5):
        _turn_end(engine, view[:1 + 3 * turns], tokens_now=37_000)
        loads.append(len(reads) - sum(loads))
        assert not prompts
    assert loads == ([1, 1, 1, 0] if role == "tool" else [2, 1, 0, 0])
    warmed = reads[:]
    assert len(set(warmed)) == len(warmed)
    _turn_end(engine, view, tokens_now=37_000)
    assert reads == warmed + warmed
    assert prompts and ("start-result-0" if role == "tool" else "saved user picture 1") in prompts[0][1]


def test_worker_remembers_sizes_without_changing_chunks(worker_engine, monkeypatch):
    engine = worker_engine
    view, prompts = _worker_case(monkeypatch, {0: _large(0), 2: _picture(MEDIA_CAPTION, IMAGE_BYTES)})
    view[4]["content"] = _picture(f"User picture {MEDIA_CAPTION}", IMAGE_BYTES)
    engine._config.leaf_chunk_tokens = 20_000
    warm = leaf_prep._LEAF_PREP
    for turns in (3, 4, 5, 47):
        results = []
        for worker in (warm, leaf_prep._LeafPrep()):
            monkeypatch.setattr(leaf_prep, "_LEAF_PREP", worker)
            prep_file.clear(engine._store.db_path)  # the other worker's leaves
            _turn_end(engine, view[:1 + 3 * turns], tokens_now=37_000)
            prepared = leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))
            results.append(([leaf.covered_store_ids for leaf in prepared], prompts[:]))
            prompts.clear()
        assert results[0] == results[1]
        assert bool(prepared) == (turns == 47)


def test_worker_checks_warm_file_before_preparing(worker_engine, monkeypatch):
    engine = worker_engine
    view, prompts = _worker_case(monkeypatch, {0: _large(0)})
    engine._config.leaf_chunk_tokens = 8_000
    _turn_end(engine, view[:10], tokens_now=37_000)
    row = _stored(engine)[3]
    path = _remove_payload_file(engine, row)
    reads = _record_payload_reads(monkeypatch)
    engine._config.leaf_chunk_tokens = 2_000
    _turn_end(engine, view[:10], tokens_now=40_000)
    assert not prompts and not leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))
    engine._config.leaf_chunk_tokens = 8_000
    _turn_end(engine, view[:10], tokens_now=37_000)
    assert reads == [path.name, path.name]
    engine.ingest(view)
    engine.compress(view, current_tokens=tokens.count_messages_tokens(view))
    assert any(thread != "lcm-leaf-prep" and "start-result-0" in prompt for thread, prompt in prompts)
    assert any(row["store_id"] in sources for sources in _leaf_sources(engine))


def test_worker_opens_only_the_missing_file_again(worker_engine, monkeypatch):
    engine = worker_engine
    view, prompts = _worker_case(monkeypatch, {i: _large(i) for i in range(3)})
    engine._config.leaf_chunk_tokens = 8_000
    _turn_end(engine, view[:16], tokens_now=37_000)
    path = _remove_payload_file(engine, _stored(engine)[9])
    engine._config.leaf_chunk_tokens = 5_000
    reads = _record_payload_reads(monkeypatch)
    _turn_end(engine, view[:16], tokens_now=40_000)
    assert len(reads) == 3 and reads[-1] == path.name  # sized before the file went away
    for _ in range(2):
        reads.clear()
        _turn_end(engine, view[:16], tokens_now=40_000)
        assert reads == [path.name] and not prompts
    assert leaf_prep._LEAF_PREP._saved_sizes.keys() == leaf_prep._LEAF_PREP._preview_sizes.keys()


def test_worker_retries_a_failed_size_read(worker_engine, monkeypatch):
    engine = worker_engine
    view, prompts = _worker_case(monkeypatch, {0: _large(0)})
    engine._config.leaf_chunk_tokens = 8_000
    engine.ingest(view[:10])
    path = _remove_payload_file(engine, _stored(engine)[3])
    reads = _record_payload_reads(monkeypatch)
    _turn_end(engine, view[:10], tokens_now=37_000)
    assert reads == [path.name] and not prompts
    path.with_suffix(".absent").replace(path)
    _turn_end(engine, view[:10], tokens_now=37_000)
    assert reads == [path.name, path.name] and not prompts


def test_worker_resizes_when_image_price_changes(worker_engine, monkeypatch):
    engine = worker_engine
    view, prompts = _worker_case(monkeypatch, {})
    engine._config.leaf_chunk_tokens = 8_000
    view[1]["content"] = _picture("Repriced picture", IMAGE_BYTES)
    monkeypatch.setattr(tokens, "image_token_cost", lambda: 100)
    _turn_end(engine, view[:10], tokens_now=37_000)
    assert not prompts
    monkeypatch.setattr(tokens, "image_token_cost", lambda: 10_000)
    _turn_end(engine, view[:10], tokens_now=37_000)
    prepared = leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))
    assert prepared and prepared[0].source_tokens > 10_000 and "Repriced picture" in prompts[0][1]
