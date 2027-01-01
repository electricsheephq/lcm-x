"""A tool result that is itself kept in a file and quotes the mark of another file, as lcm_expand brings it back (#3191).

The stored row is only a mark, the file holds the text, and the mark quoted in it points to somebody else's file."""

import json

import pytest

from hermes_lcm import tokens
from tests.test_787_slice1_background_leaf_prep import PAD, _engine, _turn_end
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider

BIG = 6_000  # characters; both results are over it


def _call(name):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": name, "type": "function", "function": {"name": "lcm_expand", "arguments": "{\"node_id\": 3}"}}]}


def _result(name, text):
    return {"role": "tool", "content": text, "tool_call_id": name, "tool_name": "lcm_expand"}


def _mark(engine, name):
    return engine._store.connection.execute("SELECT content FROM messages WHERE tool_call_id = ? AND role = 'tool'", (name,)).fetchone()[0]


@pytest.fixture
def chat(tmp_path):
    """Two large tool results and then turns up to the trigger. The second one's text comes from ``text``, which gets the first
    one's mark."""
    engines = []

    def make(text, **settings):
        engine = _engine(tmp_path, large_output_externalization_enabled=True, large_output_externalization_threshold_chars=BIG,
                         large_output_externalization_path=str(tmp_path / "payloads"), dynamic_leaf_chunk_max=20_000, **settings)
        engines.append(engine)
        view = [{"role": "system", "content": "system prompt"}, {"role": "user", "content": f"[A] user turn{PAD}"},
                _call("first"), _result("first", "one line of the first. " * 400), {"role": "assistant", "content": f"done{PAD}"}]
        engine.ingest(view)
        view += [{"role": "user", "content": f"[B] user turn{PAD}"}, _call("second"), _result("second", text(_mark(engine, "first"))),
                 {"role": "assistant", "content": f"done again{PAD}"}]
        turn = 0
        while tokens.count_messages_tokens(view) <= engine.threshold_tokens:
            view += [{"role": "user", "content": f"[T{turn}] user turn{PAD}"}, {"role": "assistant", "content": f"reply to T{turn}{PAD}"}]
            turn += 1
        return engine, view
    yield make
    for engine in engines:
        engine.shutdown()


def _quoting(mark):
    return "a line of an old message. " * 300 + "\n" + mark + "\n" + "and what came behind it. " * 300


def _files(tmp_path):
    return {path: json.loads(path.read_text(encoding="utf-8")) for path in (tmp_path / "payloads").glob("*.json")}


def _file_of(tmp_path, name):
    return next((path, saved) for path, saved in _files(tmp_path).items() if saved.get("tool_call_id") == name)


def _compress(engine, view):
    return engine.compress(view, current_tokens=tokens.count_messages_tokens(view))


def test_it_is_used_like_any_other(chat, provider, _isolated, caplog):
    caplog.set_level("INFO")
    engine, view = chat(_quoting)
    _turn_end(engine, view)
    assert _mark(engine, "second").startswith("[Externalized tool output:") and "old message" not in _mark(engine, "second")
    _compress(engine, view)
    assert not any("refusal detail" in line for line in caplog.messages) and provider.on("MainThread") == 0
    assert _isolated.counters["promoted"] and not _isolated.counters["rejected_host_unit_split"]


def test_two_results_with_the_same_text_are_two_files(chat, provider, _isolated, tmp_path):
    engine, view = chat(_quoting)
    twin = [{"role": "user", "content": f"[C] user turn{PAD}"}, _call("third"), _result("third", view[7]["content"]),
            {"role": "assistant", "content": f"done a third time{PAD}"}]
    view[9:9] = twin
    _turn_end(engine, view)
    assert _file_of(tmp_path, "second")[0] != _file_of(tmp_path, "third")[0]
    _compress(engine, view)
    assert _isolated.counters["promoted"] and not _isolated.counters["rejected_host_unit_split"] and provider.on("MainThread") == 0


@pytest.mark.parametrize("change", ["one letter", "a word behind it", "another session", "another call", "another kind", "no file",
                                    "half a file"])
def test_anything_else_in_its_file_is_refused_as_before(chat, provider, _isolated, tmp_path, change):
    """And the person gets no error: the compaction reads the place itself."""
    engine, view = chat(_quoting)
    _turn_end(engine, view)
    shown = view[7]["content"]
    path, saved = _file_of(tmp_path, "second")
    if change == "one letter":
        saved["content"] = shown.replace("old message", "old massage", 1)
    elif change == "a word behind it":
        saved["content"] = shown + " more"
    elif change == "another session":
        saved["session_id"] = "T"
    elif change == "another call":
        saved["tool_call_id"] = "first"
    elif change == "another kind":
        saved["kind"] = "raw_payload"
    path.write_text(json.dumps(saved)[:200 if change == "half a file" else None], encoding="utf-8")
    if change == "no file":
        path.unlink()
    stored = engine._store.connection.execute("SELECT store_id FROM messages WHERE tool_call_id = 'second' AND role = 'tool'").fetchone()[0]
    assert not engine._marker_text_is_represented(view[7], stored, {stored})
    result = _compress(engine, view)
    assert result and tokens.count_messages_tokens(result) < tokens.count_messages_tokens(view)


@pytest.mark.parametrize("damaged", ["[]", "{\"content\": null}", "no JSON"])
def test_a_damaged_file_proves_nothing(chat, tmp_path, damaged):
    engine, view = chat(_quoting)
    _turn_end(engine, view)
    row = next(row for row in engine._store.get_session_messages("S", limit=1000) if row.get("tool_call_id") == "second" and row["role"] == "tool")
    assert engine._own_file_holds(row, view[7]["content"])
    _file_of(tmp_path, "second")[0].write_text(damaged, encoding="utf-8")
    assert not engine._own_file_holds(row, view[7]["content"])


def test_without_a_call_nothing_says_whose_file_it_is(chat, tmp_path):
    engine, view = chat(_quoting)
    _turn_end(engine, view)
    row = next(row for row in engine._store.get_session_messages("S", limit=1000) if row.get("tool_call_id") == "second" and row["role"] == "tool")
    path, saved = _file_of(tmp_path, "second")
    path.write_text(json.dumps({**saved, "tool_call_id": ""}), encoding="utf-8")
    assert not engine._own_file_holds({**row, "tool_call_id": ""}, view[7]["content"])


def test_what_lcm_expand_really_brings_back(tmp_path, provider, _isolated, caplog):
    """The whole path: a large result goes into a file and under a summary; lcm_expand opens that summary, and what it brings
    back is itself so large that it goes into a file; then a compaction comes."""
    caplog.set_level("INFO")
    engine = _engine(tmp_path, large_output_externalization_enabled=True, large_output_externalization_threshold_chars=BIG,
                     large_output_externalization_path=str(tmp_path / "payloads"), dynamic_leaf_chunk_max=20_000)

    def grow(view, name):
        turn = 0
        while tokens.count_messages_tokens(view) <= engine.threshold_tokens:
            view += [{"role": "user", "content": f"[{name}{turn}] user turn{PAD}"},
                     {"role": "assistant", "content": f"reply to {name}{turn}{PAD}"}]
            turn += 1
        return view

    try:
        view = grow([{"role": "system", "content": "system prompt"}, {"role": "user", "content": f"[A] user turn{PAD}"},
                     _call("first"), _result("first", "one line of the first. " * 400), {"role": "assistant", "content": f"done{PAD}"}], "T")
        _turn_end(engine, view)
        view = list(_compress(engine, view))
        node = min(engine._dag.get_session_nodes("S", limit=100), key=lambda node: node.node_id)
        text = engine.handle_tool_call("lcm_expand", {"node_id": node.node_id, "max_tokens": 20_000})
        assert len(text) > BIG and json.dumps(_mark(engine, "first"))[1:-1] in text  # the mark stands in it as JSON text
        view = grow([*view, {"role": "user", "content": f"[B] user turn{PAD}"}, _call("second"), _result("second", text),
                     {"role": "assistant", "content": f"done again{PAD}"}], "U")
        _turn_end(engine, view)
        assert _mark(engine, "second").startswith("[Externalized tool output:") and _file_of(tmp_path, "second")[1]["content"] == text
        row, = engine._store.connection.execute("SELECT store_id FROM messages WHERE tool_call_id = 'second' AND role = 'tool'").fetchone()
        provider.calls[:] = []
        for name in "CDEFGHIJKL":  # until the place is under a summary
            view = list(_compress(engine, view))
            if any(row in node.source_ids for node in engine._dag.get_session_nodes("S", limit=1000) if node.depth == 0):
                break
            _turn_end(engine, grow(view, name))
        else:
            pytest.fail("no compaction came as far as the brought-back text")
        assert not any("refusal detail" in line for line in caplog.messages) and provider.on("MainThread") == 0
        assert not any(message["content"] == text for message in view)
    finally:
        engine.shutdown()
