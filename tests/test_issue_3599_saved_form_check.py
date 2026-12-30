"""#3599: the turn can recognize saved structured results from bounded reads."""

import copy
import json

import pytest

from hermes_lcm import engine as engine_module
from hermes_lcm import leaf_prep
from hermes_lcm import tools as lcm_tools
from hermes_lcm.engine import _serialize_leaf_input, restore_saved_media
from hermes_lcm.externalize import (
    _build_externalized_placeholder,
    extract_externalized_ref,
    get_large_output_storage_dir,
    load_externalized_payload,
    maybe_externalize_tool_output,
)
from hermes_lcm.ingest_protection import protect_message_for_ingest
from hermes_lcm.message_content import decode_canonical_content, normalize_content_value
from tests.test_issue_3516_previews_in_the_turn import _earlier, _group, _record_reads, make_engine  # noqa: F401


def _saved(engine, index, value, **metadata):
    return maybe_externalize_tool_output(
        normalize_content_value(value), config=engine._config, hermes_home=engine._hermes_home,
        tool_call_id=f"c{index}", session_id="S", tool_name="read", force=True,
        structured=isinstance(value, (list, dict)), **metadata,
    )["placeholder"]


SENTENCE = "please remember my flight is on Tuesday"


def _case(engine, case, sentence=""):
    writer_values = {
        "text": "ordinary saved text", "flag-line-in-text": '\n  "structured": true\n',
        "line-separator": "ordinary\u2028text", "paragraph-separator": "ordinary\u2029text",
        "next-line": "ordinary\u0085text", "backslash": "ends with a backslash\\",
        "list": ["list element"], "object": {"key": "object value"},
    }
    if case in writer_values:
        return _saved(engine, 0, writer_values[case])

    config, home = engine._config, engine._hermes_home
    if case == "surrogate-key":
        value = f"{sentence} " * bool(sentence) + "x" * 6500
        message = {"role": "tool", "tool_call_id": "c0", "content": {"\ud800": value, "\ufeff": "y"}}
        placeholder = protect_message_for_ingest(message, config, home, "S")["content"]
        payload = load_externalized_payload(extract_externalized_ref(placeholder), config=config, hermes_home=home)
        assert payload["structured"] is True
        assert decode_canonical_content(payload["content"]) is None
        return placeholder

    directory = get_large_output_storage_dir(config, home, create=True)
    ref = "../case.json" if case == "invalid-ref" else "case.json"
    payload = {"kind": "tool_result", "tool_call_id": "c0", "session_id": "S",
               "content": '["element"]', "structured": True}
    if case == "long-markers":
        payload["persisted_output_markers"] = [{"source_path": "p" * 4300, "expected_chars": 11}]
    if case in {"no-flag", "nested-writer-indent", "nested-two-spaces"}:
        del payload["structured"]
    if case.startswith("nested-"):
        payload["metadata"] = {"structured": True}
    if case == "noncanonical":
        payload["content"] = f'[ "{sentence or "element"}" ]'
    if case == "empty":
        payload["content"] = ""
    if case == "broken-before-tail":
        payload["content"] = "BREAK" + "x" * 6000
    if case == "wrong-session":
        payload["session_id"] = "elsewhere"
    if case == "wrong-call":
        payload["tool_call_id"] = "elsewhere"
    if case == "wrong-kind":
        payload["kind"] = "raw_payload"
    raw = json.dumps(payload, indent=None if case == "compact" else 2)
    if case == "nested-two-spaces":
        raw = raw.replace('    "structured"', '  "structured"')
    if case == "crlf":
        raw = raw.replace("\n", "\r\n")
    if case == "duplicate-last-false":
        raw = raw.replace('"structured": true', '"structured": true,\n  "structured": false')
    if case == "duplicate-last-true":
        raw = raw.replace('"structured": true', '"structured": false,\n  "structured": true')
    if case == "broken-before-tail":
        # An invalid escape at the start of one long content line, before the last 4,096 bytes.
        raw = raw.replace("BREAK", "\\q")
        with pytest.raises(json.JSONDecodeError):
            json.loads(raw)
        line = next(line for line in raw.split("\n") if "\\q" in line)
        assert line.startswith('  "content": "\\q') and len(line) > 4096
        assert len(raw[:raw.index("\\q")].encode("utf-8")) < len(raw.encode("utf-8")) - 4096
    if case != "missing":
        (directory / ref).write_bytes(raw.encode("utf-8"))
    return _build_externalized_placeholder({"ref": ref, "tool_call_id": "c0"})


CASES = [
    ("text", True, False, 1),
    ("flag-line-in-text", True, False, 1),
    ("line-separator", True, False, 1),
    ("paragraph-separator", True, False, 1),
    ("next-line", True, False, 1),
    ("backslash", True, False, 1),
    ("list", False, False, 0),
    ("object", False, False, 0),
    ("long-markers", False, False, 1),
    ("no-flag", True, False, 1),
    ("compact", False, False, 1),
    ("crlf", False, False, 0),
    ("nested-writer-indent", True, False, 1),
    ("nested-two-spaces", True, False, 1),
    ("duplicate-last-false", True, False, 1),
    ("duplicate-last-true", False, False, 0),
    ("noncanonical", False, False, 0),
    ("surrogate-key", False, False, 0),
    ("empty", False, False, 0),
    ("broken-before-tail", False, False, 0),
    ("wrong-session", False, True, 0),
    ("wrong-call", False, True, 0),
    ("wrong-kind", False, True, 0),
    ("missing", False, True, 1),
    ("invalid-ref", False, True, 1),
]


@pytest.mark.parametrize(("case", "preview", "unavailable", "full_reads"), CASES, ids=[row[0] for row in CASES])
def test_saved_form_case(make_engine, monkeypatch, caplog, case, preview, unavailable, full_reads):  # noqa: F811
    engine = make_engine(large_output_externalization_threshold_chars=100)
    placeholder = _case(engine, case)
    calls = _record_reads(monkeypatch)
    rows = [_earlier(6400), *_group(0, placeholder)]

    with caplog.at_level("DEBUG", logger=engine_module.__name__):
        text, clipped = engine._serialize_messages_with_clip(rows)

    assert not clipped
    assert placeholder in text
    assert ("\n[preview: " in text) is preview
    counts = [message for message in caplog.messages if message.startswith("Saved tool previews unavailable")]
    assert counts == (["Saved tool previews unavailable for 1 rows"] if unavailable else [])
    assert len(calls) == full_reads


@pytest.mark.parametrize("mixed", [False, True], ids=["all-lists", "mixed"])
def test_piece_full_reads(make_engine, monkeypatch, mixed):  # noqa: F811
    engine = make_engine()
    rows = [_earlier(6400)]
    expected_reads = []
    for index in range(40):
        is_text = mixed and index % 2 == 0
        description = f"result {index}"
        placeholder = _saved(engine, index, description if is_text else [description])
        rows.extend(_group(index, placeholder))
        if is_text:
            expected_reads.append(extract_externalized_ref(placeholder))
    calls = _record_reads(monkeypatch)

    text, clipped = engine._serialize_messages_with_clip(rows)

    assert not clipped
    assert text.count("\n[preview: ") == len(expected_reads)
    assert calls == list(reversed(expected_reads))


@pytest.mark.parametrize("case", ["noncanonical", "surrogate-key"])
def test_refused_content_is_kept(make_engine, case):  # noqa: F811
    """A result the turn shows without an excerpt stays whole in its file and readable by recall."""
    engine = make_engine(large_output_externalization_threshold_chars=100)
    placeholder = _case(engine, case, SENTENCE)
    ref = extract_externalized_ref(placeholder)
    path = get_large_output_storage_dir(engine._config, engine._hermes_home, create=False) / ref
    saved = load_externalized_payload(ref, config=engine._config, hermes_home=engine._hermes_home)
    assert SENTENCE in saved["content"]
    assert decode_canonical_content(saved["content"]) is None
    rows = [_earlier(6400), *_group(0, placeholder)]
    rows_before, file_before = copy.deepcopy(rows), path.read_bytes()

    text, clipped = engine._serialize_messages_with_clip(rows)

    # The turn shows no excerpt for this result.
    assert not clipped
    assert "\n[preview: " not in text
    assert SENTENCE not in text
    # (a) Building the input changes neither the file nor the rows.
    assert path.read_bytes() == file_before
    assert rows == rows_before
    # (b) The one-line placeholder, with its ref and recall hint, stays in the text.
    assert "\n" not in placeholder
    assert f"[TOOL RESULT c0]: {placeholder}" in text.split("\n")
    assert placeholder.endswith(f"ref={ref}]")
    assert f'lcm_expand(externalized_ref="{ref}")' in placeholder
    # (c) Recall returns the whole content, sentence included.
    engine._store.append("S", dict(role="tool", tool_call_id="c0", content=placeholder))
    expanded = json.loads(lcm_tools.lcm_expand({"externalized_ref": ref, "max_tokens": 100_000}, engine=engine))
    assert "error" not in expanded
    assert not expanded["content_truncated"]
    assert expanded["content"] == saved["content"]
    # (d) The background worker still shows the excerpt with the sentence.
    saved_tools = {}
    worker_rows = leaf_prep._summary_input(rows, engine._config, engine._hermes_home, "S")
    worker_rows = [restore_saved_media(row, config=engine._config, hermes_home=engine._hermes_home,
                                       session_id="S", saved_tool_payloads=saved_tools) for row in worker_rows]
    worker_text, _ = _serialize_leaf_input(
        worker_rows, config=engine._config, hermes_home=engine._hermes_home, session_id="S",
        externalize_write=False, saved_tool_payloads=saved_tools)
    assert "\n[preview: " in worker_text
    assert SENTENCE in worker_text
    assert path.read_bytes() == file_before
