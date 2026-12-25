"""#2890: a file written as line-wrapped base64, then /compress: the call and its result stay in the prompt or get a summary."""
import base64
import json

import pytest

from hermes_lcm import escalation
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

BLOB = base64.b64encode(bytes((i * 131 + 7) % 256 for i in range(3600))).decode("ascii")
PAD = " the quick brown fox jumps over"


def _wrapped(columns, end="\n"):
    return end.join(BLOB[i:i + columns] for i in range(0, len(BLOB), columns))


FILES = {
    "mime": _wrapped(76),
    "crlf": _wrapped(76, "\r\n"),
    "pem": f"-----BEGIN CERTIFICATE-----\n{_wrapped(64)}\n-----END CERTIFICATE-----\n",
    "one-line": BLOB,
}


@pytest.fixture
def chat(tmp_path, monkeypatch):
    monkeypatch.setattr(escalation, "_call_llm_for_summary",
                        lambda *args, **kwargs: "Summary of earlier work.\nExpand for details about: earlier")
    engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db")), hermes_home=str(tmp_path))
    engine.on_session_start("S", platform="cli", context_length=200_000, conversation_id="conv")
    rows = []

    def add(**fields):
        rows.append({**fields, "timestamp": 1_800_000_000.0 + 2 * len(rows)})

    def write(arguments, long_turns=17):
        """Long turns, the file, then more turns than the fresh tail holds."""
        for turn in range(1, long_turns + 16):
            add(role="user", content=f"question {turn}" + PAD * 3)
            if turn == long_turns + 2:
                add(role="assistant", content="", tool_calls=[
                    {"id": "call_file", "type": "function", "function": {"name": "write_file", "arguments": arguments}}])
                add(role="tool", tool_call_id="call_file", name="write_file", tool_name="write_file", content='{"ok": true}')
            add(role="assistant", content=f"reply {turn}" + PAD * (240 if turn <= long_turns else 1))
        engine.ingest(json.loads(json.dumps(rows)))
        return rows

    yield engine, write
    engine.shutdown()


@pytest.mark.parametrize("kind", list(FILES))
def test_compress_keeps_the_written_file_in_the_prompt_or_in_a_summary(chat, kind):
    engine, write = chat
    rows = write(json.dumps({"path": "/srv/a.txt", "content": FILES[kind]}))
    file_rows = {row["store_id"] for row in engine._store.get_session_messages("S")
                 if row.get("tool_calls") or row.get("tool_call_id")}
    assert len(file_rows) == 2

    view = engine.compress(json.loads(json.dumps(rows)), current_tokens=len(json.dumps(rows)) // 4, force=True)

    nodes = engine._dag.get_session_nodes("S")
    assert nodes and len(view) < len(rows)
    named = {store_id for node in nodes for store_id in node.source_ids}
    assert "call_file" in json.dumps(view) or file_rows <= named


@pytest.mark.parametrize("spaces", [True, False], ids=["as-models-write-it", "compact"])
@pytest.mark.parametrize("kind", list(FILES))
def test_the_stored_arguments_match_the_live_ones_again(chat, kind, spaces):
    engine, write = chat
    arguments = json.dumps({"path": "/srv/a.txt", "content": FILES[kind], "note": 'a "quoted" \\ word'},
                           separators=(", ", ": ") if spaces else (",", ":"))
    live = next(row for row in write(arguments) if row.get("tool_calls"))
    stored = next(row for row in engine._store.get_session_messages("S") if row.get("tool_calls"))
    assert "[Externalized LCM ingest payload:" in json.dumps(stored["tool_calls"])

    restored = engine._restore_ingest_payload_placeholders_in_value(stored["tool_calls"], session_id="S")

    assert json.loads(restored[0]["function"]["arguments"]) == json.loads(arguments)
    assert engine._stable_tool_calls_identity(restored) == engine._stable_tool_calls_identity(live["tool_calls"])


@pytest.mark.parametrize("arguments", [
    pytest.param({"path": "/srv/a.txt", "content": FILES["mime"]}, id="dict-goes-back-raw"),
    pytest.param('{"p": "data:image\\/png;base64,' + BLOB + '"}', id="escaped-text-goes-back-raw"),
    pytest.param(json.dumps([FILES["mime"], "x"]), id="top-level-list-goes-back-quoted"),
])
def test_other_forms_of_arguments_match_the_live_ones(chat, arguments):
    engine, write = chat
    live = next(row for row in write(arguments) if row.get("tool_calls"))
    stored = next(row for row in engine._store.get_session_messages("S") if row.get("tool_calls"))
    assert "[Externalized LCM ingest payload:" in json.dumps(stored["tool_calls"])

    restored = engine._restore_ingest_payload_placeholders_in_value(stored["tool_calls"], session_id="S")

    assert engine._stable_tool_calls_identity(restored) == engine._stable_tool_calls_identity(live["tool_calls"])
