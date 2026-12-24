"""Citations and live seams for the two Hermes layouts."""
import json
import sys
from types import SimpleNamespace

import pytest

from bench.instruments.reliability import cells, probe, process_cell, run_matrix


def host_file(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n")


@pytest.mark.parametrize(("key", "file", "text"), [
    ("acp_restore", "acp_adapter/session.py", "for message in persistence.messages.read_conversation("),
    ("gateway_user_text", "gateway/run_turn_prepare.py", "def _hmwa_apply_message_timestamp("),
    ("gateway_run", "gateway/run_turn_runner.py", "result = agent.run_conversation(api_message, **kwargs)"),
    ("commit_telemetry", "agent/conversation_compression_telemetry.py",
     'logger.info("context compression attempt telemetry: %s", payload)'),
    ("webhook_session", "gateway/platforms/webhook.py", 'return f"webhook:v2:{token}"'),
    ("webhook_close", "gateway/platforms/webhook.py", "async def _end_webhook_session("),
])
def test_host_anchor_moves(tmp_path, key, file, text):
    table = process_cell.GATEWAY_ANCHORS if key.startswith("webhook_") else probe.ANCHORS
    if key == "acp_restore":
        # A display read earlier in the file is a different ACP path.
        text = ("for message in db.messages.read_conversation(\n"
                "    session_id, ConversationRequest(view=TranscriptView.DISPLAY))]\n"
                + text + "\n    session_id, ConversationRequest(repair_alternation=True))]")
    host_file(tmp_path, file, text)
    assert process_cell.cite_all(str(tmp_path), table)[key] == f"{file}:{4 if key == 'acp_restore' else 1}"
    old_file, old_text = table[key]
    host_file(tmp_path, old_file, old_text)
    assert process_cell.cite_all(str(tmp_path), table)[key] == f"{old_file}:1"


def test_user_merge_hooks_the_moved_repair_pass(tmp_path, monkeypatch):
    host_file(tmp_path, "session_rules/__init__.py", "")
    host_file(tmp_path, "session_rules/turns.py",
              "def _merge_consecutive_users(messages): return ([{'role': 'user', 'content': 'a\\n\\nb'}], 1)\n"
              "def _drop_stray_tool_results(messages): return messages, 0\n"
              "_SEQUENCE_REPAIR_PASSES = (_merge_consecutive_users, _drop_stray_tool_results)")
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in ("session_rules.turns", "session_rules"):
        monkeypatch.setitem(sys.modules, name, None)
        monkeypatch.delitem(sys.modules, name)
    citations = process_cell.cite_all(str(tmp_path))
    assert citations["user_merge"] == "session_rules/turns.py:1"
    assert citations["orphan_drop"] == "session_rules/turns.py:2"
    helpers = probe.repair_helpers(citations)
    events = []
    assert probe.trace_user_merges(helpers, lambda **ev: events.append(ev), dict)
    passed = [{"role": "user", "content": text} for text in ("a", "b")]
    assert helpers._SEQUENCE_REPAIR_PASSES[0](passed) == ([{"role": "user", "content": "a\n\nb"}], 1)
    assert events[0]["event"] == "host_merge" and len(events[0]["spans"]) == 2


def test_restart_transcript_uses_native_replay_and_tip(tmp_path, monkeypatch):
    calls = []

    def read(sid, request):
        calls.append((sid, request.repair_alternation))
        return [SimpleNamespace(as_openai_message=lambda: {"role": "user", "content": "durable"})]

    store = SimpleNamespace(messages=SimpleNamespace(read_conversation=read),
                            lineage=SimpleNamespace(tip=lambda sid: {"S0": "child"}.get(sid)))
    monkeypatch.setitem(sys.modules, "persistence_assembly", SimpleNamespace(
        open_persistence=lambda scope: store, profile_scope=lambda *, home: home))
    monkeypatch.setitem(sys.modules, "persistence.conversation.messages", SimpleNamespace(
        ConversationRequest=SimpleNamespace))
    history, tip = probe.host_transcript(tmp_path)
    assert history("S0") == history(tip("S0")) == [{"role": "user", "content": "durable"}]
    assert tip("child") == "child" and calls == [("S0", True), ("child", True)]


def test_probe_imports_the_selected_host_before_editable_install(tmp_path, monkeypatch):
    src = tmp_path / "host"
    host_file(src, "hermes_cli/__init__.py", "")

    def launch(argv, *, cwd, env, **kwargs):
        assert cwd == env.get("PYTHONPATH") == str(src)
        return SimpleNamespace(stdout=json.dumps({"exit": "done"}), stderr="")

    monkeypatch.setattr(run_matrix.subprocess, "run", launch)
    rec = run_matrix.run_cell(cells.select("baseline/in-place/acp")[0], "fixture",
                              {"src": str(src), "sha": "host", "python": "python"},
                              {"sha": "plugin", "ref": "HEAD", "dir": "plugin", "tree": str(tmp_path),
                               "engine": "lcm", "enabled": "lcm"}, tmp_path / "out", 5, False, identity={"ok": True},
                              scratch_root=tmp_path)
    assert rec["phases"] == ["A"]


@pytest.mark.parametrize(("file", "text"), [
    ("acp_adapter/server.py", "def make():\n    return GatewayACPAgent()"),
    ("acp_adapter/entry.py", "async def serve():\n    agent = GatewayACPAgent()"),  # from v1.1.0, which has no server.py
])
def test_a_viewer_only_host_starts_no_separate_process(tmp_path, monkeypatch, file, text):
    src = tmp_path / "host"
    monkeypatch.setattr(process_cell, "ProcessCell", lambda *a, **k: pytest.fail("the cell started a host"))
    host_file(src, "acp_adapter/server.py", "class HermesACPAgent:\n    pass")
    assert process_cell.viewer_only(str(src)) is None
    host_file(src, "acp_adapter/entry.py", "async def serve():\n    agent = HermesACPAgent()")
    assert process_cell.viewer_only(str(src)) is None
    (src / file).unlink(missing_ok=True)
    host_file(src, file, text)
    rec = process_cell.run_cell_process(
        cells.select("baseline/in-place/acp")[0], "fixture", {"src": str(src), "sha": "host", "python": "python"},
        {"sha": "plugin", "ref": "HEAD", "dir": "plugin", "tree": str(tmp_path), "engine": "lcm", "enabled": "lcm"},
        tmp_path / "out", 5, False, identity={"ok": True}, scratch_root=tmp_path)
    assert rec["verdict"] == "UNSUPPORTED" and f"{file}:2" in rec["reason"]
