"""#4129 through a real Hermes: a helper that Hermes compacts twice keeps exactly its real messages in LCM-X's store.

The chat's own agent starts the helper with ``delegate_task``; only the models are played. The helper reads six large
results, and the provider counts a full window after the fourth and the fifth.
"""

import hashlib
import json
import subprocess
import textwrap

import pytest

from tests.test_real_host_bypass_cooldown_wire import HERMES
from tests.test_real_host_compress_first import make_home

pytestmark = pytest.mark.skipif(HERMES is None, reason="no real Hermes runtime available")

PROBE = textwrap.dedent(r'''
    import hashlib, json, os, re, socket, sqlite3
    from pathlib import Path
    from types import SimpleNamespace as NS
    from unittest.mock import MagicMock

    def blocked(*args, **kwargs):
        raise OSError("network blocked by probe")

    socket.socket.connect = socket.create_connection = socket.getaddrinfo = blocked
    home = Path(os.environ["HERMES_HOME"])
    from hermes_cli import plugins
    plugins.discover_plugins(force=True)
    from hermes_plugins.hermes_lcm_x.externalize import extract_externalized_ref, load_externalized_payload
    from openai.types.chat import ChatCompletion
    from agent import auxiliary_client, context_compressor, process_bootstrap, title_generator
    from agent.subagents.spawn import delegate_task
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    from tools.registry import registry

    registry.register(
        name="read_part", toolset="skills", check_fn=lambda: True, emoji="x",
        schema={"name": "read_part", "description": "Read a part.", "parameters": {
            "type": "object", "properties": {"n": {"type": "integer"}}}},
        handler=lambda args, **kwargs: (f"part {args['n']} " + "amber birch cedar delta " * 2000)[:30_000])
    answers, compactions, helper = [], [], []

    def reply(*args, **kwargs):
        message, finish, used = {"role": "assistant", "content": "chat answer"}, "stop", 9000
        if "HELPER GOAL" in json.dumps(kwargs.get("messages"), default=str):
            answers.append(1)
            n, message = len(answers), {"role": "assistant", "content": "helper answer"}
            if n <= 6:
                message = {"role": "assistant", "content": f"step {n}", "tool_calls": [{"id": f"c{n}", "type": "function", "function": {
                    "name": "read_part", "arguments": json.dumps({"n": n})}}]}
                finish, used = "tool_calls", 250_000 if n in (4, 5) else 9000
        return ChatCompletion.model_validate({
            "id": "r", "model": "test/model", "created": 0, "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": {"prompt_tokens": used, "completion_tokens": 10, "total_tokens": used + 10}})

    client = MagicMock()
    client.chat.completions.create.side_effect = reply
    process_bootstrap.OpenAI = lambda *args, **kwargs: client
    auxiliary_client.call_llm = context_compressor.call_llm = title_generator.call_llm = lambda *args, **kwargs: NS(
        choices=[NS(message=NS(content="The helper read four parts.", tool_calls=None), finish_reason="stop")], model="aux", usage=None)
    run_conversation = AIAgent.run_conversation

    def run(self, *args, **kwargs):
        self._compression_feasibility_checked, self.tool_delay = True, 0
        if self.session_id != "chat":
            compress = self.context_compressor.compress

            def counted(messages, *a, **k):
                result = compress(messages, *a, **k)
                compactions.append([len(messages), len(result)])
                return result

            self.context_compressor.compress = counted
            helper.append(self.session_id)
        return run_conversation(self, *args, **kwargs)

    AIAgent.run_conversation = run
    with open_persistence(profile_scope(), eager=True) as store:
        agent = AIAgent(api_key="synthetic-key", base_url="https://provider.invalid/v1", provider="custom", model="test/model",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, platform="telegram",
                        gateway_session_key="agent:main:telegram:dm:777", session_id="chat", persistence=store,
                        enabled_toolsets=["todo", "skills", "delegation"], skip_background_review=True)
        agent.run_conversation(user_message="chat question", task_id="chat")
        delegate_task(goal="HELPER GOAL read the parts", parent_agent=agent)
        agent.close()
    db = sqlite3.connect(f"file:{home / 'lcm.db'}?mode=ro", uri=True)
    rows = db.execute("SELECT role, content, tool_call_id FROM messages WHERE session_id = ? ORDER BY store_id", (helper[0],)).fetchall()
    # Large results can live behind a reference. Compare the full payload before shortening the report.
    stored = []
    for role, content, call in rows:
        if role == "tool":
            ref = extract_externalized_ref(content)
            if ref:
                content = load_externalized_payload(ref, config=NS(), hermes_home=str(home))["content"]
            stored.append([call, hashlib.sha256(content.encode()).hexdigest()])
    print(json.dumps({"stored": stored,
                      "rows": [[role, re.sub(r"\s+", " ", content)[:60], call or ""] for role, content, call in rows],
                      "compactions": compactions}))
''')


def test_a_helper_compacted_twice_is_stored_message_by_message(tmp_path):
    home = make_home(tmp_path)
    python, src = HERMES
    env = {"HOME": str(tmp_path), "HERMES_HOME": str(home), "PATH": "/usr/bin:/bin", "TMPDIR": str(tmp_path),
           "HERMES_DISABLE_LAZY_INSTALLS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    run = subprocess.run([python, "-c", PROBE], cwd=src or None, env=env, capture_output=True, text=True, timeout=300, check=False)
    assert run.returncode == 0, run.stderr[-6000:]
    report = json.loads(run.stdout.strip().splitlines()[-1])
    print(report)
    shorter = [after < before for before, after in report["compactions"]]
    assert sum(shorter) >= 2, report  # Hermes really compacted it twice
    shown = [(role, call if role == "tool" else text) for role, text, call in report["rows"]]
    steps = [row for n in range(1, 7) for row in (("assistant", f"step {n}"), ("tool", f"c{n}"))]
    assert shown[0][0] == "user" and "HELPER GOAL" in shown[0][1], report
    assert shown[1:] == [*steps, ("assistant", "helper answer")], report
    for n, (call, digest) in zip(range(1, 7), report["stored"], strict=True):
        expected = (f"part {n} " + "amber birch cedar delta " * 2000)[:30_000]
        assert call == f"c{n}" and digest == hashlib.sha256(expected.encode()).hexdigest()
