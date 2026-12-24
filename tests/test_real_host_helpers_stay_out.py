"""#3550, the other half: with the tool list no longer asked, Hermes' own helper agents are still told apart from a chat.

Hermes builds and runs each helper itself (background review, curator, delegated subagent, ``/btw``); only the models are played.
"""

import json
import subprocess
import textwrap

import pytest

from tests.test_real_host_bypass_cooldown_wire import HERMES
from tests.test_real_host_compress_first import make_home

pytestmark = pytest.mark.skipif(HERMES is None, reason="no real Hermes runtime available")

PROBE = textwrap.dedent(r"""
    import json, logging, os, re, socket, sqlite3, sys
    from pathlib import Path
    from types import SimpleNamespace as NS
    from unittest.mock import MagicMock

    def blocked(*args, **kwargs):
        raise OSError("network blocked by probe")

    socket.socket.connect = socket.create_connection = socket.getaddrinfo = blocked
    helper, home = sys.argv[1], Path(os.environ["HERMES_HOME"])
    logging.basicConfig(filename=home / "probe.log", level=logging.INFO, force=True)
    from hermes_cli import plugins
    plugins.discover_plugins(force=True)
    from openai.types.chat import ChatCompletion
    from agent import auxiliary_client, context_compressor, process_bootstrap, title_generator
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent

    calls, compactions = [], []

    def reply(*args, **kwargs):  # a "long" helper opens 42 skills, and the provider counts a full window once
        message, finish, used = {"role": "assistant", "content": f"{who[-1]} answer"}, "stop", 9000
        if who[-1] == "helper" and "long" in helper and len(calls) < 42:
            calls.append(1)
            message = {"role": "assistant", "content": f"helper step {len(calls)} " + "amber birch cedar delta " * 120,
                       "tool_calls": [{"id": f"c{len(calls)}", "type": "function", "function": {
                           "name": "skill_view", "arguments": json.dumps({"name": f"skill-{len(calls)}"})}}]}
            finish, used = "tool_calls", 250_000 if len(calls) == 40 else 9000 + 700 * len(calls)
        return ChatCompletion.model_validate({
            "id": "r", "model": "test/model", "created": 0, "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": {"prompt_tokens": used, "completion_tokens": 10, "total_tokens": used + 10}})

    client = MagicMock()
    client.chat.completions.create.side_effect = reply
    process_bootstrap.OpenAI = lambda *args, **kwargs: client

    def model(*args, **kwargs):
        text = "The helper went through its list.\nExpand for details about: the list"
        if nonce := re.search(r'<lcm-summary nonce=\\"([0-9a-f]+)\\">', json.dumps(kwargs.get("messages"), default=str)):
            text = f'<lcm-summary nonce="{nonce[1]}">\n{text}\n</lcm-summary>'
        return NS(choices=[NS(message=NS(content=text, tool_calls=None), finish_reason="stop")], model="aux", usage=None)

    auxiliary_client.call_llm = context_compressor.call_llm = title_generator.call_llm = model
    runtime = {"api_key": "synthetic-key", "base_url": "https://provider.invalid/v1", "provider": "custom"}
    who, seen = ["chat"], []
    run_conversation = AIAgent.run_conversation

    def run(self, *args, **kwargs):
        self._compression_feasibility_checked, self.tool_delay = True, 0
        compress = self.context_compressor.compress

        def counted(messages, *a, **k):
            result = compress(messages, *a, **k)
            compactions.append([who[-1], len(messages), len(result)])
            return result

        self.context_compressor.compress = counted
        result = run_conversation(self, *args, **kwargs)
        if who[-1] != "chat":
            seen.append([self.session_id, self.enabled_toolsets, result.get("final_response")])
        return result

    AIAgent.run_conversation = run

    def rows():
        db = sqlite3.connect(f"file:{home / 'lcm.db'}?mode=ro", uri=True)
        try:
            links = db.execute("SELECT count(*) FROM sqlite_master WHERE name='session_lineage'").fetchone()[0]
            return {"rows": dict(db.execute("SELECT session_id, count(*) FROM messages GROUP BY session_id")),
                    "helper_rows": dict(db.execute("SELECT session_id, count(*) FROM messages WHERE content NOT LIKE 'chat %' "
                                                   "GROUP BY session_id")),
                    "nodes": db.execute("SELECT count(*) FROM summary_nodes").fetchone()[0],
                    "parents": db.execute("SELECT child_session_id, parent_session_id FROM session_lineage").fetchall()
                    if links else [],
                    "positions": db.execute("SELECT conversation_id, current_session_id FROM lcm_lifecycle_state").fetchall()}
        finally:
            db.close()

    with open_persistence(profile_scope(), eager=True) as store:
        agent = AIAgent(**runtime, model="test/model", quiet_mode=True, skip_context_files=True, skip_memory=True,
                        platform="telegram", gateway_session_key="agent:main:telegram:dm:777", session_id="chat",
                        enabled_toolsets=["todo", "skills"], persistence=store, skip_background_review=True)
        history = agent.run_conversation(user_message="chat question 1", task_id="chat")["messages"]
        before = rows()
        who.append("helper")
        if helper == "review":
            from agent.background_review import _run_review_in_thread
            _run_review_in_thread(agent, history, "helper prompt", explicit=True)
        elif "curator" in helper:
            from agent import curator
            curator._resolve_review_provider = lambda: (runtime, "test/model", "custom", None)
            meta = curator._run_llm_review("helper prompt")
            assert not meta["error"], meta
        elif helper == "btw":
            from agent.side_question import answer_side_question
            answer_side_question("helper question", history, parent_agent=agent)
        else:
            from agent.subagents.spawn import _build_child_agent
            child = _build_child_agent(0, "helper goal", None, ["skills"] if "skills" in helper else None, None, 60, 1, agent)
            child.run_conversation(user_message="helper goal")
            child.close()
        who.append("chat")
        during = rows()
        agent.run_conversation(user_message="chat question 2", conversation_history=history, task_id="chat")
        agent.close()
        print(json.dumps({"seen": seen, "compactions": compactions, "before": before, "during": during, "after": rows()}))
""")


def run_helper(tmp_path, helper):
    home = make_home(tmp_path)
    for i in range(1, 43):
        (home / "skills" / f"skill-{i}").mkdir(parents=True)
        (home / "skills" / f"skill-{i}" / "SKILL.md").write_text(
            f"---\nname: skill-{i}\ndescription: Made-up skill {i}.\n---\n\n# Skill {i}\n" + f"Step {i}: read, then write.\n" * 40)
    python, src = HERMES
    env = {"HOME": str(tmp_path), "HERMES_HOME": str(home), "PATH": "/usr/bin:/bin", "TMPDIR": str(tmp_path),
           "HERMES_DISABLE_LAZY_INSTALLS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    run = subprocess.run([python, "-c", PROBE, helper], cwd=src or None, env=env,
                         capture_output=True, text=True, timeout=300, check=False)
    assert run.returncode == 0, run.stderr[-6000:]
    report = json.loads(run.stdout.strip().splitlines()[-1])
    print(report)
    assert report["seen"] and report["seen"][0][2] == "helper answer", report  # it really ran
    if "long" in helper:  # it compacted in the middle of its work
        assert report["compactions"] and all(after < before for _, before, after in report["compactions"]), report
    assert report["before"]["rows"] == {"chat": 2} and report["after"]["rows"]["chat"] == 4, report
    return report


@pytest.mark.parametrize("helper", ["review", "curator"])
def test_a_background_helper_stores_nothing(tmp_path, helper):
    report = run_helper(tmp_path, helper)
    assert report["after"]["rows"] == {"chat": 4} and report["after"]["helper_rows"] == {}, report
    assert report["after"]["nodes"] == 0 and report["after"]["parents"] == [], report


def test_lcm_does_not_manage_the_curator_when_it_compacts(tmp_path):
    """Hermes' own compressor serves it. What its list holds at the end is stored under its own id, as before #3550."""
    report = run_helper(tmp_path, "long-curator")
    assert report["after"]["nodes"] == 0 and "chat" not in report["after"]["helper_rows"], report


@pytest.mark.parametrize("helper", ["long-child", "long-skills-child"])
def test_a_subagent_is_stored_under_its_own_id_only(tmp_path, helper):
    report = run_helper(tmp_path, helper)
    child = report["seen"][0][0]
    assert report["after"]["parents"] == [[child, "chat"]] and "chat" not in report["after"]["helper_rows"], report
    assert set(report["after"]["rows"]) == {"chat", child} and report["after"]["nodes"] == 0, report


def test_a_side_question_leaves_the_chat_alone(tmp_path):
    report = run_helper(tmp_path, "btw")
    assert "chat" not in report["after"]["helper_rows"] and report["after"]["nodes"] == 0, report
