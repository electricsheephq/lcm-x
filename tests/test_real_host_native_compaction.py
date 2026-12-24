"""#1068 with a real Hermes: the request it really builds for a Codex sign-in goes out without OpenAI's compaction.

The plugin is loaded by Hermes' own plugin manager and the request is built by ``build_request_payload``, the turn
loop's function. ``asked`` is what Hermes put in before the middleware ran, so a Hermes that stops sending the entry,
renames it or moves the middleware turns this red. Nothing is sent.
"""
import json
import os
import subprocess
import textwrap
from pathlib import Path

import pytest

from tests.test_real_host_bypass_cooldown_wire import _hermes_python

_REPO = Path(__file__).resolve().parents[1]
_PROBE = textwrap.dedent('''
    import json, logging, os, sys
    from pathlib import Path

    class Lines(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    lines = []
    logging.getLogger().addHandler(Lines(logging.WARNING))
    from hermes_cli import plugins
    plugins.discover_plugins(force=True)
    from agent.codex_headers import CODEX_AUX_BASE_URL
    from agent.native_compaction import native_compaction_settings
    from agent.turn_api_request import build_request_payload
    from agent.turn_context import _PER_TURN_RESET_STATE
    from hermes_state import SessionDB
    from run_agent import AIAgent

    db = SessionDB(db_path=Path(os.environ["HERMES_HOME"]) / "state.db")

    def ask(session_id, **more):
        agent = AIAgent(api_key="test-key", base_url=CODEX_AUX_BASE_URL, provider="openai-codex", model="gpt-5.6",
                        quiet_mode=True, session_db=db, session_id=session_id, skip_context_files=True,
                        skip_memory=True, **more)
        for name, value in _PER_TURN_RESET_STATE:  # as Hermes does for a request outside a turn
            setattr(agent, name, value)
        built = build_request_payload(
            agent, api_messages=[{"role": "system", "content": "s"}, {"role": "user", "content": "hello"}],
            _moa_prepared_request=None, tools_for_api=agent.tools, system_message="s", api_call_count=1,
            api_request_id="r", effective_task_id="t", turn_id="1")
        rest = [{k: v for k, v in kwargs.items() if k in ("model", "input", "instructions", "store")}
                for kwargs in (built._original_api_kwargs, built.api_kwargs)]
        return {"engine": getattr(agent.context_compressor, "name", None), "same_rest": rest[0] == rest[1],
                "asked": built._original_api_kwargs.get("context_management"),
                "sent": built.api_kwargs.get("context_management")}

    answer = {"chat": ask("chat")}
    plugins.invoke_hook("subagent_start", parent_session_id="chat", parent_turn_id="1", parent_subagent_id="",
                        child_session_id="child", child_subagent_id="sa-1", child_role="leaf", child_goal="g")

    class Child:  # the frame of a delegated child, as Hermes' delegate tool has it
        session_id, _parent_session_id, _subagent_id, _delegate_depth = "child", "chat", "sa-1", 1
        def run(self):
            return ask(self.session_id, platform="subagent", parent_session_id="chat")

    answer["child"] = Child().run()
    answer["said"] = [line for line in lines if "OpenAI's own compaction" in line]
    ours = next((module for name, module in sys.modules.items() if name.endswith("hermes_lcm_x.native_compaction")), None)
    if ours is not None:
        from hermes_cli import config
        read = {}
        for raw in ("auto", " AUTO ", True, False, "true", "On", "yes", "1", 1, 0, "no", "off", "", None, 1.5):
            config.load_config_readonly = lambda: {"compression": {"codex_responses_native": raw}}
            mode = native_compaction_settings({"codex_responses_native": raw})[0]
            read[repr(raw)] = [{True: "on", False: "off"}.get(mode, mode), ours._host_setting()]
        answer["read"] = read
    print("ANSWER " + json.dumps(answer))
''')


def _ask(tmp_path, *, engine="lcm-x", native=""):
    if not os.environ.get("LCM_REAL_HERMES_PYTHON"):  # an explicit opt-in, as real-host.yml sets it
        pytest.skip("set LCM_REAL_HERMES_PYTHON to a real Hermes runtime")
    host = _hermes_python()
    if host is None:
        pytest.skip("no real Hermes runtime available")
    python, source = host
    home = tmp_path / "hermes-home"
    (home / "plugins").mkdir(parents=True)
    (home / "plugins" / "hermes-lcm-x").symlink_to(_REPO)
    (home / "config.yaml").write_text(
        f"plugins:\n  enabled: [hermes-lcm-x]\ncontext:\n  engine: {engine}\n"
        "model:\n  default: gpt-5.6\n  provider: openai-codex\n  context_length: 272000\n"
        + (f"compression:\n  codex_responses_native: {native}\n" if native else ""), encoding="utf-8")
    run = subprocess.run(
        [python, "-B", "-c", _PROBE], cwd=source or None, capture_output=True, text=True, timeout=120, check=False,
        env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "HERMES_HOME": str(home), "TMPDIR": str(tmp_path),
             "HERMES_DISABLE_LAZY_INSTALLS": "1", "PYTHONPATH": source},
    )
    line = next((line for line in run.stdout.splitlines() if line.startswith("ANSWER ")), None)
    assert line, run.stdout[-2_000:] + run.stderr[-4_000:]
    return json.loads(line[len("ANSWER "):])


def _is_openais(entries):
    return bool(entries) and [entry["type"] for entry in entries] == ["compaction"]


def test_hermes_default_goes_out_without_openais_compaction(tmp_path):
    answer = _ask(tmp_path)
    chat, child = answer["chat"], answer["child"]
    assert chat["engine"] == child["engine"] == "lcm-x"
    assert _is_openais(chat["asked"]) and chat["sent"] is None and chat["same_rest"], chat
    assert _is_openais(child["asked"]) and child["sent"] == child["asked"], child  # a sub-agent keeps it
    assert answer["said"] == []
    assert len(answer["read"]) >= 14 and all(theirs == ours for theirs, ours in answer["read"].values()), answer["read"]


def test_the_users_own_true_goes_out_and_is_said_once(tmp_path):
    answer = _ask(tmp_path, native="true")
    assert _is_openais(answer["chat"]["asked"]) and answer["chat"]["sent"] == answer["chat"]["asked"]
    assert len(answer["said"]) == 1 and "compression.codex_responses_native: false" in answer["said"][0]


def test_hermes_own_compressor_keeps_it(tmp_path):
    answer = _ask(tmp_path, engine="compressor")
    assert answer["chat"]["engine"] != "lcm-x"
    assert _is_openais(answer["chat"]["asked"]) and answer["chat"]["sent"] == answer["chat"]["asked"]
