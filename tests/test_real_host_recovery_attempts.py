"""Drive one tool turn through the real Hermes overflow loop without sockets."""

import json
import subprocess
import textwrap

import pytest

from tests.real_host import needs_rotation
from tests.test_real_host_bypass_cooldown_wire import HERMES, REPO_ROOT

pytestmark = pytest.mark.skipif(HERMES is None, reason="no real Hermes runtime available")

PROBE = textwrap.dedent(r"""
    import io
    import json
    import logging
    import os
    from pathlib import Path
    import re
    import socket
    import sys
    from unittest.mock import MagicMock, patch

    import httpx
    from openai import BadRequestError
    from openai.types.chat import ChatCompletion

    def blocked(*args, **kwargs):
        raise OSError("network blocked by probe")

    socket.socket.connect = socket.create_connection = socket.getaddrinfo = blocked
    log = io.StringIO()
    logging.basicConfig(stream=log, level=logging.INFO, force=True)
    in_place = sys.argv[1] == "True"
    last_attempt = int(sys.argv[2])
    home = Path(os.environ["HERMES_HOME"])
    from hermes_cli import plugins
    plugins.discover_plugins(force=True)
    from types import SimpleNamespace
    from agent import title_generator
    from hermes_state import SessionDB
    from run_agent import AIAgent

    title_generator.call_llm = lambda **kwargs: SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Records"))])
    db = SessionDB(db_path=home / "state.db")
    endpoint = "https://provider.invalid/v1"
    with patch("agent.process_bootstrap.OpenAI"):
        agent = AIAgent(
            api_key="synthetic-key", base_url=endpoint, model="test/model", provider="custom",
            quiet_mode=True, session_db=db, session_id="S0", skip_context_files=True,
            skip_memory=True, platform="acp", enabled_toolsets=["file"],
        )
    agent.client, agent.tool_delay, agent.save_trajectories = MagicMock(), 0, False
    agent.compression_in_place = in_place
    agent._compression_feasibility_checked = True
    engine = agent.context_compressor
    assert engine.name == "lcm-x"
    engine.update_model("test/model", 200_000, base_url=endpoint, api_key="synthetic-key", provider="custom")

    root = type(engine).__module__.rsplit(".", 1)[0]
    tokens = sys.modules[f"{root}.tokens"]
    tokens._encoder_ready, tokens._encoder, tokens._get_encoder = True, None, lambda: None
    summary_calls = []

    def summary_outage(*args, **kwargs):
        summary_calls.append(True)
        return None

    sys.modules[f"{root}.escalation"]._call_llm_for_summary = summary_outage
    boundaries = []
    start = engine.on_session_start

    def on_start(session_id, **kwargs):
        if kwargs.get("boundary_reason") == "compression":
            boundaries.append((kwargs.get("old_session_id"), session_id))
        return start(session_id, **kwargs)

    engine.on_session_start = on_start
    requests = []
    issued = 0

    def provider(*args, **kwargs):
        global issued
        messages = kwargs["messages"]
        # The provider charges for per-result overhead the host estimator does
        # not see. Until the last tool call, usage is deliberately under the window.
        tools = sum(row["role"] == "tool" for row in messages)
        tokens = sum(len(str(row.get("content") or "")) for row in messages) // 4
        if issued < 16:
            issued += 1
            text = None
            calls = [{"id": f"step-{issued}", "type": "function",
                      "function": {"name": "read_file", "arguments": json.dumps({"path": str(home / f"step-{issued}.txt")})}}]
            finish = "tool_calls"
        else:
            size = tokens + tools * (15_000 if last_attempt == 2 else 55_000)
            requests.append((tools, size))
            if size > 200_000:
                body = {"error": {"message": "This model's maximum context length is 200000 tokens.",
                                  "code": "context_length_exceeded", "type": "invalid_request_error"}}
                response = httpx.Response(400, request=httpx.Request("POST", endpoint), json=body)
                raise BadRequestError(body["error"]["message"], response=response, body=body["error"])
            text, calls, finish = "Finished the tool turn.", None, "stop"
        return ChatCompletion.model_validate({
            "id": f"reply-{issued}", "model": "test/model", "created": 0, "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text, "tool_calls": calls},
                         "finish_reason": finish}],
            "usage": {"prompt_tokens": tokens, "completion_tokens": 10, "total_tokens": tokens + 10},
        })

    agent.client.chat.completions.create.side_effect = provider
    try:
        result = agent.run_conversation(user_message="Read all sixteen records.",
                                        system_message="Work through the records in order.", task_id="S0")
        trace = log.getvalue()
        attempts = [int(n) for n in re.findall(r"LCM survival fit applied[^\n]* attempt=(\d+)", trace)]
        print(json.dumps({"reply": result.get("final_response"), "requests": requests,
                          "attempts": attempts, "boundaries": boundaries, "summary_calls": len(summary_calls)}))
        (home / "probe.log").write_text(trace)
    finally:
        engine.shutdown()
        db.close()
""")


@pytest.mark.parametrize("in_place", [True, pytest.param(False, marks=needs_rotation)])
@pytest.mark.parametrize("last_attempt", [2, 3])
def test_real_hermes_retries_inside_one_tool_turn(tmp_path, in_place, last_attempt):
    home = tmp_path / "home"
    (home / "plugins").mkdir(parents=True)
    (home / "plugins" / "hermes-lcm-x").symlink_to(REPO_ROOT)
    (home / "config.yaml").write_text(
        "plugins:\n  enabled: [hermes-lcm-x]\ncontext:\n  engine: lcm-x\n"
        f"compression:\n  enabled: true\n  in_place: {str(in_place).lower()}\n"
        "memory:\n  memory_enabled: false\n  user_profile_enabled: false\n"
        "model_catalog:\n  enabled: false\n"
    )
    for i in range(1, 17):
        (home / f"step-{i}.txt").write_text(
            "".join(f"Record {i} line {line}: amber birch cedar delta elm fjord.\n" for line in range(170))
        )
    python, src = HERMES
    env = {"HOME": str(tmp_path), "HERMES_HOME": str(home), "PATH": "/usr/bin:/bin",
           "HERMES_DISABLE_LAZY_INSTALLS": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "LCM_EMBEDDINGS_ENABLED": "false", "LCM_NATIVE_RECOVERY": "false",
           "LCM_LEAF_CHUNK_TOKENS": "2000",
           "LCM_LARGE_OUTPUT_EXTERNALIZATION_ENABLED": "false"}
    run = subprocess.run([python, "-c", PROBE, str(in_place), str(last_attempt)], cwd=src or None,
                         env=env, capture_output=True, text=True, timeout=150)
    assert run.returncode == 0, run.stderr[-6000:]
    report = json.loads(run.stdout.strip().splitlines()[-1])
    print(f"Hermes recovery in_place={in_place}, last_attempt={last_attempt} {report}")
    assert report["reply"] == "Finished the tool turn.", report
    assert len(report["requests"]) == last_attempt + 1 and report["requests"][-1][1] <= 200_000, report
    assert report["attempts"] == list(range(2, last_attempt + 1)), report
    assert report["summary_calls"] > 0, report
    assert len(report["boundaries"]) >= last_attempt, report
    assert all((old == new) == in_place for old, new in report["boundaries"]), report
