"""#1675 with a real Hermes: it forks the agent to review the chat, and Hermes' own compressor shortens the fork.

Hermes builds the fork, detaches its engine, runs the review's model calls and tools, and decides when to compact. Only the
models are played. LCM-X is loaded by the real plugin manager.
"""

import json
import subprocess
import textwrap

import pytest

from tests.test_real_host_bypass_cooldown_wire import HERMES, REPO_ROOT

pytestmark = pytest.mark.skipif(HERMES is None, reason="no real Hermes runtime available")

PROBE = textwrap.dedent(r"""
    import io, json, logging, os, re, socket, sqlite3, sys, threading, time
    from pathlib import Path
    from types import SimpleNamespace as NS
    from unittest.mock import MagicMock

    def blocked(*args, **kwargs):
        raise OSError("network blocked by probe")

    socket.socket.connect = socket.create_connection = socket.getaddrinfo = blocked
    log = io.StringIO()
    logging.basicConfig(stream=log, level=logging.INFO, force=True, format="%(threadName)s %(levelname)s %(name)s: %(message)s")
    step, home, limit = sys.argv[1], Path(os.environ["HERMES_HOME"]), int(os.environ.get("PROBE_SERVER_LIMIT", "0"))
    from hermes_cli import plugins
    plugins.discover_plugins(force=True)
    from agent import auxiliary_client, background_review, context_compressor, process_bootstrap, title_generator
    from openai import BadRequestError
    from openai.types.chat import ChatCompletion
    from persistence.conversation.messages import ConversationRequest
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent

    chat, key = "chat", "agent:main:telegram:dm:777"
    runtime = {"api_key": "synthetic-key", "base_url": "https://provider.invalid/v1", "provider": "custom"}
    summaries, sent, binds, under_review = {"review": 0, "chat": 0}, [], [], []

    def reviewing():
        return threading.current_thread() is not threading.main_thread() and bool(binds)

    def summary(*args, **kwargs):  # the summary model, for LCM-X and for Hermes' own compressor
        asked = json.dumps(kwargs.get("messages"), default=str)
        whose = "review" if under_review else "chat"
        summaries[whose] += 1
        text = f"The {whose} went through: " + " ".join(sorted({a or b for a, b in re.findall(r"\[([ua]-\w+)\]|(review-file \d+)", asked)})) + "\nExpand for details about: it"
        if nonce := re.search(r'<lcm-summary nonce=\\"([0-9a-f]+)\\">', asked):
            text = f'<lcm-summary nonce="{nonce[1]}">\n{text}\n</lcm-summary>'
        return NS(choices=[NS(message=NS(content=text, tool_calls=None), finish_reason="stop")], model="aux", usage=None)

    auxiliary_client.call_llm = context_compressor.call_llm = title_generator.call_llm = summary

    def text(tag, words=300):
        return f"[{tag}] " + " ".join(f"{tag}{n}" for n in range(words))

    FILES = 9

    def reply(*args, **kwargs):  # the chat's model, and the fork's
        rows = kwargs["messages"]
        size = len(json.dumps(rows, default=str)) // 4
        review = any("management tools. Other tools will be denied" in str(row.get("content")) for row in rows) \
            or "bg-review" in threading.current_thread().name or any("review-file" in json.dumps(row) for row in rows)
        call = None
        if review:
            sent.append({"tokens": size, "messages": len(rows), "refused": bool(limit and size > limit),
                         "summary": bool(re.search(r"The review went through: (?:[ua]-|review-file )", json.dumps(rows)))})
            if sent[-1]["refused"]:
                message = f"This model's maximum context length is {limit} tokens. However, your messages resulted in {size} tokens."
                import httpx
                raise BadRequestError(message, body={"error": {"message": message, "code": "context_length_exceeded", "type": "invalid_request_error"}},
                                      response=httpx.Response(400, request=httpx.Request("POST", runtime["base_url"])))
            done = sum(not row["refused"] for row in sent)
            if done <= FILES:
                call = [{"id": f"call-{done}", "type": "function", "function": {
                    "name": "read_file", "arguments": json.dumps({"path": str(home / f"review-file-{done}.txt")})}}]
            content = None if call else "Nothing to save."
        else:
            asked = re.findall(r"\[u-(\w+)\]", json.dumps(rows, default=str))
            content = text("a-" + asked[-1])
        return ChatCompletion.model_validate({
            "id": "r", "model": "test/model", "created": 0, "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "tool_calls" if call else "stop",
                         "message": {"role": "assistant", "content": content, "tool_calls": call}}],
            "usage": {"prompt_tokens": size, "completion_tokens": 10, "total_tokens": size + 10}})

    client = MagicMock()
    client.chat.completions.create.side_effect = reply
    process_bootstrap.OpenAI = lambda *args, **kwargs: client

    def tables():  # every table of the store, its rows as text
        db = sqlite3.connect(f"file:{home / 'lcm.db'}?mode=ro", uri=True)
        try:
            names = [name for name, in db.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
            return {name: [repr(row) for row in db.execute(f'SELECT * FROM "{name}"')] for name in names}
        finally:
            db.close()

    def changed(before, after):
        return {name: [row[:200] for row in {*before.get(name, [])} ^ {*after.get(name, [])}] or "order"
                for name in sorted({*before, *after}) if before.get(name) != after.get(name)}

    def quiet():  # the work beside the chat is done
        last, since = None, time.monotonic()
        while time.monotonic() - since < 1.5:
            now = tables()
            if now != last:
                last, since = now, time.monotonic()
            time.sleep(0.1)
        return last

    def transcript():
        rows = store.messages.read_conversation(chat, ConversationRequest(include_lineage=False))
        return [row.as_openai_message() for row in rows]

    def live_agent():
        agent = AIAgent(**runtime, model="test/model", quiet_mode=True, skip_context_files=True, skip_memory=True,
                        enabled_toolsets=["file", "skills"], platform="telegram", gateway_session_key=key,
                        session_id=chat, persistence=store)
        agent._compression_feasibility_checked = True
        agent._skill_nudge_interval = 0
        assert agent.context_compressor.name == "lcm-x"
        return agent

    def chat_state(view):  # what the chat is, without the clock and the ids of this run
        db = sqlite3.connect(f"file:{home / 'lcm.db'}?mode=ro", uri=True)
        try:
            return {
                "rows": db.execute("SELECT store_id, session_id, conversation_id, source, role, content FROM messages ORDER BY store_id").fetchall(),
                "nodes": db.execute("SELECT node_id, session_id, depth, summary, source_ids FROM summary_nodes ORDER BY node_id").fetchall(),
                "chats": db.execute("SELECT conversation_id, current_session_id, last_finalized_session_id, current_frontier_store_id, "
                                    "last_finalized_frontier_store_id FROM lcm_lifecycle_state ORDER BY conversation_id").fetchall(),
                "view": [[row.get("role"), row.get("content")] for row in view],
            }
        finally:
            db.close()

    def turns(agent, view, *tags):
        for tag in tags:
            view = agent.run_conversation(user_message=text("u-" + tag), conversation_history=view, task_id=chat)["messages"]
        return view

    report = {"errors": []}
    with open_persistence(profile_scope(), eager=True) as store:
        if step != "restart":
            store.sessions.create(NewSession(session_id=chat, source="telegram", model="test/model"))
            for n in range(1, FILES + 1):
                (home / f"review-file-{n}.txt").write_text("\n".join(f"review-file {n} line {i} amber birch cedar" for i in range(900)))
            agent = live_agent()
            view = turns(agent, [], *(f"early{n}" for n in range(12)))
            view, _ = agent._compress_context(view, None, approx_tokens=200_000, force=True)
            view = turns(agent, view, *(f"more{n}" for n in range(int(os.environ.get("PROBE_MORE", "6")))))
            before = quiet()
            if step == "review":
                engine, parent_state = agent.context_compressor, None
                detach = background_review._detach_fork_compression

                def watched(fork):
                    first = quiet()
                    detach(fork)
                    binds.append(fork)
                    report.update(at_init=changed(before, first), at_detach=changed(first, quiet()), own_engine=fork.context_compressor is not engine,
                                  fork_engine=fork.context_compressor.bound_session_id, enabled=fork.compression_enabled)
                    report["detached"] = quiet()
                    under_review.append(True)

                background_review._detach_fork_compression = watched
                start, trace = time.monotonic(), len(log.getvalue())
                agent._spawn_background_review_now(messages_snapshot=list(view), review_skills=True)
                while worker := next((t for t in threading.enumerate() if t.name == "bg-review"), None):
                    worker.join(120)
                under_review.clear()
                fork = binds[0].context_compressor
                lines = log.getvalue()[trace:].splitlines()
                report.update(
                    during_review=changed(report.pop("detached"), quiet()), requests=sent, summaries=dict(summaries),
                    status=fork._last_compression_status, compactions=fork.compression_count, threshold=fork.threshold_tokens,
                    window=fork.context_length, still_bound_to=fork.bound_session_id,
                    traceback="Traceback" in log.getvalue()[trace:],
                    loud=[line[:300] for line in lines if re.search(r" (WARNING|ERROR|CRITICAL) ", line)],
                    own=[line[:300] for line in lines if "lcm" in line.lower()],
                    outcome=[line[:300] for line in lines if "eview" in line][-3:],
                )
            view = turns(agent, view, "after0", "after1")
            view, _ = agent._compress_context(view, None, approx_tokens=200_000, force=True)
            view = turns(agent, view, "after2")
            quiet()
            report["state"] = chat_state(view)
            agent.close()
        else:
            agent = live_agent()
            view = turns(agent, transcript(), "late0", "late1")
            view, _ = agent._compress_context(view, None, approx_tokens=200_000, force=True)
            quiet()
            report["state"] = chat_state(view)
            agent.close()
    (home / f"{step}.log").write_text(log.getvalue())
    print(json.dumps(report))
""")


def run_probe(home, step, **extra):
    python, src = HERMES
    env = {"HOME": str(home.parent), "HERMES_HOME": str(home), "PATH": "/usr/bin:/bin", "TMPDIR": str(home.parent),
           "HERMES_DISABLE_LAZY_INSTALLS": "1", "PYTHONDONTWRITEBYTECODE": "1", **extra}
    run = subprocess.run([python, "-c", PROBE, step], cwd=src or None, env=env, capture_output=True, text=True, timeout=280,
                         check=False)
    assert run.returncode == 0, run.stderr[-6000:]
    return json.loads(run.stdout.strip().splitlines()[-1])


def make_home(path, window=70_000):
    (path / "home" / "plugins").mkdir(parents=True)
    home = path / "home"
    (home / "plugins" / "hermes-lcm-x").symlink_to(REPO_ROOT)
    (home / "config.yaml").write_text(
        "plugins:\n  enabled: [hermes-lcm-x]\n  load_timeout_seconds: 120\ncontext:\n  engine: lcm-x\n"
        f"model:\n  default: test/model\n  context_length: {window}\n"
        "memory:\n  memory_enabled: false\n  user_profile_enabled: false\nmodel_catalog:\n  enabled: false\n"
        # Hermes also ends a review after a number of tokens over all its calls; this one is to compact twice.
        "auxiliary:\n  background_review:\n    max_input_tokens: 0\n")
    return home


def quiet_and_written_nothing(review):
    """The fork had an engine of its own, which wrote nothing from the detach on and left no trace of a fault in the log."""
    assert review["own_engine"] and review["enabled"] is True, review
    # Before that, Hermes has started the fork under an id of its own: one lifecycle row, and nothing else.
    assert list(review["at_init"]) == ["lcm_lifecycle_state"] and len(review["at_init"]["lcm_lifecycle_state"]) == 1, review
    assert review["at_detach"] == review["during_review"] == {}, review
    assert review["still_bound_to"] == review["fork_engine"] != "chat", review
    assert not review["traceback"] and not [line for line in review["loud"] if "detach" in line or " hermes_plugins.hermes_lcm" in line], review
    assert sum("detached the engine" in line for line in review["own"]) == 1, review


def test_a_review_is_shortened_and_leaves_the_chat_as_it_was(tmp_path):
    homes = {step: make_home(tmp_path / step) for step in ("review", "none")}
    report = {step: run_probe(home, step) for step, home in homes.items()}
    after = {step: run_probe(home, "restart")["state"] for step, home in homes.items()}
    review = report["review"]
    print(json.dumps({k: v for k, v in review.items() if k != "state"}, indent=1))
    quiet_and_written_nothing(review)
    # Hermes' own compressor did it, at least twice, and the review read all its files and came to its end.
    sizes = [request["tokens"] for request in review["requests"]]
    assert review["status"] == "host_fallback" and review["compactions"] >= 2, review
    assert sum(now < before for before, now in zip(sizes, sizes[1:])) >= 2 and max(sizes) < review["window"], review
    assert len(sizes) == 10 and "text_response" in review["outcome"][0], review
    # What it had read before stands in Hermes' summary, which reaches the model; the list is not just cut.
    first_shorter = next(n for n, (before, now) in enumerate(zip(sizes, sizes[1:]), 1) if now < before)
    assert [request["summary"] for request in review["requests"]] == [n >= first_shorter for n in range(10)], review
    # The chat goes on with two turns, a compaction, another turn, a restart, more turns and another compaction.
    for with_review, without in ((review["state"], report["none"]["state"]), (after["review"], after["none"])):
        fork = [row for row in with_review["chats"] if row[0] == review["fork_engine"]]
        assert fork == [[review["fork_engine"], review["fork_engine"], None, 0, 0]], fork
        with_review["chats"].remove(fork[0])
        assert with_review == without
    assert len(after["none"]["rows"]) > len(report["none"]["state"]["rows"]) and after["none"]["nodes"], after["none"]


def test_a_review_goes_on_when_the_server_takes_less_than_hermes_knows(tmp_path):
    """The server names a smaller window in its refusal. Hermes hands it to the engine and has the list shortened."""
    review = run_probe(make_home(tmp_path, window=128_000), "review", PROBE_SERVER_LIMIT="66000", PROBE_MORE="38")
    print(json.dumps({k: v for k, v in review.items() if k != "state"}, indent=1))
    quiet_and_written_nothing(review)
    assert [request["refused"] for request in review["requests"]] == [True] + [False] * 10, review
    assert review["window"] == 66_000 and "text_response" in review["outcome"][0], review
