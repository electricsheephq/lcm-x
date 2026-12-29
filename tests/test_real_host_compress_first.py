"""#3550 through a real Hermes gateway: ``/compress``, or the clean-up before a turn, is the first thing LCM-X sees of a chat.

Hermes builds the helper agent, runs the compaction, commits it and writes the reply; then the chat's own agent takes a turn.
Only the models are played. LCM-X is loaded by the real plugin manager at its shipped settings.
"""

import json
import subprocess
import textwrap

import pytest

from tests.test_real_host_bypass_cooldown_wire import HERMES, REPO_ROOT

pytestmark = pytest.mark.skipif(HERMES is None, reason="no real Hermes runtime available")

PROBE = textwrap.dedent(r"""
    import asyncio, io, json, logging, os, re, socket, sqlite3, sys, time
    from pathlib import Path
    from types import SimpleNamespace as NS
    from unittest.mock import MagicMock, patch

    def blocked(*args, **kwargs):
        raise OSError("network blocked by probe")

    socket.socket.connect = socket.create_connection = socket.getaddrinfo = blocked
    log = io.StringIO()
    logging.basicConfig(stream=log, level=logging.INFO, force=True)
    path, turns, wait, home = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), Path(os.environ["HERMES_HOME"])
    mid = os.environ.get("PROBE_MID", "")  # "turn": the person writes while the helper works; "refused": Hermes drops its result
    from hermes_cli import plugins
    plugins.discover_plugins(force=True)
    from agent import auxiliary_client, context_compressor, title_generator
    from gateway.run import GatewayRunner
    from gateway.run_turn_hygiene import GatewayTurnHygieneMixin
    from gateway.slash_commands_session import GatewaySessionCommandsMixin
    from gateway.config import Platform
    from persistence.conversation.messages import ConversationRequest, NewMessage
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent

    chat, key = "chat", "agent:main:telegram:dm:777"
    runtime = {"api_key": "synthetic-key", "base_url": "https://provider.invalid/v1", "provider": "custom"}
    summaries = []

    def model(*args, **kwargs):  # the summary model, for LCM-X and for Hermes' own compressor
        text = "The user and the assistant went through the records.\nExpand for details about: the records"
        asked = json.dumps(kwargs.get("messages"), default=str)
        if kwargs.get("task") == "compression":
            summaries.append(len(asked))
            time.sleep(wait)
        if nonce := re.search(r'<lcm-summary nonce=\\"([0-9a-f]+)\\">', asked):
            text = f'<lcm-summary nonce="{nonce[1]}">\n{text}\n</lcm-summary>'
        return NS(choices=[NS(message=NS(content=text, tool_calls=None), finish_reason="stop")], model="aux", usage=None)

    auxiliary_client.call_llm = context_compressor.call_llm = title_generator.call_llm = model

    if mid == "refused":
        from agent import conversation_compression
        fences, engine_class = [], sys.modules["hermes_plugins.hermes_lcm_x.engine"].LCMEngine
        make_fence, lcm_compress = conversation_compression.CompressionCommitFence.__init__, engine_class.compress

        def fence(self, *args, **kwargs):
            make_fence(self, *args, **kwargs)
            fences.append(self)

        def compress(self, *args, **kwargs):  # LCM-X is done, and then the person sends /stop or the time runs out
            result = lcm_compress(self, *args, **kwargs)
            if not refused:  # only the helper's
                refused.extend(one.try_cancel_before_commit() for one in fences)
            return result

        refused = []
        conversation_compression.CompressionCommitFence.__init__, engine_class.compress = fence, compress

    def text(tag):
        return f"[{tag}] " + "amber birch cedar delta elm fjord granite harbor " * 20

    async def aio(value=None):
        return value

    class Sessions:
        def __getattr__(self, name):  # the route of the chat: it moves nowhere in this test
            return lambda *args, **kwargs: aio(True)

    workers = []

    class Runner(GatewaySessionCommandsMixin, GatewayTurnHygieneMixin):
        persistence, async_session_store, session_store = None, Sessions(), MagicMock()
        _HygieneSettings, _HygienePlan = GatewayRunner._HygieneSettings, GatewayRunner._HygienePlan
        _HygieneAttempt = GatewayRunner._HygieneAttempt

        def _session_key_for_source(self, source):
            return key

        def _resolve_session_agent_runtime(self, **kwargs):
            return "test/model", dict(runtime)

        def _resolve_session_reasoning_config(self, **kwargs):
            return None

        def _cached_agent_for(self, *args, **kwargs):
            return None

        def _evict_cached_agent(self, session_key):
            pass

        def _track_deferred_agent_worker(self, future, *args):
            workers.append(future)

        def _defer_agent_cleanup_until_future_done(self, future, agent, **kwargs):
            future.add_done_callback(lambda _: agent.close())

        def _event_thread_metadata(self, *args):
            return None

        def _delivery_adapter_for(self, source):
            return None

        def _session_has_compression_in_flight(self, session_key):
            return aio(False)

        async def _run_in_executor_with_context(self, func, *args):
            return await asyncio.to_thread(func, *args)

        async def _cleanup_agent_resources_off_loop(self, agent, **kwargs):
            await asyncio.to_thread(agent.close)

    def live_agent(session, conversation=key):
        with patch("agent.process_bootstrap.OpenAI"):
            agent = AIAgent(**runtime, model="test/model", quiet_mode=True, skip_context_files=True, skip_memory=True,
                            enabled_toolsets=["todo"], platform=surface, gateway_session_key=conversation,
                            session_id=session, persistence=store)
        agent.client, agent.save_trajectories = MagicMock(), False
        agent._compression_feasibility_checked = True

        def reply(*args, **kwargs):
            from openai.types.chat import ChatCompletion
            asked = re.findall(r"\[u-(\w+)\]", json.dumps(kwargs.get("messages"), default=str))
            return ChatCompletion.model_validate({
                "id": "r", "model": "test/model", "created": 0, "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": text("a-" + asked[-1])}}],
                "usage": {"prompt_tokens": 9000, "completion_tokens": 10, "total_tokens": 9010}})

        agent.client.chat.completions.create.side_effect = reply
        assert agent.context_compressor.name == "lcm-x"
        return agent

    def transcript(session):
        rows = store.messages.read_conversation(session, ConversationRequest(include_lineage=False))
        return [row.as_openai_message() for row in rows]

    def stored(*sessions):
        db = sqlite3.connect(f"file:{home / 'lcm.db'}?mode=ro", uri=True)
        try:
            marks = ",".join("?" * len(sessions))
            rows = db.execute(f"SELECT content, source FROM messages WHERE session_id IN ({marks}) ORDER BY store_id",
                              sessions).fetchall()
            nodes = db.execute(f"SELECT count(*) FROM summary_nodes WHERE session_id IN ({marks})", sessions).fetchone()[0]
            chats = db.execute("SELECT conversation_id, current_session_id FROM lcm_lifecycle_state").fetchall()
            tags = [m.group(1) for content, _ in rows for m in re.finditer(r"\[([ua]-?\w+)\]", content or "")]
            return {"rows": len(rows), "tags": tags, "sources": sorted({s for _, s in rows}), "nodes": nodes, "chats": chats}
        finally:
            db.close()

    surface = os.environ.get("PROBE_SURFACE", "telegram")

    def turn(tag, session):  # the chat's own agent
        agent = live_agent(session)
        return agent, agent.run_conversation(user_message=text(tag), conversation_history=transcript(session), task_id=session)

    async def beside(work):  # Hermes holds a turn for 10 seconds, then it goes on beside the clean-up; /compress holds none
        work = asyncio.ensure_future(work)
        if mid == "turn" and path == "cleanup":
            await work
        while mid == "turn" and not summaries:
            await asyncio.sleep(0.05)
        if mid == "turn":
            busy.append(any(not worker.done() for worker in workers) if path == "cleanup" else not work.done())
            agent, _ = await asyncio.to_thread(turn, "u-mid", chat)
            wanted.extend(("u-mid", "a-mid"))
        result = await work
        await asyncio.gather(*workers, return_exceptions=True)
        if mid == "turn":  # Hermes keeps the agent between two turns, and builds a new one after the helper's commit
            await asyncio.to_thread(agent.close)
        return result

    busy = []
    with open_persistence(profile_scope(), eager=True) as store:
        Runner.persistence = store
        wanted = []
        def fill(session, parent=None):
            store.sessions.create(NewSession(session_id=session, source="telegram", model="test/model",
                                             **({"parent_session_id": parent} if parent else {})))
            now = time.time() - 86400
            for i in range(turns):
                for role, tag in (("user", f"u{i}"), ("assistant", f"a{i}")):
                    store.messages.append(session, NewMessage.from_live(
                        {"role": role, "content": text(tag), "timestamp": now + 10 * i + (role == "assistant")}))
                    if session == chat:
                        wanted.append(tag)
        source = NS(platform=Platform.TELEGRAM, chat_id="777", chat_type="dm", thread_id=None, profile=None, user_id="777")
        if path == "branch":  # /branch copies the messages of a chat that LCM-X knows into a new one
            fill("parent")
            parent = live_agent("parent", key)
            parent.run_conversation(user_message=text("u-old"), conversation_history=transcript("parent"), task_id="parent")
            parent.close()
            fill(chat, "parent")
        else:
            fill(chat)
        with sqlite3.connect(home / "state.db") as db:  # as Hermes' gateway keeps the row of a chat
            db.execute("UPDATE sessions SET session_key = ?, source = ?, created_source = ? WHERE id = ?",
                       (key, "telegram" if surface == "telegram" else "local", surface, chat))
        entry = NS(session_id=chat, session_key=key, last_prompt_tokens=0)
        runner, before = Runner(), transcript(chat)
        reply, started = None, time.monotonic()
        if path == "cleanup":
            if len(before) < 5000:  # 85% of the window: the provider's last count says so
                entry.last_prompt_tokens = 250_000
            with patch("agent.model_metadata.get_model_context_length_async", lambda *a, **k: aio(256_000)):
                after = asyncio.run(beside(runner._hmwa_run_session_hygiene(NS(text="And now?"), source, entry, key, before, key, 1)))
                after = transcript(chat) if mid == "turn" else after
        else:
            from agent.conversation_compression_manual import parse_compress_args
            outcome = asyncio.run(beside(runner._run_manual_compression_outcome(
                source, entry, before, parse_compress_args(""))))
            reply, after = outcome.text, transcript(entry.session_id)
        assert mid == "refused" or "auto-compress failed" not in log.getvalue(), log.getvalue()[-3000:]  # Hermes hides a failed clean-up
        took, first, trace = time.monotonic() - started, stored(chat, entry.session_id), log.getvalue()
        made = len(summaries)
        live, result = turn("u-new", entry.session_id)
        then, list_now = stored(chat, entry.session_id), result["messages"]
        for i in range(turns):  # the chat goes on until its own agent compacts it too
            list_now += [{"role": role, "content": text(f"{role[0]}{turns + i}"), "timestamp": time.time()}
                         for role in ("user", "assistant")]
        live.context_compressor.ingest(list_now)
        live._session_messages = list_now
        again, _ = live._compress_context(list_now, None, approx_tokens=200_000, force=True)
        live.close()
        print(json.dumps({
            "reply": reply, "answer": result.get("final_response", "")[:7], "seconds": round(took, 2), "summaries": made,
            "messages": [len(before), len(after)], "session": entry.session_id, "wanted": wanted, "first": first,
            "then": then, "last": stored(chat, live.session_id), "again": [len(list_now), len(again)],
            "summary_in_list": "went through the records" in json.dumps(after, default=str),
            "busy": busy, "refused": refused if mid == "refused" else [],
            "errors": [line[:400] for line in trace.splitlines() if "hermes_lcm" in line and re.search("(?i)error|failed|refus", line)],
            "stops": re.findall(r"LCM compaction stop: reason=(\S+) leaves=(\d+)", trace),
            "stepped_aside": len(re.findall("reclassified session|reason=host_fallback|LCM session skipped", trace)),
        }))
        (home / "probe.log").write_text(log.getvalue())
""")


def make_home(tmp_path):
    home = tmp_path / "home"
    (home / "plugins").mkdir(parents=True)
    (home / "plugins" / "hermes-lcm-x").symlink_to(REPO_ROOT)
    (home / "config.yaml").write_text(
        "plugins:\n  enabled: [hermes-lcm-x]\ncontext:\n  engine: lcm-x\n"
        "model:\n  default: test/model\n  context_length: 256000\n"
        "memory:\n  memory_enabled: false\n  user_profile_enabled: false\nmodel_catalog:\n  enabled: false\n")
    return home


def play(tmp_path, path, turns, wait=0, **extra):
    home = make_home(tmp_path)
    python, src = HERMES
    env = {"HOME": str(tmp_path), "HERMES_HOME": str(home), "PATH": "/usr/bin:/bin", "TMPDIR": str(tmp_path),
           "HERMES_DISABLE_LAZY_INSTALLS": "1", "PYTHONDONTWRITEBYTECODE": "1", **extra}
    run = subprocess.run([python, "-c", PROBE, path, str(turns), str(wait)], cwd=src or None, env=env,
                         capture_output=True, text=True, timeout=300, check=False)
    assert run.returncode == 0, run.stderr[-6000:]
    return json.loads(run.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("path", ["old-chat", "branch", "cleanup"])
def test_the_first_compaction_of_a_chat_stores_it_and_is_lcms_own(tmp_path, path):
    report = play(tmp_path, path, 80)
    print({k: v for k, v in report.items() if k != "wanted"} | {
        when: {**report[when], "tags": len(report[when]["tags"])} for when in ("first", "then", "last")})
    assert report["stepped_aside"] == 0, report
    assert report["first"]["tags"] == report["wanted"], report
    assert report["first"]["nodes"] > 0 and report["summary_in_list"], report
    assert report["messages"][1] < report["messages"][0], report
    # The chat's own agent goes on: every message is stored once, in the same chat.
    assert report["answer"] == "[a-new]", report
    assert report["then"]["tags"] == [*report["wanted"], "u-new", "a-new"], report
    more = [f"{who}{i}" for i in range(80, 160) for who in "ua"]
    assert report["last"]["tags"] == [*report["wanted"], "u-new", "a-new", *more], report
    assert report["again"][1] < report["again"][0] and report["last"]["nodes"] > report["first"]["nodes"], report


@pytest.mark.parametrize("path,mid,wait", [("cleanup", "turn", 12), ("old-chat", "turn", 5), ("cleanup", "refused", 0),
                                           ("old-chat", "refused", 0)])
def test_the_chat_goes_on_beside_or_without_the_helper(tmp_path, path, mid, wait):
    """The helper has an engine of its own. Its work must fit when the chat went on meanwhile, or when Hermes drops it."""
    report = play(tmp_path, path, 80, wait, PROBE_MID=mid)
    print({k: v for k, v in report.items() if k != "wanted"} | {
        when: {**report[when], "tags": len(report[when]["tags"])} for when in ("first", "then", "last")})
    assert report["stepped_aside"] == 0, report
    assert report["busy"] == [True] if mid == "turn" else True in report["refused"], report
    if mid == "turn":  # the turn does not cost the helper its result
        assert report["messages"][1] < report["messages"][0] and report["first"]["nodes"] > 0, report
    more = [f"{who}{i}" for i in range(80, 160) for who in "ua"]
    for when, wanted in (("first", []), ("then", ["u-new", "a-new"]), ("last", ["u-new", "a-new", *more])):
        assert sorted(report[when]["tags"]) == sorted([*report["wanted"], *wanted]), (when, report)
    assert report["again"][1] < report["again"][0] and report["last"]["nodes"] > 0, report


@pytest.mark.parametrize("path,surface", [("old-chat", "telegram"), ("cleanup", "telegram"), ("cleanup", "desktop")])
def test_a_chat_that_the_person_excluded_stays_out(tmp_path, path, surface):
    """The clean-up's helper names no platform (Hermes says "cli" then), so the chat's own is read from Hermes."""
    report = play(tmp_path, path, 80, LCM_IGNORE_SESSION_PATTERNS=surface, PROBE_SURFACE=surface)
    assert report["first"]["rows"] == report["then"]["rows"] == report["last"]["rows"] == 0, report
    assert report["messages"][1] < report["messages"][0], report  # Hermes' own compressor serves it, as before


WHO_IT_WAS = PROBE.split("\nbusy = []\n")[0] + textwrap.dedent(r"""
    def seen():
        db = sqlite3.connect(f"file:{home / 'lcm.db'}?mode=ro", uri=True)
        try:
            note = db.execute("SELECT value FROM metadata WHERE key = ?", (f"session_began:{chat}",)).fetchone()
            rows = db.execute("SELECT DISTINCT source FROM messages WHERE conversation_id = ? ORDER BY source", (key,)).fetchall()
            return {"note": note and json.loads(note[0]), "sources": [source for source, in rows]}
        finally:
            db.close()

    report = {}
    with open_persistence(profile_scope(), eager=True) as store:
        Runner.persistence = store
        if path == "begin":
            store.sessions.create(NewSession(session_id=chat, source="telegram", model="test/model"))
            with sqlite3.connect(home / "state.db") as db:
                db.execute("UPDATE sessions SET session_key = ?, source = 'telegram', created_source = 'telegram' WHERE id = ?", (key, chat))
            turn("u-group", chat)[0].close()
            for i in range(80):  # what /stop left behind: in Hermes' database, and not yet stored by LCM-X
                for role, tag in (("user", f"u{i}"), ("assistant", f"a{i}")):
                    store.messages.append(chat, NewMessage.from_live({"role": role, "content": text(tag), "timestamp": time.time()}))
        elif path == "clean-up":  # a new process, and the first agent of this chat in it is the clean-up's
            engine = sys.modules["hermes_plugins.hermes_lcm_x.engine"].LCMEngine
            source = NS(platform=Platform.TELEGRAM, chat_id="777", chat_type="dm", thread_id=None, profile=None, user_id="777")
            entry, before = NS(session_id=chat, session_key=key, last_prompt_tokens=250_000), transcript(chat)
            starts, start = [], engine.on_session_start

            def heard(self, session_id, **kwargs):
                starts.append([kwargs.get("platform"), kwargs.get("conversation_id"), self._delegate_child_agent(session_id).platform])
                return start(self, session_id, **kwargs)

            async def clean_up():
                await Runner()._hmwa_run_session_hygiene(NS(text="And now?"), source, entry, key, before, key, 1)
                await asyncio.gather(*workers, return_exceptions=True)

            engine.on_session_start = heard
            with patch("agent.model_metadata.get_model_context_length_async", lambda *a, **k: aio(256_000)):
                asyncio.run(clean_up())
            report.update(first_start=starts[0], summaries=len(summaries))
        else:  # a program that makes its own agent for the session, as "cli" and without a conversation
            surface = "cli"
            agent = live_agent(chat, None)
            report["opened"] = seen()
            agent.run_conversation(user_message=text("u-home"), conversation_history=transcript(chat), task_id=chat)
            agent.close()
        report["after"], report["rows"] = seen(), stored(chat)["rows"]
        print(json.dumps(report))
""")


def test_the_clean_up_leaves_the_note_and_another_program_does_not(tmp_path):
    """#3280: LCM-X hears "cli" from both. The clean-up's agent (gateway/run_turn_hygiene.py) names no platform itself, and what it stores
    is the messenger's. Hermes' own terminal makes no agent, its turns run in the gateway (hermes_cli/gateway_agent.py)."""
    home, (python, src) = make_home(tmp_path), HERMES
    env = {"HOME": str(tmp_path), "HERMES_HOME": str(home), "PATH": "/usr/bin:/bin", "TMPDIR": str(tmp_path),
           "HERMES_DISABLE_LAZY_INSTALLS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    report = {}
    for step in ("begin", "clean-up", "program"):
        run = subprocess.run([python, "-c", WHO_IT_WAS, step, "0", "0"], cwd=src or None, env=env, capture_output=True, text=True,
                             timeout=300, check=False)
        assert run.returncode == 0, run.stderr[-6000:]
        report[step] = json.loads(run.stdout.strip().splitlines()[-1])
    print(report)
    here = {"note": "agent:main:telegram:dm:777", "sources": ["telegram"]}
    assert report["begin"]["after"] == here and report["begin"]["rows"] == 2, report
    assert report["clean-up"] == {"first_start": ["cli", None, None], "summaries": report["clean-up"]["summaries"], "after": here, "rows": 162}, report
    assert report["clean-up"]["summaries"] > 0, report
    assert report["program"]["opened"] == {**here, "note": ""}, report
    assert report["program"]["after"] == {"note": "", "sources": ["cli", "telegram"]}, report
