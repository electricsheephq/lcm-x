"""#4135 with the real API server of Hermes: a client sends its whole chat with each request, without a session header.

The server, the agent, its tools and the decision to compact are Hermes' own. Only the model is played, by a server on this
machine. LCM-X is loaded by the real plugin manager.
"""

import json
import subprocess
import textwrap

import pytest

from tests.test_real_host_bypass_cooldown_wire import HERMES, REPO_ROOT

pytestmark = pytest.mark.skipif(HERMES is None, reason="no real Hermes runtime available")

PROBE = textwrap.dedent(r"""
    import asyncio, json, os, random, re, socket, sqlite3, sys, threading, urllib.request
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from pathlib import Path
    try:
        import aiohttp
    except ImportError:
        print(json.dumps("no aiohttp")); sys.exit(0)

    look_up = socket.getaddrinfo
    def only_here(host, *args, **kwargs):
        if host not in ("models.example.com", "127.0.0.1", "localhost", None):
            raise OSError("network blocked by probe")
        return look_up("127.0.0.1" if host == "models.example.com" else host, *args, **kwargs)
    socket.getaddrinfo = only_here

    home, words, now = Path(os.environ["HERMES_HOME"]), int(sys.argv[1]), {"step": 0, "turn": ""}
    (home / "note.txt").write_text("a note\n")

    # A single word repeated thousands of times trips Hermes' repetition guard before post_llm_call.
    def padding(name):
        vocabulary = "amber birch cedar delta elm fjord garnet heron inlet juniper".split()
        return " ".join(random.Random(name).choices(vocabulary, k=words))

    class Model(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *args): pass
        def out(self, data, kind="application/json"):
            self.send_response(200); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(data)))
            self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            self.out(json.dumps({"object": "list", "data": [{"id": "test-model", "object": "model", "context_length": 64000}]}).encode())
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            asked, call = json.dumps(body["messages"]), None
            summary = ("what was said about reading the note and reporting its contents to the user on each request"
                       if streamed else "what was said")
            if nonce := re.search(r'<lcm-summary nonce=\\"([0-9a-f]+)\\">', asked):
                text = f'<lcm-summary nonce="{nonce[1]}">\n{summary}\nExpand for details about: it\n</lcm-summary>'
            elif not body.get("tools"):
                text = f"{summary}\nExpand for details about: it"
            else:
                now["step"] += 1
                if now["step"] == 1:
                    if streamed:
                        report["visible"].append("what was said" in asked and "answer p0" not in asked)
                    text = f"I look first, {now['turn']}."
                    if sys.argv[3] == "blanks":
                        text += "\n"
                    call = [{"id": f"call_{now['turn']}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": str(home / "note.txt")})}}]
                else:
                    text = f"answer {now['turn']} {padding(now['turn'])}".rstrip()
            usage = {"prompt_tokens": len(asked) // 4, "completion_tokens": 9, "total_tokens": len(asked) // 4 + 9}
            base = {"id": "r", "created": 0, "model": "test-model"}
            message, end = {"role": "assistant", "content": text, **({"tool_calls": call} if call else {})}, "tool_calls" if call else "stop"
            if not body.get("stream"):
                return self.out(json.dumps({**base, "object": "chat.completion", "usage": usage,
                                            "choices": [{"index": 0, "message": message, "finish_reason": end}]}).encode())
            if call:
                message["tool_calls"] = [{**call[0], "index": 0}]
            parts = [{"choices": [{"index": 0, "delta": message, "finish_reason": None}]},
                     {"choices": [{"index": 0, "delta": {}, "finish_reason": end}]}, {"choices": [], "usage": usage}]
            self.out("".join(f"data: {json.dumps({**base, 'object': 'chat.completion.chunk', **part})}\n\n" for part in parts).encode()
                     + b"data: [DONE]\n\n", "text/event-stream")

    models = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    models.daemon_threads = True
    threading.Thread(target=models.serve_forever, daemon=True).start()
    url = f"http://models.example.com:{models.server_address[1]}/v1"
    (home / "config.yaml").write_text(json.dumps({
        "plugins": {"enabled": ["hermes-lcm-x"], "load_timeout_seconds": 120}, "context": {"engine": "lcm-x"},
        "compression": {"enabled": True},
        "model": {"default": "test-model", "provider": "custom", "base_url": url, "api_key": "k", "api_mode": "chat_completions",
                  "context_length": 64000},
        "auxiliary": {"compression": {"provider": "custom", "base_url": url, "api_key": "k", "model": "test-model", "context_length": 64000},
                      "title_generation": {"enabled": False}},
        "memory": {"memory_enabled": False, "user_profile_enabled": False}, "model_catalog": {"enabled": False}}))
    from hermes_cli import plugins
    plugins.discover_plugins(force=True)
    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0)); port = free.getsockname()[1]
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    async def begin():
        adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"host": "127.0.0.1", "port": port, "key": "synthetic" * 8}))
        assert await adapter.connect(), adapter.fatal_error_message
    asyncio.run_coroutine_threadsafe(begin(), loop).result(60)

    def ask(chat, name, stream=False, question=None):
        now.update(step=0, turn=name)
        chat.append({"role": "user", "content": question or f"question {name}"})
        request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(
            {"model": "hermes-agent", "messages": chat, "stream": stream}).encode(),
            {"Content-Type": "application/json", "Authorization": "Bearer " + "synthetic" * 8})
        with urllib.request.urlopen(request, timeout=120) as reply:
            raw = reply.read().decode()
        text = ("".join(json.loads(line[6:])["choices"][0]["delta"].get("content") or "" for line in raw.splitlines()
                        if line.startswith("data: {") and '"choices"' in line) if stream else
                json.loads(raw)["choices"][0]["message"]["content"])
        chat.append({"role": "assistant", "content": text})

    def short(content):
        if words and content.startswith("answer "):
            answer, name, suffix = content.split(" ", 2)
            assert suffix == padding(name)
            return f"{answer} {name}"
        return content

    def stored(first):
        db = sqlite3.connect(f"file:{home / 'lcm.db'}?mode=ro", uri=True)
        try:
            session = db.execute("SELECT session_id FROM messages WHERE content = ? LIMIT 1", (first,)).fetchone()[0]
            return [short(content or "") if role != "tool" else "=" for role, content in db.execute(
                "SELECT role, content FROM messages WHERE session_id = ? ORDER BY store_id", (session,))], db.execute(
                "SELECT COUNT(*) FROM summary_nodes WHERE session_id = ?", (session,)).fetchone()[0]
        finally:
            db.close()

    plain, stream, report = [], [], {}
    streamed = sys.argv[3] in ("stream", "edit", "blanks")
    if streamed:
        report.update(coverage=[], visible=[])
    for n in range(int(sys.argv[2])):
        if n == 5 and sys.argv[3] == "edit":
            plain[3]["content"] = "changed"
        ask(plain, f"p{n}", stream=streamed)
        if streamed:
            with sqlite3.connect(f"file:{home / 'lcm.db'}?mode=ro", uri=True) as db:
                sources = db.execute("SELECT source_ids FROM summary_nodes WHERE source_type = 'messages'")
                report["coverage"].append(sorted(sid for (ids,) in sources for sid in json.loads(ids)))
    report["plain"] = stored("question p0")
    if not words:
        for n in range(4):
            ask(stream, f"s{n}", stream=True)
        report["stream"], report["shown"] = stored("question s0"), stream[1]["content"]
        plain[1]["content"] = "my own words"
        ask(plain, "e0"); ask(plain, "e1")
        report["edited"] = stored("question p0")
        other = plain[:2]
        ask(other, "o0", question="question p1"); ask(plain, "e2"); ask(other, "o1")
        report["branches"] = stored("question p0")
    print(json.dumps(report)); sys.stdout.flush()
    os._exit(0)
""")


def run_probe(tmp_path, words, turns, mode="plain"):
    home = tmp_path / "home"
    (home / "plugins").mkdir(parents=True)
    (home / "plugins" / "hermes-lcm-x").symlink_to(REPO_ROOT)
    python, src = HERMES
    env = {"HOME": str(tmp_path), "HERMES_HOME": str(home), "PATH": "/usr/bin:/bin", "TMPDIR": str(tmp_path),
           "HERMES_DISABLE_LAZY_INSTALLS": "1", "PYTHONDONTWRITEBYTECODE": "1", "LCM_EMBEDDINGS_ENABLED": "false"}
    if words:
        # Keep the chat short while exercising the host's own threshold and summary route.
        env.update(LCM_ABSOLUTE_THRESHOLD_TOKENS="22000", LCM_FRESH_TAIL_COUNT="4",
                   LCM_LEAF_CHUNK_TOKENS="12000" if mode in ("stream", "edit") else "4000")
    run = subprocess.run([python, "-c", PROBE, str(words), str(turns), mode], cwd=src or None, env=env,
                         capture_output=True, text=True, timeout=280, check=False)
    assert run.returncode == 0, run.stderr[-6000:]
    report = json.loads(run.stdout.strip().splitlines()[-1])
    if report == "no aiohttp":
        pytest.skip("this Hermes has no aiohttp, so no API server")
    return report


def turn(name, question=None):
    return [question or f"question {name}", f"I look first, {name}.", "=", f"answer {name}"]


def test_a_chat_over_the_api_is_stored_once(tmp_path):
    report = run_probe(tmp_path, 0, 4)
    plain = [text for n in range(4) for text in turn(f"p{n}")]
    assert report["plain"] == [plain, 0]
    assert report["shown"].split() == "I look first, s0. answer s0".split()  # the client sees the turn's texts as one
    assert report["stream"] == [[text for n in range(4) for text in turn(f"s{n}")], 0]
    edited = [*plain, "my own words", *turn("e0"), *turn("e1")]
    assert report["edited"] == [edited, 0]
    assert report["branches"] == [[*edited, *turn("o0", "question p1"), *turn("e2"), *turn("o1")], 0]


def test_what_was_compacted_does_not_come_again(tmp_path):
    report = run_probe(tmp_path, 3600, 8)
    rows, summaries = report["plain"]
    assert summaries >= 2
    assert rows == [text for n in range(8) for text in turn(f"p{n}")]


def test_a_streamed_chat_keeps_compacting(tmp_path):
    report = run_probe(tmp_path, 3600, 10, "stream")
    rows, summaries = report["plain"]
    # The client resends everything. Reusing an earlier summary counts only if it reaches the model.
    assert report["visible"][-3:] == [True] * 3
    assert summaries >= 2
    for ids in report["coverage"]:
        assert ids == list(range(1, len(ids) + 1))
        # A partial answer may stay in view. A call and its result still share a leaf boundary.
        assert len(ids) % 4 != 2
    sizes = [len(ids) for ids in report["coverage"]]
    assert sizes == sorted(sizes) and sizes[-1] >= 24  # of 40: it goes on behind the first summaries
    assert rows == [text for n in range(10) for text in turn(f"p{n}")]


def test_an_early_edit_keeps_the_summary_in_the_model_prompt(tmp_path):
    report = run_probe(tmp_path, 3600, 10, "edit")
    assert report["visible"][-3:] == [True] * 3
    assert len(report["plain"][0]) == 41


def test_a_newline_before_a_call_adds_no_copy(tmp_path):
    report = run_probe(tmp_path, 10, 3, "blanks")
    assert report["plain"][0] == [text for n in range(3) for text in turn(f"p{n}")]
