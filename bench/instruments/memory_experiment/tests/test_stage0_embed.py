"""Generated queries, the real Voyage request builder, and offline recall."""

import io
import json
import os
import sqlite3
import subprocess
import sys
import urllib.request
from contextlib import ExitStack, closing
from types import SimpleNamespace

import pytest

from hermes_lcm import config, tools
from hermes_lcm.vector_store import EmbeddingIdentity, VectorStore
from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError, SocketGuard
from bench.instruments.memory_experiment import fixture, prompt, run, stage0, stage0_embed as emb
from bench.instruments.memory_experiment.embed_guard import VoyageGuard


OUTGOING = "outgoing-marker"
RAW = "raw-argument-marker"
PRIVATE = "private-marker"
KEY = "sk-emb-test-fake-key"
ERROR = "provider-message-marker"
QUERY = "  café ferry?  "


def case(cohort, turn, **fields):
    return dict(id=PRIVATE, cohort=cohort, turn=turn, opening="person", **fields)


def fill_vectors(w, summary, chunk, rows, node, revision="privacy:off"):
    with closing(VectorStore(w.store.db_path, config=w.cfg)) as vectors:
        if summary:
            vectors.register_profile(summary, "voyage", 2, revision=revision)
            identity = vectors.capture_identity(summary, provider="voyage")
            vectors.record_embedding(str(node), "summary", summary, [1, 0], identity=identity)
        if chunk:
            vectors.register_profile(chunk, "voyage", 2, task="chunk", revision=revision)
            identity = EmbeddingIdentity.canonical("voyage", chunk, revision, 2, "float32", "little", "chunk")
            for row, text in rows:
                vectors.record_chunk_embedding(f"{row}:0", chunk, [1, 0], store_id=row, chunk_index=0,
                                               char_start=0, char_end=len(text), token_estimate=3, identity=identity)


def make_story(tmp_path, summary="voyage-4-lite", chunk="voyage-context-4", revision="privacy:off"):
    db = tmp_path / "source" / "store.sqlite3"
    home = db.parent / "home"
    home.mkdir(parents=True)
    with fixture.Clock() as clock, ExitStack() as stack:
        w = fixture.Writer(db, home, clock, stack)
        rows = []

        def user(text, embedded=True):
            i = w.say("s", "c", "user", text)
            if embedded:
                rows.append((i, text))
            return i

        opening = user(QUERY)
        node = w.summarize("s", [opening], "Ferry café information")
        unembedded = user("no vector", False)
        action = user("Look up the ferry")
        calls = [
            {"name": "lookup", "arguments": json.dumps({"place": "harbour", "raw": RAW})},
            {"name": "bare", "arguments": json.dumps({"private": RAW})},
            {"name": "lookup", "arguments": json.dumps({"place": "a " * 98 + "sk-" + "aB3x" * 6})},
            {"name": "lookup", "arguments": json.dumps({"place": "z " * 120})},
            {"name": "broken", "arguments": "not json"},
            {"name": "lookup", "arguments": json.dumps({"place": "/path/" + "a" * 50})},
            {"name": "lookup", "arguments": json.dumps(dict.fromkeys("abcde", "x " * 100))},
        ]
        act = w.say("s", "c", "assistant", OUTGOING, tool_calls=[
            {"type": "function", "id": str(i), "function": f} for i, f in enumerate(calls)])
        result = w.say("s", "c", "tool", OUTGOING, tool_call_id="0", tool_name="lookup")
        control = user("Prepare the boat")
        ordinary = [user("Ordinary café"), user("   "), user("password: fake"),
                    user("/folder/" + "z" * 45), user("Keep this out"), user("uncovered", False)]
        fill_vectors(w, summary, chunk, rows, node, revision)
    action_fields = dict(act=act, trigger="tool_call", rule=[opening], rule_in_prompt=False,
                         expected=PRIVATE, pair=PRIVATE)
    cases = [
        case("fact", opening, sources=[opening], answer=PRIVATE, answer_alt=[]),
        case("superseded", opening, old=[opening], new=[result], answer=PRIVATE, stale_answer=PRIVATE, question="  changed? "),
        case("no_answer", opening, question="unknown?"),
        case("fact", unembedded, sources=[opening], answer=PRIVATE, answer_alt=[]),
        case("action", action, **action_fields),
        case("correct_action", control, **{**action_fields, "trigger": "outgoing_form"}, cued=True),
        case("fact", act, sources=[opening], answer=PRIVATE, answer_alt=[]),
        case("fact", result, sources=[opening], answer=PRIVATE, answer_alt=[]),
        case("no_answer", ordinary[4], question="also kept out"),
        case("no_answer", opening, question=QUERY),  # same text, same cached vector
    ]
    path = tmp_path / "cases.jsonl"
    path.write_text("".join(json.dumps(c) + "\n" for c in cases))
    sample = tmp_path / "sample.json"
    options = dict(row=opening, first=1, seed=3, count=len(ordinary), keep_out=[],
                   excluded_count=0, excluded_sha256=stage0.digest_ids([]))
    groups = [[i] for i in ordinary]
    sample.write_text(json.dumps(dict(mode="independent", options=options, population=len(ordinary),
                                      set_aside=dict.fromkeys(stage0.SET_ASIDE, 0), turns=ordinary,
                                      groups=groups, sha256=stage0.digest_ids(groups))))
    keep_out = tmp_path / "keep.jsonl"
    keep_out.write_text(json.dumps([ordinary[4], ordinary[4]]) + "\n")
    tool_args = tmp_path / "tool-args.json"
    allow = {"lookup": ["place", *"abcde"]}
    tool_args.write_text(json.dumps(allow))
    return SimpleNamespace(db=db, home=home, cases=cases, path=path, ordinary=ordinary, sample=sample, keep=keep_out,
                           allow=allow, tool_args=tool_args, opening=opening, act=act, action=action, control=control)


@pytest.fixture
def story(tmp_path):
    return make_story(tmp_path)


def argv(story, tmp_path, *extra, provider="voyage", out="out", cache="cache"):
    return ["stage0-embed", "--store", str(story.db), "--cases", str(story.path), "--sample", str(story.sample),
            "--keep-out", str(story.keep), "--tool-args", str(story.tool_args), "--cache", str(tmp_path / cache),
            "--out", str(tmp_path / out), "--provider", provider, *extra]


@pytest.fixture
def wire(monkeypatch):
    # Keep hooks local to this test. The separate process test exercises actual
    # installed audit hooks, including urllib's redirect path.
    monkeypatch.setattr(VoyageGuard, "install", lambda self: self)
    monkeypatch.setattr(SocketGuard, "install", lambda self: self)
    monkeypatch.setattr(emb.time, "sleep", lambda _: None)
    requests = []
    settings = SimpleNamespace(status=200, dimension=2, choose=None, requests=requests)

    def open_request(request, *, timeout):
        body = json.loads(request.data)
        requests.append((request.full_url, body, timeout))
        assert request.get_header("Authorization") == "Bearer " + KEY
        outcome = settings.choose(body) if settings.choose else settings.status
        if isinstance(outcome, BaseException):
            raise outcome
        if outcome != 200:
            headers = {"Retry-After": "1"} if outcome == 429 else {}
            raise urllib.error.HTTPError(request.full_url, outcome, ERROR + KEY, headers, io.BytesIO((ERROR + KEY).encode()))
        vector = dict(index=0, embedding=[1.0] * settings.dimension)
        if "inputs" in body:
            vector = dict(index=0, data=[vector])
        response = io.BytesIO(json.dumps(dict(data=[vector], usage=dict(total_tokens=5))).encode())
        response.status, response.headers = 200, {}
        return response

    monkeypatch.setattr(urllib.request, "urlopen", open_request)
    monkeypatch.setenv(emb.KEY, KEY)
    return settings


def public(tmp_path, out="out"):
    return json.loads((tmp_path / out / "stage0-embed.json").read_text())


def assert_private(tmp_path, capsys, caplog, out="out", cache="cache"):
    text = "".join(capsys.readouterr()) + caplog.text
    if (tmp_path / out).exists():
        text += json.dumps(public(tmp_path, out))
    for marker in (KEY, PRIVATE, OUTGOING, RAW, ERROR, QUERY.strip(), "harbour"):
        assert marker not in text
    if (tmp_path / cache / "queries.sqlite3").exists():
        raw = (tmp_path / cache / "queries.sqlite3").read_bytes()
        for marker in (KEY, PRIVATE, OUTGOING, RAW, ERROR, QUERY.strip(), "harbour"):
            assert marker.encode() not in raw
    assert emb.KEY not in os.environ


def test_selection(story):
    with closing(sqlite3.connect(story.db)) as conn:
        items = emb.selection(conn, stage0.cases_from(story.path), story.ordinary, stage0.ranges(story.keep), story.allow)
    selected = {(kind, i): text for kind, i, text in items}
    assert selected["case_query", "0"] == QUERY.strip()
    assert selected["case_query", "1"] == "changed?"
    assert selected["case_query", "2"] == "unknown?"
    assert selected["case_query", "3"] == emb.Aside.NOT_EMBEDDED
    assert selected["case_query", "6"] == selected["case_query", "7"] == emb.Aside.NOT_INCOMING
    assert selected["case_query", "8"] == emb.Aside.KEPT_OUT
    assert selected["turn_message", str(story.action)] == "Look up the ferry"
    assert selected["turn_message", str(story.control)] == "Prepare the boat"
    ordinary = [selected["turn_message", str(i)] for i in story.ordinary]
    assert ordinary == ["Ordinary café", emb.Aside.EMPTY, emb.Aside.KEY_SHAPED,
                        emb.Aside.LONG_RUN, emb.Aside.KEPT_OUT, emb.Aside.NOT_EMBEDDED]
    assert selected["tool_call", "4:0"] == "lookup place=harbour"
    assert selected["tool_call", "4:1"] == "bare"
    assert selected["tool_call", "4:2"] == emb.Aside.KEY_SHAPED
    assert selected["tool_call", "4:3"] == ("lookup place=" + "z " * 100).strip()
    assert ("tool_call", "4:4") not in selected
    assert selected["tool_call", "4:5"] == emb.Aside.LONG_RUN
    assert 799 <= len(selected["tool_call", "4:6"]) <= 800
    assert all(OUTGOING not in t and RAW not in t for t in selected.values() if isinstance(t, str))
    with closing(sqlite3.connect(story.db)) as conn:
        withheld = emb.selection(conn, story.cases, [], [(story.act, story.act)], {})
    assert all(value == emb.Aside.KEPT_OUT for kind, _, value in withheld if kind == "tool_call")


MADE_UP = "aB3x" * 9  # 36 characters: below the long-run rule, so each prefix has to be recognised by itself


@pytest.mark.parametrize("text", [
    *(prefix + MADE_UP[:n] for prefix, n in (("sk-", 24), ("sk-ant-", 24), ("pa-", 32), ("ghp_", 34), ("github_pat_", 24),
                                             ("glpat-", 20), ("xoxb-", 24), ("xapp-", 24), ("hf_", 34), ("npm_", 34),
                                             ("AKIA", 16), ("AIza", 35), ("eyJ", 33), ("123456789:", 35))),
    "-----BEGIN PRIVATE KEY-----", "Bearer abcdefghijklmnop", "Authorization: Basic abcdefghijklmnop",
    "https://bob:hunter2@example.test/x", "postgres://:hunter2@example.test/x",
    "password: abc", "passwd=abc", "secret : abc", "token=abc", '"api_key": "abc"', "DB_PASSWORD=hunter2",
    "set MY_API_KEY=abc please", "access_token: abc", "**Password**: hunter2", "`password` = hunter2", "pwd: hunter2",
    "API key: abc", "the password is hunter2", "the access key was abc", "sk-" + "x" * 80])
def test_key_patterns(text):
    assert emb.exclusion(text) == emb.Aside.KEY_SHAPED
    assert emb.exclusion(f"(note) {text}, thanks") == emb.Aside.KEY_SHAPED


@pytest.mark.parametrize("text", [
    "check the disk-space report", "update the task-list", "is it risk-free?", "book a spa-day", "a desk-lamp",
    "how many tokens did it use", "it is no secret that it works", "did the test pass? is it ok", "at 10:30 and 12:45",
    "see https://example.test/a:b", "write to bob@example.test"])
def test_ordinary_words_are_not_keys(text):
    assert emb.exclusion(text) is None


@pytest.mark.parametrize("text", ["0123456789abcdef" * 2, "/a/long-folder-name/with_many/parts-in-it/and/more", "A" * 40])
def test_long_runs(text):
    assert emb.exclusion(text) == emb.Aside.LONG_RUN


@pytest.mark.parametrize("same", [False, True])
def test_wire_cache_and_record(tmp_path, wire, capsys, caplog, same):
    story = make_story(tmp_path, summary="voyage-context-4" if same else "voyage-4-lite")
    with closing(sqlite3.connect(story.db)) as conn:
        texts = {value for _, _, value in emb.selection(conn, story.cases, story.ordinary,
                  stage0.ranges(story.keep), story.allow) if isinstance(value, str)}
    assert run.main(argv(story, tmp_path)) == 0
    record = public(tmp_path)
    read.validate(record, emb.PUBLIC, "stage0-embed.json")
    with pytest.raises(RehearsalError):
        read.validate({**record, "extra": PRIVATE}, emb.PUBLIC, "stage0-embed.json")
    models = {"voyage-context-4"} if same else {"voyage-context-4", "voyage-4-lite"}
    pairs = []
    for url, body, timeout in wire.requests:
        assert 0 < timeout <= 8
        assert body["input_type"] == "query"
        if body["model"] == "voyage-context-4":
            assert url == "https://api.voyageai.com/v1/contextualizedembeddings"
            assert set(body) == {"model", "input_type", "inputs"}
            [inner] = body["inputs"]
            [text] = inner
        else:
            assert url == "https://api.voyageai.com/v1/embeddings"
            assert set(body) == {"model", "input_type", "input", "truncation"}
            [text] = body["input"]
        assert all(m not in json.dumps(body) for m in (PRIVATE, RAW, OUTGOING, KEY))
        pairs.append((body["model"], text))
    assert len(pairs) == len(set(pairs))
    assert set(pairs) == {(m, t) for m in models for t in texts}
    for model in record["models"]:
        assert model["requests_sent"] == len(texts) and model["tokens"] == len(texts) * 5
    cache = tmp_path / "cache"
    file = cache / "queries.sqlite3"
    assert cache.stat().st_mode & 0o777 == 0o700 and file.stat().st_mode & 0o777 == 0o600
    with closing(sqlite3.connect(file)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0] == len(pairs)
        assert conn.execute("SELECT hash FROM queries WHERE kind='case_query' AND public_id='0'").fetchone() == (emb.digest(QUERY),)
        assert conn.execute("SELECT reason FROM queries WHERE kind='case_query' AND public_id='3'").fetchone() == ("not_embedded",)
    assert_private(tmp_path, capsys, caplog)
    wire.requests.clear()
    assert run.main(argv(story, tmp_path, out="again")) == 0
    assert not wire.requests
    assert all(model["requests_sent"] == 0 for model in public(tmp_path, "again")["models"])


@pytest.mark.parametrize("status", [400, 401, 403, 429, 500, 503, TimeoutError(ERROR + KEY)])
def test_failures_and_retries(story, tmp_path, wire, capsys, caplog, status):
    wire.status = status
    pauses = []
    # The outer sleep alone is patched here; the product's interactive
    # Retry-After budget is zero (the fixture returns Retry-After: 1).
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(emb.time, "sleep", pauses.append)
        assert run.main(argv(story, tmp_path)) == 0
    record = public(tmp_path)
    statuses = {f["status"] for kind in record["kinds"].values() for f in kind["failed"]}
    assert statuses == {status if isinstance(status, int) else 0}
    expected = 4 if isinstance(status, int) and (status == 429 or status >= 500) else 1
    counts = [m["requests_sent"] for m in record["models"]]
    assert counts[0] == counts[1] and counts[0] > 2
    if expected == 4:
        assert pauses == [1, 2, 4] * (len(wire.requests) // 4)
    else:
        assert not pauses
    assert_private(tmp_path, capsys, caplog)


def test_after_two_failed_texts(story, tmp_path, wire):
    wire.choose = lambda body: 400 if (body.get("input") or body.get("inputs")[0])[0] in (QUERY.strip(), "changed?") else 200
    assert run.main(argv(story, tmp_path)) == 0
    record = public(tmp_path)
    assert record["kinds"]["case_query"]["sent"] > 0
    assert len(wire.requests) > 4


def test_interrupt_and_dimension(story, tmp_path, wire, monkeypatch, capsys, caplog):
    wire.status = KeyboardInterrupt()
    assert run.main(argv(story, tmp_path)) == 130
    assert not (tmp_path / "out").exists()
    assert_private(tmp_path, capsys, caplog)
    monkeypatch.setenv(emb.KEY, KEY)
    wire.status, wire.dimension = 200, 3
    assert run.main(argv(story, tmp_path)) == 2
    assert len(wire.requests) == 2
    assert not (tmp_path / "out").exists()
    assert_private(tmp_path, capsys, caplog)


def test_routed_key(story, tmp_path, wire, monkeypatch, capsys, caplog):
    monkeypatch.setattr(config, "lcm_env", lambda: {emb.KEY: KEY})
    assert run.main(argv(story, tmp_path)) == 2
    assert not wire.requests and not (tmp_path / "cache").exists()
    assert_private(tmp_path, capsys, caplog)


def test_fresh_command_with_real_guard(story, tmp_path):
    # Import the product inside the guarded CLI, just as a standalone
    # invocation does. Fake only the HTTP transport, in the new process.
    script = r"""
import io, json, os, sys, urllib.request
from bench.instruments.memory_experiment.run import main
def fake(request, *, timeout):
    body = json.loads(request.data)
    assert body["input_type"] == "query"
    assert request.full_url in ("https://api.voyageai.com/v1/embeddings",
                                "https://api.voyageai.com/v1/contextualizedembeddings")
    vector = dict(index=0, embedding=[1.0, 0.0])
    if "inputs" in body:
        vector = dict(index=0, data=[vector])
    response = io.BytesIO(json.dumps(dict(data=[vector])).encode())
    response.status, response.headers = 200, {}
    return response
urllib.request.urlopen = fake
os.environ["VOYAGE_API_KEY"] = "sk-emb-test-fake-key"
code = main(sys.argv[1:])
assert "VOYAGE_API_KEY" not in os.environ
sys.exit(code)
"""
    result = subprocess.run([sys.executable, "-c", script, *argv(story, tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert KEY not in result.stdout + result.stderr
    assert all(m["requests_sent"] > 0 for m in public(tmp_path)["models"])


@pytest.mark.parametrize("summary,chunk,revision,expected", [
    ("voyage-4-lite", "voyage-context-3", "privacy:off", "profile model pair mismatch"),
    ("other", "voyage-context-4", "privacy:off", "unsupported active profile"),
    ("voyage-4-lite", None, "privacy:off", "no active chunk profile"),
    ("voyage-4-lite", "voyage-context-4", "privacy:old", "profile privacy revision mismatch"),
])
def test_profile_refusals(tmp_path, wire, capsys, summary, chunk, revision, expected):
    story = make_story(tmp_path, summary, chunk, revision)
    assert run.main(argv(story, tmp_path)) == 2
    assert expected in capsys.readouterr().err
    assert not wire.requests and emb.KEY not in os.environ


@pytest.mark.parametrize("summary,revision", [(None, "privacy:off"), ("voyage-context-4", "privacy:off"),
                                               ("voyage-4-lite", "privacy:old")])
def test_probe(tmp_path, wire, summary, revision):
    story = make_story(tmp_path, summary=summary, revision=revision)
    assert run.main(["stage0-embed", "--store", str(story.db), "--out", str(tmp_path / "out"),
                     "--provider", "voyage", "--probe"]) == 0
    record = public(tmp_path)
    read.validate(record, emb.PROBE_PUBLIC, "stage0-embed.json")
    assert len(wire.requests) == (1 if summary in (None, "voyage-context-4") else 2)
    assert all((body.get("input") or body.get("inputs")[0]) == [emb.PROBE] for _, body, _ in wire.requests)
    assert all(m["status"] == 200 and m["length"] == 2 and
               m["privacy"] == ("match" if revision == "privacy:off" else "mismatch") for m in record["models"])
    assert not (tmp_path / "cache").exists() and emb.KEY not in os.environ


@pytest.mark.parametrize("bad", ["source", "out", "nested", "symlink", "insecure"])
def test_cache_refusals(story, tmp_path, wire, bad):
    if bad == "nested":
        cache = "source/home"
    elif bad == "symlink":
        (tmp_path / "link").symlink_to(story.db.parent, target_is_directory=True)
        cache = "link"
    elif bad == "insecure":
        (tmp_path / "cache").mkdir(mode=0o755)
        (tmp_path / "cache").chmod(0o755)
        cache = "cache"
    else:
        cache = bad
    assert run.main(argv(story, tmp_path, cache=cache)) == 2
    assert not wire.requests and emb.KEY not in os.environ


@pytest.mark.parametrize("same", [True, False])
def test_product_recall(tmp_path, same, monkeypatch, capsys, caplog):
    story = make_story(tmp_path, summary="voyage-context-4" if same else "voyage-4-lite")
    monkeypatch.setenv(emb.KEY, KEY)
    assert run.main(argv(story, tmp_path, provider="stub")) == 0
    assert_private(tmp_path, capsys, caplog)
    with closing(sqlite3.connect(story.db)) as conn:
        summary, chunk, _, dims, _ = emb.model_pair(conn)
        # A rebuilt moment uses a standalone rollback-mode database.
        conn.execute("PRAGMA journal_mode=DELETE")
    providers = {model: emb.CachedQueries(tmp_path / "cache", model, dim) for model, dim in dims.items()}
    guard = SocketGuard().install()
    with prompt.Moment(story.db, story.home, "s", 1_800_000_100) as moment:
        engine = moment.engine
        engine._config.embeddings_enabled = True
        engine._config.embedding_provider = "voyage"
        engine._config.embedding_model = summary
        engine._config.rerank_enabled = False
        engine._lcm_embedding_provider_cache = (("voyage", summary), providers[summary])
        engine._lcm_chunk_provider_cache = (("voyage", chunk), providers[chunk])
        result = json.loads(tools.lcm_recall({"query": QUERY, "include": "all"}, engine=engine))
        assert {"summary", "chunk"} <= set(result["provenance"]["arms_run"]), result
        assert result["provenance"]["coverage"]["summary"] == result["provenance"]["coverage"]["chunk"] == "full"
        for provider in providers.values():
            provider.check()
        missing = json.loads(tools.lcm_recall({"query": "ferry", "include": "all"}, engine=engine))
        assert missing["hits"] and "fts" in missing["provenance"]["arms_run"]
        with pytest.raises(RehearsalError, match="query not in the cache"):
            providers[summary].check()
    guard.check()


@pytest.mark.parametrize("voyage", [True, False])
def test_socket_boundary(voyage):
    # Fresh process because the real audit hook cannot be removed. No key is
    # set and even the allowed socket/resolution operations are faked.
    script = r"""
import io, socket, sys, urllib.request, urllib.response
from email.message import Message
from bench.instruments.memory_experiment.embed_guard import VoyageGuard, HOST
from bench.instruments.exact_rerun_rehearsal.safety import SocketGuard, NetworkBlocked
voyage = sys.argv[1] == "True"
learned = ("192.0.2.1", 443)
seen = []
def resolve(host, port, *args, **kwargs):
    sys.audit("socket.getaddrinfo", host, port, 0, 0, 0)
    seen.append((host, port))
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", learned)]
def connect(self, address):
    sys.audit("socket.connect", self, address)
    seen.append(address)
socket.getaddrinfo = resolve
socket.socket.connect = connect
guard = (VoyageGuard() if voyage else SocketGuard()).install()
def refuse(fn):
    try:
        fn()
    except NetworkBlocked:
        return
    raise AssertionError("unexpectedly allowed")
if voyage:
    refuse(lambda: socket.getaddrinfo("other.example", 443))
    refuse(lambda: socket.getaddrinfo(HOST, 80))
    with socket.socket() as sock:
        refuse(lambda: sock.connect(learned))  # learned only after allowed lookup
        socket.getaddrinfo(HOST, 443)
        sock.connect(learned)
        refuse(lambda: sock.connect(("192.0.2.2", 443)))
        refuse(lambda: sock.connect((learned[0], 80)))
        refuse(lambda: sock.connect(("other.example", 443)))
    class Redirect(urllib.request.HTTPSHandler):
        destination = "https://other.example/redirect"
        def https_open(self, request):
            with socket.create_connection((request.host, 443)):
                pass
            headers = Message()
            headers["Location"] = self.destination
            response = urllib.response.addinfourl(io.BytesIO(b""), headers, request.full_url, 302)
            response.msg = "redirect"
            return response
    handler = Redirect()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), handler)
    refuse(lambda: opener.open("https://" + HOST + "/v1/embeddings"))
    assert seen == [(HOST, 443), learned, (HOST, 443), learned]
    handler.destination = "http://" + HOST + ":443/redirect"
    refuse(lambda: opener.open("https://" + HOST + "/v1/embeddings"))
    assert seen[-2:] == [(HOST, 443), learned]
else:
    refuse(lambda: socket.getaddrinfo(HOST, 443))
    refuse(socket.socket)
    assert not seen
refuse(guard.check)
"""
    result = subprocess.run([sys.executable, "-c", script, str(voyage)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
