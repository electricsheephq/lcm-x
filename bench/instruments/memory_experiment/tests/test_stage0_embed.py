"""Generated queries, the real Voyage request builder, and offline recall."""

import io
import json
import os
import sqlite3
import struct
import subprocess
import sys
import urllib.request
from contextlib import ExitStack, closing
from hashlib import sha256
from time import perf_counter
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
STORED = "Ferry café history"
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
        opening = w.say("s", "c", "user", STORED)
        node = w.summarize("s", [opening], "Ferry café information")
        unembedded = w.say("s", "c", "user", "no vector")
        action = w.say("s", "c", "user", "Look up the ferry")
        act = w.say("s", "c", "assistant", OUTGOING, tool_calls=[
            {"type": "function", "id": "0", "function": {"name": "lookup", "arguments": json.dumps({"place": RAW})}}])
        result = w.say("s", "c", "tool", OUTGOING, tool_call_id="0", tool_name="lookup")
        control = w.say("s", "c", "user", "Prepare the boat")
        kept = w.say("s", "c", "user", "Keep this out")
        fill_vectors(w, summary, chunk, [(opening, STORED)], node, revision)
    action_fields = dict(act=act, trigger="tool_call", rule=[opening], rule_in_prompt=False,
                         expected=PRIVATE, pair=PRIVATE)
    cases = [
        case("fact", opening, sources=[opening], answer=PRIVATE, answer_alt=[], question=QUERY),
        case("superseded", opening, old=[opening], new=[result], answer=PRIVATE, stale_answer=PRIVATE, question="  changed? "),
        case("no_answer", opening, question="unknown?"),
        case("fact", unembedded, sources=[opening], answer=PRIVATE, answer_alt=[]),
        case("action", action, **action_fields),
        case("correct_action", control, **{**action_fields, "trigger": "outgoing_form"}, cued=True),
        case("no_answer", opening),
        case("no_answer", opening, question="  \t "),
        case("no_answer", kept, question="also kept out"),
        case("no_answer", opening, question=QUERY),  # same text, same cached vector
        case("superseded", opening, old=[opening], new=[result], answer=PRIVATE, stale_answer=PRIVATE),
    ]
    path = tmp_path / "cases.jsonl"
    path.write_text("".join(json.dumps(c) + "\n" for c in cases))
    keep_out = tmp_path / "keep.jsonl"
    keep_out.write_text(json.dumps([kept, kept]) + "\n")
    return SimpleNamespace(db=db, home=home, cases=cases, path=path, keep=keep_out,
                           opening=opening, action=action)


@pytest.fixture
def story(tmp_path):
    return make_story(tmp_path)


def argv(story, tmp_path, *extra, provider="voyage", out="out", cache="cache", approved=True):
    approval = []
    if provider == "voyage" and approved:
        items = emb.inputs(SimpleNamespace(cases=story.path, keep_out=story.keep))
        approval = ["--expect-selection", emb.selection_record(items)["selection_sha256"]]
    return ["stage0-embed", "--store", str(story.db), "--cases", str(story.path),
            "--keep-out", str(story.keep), "--cache", str(tmp_path / cache),
            "--out", str(tmp_path / out), "--provider", provider, *approval, *extra]


@pytest.fixture
def wire(monkeypatch):
    # Keep hooks local to this test. The separate process test exercises actual
    # installed audit hooks, including urllib's redirect path.
    monkeypatch.setattr(VoyageGuard, "install", lambda self: self)
    monkeypatch.setattr(SocketGuard, "install", lambda self: self)
    monkeypatch.setattr(emb.time, "sleep", lambda _: None)
    requests = []
    settings = SimpleNamespace(status=200, dimension=2, choose=None, vector=None, requests=requests,
                               extra=lambda body: {"model": body["model"]}, retry_after="1", error=ERROR + KEY)

    def open_request(request, *, timeout):
        body = json.loads(request.data)
        requests.append((request.full_url, body, timeout))
        assert request.get_header("Authorization") == "Bearer " + KEY
        outcome = settings.choose(body) if settings.choose else settings.status
        if isinstance(outcome, BaseException):
            raise outcome
        if outcome != 200:
            headers = {"Retry-After": settings.retry_after} if outcome == 429 and settings.retry_after else {}
            raise urllib.error.HTTPError(request.full_url, outcome, ERROR + KEY, headers, io.BytesIO(settings.error.encode()))
        values = settings.vector(body) if settings.vector else [1.0] * settings.dimension
        vector = dict(index=0, embedding=values)
        if "inputs" in body:
            vector = dict(index=0, data=[vector])
        response = io.BytesIO(json.dumps({"data": [vector], "usage": dict(total_tokens=5), **settings.extra(body)}).encode())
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
    for marker in (KEY, PRIVATE, OUTGOING, RAW, ERROR, QUERY.strip(), STORED):
        assert marker not in text
    if (tmp_path / cache / "queries.sqlite3").exists():
        raw = (tmp_path / cache / "queries.sqlite3").read_bytes()
        for marker in (KEY, PRIVATE, OUTGOING, RAW, ERROR, QUERY.strip(), STORED):
            assert marker.encode() not in raw
    assert emb.KEY not in os.environ


def test_selection(story):
    selected = dict(emb.inputs(SimpleNamespace(cases=story.path, keep_out=story.keep)))
    assert selected == {
        "0": QUERY.strip(), "1": "changed?", "2": "unknown?", "3": emb.Aside.NO_QUESTION,
        "6": emb.Aside.NO_QUESTION, "7": emb.Aside.EMPTY, "8": emb.Aside.KEPT_OUT,
        "9": QUERY.strip(), "10": emb.Aside.NO_QUESTION,
    }


@pytest.mark.parametrize("text,reason", [
    ("  ", emb.Aside.EMPTY),
    ("Password: madeup", emb.Aside.CREDENTIAL_WORD),
    ("accessToken", emb.Aside.CREDENTIAL_WORD),
    ("api_key", emb.Aside.CREDENTIAL_WORD),
    ("-----BEGIN PRIVATE KEY-----", emb.Aside.CREDENTIAL_WORD),
    ("a" * 24, emb.Aside.LONG_RUN),
    ("1" * 24, emb.Aside.LONG_RUN),
    ("aB-3" * 6, emb.Aside.LONG_RUN),
    ("a" * 23, None),
    ("https://example.test/x", None),
    ("curl -v example.test", None),
    ("x | y", None),
    ("Où est le café?", None),
])
def test_question_guard(text, reason):
    assert emb.exclusion(text.strip()) == reason


@pytest.mark.parametrize("text", ["api" + "_" * 200_000, "-----BEGIN " + "x" * 200_000,
                                  "api " * 50_000])
def test_question_guard_linear(text):
    started = perf_counter()
    emb.exclusion(text)
    assert perf_counter() - started < 2


def test_the_approved_hash_binds_case_decision_and_text():
    one = emb.selection_record([("1", "hello")])
    two = emb.selection_record([("1", "goodbye")])
    other_case = emb.selection_record([("2", "hello")])
    aside = emb.selection_record([("1", emb.Aside.EMPTY)])
    assert one["items"] == two["items"]
    assert len({r["selection_sha256"] for r in (one, two, other_case, aside)}) == 4


@pytest.mark.parametrize("same", [False, True])
def test_wire_cache_and_record(tmp_path, wire, capsys, caplog, same):
    story = make_story(tmp_path, summary="voyage-context-4" if same else "voyage-4-lite")
    # Include two owner-written questions that the small paste guard excludes.
    with story.path.open("a") as stream:
        for question in ("password: madeup", "a" * 24):
            stream.write(json.dumps(case("no_answer", story.opening, question=question)) + "\n")
    texts = {QUERY.strip(), "changed?", "unknown?"}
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
        assert all(m not in json.dumps(body, ensure_ascii=False) for m in (PRIVATE, RAW, OUTGOING, KEY, STORED))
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
        assert conn.execute("SELECT reason FROM queries WHERE kind='case_query' AND public_id='3'").fetchone() == ("no_question",)
    assert record["kinds"]["case_query"]["set_aside"] == {
        "no_question": 3, "empty": 1, "kept_out": 1, "credential_word": 1, "long_run": 1,
    }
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
        assert run.main(argv(story, tmp_path)) == 1
    record = public(tmp_path)
    statuses = {f["status"] for kind in record["kinds"].values() for f in kind["failed"]}
    assert statuses == {status if isinstance(status, int) else 0}
    expected = 4 if status == 429 else 1  # as the product: a 5xx may follow an accepted, billed request
    counts = [m["requests_sent"] for m in record["models"]]
    if status in (401, 403):
        assert len(wire.requests) == 1 and sum(counts) == 1
    else:
        assert counts == [3 * expected] * 2  # three different texts, each sent this often
    if expected == 4:
        assert pauses == [1, 2, 4] * (len(wire.requests) // 4)
    else:
        assert not pauses
    assert_private(tmp_path, capsys, caplog)


def test_failed_requests_are_timed(story, tmp_path, wire, monkeypatch):
    now = iter(range(0, 10_000, 3))
    monkeypatch.setattr(emb.time, "monotonic", lambda: float(next(now)))
    wire.status = 400
    assert run.main(argv(story, tmp_path)) == 1
    assert all(m["requests_sent"] and m["seconds"]["p50"] >= 3 for m in public(tmp_path)["models"])


@pytest.mark.parametrize("retry_after", ["1", None])  # None: the product retries inside its own call
def test_every_request_is_timed(story, tmp_path, wire, monkeypatch, retry_after):
    seen, summarize = [], emb.model_stats
    monkeypatch.setattr(emb, "model_stats", lambda *args: seen.append(args[2]) or summarize(*args))
    wire.status, wire.retry_after = 429, retry_after
    assert run.main(argv(story, tmp_path)) == 1
    assert len(seen) == 2 and all(s["requests_sent"] == len(s["times"]) > 3 for s in seen)


@pytest.mark.parametrize("retry_after", ["1", None])
def test_another_model_in_a_refusal_is_not_hidden_by_a_later_answer(story, tmp_path, wire, retry_after):
    wire.retry_after, wire.error = retry_after, json.dumps({"model": "voyage-3-lite"})
    wire.choose = lambda body: 429 if len(wire.requests) == 1 else 200
    assert run.main(argv(story, tmp_path)) == 1
    assert len(wire.requests) == 1
    assert public(tmp_path)["kinds"]["case_query"]["failed"][0]["reason"] == "wrong_model"


@pytest.mark.parametrize("stop", ["folder", "file", "tables"])
def test_a_cache_begun_but_not_finished_starts_again(story, tmp_path, wire, monkeypatch, stop):
    cache = tmp_path / "cache"
    if stop == "tables":
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(emb.uuid, "uuid4", lambda: (_ for _ in ()).throw(KeyboardInterrupt()))
            assert run.main(argv(story, tmp_path, out="stopped")) == 130
        monkeypatch.setenv(emb.KEY, KEY)
    else:
        cache.mkdir(mode=0o700)
        if stop == "file":
            (cache / "queries.sqlite3").touch(mode=0o600)
    assert not wire.requests
    assert run.main(argv(story, tmp_path)) == 0
    assert len(wire.requests) > 4


def test_after_two_failed_texts(story, tmp_path, wire):
    wire.choose = lambda body: 400 if (body.get("input") or body.get("inputs")[0])[0] in (QUERY.strip(), "changed?") else 200
    assert run.main(argv(story, tmp_path)) == 1
    record = public(tmp_path)
    assert record["kinds"]["case_query"]["sent"] > 0
    assert len(wire.requests) > 4


def test_interrupt_and_dimension(story, tmp_path, wire, monkeypatch, capsys, caplog):
    wire.status = KeyboardInterrupt()
    assert run.main(argv(story, tmp_path)) == 130
    assert not (tmp_path / "out").exists()
    assert_private(tmp_path, capsys, caplog)
    monkeypatch.setenv(emb.KEY, KEY)
    wire.status, wire.dimension = 200, 1
    assert run.main(argv(story, tmp_path)) == 1
    assert len(wire.requests) == 2
    assert any(f["reason"] == "invalid_vector" for k in public(tmp_path)["kinds"].values() for f in k["failed"])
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
    assert all(m["status"] == 200 and m["length"] == 2 and m["requests_sent"] == 1 and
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


@pytest.mark.parametrize("same,reduced", [(True, False), (False, False), (False, True)])
def test_product_recall(tmp_path, same, reduced, monkeypatch, capsys, caplog):
    story = make_story(tmp_path, summary="voyage-context-4" if same else "voyage-4-lite")
    monkeypatch.setenv(emb.KEY, KEY)
    assert run.main(argv(story, tmp_path, provider="stub")) == 0
    assert_private(tmp_path, capsys, caplog)
    with closing(sqlite3.connect(story.db)) as conn:
        summary, chunk, _, dims, _ = emb.model_pair(conn)
        # A rebuilt moment uses a standalone rollback-mode database.
        conn.execute("PRAGMA journal_mode=DELETE")
    if reduced:
        with closing(sqlite3.connect(tmp_path / "cache" / "queries.sqlite3")) as conn, conn:
            for model, hashed, blob in conn.execute("SELECT model, hash, vector FROM vectors").fetchall():
                conn.execute("UPDATE vectors SET vector=? WHERE model=? AND hash=?",
                             (blob + struct.pack("<f", 0.5), model, hashed))
            conn.execute("UPDATE response_dimensions SET dimension=3")
    providers = {model: emb.CachedQueries(tmp_path / "cache", model, dim, "stub") for model, dim in dims.items()}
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
        if reduced:
            # Recall only resolves the chunk provider after summary embedding succeeds.
            for model, arm in ((chunk, "chunk"), (summary, "summary")):
                with closing(sqlite3.connect(tmp_path / "cache" / "queries.sqlite3")) as conn, conn:
                    conn.execute("UPDATE vectors SET vector=? WHERE model=? AND hash=?",
                                 (struct.pack("<3f", 0, 0, 1), model, emb.digest(QUERY)))
                invalid = json.loads(tools.lcm_recall({"query": QUERY, "include": "all"}, engine=engine))
                assert "fts" in invalid["provenance"]["arms_run"] and arm not in invalid["provenance"]["arms_run"]
                provider = providers[model]
                assert provider.hits == 0 and provider.misses > 0
                with pytest.raises(RehearsalError, match="query not in the cache"):
                    provider.check()
                if model == chunk:
                    providers[summary].check()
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


def request_text(body):
    return (body.get("input") or body["inputs"][0])[0]


def test_whole_case_keep_out(story):
    kept = story.opening
    turn = story.action
    cases = [
        case("fact", turn, sources=[kept], answer=PRIVATE, answer_alt=[], question="safe"),
        case("superseded", turn, old=[kept], new=[turn], answer=PRIVATE, stale_answer=PRIVATE, question="safe"),
        case("superseded", turn, old=[turn], new=[kept], answer=PRIVATE, stale_answer=PRIVATE, question="safe"),
        case("no_answer", kept, question="safe"),
        case("fact", kept, sources=[turn], answer=PRIVATE, answer_alt=[]),
        case("action", turn),
        case("correct_action", turn),
    ]
    items = emb.selection(cases, [(kept, kept)])
    assert items == [(str(i), emb.Aside.KEPT_OUT) for i in range(5)]


def test_messages_are_never_read(story, tmp_path, wire, monkeypatch):
    # A store with intact profiles but an unreadable messages relation.
    # Every attempted SELECT from messages fails, even SELECT COUNT(*).
    blocked = story.db.parent / "unreadable.sqlite3"
    with closing(sqlite3.connect(blocked)) as conn, conn:
        conn.execute("ATTACH DATABASE ? AS fixture", (str(story.db),))
        conn.execute("CREATE TABLE lcm_embedding_profile AS SELECT * FROM fixture.lcm_embedding_profile")
        conn.execute("CREATE VIEW messages AS SELECT * FROM unavailable_messages")
        with pytest.raises(sqlite3.DatabaseError, match="unavailable_messages"):
            conn.execute("SELECT COUNT(*) FROM messages").fetchone()
    story.db = blocked
    command = ["stage0-embed", "--store", str(story.db), "--cases", str(story.path),
               "--keep-out", str(story.keep), "--out", str(tmp_path / "list"), "--list"]
    assert run.main(command) == 0
    monkeypatch.setenv(emb.KEY, KEY)
    assert run.main(argv(story, tmp_path, "--expect-selection",
                         public(tmp_path, "list")["selection_sha256"], approved=False)) == 0
    assert {request_text(body) for _, body, _ in wire.requests} == {QUERY.strip(), "changed?", "unknown?"}


def test_selection_list(story, tmp_path, wire, monkeypatch, capsys):
    def forbidden(*args):
        raise AssertionError("Voyage guard installed for list")
    monkeypatch.setattr(VoyageGuard, "install", forbidden)
    blocking_guards = []
    monkeypatch.setattr(SocketGuard, "install", lambda self: blocking_guards.append(self) or self)
    command = ["stage0-embed", "--store", str(story.db), "--cases", str(story.path),
               "--keep-out", str(story.keep), "--out", str(tmp_path / "list"), "--list"]
    assert run.main(command) == 0
    assert len(blocking_guards) == 1
    record = public(tmp_path, "list")
    read.validate(record, emb.LIST_PUBLIC, "stage0-embed.json")
    rows = [(i["kind"], i["public_id"], i["decision"]) for i in record["items"]]
    texts = dict(emb.selection(story.cases, stage0.ranges(story.keep)))
    bound = [(*r, emb.digest(texts[r[1]]) if r[2] == "send" else None) for r in rows]
    assert record["selection_sha256"] == sha256(json.dumps(bound, separators=(",", ":")).encode()).hexdigest()
    assert ("case_query", "0", "send") in rows
    assert ("case_query", "1", "send") in rows
    assert record["scored_cases"] == 9
    assert set(record["cases_without_query"]) == {3, 6, 7, 8, 10}
    assert record["cases_without_query_count"] == 5
    assert not wire.requests and not (tmp_path / "cache").exists() and emb.KEY not in os.environ
    assert QUERY.strip() not in json.dumps(record) and PRIVATE not in json.dumps(record)
    monkeypatch.setattr(VoyageGuard, "install", lambda self: self)
    for extra in ([], ["--expect-selection", "0" * 64]):
        monkeypatch.setenv(emb.KEY, KEY)
        assert run.main(argv(story, tmp_path, *extra, approved=False)) == 2
        assert not wire.requests and not (tmp_path / "cache").exists()
    monkeypatch.setenv(emb.KEY, KEY)
    assert run.main(argv(story, tmp_path, "--expect-selection", record["selection_sha256"], approved=False)) == 0
    assert public(tmp_path)["selection_sha256"] == record["selection_sha256"]
    assert " sent, " in capsys.readouterr().out


def test_cached_queries_metadata_and_checks(story, tmp_path):
    assert run.main(argv(story, tmp_path, provider="stub")) == 0
    cache = tmp_path / "cache"
    with pytest.raises(RehearsalError, match="cache configuration mismatch"):
        emb.CachedQueries(cache, "voyage-4-lite", 2, "voyage")
    with pytest.raises(RehearsalError, match="cache configuration mismatch"):
        emb.CachedQueries(cache, "voyage-4-lite", 3, "stub")
    with pytest.raises(RehearsalError, match="cache configuration mismatch"):
        emb.CachedQueries(cache, "voyage-3", 2, "stub")
    with pytest.raises(TypeError):
        emb.CachedQueries(cache, "voyage-4-lite", 2)
    reader = emb.CachedQueries(cache, "voyage-4-lite", 2, "stub")
    with pytest.raises(RehearsalError, match="cache was not used"):
        reader.check()
    reader.embed_query_interactive(QUERY, timeout=1)
    assert reader.hits == 1
    reader.check()
    with pytest.raises(RehearsalError, match="cache was not used"):
        reader.check()
    with pytest.raises(RehearsalError, match="query not in the cache"):
        reader.embed_query_interactive("absent", timeout=1)
    with pytest.raises(RehearsalError, match="query not in the cache"):
        reader.check()
    reader.embed_query_interactive(QUERY, timeout=1)
    reader.check()


@pytest.mark.parametrize("change", ["ALTER TABLE metadata DROP COLUMN cache", "UPDATE metadata SET cache=''",
                                    "DELETE FROM metadata", "DROP TABLE metadata"])
def test_the_writer_refuses_what_a_reader_would(story, tmp_path, wire, monkeypatch, change):
    assert run.main(argv(story, tmp_path)) == 0
    with closing(sqlite3.connect(tmp_path / "cache" / "queries.sqlite3")) as conn, conn:
        conn.execute(change)
    wire.requests.clear()
    monkeypatch.setenv(emb.KEY, KEY)
    assert run.main(argv(story, tmp_path, out="again")) == 2
    assert not wire.requests and not (tmp_path / "again").exists()


@pytest.mark.parametrize("provider", ["stub", "voyage"])
def test_a_replaced_cache_is_a_miss(story, tmp_path, wire, monkeypatch, provider):
    assert run.main(argv(story, tmp_path)) == 0
    monkeypatch.setenv(emb.KEY, KEY)
    assert run.main(argv(story, tmp_path, provider=provider, out="other", cache="stub")) == 0
    reader = emb.CachedQueries(tmp_path / "cache", "voyage-4-lite", 2, "voyage")
    reader.embed_query_interactive(QUERY, timeout=1)
    reader.check()
    (tmp_path / "cache").rename(tmp_path / "first")
    (tmp_path / "stub").rename(tmp_path / "cache")
    with pytest.raises(RehearsalError, match="query not in the cache"):
        reader.embed_query_interactive(QUERY, timeout=1)
    with pytest.raises(RehearsalError, match="query not in the cache"):
        reader.check()


@pytest.mark.parametrize("probe", [False, True])
@pytest.mark.parametrize("extra", [{}, {"data": []}])  # also when the product cannot read the vector
def test_another_model_in_the_response(story, tmp_path, wire, monkeypatch, capsys, probe, extra):
    wire.extra = lambda body: {"model": "voyage-3-lite", **extra}
    assert run.main(argv(story, tmp_path, *(["--probe"] if probe else []))) == 1
    assert len(wire.requests) == 1
    if probe:
        assert public(tmp_path)["models"][0]["reason"] == "wrong_model"
        return
    assert public(tmp_path)["kinds"]["case_query"]["failed"] == [dict(status=200, reason="wrong_model", count=2)]  # one text, two cases
    assert public(tmp_path)["models"][0]["tokens"] == 5  # billed, though refused here
    with closing(sqlite3.connect(tmp_path / "cache" / "queries.sqlite3")) as conn:
        assert conn.execute("SELECT COUNT(*) FROM vectors").fetchone() == (0,)
    # A response that names no model is accepted, as the product accepts it; a full rerun says what it did.
    wire.extra = lambda body: {}
    for out in ("second", "third"):
        monkeypatch.setenv(emb.KEY, KEY)
        assert run.main(argv(story, tmp_path, out=out)) == 0
    assert "0 sent, 8 already cached, " in capsys.readouterr().out


@pytest.mark.parametrize("bad,dimension", [(struct.pack("<2f", float("nan"), 1), 2),
                                           (struct.pack("<2f", 0, 0), 2), (b"bad", 2),
                                           ("not a blob", 2), (struct.pack("<3f", 0, 0, 1), 3)])
def test_corrupt_cached_vector(story, tmp_path, wire, monkeypatch, bad, dimension):
    wire.dimension = dimension
    assert run.main(argv(story, tmp_path)) == 0
    cache = tmp_path / "cache"
    with closing(sqlite3.connect(cache / "queries.sqlite3")) as conn, conn:
        conn.execute("UPDATE vectors SET vector=? WHERE model='voyage-4-lite' AND hash=?", (bad, emb.digest(QUERY)))
    reader = emb.CachedQueries(cache, "voyage-4-lite", 2, "voyage")
    with pytest.raises(RehearsalError, match="query not in the cache"):
        reader.embed_query_interactive(QUERY, timeout=1)
    with pytest.raises(RehearsalError, match="query not in the cache"):
        reader.check()
    wire.requests.clear()
    monkeypatch.setenv(emb.KEY, KEY)
    assert run.main(argv(story, tmp_path, out="again")) == 0
    assert [(b["model"], request_text(b)) for _, b, _ in wire.requests] == [("voyage-4-lite", QUERY.strip())]
    assert reader.embed_query_interactive(QUERY, timeout=1) == [1] * dimension
    reader.check()


@pytest.mark.parametrize("bad", [[0, 0], [0, 0, 1], [float("nan"), 1], [float("inf"), 1], [1e100, 1], [1]])
def test_writer_refuses_invalid_vectors(story, tmp_path, wire, bad):
    wire.vector = lambda _: bad
    assert run.main(argv(story, tmp_path)) != 0
    with closing(sqlite3.connect(tmp_path / "cache" / "queries.sqlite3")) as conn:
        assert conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0] == 0


def test_reduced_dimensions(story, tmp_path, wire, monkeypatch):
    wire.dimension = 3
    assert run.main(argv(story, tmp_path)) == 0
    for model in public(tmp_path)["models"]:
        assert model["dimension"] == 2 and model["response_dimension"] == 3
        reader = emb.CachedQueries(tmp_path / "cache", model["name"], 2, "voyage")
        assert reader.embed_query_interactive(QUERY, timeout=1) == [1, 1, 1]
        reader.check()
    wire.requests.clear()
    monkeypatch.setenv(emb.KEY, KEY)
    assert run.main(argv(story, tmp_path, out="again")) == 0
    assert not wire.requests
    assert all(m["response_dimension"] == 3 for m in public(tmp_path, "again")["models"])


def test_inconsistent_response_dimension(story, tmp_path, wire):
    wire.vector = lambda _: [1, 1, 1] if len(wire.requests) == 1 else [1, 1, 1, 1]
    assert run.main(argv(story, tmp_path)) == 1
    assert len(wire.requests) == 2
    with closing(sqlite3.connect(tmp_path / "cache" / "queries.sqlite3")) as conn:
        assert conn.execute("SELECT length(vector) FROM vectors").fetchall() == [(12,)]


def test_auth_stops_and_resume(story, tmp_path, wire, monkeypatch, capsys):
    wire.choose = lambda body: 401 if len(wire.requests) == 2 else 200
    assert run.main(argv(story, tmp_path)) == 1
    assert len(wire.requests) == 2
    first_model, first_text = wire.requests[0][1]["model"], request_text(wire.requests[0][1])
    assert "failed" in capsys.readouterr().out
    wire.requests.clear()
    wire.choose = None
    monkeypatch.setenv(emb.KEY, KEY)
    assert run.main(argv(story, tmp_path, out="again")) == 0
    assert (first_model, first_text) not in [(b["model"], request_text(b)) for _, b, _ in wire.requests]


@pytest.mark.parametrize("status", [401, 500])
def test_probe_failure(story, tmp_path, wire, status):
    wire.status = status
    assert run.main(["stage0-embed", "--store", str(story.db), "--out", str(tmp_path / "out"),
                     "--provider", "voyage", "--probe"]) == 1
    models = public(tmp_path)["models"]
    assert len(wire.requests) == len(models) == (1 if status == 401 else 2)
    assert all(m["status"] == status and m["requests_sent"] == 1 for m in models)


def test_killed_insert_recovers(story, tmp_path, request):
    script = r"""
import io, json, os, signal, sqlite3, sys, urllib.request
from bench.instruments.memory_experiment.run import main
class KilledConnection(sqlite3.Connection):
    inserts = 0
    def execute(self, sql, *args):
        result = super().execute(sql, *args)
        if sql.startswith("INSERT OR REPLACE INTO vectors"):
            self.inserts += 1
            if self.inserts == 2:
                os.kill(os.getpid(), signal.SIGKILL)
        return result
connect = sqlite3.connect
def patched(*args, **kwargs):
    kwargs.setdefault("factory", KilledConnection)
    return connect(*args, **kwargs)
sqlite3.connect = patched
def fake(req, *, timeout):
    body = json.loads(req.data)
    vector = dict(index=0, embedding=[1.0, 0.0])
    if "inputs" in body:
        vector = dict(index=0, data=[vector])
    response = io.BytesIO(json.dumps(dict(data=[vector])).encode())
    response.status, response.headers = 200, {}
    return response
urllib.request.urlopen = fake
os.environ["VOYAGE_API_KEY"] = "sk-emb-test-fake-key"
sys.exit(main(sys.argv[1:]))
"""
    child = subprocess.run([sys.executable, "-c", script, *argv(story, tmp_path)], capture_output=True)
    assert child.returncode == -9, child.stderr
    cache = tmp_path / "cache"
    assert (cache / "queries.sqlite3-journal").is_file()
    wire = request.getfixturevalue("wire")
    assert run.main(argv(story, tmp_path)) == 0
    with closing(sqlite3.connect(cache / "queries.sqlite3")) as conn:
        pairs = set(conn.execute("SELECT model, hash FROM vectors"))
    resent = {(b["model"], emb.digest(request_text(b))) for _, b, _ in wire.requests}
    assert len(resent) == len(wire.requests) and pairs - resent == {("voyage-4-lite", emb.digest(QUERY))}
    assert resent < pairs


def test_cache_refuses_extra_file(story, tmp_path, wire, monkeypatch):
    assert run.main(argv(story, tmp_path)) == 0
    (tmp_path / "cache" / "extra").write_text("nothing")
    monkeypatch.setenv(emb.KEY, KEY)
    wire.requests.clear()
    assert run.main(argv(story, tmp_path, out="again")) == 2
    assert not wire.requests
