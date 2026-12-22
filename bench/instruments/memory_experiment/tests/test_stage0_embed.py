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


def make_story(tmp_path, summary="voyage-4-lite", chunk="voyage-context-4", revision="privacy:off", extra_texts=(), interleave=False):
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
        extra_rows, earlier = [], None
        for text in extra_texts:
            turn = user(text)
            if interleave and not extra_rows:
                w.say("other", "other", "user", "Other session")
                w.say("other", "other", "assistant", OUTGOING, tool_calls=[{"name": "foreign", "arguments": {}}])
                earlier = w.say("s", "c", "assistant", OUTGOING, tool_calls=[
                    {"name": "lookup", "arguments": {"place": "dock"}}])
            called = w.say("s", "c", "assistant", OUTGOING, tool_calls=[
                {"name": "lookup", "arguments": {"place": text, "raw": RAW}}])
            extra_rows.append((turn, called))
            ordinary.append(turn)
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
                           allow=allow, tool_args=tool_args, opening=opening, act=act, action=action, control=control,
                           extra_rows=extra_rows, earlier=earlier)


@pytest.fixture
def story(tmp_path):
    return make_story(tmp_path)


def argv(story, tmp_path, *extra, provider="voyage", out="out", cache="cache", approved=True):
    approval = []
    if provider == "voyage" and approved:
        with closing(sqlite3.connect(story.db)) as conn:
            args = SimpleNamespace(cases=story.path, sample=story.sample, keep_out=story.keep,
                                   tool_args=story.tool_args, calls_per_turn=3)
            cases, items, counts = emb.inputs(conn, args)
        approval = ["--expect-selection", emb.selection_record(cases, items, counts)["selection_sha256"]]
    return ["stage0-embed", "--store", str(story.db), "--cases", str(story.path), "--sample", str(story.sample),
            "--keep-out", str(story.keep), "--tool-args", str(story.tool_args), "--cache", str(tmp_path / cache),
            "--out", str(tmp_path / out), "--provider", provider, *approval, *extra]


@pytest.fixture
def wire(monkeypatch):
    # Keep hooks local to this test. The separate process test exercises actual
    # installed audit hooks, including urllib's redirect path.
    monkeypatch.setattr(VoyageGuard, "install", lambda self: self)
    monkeypatch.setattr(SocketGuard, "install", lambda self: self)
    monkeypatch.setattr(emb.time, "sleep", lambda _: None)
    requests = []
    settings = SimpleNamespace(status=200, dimension=2, choose=None, vector=None, requests=requests)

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
        values = settings.vector(body) if settings.vector else [1.0] * settings.dimension
        vector = dict(index=0, embedding=values)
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
    assert ordinary == ["Ordinary café", emb.Aside.EMPTY, emb.Aside.CREDENTIAL_WORD,
                        emb.Aside.MIXED_RUN, emb.Aside.KEPT_OUT, emb.Aside.NOT_EMBEDDED]
    assert selected["tool_call", "4:0"] == "lookup place=harbour"
    assert selected["tool_call", "4:1"] == "bare"
    assert selected["tool_call", "4:2"] == emb.Aside.MIXED_RUN
    assert selected["tool_call", "4:3"] == ("lookup place=" + "z " * 100).strip()
    assert ("tool_call", "4:4") not in selected
    assert selected["tool_call", "4:5"] == emb.Aside.MIXED_RUN
    assert 799 <= len(selected["tool_call", "4:6"]) <= 800
    assert all(OUTGOING not in t and RAW not in t for t in selected.values() if isinstance(t, str))
    with closing(sqlite3.connect(story.db)) as conn:
        withheld = emb.selection(conn, story.cases, [], [(story.act, story.act)], {})
    assert all(value == emb.Aside.KEPT_OUT for kind, _, value in withheld if kind == "tool_call")


MADE_UP = "aB3x" * 9
SKIPPED = [
    *(prefix + MADE_UP[:n] for prefix, n in (("sk-", 24), ("sk-ant-", 24), ("pa-", 32), ("ghp_", 34), ("github_pat_", 24),
                                             ("glpat-", 20), ("xoxb-", 24), ("xapp-", 24), ("hf_", 34), ("npm_", 34),
                                             ("AKIA", 16), ("AIza", 35), ("eyJ", 33), ("123456789:", 35))),
    "-----BEGIN PRIVATE KEY-----", "Bearer abcdefghijklmnop", "Authorization: Basic abcdefghijklmnop",
    "https://bob:hunter2@example.test/x", "postgres://:hunter2@example.test/x",
    "password: abc", "passwd=abc", "secret : abc", "token=abc", '"api_key": "abc"', "DB_PASSWORD=hunter2",
    "set MY_API_KEY=abc please", "access_token: abc", "**Password**: hunter2", "`password` = hunter2", "pwd: hunter2",
    "API key: abc", "the password is hunter2", "the access key was abc", "sk-" + "x" * 80,
    "PGPASSWORD=madeup7 psql", '{"accessToken":"madeup7"}', "curl --password madeup7", "the secret is madeup7",
    "Authorization: Basic dTpw", "mysql -pmadeup7",
    "https://hooks.example.test/services/T0AB1CD2E/B0AB1CD2E/aB3xaB3xaB3xaB3xaB3x",
    "https://example.test/x?sig=1", 'clientSecret: "GOCSPX-abc"', "dbPassword: hunter2",
    'curl -d "{\"password\":\"hunter2\"}"', "the password is: hunter2", "--token abc", "DB_PASS=hunter2",
    "sk_live_" + "aB3x" * 6, "my login is bob / Hunter2Hunter2Hunter2", "0123456789abcdef" * 2,
    "how many tokens did it use", "it is no secret that it works", "https://example.test/x#abc",
    "a line && another", "x | y", "run $(something)", "here is code:\n    do something",
    "```\ncode\n```", "ssh host", "$ echo hello", "% echo hello", "sudo do something",
    "A" * 24, "1" * 24, "/path/aB3x" + "aB3x" * 4,
]


@pytest.mark.parametrize("text", SKIPPED)
def test_key_patterns(text):
    assert emb.exclusion(text) in (emb.Aside.CREDENTIAL_WORD, emb.Aside.LINK, emb.Aside.SHELL, emb.Aside.MIXED_RUN)


def test_the_approved_hash_binds_the_text():
    case = dict(cohort="action", trigger="outgoing_form", turn=1)
    one, two = ([("turn_message", "1", 1, text)] for text in ("hello", "goodbye"))
    records = [emb.selection_record([case], items, {}) for items in (one, two)]
    assert records[0]["items"] == records[1]["items"]
    assert records[0]["selection_sha256"] != records[1]["selection_sha256"]


@pytest.mark.parametrize("text", ["Cookie: a", "set-cookie please", "4111 1111 1111 1111", "4111-1111-1111-1111",
                                  "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "a/relative/path/of/files"])
def test_more_signs(text):
    assert emb.exclusion(text) in (emb.Aside.CREDENTIAL_WORD, emb.Aside.MIXED_RUN)


SENT = [
    "check the disk-space report", "update the task-list", "is it risk-free?", "book a spa-day", "a desk-lamp",
    "did the test pass? is it ok", "at 10:30 and 12:45", "the disk-space report",
    "where is the ferry on 2026-12-22 at 10:30?", "read /docs/plans/ferry.md", "see https://example.test/docs/ferry",
    "see https://example.test/a:b", "/a/long-folder-name/with_many/parts-in-it/and/more",
    "Où est le café près de la gare?", "¿Dónde está el ferry?", "2026-12-22T10:30:45Z",
]


@pytest.mark.parametrize("text", SENT)
def test_ordinary_words_are_not_keys(text):
    assert emb.exclusion(text) is None


def test_precedence():
    assert emb.exclusion("password https://example.test/?x=1") == emb.Aside.CREDENTIAL_WORD
    assert emb.exclusion("curl https://example.test/?x=1") == emb.Aside.LINK
    assert emb.exclusion("curl " + MADE_UP) == emb.Aside.SHELL
    assert emb.exclusion(MADE_UP) == emb.Aside.MIXED_RUN


@pytest.mark.parametrize("same", [False, True])
def test_wire_cache_and_record(tmp_path, wire, capsys, caplog, same):
    story = make_story(tmp_path, summary="voyage-context-4" if same else "voyage-4-lite",
                       extra_texts=["Ordinary tool request"])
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
        assert run.main(argv(story, tmp_path)) == 1
    record = public(tmp_path)
    statuses = {f["status"] for kind in record["kinds"].values() for f in kind["failed"]}
    assert statuses == {status if isinstance(status, int) else 0}
    expected = 4 if isinstance(status, int) and (status == 429 or status >= 500) else 1
    counts = [m["requests_sent"] for m in record["models"]]
    if status in (401, 403):
        assert len(wire.requests) == 1 and sum(counts) == 1
    else:
        assert counts[0] == counts[1] and counts[0] > 2
    if expected == 4:
        assert pauses == [1, 2, 4] * (len(wire.requests) // 4)
    else:
        assert not pauses
    assert_private(tmp_path, capsys, caplog)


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


def test_wrapped_and_ordinary_calls(tmp_path, wire):
    story = make_story(tmp_path, extra_texts=["First ordinary", "Second ordinary"], interleave=True)
    turn, row = story.extra_rows[0]
    next_turn, next_row = story.extra_rows[1]
    wrappers = {"batch": {"list_key": "calls", "name_key": "tool", "arguments_key": "args"}}
    allow = {**story.allow, "$wrappers": wrappers}
    calls = [
        {"name": "lookup", "arguments": {"place": "pier"}},
        {"name": "batch", "arguments": {"calls": [
            {"tool": "lookup", "args": {"place": "boat", "raw": RAW}},
            {"tool": "bare", "args": {}},
            {"tool": "lookup", "args": {"place": {"unlisted": RAW}}},
            {"tool": "lookup", "args": {"place": ["north", "south"]}},
            {"tool": "lookup", "args": "invalid"},
        ]}},
        {"name": "batch", "arguments": {"calls": "invalid"}},
        {"name": "lookup", "arguments": {"place": "lighthouse"}},
        {"name": "bad", "arguments": "invalid"},
    ]
    with closing(sqlite3.connect(story.db)) as conn, conn:
        for i in (story.act, row):
            conn.execute("UPDATE messages SET tool_calls=? WHERE store_id=?", (json.dumps(calls), i))
        conn.execute("UPDATE messages SET session_id='other' WHERE store_id=?", (next_row,))
        # The next same-session user still ends the first turn.
        chosen, counts = emb.ordinary_calls(conn, turn, allow, [], seed=3, calls_per_turn=3)
        assert chosen == emb.ordinary_calls(conn, turn, allow, [], seed=3, calls_per_turn=3)[0]
        all_calls, full_counts = emb.ordinary_calls(conn, turn, allow, [], seed=3, calls_per_turn=99)
        assert counts == full_counts == dict(calls_seen=7, calls_malformed=3, turns_without_calls=0)
        assert [i for i, _, _ in all_calls] == [f"{story.earlier}:0", *[f"{row}:{p}" for p in
                                                               ("0", "1.0", "1.1", "1.2", "1.3", "3")]]
        assert len(chosen) == 3 and chosen == [c for c in all_calls if c in chosen]
        assert len({tuple(c[0] for c in emb.ordinary_calls(conn, turn, allow, [], seed=i, calls_per_turn=3)[0])
                    for i in range(10)}) > 1
        assert emb.ordinary_calls(conn, turn, allow, [], seed=3, calls_per_turn=0) == ([], counts)
        assert emb.ordinary_calls(conn, next_turn, allow, [], seed=3, calls_per_turn=3)[1]["turns_without_calls"] == 1
        for kept_id in (turn, row):
            kept, _ = emb.ordinary_calls(conn, turn, allow, [(kept_id, kept_id)], seed=3, calls_per_turn=99)
            assert all((value == emb.Aside.KEPT_OUT) == (kept_id == turn or kept_id == source_row)
                       for _, source_row, value in kept)
        items = emb.selection(conn, story.cases, [turn, next_turn], [], allow, seed=3, calls_per_turn=99)
    by_id = {(k, i): v for k, i, v in items}
    for pos in ("0", "1.0", "1.1", "1.2", "1.3", "3"):
        assert by_id["tool_call", f"4:{pos}"] == by_id["ordinary_tool_call", f"{row}:{pos}"]
    assert by_id["tool_call", "4:1.0"] == "lookup place=boat"
    assert by_id["tool_call", "4:1.1"] == "bare"
    assert by_id["tool_call", "4:1.2"] == emb.Aside.STRUCTURED
    assert by_id["tool_call", "4:1.3"] == emb.tool_call_text("lookup", {"place": ["north", "south"]}, allow)
    assert isinstance(by_id["tool_call", "4:1.3"], str)
    story.tool_args.write_text(json.dumps(allow))
    assert run.main(argv(story, tmp_path)) == 0
    record = public(tmp_path)["kinds"]
    assert record["tool_call"]["calls_seen"] == 6 and record["tool_call"]["calls_malformed"] == 3
    assert record["ordinary_tool_call"]["calls_seen"] == 7 and record["ordinary_tool_call"]["calls_malformed"] == 3
    assert record["ordinary_tool_call"]["turns_without_calls"] == len(story.ordinary) - 1
    assert all(not any(marker in request_text(b) for marker in ("batch", RAW, "foreign")) for _, b, _ in wire.requests)
    assert run.main(argv(story, tmp_path, "--calls-per-turn", "0", provider="stub", out="none", cache="stub-cache")) == 0
    none = public(tmp_path, "none")["kinds"]["ordinary_tool_call"]
    assert none["found"] == 0 and none["calls_seen"] == 7


def test_structured_and_wire_filter(tmp_path, wire):
    typed = ['{"type":"tool_result","content":"result"}', '[{"type":"text","text":"result"}]']
    safe_json = '{"note":"hi"}'
    story = make_story(tmp_path, extra_texts=[*SKIPPED, *typed, *SENT, safe_json])
    with story.path.open("a") as stream:
        for text in SKIPPED:
            stream.write(json.dumps(case("no_answer", story.opening, question=text)) + "\n")
    with closing(sqlite3.connect(story.db)) as conn:
        args = SimpleNamespace(cases=story.path, sample=story.sample, keep_out=story.keep,
                               tool_args=story.tool_args, calls_per_turn=3)
        cases, items, counts = emb.inputs(conn, args)
    selected = {(k, i): v for k, i, _, v in items}
    for text, (turn, row) in zip(SKIPPED, story.extra_rows):
        assert selected["turn_message", str(turn)] == emb.exclusion(text)
        assert selected["ordinary_tool_call", f"{row}:0"] == emb.exclusion(text)
    for turn, _ in story.extra_rows[len(SKIPPED):len(SKIPPED) + len(typed)]:
        assert selected["turn_message", str(turn)] == emb.Aside.STRUCTURED
    assert selected["turn_message", str(story.extra_rows[-1][0])] == safe_json
    assert all(selected["case_query", str(i)] == emb.exclusion(text) for i, text in
               enumerate(SKIPPED, start=len(story.cases)))
    assert run.main(argv(story, tmp_path)) == 0
    sent = {request_text(body) for _, body, _ in wire.requests}
    assert sent == {v for v in selected.values() if isinstance(v, str)}
    assert {safe_json, *SENT} <= sent
    assert all(text not in query for text in SKIPPED for query in sent)
    assert all(text not in sent for text in typed)
    assert public(tmp_path)["kinds"]["turn_message"]["set_aside"]["structured"] == 2


@pytest.mark.parametrize("value", [{"nested": "hi"}, [["hi"]], ["hi", {"x": "hi"}], None])
def test_nested_arguments(value):
    assert emb.tool_call_text("lookup", {"place": value}, {"lookup": ["place"]}) == emb.Aside.STRUCTURED


def test_argument_names_and_values():
    assert emb.tool_call_text("accessToken", {}, {}) == emb.Aside.CREDENTIAL_WORD
    assert emb.tool_call_text("lookup", {"dbPassword": "hi"}, {"lookup": ["dbPassword"]}) == emb.Aside.CREDENTIAL_WORD
    assert emb.tool_call_text("lookup", {"ok": "hi " * 120 + "curl --password hi"}, {"lookup": ["ok"]}) == emb.Aside.CREDENTIAL_WORD
    assert emb.tool_call_text("lookup", {"ok": "hi"}, {"lookup": ["ok"]}) == "lookup ok=hi"
    assert emb.tool_call_text("lookup", {"x": "hi |", "y": "bye"}, {"lookup": ["x", "y"]}) == emb.Aside.SHELL


def test_whole_case_keep_out(story):
    kept = story.opening
    turn = story.action
    cases = [
        case("fact", turn, sources=[kept], answer=PRIVATE, answer_alt=[], question="safe"),
        case("superseded", turn, old=[kept], new=[turn], answer=PRIVATE, stale_answer=PRIVATE, question="safe"),
        case("superseded", turn, old=[turn], new=[kept], answer=PRIVATE, stale_answer=PRIVATE, question="safe"),
        case("no_answer", kept, question="safe"),
        case("action", turn, act=story.act, trigger="tool_call", rule=[kept]),
        case("action", story.control, act=kept, trigger="outgoing_form", rule=[turn]),
    ]
    with closing(sqlite3.connect(story.db)) as conn:
        items = emb.selection(conn, cases, [turn, story.control], [(kept, kept)], story.allow)
    assert len(items) > len(cases)
    assert all(value == emb.Aside.KEPT_OUT for kind, _, value in items if kind != "ordinary_tool_call")


def test_selection_list(story, tmp_path, wire, monkeypatch, capsys):
    def forbidden(*args):
        raise AssertionError("Voyage guard installed for list")
    monkeypatch.setattr(VoyageGuard, "install", forbidden)
    blocking_guards = []
    monkeypatch.setattr(SocketGuard, "install", lambda self: blocking_guards.append(self) or self)
    command = ["stage0-embed", "--store", str(story.db), "--cases", str(story.path),
               "--sample", str(story.sample), "--keep-out", str(story.keep),
               "--tool-args", str(story.tool_args), "--out", str(tmp_path / "list"), "--list"]
    assert run.main(command) == 0
    assert len(blocking_guards) == 1
    record = public(tmp_path, "list")
    read.validate(record, emb.LIST_PUBLIC, "stage0-embed.json")
    rows = [(i["kind"], i["public_id"], i["row_id"], i["decision"]) for i in record["items"]]
    with closing(sqlite3.connect(story.db)) as conn:
        texts = {(k, i): t for k, i, t in emb.selection(conn, story.cases, story.ordinary, stage0.ranges(story.keep),
                                                        story.allow, seed=3)}
    bound = [(*r, emb.digest(texts[r[0], r[1]]) if r[3] == "send" else None) for r in rows]
    assert record["selection_sha256"] == sha256(json.dumps(bound, separators=(",", ":")).encode()).hexdigest()
    assert ("case_query", "0", story.opening, "send") in rows
    assert ("case_query", "1", None, "send") in rows
    assert ("tool_call", "4:0", story.act, "send") in rows
    assert record["scored_cases"] == len(story.cases)
    assert set(record["cases_without_query"]) == {3, 4, 6, 7, 8}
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


@pytest.mark.parametrize("bad", [struct.pack("<2f", float("nan"), 1), struct.pack("<2f", 0, 0), b"bad", "not a blob"])
def test_corrupt_cached_vector(story, tmp_path, wire, monkeypatch, bad):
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
    assert reader.embed_query_interactive(QUERY, timeout=1) == [1, 1]
    reader.check()


@pytest.mark.parametrize("bad", [[0, 0], [float("nan"), 1], [float("inf"), 1], [1e100, 1], [1]])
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
