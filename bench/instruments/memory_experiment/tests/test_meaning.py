"""Set-up V: A whose recall also searches by meaning. The local model is a stand-in that is importable only in the tool
process, where the real one would be; everything else (the embedding of the store, stage 1, the gate, the route) is real."""

import json
import shutil
import sqlite3
import subprocess
import sys
import sysconfig
import time
from contextlib import ExitStack, closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError
from bench.instruments.memory_experiment import (asof, before_judging, chain, claude_route, fixture, meaning, prompt, reader,
                                                 run, stage0_local)
from bench.instruments.memory_experiment.tests import test_route as fixtures
from bench.instruments.memory_experiment.tests.test_route import REPO, Protocol, fake, login, private_folder

places = fixtures.places
SAID = "The ferry to Lindholm leaves from the north pier."
LATER = "A note written after that moment about the ferry and the pier."
QUESTION = "Where does the ferry leave from?"
# The stand-in's own switches, for the queries and the start: files beside the model, and words in a query.
SWITCHES = '''
_start, _query = TextEmbedding.__init__, TextEmbedding.query_embed


def start(self, **given):
    self.broken = Path(given["cache_dir"]) / "broken"  # it fails after the start
    slow = Path(given["cache_dir"]) / "slow"
    time.sleep(float(slow.read_text()) if slow.exists() else 0)
    _start(self, **given)


def query_embed(self, texts):
    if any("zqfails" in text or text != "warmup" and self.broken.exists() for text in texts):
        raise RuntimeError("made up")
    return _query(self, texts)


TextEmbedding.__init__, TextEmbedding.query_embed = start, query_embed
'''


@pytest.fixture(scope="module")
def local(tmp_path_factory):
    """The README's order: stage0-local on the closed copy, then stage 1 with the vectors carried; and a Python whose
    process finds the stand-in, as the real one finds the installed library."""
    base = tmp_path_factory.mktemp("local")
    source = base / "source"  # the closed copy has a folder of its own
    for folder in (base / "home", base / "modules", base / "model", source, source / "home", source / "home" / asof.PAYLOADS):
        private_folder(folder)
    with fixture.Clock() as clock_, ExitStack() as stack:
        w = fixture.Writer(source / "store", source / "home", clock_, stack)
        ids = [w.say("s", "c", "user", text) for text in (SAID, "The garden is dry.", "The shed is locked.")]
        w.summarize("s", ids, "Of the pier, the garden and the shed.")
        turn = w.say("s", "c", "user", "Good morning.")
        late = w.say("s", "c", "user", LATER)
    with closing(sqlite3.connect(source / "store")) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
    code = (Path(__file__).with_name("fake_local_model.py")).read_text(encoding="utf-8")
    head, tail = code.split("# In each worker:")
    (base / "modules" / "fastembed.py").write_text(head + SWITCHES + "\n\n# In each worker:" + tail, encoding="utf-8")
    for name in ("fastembed", "onnxruntime"):
        info = base / "modules" / f"{name}-1.0.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Name: {name}\nVersion: 1.0\n")
    (base / "model" / "weights.onnx").write_bytes(b"fake weights")
    (base / "model" / "tokenizer.json").write_text("{}")
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(base / "python")], check=True, timeout=120)
    inside = next((base / "python").glob("lib/python3*/site-packages")) if sys.platform != "win32" else None
    (inside / "stand-in.pth").write_text(f"{base / 'modules'}\n{sysconfig.get_path('purelib')}\n")
    python = str(base / "python" / "bin" / "python")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(base / "home"), "HERMES_HOME": str(base / "home"), "LANG": "C.UTF-8",
           "PYTHONPATH": str(REPO)}
    done = subprocess.run([python, "-B", str(base / "modules" / "fastembed.py"), "stage0-local", "--store", str(source / "store"),
                           "--work", str(base / "work"), "--out", str(base / "local"), "--model-cache", str(base / "model"),
                           "--processes", "1", "--allow-estimate"], env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    case = {"turn": turn, "question": QUESTION, "expected": "the north pier", "holds": ids[0], "kind": "old fact", "set": "new"}
    path = base / "cases.jsonl"
    path.write_text(json.dumps(case) + "\n", encoding="utf-8")
    payloads = source / "home" / asof.PAYLOADS
    run.asof(base / "work" / "lcm.db", payloads, path, base / "built", carry_vectors=True)
    run.asof(source / "store", payloads, path, base / "plain")
    return SimpleNamespace(base=base, path=path, turn=turn, late=late, ids=ids, python=python, model=base / "model",
                           record=base / "local" / "stage0-local.json", built=base / "built", plain=base / "plain",
                           folder=run.folder(base / "built", turn))


def given(local, **more):
    saved = read.load_public(local.record, stage0_local.PUBLIC)
    return {"folder": str(local.model), "model": meaning.MODEL, **{key: saved[key] for key in meaning.FILES}, **more}


def spec_of(local, tmp_path, arm, **more):
    """The gate's own file for one set-up, as the route writes it."""
    path, log, moment = fixtures.server_spec(tmp_path, local.folder, arm)
    spec = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**spec, **({"vectors": given(local)} if arm == "V" else {}), **more}), encoding="utf-8")
    return path, log, moment


def entries(log):
    return [json.loads(line) for line in Path(log).read_text(encoding="utf-8").splitlines()]


def recall(server, query, **more):
    text, refused = server.call("lcm_recall", {"query": query, **more})
    assert not refused
    return json.loads(text)


def session(local, tmp_path, places, steps, arm="V", *, seconds=60.0, vectors=None, grace=2.0, stored=None, **plan):
    program = fake(tmp_path, [{"steps": steps}], **plan)
    route = claude_route.ClaudeReader(login(program, places), python=local.python)
    moment = prompt.Moment.from_folder(stored or local.folder)
    tools = reader.Gate(arm, moment).definitions
    for name in ("private", "home"):
        private_folder(tmp_path / name, exist_ok=True)
    spec = {"root": str(REPO), "home": str(tmp_path / "home"), "counter": chain.counter(), "private": str(tmp_path / "private"),
            "folder": str(stored or local.folder), "arm": arm, "cap": reader.CAP, "budget": prompt.ANSWERS, "definitions": tools,
            "export": None, "export_sha256": None, **({"vectors": vectors or given(local)} if arm == "V" else {})}
    return reader.ask_session(route, fixtures.shown_for(moment, arm, tools), spec, seconds=seconds, grace=grace)


def look(query, **more):
    return {"call": "mcp__store__lcm_recall", "arguments": {"query": query, **more}}


DONE = {"reply": "From the north pier."}


def test_V_finds_by_meaning_and_only_what_stood_before_T(local, tmp_path):
    """The later note is found by its own words in the embedded store, by meaning too, and by nothing at T."""
    path, log, _ = spec_of(local, tmp_path, "V")
    server = Protocol(path, python=local.python)
    server.ask("initialize")
    found, later = recall(server, SAID), recall(server, LATER)
    server.close()
    hit = next(hit for hit in found["hits"] if hit["store_id"] == local.ids[0])
    assert "chunk" in hit["arms"] and found["provenance"]["coverage"]["chunk"] in meaning.WITH
    assert found["provenance"]["coverage"]["summary"] in meaning.WITH and found["degraded"] is False
    assert local.late not in {hit.get("store_id") for hit in later["hits"]} and LATER not in json.dumps({**later, "query": None})
    with closing(sqlite3.connect(local.base / "work" / "lcm.db")) as conn, closing(sqlite3.connect(local.folder / asof.STORE)) as at_t:
        rows = [{row[0] for row in db.execute("SELECT store_id FROM lcm_chunk_meta")} for db in (conn, at_t)]
    assert local.late in rows[0] and rows[1] == set(local.ids)  # its vector stands in the whole store and not at T
    log = entries(log)
    assert {"vectors": True} in log and [entry["searches_by_meaning"] for entry in log if "tool_calls" in entry] == [1, 2]
    allowed = {"PATH", "HOME", "HERMES_HOME", "LANG", "LC_ALL", "TMPDIR", "ORT_DISABLE_TELEMETRY", "HF_HUB_OFFLINE",
               "FASTEMBED_CACHE_PATH", "STAGE0_NETWORK_DENIED"}
    assert set(log[0]["environment"]) <= allowed and {"HF_HUB_OFFLINE", "FASTEMBED_CACHE_PATH"} <= set(log[0]["environment"])
    assert sys.platform != "darwin" or "STAGE0_NETWORK_DENIED" in log[0]["environment"]  # the system's own block is on


def test_V_differs_from_A_in_the_search_alone(local, tmp_path, places, monkeypatch):
    """The whole request byte by byte (every flag, the system text, the prompt), the limits, the tools and every other
    tool's answers. Named as different: the random name of the gate's own file, and in it the set-up, its log and the model."""
    asked, specs = [], []
    child, write = claude_route.ClaudeReader.run_child, claude_route.private_write
    monkeypatch.setattr(claude_route.ClaudeReader, "run_child", lambda self, flags, text, seconds, *a, **k: (
        asked.append((flags, text, seconds)), child(self, flags, text, seconds, *a, **k))[1])
    monkeypatch.setattr(claude_route, "private_write", lambda path, text: (
        specs.append((str(path), json.loads(text))) if "gate-" in str(path) else None, write(path, text))[1])
    whole = tmp_path / "whole"
    whole.mkdir()
    for arm in ("A", "V"):
        assert session(local, tmp_path, places, [DONE], arm)[0] == "reply"
    (flags, text, seconds), (flags_v, text_v, seconds_v) = asked
    (name, a), (name_v, v) = specs
    assert name != name_v and [flag.replace(name_v, name) for flag in flags_v] == flags
    assert (text_v.encode(), seconds_v) == (text.encode(), seconds)
    assert {key for key in {*a, *v} if a.get(key) != v.get(key)} == {"arm", "log", "vectors"}
    assert json.dumps(a["definitions"]) == json.dumps(v["definitions"]) and prompt.changed(prompt.SETUPS["V"]) == {"vectors"}
    moment = prompt.Moment.from_folder(local.folder)
    with moment:
        tools = chain.tool_lists(moment, ("A", "V"))
        case = json.loads(local.path.read_text(encoding="utf-8"))
        found = prompt.evidence(moment, case, tools)
        assert prompt.render(moment, found, "V", case, tools["V"]) == prompt.render(moment, found, "A", case, tools["A"])
    calls = [("lcm_grep", {"query": "ferry"}), ("lcm_expand", {"store_id": local.ids[0]}), ("lcm_expand", {"node_id": 1}),
             ("lcm_describe", {"node_id": 1}), ("lcm_load_session", {"session_id": "s"}), ("search", {"query": "x"})]
    answers = []
    for arm in ("A", "V"):
        path, _, _ = spec_of(local, whole, arm)
        server = Protocol(path, python=local.python)
        assert server.ask("initialize") and server.ask("tools/list")
        answers.append(([server.call(*call) for call in calls], recall(server, SAID)["provenance"]["coverage"]["chunk"]))
        server.close()
    assert answers[0][0] == answers[1][0] and answers[0][1] == "disabled" != answers[1][1]


@pytest.mark.parametrize("answer, kind", [
    ({"provenance": {"coverage": {"fts": "ok", "summary": "full", "chunk": "full_approx"}}}, "by meaning"),
    ({"provenance": {"coverage": {"fts": "ok", "summary": "full", "chunk": "none"}}}, "without"),
    ({"provenance": {"coverage": {"fts": "ok", "summary": "disabled", "chunk": "disabled"}}}, "without"),
    ({"provenance": {"coverage": {"fts": "ok"}}}, "without"), ({"hits": []}, "without"), ([], "without"),
    ({"provenance": {"coverage": {"fts": "ok", "summary": "none"}}, "timeout": True}, "late"),
    ({"provenance": {"coverage": {"fts": "ok", "summary": "none", "chunk": "none"}}, "degraded_reason":
      "query embedding failed: fastembed embedding circuit is cooling down"}, "late"),
    ({"error": "deadline", "timeout": True}, "late"), ({"error": "query is required"}, None),
    ({"error": "Error executing lcm_recall: made up"}, "without")])
def test_what_an_answer_says_of_its_search(answer, kind):
    assert meaning.searched(json.dumps(answer), 8.0, 9.0) == (kind, kind == "late")


HIT = {"kind": "message_excerpt", "snippet": SAID, "role": "user", "from_current_session": False, "session_id": "s", "timestamp": 1.0}
WHOLE = {"summary": (0, "full"), "chunk": (0, "full")}  # what each search by meaning does: when it ends, and with what
CUT, FAULT = sqlite3.OperationalError("interrupted"), sqlite3.OperationalError("disk I/O error")


@pytest.mark.parametrize("searches, more, counted", [  # counted: by meaning, without, out of time
    (WHOLE, {}, (1, 0, 0)), (WHOLE, {"words": "capped"}, (1, 0, 0)), ({"chunk": (8.1, "full")}, {"words": "capped"}, (1, 0, 0)),
    ({"chunk": (8.1, CUT)}, {}, (0, 0, 1)), ({"summary": (8.1, CUT)}, {}, (0, 0, 1)),
    ({"summary": (8.1, CUT)}, {"include": "summaries"}, (0, 0, 1)), ({"chunk": (8.1, CUT)}, {"words": "capped"}, (0, 0, 1)),
    ({"chunk": (7.8, CUT)}, {}, (0, 1, 0)), ({"chunk": (7.8, CUT)}, {"words": "capped"}, (0, 1, 0)),
    ({"chunk": (0.1, FAULT)}, {}, (0, 1, 0)), ({"chunk": (8.1, FAULT)}, {}, (0, 1, 0)),
    ({"chunk": (8.1, TimeoutError())}, {}, (0, 0, 1)),  # the product says "timeout" itself: still one
    ({"summary": (8.1, "read back")}, {}, (0, 0, 1)), ({"summary": (0.1, "read back")}, {}, (0, 1, 0)),
    ({}, {"embedding": "slow"}, (0, 0, 1)), ({}, {"embedding": "no worker"}, (0, 0, 1)), ({}, {"embedding": "broken"}, (0, 1, 0)),
    ({"chunk": (8.1, "bounded")}, {}, (1, 0, 1)), ({"summary": (8.1, "bounded")}, {"include": "summaries"}, (1, 0, 1)),
    ({"chunk": (8.1, "bounded, nothing")}, {}, (1, 0, 1)),
    ({"chunk": (8.1, "bounded, nothing")}, {"include": "verbatim"}, (0, 0, 1))])
def test_a_recall_that_the_time_limit_cut_counts_once_as_that(local, monkeypatch, searches, more, counted):
    """The product's own answers, its searches replaced and its clock set by hand: ended by its limit is no missing vector,
    and a fault is no end of time."""
    import threading

    from hermes_lcm import embedding_maintenance, embedding_provider, mcp_reader, tools
    from hermes_lcm.vector_store import KNNResult

    clock, begun = [100.0], 100.0

    def ends(arm, *result):
        def search(*args, **kwargs):
            at, what = {**WHOLE, **searches}[arm]
            ended = max(clock[0], begun + at)
            clock[0] = clock[0] if what == "read back" else ended
            if isinstance(what, Exception):
                raise what
            if what == "read back":  # the vectors were read whole, and their hits are not
                monkeypatch.setattr(tools, "run_knn", lambda *a, **k: KNNResult([("1", 1.0, "summary")], coverage="full"))
                monkeypatch.setattr(tools, "hydrate_semantic_nodes", lambda *a, **k: read_back(ended))
                return summary_arm(*args, **kwargs)
            return ([] if "nothing" in what else [{**HIT, "store_id": local.ids[0]}], what.split(",")[0], None, None, *result)
        return search

    def read_back(ended):
        clock[0] = ended
        raise CUT

    def words(*args, deadline, **kwargs):
        clock[0] = max(clock[0], deadline)
        return [], {"timeout": True}

    def embed(*args, **kwargs):
        def late():
            time.sleep(0.2)
        if more.get("embedding") == "broken":
            raise RuntimeError("made up")
        if "embedding" in more:
            monkeypatch.setattr(embedding_provider, "_LOCAL_EMBED_WORKER_SLOTS",
                                threading.BoundedSemaphore(1) if more["embedding"] == "slow" else SimpleNamespace(acquire=lambda timeout: False))
            embedding_provider._run_blocking_with_deadline(late, timeout=0.01, provider="FastEmbed")
        return [1.0, 0.0]
    summary_arm = tools._lcm_recall_summary_arm
    provider = SimpleNamespace(provider_id="fastembed", model_id=meaning.MODEL)
    monkeypatch.setattr(mcp_reader.StoreReader, "_embedding_gate", lambda self, conn: (True, []))
    monkeypatch.setattr(embedding_maintenance, "local_model_state", lambda config: ("present",))
    for name, value in {"probe_provider_availability": lambda config: {"available": True}, "_resolve_recall_provider": lambda *a, **k: provider,
                        "_lcm_recall_has_usable_vector_corpus": lambda *a, **k: True, "_lcm_grep_embed_query": embed,
                        "_lcm_recall_summary_arm": ends("summary", [], None), "_lcm_recall_chunk_arm": ends("chunk"),
                        **({"_lcm_recall_fts_arm": words} if "words" in more else {})}.items():
        monkeypatch.setattr(tools, name, value)
    monkeypatch.setattr(tools.time, "monotonic", lambda: clock[0])
    moment = prompt.Moment.from_folder(local.folder)
    gate = reader.Gate("V", moment, mcp_reader.StoreReader(moment.db, moment.home, config=moment.config(vectors=True), environ={}))
    text, refused = gate.call("lcm_recall", {"query": SAID, "include": more.get("include", "all")})
    assert not refused and (gate.by_meaning, int(gate.without), gate.late) == counted, text


def test_a_session_whose_recall_ran_without_vectors_has_failed(local, tmp_path, places):
    """A model that fails on one query is no answer of V, also when the session went on to a reply; a call that recall
    refuses for its arguments, and a session that never asks it, are none."""
    for i, (steps, outcome, by_meaning, without) in enumerate((
            ([look(SAID), DONE], "reply", 1, 0), ([look(SAID), look("zqfails now"), DONE], "route error", 2 - 1, 1),
            ([look(" "), DONE], "reply", 0, 0), ([DONE], "reply", 0, 0),
            ([look(SAID, include="summaries"), look(SAID, include="verbatim"), DONE], "reply", 2, 0))):
        folder = tmp_path / str(i)
        folder.mkdir()
        got, reply, _, counts, _ = session(local, folder, places, steps)
        assert (got, counts["searches_by_meaning"], counts["without_vectors"]) == (outcome, by_meaning, without), steps
        assert (reply is None) == (outcome != "reply")
    folder = tmp_path / "a"
    folder.mkdir()
    counts = session(local, folder, places, [look("zqfails now"), DONE], "A")[3]
    assert not set(reader.MEANING) & set(counts)  # A's record stays as it was


def test_a_model_that_is_not_the_stores_fails_the_session_without_a_call(local, tmp_path, places):
    """Another file of the same name, or none, or a store without vectors: the session has failed, whatever its reader did."""
    for name, vectors, stored in (("other", given(local, model_sha256="0" * 64), None),
                                  ("none", given(local, folder=str(tmp_path / "nowhere")), None),
                                  ("plain", None, local.plain / local.folder.name)):
        folder = tmp_path / name
        folder.mkdir()
        got, _, _, counts, _ = session(local, folder, places, [{"sleep": 4}, DONE], vectors=vectors, stored=stored)
        assert (got, counts["without_vectors"], counts["tool_calls"]) == ("route error", 1, 0)


def test_the_time_the_model_takes_is_not_the_sessions(local, tmp_path, places):
    """A model that takes longer than the whole session may: the call that waits for it moves the limit by what it
    waited, and by no more."""
    slow = local.model / "slow"
    try:
        slow.write_text("6")
        for name, steps, outcome in (("waits", [look(SAID), DONE], "reply"), ("idles", [look(SAID), {"sleep": 30}, DONE], "timeout")):
            folder = tmp_path / name
            folder.mkdir()
            started = time.monotonic()
            got, _, _, counts, log = session(local, folder, places, steps, seconds=5.0, grace=0.3)
            whole, waited = time.monotonic() - started, sum(entry.get("waited", 0) for entry in log)
            assert got == outcome and waited > 3 and counts["searches_by_meaning"] == 1, name
            assert 0 < counts["seconds"] <= whole - waited + 0.01  # the wait is not the session's time
            assert outcome == "reply" or time.monotonic() - started < 5 + waited + 8
    finally:
        slow.unlink()


@pytest.fixture
def slow(local):
    """The model takes as long as this file says."""
    place = local.model / "slow"
    yield place
    place.unlink()


@pytest.mark.parametrize("kills", [True, False])  # the command line kills its tool server at its end, or waits for it
@pytest.mark.parametrize("good", [True, False])
def test_a_reply_before_the_model_is_there_waits_for_the_proof(local, tmp_path, places, slow, good, kills):
    """The load is settled before the session counts: a wrong model is not taken for a good one because nothing was said
    of it yet; with the right one the reply stays as it was. The wait is in no limit and in no reported time."""
    slow.write_text("7")
    started = time.monotonic()
    got, reply, _, counts, log = session(local, tmp_path, places, [DONE], seconds=6.0, grace=0.3, kills=kills,
                                         vectors=given(local, **({} if good else {"model_sha256": "0" * 64})))
    whole = time.monotonic() - started
    assert (got, reply, counts["without_vectors"]) == (("reply", DONE["reply"], 0) if good else ("route error", None, 1)), log
    assert whole > 7 and counts["seconds"] < whole - 3 and (counts["tool_calls"], counts["searches_by_meaning"]) == (0, 0)


def test_a_load_that_does_not_end_is_unknown_and_never_zero(local, tmp_path, places, slow, monkeypatch):
    """No word of the gate is no proof: the session has failed. The wait that was cut short is credited like a whole one."""
    monkeypatch.setattr(claude_route, "LOAD_SECONDS", 3.0, raising=False)
    slow.write_text("90")
    started = time.monotonic()
    got, reply, _, counts, log = session(local, tmp_path, places, [DONE], kills=True)
    assert (got, reply, counts["without_vectors"]) == ("route error", None, "unknown"), log
    assert any("waits_since" in entry for entry in log) and not any("waited" in entry for entry in log)
    assert 0 < counts["seconds"] < time.monotonic() - started - 2.5 and time.monotonic() - started < 25  # and no longer


def test_a_session_of_V_that_gave_no_result_is_unknown_and_stops_the_run(local, tmp_path, places, monkeypatch):
    """The route's worker raised: nobody saw the vectors. The case is asked again; were it kept, the check would refuse."""
    monkeypatch.setenv("HOME", str(tmp_path))
    real = claude_route.ClaudeReader.session

    def raised(self, shown, tools, spec, seconds):
        if spec["arm"] == "V":
            raise RuntimeError("made up")
        return real(self, shown, tools, spec, seconds)
    monkeypatch.setattr(claude_route.ClaudeReader, "session", raised)
    got, reply, _, counts, _ = session(local, tmp_path, places, [DONE])
    assert (got, reply, counts.get("without_vectors")) == ("route error", None, "unknown")
    assert "without_vectors" not in session(local, tmp_path, places, [DONE], "A")[3]
    held = before_judging.sessions_of([({"cases": [{"case": i, "arms": {"V": row}} for i, row in enumerate(
        ({"outcome": "reply", "searches_by_meaning": 1, "without_vectors": 0}, {"outcome": got, **counts}))]},)])[0]
    assert held["V"]["without_vectors"] == 1 and not before_judging.by_meaning(held)
    with pytest.raises(reader.VectorStop):
        chained(local, tmp_path, places, "run")


def chained(local, tmp_path, places, out, arms=("A", "S", "V"), *, built=None, route=None, steps=None, **options):
    """A run of these set-ups through the fake command line."""
    today = prompt.day_of(prompt.Moment.from_folder(local.folder).t_time)
    program = fake(tmp_path, [{"if": prompt.CONTROL, "steps": [{"reply": today}]},
                              {"if": "Answer the question only. Today", "steps": [DONE]}, {"steps": steps or [look(SAID), DONE]}])
    route = route or claude_route.ClaudeReader(login(program, places), python=local.python)
    options = {"model_cache": local.model, "local_record": local.record, **options}
    return chain.chain(built or local.built, local.path, tmp_path / out, route, None, arms=arms, readers_only=True, **options), program


def test_V_beside_A_and_S_from_the_embedded_store_to_the_check(local, tmp_path, places, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    record, _ = chained(local, tmp_path, places, "run")
    entry = record["cases"][0]["arms"]
    assert {arm: line["outcome"] for arm, line in entry.items()} == dict.fromkeys(("A", "S", "V"), "reply")
    assert (entry["V"]["searches_by_meaning"], entry["V"]["without_vectors"]) == (1, 0) and record["vectors"] == {
        key: value for key, value in given(local).items() if key != "folder"}
    assert not set(reader.MEANING) & {*entry["A"], *entry["S"]} and entry["A"]["prompt_tokens"] == entry["V"]["prompt_tokens"]
    loaded = [(read.load_public(tmp_path / "run" / chain.READERS_PUBLIC, chain.READERS_RUN),)]
    sessions, _ = before_judging.sessions_of(loaded)
    assert before_judging.by_meaning(sessions) and (sessions["V"]["searched_by_meaning"], sessions["V"]["without_vectors"]) == (1, 0)
    assert "without_vectors" not in sessions["A"]
    with pytest.raises(RehearsalError, match="another local model"):  # the run is bound to its model
        saved = json.loads(local.record.read_text(encoding="utf-8"))
        (tmp_path / "other.json").write_text(json.dumps({**saved, "model_sha256": "0" * 64}), encoding="utf-8")
        chained(local, tmp_path, places, "run", local_record=tmp_path / "other.json")


@pytest.mark.parametrize("change, held", [({}, True), ({"without_vectors": 1}, False), ({"without_vectors": "unknown"}, False),
                                          ({"searches_by_meaning": 0}, False)])
def test_the_check_wants_vectors_in_every_session_of_V(change, held):
    """A session whose record does not speak of vectors is no proof of them, failed or not; a prompt that could not be
    built is no session."""
    good = {"outcome": "reply", "searches_by_meaning": 1, "without_vectors": 0}

    def sessions(*rows):
        return before_judging.sessions_of([({"cases": [{"case": i, "arms": {"V": row}} for i, row in enumerate(rows)]},)])[0]
    assert before_judging.by_meaning(sessions({**good, **change})) is held
    assert before_judging.by_meaning(sessions(good, {**good, "searches_by_meaning": 0}, {"outcome": "timeout", "without_vectors": 0}))
    assert not before_judging.by_meaning(sessions(good, {"outcome": "timeout"}))
    assert before_judging.by_meaning(sessions(good, chain.unbuilt(True))) and not before_judging.by_meaning(sessions(chain.unbuilt(True)))
    for value, allowed in ((0, True), (1, True), ("unknown", True), ("none", False), (None, False), (True, False)):
        assert chain.MEANING["without_vectors?"](value) is allowed
    assert not before_judging.by_meaning(sessions(good, {"outcome": "reply"})) and before_judging.by_meaning({})
    assert before_judging.CONDITIONS[-1].startswith("every session of V had its vectors")


def test_what_V_lacks_is_refused_before_a_session_is_paid(local, tmp_path, places, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    saved = json.loads(local.record.read_text(encoding="utf-8"))
    changed = {}
    for name, change in (("model", {"model": "another/model"}), ("stopped", {"stopped": "time_limit"}), ("file", {"tokenizer_sha256": "0" * 64}),
                         ("size", {"dimension": 4})):
        changed[name] = tmp_path / f"{name}.json"
        changed[name].write_text(json.dumps({**saved, **change}), encoding="utf-8")
    empty = tmp_path / "empty"
    empty.mkdir()
    folders = {"plain": {"built": local.plain}, "cache": {"model_cache": None}, "record": {"local_record": None},
               "model": {"local_record": changed["model"]}, "stopped": {"local_record": changed["stopped"]},
               "size": {"local_record": changed["size"]}, "file": {"local_record": changed["file"]}, "empty": {"model_cache": empty}}
    words = {"plain": "--carry-vectors", "cache": "--model-cache", "record": "--local-record", "model": "root.model is outside the allowlist",
             "stopped": "run that stopped", "size": "does not hold the local model's vectors", "file": "could not load",
             "empty": "could not load"}
    for name, options in folders.items():
        with pytest.raises(RehearsalError, match=words[name]):
            chained(local, tmp_path, places, f"out-{name}", **options)
        assert (tmp_path / f"out-{name}").exists() is (name in ("file", "empty"))
        assert not (tmp_path / f"out-{name}" / chain.PRIVATE / chain.SESSIONS).exists()
    assert not [e for e in fixtures.records_of(str(tmp_path / "fake" / "claude")) if "-p" in e["args"]]  # nothing was paid
    with pytest.raises(RehearsalError, match="only on a session route"):
        chained(local, tmp_path, places, "loop", route=reader.ScriptedReader([]))
    with pytest.raises(RehearsalError, match="does not ask"):
        chained(local, tmp_path, places, "without", arms=("A", "S"))


def test_a_vector_missing_for_a_row_that_was_kept_is_refused(local, tmp_path):
    """The product's own receipt of the embedding is asked in every moment."""
    folder = tmp_path / "moment"
    shutil.copytree(local.folder, folder)
    entry, saved = {"vector_counts": {"lcm_chunk_meta": 3}}, meaning.saved_model(local.record)
    meaning.check_store(folder, entry, saved)
    with closing(sqlite3.connect(folder / asof.STORE)) as conn, conn:
        conn.execute("DELETE FROM metadata WHERE key LIKE 'embedding_catchup:%'")
    with pytest.raises(RehearsalError, match="carried vectors unavailable"):
        meaning.check_store(folder, entry, saved)
    with pytest.raises(RehearsalError, match="holds no vectors"):
        meaning.check_store(folder, {}, saved)


@pytest.mark.parametrize("table", ["lcm_embedding_vectors", "lcm_chunk_vectors"])
def test_a_moment_without_one_vector_for_each_search_is_refused(local, tmp_path, monkeypatch, table):
    """A moment before the first summary: its recall would search by meaning in one place of two."""
    checked = asof.check_vector_catchup
    monkeypatch.setattr(asof, "check_vector_catchup", lambda *given: pytest.fail("after the count"))
    built = tmp_path / "built"
    shutil.copytree(local.built, built)
    with closing(sqlite3.connect(run.folder(built, local.turn) / asof.STORE)) as conn, conn:
        conn.execute(f"DELETE FROM {table}")
    entry, saved = {"vector_counts": {"lcm_chunk_meta": 3}}, meaning.saved_model(local.record)
    with pytest.raises(RehearsalError, match="does not hold the local model's vectors"):
        meaning.check_store(run.folder(built, local.turn), entry, saved)
    monkeypatch.setattr(asof, "check_vector_catchup", checked)
    meaning.check_store(local.folder, entry, saved)


def test_a_session_of_V_without_vectors_stops_the_run_and_the_same_command_does_the_case_again(local, tmp_path, places, monkeypatch):
    """Nothing of the case is kept and nothing more is asked; then the whole case runs again, no session of it alone, and
    what ran before stays counted apart."""
    monkeypatch.setenv("HOME", str(tmp_path))

    def asked():
        return [e for e in fixtures.records_of(str(tmp_path / "fake" / "claude")) if "-p" in e["args"]]
    monkeypatch.setattr(chain.random.Random, "shuffle", lambda self, arms: arms.sort(key=("A", "V", "S").index))
    broken = local.model / "broken"
    broken.touch()
    try:
        with pytest.raises(reader.VectorStop) as stop:
            chained(local, tmp_path, places, "run")
    finally:
        broken.unlink()
    private = tmp_path / "run" / chain.PRIVATE
    assert len(asked()) == 2 and not list((private / chain.CASES).glob("*")) and not (tmp_path / "run" / chain.READERS_PUBLIC).exists()
    assert "set-up V had no vectors" in stop.value.line and "run the same command to continue the run" in stop.value.line
    audit = json.loads((private / "audit.json").read_text(encoding="utf-8"))
    assert audit["last_provider_stop"] == {"error": "no vectors"} and audit["provider_stops"]["reader"] == 1
    record, _ = chained(local, tmp_path, places, "run")
    assert {arm: line["outcome"] for arm, line in record["cases"][0]["arms"].items()} == dict.fromkeys(("A", "S", "V"), "reply")
    assert record["cases"][0]["arms"]["V"]["without_vectors"] == 0
    assert record["sessions_started"]["reader"] == 5 and record["sessions_counted"]["reader"] == 3
    assert record["abandoned"]["sessions"]["reader"] == 2 and record["last_provider_stop"] == {"error": "no vectors"}


def test_a_control_session_of_V_without_vectors_stops_the_run_too(local, tmp_path, places, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    ask = reader.ask_session

    def broken(route, shown, spec, **more):
        found = ask(route, shown, spec, **more)
        return (*found[:3], {**found[3], "without_vectors": int(spec["arm"] == "V" and prompt.CONTROL in shown.user)}, found[4])
    monkeypatch.setattr(reader, "ask_session", broken)
    with pytest.raises(reader.VectorStop) as stop:
        chained(local, tmp_path, places, "run")
    assert stop.value.kind == "control" and "V" not in json.loads((tmp_path / "run" / chain.PRIVATE / chain.CONTROL).read_text("utf-8"))


def test_a_run_that_does_not_name_V_is_as_before():
    assert list(prompt.SETUPS)[:-1] == [*prompt.ARMS, "S"] and "V" not in chain.chosen(None)
    config, moment = {}, prompt.Moment("store", "home", "s", 1.0)
    for vectors in (False, True):
        config[vectors] = vars(moment.config(vectors))
    changed = {key for key in config[True] if config[True][key] != config[False][key]}
    assert changed == {"embeddings_enabled", "embedding_model"} and not config[False]["embeddings_enabled"]
    assert config[True]["embedding_provider"] == "fastembed"
