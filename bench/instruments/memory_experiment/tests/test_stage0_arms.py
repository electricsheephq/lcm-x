"""Generated-store proof of the count-only retrieval arms."""

import argparse
import hashlib
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import ExitStack, closing
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.memory_experiment import asof, fixture, run, stage0, stage0_arms as arms
from bench.instruments.memory_experiment.tests.test_stage0 import args_for, case, write_cases, sample_args
from bench.instruments.memory_experiment.tests.test_stage0_local import call, model  # noqa: F401 - shared fake cache fixture

MARKER = "zqstage0armsprivate"


@pytest.fixture(autouse=True)
def guard_only_in_child(monkeypatch):
    # CLI calls in these unit tests use the fake providers; the subprocess test
    # installs the irreversible real audit hook in a fresh process.
    from bench.instruments.exact_rerun_rehearsal.safety import SocketGuard

    monkeypatch.setattr(SocketGuard, "install", lambda self: self)


def parse(argv):
    parser = argparse.ArgumentParser()
    stage0.arguments(parser.add_subparsers(dest="command"))
    return parser.parse_args(argv)


@pytest.fixture
def story(tmp_path, model, request):  # noqa: F811 - pytest injects the imported cache fixture
    src = tmp_path / (MARKER + "source")
    src.mkdir()
    home = src / "home"
    home.mkdir()
    payloads = home / asof.PAYLOADS
    payloads.mkdir()
    db = src / "story.db"
    question = MARKER + " always validate the destination"
    with fixture.Clock() as clock, ExitStack() as stack:
        w = fixture.Writer(db, home, clock, stack)
        old = w.say("s", "c", "user", question)
        other = w.say("other", "other", "assistant", MARKER + " unrelated topic")
        w.summarize("s", [old], MARKER + " summary", level=1)
        tail = w.say("s", "c", "user", question + " tail")
        turn = w.say("s", "c", "user", question + " ")  # the same vector as the old row, not the same words
        act = w.say("s", "c", "assistant", MARKER + " outgoing", tool_calls=[{
            "type": "function", "id": "1", "function": {"name": "wrapper", "arguments": json.dumps({"calls": [
                {"tool": "lookup", "args": {"target": MARKER}}, {"tool": "wrapper", "args": {}}, {}]})}}])
        new = w.say("s", "c", "user", MARKER + " replaced rule")
        ordinary = [w.say("s", "c", "user", MARKER + f" ordinary {i}") for i in range(5)]
        last_time = clock.now
    code, copy, out, error = call(tmp_path, db, model, "arms", processes=1, guard_only=getattr(request, "param", False))
    assert code == 0, error
    cases = [case("fact", turn, sources=[old], answer=MARKER, answer_alt=[], question=question),
             case("superseded", turn, old=[old], new=[new], answer=MARKER, stale_answer=question),
             case("no_answer", turn, question=MARKER + " unknown"),
             case("action", turn, act=act, trigger="tool_call", rule=[old], rule_in_prompt=False, expected=MARKER, pair=MARKER),
             case("correct_action", turn, act=act, trigger="outgoing_form", rule=[old], rule_in_prompt=False,
                  expected=MARKER, pair=MARKER, cued=True)]
    path = write_cases(tmp_path / (MARKER + "cases"), cases)
    allow = tmp_path / (MARKER + "tools")
    allow.write_text(json.dumps({"lookup": ["target"], "$wrappers": {"wrapper": {"list_key": "calls", "name_key": "tool", "arguments_key": "args"}}}))
    patterns = tmp_path / (MARKER + "patterns")
    patterns.write_text(MARKER + " always validate\n")
    return SimpleNamespace(db=copy / "lcm.db", payloads=payloads, path=path, old=old, other=other, tail=tail, gap=tail,
                           turn=turn, act=act, new=new, ordinary=ordinary, question=question, cases=cases, last_time=last_time,
                           extra=["--arms", "--carry-vectors", "--model-cache", model, "--local-record", out / "stage0-local.json",
                                  "--tool-args", allow, "--rule-patterns", patterns], model=model)


@pytest.fixture
def fake(monkeypatch):
    from hermes_lcm import embedding_provider

    monkeypatch.setattr("socket.has_ipv6", False)
    from bench.instruments.memory_experiment.tests.fake_local_model import TextEmbedding

    monkeypatch.setattr(embedding_provider, "_load_fastembed", lambda: TextEmbedding)
    return TextEmbedding


def measure(story, tmp_path, *extra):
    args = parse(args_for(story, tmp_path, *story.extra, *extra))
    record = stage0.run(args)
    read.validate(record["arms"], arms.PUBLIC, "arms")
    assert MARKER not in json.dumps(record)
    assert not (tmp_path / "work").exists()
    return record


def test_local_recall_blocks_and_reminders(story, fake, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("LCM_EMBEDDING_PROVIDER", "voyage")
    monkeypatch.setenv("LCM_RECALL_QUERY_TIMEOUT_S", "0.00001")
    record = measure(story, tmp_path)
    measured = record["arms"]
    assert measured["label"] == "default install, local model" and measured["recall_timeout"] == 8.0
    fact, change, absent, action, correct = measured["rows"]
    assert fact["reactive"]["vector"]["message_ranks"]["sources"] is not None, fact["reactive"]
    assert fact["reactive"]["vector"]["summary_ranks"]["sources"] is not None
    assert change["reactive"]["query"] == "turn_message"
    assert change["reactive"]["vector"]["message_ranks"]["old"] is not None
    assert change["reactive"]["vector"]["message_ranks"]["new"] is None
    assert absent["reactive"]["vector"]["message_ranks"] == {}
    assert fact["block"]["injected"] and fact["block"]["items"] >= 1
    candidates = fact["changed"]["candidates"]
    assert [c["row"] for c in candidates] == [story.old, story.other]
    assert candidates[0]["similarity"] == 1.0 > candidates[1]["similarity"]
    assert all(c["row"] != story.tail for c in candidates)
    assert fact["changed"]["eligible_with_vector"] == 2 and fact["changed"]["eligible_without_vector"] == 0
    pool = dict(fact["changed"]["pool"])
    assert 0 < pool.pop("lowest") <= candidates[1]["similarity"]
    assert pool == dict(limit=80, chunks=3, rows=3, eligible_rows=2, copies_in_prompt=0)  # the tail's row takes a place
    assert candidates[0]["targets"] == ["sources"] and "targets" not in candidates[1]
    assert (action["trigger"], correct["trigger"]) == ("tool_call", "outgoing_form") and "trigger" not in fact
    assert fact["neither"] == 0 and "absent" not in fact and change["absent"] == {"new": 1}
    assert action["calls"]["calls_nested"] == action["calls"]["calls_malformed"] == 1
    [reminder] = action["reminders"]
    assert reminder["position"] == [0, 0] and reminder["row"] == story.act
    assert any(c["row"] == story.old and c["rule_like"] for c in reminder["result"]["candidates"])
    assert correct["reminders"][0]["position"] == []
    assert measured["rule_patterns"]["case_matching"] == 1
    assert measured["rule_patterns"]["random_matching"] == 3
    assert MARKER not in "".join(capsys.readouterr())


def test_group_boundary_and_no_calls(story, fake, tmp_path):
    sample = tmp_path / "sample.json"
    argv = sample_args(story, sample, "--payloads", story.payloads, "--ordinary-groups", 1, "--ordinary-group-size", 2)
    argv[argv.index("--ordinary-first") + 1] = str(story.ordinary[0])
    stage0.sample_command(parse(argv))
    boundary = datetime.fromtimestamp(story.last_time, timezone.utc).isoformat()
    record = measure(story, tmp_path, "--sample", sample, "--ungrouped", 1, "--boundary", boundary)
    ordinary = [r for r in record["arms"]["rows"] if "group" in r]
    assert len(ordinary) == 4
    assert {r["group"] for r in ordinary} == {0}
    assert [(r["turn"], r["ungrouped"]) for r in ordinary] == [(r["turn"], False) for r in ordinary[2:]] + [(r["turn"], True) for r in ordinary[:2]]
    assert all(r["calls"]["turns_without_calls"] == 1 for r in ordinary)
    assert record["arms"]["moments"][0]["boundary"] == "before"
    assert record["arms"]["moments"][0]["models"] == [{"model": "other", "count": 1}]
    assert [m["turn"] for m in record["arms"]["moments"] if m.get("ungrouped")] == [r["turn"] for r in ordinary[2:]]
    second = tmp_path / "after"
    second.mkdir()
    after = measure(story, second, "--boundary", "2000-01-01T00:00:00Z")
    assert all(r["reason"] == "after_boundary" for r in after["cases"] + after["arms"]["rows"])
    assert [r.get("trigger") for r in after["arms"]["rows"]] == [None, None, None, "tool_call", "outgoing_form"]
    assert after["arms"]["moments"][0]["boundary"] == "after"
    equal = tmp_path / "equal"
    equal.mkdir()
    with closing(sqlite3.connect(story.db)) as conn:
        timestamp, = conn.execute("SELECT ingested_at FROM messages WHERE store_id=?", (story.turn,)).fetchone()
    exact = datetime.fromtimestamp(timestamp, timezone.utc).isoformat()
    assert measure(story, equal, "--boundary", exact)["arms"]["rows"][0]["reason"] == "after_boundary"


@pytest.mark.parametrize("mode", ["error", "none"])
def test_vector_failure_keeps_text(story, fake, monkeypatch, tmp_path, mode):
    if mode == "error":
        encode = fake.query_embed
        def fail(self, texts):
            if texts == ["memory"]:
                return encode(self, texts)
            raise RuntimeError(MARKER)
        monkeypatch.setattr(fake, "query_embed", fail)
    else:
        from hermes_lcm.vector_store import KNNResult
        from hermes_lcm.readonly_store import ReadOnlyVectorStore
        monkeypatch.setattr(ReadOnlyVectorStore, "knn_chunks", lambda *_a, **_kw: KNNResult(coverage="none"))
    fact = measure(story, tmp_path)["arms"]["rows"][0]["reactive"]
    assert fact["text"]["hits"] > 0 and "hits" not in fact["vector"]
    assert fact["vector"]["reason"] == ("provider_error" if mode == "error" else "no_vectors")


def test_the_product_block_is_recorded_as_delivered(story, fake, monkeypatch, tmp_path):
    from hermes_lcm.readonly_store import ReadOnlyVectorStore
    from hermes_lcm.vector_store import KNNResult

    monkeypatch.setattr(ReadOnlyVectorStore, "knn", lambda *_a, **_kw: KNNResult(coverage="none"))
    block = measure(story, tmp_path)["arms"]["rows"][0]["block"]
    assert block["reason"] == "no_vectors"
    assert block["injected"] and block["why"] == "injected" and block["items"] >= 1 and block["tokens"] > 0


def test_a_failed_text_search_is_no_miss(story, fake, monkeypatch, tmp_path):
    from hermes_lcm import tools

    def fail(*_args, **_kwargs):
        raise TimeoutError(MARKER)

    monkeypatch.setattr(tools, "_lcm_recall_fts_arm", fail)
    row = measure(story, tmp_path)["arms"]["rows"][0]
    assert row["reactive"]["text"]["reason"] == "text_not_run" and "message_ranks" not in row["reactive"]["text"]
    assert row["reactive"]["vector"]["message_ranks"]["sources"] is not None
    assert row["changed"]["candidates"] and all("text_arm" not in c for c in row["changed"]["candidates"])


def test_the_product_call_guard_does_not_stop_a_long_run(story, fake, monkeypatch, tmp_path):
    from hermes_lcm.embedding_provider import EmbeddingSpendGuard

    init = EmbeddingSpendGuard.__init__
    monkeypatch.setattr(init, "__defaults__", (3, *init.__defaults__[1:]))  # calls a minute
    rows = measure(story, tmp_path)["arms"]["rows"]
    assert all("reason" not in r["block"] and "reason" not in r["changed"] for r in rows)


def test_absent_targets_and_a_broken_prompt(story, fake, monkeypatch, tmp_path):
    story.cases[0]["sources"] = [story.old, story.new]  # the second was written after the turn
    story.cases[3]["rule"] = [2**70]
    write_cases(story.path, story.cases)
    measured = measure(story, tmp_path)["arms"]
    assert measured["rows"][0]["absent"] == {"sources": 1} and measured["rows"][3]["absent"] == {"rule": 1}
    assert (measured["rule_patterns"]["case_rows"], measured["rule_patterns"]["case_missing"]) == (1, 1)

    def broken(*_args, **_kwargs):
        raise RuntimeError(MARKER)

    monkeypatch.setattr(arms.prompt, "render", broken)
    other = tmp_path / "broken"
    other.mkdir()
    assert all(r["reason"] == arms.prompt.BROKEN for r in measure(story, other)["arms"]["rows"])


def test_copies_and_a_rule_far_down_the_list(story, fake, monkeypatch, tmp_path):
    from hermes_lcm import tools

    with closing(sqlite3.connect(story.db)) as conn:
        words = {row: conn.execute("SELECT role, content FROM messages WHERE store_id=?", (row,)).fetchone()
                 for row in (story.old, story.other, story.tail)}
    ids = [story.other, *range(1001, 1013), 1100, story.old, 1200]  # thirteen distinct texts before the rule's row
    texts = {**{i: ("user", f"filler {i}") for i in range(1001, 1013)}, 1100: words[story.other], 1200: words[story.tail], **words}
    hits = [(dict(store_id=i, role="user", timestamp=1, snippet="x"), 0.9 - n / 100) for n, i in enumerate(ids)]
    whole = tools.hydrate_chunk_hits
    monkeypatch.setattr(tools, "hydrate_chunk_hits", lambda *a, **kw: whole(*a, **{**kw, "ranked_rows": kw["ranked_rows"][:1]}) and hits)
    enter = arms.ArmMoment.__enter__

    def entered(moment):
        result = enter(moment)
        get = moment.engine._store.get
        monkeypatch.setattr(moment.engine._store, "get", lambda i: {"role": texts[i][0], "content": texts[i][1]} if i in texts else get(i))
        return result

    monkeypatch.setattr(arms.ArmMoment, "__enter__", entered)
    monkeypatch.setattr(arms.Arms, "eligible", lambda *_: (set(ids), 0))
    monkeypatch.setattr(tools, "_lcm_recall_event_time", lambda _: {})
    action = measure(story, tmp_path)["arms"]["rows"][3]
    plain, reminder = action["changed"], action["reminders"][0]["result"]
    assert [c["rank"] for c in plain["candidates"]] == list(range(1, 11))
    assert plain["candidates"][0]["copies"] == 1 and all("copies" not in c for c in plain["candidates"][1:])
    assert plain["ranks"] == {"rule": 14} == reminder["ranks"] and "in_prompt" not in plain
    assert plain["pool"]["copies_in_prompt"] == 1 and plain["pool"]["chunks"] == 3  # as found, before the product drops any
    assert [(c["rank"], c["rule_like"]) for c in reminder["candidates"]] == [(n, False) for n in range(1, 11)] + [(14, True)]
    texts[story.old] = words[story.tail]  # now the rule's own words are still in the prompt
    other = tmp_path / "shown"
    other.mkdir()
    plain = measure(story, other)["arms"]["rows"][3]["changed"]
    assert plain["ranks"] == {"rule": None} and plain["in_prompt"] == ["rule"] and plain["pool"]["copies_in_prompt"] == 2


def test_words_of_the_turn_itself_and_targets_outside_the_pool(story, fake, monkeypatch, tmp_path):
    with closing(sqlite3.connect(story.db)) as conn, conn:
        conn.execute("UPDATE messages SET content=? WHERE store_id=?", (story.question, story.turn))
    monkeypatch.setattr(asof, "check_vector_catchup", lambda *_: None)
    rows = measure(story, tmp_path)["arms"]["rows"]
    assert all(c["row"] != story.old for r in rows for c in r["changed"]["candidates"])  # said again: already in the prompt
    assert rows[0]["changed"]["in_prompt"] == ["sources"] and rows[0]["changed"]["ranks"] == {"sources": None}


def test_a_pool_of_dropped_copies_is_still_a_pool(story, fake, monkeypatch, tmp_path):
    from hermes_lcm import tools

    monkeypatch.setattr(tools, "hydrate_chunk_hits", lambda *_a, **_kw: [])  # the product dropped every chunk it found
    pool = measure(story, tmp_path)["arms"]["rows"][0]["changed"]["pool"]
    assert (pool["limit"], pool["chunks"], pool["rows"]) == (80, 3, 0) and 0 < pool["lowest"] < 1  # as the search found them


def test_the_lowest_similarity_is_the_searchs_own(story, fake, monkeypatch, tmp_path):
    from hermes_lcm import tools

    whole = measure(story, tmp_path)["arms"]["rows"][0]["changed"]["pool"]
    original, search = tools.hydrate_chunk_hits, tools.run_chunk_knn
    monkeypatch.setattr(tools, "hydrate_chunk_hits", lambda *a, **kw: original(*a, **kw)[:1])  # the weaker ones are dropped
    (tmp_path / "cut").mkdir()
    cut = measure(story, tmp_path / "cut")["arms"]["rows"][0]["changed"]["pool"]
    assert cut["rows"] == 1 and cut["lowest"] == whole["lowest"] < 1

    def nothing(*args, **kwargs):
        result = search(*args, **kwargs)
        result.clear()
        return result

    monkeypatch.setattr(tools, "run_chunk_knn", nothing)
    (tmp_path / "none").mkdir()
    part = measure(story, tmp_path / "none")["arms"]["rows"][0]["changed"]
    assert part["reason"] == "no_vectors" and "pool" not in part and "candidates" not in part


def test_a_search_that_ends_late_changes_no_later_recall(story, fake, monkeypatch, tmp_path):
    from hermes_lcm import tools

    whole = [r["changed"]["pool"] for r in measure(story, tmp_path)["arms"]["rows"]]
    search, hydrate, first = tools.run_chunk_knn, tools.hydrate_chunk_hits, []

    def searching(*args, **kwargs):
        result = search(*args, **kwargs)
        if not first:
            first.append((tools.run_chunk_knn, args, kwargs))  # the first recall's own wrapper
        elif first[0] is None:
            result.clear()
        return result

    def hydrating(*args, **kwargs):  # the abandoned search of the first recall ends only now, after this recall's own
        (late, late_args, late_kwargs), first[0] = first[0], None
        late(*late_args, **{**late_kwargs, "deadline": kwargs["deadline"]})  # not the first recall's, long past under load
        first[0] = late, late_args, late_kwargs
        return hydrate(*args, **kwargs)

    monkeypatch.setattr(tools, "run_chunk_knn", searching)
    monkeypatch.setattr(tools, "hydrate_chunk_hits", hydrating)
    (tmp_path / "late").mkdir()
    rows = measure(story, tmp_path / "late")["arms"]["rows"]
    assert [r["changed"]["pool"] for r in rows][1:] == whole[1:]


def test_a_target_outside_the_pool_is_found_by_its_copy(story, fake, monkeypatch, tmp_path):
    whole = arms.ArmMoment.__enter__

    def entered(moment):
        result = whole(moment)
        get = moment.engine._store.get
        monkeypatch.setattr(moment.engine._store, "get", lambda i: get(story.other) if i == story.old else get(i))
        return result

    monkeypatch.setattr(arms.ArmMoment, "__enter__", entered)
    monkeypatch.setattr(arms.Arms, "eligible", lambda *_: ({story.other}, 1))
    fact = measure(story, tmp_path)["arms"]["rows"][0]["changed"]
    assert [c["row"] for c in fact["candidates"]] == [story.other] and "copies" not in fact["candidates"][0]
    assert fact["candidates"][0]["targets"] == ["sources"]
    assert fact["ranks"] == {"sources": 1}


def test_a_copy_counts_as_its_row():
    hits = [{"store_id": 9, "duplicate_store_ids": [5]}]
    assert arms.ranks(None, hits, {"sources": {5}, "old": {6}}) == {"sources": 1, "old": None}


def test_rows_neither_in_the_prompt_nor_eligible_are_counted():
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE TABLE messages (store_id INTEGER, session_id TEXT)")
        conn.executemany("INSERT INTO messages VALUES (?, ?)", [(i, "s") for i in range(1, 11)] + [(11, "other")])
        moment = SimpleNamespace(conn=conn, chain=lambda: ["s"], frontier=lambda: None,
                                 engine=SimpleNamespace(_dag=SimpleNamespace(coverage_end=lambda _: 4)))
        assert arms.Arms.eligible(None, moment, SimpleNamespace(tail=[9, 10])) == ({1, 2, 3, 4, 11}, 4)


def test_only_known_model_names_are_public():
    known = ["claude-opus-5-5", "claude-opus-5-6[1m]", "anthropic/claude-opus-5-5", "gpt-6.2-sol", "openrouter/google/gemini-4-carbon",
             "claude-haiku-5-5-20261001"]
    private = ["C:/private.gguf", "models/private.gguf", "gpt-private.gguf", "claude-x/private", "private", "/claude-opus-5-5",
               "openai/gpt-private-project", "claude-opus-5-5-project", "gpt-6-private", "claude-opus-5-5-12345678"]
    assert all(arms.MODEL_ID.fullmatch(name) for name in known) and not any(arms.MODEL_ID.fullmatch(name) for name in private)


def test_a_scan_cut_short_is_no_measurement(story, fake, monkeypatch, tmp_path):
    from hermes_lcm.readonly_store import ReadOnlyVectorStore

    whole = ReadOnlyVectorStore.knn_chunks

    def cut(*args, **kwargs):
        result = whole(*args, **kwargs)
        result.coverage = "bounded"
        return result

    monkeypatch.setattr(ReadOnlyVectorStore, "knn_chunks", cut)
    row = measure(story, tmp_path)["arms"]["rows"][0]
    assert row["changed"]["reason"] == "scan_cut" and "candidates" not in row["changed"]
    assert row["reactive"]["vector"]["coverage"]["chunk"] == "bounded" and row["reactive"]["vector"]["hits"]  # as the agent gets it


def test_real_guard_in_child(story, tmp_path):
    argv = args_for(story, tmp_path, *story.extra, "--limit", 1)
    process = subprocess.run([sys.executable, "-B", "-m", "bench.instruments.memory_experiment.run", *argv],
                             capture_output=True, text=True, timeout=90)
    assert process.returncode == 0, process.stderr
    assert MARKER not in process.stdout + process.stderr
    record = json.loads((tmp_path / "out" / "stage0.json").read_text())
    assert record["arms"]["system_denies_network"] is (sys.platform == "darwin")  # the stand-in refuses to load without it, too
    with (story.model.parent / "modules" / "fastembed.py").open("a") as stream:
        stream.write("\noriginal_query = TextEmbedding.query_embed\n"
                     "def socket_query(self, texts):\n"
                     "    try: socket.socket()\n"
                     "    except Exception: pass\n"
                     "    return original_query(self, texts)\n"
                     "TextEmbedding.query_embed = socket_query\n")
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    argv = args_for(story, blocked, *story.extra, "--limit", 1)
    process = subprocess.run([sys.executable, "-B", "-m", "bench.instruments.memory_experiment.run", *argv],
                             capture_output=True, text=True, timeout=90)
    assert process.returncode == 2 and "socket attempt blocked" in process.stderr
    assert MARKER not in process.stdout + process.stderr
    assert not (blocked / "out").exists()


@pytest.mark.parametrize("window", ["mkdir", "published"])
def test_interrupt_windows(tmp_path, monkeypatch, window):
    out = tmp_path / "out"
    completed = out / "stage0.json"
    previous = signal.signal(signal.SIGTERM, stage0.interrupt)
    try:
        if window == "mkdir":
            mkdir = Path.mkdir
            def interrupted(path, *args, **kwargs):
                mkdir(path, *args, **kwargs)
                if path == out:
                    os.kill(os.getpid(), signal.SIGTERM)
            monkeypatch.setattr(Path, "mkdir", interrupted)
        with pytest.raises(KeyboardInterrupt), asof.new_output(out, completed=completed):
            completed.write_text("{}")
            os.kill(os.getpid(), signal.SIGTERM)
        assert completed.exists() == (window == "published")
        assert out.exists() == (window == "published")
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_a_stop_while_a_record_is_written_leaves_the_last_whole_one_alone(tmp_path):
    out = tmp_path / "out"
    with pytest.raises(KeyboardInterrupt), asof.new_output(out, completed=out / "stage0.json", partial=out / "partial.json"):
        for name in ("partial.json", "partial.json.new", "stage0.pending"):
            (out / name).write_text(name)
        (out / "folder" / "inner").mkdir(parents=True)
        (out / "folder" / "inner" / "file").write_text("x")
        (out / "link").symlink_to(tmp_path)
        raise KeyboardInterrupt
    assert [path.read_text() for path in out.iterdir()] == ["partial.json"] and tmp_path.exists()


def test_a_folder_another_process_made_is_left_as_it_is(tmp_path):
    """Both records of someone else in it: this attempt did not make the folder, so it takes nothing away."""
    out = tmp_path / "out"
    out.mkdir()
    for name in ("partial.json", "stage0.json"):
        (out / name).write_text(name)
    previous = signal.signal(signal.SIGTERM, stage0.interrupt)
    mkdir = Path.mkdir

    def stopped(path, *args, **kwargs):
        os.kill(os.getpid(), signal.SIGTERM)
        return mkdir(path, *args, **{**kwargs, "exist_ok": False})
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(Path, "mkdir", stopped)
            with pytest.raises((KeyboardInterrupt, FileExistsError)), \
                    asof.new_output(out, completed=out / "stage0.json", partial=out / "partial.json"):
                pytest.fail("the folder was taken")
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert sorted(path.name for path in out.iterdir()) == ["partial.json", "stage0.json"]


@pytest.mark.parametrize("window", ["mkdir", "published"])
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_stage0_command_interrupt_windows(story, tmp_path, monkeypatch, capsys, window, sig):
    early = signal.signal(signal.SIGINT, lambda *_: sys.exit(130))  # as the command line has it before the run
    out = tmp_path / "out"
    if window == "mkdir":
        mkdir = Path.mkdir
        def stop(path, *args, **kwargs):
            mkdir(path, *args, **kwargs)
            if path == out:
                os.kill(os.getpid(), sig)
        monkeypatch.setattr(Path, "mkdir", stop)
    else:
        replace = Path.replace
        def stop(path, target):
            result = replace(path, target)
            if target == out / "stage0.json":
                os.kill(os.getpid(), sig)
            return result
        monkeypatch.setattr(Path, "replace", stop)
    try:
        assert run.main(args_for(story, tmp_path, "--limit", 1)) == (130 if window == "mkdir" else 0)
    finally:
        signal.signal(signal.SIGINT, early)
    assert out.exists() == (window == "published")
    if window == "published":
        read.validate(json.loads((out / "stage0.json").read_text()), stage0.PUBLIC, "stage0.json")
        assert list(out.iterdir()) == [out / "stage0.json"]  # and no partial record beside it
    assert MARKER not in "".join(capsys.readouterr())


def test_voyage_cache_only_and_miss(tmp_path, monkeypatch):
    from hermes_lcm import tools
    from bench.instruments.memory_experiment import stage0_embed
    from bench.instruments.memory_experiment.tests.test_stage0_embed import fill_vectors

    src = tmp_path / "source"
    src.mkdir()
    home = src / "home"
    home.mkdir()
    payloads = home / asof.PAYLOADS
    payloads.mkdir()
    db = src / "story.db"
    with fixture.Clock() as clock, ExitStack() as stack:
        w = fixture.Writer(db, home, clock, stack)
        old = w.say("s", "c", "user", "ferry history " + MARKER)
        node = w.summarize("s", [old], MARKER + " summary")
        turn = w.say("s", "c", "user", MARKER + " stored turn")
        fill_vectors(w, "voyage-4-lite", "voyage-context-4", [(old, "ferry history " + MARKER)], node)
    path = write_cases(tmp_path / "cases", [case("fact", turn, sources=[old], answer=MARKER, answer_alt=[], question="ferry history?"),
                                           case("no_answer", turn, question="unknown?")])
    cache = tmp_path / "cache"
    assert run.main(["stage0-embed", "--store", str(db), "--cases", str(path), "--provider", "stub",
                     "--cache", str(cache), "--out", str(tmp_path / "embed")]) == 0
    with closing(sqlite3.connect(cache / "queries.sqlite3")) as conn, conn:
        conn.execute("DELETE FROM vectors WHERE hash=?", (stage0_embed.digest("unknown?"),))
    with path.open("a") as stream:
        stream.write(json.dumps(case("fact", turn, sources=[old], answer=MARKER, answer_alt=[])) + "\n")
    story = SimpleNamespace(db=db, payloads=payloads, path=path, extra=["--arms", "--carry-vectors", "--vectors", "voyage", "--cache", cache])
    original = tools.lcm_recall
    seen = []
    def capture(args, **kwargs):
        seen.append(args["query"])
        return original(args, **kwargs)
    monkeypatch.setattr(tools, "lcm_recall", capture)
    record = measure(story, tmp_path)
    first, miss, no_question = record["arms"]["rows"]
    assert first["reactive"]["vector"]["message_ranks"]["sources"] is not None, first
    assert miss["reactive"]["vector"]["reason"] == "cache_miss" and "hits" not in miss["reactive"]["vector"]
    assert "hits" in miss["reactive"]["text"] and no_question["reason"] == "no_question"
    assert seen == ["ferry history?", "ferry history?", "unknown?", "unknown?"]
    assert record["arms"]["query_cache"] == "stub"  # a reader of the record alone can tell
    assert all("block" not in row and "changed" not in row for row in (first, miss, no_question))
    bad = tmp_path / "bad"
    bad.mkdir()
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE lcm_embedding_profile SET provider='fastembed'")
    assert run.main(args_for(story, bad, *story.extra)) == 2
    assert not (bad / "out").exists()


def test_local_profile_and_record_refusals(story, fake, tmp_path, capsys):
    second = tmp_path / "wrong-record"
    second.mkdir()
    record = story.extra[story.extra.index("--local-record") + 1]
    saved = json.loads(record.read_text())
    saved["model_sha256"] = "0" * 64
    wrong = tmp_path / (MARKER + "wrong")
    wrong.write_text(json.dumps(saved))
    extra = story.extra[:]
    extra[extra.index("--local-record") + 1] = wrong
    assert run.main(args_for(story, second, *extra)) == 2
    assert not (second / "out").exists()
    with closing(sqlite3.connect(story.db)) as conn, conn:
        conn.execute("UPDATE lcm_embedding_profile SET provider='voyage'")
    assert run.main(args_for(story, tmp_path, *story.extra)) == 2
    assert MARKER not in "".join(capsys.readouterr())
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("story", [True], indirect=True)
def test_local_worker_retry_record(story, fake, tmp_path, capsys):
    path = story.extra[story.extra.index("--local-record") + 1]
    saved = json.loads(path.read_text())
    saved["batches_retried"] = 1
    saved["worker_faults"] = [dict(kind="error", error="RuntimeError", exit=1, during="encoding",
                                  peak_mb=42, texts=2, longest=80, batch=1, seconds=0.1)]
    path.write_text(json.dumps(saved))
    accepted = tmp_path / "accepted"
    accepted.mkdir()
    assert measure(story, accepted)["arms"]["rows"]
    del saved["batches_retried"], saved["worker_faults"]
    path.write_text(json.dumps(saved))
    assert run.main(args_for(story, tmp_path, *story.extra)) == 2
    assert "local record predates worker fault reporting; run stage0-local again" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_cut_and_equal_reported_scores(story, fake, tmp_path, monkeypatch):
    from hermes_lcm import tools
    from hermes_lcm.retrieval_core import apply_prior, rrf_fuse

    scores = [apply_prior(rrf_fuse([[dict(kind="message_excerpt", store_id=row, timestamp=0)]]), set(), 1, 0)[0]["_final_score"]
              for row in (story.old, story.other)]
    assert scores[0] == scores[1]

    original = tools.lcm_recall
    def equal_scores(*a, **kw):
        data = json.loads(original(*a, **kw))
        for hit in data.get("hits", []):
            hit["score"] = 0.02
        return json.dumps(data)
    monkeypatch.setattr(tools, "lcm_recall", equal_scores)
    story.cases[2]["question"] = "unit " * 513
    write_cases(story.path, story.cases)
    fact, _, absent, *_ = measure(story, tmp_path)["arms"]["rows"]
    assert fact["changed"]["candidates"][0]["similarity"] == 1.0
    assert fact["changed"]["candidates"][1]["similarity"] < 1.0
    assert absent["reactive"]["vector"]["queries_cut"] == 1
    assert absent["reactive"]["text"]["queries_cut"] == 0


def test_a_long_written_question_takes_no_room_from_what_is_pushed(story, fake, tmp_path):
    # What is pushed comes with the turn, so its prompt holds the turn's own text; the question is for the asked recall.
    short = measure(story, tmp_path)["arms"]["rows"][2]
    story.cases[2]["question"] = "unit " * stage0.prompt.WINDOW
    write_cases(story.path, story.cases)
    (tmp_path / "again").mkdir()
    record = measure(story, tmp_path / "again")
    assert record["cases"][2]["reason"] == stage0.prompt.NO_ROOM  # the first part's prompt does hold the question
    long = record["arms"]["rows"][2]
    assert "reason" not in long and "reason" not in long["prompt"] and long["prompt"]["tail_fitted"] > 0
    assert ["prompt" in row for row in record["arms"]["rows"][:5]] == ["question" in c for c in story.cases]
    assert record["arms"]["cases_sha256"] == hashlib.sha256(story.path.read_bytes()).hexdigest()
    for form in ("block", "changed"):
        assert {**long[form], "seconds": 0} == {**short[form], "seconds": 0}


@pytest.mark.parametrize("text,times,reason", [("", 1, "empty_query"), (None, 1, "empty_query"), (" \n", 1, "empty_query"),
                                               ("unit ", 200_000, stage0.prompt.NO_ROOM)])
def test_the_turn_decides_the_room_and_a_turn_without_text_says_so(story, fake, tmp_path, text, times, reason):
    text = text and text * times  # not in the test's name: Linux allows no such long environment entry
    with closing(sqlite3.connect(story.db)) as conn, conn:
        conn.execute("UPDATE messages SET content=? WHERE store_id=?", (text, story.turn))
    row = measure(story, tmp_path)["arms"]["rows"][2]
    assert row["reason"] == reason and not {"block", "changed", "neither"} & set(row)
    assert row["reactive"]["query"] == "question" and "hits" in row["reactive"]["text"]  # what was asked stands


def test_the_same_words_in_a_prompt_are_named_for_that_prompt(story, fake, tmp_path):
    record = measure(story, tmp_path)  # the written question repeats the old row word for word, the turn does not
    assert record["cases"][0]["said_in_prompt"] == ["sources"] and record["cases"][0]["sources_in_tail"] == 0
    assert "said_in_prompt" not in record["arms"]["rows"][0]["prompt"]
    with closing(sqlite3.connect(story.db)) as conn, conn:
        conn.execute("UPDATE messages SET content=(SELECT content FROM messages WHERE store_id=?) WHERE store_id=?", (story.old, story.tail))
    (tmp_path / "copy").mkdir()
    record = measure(story, tmp_path / "copy")  # now another row with these words is in the tail
    assert record["arms"]["rows"][0]["prompt"]["said_in_prompt"] == ["sources"]
    assert record["cases"][1]["said_in_prompt"] == ["old"] and record["cases"][3]["said_in_prompt"] == ["rule"]
    (tmp_path / "plain").mkdir()
    plain = stage0.run(parse(args_for(story, tmp_path / "plain")))  # without --arms the record keeps its form
    assert not any("said_in_prompt" in c for c in plain["cases"])


@pytest.mark.parametrize("text", [None, "", " "])
def test_rows_without_text_are_not_the_same_words(story, fake, tmp_path, text):
    with closing(sqlite3.connect(story.db)) as conn, conn:
        conn.execute("UPDATE messages SET content=? WHERE store_id IN (?, ?)", (text, story.old, story.tail))
    record = measure(story, tmp_path)
    assert all("said_in_prompt" not in part for part in [*record["cases"], record["arms"]["rows"][0]["prompt"]])
    assert not any("in_prompt" in row.get("changed", {}) for row in record["arms"]["rows"])


def planned(story, tmp_path):
    """The arguments of a run of five rebuilds: the cases' moment, two groups of two turns, and the first group's turns alone."""
    sample = tmp_path / "sample.json"
    argv = sample_args(story, sample, "--payloads", story.payloads, "--ordinary-groups", 2, "--ordinary-group-size", 2)
    argv[argv.index("--ordinary-first") + 1] = str(story.ordinary[0])
    stage0.sample_command(parse(argv))
    return [*story.extra, "--sample", sample, "--ungrouped", 1]


def untimed(value):
    """A record without what a clock gave."""
    if isinstance(value, dict):
        return {key: untimed(inner) for key, inner in value.items() if not key.endswith("seconds")}
    return [untimed(inner) for inner in value] if isinstance(value, list) else value


@pytest.mark.parametrize("cut", [1, 3, 4, 5])
@pytest.mark.parametrize("how", [signal.SIGTERM, RuntimeError])
def test_a_cut_leaves_the_counts_of_the_rebuilds_done(story, fake, tmp_path, monkeypatch, capsys, cut, how):
    """Stopped or broken in the rebuild after ``cut``, a run leaves the record of those done, alone and private. The tables
    say so; as a finished record it is refused, and a finished one as a part."""
    options = planned(story, tmp_path)
    whole = measure(story, tmp_path, *options)
    turns = [m["turn"] for m in whole["moments"]]
    alone = [r["turn"] for r in whole["arms"]["rows"] if r.get("ungrouped")]
    assert turns[0] == story.turn and len(turns) == 3 and len(alone) == 2  # the cases' moment first
    place, started, visit = tmp_path / "cut", [], asof.prepare
    place.mkdir()

    def stopped(index, turn):
        started.append(turn)
        if len(started) == cut + 1:
            if how is RuntimeError:
                raise RuntimeError(MARKER)
            os.kill(os.getpid(), how)
        return visit(index, turn)
    if cut < 5:
        monkeypatch.setattr(asof, "prepare", stopped)
    else:  # after the last rebuild, before the record is written
        def late(*_args):
            raise KeyboardInterrupt if how is signal.SIGTERM else RuntimeError(MARKER)
        kept = stage0.totals
        calls = []
        monkeypatch.setattr(stage0, "totals", lambda cases: kept(cases) if calls.append(1) or len(calls) <= 5 else late())
    assert run.main(args_for(story, place, *options)) == (130 if how is signal.SIGTERM else 2)
    said = capsys.readouterr()
    assert MARKER not in said.out + said.err and "run the same command" not in said.err
    assert ("name a new output folder" in said.err) is (how is signal.SIGTERM)
    monkeypatch.undo()
    left = place / "out" / "partial.json"
    assert list((place / "out").iterdir()) == [left] and left.stat().st_mode & 0o777 == 0o600 and not (place / "work").exists()
    part = read.load_public(left, {**stage0.PARTIAL, "arms": arms.PUBLIC})
    assert part["complete"] is False and part["rebuilds"] == {"done": cut, "of": 5, "cases": 1}
    done = min(cut, 3)
    assert untimed(part["moments"]) == untimed(whole["moments"][:done])
    assert untimed(part["cases"]) == untimed(whole["cases"]) and part["totals"] == whole["totals"]
    assert untimed(part["ordinary"]) == untimed([r for r in whole["ordinary"] if r["moment"] in turns[:done]])
    expected = [r for r in whole["arms"]["rows"] if not r.get("ungrouped") and r["moment"] in turns[:done]
                or r.get("ungrouped") and r["turn"] in alone[:cut - done]]
    assert untimed(part["arms"]["rows"]) == untimed(expected)

    def tables(name, option, path):
        return run.main(["stage0-read", option, str(path), "--split-seed", "1", "--out", str(place / name)])
    assert tables("read", "--partial", left) == 0
    text = (place / "read" / "stage0-reading.txt").read_text(encoding="utf-8")
    note = f"PARTIAL: {cut} of 5 rebuilds"
    assert text.startswith(note + "\n") and text.count("\n\n") == text.count("\n\n" + note + "\n") == text.count(note) - 1 >= 5
    finished = tmp_path / "out" / "stage0.json"
    assert tables("whole", "--record", finished) == 0
    split = [json.loads((place / name / "stage0-reading.json").read_text())["split"] for name in ("read", "whole")]
    assert split[0] == split[1] and "PARTIAL" not in (place / "whole" / "stage0-reading.txt").read_text(encoding="utf-8")
    for option, path in (("--record", left), ("--partial", finished)):
        with pytest.raises(SystemExit):
            tables("refused", option, path)
    assert not (place / "refused").exists() and MARKER not in left.read_text() + "".join(capsys.readouterr())


def test_a_stop_taken_for_a_searchs_own_error_ends_the_run_before_its_rebuild_counts(story, fake, tmp_path, monkeypatch):
    options, turn = planned(story, tmp_path), stage0.source_turn

    def swallowed(index, i):
        if i != story.turn:
            try:
                os.kill(os.getpid(), signal.SIGTERM)
            except KeyboardInterrupt:
                pass  # as the database does with an error raised inside its own call
        return turn(index, i)
    monkeypatch.setattr(stage0, "source_turn", swallowed)
    assert run.main(args_for(story, tmp_path, *options)) == 130
    [left] = (tmp_path / "out").iterdir()
    assert left.name == "partial.json" and json.loads(left.read_text())["rebuilds"]["done"] == 1
    monkeypatch.undo()
    again = tmp_path / "again"
    again.mkdir()
    assert measure(story, again, *story.extra)["cases"]  # a later run does not remember the stop


def test_the_finished_record_is_the_same_with_and_without_the_partial_one(story, fake, tmp_path, monkeypatch):
    options = planned(story, tmp_path)
    monkeypatch.setattr(asof.time, "monotonic", lambda: 1.0)
    monkeypatch.setattr("time.perf_counter", lambda: 1.0)
    found, seen, save = [], [], stage0.save_partial
    for name in ("with", "without"):
        place = tmp_path / name
        place.mkdir()
        monkeypatch.setattr(stage0, "save_partial", lambda path, *rest, on=name == "with", **more: seen.append(
            (save(path, *rest, **more), path.exists())[1]) if on else None)
        measure(story, place, *options)
        assert list((place / "out").iterdir()) == [place / "out" / "stage0.json"]
        found.append((place / "out" / "stage0.json").read_bytes())
    assert found[0] == found[1] and seen == [True] * 5


def test_a_text_planted_in_the_record_is_refused_in_the_partial_one_too(story, fake, tmp_path, monkeypatch, capsys):
    options, turn = planned(story, tmp_path), stage0.source_turn
    monkeypatch.setattr(stage0, "source_turn", lambda index, i: {**turn(index, i), **({"said": MARKER} if i != story.turn else {})})
    assert run.main(args_for(story, tmp_path, *options)) == 2
    [left] = (tmp_path / "out").iterdir()
    assert left.name == "partial.json" and json.loads(left.read_text())["rebuilds"]["done"] == 1  # the one before it
    assert MARKER not in left.read_text() + "".join(capsys.readouterr())


def test_a_source_that_changed_leaves_no_partial_record(story, fake, tmp_path, monkeypatch):
    options, save = planned(story, tmp_path), stage0.save_partial

    def touched(path, *rest, **more):
        save(path, *rest, **more)
        os.utime(story.db, ns=(1, 1))
    monkeypatch.setattr(stage0, "save_partial", touched)
    assert run.main(args_for(story, tmp_path, *options)) == 2 and not (tmp_path / "out").exists()


def test_a_tried_connection_ends_the_run_at_its_rebuild(story, fake, tmp_path):
    from bench.instruments.exact_rerun_rehearsal.safety import NetworkBlocked

    seen = []

    def check():
        seen.append(1)
        if len(seen) > 1:
            raise NetworkBlocked
    with pytest.raises(NetworkBlocked):
        stage0.run(parse(args_for(story, tmp_path, *planned(story, tmp_path))), SimpleNamespace(check=check))
    [left] = (tmp_path / "out").iterdir()
    assert json.loads(left.read_text())["rebuilds"]["done"] == 1  # the one before it


def test_a_partial_record_of_full_size_is_written_in_a_second(story, fake, tmp_path):
    """Sixty-four rebuilds: twenty groups of ten turns and forty-four moments of a case or a turn alone, each turn with its
    whole pool of candidates for the block and for three reminders."""
    record = measure(story, tmp_path, *planned(story, tmp_path))
    [row] = [r for r in record["arms"]["rows"] if r.get("case") == 0]
    pool = [{**row["changed"]["candidates"][0], "rank": n} for n in range(80)]
    full = {**row["changed"], "candidates": pool}
    record["arms"]["rows"] = [{**row, "turn": n, "changed": full, "reminders": [
        {"row": n, "position": [0], "result": full} for _ in range(3)]} for n in range(20 * 10 + 44)]
    started = time.monotonic()
    stage0.save_partial(tmp_path / "partial.json", record, {"arms": arms.PUBLIC}, done=64, of=64, cases=34)
    assert time.monotonic() - started < 1.0


def test_off_record_bytes(story, tmp_path, monkeypatch):
    from hermes_lcm import tokens

    monkeypatch.setattr(tokens, "_encoder", None)
    monkeypatch.setattr(tokens, "_encoder_ready", False)
    monkeypatch.setattr(tokens, "_load_encoder", lambda: None)
    # Fixed clocks and an absent turn make the legacy bytes entirely deterministic.
    write_cases(story.path, [case("no_answer", 99999, question=MARKER)])
    monkeypatch.setattr(asof.time, "monotonic", lambda: 1.0)
    result = stage0.run(parse(args_for(story, tmp_path)))
    case_row = dict(case=0, cohort="no_answer", turn=99999, moment=99999, reason="turn not found")
    expected = dict(options=dict(carry_vectors=False, window=stage0.prompt.WINDOW, answers=stage0.prompt.ANSWERS,
                                 reserve=stage0.prompt.RESERVE), counter="estimate", repaired_summaries="unknown",
                    moments=[dict(turn=99999, build_seconds=0.0, reason="turn not found")], cases=[case_row],
                    ordinary=[], index_seconds=0.0, totals=stage0.totals([case_row]))
    assert result == expected
    assert (tmp_path / "out" / "stage0.json").read_bytes() == (json.dumps(expected, sort_keys=True, indent=1) + "\n").encode()
