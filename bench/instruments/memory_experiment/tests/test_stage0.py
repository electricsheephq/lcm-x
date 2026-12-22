"""The count-only path, including the private inputs and the frozen sample."""

import json
import os
import signal
import sqlite3
import sys
from contextlib import ExitStack, closing, contextmanager
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError
from bench.instruments.memory_experiment import asof, fixture, prompt, run, stage0

RULE = Path(stage0.__file__).with_name("RULE.md")
MARKER = "zqstage0private"


def private(name):
    return MARKER + name


def write_cases(path, cases):
    path.write_text("".join(json.dumps(case) + "\n" for case in cases))
    return path


def case(cohort, turn, **fields):
    return dict(id=private("case"), cohort=cohort, turn=turn, opening="person", **fields)


def action(cohort, turn, rule, **fields):
    return case(cohort, turn, act=turn + 1, trigger="tool_call", rule=[rule], rule_in_prompt=False,
                expected=private("expected"), pair=private("pair"), **fields)


@pytest.fixture
def story(tmp_path):
    home = tmp_path / "source" / "home"
    home.mkdir(parents=True)
    payloads = home / asof.PAYLOADS
    payloads.mkdir()
    db = home.parent / "store.sqlite3"
    with fixture.Clock() as clock, ExitStack() as stack:
        w = fixture.Writer(db, home, clock, stack)
        def user(text):
            return w.say("s", "c", "user", text)
        first = user(private("hidden"))
        gap = user(private("tail") + " BLUE   Kettle")
        gap2 = user(private("second-gap"))
        result = w.tool("s", "c", "private-call", private("result"))
        call = result - 1
        w.summarize("s", [first, call], "A short summary.")
        turn = user(private("query"))
        between = user(private("between"))
        w.summarize("s", [turn], "A later summary.")
        later = [user(private(str(i))) for i in range(12)]
        w.say("other", "other", "user", private("other"))
        last = later[-1]
        w.say("s", "c", "assistant", private("assistant"))
    derived = {"turn_role": private("role"), "act_role": private("actrole"),
               "act_tool_names": [private("toolname")], "act_in_turn": True,
               "rule_roles": [private("rulerole")], "same_session": True,
               "embedded": {"turn": True, "sources": [False], "rule": []}}
    cases = [case("fact", turn, sources=[gap], answer=private("absent"), answer_alt=[" BLUE\n KETTLE "], derived=derived),
             case("superseded", turn, old=[first], new=[result], answer=private("new"), stale_answer=private("stale")),
             case("no_answer", turn, question=private("question")), action("action", turn, gap),
             {**action("correct_action", turn, result, cued=True), "rule_in_prompt": True},
             case("fact", turn, sources=[first], answer=private("query"), answer_alt=[private("alt")]),
             case("no_answer", last, question=private("last")),
             case("no_answer", 99999, question=private("badturn"))]
    path = write_cases(tmp_path / "cases.jsonl", cases)
    assert stage0.cases_from(path) == cases
    return SimpleNamespace(db=db, payloads=payloads, path=path, cases=cases, first=first, gap=gap, gap2=gap2, result=result,
                           turn=turn, between=between, later=later, last=last)


def args_for(story, tmp_path, *extra):
    return ["stage0", "--store", str(story.db), "--payloads", str(story.payloads), "--cases", str(story.path),
            "--work", str(tmp_path / "work"), "--out", str(tmp_path / "out"), "--rule", str(RULE),
            "--allow-estimate", *map(str, extra)]


def record_at(tmp_path):
    out = tmp_path / "out"
    assert list(out.iterdir()) == [out / "stage0.json"]
    assert not (tmp_path / "work").exists()
    return json.loads((out / "stage0.json").read_text())


def test_cohorts_and_markers(story, tmp_path, capsys):
    assert run.main(args_for(story, tmp_path)) == 0
    record = record_at(tmp_path)
    assert MARKER not in json.dumps(record) + "".join(capsys.readouterr())
    fact, changed, no_answer, act, control, covered, last, refused = record["cases"]
    assert (fact["sources_in_tail"], fact["answer_in_prompt"], fact["out_of_prompt"]) == (1, True, False)
    assert (fact["eligible_but_in_prompt"], fact["out_but_not_eligible"], fact["touches_case"]) == (2, 1, True)
    assert not fact["answer_in_query"]
    assert (changed["old_in_tail"], changed["new_in_tail"], changed["answer_in_prompt"], changed["out_of_prompt"]) == (0, 0, False, True)
    assert changed["touches_case"] and not no_answer["touches_case"]
    assert not set(stage0.SCORING) & no_answer.keys()
    assert (act["rule_in_tail"], act["rule_in_prompt_declared"], act["touches_case"]) == (1, False, True)
    assert (control["rule_in_tail"], control["rule_in_prompt_declared"], control["touches_case"]) == (0, True, True)
    cohorts = record["totals"]["cohorts"]
    assert cohorts["action"]["rule_in_prompt_declared"] == 0
    assert cohorts["correct_action"]["rule_in_prompt_declared"] == 1
    assert covered["out_of_prompt"] and covered["answer_in_query"] and not covered["answer_in_prompt"]
    assert not covered["touches_case"]
    assert (fact["tail_fitted"], fact["tail_left"], fact["summaries_placed"], fact["summaries_left"]) == (2, 1, 1, 0)
    assert fact["tokens"] > 0 and fact["turns_until_compacted"] == 1 and not fact["open"]
    assert last["turns_until_compacted"] == 0 and last["open"] and not fact["embedded"]
    assert refused["reason"] == "turn not found"
    assert record["totals"]["flagged_cases"] == [0, 1, 3, 4]
    assert len(record["moments"]) == 3
    read.validate(record, stage0.PUBLIC, "stage0.json")
    with pytest.raises(RehearsalError):
        read.validate({**record, "private": private("leak")}, stage0.PUBLIC, "stage0.json")
    for row in (control, cohorts["correct_action"]):
        row["rule_in_prompt"] = row.pop("rule_in_prompt_declared")
        with pytest.raises(RehearsalError):
            read.validate(record, stage0.PUBLIC, "stage0.json")
        row["rule_in_prompt_declared"] = row.pop("rule_in_prompt")


@pytest.mark.parametrize("cohort", stage0.COHORTS)
def test_form_errors(story, tmp_path, monkeypatch, capsys, cohort):
    original = next(row for row in story.cases if row["cohort"] == cohort)
    monkeypatch.setattr(stage0, "source_store", lambda *_: pytest.fail("opened source before form validation"))
    for key in original:
        if key == "derived":
            continue
        for row in ({k: v for k, v in original.items() if k != key}, {**original, key: {private("bad"): 1}}):
            write_cases(story.path, [story.cases[2], row])
            assert run.main(args_for(story, tmp_path)) == 2
            captured = "".join(capsys.readouterr())
            assert "line 2" in captured and key in captured and MARKER not in captured
    write_cases(story.path, [{**original, "derived": {"embedded": private("bad")}}])
    assert run.main(args_for(story, tmp_path)) == 2
    captured = "".join(capsys.readouterr())
    assert "derived" in captured and MARKER not in captured
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("row", ["not-json", "[]", '{"id": 1, "id": 2}', '{"cohort":"unknown"}'])
def test_bad_json_or_form(story, tmp_path, capsys, row):
    story.path.write_text(row + "\n")
    assert run.main(args_for(story, tmp_path)) == 2
    assert "line 1" in capsys.readouterr().err


@pytest.mark.parametrize("changes,key", [
    ({"cohort": private("cohort")}, "cohort"),
    ({"opening": private("opening")}, "opening"),
    ({"question": 5}, "question"),
    ({"answer_alt": [2]}, "answer_alt"),
    ({"turn": True}, "turn"),
    ({private("unknown_key"): private("unknown_value")}, "keys"),
])
def test_optional_or_bad_fields(story, tmp_path, capsys, changes, key):
    write_cases(story.path, [{**story.cases[0], **changes}])
    assert run.main(args_for(story, tmp_path)) == 2
    captured = "".join(capsys.readouterr())
    assert "line 1" in captured and key in captured and MARKER not in captured


def test_limit_and_vectors(story, tmp_path):
    with closing(sqlite3.connect(story.db)) as conn, conn:
        asof.create_vector_tables(conn)
        conn.execute("INSERT INTO lcm_chunk_meta (chunk_id, identity_hash, store_id) VALUES (?, ?, ?)",
                     (f"{story.turn}:0", "a", story.turn))
        conn.execute("INSERT INTO lcm_chunk_vectors VALUES (?, ?, ?)", (f"{story.turn}:0", "a", bytes(8)))
        conn.execute("INSERT INTO lcm_embedding_profile (identity_hash, provider, model_name, task, dim) "
                     "VALUES ('a', 'test', 'test', 'chunk', 2)")
    assert run.main(args_for(story, tmp_path, "--limit", 1, "--carry-vectors")) == 0
    record = record_at(tmp_path)
    assert len(record["moments"]) == 1 and len(record["cases"]) == 6
    assert all(row["embedded"] for row in record["cases"])


def test_query_only_answer(story, tmp_path):
    write_cases(story.path, [case("fact", story.turn, sources=[story.first], answer="other answer",
                                  answer_alt=[" SECRET\n ANSWER "], question="Is it secret answer?")])
    assert run.main(args_for(story, tmp_path)) == 0
    fact, = record_at(tmp_path)["cases"]
    assert (fact["answer_in_prompt"], fact["answer_in_query"], fact["out_of_prompt"]) == (False, True, True)


@pytest.mark.parametrize("field,value", [("answer", ""), ("answer", " \t"), ("stale_answer", ""),
                                         ("stale_answer", "\n"), ("answer_alt", [""]), ("answer_alt", [" \t"])])
def test_empty_answers(story, field, value):
    original = story.cases[1 if field == "stale_answer" else 0]
    write_cases(story.path, [story.cases[2], {**original, field: value}])
    with pytest.raises(RehearsalError, match=f"cases line 2 {field} empty"):
        stage0.cases_from(story.path)


@pytest.mark.parametrize("covering_session", ["successor", "other", None])
@pytest.mark.parametrize("malformed", [None, "not-json", "object", "scalar"])
def test_compaction_after_rotation(tmp_path, covering_session, malformed):
    db, home = tmp_path / "rotation.sqlite3", tmp_path / "home"
    home.mkdir()
    with fixture.Clock() as clock, ExitStack() as stack:
        w = fixture.Writer(db, home, clock, stack)
        older = w.say("old", "c", "user", "older")
        turn = w.say("old", "c", "user", "turn")
        w.summarize("old", [turn], "same time", created_at=clock.now)
        w.rotate("old", "successor")
        w.say("successor", "c", "user", "first successor turn")
        w.summarize("successor", [older], "older rows only")
        other = w.say("other", "other", "user", "unrelated")
        unrelated = w.summarize("other", [other], "unrelated summary")
        w.say("successor", "c", "user", "second successor turn")
        if covering_session is not None:
            w.summarize(covering_session, [turn], "covering summary", created_at=clock.now)
        w.rotate("successor", "next")
        w.say("next", "c", "user", "after compaction")
    with closing(sqlite3.connect(db)) as conn:
        if malformed is not None:
            bad = {"not-json": "not-json", "object": json.dumps({"source": turn}), "scalar": json.dumps(turn)}
            conn.execute("UPDATE summary_nodes SET source_ids = ? WHERE node_id = ?", (bad[malformed], unrelated))
        index = asof.Index(conn, home / asof.PAYLOADS, guard_sources=True)
        assert stage0.source_turn(index, turn) == dict(turns_until_compacted=2 if covering_session else 3,
                                                      open=covering_session is None, embedded=False)


def test_compaction_of_older_rows_does_not_close_turn(tmp_path):
    db, home = tmp_path / "older.sqlite3", tmp_path / "home"
    home.mkdir()
    with fixture.Clock() as clock, ExitStack() as stack:
        w = fixture.Writer(db, home, clock, stack)
        older = w.say("s", "c", "user", "older")
        turn = w.say("s", "c", "user", "turn")
        w.summarize("s", [turn], "same instant", created_at=clock.now)
        w.say("s", "c", "user", "next")
        w.summarize("s", [older], "older only")
        w.say("s", "c", "user", "last")
    with closing(sqlite3.connect(db)) as conn:
        index = asof.Index(conn, home / asof.PAYLOADS, guard_sources=True)
        assert stage0.source_turn(index, turn) == dict(turns_until_compacted=2, open=True, embedded=False)


def test_compaction_publication_time(tmp_path):
    db, home = tmp_path / "publication.sqlite3", tmp_path / "home"
    home.mkdir()
    with fixture.Clock() as clock, ExitStack() as stack:
        w = fixture.Writer(db, home, clock, stack)
        created = clock.now
        turn = w.say("s", "c", "user", "turn")
        w.say("s", "c", "user", "before publication")
        w.summarize("s", [turn], "published later", created_at=created, level=1)
        w.say("s", "c", "user", "after publication")
    with closing(sqlite3.connect(db)) as conn:
        index = asof.Index(conn, home / asof.PAYLOADS, guard_sources=True)
        assert stage0.source_turn(index, turn) == dict(turns_until_compacted=1, open=False, embedded=False)


@pytest.mark.parametrize("imported_turn", [False, True])
def test_compaction_import_clock(story, imported_turn):
    with closing(sqlite3.connect(story.db)) as conn:
        conn.execute("CREATE TABLE lcm_imported_messages (target_store_id INTEGER, imported_at REAL)")
        after, = conn.execute("SELECT max(ingested_at) FROM messages").fetchone()
        conn.execute("INSERT INTO lcm_imported_messages VALUES (?, ?)",
                     (story.turn if imported_turn else story.between, after + 1))
        index = asof.Index(conn, story.payloads, guard_sources=True)
        assert stage0.source_turn(index, story.turn) == dict(turns_until_compacted=13 if imported_turn else 0,
                                                            open=imported_turn, embedded=False)


@pytest.mark.parametrize("dtype, size", [("float32", 8), ("int8", 6)])
def test_embedding_presence(story, dtype, size):
    with closing(sqlite3.connect(story.db)) as conn, conn:
        asof.create_vector_tables(conn)
        def chunk(turn, identity, archived=0, vector=True, length=size):
            key = (f"{turn}:0", identity)
            conn.execute("INSERT INTO lcm_chunk_meta (chunk_id, identity_hash, store_id, archived) VALUES (?, ?, ?, ?)",
                         (*key, turn, archived))
            if vector:
                conn.execute("INSERT INTO lcm_chunk_vectors VALUES (?, ?, ?)", (*key, bytes(length)))
        def profile(identity, task, stamp, active=1, archived_at=None):
            conn.execute("INSERT INTO lcm_embedding_profile (identity_hash, provider, model_name, task, registered_at, "
                         "active, archived_at, dim, dtype) VALUES (?, 'test', 'test', ?, ?, ?, ?, 2, ?)",
                         (identity, task, stamp, active, archived_at, dtype))
        chunk(story.turn, "retired")
        chunk(story.gap, "current", archived=1)
        chunk(story.gap2, "current")
        chunk(story.first, "current", vector=False)
        conn.execute("INSERT INTO lcm_chunk_binary VALUES (?, ?, ?)", (f"{story.first}:0", "current", b"a"))
        index = asof.Index(conn, story.payloads, guard_sources=True)
        assert not stage0.source_turn(index, story.turn)["embedded"]  # no profile metadata
        profile("retired", "chunk", "5", active=0)
        profile("current", "chunk+prefix", "2")
        profile("summary", "summary", "3")
        profile("older", "chunk", "1")
        profile("archived", "chunk", "4", archived_at="5")
        chunk(story.between, "summary")
        chunk(story.later[0], "older")
        chunk(story.later[1], "archived")
        chunk(story.later[2], "current", length=1)
        assert [stage0.source_turn(index, i)["embedded"] for i in
                (story.turn, story.gap, story.gap2, story.first, story.between, *story.later[:3])] == [
                    False, False, True, False, False, False, False, False]


@pytest.mark.parametrize("state", ["missing", "empty", "inactive", "summary"])
def test_embedding_requires_chunk_profile(story, state):
    with closing(sqlite3.connect(story.db)) as conn, conn:
        asof.create_vector_tables(conn)
        conn.execute("INSERT INTO lcm_chunk_meta (chunk_id, identity_hash, store_id) VALUES (?, 'a', ?)",
                     (f"{story.turn}:0", story.turn))
        conn.execute("INSERT INTO lcm_chunk_vectors VALUES (?, 'a', ?)", (f"{story.turn}:0", bytes(8)))
        if state == "missing":
            conn.execute("DROP TABLE lcm_embedding_profile")
        elif state in ("inactive", "summary"):
            conn.execute("INSERT INTO lcm_embedding_profile (identity_hash, provider, model_name, task, dim, active) "
                         "VALUES ('a', 'test', 'test', ?, 2, ?)",
                         ("summary" if state == "summary" else "chunk", int(state == "summary")))
        index = asof.Index(conn, story.payloads, guard_sources=True)
        assert not stage0.source_turn(index, story.turn)["embedded"]


def sample_args(story, out, *extra):
    return ["stage0-sample", "--store", str(story.db), "--cases", str(story.path), "--out", str(out),
            "--ordinary-row", str(story.turn), "--ordinary-first", str(story.gap), "--ordinary-seed", "12",
            *map(str, extra)]


def test_sample_source_overlap(story, tmp_path, capsys):
    out = story.db.parent / "sample.json"
    assert run.main(sample_args(story, out, "--ordinary-count", 1, "--payloads", story.payloads)) == 2
    assert "overlaps the source copy" in capsys.readouterr().err and not out.exists()
    payloads = tmp_path / "other-payloads"
    payloads.mkdir()
    (payloads / "sentinel").write_text("preserve")
    out = payloads / "sample.json"
    assert run.main(sample_args(story, out, "--ordinary-count", 1, "--payloads", payloads)) == 2
    assert "overlaps the source copy" in capsys.readouterr().err and not out.exists()


def test_sample_requires_payloads(story, tmp_path, capsys):
    payloads = tmp_path / "other-payloads"
    payloads.mkdir()
    (payloads / "sentinel").write_text("preserve")
    out = payloads / "sample.json"
    before = set(tmp_path.rglob("*"))
    with pytest.raises(SystemExit) as error:
        run.main(sample_args(story, out, "--ordinary-count", 1))
    assert error.value.code == 2
    assert "arguments are not valid" in capsys.readouterr().err
    assert set(tmp_path.rglob("*")) == before


@pytest.mark.parametrize("live", [False, True])
def test_sample_leaf_link(story, tmp_path, live):
    target, out = tmp_path / "target", tmp_path / "sample"
    if live:
        target.write_text("preserve")
    out.symlink_to(target)
    assert run.main(sample_args(story, out, "--ordinary-count", 1, "--payloads", story.payloads)) == 2
    assert out.is_symlink() and target.exists() == live
    if live:
        assert target.read_text() == "preserve"


def test_group_capacity(story, tmp_path, capsys):
    keep, exclude = tmp_path / "keep", tmp_path / "exclude"
    keep.write_text(json.dumps([story.later[2], story.later[2]]) + "\n")
    exclude.write_text(private("5") + "$\n")
    out = tmp_path / "sample.json"
    spec = sample_args(story, out, "--payloads", story.payloads, "--keep-out", keep,
                       "--ordinary-exclude", exclude, "--ordinary-group-size", 2)
    # Runs before/after each interruption: [gap,gap2], [between,later0,later1],
    # [later3,later4], [later6,...,later10]. Only five disjoint pairs fit.
    assert run.main([*spec, "--ordinary-groups", "6"]) == 2
    assert "ordinary group capacity too small: 5" in capsys.readouterr().err and not out.exists()
    assert run.main([*spec, "--ordinary-groups", "5"]) == 0
    groups = json.loads(out.read_text())["groups"]
    allowed = [[story.gap, story.gap2], [story.between, story.later[0]], story.later[:2],
               story.later[3:5], *[story.later[i:i+2] for i in range(6, 10)]]
    assert len({i for group in groups for i in group}) == 10
    assert all(group in allowed for group in groups)


@pytest.mark.parametrize("exact,allow", [(False, False), (False, True), (True, False)])
def test_counter_gate(story, tmp_path, capsys, monkeypatch, exact, allow):
    from hermes_lcm import tokens

    # This isolated venv has no tiktoken. Exercise the offline loader decision with a stand-in encoder.
    monkeypatch.setitem(sys.modules, "tiktoken", SimpleNamespace(load=SimpleNamespace(read_file=lambda *_: None)))
    monkeypatch.setattr(tokens, "_encoder", None)
    monkeypatch.setattr(tokens, "_encoder_ready", False)
    encoder = SimpleNamespace(encode=lambda text, **_: text.split()) if exact else None
    monkeypatch.setattr(tokens, "_load_encoder", lambda: encoder)
    args = args_for(story, tmp_path, "--limit", 1)
    if not allow:
        args.remove("--allow-estimate")
    if not exact and not allow:
        monkeypatch.setattr(asof, "each_moment", lambda *_a, **_kw: pytest.fail("built a moment without exact counter"))
        assert run.main(args) == 2
        assert "exact token counter" in capsys.readouterr().err
        assert not (tmp_path / "out").exists() and not (tmp_path / "work").exists()
    else:
        assert run.main(args) == 0
        assert record_at(tmp_path)["counter"] == ("exact" if exact else "estimate")


@pytest.mark.parametrize("mode", ["independent", "groups"])
def test_sample(story, tmp_path, capsys, mode):
    plan, second = tmp_path / "sample.json", tmp_path / "second.json"
    keep, exclude = tmp_path / "keep", tmp_path / "exclude"
    keep.write_text(json.dumps([story.later[0], story.later[0]]) + "\n")
    exclude.write_text("\n" + private("1") + "$\n\n")
    spec = ["stage0-sample", "--store", str(story.db), "--payloads", str(story.payloads),
            "--cases", str(story.path), "--keep-out", str(keep),
            "--ordinary-row", str(story.turn), "--ordinary-first", str(story.gap), "--ordinary-seed", "12",
            "--ordinary-exclude", str(exclude)]
    mode_args = ["--ordinary-count", "4"] if mode == "independent" else ["--ordinary-groups", "2", "--ordinary-group-size", "2"]
    for path in (plan, second):
        assert run.main([*spec, *mode_args, "--out", str(path)]) == 0
    assert plan.read_bytes() == second.read_bytes()
    sample = json.loads(plan.read_text())
    assert sample["mode"] == mode and len(set(sample["turns"])) == 4
    assert sample["set_aside"] == dict(first=1, keep_out=1, cases=2, exclude=1)
    assert "excluded" not in sample["options"]
    assert sample["options"]["excluded_count"] == 1
    assert sample["options"]["excluded_sha256"] == sha256(f"[{story.later[1]}]".encode()).hexdigest()
    eligible = [story.gap, story.gap2, story.between, *story.later[2:-1]]
    assert sample["population"] == len(eligible)
    original = [story.first, story.gap, story.gap2, story.turn, story.between, *story.later]
    for group in sample["groups"]:
        assert group == original[original.index(group[0]):original.index(group[0]) + len(group)]
    assert not set(sample["turns"]) & {story.first, story.turn, story.last, *story.later[:2]}
    assert run.main(args_for(story, tmp_path, "--sample", plan, "--ordinary-exclude", exclude)) == 0
    record = record_at(tmp_path)
    assert record["sample_sha256"] == sample["sha256"] and record["sample"] == sample
    assert [(row["turn"], row["moment"]) for row in record["ordinary"]] == [(i, g[0]) for g in sample["groups"] for i in g]
    assert MARKER not in json.dumps(record) + plan.read_text() + "".join(capsys.readouterr())
    sample["turns"][0] = story.first
    second.write_text(json.dumps(sample))
    other = tmp_path / "other"
    other.mkdir()
    assert run.main(args_for(story, other, "--sample", plan)) == 2  # cannot replay private matches without their file
    assert "ordinary sample mismatch" in capsys.readouterr().err
    assert run.main(args_for(story, other, "--sample", second, "--ordinary-exclude", exclude)) == 2
    assert "ordinary sample mismatch" in capsys.readouterr().err
    assert not (other / "out").exists() and not (other / "work").exists()
    assert run.main([*spec, "--ordinary-count", "100", "--out", str(tmp_path / "too-many")]) == 2
    assert f"ordinary population too small: {len(eligible)}" in capsys.readouterr().err


@pytest.mark.parametrize("live", [False, True])
def test_work_leaf_links(story, tmp_path, live):
    target = tmp_path / "target"
    if live:
        target.mkdir()
        (target / "sentinel").write_text("preserve")
    work = tmp_path / "work"
    work.symlink_to(target, target_is_directory=True)
    with pytest.raises(FileExistsError):
        asof.each_moment(story.db, story.payloads, [story.turn], work, lambda *_: pytest.fail("visited"))
    legacy_cases = tmp_path / "legacy.jsonl"
    write_cases(legacy_cases, [dict(turn=story.turn, holds=None, kind="no answer", expected="x")])
    with pytest.raises(FileExistsError):
        run.measure(story.db, story.payloads, legacy_cases, work)
    assert run.main(args_for(story, tmp_path)) == 2
    assert work.is_symlink() and work.readlink() == target and target.exists() == live
    if live:
        assert list(target.iterdir()) == [target / "sentinel"]
        assert (target / "sentinel").read_text() == "preserve"


@pytest.mark.parametrize("live", [False, True])
def test_measure_work_collision(story, tmp_path, monkeypatch, live):
    target, out = tmp_path / "target", tmp_path / "measurement"
    if live:
        target.mkdir()
        (target / "sentinel").write_text("preserve")
    new_output = asof.new_output

    @contextmanager
    def plant(path):
        with new_output(path):
            if path == out:
                (path / "work").symlink_to(target, target_is_directory=True)
            yield

    monkeypatch.setattr(asof, "new_output", plant)
    cases = write_cases(tmp_path / "legacy.jsonl", [dict(turn=story.turn, holds=None, kind="no answer", expected="x")])
    with pytest.raises(FileExistsError):
        run.measure(story.db, story.payloads, cases, out)
    assert not out.exists() and target.exists() == live
    if live:
        assert list(target.iterdir()) == [target / "sentinel"]


@pytest.mark.parametrize("location", ["same", "out-in-work", "work-in-out", "source", "payloads"])
def test_folder_overlap(story, tmp_path, location):
    work, out = tmp_path / "work", tmp_path / "out"
    paths = {"same": (work, work), "out-in-work": (work, work / "out"), "work-in-out": (out / "work", out),
             "source": (story.db.parent / "work", out), "payloads": (work, story.payloads / "out")}
    work, out = paths[location]
    assert run.main(args_for(story, tmp_path, "--work", work, "--out", out)) == 2
    assert not work.exists() and not out.exists()


def test_sigterm_cleanup(story, tmp_path, monkeypatch, capsys):
    previous = signal.getsignal(signal.SIGTERM)
    def interrupted(*_args, **_kwargs):
        assert len(list((tmp_path / "work").iterdir())) == 1
        os.kill(os.getpid(), signal.SIGTERM)
        pytest.fail("visit survived SIGTERM")
    monkeypatch.setattr(stage0, "visit_case", interrupted)
    assert run.main(args_for(story, tmp_path)) == 130
    assert signal.getsignal(signal.SIGTERM) == previous
    assert not (tmp_path / "work").exists() and not (tmp_path / "out").exists()
    assert MARKER not in "".join(capsys.readouterr())


def test_prompt_refusal(story, tmp_path, capsys):
    write_cases(story.path, [{**story.cases[2], "question": ""}])
    assert run.main(args_for(story, tmp_path, "--limit", 1)) == 0
    record = record_at(tmp_path)
    assert all(r["reason"] == prompt.NO_QUESTION for r in record["cases"])
    assert MARKER not in json.dumps(record) + "".join(capsys.readouterr())
