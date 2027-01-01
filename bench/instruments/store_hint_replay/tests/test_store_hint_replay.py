import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import datetime
from functools import partial
from hashlib import sha256

import pytest

from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError, SocketGuard
from bench.instruments.history_card.run import load_cells
from bench.instruments.store_hint_replay import read, run
from bench.instruments.store_hint_replay.fixture import EPOCH, SCHEMA, build, index
from bench.instruments.store_hint_replay.rules import DAY, HOUR, RULES

load_cells()

from bench.instruments.store_hint_replay.hint import (  # noqa: E402
    Boundary,
    StoreScope,
    count_readings,
    count_topics,
    terms,
    tool_exclusions,
)


@pytest.fixture
def db():
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript(SCHEMA)
        yield conn


def add(conn, content, *, saved=EPOCH, observed=None, role="assistant", session="foreground",
        source=None, tool=None, call=None, calls=None, tokens=4):
    return conn.execute(
        "INSERT INTO messages(session_id,source,role,content,tool_name,tool_call_id,tool_calls,"
        "timestamp,observed_at,token_estimate) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (session, source, role, content, tool, call, calls, saved, observed, tokens),
    ).lastrowid


def hits(conn, query, *, boundary=Boundary(10_000, EPOCH + 100), limit=0.5, arm="original"):
    index(conn)
    return count_topics(query, boundary, conn, limit, arm=arm)


def test_term_priority_whole_and_cap():
    text = "the amber ax_92 \"pearl forest\" " + " ".join(f"word{i}" for i in range(20))
    actual = terms(text)
    assert len(actual) == 12
    assert actual[:3] == [("quoted", '"pearl forest"', ""), ("identifier", '"ax_92"', "ax_92"),
                          ("word", '"amber"', "")]


def test_empty_host_note_and_large_input():
    assert not terms('the <active_memory>rarehidden</active_memory>')
    assert not terms("")
    words = " ".join(f"term{i}" for i in range(5000))
    assert [item[1] for item in terms(words)] == [f'"term{i}"' for i in range(12)]


def test_japanese_and_quoted_phrase(db):
    for _ in range(3):
        add(db, "日本語 abacus copper")
        add(db, "abacus brass copper")
    state, topics = hits(db, '日本語 "abacus copper"')
    assert state == "done"
    assert [(t.kind, t.count) for t in topics] == [("quoted", 3), ("word", 3)]


def test_identifier_keeps_literal_spelling(db):
    for _ in range(3):
        add(db, "ax_92")
        add(db, "ax 92")
    _, topics = hits(db, "ax_92")
    assert [(t.kind, t.count, t.ids) for t in topics] == [("identifier", 3, (5, 3, 1))]


def test_next_but_one_two_common_words(db):
    for _ in range(201):
        for word in ("harbor", "quick", "restart"):
            add(db, word)
    ids = {add(db, "restart system harbor") for _ in range(4)}
    _, (topic,) = hits(db, "harbor quick restart")
    assert topic.kind == "pair"
    assert set(topic.ids) == ids
    assert not count_topics("harbor quick quick restart", Boundary(10_000, EPOCH + 100), db, arm="original")[1]


def test_ceiling_floors_three_winners_and_ties(db):
    for word, count in (("agate", 3), ("beryl", 3), ("coral", 3), ("diamond", 3),
                        ("ruby", 200), ("sapphire", 201), ("opal", 2), ("topaz", 1)):
        for _ in range(count):
            add(db, word)
    _, winners = hits(db, "diamond beryl agate coral ruby sapphire opal topaz")
    assert [w.expression for w in winners] == ['"diamond"', '"beryl"', '"agate"']
    boundary = Boundary(10_000, EPOCH + 2 * DAY)
    assert [t.count for t in count_topics("ruby sapphire opal", boundary, db)[1]] == [200]
    assert not count_topics("ruby", boundary, db, arm="strict-limit50")[1]
    assert [t.count for t in count_topics("sapphire", boundary, db, arm="strict-limit1000")[1]] == [201]


def test_filter_before_limit_and_tool_names(db):
    oldest = [add(db, "quartz") for _ in range(3)]
    payload = json.dumps([{"id": "call", "function": {"name": "lcm_recall"}}])
    add(db, "", calls=payload)
    for _ in range(300):
        add(db, "quartz", role="tool", tool="lcm_grep")
    add(db, "quartz", role="tool", call="call", tool="other")
    add(db, "quartz", role="tool", call="call")
    add(db, "", calls=json.dumps([{"id": "call", "function": {"name": "other"}}]), session="another")
    unrelated = add(db, "quartz", role="tool", call="call", session="another")
    add(db, "quartz", session="lcm-sidecar:foreground")
    add(db, "quartz", source="subagent")
    add(db, "quartz", session="fixture-child")
    db.execute("INSERT INTO session_lineage VALUES ('fixture-child','foreground','compression')")
    _, (topic,) = hits(db, "quartz")
    assert set(topic.ids) == {*oldest, unrelated}


@pytest.mark.parametrize("name", ["lcm_retrieve", "mcp_lcm-x_lcm_retrieve", "mcp__lcm-x__lcm_retrieve"])
def test_own_answers_are_known_by_every_name_hermes_gives_them(db, name):
    session = "own-answers"
    add(db, "", role="assistant", calls=json.dumps([{"id": "call", "function": {"name": name}}]), session=session)
    named = add(db, "quartz", role="tool", tool=name, session=session)
    inferred = add(db, "quartz", role="tool", call="call", session=session)
    other = add(db, "quartz", role="tool", tool="mcp__lcm-x__external_lookup", session=session)
    found = dict(tool_exclusions(db))
    assert found[named] == found[inferred] == "LCM tool" and found[other] == "unmatched tool"


def test_hidden_copy_exclusion(db):
    from hermes_lcm.store import ensure_message_copy_table

    add(db, "quartz")
    add(db, "quartz")
    duplicate = add(db, "quartz")
    ensure_message_copy_table(db)
    db.execute("INSERT INTO lcm_message_copy VALUES (?, 'hash', 'key', 1, ?)", (duplicate, EPOCH))
    assert hits(db, "quartz") == ("done", ())


def test_boundary_import_dates_and_current_row(db):
    add(db, "quartz", saved=EPOCH + 20, observed=EPOCH + 19)
    newer = add(db, "quartz", saved=EPOCH + 23, observed=EPOCH + 22)
    imported = add(db, "quartz", saved=EPOCH - 1000)
    db.execute("INSERT INTO lcm_imported_messages VALUES (?, ?)", (imported, EPOCH + 25))
    later = add(db, "quartz", saved=EPOCH - 20)
    db.execute("INSERT INTO lcm_imported_messages VALUES (?, ?)", (later, EPOCH + 36))
    add(db, "quartz", saved=EPOCH + 34)
    turn = add(db, "quartz", saved=EPOCH + 33, observed=EPOCH + 30, role="user")
    add(db, "quartz", saved=EPOCH + 20)
    scope = StoreScope(db)
    assert scope.boundary(db, turn, EPOCH + 33, None) == Boundary(turn - 1, EPOCH + 33)
    boundary = scope.boundary(db, turn, EPOCH + 33, EPOCH + 30)
    assert boundary == Boundary(turn - 1, EPOCH + 30)
    _, (topic,) = hits(db, "quartz", boundary=boundary)
    assert topic.ids == (imported, newer, 1)
    assert (topic.newest, topic.date_kind) == (EPOCH + 22, "event time")


def test_current_and_late_message_can_fall_inside_different_cutoffs(db):
    add(db, "quartz")
    add(db, "quartz", saved=EPOCH + 40)
    second = add(db, "quartz", saved=EPOCH + 5)
    turn = add(db, "quartz", saved=EPOCH + 10, observed=EPOCH + 11, role="user")
    scope = StoreScope(db)
    boundary = scope.boundary(db, turn, EPOCH + 10, EPOCH + 11)
    assert boundary == Boundary(second, EPOCH + 11)
    assert hits(db, "quartz", boundary=boundary) == ("done", ())


def test_saved_fallback_and_unknown(db):
    add(db, "quartz")
    add(db, "quartz", observed=1)
    add(db, "quartz", saved=EPOCH + 1, observed=EPOCH + 1000)
    _, (topic,) = hits(db, "quartz")
    assert (topic.newest, topic.date_kind) == (EPOCH + 1, "saved")
    assert count_topics("quartz", Boundary(3, EPOCH + 100), db, 0) == ("unknown", ())
    assert count_topics("", None, db) == ("boundary", ())
    assert count_topics("", Boundary(3, EPOCH + 100), db) == ("empty", ())


def test_imported_row_can_have_newest_event_date(db):
    for i in (0, 1, 2):
        add(db, "quartz", saved=EPOCH + 100 - i, observed=EPOCH + 20 - i)
    db.execute("INSERT INTO lcm_imported_messages VALUES (1, ?)", (EPOCH + 150,))
    _, (topic,) = hits(db, "quartz", boundary=Boundary(3, EPOCH + 200))
    assert (topic.newest, topic.date_kind) == (EPOCH + 20, "event time")


def test_reported_sql_interrupt_discards_count(db, monkeypatch):
    for _ in range(3):
        add(db, "quartz")
    index(db)

    def interrupted(*args, **kwargs):
        error = sqlite3.OperationalError("interrupted")
        error.sqlite_errorcode = sqlite3.SQLITE_INTERRUPT
        raise error

    monkeypatch.setattr("bench.instruments.store_hint_replay.hint.best_row_time", interrupted)
    assert count_topics("quartz", Boundary(3, EPOCH + 100), db) == ("unknown", ())


@pytest.mark.parametrize(("hours", "speaks"), [(23, False), (24, False), (25, True)])
def test_age_uses_newest_event_not_last_row_or_save_time(db, hours, speaks):
    at = EPOCH + 5 * DAY
    add(db, "quartz", observed=at - hours * HOUR, saved=at - HOUR)
    for _ in range(4):
        add(db, "quartz", saved=at - 2 * DAY)
    _, topics = hits(db, "quartz", boundary=Boundary(5, at), arm="strict")
    assert bool(topics) is speaks


@pytest.mark.parametrize(("count", "speaks"), [(4, False), (5, True)])
def test_floor_for_words_and_pairs(db, count, speaks):
    for _ in range(201):
        add(db, "agate")
        add(db, "copper")
    for _ in range(count):
        add(db, "quartz agate copper")
    boundary = Boundary(500, EPOCH + 2 * DAY)
    _, topics = hits(db, "quartz agate copper", boundary=boundary, arm="strict")
    assert [topic.kind for topic in topics] == (["word", "pair"] if speaks else [])
    assert [topic.kind for topic in count_topics("quartz agate copper", boundary, db, arm="strict-floor3")[1]] == [
        "word", "pair",
    ]


@pytest.mark.parametrize(("arm", "cluster", "speaks"), [
    ("wide", 59, False), ("wide", 60, True), ("strict", 79, False), ("strict", 80, True),
])
def test_share_threshold(db, arm, cluster, speaks):
    for offset in range(100):
        add(db, "quartz", saved=EPOCH if offset < cluster else EPOCH + 4 * DAY)
    _, topics = hits(db, "quartz", boundary=Boundary(100, EPOCH + 6 * DAY), arm=arm)
    assert bool(topics) is speaks


@pytest.mark.parametrize(("start", "end", "speaks"), [
    ("2026-03-05T23:59:00+00:00", "2026-03-08T23:59:00+00:00", True),
    ("2026-03-06T12:00:00-05:00", "2026-03-09T13:00:00-04:00", True),
    ("2026-03-06T12:00:00-05:00", "2026-03-09T13:01:00-04:00", False),
])
def test_sliding_72_hour_window(db, start, end, speaks):
    first, last = (datetime.fromisoformat(value).timestamp() for value in (start, end))
    add(db, "quartz", saved=first - 4 * DAY)
    for stamp in (first, first + DAY, first + 2 * DAY, last):
        add(db, "quartz", saved=stamp)
    _, topics = hits(db, "quartz", boundary=Boundary(5, last + 2 * DAY), arm="strict")
    assert bool(topics) is speaks


def test_numeric_topics_are_removed_and_identifiers_and_quotes_can_be_spread(db):
    text = '6.2 2026-11-09 v1.2.3 42 v2.4.0-rc.1+build.9 "2026-11-09" order_42 "garden bench"'
    assert terms(text, exclude_numbers=True) == [
        ("quoted", '"garden bench"', ""), ("identifier", '"order_42"', "order_42"),
    ]
    for i in range(3):
        add(db, "order_42 garden bench", saved=EPOCH + i * 4 * DAY)
    _, topics = hits(db, text, boundary=Boundary(3, EPOCH + 10 * DAY), arm="strict")
    assert [(topic.kind, topic.count) for topic in topics] == [("quoted", 3), ("identifier", 3)]


def test_three_rarest_are_chosen_after_applying_rule(db):
    for word, count in (("agate", 3), ("beryl", 4), ("coral", 5), ("diamond", 6), ("ruby", 7), ("opal", 8)):
        for _ in range(count):
            add(db, word)
    _, topics = hits(db, "opal ruby agate beryl diamond coral", boundary=Boundary(40, EPOCH + 2 * DAY), arm="strict")
    assert [topic.expression for topic in topics] == ['"coral"', '"diamond"', '"ruby"']


def test_one_query_per_candidate_matches_independent_readings(db):
    for word, count in (("quartz", 5), ("copper", 51), ("agate", 201), ("opal", 1001)):
        for _ in range(count):
            add(db, word)
    for i in range(10):
        add(db, "agate opal order_42 6.2", saved=EPOCH + (4 * DAY if i >= 6 else 0))
    index(db)
    scope = StoreScope(db)
    boundary = Boundary(2000, EPOCH + 6 * DAY)
    query = "quartz 6.2 copper agate opal order_42"
    queries = []
    db.set_trace_callback(lambda sql: queries.append(sql) if "messages_fts MATCH" in sql else None)
    shared = count_readings(query, boundary, db, scope=scope)
    unique_queries = set(queries)
    assert len(queries) == len(unique_queries) == 9
    queries.clear()
    independent = {arm: count_readings(query, boundary, db, scope=scope, arms=(arm,))[arm] for arm in RULES}
    assert len(queries) > len(unique_queries)
    assert {arm: value[:2] for arm, value in shared.items()} == {
        arm: value[:2] for arm, value in independent.items()
    }


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "source.sqlite3"
    build(path, 500)
    return path


@pytest.mark.parametrize(("cases", "reason"), [
    ("9999\t1", "turn id missing"),
    ("6\t9999", "answer id missing"),
    ("6\t7", "answer is newer"),
    ("6\t6", "answer is newer"),
    ("1\t2", "turn is not a message of the person"),
    ("4\t1\n4\t2", "duplicate case turn"),
    ("4\tprivatecanary", "invalid case ids"),
])
def test_draw_refusals(tmp_path, store, cases, reason):
    path = tmp_path / "cases.tsv"
    path.write_text(cases)
    with pytest.raises(RehearsalError, match=reason):
        run.draw(store, path, tmp_path / "out", SocketGuard())


def test_draw_refuses_early_id_saved_after_turn(tmp_path, store):
    with sqlite3.connect(store) as conn:
        conn.execute("UPDATE messages SET timestamp=? WHERE store_id=1", (EPOCH + 3 * DAY,))
    path = tmp_path / "cases.tsv"
    path.write_text("6\t1\n")
    with pytest.raises(RehearsalError, match="answer was stored after the boundary"):
        run.draw(store, path, tmp_path / "out", SocketGuard())


def scoring_input():
    data = {}
    entries = []
    for turn in range(215):
        case = turn < 15
        entries.append(dict(turn=turn, answer=1 if case else None, boundary=1))
        topics = [{}] if case or turn < 35 else []
        data[turn] = {arm: dict(state="done", ms=99, topics=topics, hit=case) for arm in read.ARMS}
    return entries, data


@pytest.mark.parametrize("bar", [None, "1", "2", "3", "4", "marks", "few"])
def test_bars_at_threshold_and_missed(bar):
    entries, data = scoring_input()
    marks = {(turn, rule): "useful" if turn < 25 else "noise" for turn in range(15, 35) for rule in read.JUDGED}
    for turn in range(3 if bar != "1" else 4):
        data[turn]["strict"]["hit"] = False
    if bar == "2":
        data[35]["strict"]["topics"] = [{}]
        marks[35, "strict"] = "noise"
        marks[25, "strict"] = "useful"
    if bar == "3":
        marks[15, "strict"] = "noise"
        data[15]["wide"]["topics"] = []
        data[35]["wide"]["topics"] = [{}]
        marks[35, "wide"] = "useful"
    for turn in range(11 if bar == "4" else 10):
        data[turn]["strict"]["ms"] = 100
    if bar == "few":
        entries[0]["boundary"] = None
    report = read.render(entries, data, None if bar == "marks" else marks)
    expected = "PASS (strict)" if bar is None else ("NOT READABLE" if bar in {"marks", "few"} else "PASS (wide)")
    assert report.splitlines()[-1] == expected
    if bar == "marks":
        assert "marks missing" in report
    elif bar == "few":
        assert "| strict | NOT READABLE |" in report and "| wide | NOT READABLE |" in report
    elif bar is None:
        assert "| strict | PASS |" in report and "| wide | PASS |" in report
    else:
        assert f"| strict | MISSED ({bar}) |" in report and "| wide | PASS |" in report


def test_union_sheet_counts_marks_separately_and_both_rules_can_miss(tmp_path):
    entries, data = scoring_input()
    data[15]["strict"]["topics"] = []
    data[16]["wide"]["topics"] = []
    speaking = read.speaking_turns(entries, data)
    assert list(speaking.items())[:3] == [(15, ("wide",)), (16, ("strict",)), (17, ("strict", "wide"))]
    sheet = tmp_path / "marks.tsv"
    sheet.write_text(read.SHEET_HEADER + "\n" + "".join(
        f"{turn}\t{rule}\t{'useful' if rule == 'wide' and turn == 15 or 17 <= turn < 26 else 'noise'}\n"
        for turn, rules in speaking.items() for rule in rules
    ))
    marks = read.load_marks(sheet, speaking)
    assert "| 3 | 9/19 | MISSED | 10/19 | PASS |" in read.render(entries, data, marks)
    for turn in range(4):
        data[turn]["wide"]["hit"] = False
    assert read.render(entries, data, marks).splitlines()[-1] == "MISSED (strict (3), wide (1))"


def isolated_cli_env(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    return {**os.environ, "HOME": str(home), "HERMES_HOME": str(home), "PYTHONDONTWRITEBYTECODE": "1"}


def test_safe_cli_roundtrip(tmp_path, store):
    canary = "fixturecase"
    cases = tmp_path / "cases.tsv"
    cases.write_text("turn\tanswer\n" + "".join(f"{turn}\t1\n" for turn in range(6, 21)))
    out = tmp_path / "out"
    env = isolated_cli_env(tmp_path)
    before = sha256(store.read_bytes()).digest()

    def cli(command, *args):
        return subprocess.check_output(
            [sys.executable, "-m", "bench.instruments.store_hint_replay.run", command, "--out", str(out), *args],
            env=env, text=True,
        )

    cli("draw", "--store", str(store), "--cases", str(cases))
    cli("run", "--store", str(store))
    assert "marks missing" in cli("read")
    sheet = tmp_path / "marks.tsv"
    ids = cli("sheet")
    sheet.write_text(ids.replace("\t\n", "\tuseful\n"))
    table = cli("read", "--marks", str(sheet))
    assert "15/15" in table
    assert "| strict-prompt | 9/15" in table
    assert sha256(store.read_bytes()).digest() == before
    for public in (out / "turns.json", out / "readings.jsonl", sheet):
        assert canary not in public.read_text()
        assert "fixturecase" not in table
    assert (out / "private-store.sqlite3").stat().st_mode & 0o777 == 0o600
    public = out / "readings.jsonl"
    original = public.read_text()
    public.write_text(original.replace('"state":"done"', '"state":"fixturecase"', 1))
    with pytest.raises(RehearsalError, match="outside the allowlist"):
        read.public_rows(out)


def test_no_socket(tmp_path, store):
    cases = tmp_path / "cases.tsv"
    cases.write_text("4\t1\n")
    harness = """
from bench.instruments.history_card import run as history
from bench.instruments.store_hint_replay import run
import socket
history.load_cells = socket.socket
raise SystemExit(run.main())
"""
    result = subprocess.run(
        [sys.executable, "-c", harness, "draw", "--store", str(store), "--cases", str(cases),
         "--out", str(tmp_path / "out")], env=isolated_cli_env(tmp_path), capture_output=True, text=True,
    )
    assert result.returncode
    assert "socket attempt blocked" in result.stderr
    assert not (tmp_path / "out").exists()


def test_unjudgeable_half_stays_out_of_all_bars():
    entries, data = scoring_input()
    for entry in entries[115:]:
        entry["boundary"] = None
        for arm in read.ARMS:
            data[entry["turn"]][arm].update(state="boundary", topics=[], ms=0)
    for turn in range(30, 115):
        for arm in read.ARMS:
            data[turn][arm]["topics"] = []
    report = read.render(entries, data)
    assert "| 2 | 15/100 | NOT READABLE |" in report
    assert "| 4 | 115/115;" in report
    assert "boundary: 100" in report


def test_timeouts_are_never_silent_or_fast_and_over_two_percent_is_unreadable():
    entries, data = scoring_input()
    for count in (4, 5):
        for turn in range(50, 50 + count):
            for arm in read.ARMS:
                data[turn][arm].update(state="unknown", ms=0)
        report = read.render(entries, data)
        assert f"20 spoke + {count} time limit / 200" in report
        assert f"| 4 | {215 - count}/215;" in report
        if count == 5:
            assert "time limit exceeds 2%" in report


def test_stored_note_words_and_identifiers_are_excluded(db):
    for _ in range(6):
        add(db, "<active_memory>quartz zirconid_7</active_memory> copper")
    _, topics = hits(db, "quartz zirconid_7 copper", boundary=Boundary(6, EPOCH + 2 * DAY), arm="strict")
    assert [t.expression for t in topics] == ['"copper"']


def test_stored_note_cleaning_keeps_real_phrase_and_word_pairs(db):
    for _ in range(5):
        add(db, "garden <active_memory>quartz</active_memory> bench")
    for _ in range(201):
        add(db, "copper")
        add(db, "quartz")
    for _ in range(5):
        add(db, "copper <active_memory>quartz</active_memory>")
    _, topics = hits(db, '"garden bench" copper quartz', boundary=Boundary(500, EPOCH + 2 * DAY), arm="strict")
    assert [(t.kind, t.count) for t in topics] == [("quoted", 5)]


def test_structured_history_matches_visible_text(db):
    from hermes_lcm.message_content import normalize_content_value

    raw = normalize_content_value([{"type": "text", "text": "quartz"}, {"type": "text", "text": "garden bench"}])
    for _ in range(5):
        add(db, raw)
    index(db)
    scope = StoreScope(db)
    boundary = Boundary(5, EPOCH + 2 * DAY)
    state, topics = count_topics('"quartz garden" "quartz type" text type quartz', boundary, db, scope=scope)
    assert state == "done"
    assert {topic.expression: topic.ids for topic in topics} == {
        '"quartz garden"': (5, 4, 3, 2, 1), '"quartz"': (5, 4, 3, 2, 1),
    }


@pytest.mark.parametrize("spelling", ["Dec-9", "v0.31.2rc1", "v2", "rc2", "3pm", "12th"])
def test_amendment_two_non_topics(spelling):
    assert terms(f'{spelling} "{spelling}" order_42', exclude_numbers=True) == [
        ("identifier", '"order_42"', "order_42"),
    ]


def test_unmatched_tool_result_is_not_a_message_even_with_a_name(db):
    add(db, "quartz")
    add(db, "quartz")
    add(db, "quartz", role="tool", call="lost", tool="fixture_tool")
    add(db, "quartz", role="tool")
    assert hits(db, "quartz") == ("done", ())


STUB = ("[Externalized tool output: tool=quartz; tool_call_id=c; chars=20000; bytes=20000; "
        'read it with lcm_expand(externalized_ref="a.json"); ref=a.json]')


def stubs():
    yield STUB
    yield "  " * 600 + STUB
    yield STUB.replace("tool_call_id=c", "tool_call_id=a call").replace("ref=a.json]", "ref=a b.json]")
    yield "[Externalized tool output: tool_call_id=quartz; chars=1; bytes=1; ref=a.json]"
    yield "[GC'd externalized tool output: tool_call_id=quartz; chars=1; ref=a.json]"
    yield "[GC'd externalized payload: kind=quartz; role=user; chars=1; ref=a.json]"
    yield f'[Externalized payload: kind=raw_payload; role=user; chars=1; bytes=1; preview="{"quartz " * 200}"; ref=a.json]'
    yield "[Externalized LCM ingest payload: kind=quartz; field=content; chars=1; bytes=1; ref=a.json]"
    yield ("[Externalized LCM ingest payload: assistant output quarantined; kind=quartz; reason=r; field=content; "
           "chars=1; bytes=1; ref=a.json]")
    from hermes_lcm.message_content import normalize_content_value

    yield normalize_content_value([{"type": "text", "text": STUB}])


def test_rows_with_only_a_stub_are_counted(tmp_path, store):
    with sqlite3.connect(store) as conn:
        conn.execute("UPDATE messages SET content=? WHERE store_id IN (2, 3)", (STUB,))
        conn.execute("INSERT INTO messages_fts(messages_fts) VALUES('rebuild')")
    cases = tmp_path / "cases.tsv"
    cases.write_text("6\t1\n")
    run.draw(store, cases, tmp_path / "out", SocketGuard())
    assert json.loads((tmp_path / "out" / "source.json").read_text())["stored_outside"] == 2
    entries, data = scoring_input()
    assert "Rows of the store that hold only a stub: 2" in read.render(entries, data, stored_outside=2)


def test_prose_after_the_first_stub_trailer_counts(db):
    row = add(db, f"{STUB} The quartz message continues; ref=other.json]")
    for _ in range(4):
        add(db, "quartz")
    state, (topic,) = hits(db, "quartz")
    assert state == "done"
    assert row in topic.ids


def test_stubs_surrounded_by_host_notes_are_still_excluded(db):
    from hermes_lcm.message_content import normalize_content_value

    note = "<active_memory>host note</active_memory>"
    plain = add(db, f"{note}\n{STUB}\n{note}")
    structured = add(db, normalize_content_value([{"type": "text", "text": f"{STUB}\n{note}"}]))
    real = add(db, f"{note}\n{STUB}\nMore quartz prose")
    scope = StoreScope(db)
    assert scope.tool_exclusions == {plain: "stored outside", structured: "stored outside"}
    assert scope.case_exclusion(db, real, EPOCH + DAY) is None


def test_case_exclusion_reason_order(db):
    session = "lcm-sidecar:fixture"
    tool = add(db, STUB, role="tool", tool="lcm_recall", session=session)
    outside = add(db, STUB, session=session)
    helper = add(db, "quartz", session=session)
    scope = StoreScope(db)
    assert [scope.case_exclusion(db, row, EPOCH + DAY) for row in (tool, outside, helper)] == [
        "LCM tool", "stored outside", "helper or side",
    ]


def test_head_copy_is_not_a_message(db, monkeypatch):
    rows = [add(db, "quartz") for _ in range(3)]
    monkeypatch.setattr("bench.instruments.store_hint_replay.hint.known_head_copy_ids", lambda _: {rows[0]})
    assert hits(db, "quartz") == ("done", ())


def test_stub_of_a_text_stored_outside_is_not_a_message(db):
    add(db, "quartz")
    add(db, "quartz")
    add(db, "", role="assistant", calls='[{"id": "c", "function": {"name": "fixture_tool"}}]')
    for stub in stubs():
        add(db, stub, role="tool", call="c", tool="fixture_tool")
    assert hits(db, "quartz") == ("done", ())
    db.execute("DROP TABLE messages_fts")
    add(db, f"quartz, quoted: {STUB}")
    assert hits(db, "quartz")[1][0].count == 3


def test_case_and_turn_stored_outside_are_listed_by_reason(tmp_path, store):
    with sqlite3.connect(store) as conn:
        conn.execute("UPDATE messages SET content=? WHERE store_id IN (1, 7)", (STUB,))
        conn.execute("INSERT INTO messages_fts(messages_fts) VALUES('rebuild')")
    cases = tmp_path / "cases.tsv"
    cases.write_text("6\t1\n7\t2\n")
    out = tmp_path / "out"
    run.draw(store, cases, out, SocketGuard())
    turns = json.loads((out / "turns.json").read_text())
    assert turns[0]["case_exclusion"] == "stored outside"
    assert 7 not in {item["turn"] for item in turns}
    assert json.loads((out / "source.json").read_text())["excluded"]["stored outside"] == 1


def test_index_with_missing_rows_stops_replay(tmp_path, store):
    cases = tmp_path / "cases.tsv"
    cases.write_text("6\t1\n")
    with sqlite3.connect(store) as conn:
        conn.execute("INSERT INTO messages_fts(messages_fts) VALUES('delete-all')")
    out = tmp_path / "out"
    run.draw(store, cases, out, SocketGuard())
    with pytest.raises(RehearsalError, match="word index is incomplete"):
        run.replay(store, out, SocketGuard())
    assert not (out / "DONE").exists()


def test_stale_index_with_equal_row_counts_is_not_readable(tmp_path, store):
    cases = tmp_path / "cases.tsv"
    cases.write_text("6\t1\n")
    with closing(sqlite3.connect(store)) as conn, conn:
        conn.execute("UPDATE messages SET content='replacement' WHERE store_id=1")
        for table in ("messages", "messages_fts_docsize"):
            assert conn.execute(f"SELECT count(*) FROM {table}").fetchone() == (500,)
        assert conn.execute("SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'replacement'").fetchone() is None
    out = tmp_path / "out"
    run.draw(store, cases, out, SocketGuard())
    before = sha256(store.read_bytes()).digest()
    result = subprocess.run(
        [sys.executable, "-m", "bench.instruments.store_hint_replay.run", "run", "--store", str(store), "--out", str(out)],
        env=isolated_cli_env(tmp_path), capture_output=True, text=True,
    )
    assert result.returncode == 1
    assert result.stdout == "NOT READABLE\n"
    assert result.stderr == "store hint replay failed: NOT READABLE (word index is incomplete or inconsistent)\n"
    assert sha256(store.read_bytes()).digest() == before
    assert not (out / "DONE").exists()


def test_old_store_draw_replaces_empty_turns(tmp_path, store):
    with sqlite3.connect(store) as conn:
        conn.execute("ALTER TABLE messages DROP COLUMN observed_at")
        conn.execute("UPDATE messages SET content='the' WHERE store_id BETWEEN 21 AND 110")
        conn.execute("INSERT INTO messages_fts(messages_fts) VALUES('rebuild')")
    cases = tmp_path / "cases.tsv"
    cases.write_text("6\t1\n")
    out = tmp_path / "out"
    run.draw(store, cases, out, SocketGuard())
    entries = json.loads((out / "turns.json").read_text())
    assert len(entries) == 201
    assert all(item["boundary"] is not None and not 21 <= item["turn"] <= 110 for item in entries)


def test_draw_counts_marked_successors_and_case_copies(tmp_path, store):
    with sqlite3.connect(store) as conn:
        conn.execute("UPDATE messages SET session_id='session-6' WHERE store_id=7")
        conn.execute("UPDATE messages SET content='[other] fixture' WHERE store_id=22")
        conn.execute("UPDATE messages SET content='[System Message] fixture' WHERE store_id=23")
        conn.execute("UPDATE messages SET content='fixturecase6' WHERE store_id=26")
    cases = tmp_path / "cases.tsv"
    cases.write_text("6\t1\n")
    marks = tmp_path / "prefixes.txt"
    marks.write_text("[other]\n[System Message]\n")
    out = tmp_path / "out"
    run.draw(store, cases, out, SocketGuard(), marks_path=marks)
    meta = json.loads((out / "source.json").read_text())
    assert meta["marks_sha256"] == sha256(marks.read_bytes()).hexdigest()
    assert meta["mark_counts"] == [1, 1]
    assert {key: meta["excluded"][key] for key in ("marked", "case successor", "case copy")} == {
        "marked": 2, "case successor": 1, "case copy": 1,
    }
    assert {7, 22, 23, 26}.isdisjoint(item["turn"] for item in json.loads((out / "turns.json").read_text()))


def test_unreachable_answers_leave_bar_one_but_young_answer_misses(tmp_path, store, monkeypatch):
    from bench.instruments.store_hint_replay import hint

    with sqlite3.connect(store) as conn:
        conn.execute("UPDATE messages SET role='tool',tool_name='lcm_grep' WHERE store_id=1")
        conn.execute("UPDATE messages SET session_id='lcm-sidecar:fixture' WHERE store_id=2")
        from hermes_lcm.store import ensure_message_copy_table

        ensure_message_copy_table(conn)
        conn.execute("UPDATE messages SET session_id='session-3', content=(SELECT content FROM messages WHERE store_id=3)"
                     " WHERE store_id=5")
        conn.execute("INSERT INTO lcm_message_copy VALUES (5, 'hash', 'key', 3, ?)", (EPOCH,))
        conn.execute("UPDATE messages SET timestamp=?, observed_at=NULL WHERE store_id=4", (EPOCH + 2 * DAY,))
        conn.execute("INSERT INTO messages_fts(messages_fts) VALUES('rebuild')")
    cases = tmp_path / "cases.tsv"
    cases.write_text("6\t1\n7\t2\n8\t5\n9\t4\n")
    out = tmp_path / "out"
    run.draw(store, cases, out, SocketGuard())
    monkeypatch.setattr(hint, "count_readings", partial(count_readings, time_limit=60))
    run.replay(store, out, SocketGuard())
    entries, data = read.public_rows(out)
    assert [item.get("case_exclusion") for item in entries[:4]] == ["LCM tool", "helper or side", "hidden copy", None]
    # Score the completed lookups independently of runner speed.
    for arms in data.values():
        for reading in arms.values():
            if reading["state"] != "unknown":
                reading["ms"] = 0
    report = read.render(entries, data)
    assert "| 1 | 0/1 | NOT READABLE |" in report
    assert "| 4 | 204/204;" in report


def test_empty_marks_cannot_pass_bar_three():
    entries, data = scoring_input()
    for turn in range(15, 35):
        for arm in read.ARMS:
            data[turn][arm]["topics"] = []
    assert "| 3 | 0/0 | NOT READABLE |" in read.render(entries, data, {})


def test_four_marks_are_insufficient_for_a_rule():
    entries, data = scoring_input()
    for turn in range(19, 35):
        data[turn]["strict"]["topics"] = []
    marks = {(turn, arm): "useful" for turn, arms in read.speaking_turns(entries, data).items() for arm in arms}
    assert "| 3 | 4/4 | NOT READABLE | 20/20 | PASS |" in read.render(entries, data, marks)


def test_private_view_mode_and_public_refusal(tmp_path, store):
    cases = tmp_path / "cases.tsv"
    cases.write_text("6\t1\n")
    out = tmp_path / "out"
    run.draw(store, cases, out, SocketGuard())
    run.replay(store, out, SocketGuard())
    run.view(out, SocketGuard())
    path = out / read.PRIVATE_VIEW
    lines = path.read_text().splitlines()
    assert "must not leave this machine" in lines[0]
    assert any("fixturecase6" in line and "strict" in line and "5" in line and "UTC" in line for line in lines)
    assert any("fixturecase6" in line and "wide" in line for line in lines)
    assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(RehearsalError, match="private view"):
        read.load_public(path, read.ROWS, lines=True)


def test_share_rounds_up_on_counting_path(db):
    for offset in range(6):
        add(db, "quartz", saved=EPOCH if offset < 4 else EPOCH + 4 * DAY)
    _, topics = hits(db, "quartz", boundary=Boundary(6, EPOCH + 6 * DAY), arm="strict")
    assert not topics


def test_numbers_excluded_on_counting_path(db):
    for _ in range(5):
        add(db, "2026-11-09")
    _, topics = hits(db, "2026-11-09", boundary=Boundary(5, EPOCH + 2 * DAY), arm="strict")
    assert not topics


def test_bar_four_at_exactly_ninety_five_percent():
    entries, data = scoring_input()
    for turn in range(10):
        data[turn]["strict"]["ms"] = 100
    report = read.render(entries[15:], data)
    assert "| 4 | 200/200; p95 99.000 ms | PASS |" in report
    for turn in range(15, 25):
        data[turn]["strict"]["ms"] = 100
    assert "| 4 | 190/200; p95 99.000 ms | PASS |" in read.render(entries[15:], data)


def test_half_filled_sheet_is_incomplete(tmp_path):
    sheet = tmp_path / "half.tsv"
    sheet.write_text(f"{read.SHEET_HEADER}\n7\tstrict\tuseful\n7\twide\t\n")
    assert read.load_marks(sheet, {7: ("strict", "wide")}) is None


def test_draw_rejects_case_head_copy(tmp_path, store, monkeypatch):
    cases = tmp_path / "cases.tsv"
    cases.write_text("6\t1\n")
    monkeypatch.setattr("bench.instruments.store_hint_replay.hint.known_head_copy_ids", lambda _: {6})
    with pytest.raises(RehearsalError, match="not a message of the person"):
        run.draw(store, cases, tmp_path / "out", SocketGuard())


def test_python_deadline_checks_before_matching_row_content(db, monkeypatch):
    for _ in range(5):
        add(db, "order_42")
    index(db)
    clock = [0.0]
    scope = StoreScope(db)
    callback_checks = []

    class QueryClock:
        def execute(self, sql, *args):
            cursor = db.execute(sql, *args)
            if "messages_fts MATCH" in sql:
                clock[0] = 1.0
            return cursor

        def set_progress_handler(self, fn, steps):
            callback_checks.append(steps)

    def verify_literal(*_):
        pytest.fail("matching row content was processed after the Python-side deadline")

    monkeypatch.setattr("bench.instruments.store_hint_replay.hint.time.monotonic", lambda: clock[0])
    monkeypatch.setattr("bench.instruments.store_hint_replay.hint.same_literal", verify_literal)
    assert count_topics("order_42", Boundary(5, EPOCH + 2 * DAY), QueryClock(), scope=scope) == ("unknown", ())
    assert callback_checks[-1] == 0


def test_note_exclusion_uses_rowid_lookup(db):
    for _ in range(5):
        add(db, "quartz <active_memory>copper</active_memory>")
    index(db)
    scope = StoreScope(db)
    scope.prepare_notes(db)
    queries = []
    db.set_trace_callback(lambda sql: queries.append(sql) if "messages_fts MATCH" in sql else None)
    try:
        _, (topic,) = count_topics("quartz", Boundary(5, EPOCH + 2 * DAY), db, scope=scope)
    finally:
        db.set_trace_callback(None)
    assert topic.ids == (5, 4, 3, 2, 1)
    query, = queries
    plan = [step[-1] for step in db.execute("EXPLAIN QUERY PLAN " + query)]
    assert any("ROWID SEARCH ON TABLE hint_cleaned_ids FOR IN-OPERATOR" in step for step in plan), plan


def test_marks_are_read_after_cleaning_prepend(tmp_path, store, monkeypatch):
    monkeypatch.setattr(read, "SAMPLE", 500)
    with closing(sqlite3.connect(store)) as conn, conn:
        for turn, content in (
            (6, "<active_memory>fixture note</active_memory> fixturecase6"),
            (22, "<active_memory>fixture note</active_memory> quartz"),
            (23, "<active_memory>fixture note</active_memory> [System Message] quartz"),
        ):
            conn.execute("UPDATE messages SET content=? WHERE store_id=?", (content, turn))
        conn.execute("INSERT INTO messages_fts(messages_fts) VALUES('rebuild')")
    cases = tmp_path / "cases.tsv"
    cases.write_text("6\t1\n")
    out = tmp_path / "out"
    run.draw(store, cases, out, SocketGuard())
    turns = {row["turn"] for row in read.load_public(out / "turns.json", read.INDEX)}
    assert {6, 22} <= turns
    assert 23 not in turns
    meta = read.load_public(out / "source.json", read.SOURCE)
    assert meta["mark_counts"][0] == meta["excluded"]["marked"] == 1


def test_imported_turns_leave_all_bars(tmp_path, store, monkeypatch):
    monkeypatch.setattr(read, "SAMPLE", 500)
    with closing(sqlite3.connect(store)) as conn, conn:
        conn.execute("DELETE FROM lcm_imported_messages")
        for turn in (6, 22):
            conn.execute("INSERT INTO lcm_imported_messages VALUES (?, ?)", (turn, EPOCH + 10 * DAY))
    cases = tmp_path / "cases.tsv"
    cases.write_text("6\t1\n7\t1\n")
    out = tmp_path / "out"
    run.draw(store, cases, out, SocketGuard())
    selected = read.load_public(out / "turns.json", read.INDEX)
    assert {6, 22}.isdisjoint(row["turn"] for row in selected)
    assert any(row["turn"] == 7 for row in selected)
    meta = read.load_public(out / "source.json", read.SOURCE)
    assert meta["excluded"]["imported turn"] == 2
    run.replay(store, out, SocketGuard())
    entries, data = read.public_rows(out)
    report = read.render(entries, data, excluded=meta["excluded"])
    assert "imported turn: 2" in report
    assert "| 1 | 1/1 | NOT READABLE | 1/1 | NOT READABLE |" in report
    bar_four = next(line for line in report.splitlines() if line.startswith("| 4 |"))
    assert bar_four.count(f"/{len(entries)};") == 2


def test_case_successor_is_next_person_in_same_session(tmp_path, store, monkeypatch):
    monkeypatch.setattr(read, "SAMPLE", 500)
    with closing(sqlite3.connect(store)) as conn, conn:
        conn.execute("UPDATE messages SET session_id='session-6', role='assistant' WHERE store_id IN (7, 18)")
        conn.execute("UPDATE messages SET session_id='session-6', role='user' WHERE store_id IN (22, 23)")
        conn.execute("UPDATE messages SET content='[System Message] quartz' WHERE store_id=22")
    cases = tmp_path / "cases.tsv"
    cases.write_text("6\t1\n")
    out = tmp_path / "out"
    run.draw(store, cases, out, SocketGuard())
    drawn = {row["turn"] for row in read.load_public(out / "turns.json", read.INDEX)}
    assert 8 in drawn
    assert 23 not in drawn


@pytest.mark.parametrize("spelling", [
    "December 9th", "Mon 9", "2026-12-09T10:00Z", "2026-12-09T10:00:00.123+07:00", "2026年11月9日",
])
def test_amendment_three_dates_leave_no_topic(spelling):
    assert terms(f'{spelling} "{spelling}" December order_42', exclude_numbers=True) == [
        ("identifier", '"order_42"', "order_42"), ("word", '"December"', ""),
    ]


@pytest.mark.parametrize("tool_exclusions", [True, False])
def test_scope_preparation_failure_has_fixed_reason(db, tool_exclusions):
    if tool_exclusions:
        add(db, "quartz", role="tool", tool="lcm_recall")
    else:
        add(db, "quartz <active_memory>copper</active_memory>")
    index(db)
    db.execute("PRAGMA query_only=ON")
    with pytest.raises(RehearsalError, match=r"^cannot prepare replay scope: connection forbids writes$"):
        count_topics("quartz", Boundary(1, EPOCH + 2 * DAY), db)


def test_interrupt_after_matches_discards_whole_turn(db, monkeypatch):
    from bench.instruments.store_hint_replay import hint

    for stamp in range(5):
        add(db, "quartz", saved=EPOCH + stamp)
        add(db, "copper", saved=EPOCH + stamp + 100)
    index(db)
    best_row_time = hint.best_row_time
    matched = []

    def interrupt(saved, observed):
        matched.append(saved)
        if saved == EPOCH + 100:
            error = sqlite3.OperationalError("interrupted")
            error.sqlite_errorcode = sqlite3.SQLITE_INTERRUPT
            raise error
        return best_row_time(saved, observed)

    monkeypatch.setattr(hint, "best_row_time", interrupt)
    readings = count_readings("quartz copper", Boundary(10, EPOCH + 2 * DAY), db, arms=read.JUDGED)
    assert len(matched) == 10  # One full topic, then four matches before the interrupt.
    assert {name: result[:2] for name, result in readings.items()} == dict.fromkeys(read.JUDGED, ("unknown", ()))


def test_next_reading_retries_interrupted_lookup_and_reuses_finished_one(db, monkeypatch):
    from bench.instruments.store_hint_replay import hint

    for offset in range(5):
        add(db, "quartz", saved=EPOCH + offset)
        add(db, "copper", saved=EPOCH + offset + 100)
    index(db)
    best_row_time = hint.best_row_time
    looked_up = []

    def interrupt_once(saved, observed):
        looked_up.append(saved)
        if saved == EPOCH + 102 and looked_up.count(saved) == 1:
            error = sqlite3.OperationalError("interrupted")
            error.sqlite_errorcode = sqlite3.SQLITE_INTERRUPT
            raise error
        return best_row_time(saved, observed)

    monkeypatch.setattr(hint, "best_row_time", interrupt_once)
    readings = count_readings("quartz copper", Boundary(10, EPOCH + 2 * DAY), db, arms=("strict", "original"))
    assert readings["strict"][:2] == ("unknown", ())
    state, topics, _ = readings["original"]
    assert state == "done"
    assert {topic.expression: topic.count for topic in topics} == {'"quartz"': 5, '"copper"': 5}
    assert looked_up.count(EPOCH) == 1
    assert looked_up.count(EPOCH + 102) == 2


def test_one_timeout_turn_misses_bar_two_at_the_silence_limit():
    entries, data = scoring_input()
    marks = {(turn, rule): "useful" for turn, rules in read.speaking_turns(entries, data).items() for rule in rules}
    assert "| 2 | 20/200 | PASS | 20/200 | PASS |" in read.render(entries, data, marks)
    data[50]["strict"].update(state="unknown", ms=0)
    assert "| 2 | 20 spoke + 1 time limit / 200 | MISSED | 20/200 | PASS |" in read.render(entries, data, marks)


def test_planted_fixture_match_on_tool_row_counts(tmp_path):
    store = tmp_path / "probe.sqlite3"
    build(store, 1500)
    with closing(sqlite3.connect(store)) as conn:
        # Turn 414 has five clustered sources, including row 387 (normally a tool result).
        role, tool, content = conn.execute(
            "SELECT role, tool_name, content FROM messages WHERE store_id=387",
        ).fetchone()
        assert "ordinaryfixture414" in content
        assert (role, tool) == ("assistant", None)
        saved, observed = conn.execute("SELECT timestamp, observed_at FROM messages WHERE store_id=414").fetchone()
        scope = StoreScope(conn)
        boundary = scope.boundary(conn, 414, saved, observed)
        state, (topic,) = count_topics("ordinaryfixture414", boundary, conn, scope=scope)
        assert state == "done"
        assert topic.ids == (389, 388, 387, 386, 385)


@pytest.mark.parametrize("position", ["start", "end"])
def test_build_host_notes_on_every_third_user(tmp_path, position):
    from bench.instruments.store_hint_replay.hint import clean

    baseline = tmp_path / "baseline.sqlite3"
    annotated = tmp_path / "annotated.sqlite3"
    build(baseline, 500)
    build(annotated, 500, host_notes=position)
    person_rows = 0
    query = "SELECT session_id, role, content FROM messages ORDER BY store_id"
    with closing(sqlite3.connect(baseline)) as plain, closing(sqlite3.connect(annotated)) as with_notes:
        for (session, role, text), (other_session, other_role, raw) in zip(
            plain.execute(query), with_notes.execute(query), strict=True,
        ):
            assert (session, role) == (other_session, other_role)
            person = role == "user" and session.startswith("session-")
            person_rows += person
            assert clean(raw) == text
            if person and person_rows % 3 == 0:
                if position == "start":
                    assert raw.startswith("<active_memory>")
                else:
                    assert raw.endswith("</active_memory>")
            else:
                assert raw == text
