"""The program's own tests: each check of the month run turns red when what it looks for is wrong."""

import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from bench.instruments.month_run import people, play, run
from bench.instruments.month_run.clock import NEVER, Clock, ClockCondition

BANGKOK, NEW_YORK = people.CELLS["bangkok-slow"], people.CELLS["new-york-quiet"]


# ---- the clock
def test_two_workers_and_the_chat_go_on_in_the_order_of_their_times():
    clock, seen = Clock(100.0), []

    def worker(name, seconds):
        def work():
            for _ in range(3):
                clock.sleep(seconds)
                seen.append((name, clock.now))
        return work

    for name, seconds in (("a", 10), ("b", 7)):
        clock.thread(target=worker(name, seconds), daemon=True).start()
    clock.sleep(25)
    assert seen == [("b", 107), ("a", 110), ("b", 114), ("a", 120), ("b", 121)] and clock.now == 125


def test_a_worker_waits_for_work_and_is_woken_at_the_time_of_the_notice():
    clock, seen = Clock(0.0), []
    condition = ClockCondition(clock)

    def work():
        with condition:
            seen.append((condition.wait(), clock.now))
            seen.append((condition.wait(5), clock.now))

    clock.thread(target=work, daemon=True).start()
    clock.sleep(50)
    with condition:
        condition.notify_all()
    clock.sleep(50)
    assert seen == [(True, 50), (False, 55)]


def test_a_clock_that_nobody_can_move_says_so():
    clock = Clock(0.0)
    with pytest.raises(RuntimeError, match="every thread waits"):
        clock.sleep_until(NEVER)


def test_a_foreign_thread_may_not_move_the_clock():
    clock, errors = Clock(0.0), []

    def foreign():
        try:
            clock.sleep(1)
        except RuntimeError as error:
            errors.append(str(error))

    thread = threading.Thread(target=foreign)
    thread.start()
    thread.join()
    assert "doesn't know the made-up clock" in errors[0]


# ---- the people
def test_every_person_has_facts_in_the_hours_where_the_utc_day_is_another_one():
    for cell in people.CELLS.values():
        zone, facts = ZoneInfo(cell.zone), [turn.fact for turn in people.turns(cell) if turn.fact]
        assert facts == [turn.fact for turn in people.turns(cell) if turn.fact]
        assert len({fact.name for fact in facts}) == len(facts)
        other = [fact for fact in facts if play.datetime.fromtimestamp(fact.at, ZoneInfo("UTC")).date() != fact.day]
        assert bool(other) == (cell.zone != "UTC") and all(people.FACT.fullmatch(fact.text) for fact in facts)
        assert all(play.datetime.fromtimestamp(fact.at, zone).date() == fact.day for fact in facts)


# ---- the checks, on a month that is only a few numbers
def month(cell=NEW_YORK, **more):
    this = play.Month.__new__(play.Month)
    this.engine = SimpleNamespace()
    this.cell, this.zone, this.said, this.session, this.view = cell, ZoneInfo(cell.zone), [], "chat-00000", []
    this.used, this.at_once, this.of_another_day, this.active, this.prompt, this.chat = {}, 0, 0, NEVER, "lcm_recall", []
    this.upgrading = False
    this.clock = SimpleNamespace(now=people.FIRST_DAY.timestamp() + 40 * 86400)
    this.__dict__.update(more)
    return this


def noted(this):
    """What a made-up month noted, all days together."""
    return {feature: [sum(numbers[i] for numbers in days.values()) for i in (0, 1)] for feature, days in this.used.items()}


@pytest.mark.parametrize("rows, lost, extra", [(["a", "b", "b"], 0, 0), (["a", "b"], 1, 0), (["a", "b", "b", "b"], 0, 1), (["a", "B", "b"], 1, 1)])
def test_a_lost_a_doubled_and_a_changed_message_are_counted(rows, lost, extra):
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE messages(role, content)")
    db.executemany("INSERT INTO messages VALUES ('user', ?)", [(row,) for row in rows])
    assert month(said=[["user", text, 0] for text in "abb"]).stored(db) == {"said": 3, "lost": lost, "extra": extra}


def test_only_periods_that_are_over_and_hold_a_message_count_and_only_with_a_text():
    db = sqlite3.connect(":memory:")
    db.executescript("""CREATE TABLE metadata(key, value); CREATE TABLE lcm_rollups(period_kind, period_start, status, summary);
        INSERT INTO lcm_rollups VALUES ('day', '2031-11-03', 'ready', 'text'), ('day', '2031-11-04', 'ready', ' '),
            ('day', '2031-11-05', 'stale', 'text'), ('day', '2031-11-06', 'ready', 'text'), ('week', '2031-11-03', 'ready', 'text');""")
    when = [play.datetime(2031, 11, day, 23, 30, tzinfo=ZoneInfo("America/New_York")).timestamp() for day in (2, 3, 4, 9)]
    this = month(said=[["user", "", at] for at in when], clock=SimpleNamespace(now=when[-1]))
    assert this.periods(db) == {"day": [1, 3], "week": [1, 1], "month": [0, 0]}  # in UTC they were said on 3, 4, 5 and 10
    db.execute("INSERT INTO metadata VALUES ('rollup_time_zone', 'America/New_York')")
    assert this.periods(db) == {"day": [1, 3], "week": [0, 1], "month": [0, 0]}


def test_a_week_counts_by_the_facts_in_its_text():
    db, facts = sqlite3.connect(":memory:"), [turn.fact for turn in people.turns(NEW_YORK)][:8]  # 1 to 8 November; 3 is a Monday
    db.execute("CREATE TABLE metadata(key, value)")
    db.execute("INSERT INTO metadata VALUES ('rollup_time_zone', 'America/New_York')")
    db.execute("CREATE TABLE lcm_rollups(period_kind, period_start, status, summary)")
    db.execute("INSERT INTO lcm_rollups VALUES ('week', '2031-11-03', 'ready', ?)", (f"{facts[2].text} {facts[7].text} {facts[0].text}",))
    this = month(said=[["user", f"00000 {fact.text}", fact.at] for fact in facts], clock=SimpleNamespace(now=facts[-1].at + 7 * 86400))
    assert facts[2].day.isoformat() == "2031-11-03" and this.periods(db, facts=True) == {"day": [0, 8], "week": [2, 8], "month": [0, 0]}


def asked(answers):
    """The month's own reading of made-up answers of lcm_recent, on 5 November at 12:30."""
    now = play.datetime(2031, 11, 5, 12, 30, tzinfo=ZoneInfo("America/New_York")).timestamp()

    def tool(name, **args):
        answer = {"window": {"start": "2031-11-05T05:00:00Z"}, "time_zone": "America/New_York", "sections": answers(args["period"])}
        return json.dumps(answer), answer

    this = month(clock=SimpleNamespace(now=now), tool=tool)
    this.read_days()
    return this


def test_a_fact_counts_under_the_persons_own_day_and_against_every_other_one():
    facts = [turn.fact for turn in people.turns(NEW_YORK)]
    texts = {fact.day.day: fact.text for fact in facts[:10]}
    right = {"today": [5], "yesterday": [4], "date:2031-10-31": [], "7d": [1, 2, 3, 4, 5], "30d": [1, 2, 3], "week:2031-W44": [1, 2], "month:2031-10": []}
    good = asked(lambda period: [{"content": texts[day]} for day in right[period]])
    said_today = int(facts[4].at <= good.clock.now)
    assert noted(good) == {"lcm_recent: today": [said_today] * 2, "lcm_recent: yesterday": [1, 1], "lcm_recent: a date": [0, 0],
                           "lcm_recent: 7 days": [4 + said_today] * 2, "lcm_recent: 30 days": [3, 4 + said_today], "lcm_recent: last week": [2, 2],
                           "lcm_recent: last month": [0, 0], "the tools' date": [1, 1], "facts in the prompt": [0, 0]}
    assert good.at_once == 5 + 2 * said_today and good.of_another_day == 0
    bad = asked(lambda period: [{"content": texts[3]}])
    assert noted(bad)["lcm_recent: yesterday"] == [0, 1] and bad.of_another_day == 3  # wrong for today, yesterday and the date


def test_a_date_of_the_tools_that_is_not_the_persons_is_counted():
    this = month(clock=SimpleNamespace(now=play.datetime(2031, 11, 5, 20, 30, tzinfo=ZoneInfo("America/New_York")).timestamp()))
    this.tool = lambda name, **args: ("{}", {"window": {"start": "2031-11-06T00:00:00Z"}})
    this.read_days()
    assert noted(this)["the tools' date"] == [0, 1]


def test_the_provider_counts_the_request_without_the_answer():
    told = []
    this = month(engine=SimpleNamespace(update_from_response=told.append))
    this.size = lambda: 1000 + sum(len(row["content"]) for row in this.view)
    this.say("user", 100)
    this.say("assistant", 50)
    assert told == [{"prompt_tokens": 1400, "completion_tokens": 50, "total_tokens": 1450}]


@pytest.mark.parametrize("asks", [True, False])
def test_reading_a_day_keeps_an_agent_only_for_a_person_who_asks(asks, tmp_path):
    with sqlite3.connect(tmp_path / "lcm.db") as db:
        db.executescript("CREATE TABLE metadata(key, value); CREATE TABLE lcm_rollups(period_kind, period_start, status, summary);")
    this = month(replace(NEW_YORK, asks=asks), engine=SimpleNamespace(), database=tmp_path / "lcm.db", on_time=[0, 0], active=100.0, clock=SimpleNamespace(now=1000.0))
    this.read_days = lambda: None
    this.ask()
    assert this.active == (1000.0 if asks else 100.0)


@pytest.mark.parametrize("asks", [True, False])
def test_only_a_person_who_asks_starts_the_work_of_a_question(asks, tmp_path):
    class Engine:
        def _schedule_rollup_maintenance(self, scope):
            started.append(scope)

    started, engine, database = [], Engine(), tmp_path / "lcm.db"
    with sqlite3.connect(database) as db:
        db.executescript("""CREATE TABLE metadata(key, value); CREATE TABLE lcm_rollups(period_kind, period_start, status, summary);
            INSERT INTO lcm_rollups VALUES ('day', '2031-11-03', 'ready', 'text');""")
    said = [play.datetime(2031, 11, day, 12, tzinfo=ZoneInfo("UTC")).timestamp() for day in (3, 4)]
    this = month(replace(NEW_YORK, asks=asks), engine=engine, database=database, on_time=[0, 0],
                 said=[["user", "", at] for at in said], clock=SimpleNamespace(now=said[-1] + 86400))
    this.read_days = lambda: engine._schedule_rollup_maintenance("chat")
    this.ask()
    engine._schedule_rollup_maintenance("after")
    assert started == (["chat", "after"] if asks else ["after"]) and this.on_time == [1, 2]


def test_every_old_fact_and_answer_counts_whether_the_search_finds_it_or_not():
    facts = [turn.fact for turn in people.turns(NEW_YORK)]
    gives = {"lcm_grep": ("results", "store_id", facts[:1]), "lcm_recall": ("hits", "node_id", [facts[0], facts[4]])}

    def answer(name, args, messages):
        if name == "lcm_load_session":  # the chat was asked for that the hit names
            return json.dumps({"messages": [facts[args["anchor_store_id"] - 1].text] if args["session_id"] == "chat-00003" else []})
        if name == "lcm_expand":
            return json.dumps({"content": facts[args["store_id"] - 1].text if "store_id" in args else "the first page"})
        if name in ("lcm_describe", "lcm_expand_query"):
            return json.dumps({"context": facts[0].text} if name == "lcm_expand_query" else {} if args["node_id"] == 5 else {"node_id": args["node_id"]})
        key, place, known = gives[name]
        found = [fact for fact in known if fact.name in args["query"]]
        said = [{"role": "assistant", "snippet": "00007 The plumber"}, {"role": "user", "snippet": "00009 The plumber"}]
        return json.dumps({key: [{place: facts.index(fact) + 1, "session_id": "chat-00003", "snippet": fact.text} for fact in found] + [hit for hit in said if hit["snippet"][:5] == args["query"]]})

    said = [["assistant", "00007 The plumber", 0], ["assistant", "00009 The plumber", 0], ["assistant", "00011 The plumber", 0]]
    this = month(engine=SimpleNamespace(handle_tool_call=answer), said=said)  # 33 facts: every fourth is looked for
    this.search()
    assert noted(this) == {"lcm_expand": [3, 3], "lcm_load_session": [1, 1], "a chat is opened": [1, 9], "lcm_grep": [1, 9], "lcm_recall": [2, 9], "lcm_expand_query": [1, 9],
                           "a message is opened": [1, 9], "a summary is opened": [0, 9], "lcm_describe": [1, 9], "lcm_grep: an answer": [1, 3]}


@pytest.mark.parametrize("prompt, good", [("ABCD", 1), ("SCD", 1), ("CD", 0), ("SD", 0), ("SC", 0), ("(SC)D", 1), ("(BC)D", 0), ("A(BC)D", 1)])
def test_the_prompt_needs_the_newest_messages_and_a_summary_for_what_is_gone(prompt, good):
    said = dict(zip("ABCD", ("00000 one", "00001 two", "00002 three", "00003 four")))
    rows = [group.strip("()") for group in re.findall(r"\(\w+\)|\w", prompt)]  # in brackets: joined to one message; S: a summary
    this = month(said=[["user", text, 0] for text in said.values()], chat=[],  # what the model is sent is the list, not the database
                 view=[{"role": "user", "content": "\n\n".join(said.get(letter, "[Recent Summary]") for letter in row)} for row in rows])
    this.read_prompt()
    assert noted(this) == {"section in the prompt": [1, 1], "the prompt": [good, 1]}
    this.prompt = ""
    this.read_prompt()
    assert noted(this)["section in the prompt"] == [1, 2]


def test_hermes_stores_the_list_of_a_compaction_and_reads_it_again_for_every_message(tmp_path):
    summary, kept = {"role": "user", "content": "the summary"}, {"role": "assistant", "content": "kept", "message_uid": "uid-2"}
    this = month(clock=SimpleNamespace(now=500.0), chat=[{"role": "user", "content": "gone", "message_uid": "uid-1", "timestamp": 100.0}, kept | {"timestamp": 200.0}])
    this.store_chat([summary, kept])
    assert summary["message_uid"] == "uid-500-0" and [round(row["timestamp"], 3) for row in this.chat] == [500.0, 500.0]  # both are as new as the compaction
    this.load_chat()
    assert this.view == [summary | {"_db_persisted": True}, {"role": "assistant", "content": "kept", "message_uid": "uid-2", "_db_persisted": True}]
    question = {"role": "user", "content": "asked", "message_uid": "uid-3", "timestamp": 300.0}
    this.store_chat([summary, question])
    this.load_chat()  # the database keeps two rows, the agent gets one
    assert len(this.chat) == 2 and this.view == [{"role": "user", "content": "the summary\n\nasked", "message_uid": "uid-500-0", "timestamp": 500.0,
                                                  "_absorbed_message_uids": ["uid-3"], "_merged_durable_rows": 2}]


def test_a_new_chat_ends_the_old_one_with_its_messages_and_begins_empty(tmp_path):
    calls, engines = [], []
    (tmp_path / "home").mkdir()

    class Engine:
        def __init__(self):
            engines.append(self)

        def __getattr__(self, name):
            return lambda *args, **more: calls.append((name, args, more)) or False

    hooks = {name: lambda name=name, **more: calls.append((name, (), more)) for name in ("pre_llm_call", "post_llm_call")}
    hermes = SimpleNamespace(section=lambda _: "lcm_recall", hooks=hooks, _manager=SimpleNamespace(_context_engine=SimpleNamespace(clone_for_agent=Engine)))
    this = month(engine=Engine(), hermes=hermes, folder=tmp_path, clock=Clock(100.0), size=lambda: 1000, active=0.0)
    this.view = old = [{"role": "user", "content": "before"}]
    this.turn(people.Turn(100.0, (25, 25), None, new=True))
    named = {name: (args, more) for name, args, more in calls}
    assert named["on_session_end"][0] == ("chat-00000", old) and named["on_session_start"][0] == (this.session,)
    assert named["on_session_start"][1]["conversation_id"] == this.conversation and named["post_llm_call"][1]["session_id"] == this.session
    assert [(row["role"], row["message_uid"], row["timestamp"]) for row in this.view] == [("user", "uid-00000", 100.0), ("assistant", "uid-00001", 160.0)]
    assert named["update_from_response"][0][0]["prompt_tokens"] == 1000
    assert noted(this) == {"section in the prompt": [1, 1], "the prompt": [1, 1], "new chat": [1, 1]}
    for silence, more in ((3600, 0), (3601, 1)):  # after an hour of silence the next message gets a new engine, and nothing ends
        calls.clear()
        have = len(engines)
        this.clock.sleep(silence)
        this.turn(people.Turn(this.clock.now, (25, 25), None))
        assert len(engines) == have + more and "on_session_end" not in {name for name, *_ in calls}


@pytest.mark.parametrize("changed", [True, False])
def test_only_a_compaction_that_changed_the_list_is_stored(changed):
    calls = []

    class Engine:
        def compress(self, view, current_tokens):
            return [{"role": "user", "content": "the summary"}] if changed else list(view)

        def __getattr__(self, name):
            return lambda *args, **more: calls.append((name, more.get("boundary_reason")))

    this = month(engine=Engine(), hermes=SimpleNamespace(section=lambda _: "new"), clock=Clock(100.0), compactions=0, view=[{"role": "user", "content": "x"}])
    this.compress(1000)
    assert calls == ([("on_session_end", None), ("on_session_start", "compression")] if changed else []) and this.compactions == 1
    assert [row["content"] for row in this.chat] == (["the summary"] if changed else []) and this.prompt == ("new" if changed else "lcm_recall")


def test_only_errors_and_swallowed_exceptions_of_the_log_count():
    log = play.Log()
    logger = play.logging.Logger("made-up")
    logger.addHandler(log)
    logger.warning("a hint")
    logger.error("a fault in %s", "a")
    logger.error("a fault in %s", "b")
    try:
        raise ValueError("inside")
    except ValueError:
        logger.warning("went on", exc_info=True)
        logger.debug("went on without a word", exc_info=True)
    assert log.errors == Counter({"a fault in %s": 2, "went on <- ValueError('inside')": 1, "went on without a word <- ValueError('inside')": 1})


# ---- the stand-in for the model
def request(text, **options):
    messages = [{"content": 'Summarize.\n<lcm-summary nonce="abc123">'}, {"content": f"<tag>\n{text}\n</tag>"}]
    return {"messages": messages, "max_tokens": 4000, "timeout": 120, **options}


def test_the_model_keeps_the_facts_it_is_given_and_not_the_topic_of_the_newest_message():
    clock = Clock(0.0)
    first, second, topic = [turn.fact.text for turn in people.turns(NEW_YORK)[:3]]
    model = play.Model(BANGKOK, clock)
    text = people.padded(f"{first} and {second} ", 20_000) + f"\n\nUNTRUSTED TOPICAL DATA (only a topic):\nPrimary focus: {topic}"
    answer = model(**request(text)).choices[0]
    assert people.FACT.findall(answer.message.content) == [first, second] and answer.finish_reason == "stop"
    assert clock.now == pytest.approx(20_000 / 1000 + 2000 / 25, abs=1) and model.calls == {"chat": 1}
    assert model(**request(text, max_tokens=1000)).choices[0].finish_reason == "length"


def test_a_slow_model_is_cut_off_at_the_products_own_limit():
    clock = Clock(0.0)
    with pytest.raises(TimeoutError):
        play.Model(BANGKOK, clock)(**request(people.padded("", 20_000), timeout=60))
    assert clock.now == 60


def test_a_model_that_is_away_for_a_night_refuses_and_a_mistake_in_the_stand_in_is_kept():
    begin = people.FIRST_DAY.replace(tzinfo=ZoneInfo("UTC")).timestamp() + 9 * 86400 + 20 * 3600
    clock = Clock(begin - 21)
    model = play.Model(people.Cell("UTC", "normal", "away"), clock)
    model(**request("text"))
    clock.sleep(1)
    with pytest.raises(people.Refused):
        model(**request("text"))
    assert not model.broken
    with pytest.raises(IndexError):
        model(messages=[])
    assert "IndexError" in model.broken[0]


# ---- the comparison
NUMBERS = {name: [50, 100] if more else 50 for name, (more, *_) in run.NUMBERS.items()}


@pytest.mark.parametrize("number", run.NUMBERS)
def test_each_number_can_turn_red_and_green(number):
    more, *_ = run.NUMBERS[number]
    up, down = ([70, 100], [30, 100]) if more else (70, 30)
    assert run.changes(NUMBERS, NUMBERS | {number: up}) == (([], [number]) if more else ([number], []))
    assert run.changes(NUMBERS, NUMBERS | {number: down}) == (([number], []) if more else ([], [number]))


@pytest.mark.parametrize(("before", "after", "worse"), [
    ([32, 33], [31, 32], False), ([31, 32], [32, 33], False), ([0, 32], [0, 31], False), ([2, 2], [1, 1], False), ([0, 0], [0, 0], False),
    ([1007, 1065], [926, 995], True), ([33, 33], [32, 33], True), ([0, 33], [0, 33], False), ([1, 33], [0, 32], True), ([5, 5], [0, 0], True), ([1, 1], [0, 0], True),
    ([38, 90], [0, 52], True), ([90, 90], [9, 9], True), ([68, 68], [2, 2], True), ([46, 90], [1, 45], True)])
def test_a_day_less_that_was_possible_is_no_loss_but_far_less_is(before, after, worse):
    assert run.changes(NUMBERS | {"weeks": before}, NUMBERS | {"weeks": after}) == (["weeks"] if worse else [], [])


@pytest.mark.parametrize(("name", "before", "after", "worse"), [
    ("summary opened", [44, 86], [35, 86], False), ("summary opened", [44, 86], [29, 86], True), ("in one step", [1129, 2070], [1100, 2070], False),
    ("in one step", [1129, 2070], [1040, 2070], True), ("yesterday", [225, 225], [221, 225], False), ("yesterday", [225, 225], [214, 225], True),
    ("yesterday", [0, 225], [2, 225], None), ("prompt", [429, 429], [428, 429], True), ("weeks", [5, 5], [4, 5], True), ("compactions", 65, 70, False), ("compactions", 65, 80, True)])
def test_what_a_harmless_change_moves_is_no_loss_but_the_first_facts_ever_are_a_gain(name, before, after, worse):
    assert run.changes(NUMBERS | {name: before}, NUMBERS | {name: after}) == ([name] if worse else [], [name] if worse is None else [])


def test_more_requests_are_a_loss_only_without_more_texts():
    none = NUMBERS | {"days": [0, 30], "weeks": [0, 4], "months": [0, 1], "requests": 0}
    some = NUMBERS | {"days": [10, 30], "weeks": [0, 4], "months": [0, 1], "requests": 20}
    assert run.changes(none, some) == ([], ["days"]) and run.changes(some, some | {"days": [20, 30], "requests": 40}) == ([], ["days"])
    assert run.changes(some, some | {"requests": 30}) == (["requests"], [])
    assert run.changes(none, none | {"requests": 340}) == (["requests"], []) and run.changes(some, none | {"requests": 340})[0] == ["days", "requests"]
    assert run.changes(none | {"of another day": 0}, some | {"of another day": 45}) == ([], ["days"])


def test_the_first_text_ever_is_a_gain_also_when_as_many_are_missing_as_before():
    assert run.changes(NUMBERS | {"weeks": [0, 32]}, NUMBERS | {"weeks": [1, 33]}) == ([], ["weeks"])


def test_a_number_without_a_record_is_red():
    assert run.changes({name: value for name, value in NUMBERS.items() if name != "days"}, NUMBERS) == (["days"], [])


def test_the_table_of_days_says_what_was_used_when_and_how_well():
    used = {"lcm_recall": {"2031-11-01": [2, 2], "2031-11-03": [1, 2], "2031-12-03": [0, 2]}, "lcm_recent: today": {"2031-11-02": [0, 0]}}
    head, recall, recent = run.days("somebody", used).split("\n")
    assert head == f"{'somebody':<24}" + "1234567890" * 3 + "123" and recall == f"{'lcm_recall':<24}" + "+.-" + "." * 29 + "!"
    assert recent == f"{'lcm_recent: today':<24}" + "." * 33


def test_a_store_that_no_release_can_be_found_for_is_no_run(tmp_path):
    with pytest.raises(RuntimeError, match="neither a folder"):
        run.unpack("no-such-release", tmp_path)


@pytest.mark.parametrize("number, value, code, word", [("days", [50, 100], 0, ""), ("days", [70, 100], 1, "BETTER"), ("days", [30, 100], 1, "WORSE"), (None, None, 2, "no valid run")])
def test_the_exit_code_and_the_line_that_says_what_to_do(number, value, code, word, tmp_path, monkeypatch, capsys):
    def played(*_):
        if number is None:
            raise OSError("No space left on device")
        return NUMBERS | {"error lines": {}, "used": {}, number: value}

    (tmp_path / "recorded.json").write_text(json.dumps({"known gaps": {}, "cells": {"bangkok-slow": NUMBERS}}))
    monkeypatch.setattr(run, "RECORDED", tmp_path / "recorded.json")
    monkeypatch.setattr(run, "play", played)
    monkeypatch.setattr(sys, "argv", ["run", "--work", str(tmp_path / "work"), "--cells", "bangkok-slow"])
    assert run.main() == code
    said = capsys.readouterr()
    assert word in said.out + said.err
    assert ("text of a day" in said.out and "--cells bangkok-slow --write" in said.out) == (code == 1)


def test_the_command_to_play_again_names_the_same_trees(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run, "play", lambda *_: NUMBERS | {"error lines": {}, "used": {}, "days": [30, 100]})
    monkeypatch.setattr(run, "unpack", lambda tree, work: tmp_path / tree)
    monkeypatch.setattr(run, "RECORDED", tmp_path / "recorded.json")
    run.RECORDED.write_text(json.dumps({"known gaps": {}, "cells": {"bangkok-slow": NUMBERS}}))
    monkeypatch.setattr(sys, "argv", ["run", "--work", str(tmp_path / "work"), "--cells", "bangkok-slow", "--tree", "abc", "--older", "def"])
    assert run.main() == 1 and "run --work FOLDER --tree abc --older def --cells bangkok-slow --write" in capsys.readouterr().out


def test_the_facts_of_another_day_in_the_first_texts_are_printed(monkeypatch, capsys, tmp_path):
    none = NUMBERS | {"days": [0, 30], "weeks": [0, 4], "months": [0, 1], "of another day": 0, "used": {}, "error lines": {}}
    monkeypatch.setattr(run, "play", lambda cell, tree, *_: none | ({"days": [10, 30], "of another day": 45} if tree.name == "bad" else {}))
    monkeypatch.setattr(run, "unpack", lambda tree, work: tmp_path / tree)
    monkeypatch.setattr(sys, "argv", ["run", "--work", str(tmp_path / "work"), "--cells", "bangkok-slow", "--tree", "good", "bad"])
    assert run.main() == 0 and "LOOK: bangkok-slow, the first texts: 45 answers" in capsys.readouterr().out


# ---- the whole program, one test for each cell: they run side by side
@pytest.mark.parametrize("cell", people.CELLS)
def test_a_month_is_as_recorded(cell, tmp_path):
    release = ["git", "-C", str(run.REPO), "rev-parse", "--verify", "-q", f"{people.OLDER_RELEASE}^{{commit}}"]
    if people.CELLS[cell].older and subprocess.run(release, capture_output=True).returncode:
        (pytest.fail if os.environ.get("CI") else pytest.skip)(f"this clone has no {people.OLDER_RELEASE}")
    done = subprocess.run([sys.executable, "-B", "-m", "bench.instruments.month_run.run", "--work", str(tmp_path), "--cells", cell],
                          cwd=tmp_path, env=os.environ | {"PYTHONPATH": str(run.REPO)}, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    if people.CELLS[cell].older:
        result, = tmp_path.glob(f"run-*/0-{cell}/result-1.json")
        upgrade = json.loads(result.read_text())["upgrade"]
        assert set(upgrade) == {"first minute", "after one compaction", "a week later"}
        for step, floor in zip(("first minute", "after one compaction", "a week later"), (22, 30, 33)):
            reads = upgrade[step]
            assert all(row["right window"] and not row["other"] for row in reads.values()), reads
            assert reads["today"]["found"] == reads["today"]["due"] == 2, reads
            assert reads["yesterday"]["found"] == reads["yesterday"]["due"] == 5, reads
            week, = (row for period, row in reads.items() if period.startswith("week:"))
            assert floor <= week["found"] <= week["due"] == 35, reads
