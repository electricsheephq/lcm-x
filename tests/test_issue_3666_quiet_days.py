"""#3666: a day built the first-level way holds only its own messages of a summary that crosses midnight."""

import json
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from hermes_lcm import engine as lcm_engine, escalation, rollup_builder, rollup_store
from hermes_lcm.command import _rollups_rebuild_text
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.escalation import SummaryCircuitBreaker, SummarySpendGuard
from hermes_lcm.externalize import maybe_externalize_payload, maybe_externalize_tool_output
from hermes_lcm.rollup_builder import build_day, build_week, run_rollup_maintenance
from hermes_lcm.rollup_periods import RollupCalendar
from hermes_lcm.rollup_store import RollupStore
from hermes_lcm.store import MessageStore
from hermes_lcm.summary_prefix import COVER_NOTE_PREFIX, _summary_part_text
from hermes_lcm.tokens import count_tokens

SCOPE = "generated-scope"
MONDAY, TUESDAY, WEDNESDAY = (date(2026, 11, day) for day in (2, 3, 4))
SPAN = "A summary of several days."
ALONE_KEY = "first:0a890bcebd2d7e3d038d332f447f2adbfcb2d7cdfdfde833bb7578f1c0e7aadb"
MONDAY_KEY = "first:86b7b230edda1cd9f599579c966a0d9a56c13a59c40f655c544f986aaba2e886"


class World:
    """One store whose stand-in model keeps every request."""

    def __init__(self, path, monkeypatch):
        world = self
        self.now = datetime(2026, 12, 3, 12, tzinfo=timezone.utc)

        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return world.now.astimezone(tz)

        monkeypatch.setattr(rollup_builder, "datetime", Clock)
        monkeypatch.setattr(rollup_store, "datetime", Clock)
        monkeypatch.setattr(rollup_builder, "summarize_with_escalation", self.model)
        self.path, self.requests, self.answer = path, [], None
        self.messages, self.dag, self.store = MessageStore(path), SummaryDAG(path), RollupStore(path)
        self.config = LCMConfig(database_path=str(path), summary_prompt_version=1, rollup_from_first_level=True)
        self.config.l3_truncate_tokens = 1  # Tiny days are asked too; ``real_model`` sets the default again.

    def model(self, text, **kwargs):
        self.requests.append(text)
        return self.answer(text, kwargs) if self.answer else ("Dated account.", 1)

    def message(self, when, content, role="user", **columns):
        row = dict(session_id=SCOPE, role=role, content=content, timestamp=when.timestamp(), **columns)
        with self.dag.connection as conn:
            return conn.execute(
                f"INSERT INTO messages({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", tuple(row.values()),
            ).lastrowid

    def leaf(self, ids, text=SPAN):
        low, high = self.dag.connection.execute(
            "SELECT MIN(timestamp), MAX(timestamp) FROM messages WHERE store_id IN (SELECT value FROM json_each(?))",
            (json.dumps(ids),)).fetchone()
        return self.dag.add_node(SummaryNode(
            session_id=SCOPE, summary=text, source_ids=ids, source_type="messages", depth=0, token_count=12,
            source_token_count=24, created_at=high, earliest_at=low, latest_at=high))

    def quiet(self):
        """One summary over three days, a message or two each."""
        return self.leaf([
            self.message(at(MONDAY, 9), "The boiler was ordered."),
            self.message(at(MONDAY, 23), "It costs 900 crowns.", "assistant"),
            self.message(at(TUESDAY, 8), "The plumber cancelled."),
            self.message(at(WEDNESDAY, 7), "The boiler arrived."),
        ])

    def long_days(self, middle="The plumber cancelled."):
        """One summary over three days; the first and the last are far too long to be stored as they are."""
        words = " ".join(f"word{n}" for n in range(1500))
        return self.leaf([self.message(at(MONDAY, 9), f"The boiler was ordered. {words}"),
                          self.message(at(TUESDAY, 8), middle),
                          self.message(at(WEDNESDAY, 7), f"The boiler arrived. {words}")])

    def real_model(self, monkeypatch, provider):
        """The product's own summariser and circuit; ``provider`` answers a prompt with a text or raises."""
        self.config.l3_truncate_tokens = LCMConfig().l3_truncate_tokens
        self.config.summary_model, self.prompts, self.times, self.breaker = "stub", [], [], SummaryCircuitBreaker()
        offset, monotonic = [0.0], time.monotonic

        def call(prompt, *args, **kwargs):
            self.prompts.append(prompt)
            self.times.append(self.now)
            try:
                return provider(prompt)
            except Exception as exc:
                escalation._summary_call.error = exc
                return None

        def later(hours):
            offset[0] += hours * 3600
            self.now += timedelta(hours=hours)

        monkeypatch.setattr(time, "monotonic", lambda: monotonic() + offset[0])
        monkeypatch.setattr(escalation, "_call_llm_for_summary", call)
        monkeypatch.setattr(rollup_builder, "summarize_with_escalation", escalation.summarize_with_escalation)
        self.model, self.later = escalation.summarize_with_escalation, later

    def host_model(self, monkeypatch, answer):
        """As ``real_model``, but at Hermes' own call, so the product checks each reply.

        ``answer`` is one kind for both levels, a pair, or a function of the level, the prompt and the model.
        """
        call = escalation._call_llm_for_summary
        self.real_model(monkeypatch, None)
        monkeypatch.setattr(escalation, "_call_llm_for_summary", call)
        self.levels, self.reserved, self.answer_as = [], [], answer

        def call_llm(messages, model="", max_tokens=0, **_):
            level, prompt, kind = 2 if "Compress" in messages[0]["content"] else 1, messages[1]["content"], self.answer_as
            prompt = re.sub("(lcm-untrusted-transcript-)[0-9a-f]+", r"\1", prompt)  # A new one for each request.
            self.levels.append(level)
            self.reserved.append(max_tokens)
            self.prompts.append(prompt)
            if not isinstance(kind, str):
                kind = kind(level, prompt, model) if callable(kind) else kind[level - 1]
            return host_answer(kind, messages)

        host = ModuleType("agent.auxiliary_client")
        host.call_llm = call_llm
        monkeypatch.setitem(sys.modules, "agent.auxiliary_client", host)

    def circuit(self):
        prefix = rollup_builder._ROLLUP_ROUTE_KEY_PREFIX
        return [{key.removeprefix(prefix): count for key, count in counts.items()}
                for counts in (self.breaker._failures, self.breaker._rejections)]

    def maintain(self, *days, guard=None):
        return run_rollup_maintenance(
            self.dag, self.config, SCOPE, seed=[("day", day.isoformat()) for day in days],
            circuit_breaker=self.breaker, spend_guard=guard)

    def build(self, day, build=build_day, **kwargs):
        return build(self.store, self.dag, self.config, SCOPE, day, summarizer=self.model, **kwargs)

    def attempt(self, day, **kwargs):
        """An automatic build; ``build`` is one by hand."""
        cutoff = (self.now - timedelta(hours=1)).isoformat()
        return self.build(day, circuit_breaker=self.breaker, attempt_cutoff=cutoff, **kwargs)

    def berlin(self):
        self.config.local_days, self.config.summary_time_zone = True, "Europe/Berlin"
        self.store.close()
        self.store = RollupStore(self.path, RollupCalendar.from_config(self.config))
        self.store.reconcile_calendar()

    def asked(self, day):
        return [request for request in self.requests if f"messages on this day: {day}T" in request]

    def row(self, day, kind="day"):
        return self.store.get_rollup(kind, day.isoformat(), SCOPE)

    def stale(self, day):
        with self.store.connection as conn:
            conn.execute("UPDATE lcm_rollups SET status='stale', built_at=NULL WHERE period_start=?", (day.isoformat(),))

    def close(self):
        for part in (self.store, self.dag, self.messages):
            part.close()


def valves(count):
    return " ".join(f"valve{n}" for n in range(count))


def host_answer(kind, messages):
    """What Hermes returns or raises for ``kind``."""
    errors = {"timeout": TimeoutError("Request timed out."), "usage limit": RuntimeError("Error code: 429 - usage limit"),
              "login": RuntimeError("Error code: 401 - invalid api key"), "error": ValueError("broken reply"),
              "content refused": RuntimeError("Error code: 400 - content_filter: the content is refused"),
              "too long input": RuntimeError("Error code: 400 - maximum context length exceeded")}
    if kind in errors:
        raise errors[kind]
    hint = "Expand for details about: the plumber."
    body = {"usable": f"- The plumber cancelled.\n{hint}", "of 113 tokens": f"{valves(43)}\n{hint}",
            "too long": f"{valves(3000)}\n{hint}", "too short": f"- ok\n{hint}",
            "no closing line": "- The plumber cancelled the visit on that day, and nobody else came to look at it.",
            "empty": ""}[kind]
    tag = re.search(r'<lcm-summary nonce="[^"]+">', messages[0]["content"])[0]
    text = f"{tag}\n{body}\n</lcm-summary>" if body else ""
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=text))])


def at(day, hour, minute=0, zone=timezone.utc):
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=zone)


@pytest.fixture
def world(tmp_path, monkeypatch):
    world = World(tmp_path / "rollups.db", monkeypatch)
    yield world
    world.close()


def test_each_day_reads_only_its_own_messages(world):
    node = world.quiet()
    for day in (MONDAY, TUESDAY, WEDNESDAY):
        row = world.build(day)
        assert row["status"] == "ready" and row["source_node_ids"] == [node]
    assert world.requests == [
        f"[Summary node {node}]\n"
        "UTC messages on this day: 2026-11-02T09:00:00+00:00 to 2026-11-02T23:00:00+00:00 (2)\n"
        "[USER]: The boiler was ordered.\n\n[ASSISTANT]: It costs 900 crowns.",
        f"[Summary node {node}]\n"
        "UTC messages on this day: 2026-11-03T08:00:00+00:00 to 2026-11-03T08:00:00+00:00 (1)\n"
        "[USER]: The plumber cancelled.",
        f"[Summary node {node}]\n"
        "UTC messages on this day: 2026-11-04T07:00:00+00:00 to 2026-11-04T07:00:00+00:00 (1)\n"
        "[USER]: The boiler arrived.",
    ]


def test_a_summary_within_the_day_is_read_as_before(world):
    whole = world.leaf([world.message(at(MONDAY, 5), "Raw early words.")], "The early summary.")
    world.quiet()
    world.build(MONDAY)
    request, = world.requests
    assert request.endswith(
        f"\n\n[Summary node {whole}]\nUTC messages on this day: 2026-11-02T05:00:00+00:00 to 2026-11-02T05:00:00+00:00 (1); "
        "whole UTC range: 2026-11-02T05:00:00+00:00 to 2026-11-02T05:00:00+00:00\nThe early summary.")
    assert "Raw early words" not in request and SPAN not in request


def test_only_a_day_with_a_crossing_summary_gets_another_key(world):
    alone = date(2026, 11, 10)
    world.leaf([world.message(at(alone, 5), "Raw early words.")], "The early summary.")
    world.quiet()
    # Both keys as pull request 3818 made them.
    assert world.build(alone)["source_fingerprint"] == ALONE_KEY
    assert world.build(MONDAY)["source_fingerprint"] != MONDAY_KEY


def test_a_day_built_before_waits_until_it_is_stale(world):
    world.quiet()
    world.build(MONDAY)
    with world.store.connection as conn:
        conn.execute("UPDATE lcm_rollups SET source_fingerprint=? WHERE period_kind='day'", (MONDAY_KEY,))
    world.requests.clear()
    seed = [("day", MONDAY.isoformat())]
    run_rollup_maintenance(world.dag, world.config, SCOPE, seed=seed)
    assert world.asked(MONDAY) == []
    world.stale(MONDAY)
    run_rollup_maintenance(world.dag, world.config, SCOPE, seed=seed)
    assert ["The boiler was ordered." in request for request in world.asked(MONDAY)] == [True]
    # An unchanged day is restored without a call.
    world.requests.clear()
    world.stale(MONDAY)
    run_rollup_maintenance(world.dag, world.config, SCOPE, seed=seed)
    assert world.asked(MONDAY) == []


def test_a_message_changed_during_the_call_is_not_published(world):
    world.quiet()

    def change(text, _):
        with world.dag.connection as conn:
            conn.execute("UPDATE messages SET content='The boiler was not ordered.' WHERE content LIKE '%was ordered.'")
        return "Dated account.", 1

    world.answer = change
    assert world.build(MONDAY) is None
    assert world.row(MONDAY)["status"] != "ready"
    world.answer = None
    assert world.build(MONDAY)["status"] == "ready"
    assert "The boiler was not ordered." in world.requests[-1] and world.requests[-1] != world.requests[0]


@pytest.mark.parametrize("fault", ["no time", "missing row", "broken lineage"])
def test_an_unproved_summary_is_treated_as_before(world, monkeypatch, fault):
    node = world.quiet()
    world.build(MONDAY)
    assert SPAN not in world.requests.pop()
    if fault == "no time":
        # The column refuses NULL, so the read gives one.
        read = rollup_builder.first_level_day_sources
        conn = world.dag.connection
        with conn:
            conn.execute("ALTER TABLE messages RENAME COLUMN timestamp TO written")
            conn.execute("ALTER TABLE messages ADD COLUMN timestamp REAL")
        assert read(conn, SCOPE, at(MONDAY, 0).timestamp(), at(TUESDAY, 0).timestamp(), cap=99) is None
    else:
        with world.dag.connection as conn:
            conn.execute(*(("DELETE FROM messages WHERE content LIKE '%arrived%'",) if fault == "missing row" else (
                "UPDATE summary_nodes SET source_ids='broken' WHERE node_id=?", (node,))))
    assert world.build(TUESDAY) is None
    assert "incomplete: unresolved day 2026-11-03" in world.row(TUESDAY)["error"]
    assert world.requests == []


def test_a_tool_call_answered_after_midnight(world):
    call = [{"id": "call-1", "type": "function", "function": {"name": "find", "arguments": '{"q": "valve"}'}},
            {"id": "call-2", "type": "function", "function": {"name": "find", "arguments": '{"q": "never"}'}}]
    world.leaf([
        world.message(at(MONDAY, 23), "I look for it.", "assistant", tool_calls=json.dumps(call)),
        world.message(at(TUESDAY, 0, 5), "Three valves found.", "tool", tool_call_id="call-1", tool_name="find"),
    ])
    world.build(MONDAY)
    world.build(TUESDAY)
    monday, tuesday = world.requests
    # As in a first-level summary's input, a call that was never answered is left out.
    assert '[ASSISTANT]: I look for it.\n[Tool calls:\n  find({"q": "valve"})\n]' in monday
    assert "never" not in monday and "Three valves" not in monday
    assert tuesday.endswith("(1)\n[TOOL RESULT call-1]: Three valves found.")


@pytest.mark.parametrize("how", ["maintenance", "rebuild", "after rotation"])
def test_results_stored_outside_the_database(world, tmp_path, how):
    home = tmp_path / "another-home"
    home.mkdir()
    # A new session takes the summaries over; their messages and files stay with the old one.
    owner = "old-scope" if how == "after rotation" else SCOPE

    def saved(content, call):
        return maybe_externalize_tool_output(
            content, tool_call_id=call, session_id=owner, config=world.config, hermes_home=str(home))

    kept, gone = saved("Kept valve list. " * 2000, "call-1"), saved("Gone valve list. " * 2000, "call-2")
    inline = "Inline valve list. " * 2000
    saved(inline, "call-3")
    picture = maybe_externalize_payload(
        json.dumps([{"type": "text", "text": "The picture of the boiler."}]), kind="media_payload", role="user",
        session_id=owner, config=world.config, hermes_home=str(home), force=True, structured=True)
    ids = [world.message(at(MONDAY, 9), kept["placeholder"], "tool", tool_call_id="call-1"),
           world.message(at(MONDAY, 10), gone["placeholder"], "tool", tool_call_id="call-2"),
           world.message(at(MONDAY, 11), inline, "tool", tool_call_id="call-3"),
           world.message(at(MONDAY, 12), picture["placeholder"]),
           world.message(at(TUESDAY, 9), "Tuesday's words.")]
    world.leaf(ids)
    with world.dag.connection as conn:
        conn.execute("UPDATE messages SET session_id = ?", (owner,))
    Path(gone["path"]).rename(tmp_path / "gone.json")
    before = sorted(home.rglob("*"))
    if how != "rebuild":
        run_rollup_maintenance(world.dag, world.config, SCOPE, seed=[("day", MONDAY.isoformat())], hermes_home=str(home))
    else:
        _rollups_rebuild_text(["day", MONDAY.isoformat()], SimpleNamespace(
            _config=world.config, _dag=world.dag, _hermes_home=home, current_session_id=SCOPE,
            _summary_circuit_breaker=None, _rollup_spend_guard=None,
            try_acquire_rollup_operator_lease=lambda scope: scope, release_rollup_operator_lease=lambda key: None))
    request, = world.asked(MONDAY)
    assert "Kept valve list." in request and "Inline valve list." in request and "The picture of the boiler." in request
    assert "Gone valve list." not in request and gone["placeholder"] in request
    assert SPAN not in request and "Tuesday's words." not in request
    assert picture["placeholder"] not in request
    assert count_tokens(request) < count_tokens(inline)
    assert sorted(home.rglob("*")) == before


def test_of_a_long_result_without_its_saved_file_the_text_gets_the_beginning(world):
    first = world.quiet()
    second = world.leaf([world.message(at(MONDAY, 8), "Valve list. " * 2000, "tool", tool_call_id="call-1"),
                         world.message(at(TUESDAY, 9), "Tuesday's words.")], "The other summary.")
    assert world.build(MONDAY)["source_node_ids"] == [first, second]
    request, = world.requests
    assert "The other summary." not in request and 0 < request.count("Valve list.") < 20 and "[truncated]" in request
    assert f"[Summary node {first}]" in request and "The boiler was ordered." in request and SPAN not in request


def test_redaction_holds_for_a_day_too(world):
    world.config.sensitive_patterns_enabled = True
    secret = "sk-" + "a1B2c3D4" * 5
    call = [{"id": "call-1", "type": "function", "function": {"name": "login", "arguments": json.dumps({"api_key": secret})}}]
    world.leaf([world.message(at(MONDAY, 9), f"Use api_key={secret} for the boiler shop."),
                world.message(at(MONDAY, 10), "I log in.", "assistant", tool_calls=json.dumps(call)),
                world.message(at(MONDAY, 11), "Done.", "tool", tool_call_id="call-1"),
                world.message(at(TUESDAY, 9), "Tuesday's words.")])
    world.build(MONDAY)
    request, = world.requests
    assert "for the boiler shop." in request and "login(" in request and secret not in request


@pytest.mark.parametrize("day, hours", [(date(2026, 3, 29), 23), (date(2026, 10, 25), 25)])
def test_a_local_day_of_23_or_25_hours(world, day, hours):
    zone = ZoneInfo("Europe/Berlin")
    world.config.local_days, world.config.summary_time_zone = True, "Europe/Berlin"
    world.store.close()
    world.store = RollupStore(world.path, RollupCalendar.from_config(world.config))
    world.store.reconcile_calendar()
    start = at(day, 0, zone=zone).timestamp()
    stamps = [start - 60, start, start + hours * 3600 - 60, start + hours * 3600]
    node = world.leaf([
        world.message(datetime.fromtimestamp(stamp, timezone.utc), text)
        for stamp, text in zip(stamps, ["Day before.", "First minute.", "Last minute.", "Day after."])])
    assert world.build(day)["status"] == "ready"
    low, high = (datetime.fromtimestamp(stamp, zone).isoformat() for stamp in stamps[1:3])
    assert world.requests == [
        f"[Target day {day} (Europe/Berlin)]\n[Summary node {node}]\n"
        f"Europe/Berlin messages on this day: {low} to {high} (2)\n[USER]: First minute.\n\n[USER]: Last minute."]


def test_a_cover_note_brings_no_messages_in(world):
    world.quiet()
    world.leaf([world.message(at(MONDAY, 10), "Covered by a note."), world.message(at(TUESDAY, 10), "Also covered.")],
               f"{COVER_NOTE_PREFIX} generated")
    world.build(MONDAY)
    request, = world.requests
    assert "The boiler was ordered." in request and "overed" not in request


def test_a_day_of_one_shared_summary_is_cut_to_the_size_of_a_first_level_input(world):
    world.long_days()
    world.build(MONDAY)
    whole = world.requests.pop()
    world.config.leaf_chunk_tokens = 400
    assert world.build(MONDAY)["source_node_ids"] == []  # So lcm_recent names its messages beside the text.
    request, = world.requests
    assert SPAN not in request and "The boiler was ordered. word0 word1 " in request
    assert count_tokens(request) < count_tokens(whole) / 3


@pytest.mark.parametrize("room", [0, -50])
def test_a_day_over_twice_the_size_of_a_first_level_input_is_cut(world, room):
    world.long_days()
    world.build(MONDAY)
    own, = world.requests
    world.config.leaf_chunk_tokens = (count_tokens(own.split("\n", 2)[2]) + 1) // 2 + room
    world.build(MONDAY)
    assert (world.requests[-1] == own) == (room == 0) and SPAN not in world.requests[-1]


@pytest.mark.parametrize("room", [0, -1], ids=["fits", "one over"])
def test_messages_that_do_not_fit_beside_the_whole_summaries_are_left_out(world, room):
    whole = world.leaf([world.message(at(MONDAY, 5), "Raw early words.")], "The early summary.")
    shared = world.quiet()
    world.build(MONDAY)
    messages = "[USER]: The boiler was ordered.\n\n[ASSISTANT]: It costs 900 crowns."
    early = "[Summary node " + world.requests.pop().rsplit("[Summary node ", 1)[1]
    world.config.leaf_chunk_tokens = (count_tokens(early) + count_tokens(messages) + 1) // 2 + room
    row = world.build(MONDAY)
    request, = world.requests
    assert early in request and (messages in request) == (room == 0) and SPAN not in request
    assert row["source_node_ids"] == ([whole, shared] if room == 0 else [whole])


def test_only_a_build_prepares_the_messages(world, monkeypatch):
    world.quiet()
    prepared = []
    serialize = lcm_engine._serialize_leaf_input
    monkeypatch.setattr(lcm_engine, "_serialize_leaf_input", lambda *a, **k: prepared.append(1) or serialize(*a, **k))
    for day in (MONDAY, TUESDAY, WEDNESDAY):
        world.build(day)
    assert len(prepared) == 3
    # The week, the waiting time of a failed day and an unchanged day read no message text.
    assert world.build(MONDAY, build_week)["status"] == "ready"
    world.stale(MONDAY)
    world.build(MONDAY, attempt_cutoff=world.now.isoformat())
    world.answer = lambda text, _: ("Cut.", 3)
    late = [date(2026, 11, 12), date(2026, 11, 13)]
    world.leaf([world.message(at(day, 9), f"Late {day}.") for day in late])
    world.config.rollup_builds_per_pass = 8
    seed = [("day", day.isoformat()) for day in late]
    run_rollup_maintenance(world.dag, world.config, SCOPE, seed=seed)
    assert len(prepared) == 5
    world.now += timedelta(minutes=5)
    run_rollup_maintenance(world.dag, world.config, SCOPE, seed=seed)
    assert len(prepared) == 5


NOVEMBER = date(2026, 11, 1)


def periods(world):
    return {(row["period_kind"], row["period_start"]): dict(row) for row in world.store.connection.execute(
        "SELECT * FROM lcm_rollups")}


def ready(world):
    """How many days, weeks and months have a text."""
    rows = periods(world)
    return tuple(sum(kind == key[0] and row["status"] == "ready" for key, row in rows.items())
                 for kind in ("day", "week", "month"))


# a. A period of a few words is stored as it is, without a call.

@pytest.mark.parametrize("local", [False, True])
def test_short_days_their_weeks_and_month_are_stored_without_a_call(world, monkeypatch, local):
    if local:
        world.berlin()
    days = [date(2026, 11, day) for day in (2, 3, 9)]
    node = world.leaf([world.message(at(day, 9), f"Message of {day}.") for day in days])
    world.host_model(monkeypatch, "timeout")
    assert world.maintain(*days) == 0 and world.prompts == [] and ready(world) == (3, 2, 1)
    zone, rows, hour = ("Europe/Berlin", periods(world), "10:00:00+01:00") if local else ("UTC", periods(world), "09:00:00+00:00")
    texts = {day: f"[Summary node {node}]\n{zone} messages on this day: {day}T{hour} to {day}T{hour} (1)\n"
                  f"[USER]: Message of {day}." for day in days}
    weeks = {monday: "\n\n".join(f"[Day {day} ({zone})]\n{text}" for day, text in texts.items() if 0 <= (day - monday).days < 7)
             for monday in (days[0], days[2])}
    assert {key: row["summary"] for key, row in rows.items()} == {
        **{("day", str(day)): text for day, text in texts.items()}, **{("week", str(day)): text for day, text in weeks.items()},
        ("month", str(NOVEMBER)): "\n\n".join(f"[Week {day} ({zone})]\n{text}" for day, text in weeks.items())}
    assert all(row["token_count"] == count_tokens(row["summary"]) for row in rows.values())
    world.later(25)
    assert world.maintain(*days) == 0 and periods(world) == rows


@pytest.mark.parametrize("setting, value, limit", [
    ("l3_truncate_tokens", 512, 512), ("l3_truncate_tokens", 300, 300), ("l3_truncate_tokens", 4000, 512),
    ("rollup_daily_max_tokens", 200, 200), ("rollup_daily_target_tokens", 200, 512)])
def test_the_size_up_to_which_a_day_is_stored_without_a_call(world, monkeypatch, setting, value, limit):
    world.host_model(monkeypatch, "usable")
    setattr(world.config, setting, value)
    head = "[Summary node 1]\nUTC messages on this day: 2026-11-03T08:00:00+00:00 to 2026-11-03T08:00:00+00:00 (1)\n[USER]: "
    words = next(n for n in range(400) if count_tokens(head + valves(n + 1)) > limit)
    world.long_days(valves(words))
    assert world.build(TUESDAY)["summary"] == head + valves(words) and world.prompts == []
    with world.dag.connection as conn:
        conn.execute("UPDATE messages SET content = ? WHERE content = ?", (valves(words + 1), valves(words)))
    assert world.build(TUESDAY)["summary"].startswith("- The plumber cancelled.") and world.levels == [1]


def test_a_day_with_only_whole_summaries_is_asked(world, monkeypatch):
    node = world.leaf([world.message(at(MONDAY, 9), "Raw words.")], "The boiler was ordered.")
    world.host_model(monkeypatch, "of 113 tokens")
    row, span = world.attempt(MONDAY), "2026-11-02T09:00:00+00:00 to 2026-11-02T09:00:00+00:00"
    text = f"[Summary node {node}]\nUTC messages on this day: {span} (1); whole UTC range: {span}\nThe boiler was ordered."
    assert len(world.prompts) == 1 and text in world.prompts[0]
    # On #3818 this answer was refused at both levels, and the day stayed without a text.
    assert row["summary"].startswith("valve0 ") and row["token_count"] > count_tokens(text) and world.circuit() == [{}, {}]


@pytest.mark.parametrize("missing", ["kept summary", "gone file"])
def test_a_day_with_something_missing_is_asked(world, monkeypatch, missing):
    if missing == "kept summary":
        row = world.message(at(MONDAY, 8), "Valve list. " * 2000, "tool", tool_call_id="call-1")
    else:
        row = world.message(at(MONDAY, 8), "[Externalized tool output: kind=tool_result; ref=gone.json]", "tool", tool_call_id="call-1")
    world.quiet()
    world.leaf([row, world.message(at(TUESDAY, 9), "Tuesday's words.")], "The other summary.")
    world.host_model(monkeypatch, "usable")
    assert world.build(MONDAY)["summary"].startswith("- The plumber cancelled.") and world.levels == [1]
    assert "The other summary." not in world.prompts[0] and "was ordered" in world.prompts[0]


@pytest.mark.parametrize("asked", [False, True])
def test_the_stored_words_of_a_day_run_from_early_to_late(world, monkeypatch, asked):
    more = f" {valves(300)}" if asked else ""
    first = world.leaf([world.message(at(MONDAY, 8), "Monday."), world.message(at(TUESDAY, 8), f"The visit is at ten.{more}")])
    second = world.leaf([world.message(at(TUESDAY, 20), "No, at eleven."), world.message(at(WEDNESDAY, 8), "Wednesday.")])
    world.host_model(monkeypatch, "usable")
    row = world.build(TUESDAY)
    early, late = (f"[Summary node {node}]\nUTC messages on this day: 2026-11-03T{hour}:00:00+00:00 to "
                   f"2026-11-03T{hour}:00:00+00:00 (1)\n[USER]: {words}"
                   for node, hour, words in ((first, "08", f"The visit is at ten.{more}"), (second, "20", "No, at eleven.")))
    if asked:  # The model reads the latest summary first, as before.
        assert f"{late}\n\n{early}" in world.prompts[0]
    else:
        assert row["summary"] == f"{early}\n\n{late}" and world.prompts == []


@pytest.mark.parametrize("space", ["", " \n"], ids=["as-is", "space-behind-it"])
def test_a_message_joined_to_the_next_one_stands_once(world, monkeypatch, space):
    kept = "The visit is at ten."
    world.leaf([world.message(at(TUESDAY, 8), kept + space), world.message(at(TUESDAY, 9), f"{kept}\n\nBring the ladder."),
                world.message(at(WEDNESDAY, 8), "Wednesday.")])
    world.host_model(monkeypatch, "usable")
    text = world.build(TUESDAY)["summary"]
    assert text.count(kept) == 1 and text.endswith(f"[USER]: {kept}\n\nBring the ladder.") and world.prompts == []


@pytest.mark.parametrize("before, role, then", [
    ("user", "user", "Ten. Or eleven.\n\nBring the ladder."), ("user", "user", "Not ten.\n\nTen.\n\nBring it."),
    ("user", "assistant", "Ten.\n\nBring the ladder."), ("assistant", "user", "Ten.\n\nBring the ladder."),
    ("user", "user", "Ten.")], ids=str)
def test_other_messages_of_a_day_all_stay(world, monkeypatch, before, role, then):
    world.leaf([world.message(at(TUESDAY, 8), "Ten.", before), world.message(at(TUESDAY, 9), then, role),
                world.message(at(WEDNESDAY, 8), "Wednesday.")])
    world.host_model(monkeypatch, "usable")
    assert world.build(TUESDAY)["summary"].endswith(f"[{before.upper()}]: Ten.\n\n[{role.upper()}]: {then}")


def test_a_repeated_answer_after_a_question_stays(world, monkeypatch):
    world.leaf([world.message(at(TUESDAY, 8), "Yes."), world.message(at(TUESDAY, 9), "And the ladder?", "assistant"),
                world.message(at(TUESDAY, 10), "Yes.\n\nBring it."), world.message(at(WEDNESDAY, 8), "Wednesday.")])
    world.host_model(monkeypatch, "usable")
    assert world.build(TUESDAY)["summary"].count("[USER]: Yes.") == 2


# c. One try with the day's own messages, then its whole summaries alone, as if the messages did not fit (#3333).

EARLY = "The early summary."


def busy(world):
    """Tuesday has a summary of its own, and long messages in one that it shares."""
    world.leaf([world.message(at(TUESDAY, 5), "Raw early words.")], EARLY)
    world.long_days(valves(1200))

FAILED = ["timeout", "usage limit", "login", "too long input", "content refused", "empty", "no closing line", "too short", "error"]


@pytest.mark.parametrize("by_hand", [False, True])
@pytest.mark.parametrize("then", ["usable", ("timeout", "usable"), "timeout", "too long input", "empty"], ids=str)
@pytest.mark.parametrize("failed", [*FAILED, "too long"])
def test_after_the_extra_try_everything_is_as_without_it(world, monkeypatch, tmp_path, failed, then, by_hand):
    other = World(tmp_path / "other.db", monkeypatch)
    other.config.leaf_chunk_tokens = 1  # Its messages don't fit beside the summary.
    ends = []
    for one in (world, other):
        busy(one)
        one.host_model(monkeypatch, lambda level, prompt, model: (
            failed if "valve1199" in prompt else then if isinstance(then, str) else then[level - 1]))
        for _ in range(2):  # Counts from before must stay as they are.
            one.breaker.record_rejection(rollup_builder._ROLLUP_ROUTE_KEY_PREFIX + "stub")
        row = one.build(TUESDAY, circuit_breaker=one.breaker) if by_hand else one.attempt(TUESDAY)
        saved = one.row(TUESDAY)
        circuit = one.circuit(), one.breaker._config_episodes, sorted(one.breaker._open_until)
        ends.append(((row and row["summary"], saved["status"], saved["error"], saved["source_fingerprint"], *circuit),
                     one.levels, one.prompts))
    other.close()
    (stored, levels, prompts), (stored_2, levels_2, prompts_2) = ends
    assert stored == stored_2
    assert "valve1199" in prompts[0] and SPAN not in "".join(prompts)
    assert (levels, prompts) == ([1, *levels_2], [prompts[0], *prompts_2])
    assert all(EARLY in prompt and "valve" not in prompt for prompt in prompts_2)


def test_the_extra_try_that_succeeds_is_an_ordinary_success(world, monkeypatch):
    world.long_days(valves(1200))
    world.host_model(monkeypatch, "usable")
    key = rollup_builder._ROLLUP_ROUTE_KEY_PREFIX + "stub"
    world.breaker.record_failure(key)
    world.breaker.record_rejection(key)
    assert world.attempt(TUESDAY)["summary"].startswith("- The plumber cancelled.")
    assert world.levels == [1] and "valve1199" in world.prompts[0] and world.circuit() == [{}, {}]


def test_the_extra_try_asks_one_model_only(world, monkeypatch):
    world.config.summary_fallback_models = ["second"]
    busy(world)
    models = []
    world.host_model(monkeypatch, lambda level, prompt, model: models.append((model, "valve" in prompt)) or (
        "timeout" if model == "stub" else "usable"))
    assert world.attempt(TUESDAY)["status"] == "ready"
    assert models == [("stub", True), ("stub", False), ("second", False)] and world.circuit() == [{"stub": 1}, {}]


@pytest.mark.parametrize("stop, state", [
    (rollup_builder._OneSlot(), "stale"), (rollup_builder._ClaimLost(), "building"),
    (rollup_builder.RollupLevel3NotStored(1, reason="turn allowance withdrawn"), "stale"),
    (rollup_builder.RollupLevel3NotStored(1, reason="continuation spend reserve reached"), "stale"),
    (ValueError("a fault of its own"), "failed")], ids=lambda value: getattr(value, "reason", "") or str(value) or type(value).__name__)
def test_a_stop_during_the_extra_try_ends_the_build(world, stop, state):
    world.long_days(valves(1200))

    def answer(text, kwargs):
        assert kwargs["one_try"]
        raise stop

    world.answer = answer
    assert world.build(TUESDAY) is None and len(world.requests) == 1
    row = world.row(TUESDAY)
    assert row["status"] == state and str(stop) in (row["error"] or "")


@pytest.mark.parametrize("free", [0, 1])
def test_the_spend_reserve_holds_for_the_extra_try(world, monkeypatch, free):
    world.long_days(valves(1200))
    world.host_model(monkeypatch, "timeout")
    guard = rollup_builder._ContinuationSpendGuard(SummarySpendGuard(max_calls=4 + free), 4)
    assert world.attempt(TUESDAY, spend_guard=guard) is None
    assert len(world.prompts) == free and "continuation spend reserve reached" in world.row(TUESDAY)["error"]
    world.answer_as = "usable"
    world.later(2)
    assert world.attempt(TUESDAY)["status"] == "ready"


def test_the_profile_goes_to_one_call_at_a_time_during_the_extra_try(world, monkeypatch):
    world.long_days(valves(1200))
    world.host_model(monkeypatch, "timeout")
    monkeypatch.setattr(rollup_builder, "hermes_auxiliary_compression_max_concurrency", lambda home: 1 if world.prompts else 2)
    assert world.maintain(TUESDAY) == 1 and len(world.prompts) == 1
    row = world.row(TUESDAY)
    assert row["status"] == "stale" and row["error"] is None and row["built_at"] is None


def test_a_turn_allowance_withdrawn_before_the_extra_try(world, monkeypatch):
    world.long_days(valves(1200))
    world.host_model(monkeypatch, "usable")
    world.config.rollup_builds_per_turn = 1
    rollup_builder._set_turn_allowance((str(Path(world.path).resolve()), SCOPE), 1)
    monkeypatch.setattr(rollup_builder, "_charge_turn_allowance", lambda key: False)
    assert world.maintain(TUESDAY) == 0 and world.prompts == []
    assert "turn allowance withdrawn" in world.row(TUESDAY)["error"]


@pytest.mark.parametrize("answer", ["over the maximum", "only a coverage line", "copy under a coverage line"])
def test_a_reply_that_cannot_be_stored_leads_to_the_summaries(world, answer):
    busy(world)
    line = "Coverage: 2026-11-03\n"
    world.config.summary_coverage_line = answer != "over the maximum"
    strip = rollup_builder.strip_leading_coverage_lines
    rollup_builder.strip_leading_coverage_lines = lambda text: text.removeprefix(line)
    texts = {"over the maximum": lambda text: valves(8000), "only a coverage line": lambda text: line,
             "copy under a coverage line": lambda text: line + text}
    world.answer = lambda text, kwargs: (texts[answer](text) if kwargs.get("one_try") else "Dated account.", 1)
    try:
        assert world.build(TUESDAY)["summary"] == "Dated account."
    finally:
        rollup_builder.strip_leading_coverage_lines = strip
    assert ["valve" in request for request in world.requests] == [True, False]


def test_messages_that_cannot_be_read_lead_to_the_summaries(world, monkeypatch, caplog):
    busy(world)

    def broken(*args, **kwargs):
        raise TypeError("odd row")

    monkeypatch.setattr(lcm_engine, "_serialize_leaf_input", broken)
    assert world.build(TUESDAY)["summary"] == "Dated account." and len(world.requests) == 1
    assert EARLY in world.requests[0] and SPAN not in world.requests[0]
    assert "own messages not readable" in caplog.text


def test_the_usage_record_counts_a_failed_extra_try(world, monkeypatch):
    busy(world)
    world.host_model(monkeypatch, lambda level, prompt, model: "empty" if "valve" in prompt else "usable")
    usage = []
    run_rollup_maintenance(world.dag, world.config, SCOPE, seed=[("day", str(TUESDAY))], circuit_breaker=world.breaker, usage=usage)
    assert [(fields["built"], fields["passes"], fields["requests"]) for fields in usage] == [("yes", 1, 1), ("yes", 2, 2)]


# d. A complete answer of up to 5,000 tokens is stored, also if it is not shorter.

def week_of(world, count):
    """A week of three ready days of ``count`` words each, and its input."""
    world.leaf([world.message(at(day, 9), "Raw words.") for day in (MONDAY, TUESDAY, WEDNESDAY)])
    keep, world.model = world.model, lambda text, **_: (valves(count), 1)
    for day in (MONDAY, TUESDAY, WEDNESDAY):
        assert world.build(day)["status"] == "ready"
    world.model = keep
    return "\n\n".join(f"[Day {day} (UTC)]\n{world.row(day)['summary']}" for day in (MONDAY, TUESDAY, WEDNESDAY))


@pytest.mark.parametrize("target", [5000, 300])
def test_a_week_whose_answer_is_not_shorter_gets_it(world, monkeypatch, target):
    world.config.rollup_daily_target_tokens = target
    world.config.l3_truncate_tokens = 1
    text = week_of(world, 100)
    world.real_model(monkeypatch, lambda prompt: valves(400))
    assert 512 < count_tokens(text) < count_tokens(valves(400)) < 5000
    key = rollup_builder._ROLLUP_ROUTE_KEY_PREFIX + "stub"
    world.breaker.record_failure(key)
    row = world.attempt(MONDAY, build=build_week)
    assert row["summary"] == valves(400) and len(world.prompts) == 1


@pytest.mark.parametrize("words, stored", [(2070, True), (2200, False)])
def test_an_answer_over_5000_tokens_has_to_be_shorter(world, monkeypatch, words, stored):
    week_of(world, 400)
    world.real_model(monkeypatch, lambda prompt: valves(words))
    assert (count_tokens(valves(words)) <= 5000) == stored
    row = world.attempt(MONDAY, build=build_week)
    assert (row is not None) == stored and len(world.prompts) == (1 if stored else 2)
    if not stored:
        assert "copied rollup input" in world.row(MONDAY, "week")["error"] and world.circuit() == [{}, {"stub": 2}]


def test_an_answer_over_the_periods_own_maximum_has_to_be_shorter(world, monkeypatch):
    world.config.rollup_aggregate_max_tokens = 700
    text = week_of(world, 100)
    world.real_model(monkeypatch, lambda prompt: valves(340))
    assert count_tokens(text) < 700 < count_tokens(valves(340)) and world.attempt(MONDAY, build=build_week) is None
    assert len(world.prompts) == 2


@pytest.mark.parametrize("spaced", [False, True])
def test_a_copy_is_refused_and_level_two_is_asked(world, monkeypatch, spaced):
    text = week_of(world, 100)
    copy = text.replace(" ", "   ") + "\n" if spaced else text
    answers = [copy, "Dated account."]
    world.real_model(monkeypatch, lambda prompt: answers.pop(0))
    assert count_tokens(copy) >= count_tokens(text)
    assert world.attempt(MONDAY, build=build_week)["summary"] == "Dated account." and len(world.prompts) == 2


def test_the_older_way_still_refuses_an_answer_that_is_not_shorter(world, monkeypatch):
    world.config.rollup_from_first_level = False
    world.leaf([world.message(at(MONDAY, 9), "Raw words.")], "The boiler was ordered.")
    world.real_model(monkeypatch, lambda prompt: valves(42))
    text = "[Summary node 1]\nThe boiler was ordered."
    assert world.build(MONDAY, circuit_breaker=world.breaker)["summary"] == text and len(world.prompts) == 2
    week = world.build(MONDAY, build=build_week, circuit_breaker=world.breaker)
    assert week["summary"] == text and len(world.prompts) == 4 and world.circuit()[1] == {"stub": 4}


# e. The second form of a week or month reserves less for its answer, so that long days fit into a small window.

def test_a_week_of_long_days_fits_into_a_small_window(world, monkeypatch):
    text = week_of(world, 1900)
    assert 32_768 - 20_000 < count_tokens(text) < 32_768 - 8_000 - 2_000  # Too long before; now with room to spare.
    world.host_model(monkeypatch, lambda level, prompt, model: "too long input" if (
        count_tokens(prompt) + world.reserved[-1] > 32_768) else "usable")
    row = world.attempt(MONDAY, build=build_week)
    assert world.reserved == [40_000, 8_000] and row["status"] == "ready"


@pytest.mark.parametrize("first_level, maximum, ratio, reserved", [
    (True, 20_000, 0.5, [40_000, 8_000]), (True, 20_000, 0.1, [40_000, 4_000]),
    (True, 5_000, 0.5, [10_000, 5_000]),  # A small maximum of its own is not made smaller still.
    (False, 20_000, 0.5, [40_000, 20_000])])
def test_what_the_two_forms_of_a_week_reserve(world, monkeypatch, first_level, maximum, ratio, reserved):
    world.config.rollup_from_first_level, world.config.l2_budget_ratio = first_level, ratio
    world.config.rollup_aggregate_max_tokens = maximum
    week_of(world, 400)
    world.host_model(monkeypatch, "too long input")
    world.attempt(MONDAY, build=build_week)
    assert world.reserved == reserved


def test_the_second_form_of_a_day_stays_as_it_was(world, monkeypatch):
    world.long_days()
    world.host_model(monkeypatch, "too long input")
    assert world.attempt(MONDAY) is None and world.reserved == [10_000, 10_000, 5_000]


# Two chats that an earlier version of this change left without texts.

def chat(world, words, *, apart, compactions, passes):
    """Ten days with a message, ``apart`` days from one to the next, a compaction after every ``compactions`` of them
    and ``passes`` other passes a day; then 30 days with one pass each.

    Returns the days, weeks and months with a text at the end of the chat and of the 30 days, and the calls.
    """
    waiting = []
    world.config.rollup_builds_per_pass = 1  # One slow build uses up the time of a pass.
    for n in range(9 * apart + 1):
        day = MONDAY + timedelta(days=n)
        if n % apart == 0:
            waiting.append((day, world.message(at(day, 9), f"Message of {day}. {words}")))
        world.now = at(day, 22)
        if waiting and (len(waiting) == compactions or n == 9 * apart):
            world.leaf([row for _, row in waiting], "The plumber cancelled. " * 60)
            for _ in range(4):  # The passes that follow one another after a compaction.
                world.maintain(*[day for day, _ in waiting])
            waiting = []
        for _ in range(passes):
            world.later(1)
            world.maintain()
    counts = [ready(world)]
    for _ in range(30):
        world.later(24)
        world.maintain()
    return *counts, ready(world), len(world.prompts)


# (compactions, passes), then what this version and #3818 give. The earlier version had no week at the end of the chat.
SLOW = [((3, 0), ((9, 1, 0), (10, 2, 1), 19), ((9, 1, 0), (10, 2, 1), 13)),
        ((3, 1), ((9, 1, 0), (10, 2, 1), 19), ((9, 1, 0), (10, 2, 1), 14)),
        ((5, 0), ((8, 0, 0), (10, 2, 1), 20), ((8, 0, 0), (10, 2, 1), 13))]


@pytest.mark.parametrize("rhythm, now, on_3818", SLOW)
def test_a_chat_of_long_days_with_a_slow_model(world, monkeypatch, rhythm, now, on_3818):
    world.host_model(monkeypatch, lambda level, prompt, model: "timeout" if count_tokens(prompt) > 6000 else "usable")
    assert chat(world, valves(3300), apart=1, compactions=rhythm[0], passes=rhythm[1]) == now
    assert now[:2] == on_3818[:2]


# The earlier version left five of these six weeks open, or all.
SHORT = ((9, 5, 1), (10, 6, 2), 2), ((9, 5, 1), (10, 6, 2), 40)


@pytest.mark.parametrize("first, now, on_3818", [("too long input", *SHORT), ("timeout", *SHORT)])
def test_a_chat_of_short_days_whose_first_request_always_fails(world, monkeypatch, first, now, on_3818):
    world.host_model(monkeypatch, (first, "of 113 tokens"))
    assert chat(world, "", apart=4, compactions=3, passes=1) == now and now[:2] == on_3818[:2]


@pytest.mark.parametrize("glued", [
    "verified", "ruled off", "dashes behind", "after rotation", "nothing behind", "edited", "another session"])
def test_a_summary_glued_in_front_of_a_message(world, glued):
    old = world.leaf([world.message(at(date(2026, 10, 30), 9), "Old words.")], "The red car was sold.")
    part = _summary_part_text(world.dag.get_node(old))
    if glued == "edited":
        part = part.replace("red", "blue")
    words = "--- a/plan.md" if glued == "dashes behind" else "Book the dentist."
    rest = "" if glued == "nothing behind" else ("\n\n---\n\n" if glued == "ruled off" else "\n\n") + words
    world.leaf([world.message(at(MONDAY, 9), "Monday's words."),
                world.message(at(TUESDAY, 9), part + rest), world.message(at(TUESDAY, 10), "Tuesday's words.")])
    with world.dag.connection as conn:
        if glued == "after rotation":
            conn.execute("UPDATE messages SET session_id = 'old-scope'")
        if glued == "another session":
            conn.execute("UPDATE summary_nodes SET session_id = 'other' WHERE node_id = ?", (old,))
    world.build(TUESDAY)
    body = world.requests[0].split("\n", 2)[2]
    if glued in ("edited", "another session"):
        assert body == f"[USER]: {part}\n\nBook the dentist.\n\n[USER]: Tuesday's words."
        world.dag.connection.execute("UPDATE summary_nodes SET session_id = ?", (SCOPE,))
        world.dag.connection.execute("UPDATE messages SET content = replace(content, 'blue', 'red')")
        world.dag.connection.commit()
        world.build(TUESDAY)
        body = world.requests[1].split("\n", 2)[2]
    assert body == ("" if glued == "nothing behind" else f"[USER]: {words}\n\n") + "[USER]: Tuesday's words."
