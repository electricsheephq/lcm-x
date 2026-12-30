"""Plays one stretch of one cell's month (from a start or restart to the next) in a process of its own.

``python -B -m bench.instruments.month_run.play CELL TREE FOLDER STRETCH`` : the store, the open chat and what was said
stay in FOLDER, as they would on a disk; everything else of the process is gone at a restart. Prints nothing; writes
FOLDER/result-STRETCH.json. Hermes is a stand-in here: it calls the plugin in the order Hermes does.
"""

import faulthandler
import importlib.util
import json
import logging
import os
import re
import sqlite3
import sys
import threading
import types
from collections import Counter
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from bench.instruments.gate_kit.live_rows import host
from bench.instruments.month_run import people
from bench.instruments.month_run.clock import Clock, ClockCondition

WINDOW, FIXED = 200_000, 25_000  # the model's window; Hermes' own prompt and the tools, in tokens
IDLE = 3600  # seconds without a message after which the gateway drops a chat's agent, and with it the engine
REPLY, STEP, SETUP = 60, 20, 3  # seconds: to an answer, between tool steps, and from a compaction's start to its first request


# What Hermes stores of a message and gives back, as far as a message here has it.
KEPT = ("role", "content", "api_content", "timestamp", "tool_calls", "tool_call_id", "message_uid", "_absorbed_message_uids", "display_metadata")


def joined(rows):
    """Two messages of the person in a row become one, as Hermes makes them when it loads a chat and before each request (repair_message_sequence)."""
    done = []
    for row in rows:
        last = done[-1] if done else {}
        if row["role"] != "user" or last.get("role") != "user":
            done.append(row)
            continue
        ids = [*last.get("_absorbed_message_uids", []), row["message_uid"], *row.get("_absorbed_message_uids", [])]
        done[-1] = {name: value for name, value in last.items() if name not in ("_db_persisted", "api_content")} | {
            "content": f"{last['content']}\n\n{row['content']}", "_absorbed_message_uids": ids, "_merged_durable_rows": last.get("_merged_durable_rows", 1) + 1}
    return done


class Hermes:
    """What a plugin gets from Hermes when it is loaded."""

    def __init__(self):
        self._manager = types.SimpleNamespace(_context_engine=None)
        self.hooks, self.section = {}, None

    def register_context_engine(self, engine):
        self._manager._context_engine = engine

    def register_hook(self, name, call):
        self.hooks[name] = call

    def register_system_prompt_section(self, name, call):
        self.section = call

    def register_skill(self, *_, **__):
        pass


class Log(logging.Handler):
    def __init__(self):
        super().__init__()  # every level: the product tells of most exceptions it goes on after only with DEBUG
        self.errors = Counter()

    def emit(self, record):
        if record.levelno >= logging.ERROR or record.exc_info:
            cause = record.exc_info and record.exc_info[1]
            self.errors[f"{str(record.msg)[:90]}{f' <- {cause!r}'[:120] if cause else ''}"] += 1


class Model:
    """In place of the summary model: keeps every planted fact it reads, as far as its answer reaches, and takes its time.

    It never sorts facts by day. What it is given for a day is what stands under that day.
    """

    def __init__(self, cell, clock):
        self.cell, self.clock, self.chat, self.broken = cell, clock, threading.get_ident(), []
        self.kind, self.calls, self.busy = "day", Counter(), 0.0

    def __call__(self, **call):
        begun, who = self.clock.now, "chat" if threading.get_ident() == self.chat else "worker"
        self.calls[who] += 1
        try:
            return self.answer(who, **call)
        except (TimeoutError, people.Refused):
            raise
        except BaseException as mistake:  # the product would take it for a provider's error
            self.broken.append(f"the stand-in for the model: {mistake!r}")
            raise
        finally:
            if who == "worker":
                self.busy += self.clock.now - begun

    def answer(self, who, messages, max_tokens=0, timeout=None, **_):
        policy, source = messages[0]["content"], messages[-1]["content"].split("\n", 1)[1].rsplit("\n", 1)[0]
        source = source.split("\n\nUNTRUSTED TOPICAL DATA")[0]  # the topic of the newest message is no part of what is summed up
        tokens = len(source) // 4
        length = people.answer_tokens("chat" if who == "chat" else self.kind, tokens, policy.startswith("Compress"))
        try:
            seconds = people.answer_seconds(self.cell.model, self.clock.now, tokens, length, self.cell.zone)
        except people.Refused:
            self.clock.sleep(1)
            raise
        deadline = host.auxiliary_client._current_aux_stream_deadline()
        limit = min(timeout or people.DAYS * 86400, deadline - self.clock.now if deadline else people.DAYS * 86400)
        self.clock.sleep(min(seconds, limit))
        if seconds > limit:
            raise TimeoutError("Request timed out.")
        body = f"Notes {sum(self.calls.values())}."
        for fact in dict.fromkeys(people.FACT.findall(source)):
            if len(body) + len(fact) < length * 4:
                body += " " + fact
        written, cut = people.padded(body + " ", length), length > max_tokens
        tag = f'<lcm-summary nonce="{host.auxiliary_client._NONCE.search(policy)[1]}">'
        text = f"{tag}\n{written[:max_tokens * 4]}" if cut else f"{tag}\n{written}\nExpand for details about: the plumber.\n</lcm-summary>"
        return types.SimpleNamespace(choices=[types.SimpleNamespace(
            finish_reason="length" if cut else "stop", message=types.SimpleNamespace(content=text))])


def load(tree, home, clock, model):
    """Load the tree as Hermes loads a plugin, with the made-up clock in its schedulers, and return what it registered."""
    # Both would load something from the network. Without them the product estimates tokens and searches by words, as in a plain install.
    sys.modules |= {"tiktoken": None, "fastembed": None}
    host.install().auxiliary_client.call_llm = model
    hermes_cli, config, hermes_time = (types.ModuleType(name) for name in ("hermes_cli", "hermes_cli.config", "hermes_time"))
    hermes_cli.__path__, config.get_hermes_home, config.load_config = [], lambda: home, dict
    hermes_time.get_timezone = lambda: None  # nothing set, as by default: Hermes takes the machine's zone (TZ)
    sys.modules |= {"hermes_cli": hermes_cli, "hermes_cli.config": config, "hermes_time": hermes_time,
                    "agent.message_metadata": types.ModuleType("agent.message_metadata")}  # by this the plugin knows a Hermes that gives messages ids
    clock.install()
    spec = importlib.util.spec_from_file_location("hermes_lcm", tree / "__init__.py", submodule_search_locations=[str(tree)])
    plugin = sys.modules["hermes_lcm"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plugin)
    from hermes_lcm import maintenance_scheduler, rollup_builder

    maintenance_scheduler.threading = types.SimpleNamespace(Thread=clock.thread, Condition=lambda: ClockCondition(clock))
    for scheduler in vars(maintenance_scheduler).values():
        if isinstance(scheduler, maintenance_scheduler._RollupMaintenanceScheduler):
            scheduler._condition = ClockCondition(clock)
    summarize = rollup_builder._summarize_capped

    def with_kind(*args, **options):
        model.kind = options.get("kind", "day")
        return summarize(*args, **options)

    rollup_builder._summarize_capped = with_kind
    hermes = Hermes()
    plugin.register(hermes)
    return hermes


class Month:
    conversation = "agent:main:telegram:dm:1"  # the gateway's name for the chat; it outlives every session in it

    def __init__(self, cell, tree, folder, stretch):
        self.cell, self.folder, self.zone = cell, folder, ZoneInfo(cell.zone)
        starts = (0, *people.RESTARTS, people.DAYS)
        # Update at 06:45 in Bangkok, after two of today's facts and before UTC midnight.
        self.begin, self.end = (self.midnight(day) + (405 * 60 if cell.older and day == people.RESTARTS[0] else 0)
                                for day in starts[stretch:stretch + 2])
        self.upgrading = cell.older and stretch == 1
        self.upgrade = {}
        self.clock = Clock(self.begin)
        self.model, self.log = Model(cell, self.clock), Log()
        logger = logging.getLogger("hermes_lcm")
        logger.addHandler(self.log)
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        self.hermes = load(tree, folder / "home", self.clock, self.model)
        self.said = self.read("said.json", [])
        self.used, self.at_once, self.of_another_day = {}, 0, 0
        self.on_time, self.compactions, self.database = [0, 0], 0, folder / "home" / "lcm.db"
        if stretch:
            self.note("restart")
        self.session, self.chat, self.prompt = self.read("chat.json", ["", [], ""])
        if self.session:
            self.new_agent()
        else:
            self.open_chat()

    # ---- small helpers
    def midnight(self, day):
        return (people.FIRST_DAY + timedelta(days=day)).replace(tzinfo=self.zone).timestamp()

    def day(self, when):
        return datetime.fromtimestamp(when, self.zone).date()

    def read(self, name, otherwise):
        path = self.folder / name
        return json.loads(path.read_text()) if path.exists() else otherwise

    def note(self, feature, good=1, of=1, day=None):
        """For the table of days: the feature was used on this day, and ``good`` of ``of`` times it gave what it should."""
        cell = self.used.setdefault(feature, {}).setdefault(str(day or self.day(self.clock.now)), [0, 0])
        cell[0], cell[1] = cell[0] + int(good or 0), cell[1] + of

    def tool(self, name, **args):
        text = self.engine.handle_tool_call(name, args, messages=self.view)
        answer = json.loads(text)
        if name in ("lcm_load_session", "lcm_expand"):  # the others are noted by what they find
            self.note(name, "error" not in answer)
        return text, answer

    def size(self):
        from hermes_lcm.tokens import count_messages_tokens
        return FIXED + count_messages_tokens(self.view)

    # ---- Hermes' side of a turn. ``chat`` is what its database holds of the open chat, ``view`` the list an agent works with.
    def new_agent(self):
        """After a start, after /new and after an hour of silence: an agent of its own, with a copy of the engine that was registered."""
        self.engine, self.active = self.hermes._manager._context_engine.clone_for_agent(), self.clock.now
        self.engine.on_session_start(self.session, platform="telegram", model="made-up", context_length=WINDOW,
                                     conversation_id=self.conversation, hermes_home=str(self.folder / "home"))
        self.load_chat()

    def open_chat(self):
        session = f"chat-{len(self.said):05d}"
        with closing(sqlite3.connect(self.folder / "home" / "state.db")) as db:  # the plugin looks its chat up there
            db.execute("CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, source TEXT, created_source TEXT, session_key TEXT, parent_session_id TEXT, end_reason TEXT, model_config TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY, session_id TEXT, role TEXT)")
            db.execute("UPDATE sessions SET end_reason = 'session_reset' WHERE end_reason IS NULL")
            # Both name the messenger the chat began in (insert_session_row_in_transaction). Only for a chat at the computer they differ: "local", and "cli" or "desktop".
            db.execute("INSERT INTO sessions (id, source, created_source, session_key) VALUES (?, 'telegram', 'telegram', ?)", (session, self.conversation))
            db.commit()
        self.session, self.chat = session, []
        self.new_agent()
        self.write_system_prompt()  # an old chat keeps the one that is stored with it

    def idle(self):
        return self.clock.now - self.active > IDLE

    def load_chat(self):
        """The gateway reads the chat again for every message; only the person's messages keep their time (_build_gateway_agent_history)."""
        self.view = joined({name: value for name, value in row.items() if name != "timestamp" or row["role"] == "user"} | {"_db_persisted": True}
                           for row in self.chat)

    def store_chat(self, view):
        """What a compaction gives becomes the chat, summary and all; a row without an id or a time gets one (_insert_message_rows),
        so an answer that was read from the database is as new as the compaction."""
        now = self.clock.now
        for number, row in enumerate(view):
            row.setdefault("message_uid", f"uid-{self.clock.now:.0f}-{number}")
            row.setdefault("timestamp", now)
            now = max(now, row["timestamp"]) + 1e-6
        self.chat = [{name: row[name] for name in KEPT if name in row} for row in view]

    def write_system_prompt(self):
        """Hermes writes it for a new chat and after a compaction, beside the messages. The plugin's section must be in it."""
        self.prompt = self.hermes.section({"session_id": self.session}) if self.hermes.section else ""

    def read_prompt(self):
        """What the model is sent: the section, the newest messages word for word, and a summary as soon as an older one is missing."""
        said, here = [content for _, content, _ in self.said[int(self.session[-5:]):]], set()
        for row in self.view:
            text, known = row["content"], [self.said[int(number)][1] for number in re.findall(r"(?:^|\n\n)(\d{5}) ", row["content"])]
            here.update(content for content in known if content in text)  # joined messages stand in one row
            for content in known:
                text = text.replace(content, "", 1)
            here |= {text} if text.strip() else set()
        self.note("section in the prompt", "lcm_recall" in self.prompt)
        self.note("the prompt", here.issuperset(said[-2:]) and (here.issuperset(said) or not here.issubset(said)))

    def say(self, role, tokens, fact=None, **more):
        content = people.padded(f"{len(self.said):05d} {fact.text if fact else ''} ", tokens).strip()  # as Hermes reads it back
        row = {"role": role, "content": content, "message_uid": f"uid-{len(self.said):05d}", "timestamp": self.clock.now, **more}
        sent = self.size() if role == "assistant" else 0  # what the provider was sent: the answer isn't in it (agent/turn_usage.py)
        self.view, self.chat = [*self.view, row], [*self.chat, dict(row)]
        self.said.append([role, content, self.clock.now])
        if role == "assistant":  # the provider's own count, as Hermes passes it on after each answer
            self.engine.update_from_response({"prompt_tokens": sent, "completion_tokens": tokens, "total_tokens": sent + tokens})

    def compress(self, tokens):
        """One compaction, and what Hermes does with its list (agent/conversation_compression.py: _commit_compaction, _finish_compaction_boundary)."""
        self.clock.sleep(SETUP)
        self.compactions += 1
        before, after = self.view, self.engine.compress(self.view, current_tokens=tokens)
        done = after != before
        self.note("compaction", done)
        if done:
            self.engine.on_session_end(self.session, before)
            self.store_chat(after)
            self.view = joined(after)
            self.engine.on_session_start(self.session, boundary_reason="compression", old_session_id=self.session, platform="telegram",
                                         conversation_id=self.conversation)
            self.engine.last_prompt_tokens, self.engine.last_completion_tokens, self.engine.awaiting_real_usage_after_compression = -1, 0, True
            self.write_system_prompt()
        if self.upgrading and self.compactions == 1:
            self.read_upgrade("after one compaction")

    def start_of_turn(self):
        """Up to three compactions, as long as each one made progress (agent/turn_context_compaction.py)."""
        tokens = self.size()
        if not self.engine.should_compress(tokens):
            if self.engine.should_compress_preflight(self.view):
                self.compress(tokens)
            return
        for _ in range(3):
            before = tokens
            self.compress(tokens)
            tokens = self.size()
            if tokens >= before * 0.95 or not self.engine.should_compress(tokens):
                return

    def after_tools(self, tries):
        """One compaction after a tool step, at most three in a turn (agent/turn_preflight.py)."""
        tokens = self.size()
        if tries < 3 and not getattr(self.engine, "awaiting_real_usage_after_compression", False) and self.engine.should_compress(tokens):
            self.compress(tokens)
            return tries + 1
        return tries

    def turn(self, turn):
        if turn.new:
            if not self.idle():
                self.engine.on_session_end(self.session, self.view)
            self.open_chat()
            self.note("new chat")
        elif self.idle():
            self.new_agent()
        else:
            self.load_chat()
        self.say("user", turn.sizes[0], turn.fact)
        with closing(sqlite3.connect(self.folder / "home" / "state.db")) as db:  # only now: a new chat has no message yet when its first agent is made
            db.execute("INSERT INTO messages (session_id, role) VALUES (?, 'user')", (self.session,))
            db.commit()
        self.start_of_turn()
        names = {"session_id": self.session, "turn_id": str(len(self.said)), "platform": "telegram", "user_message": self.said[-1][1]}
        self.hermes.hooks["pre_llm_call"](**names, conversation_history=list(self.view), is_first_turn=len(self.view) == 1)
        self.read_prompt()
        tries = 0
        for number, tokens in enumerate(turn.sizes[1:-1]):
            self.clock.sleep(STEP)
            call = f"call-{len(self.said)}"
            self.say("assistant", 30, tool_calls=[{"id": call, "type": "function", "function": {
                "name": "read_file", "arguments": json.dumps({"path": f"notes-{number}.txt"})}}])
            self.say("tool", tokens, tool_call_id=call)
            tries = self.after_tools(tries)
        self.clock.sleep(REPLY)
        self.say("assistant", turn.sizes[-1])
        self.hermes.hooks["post_llm_call"](**names, assistant_response=self.said[-1][1], conversation_history=list(self.view))
        self.engine.on_turn_complete([dict(row) for row in self.view], usage=None, turn_id=names["turn_id"], failed=False, interrupted=False)
        self.active = self.clock.now

    # ---- what the person gets
    def ask(self):
        """The facts that ``lcm_recent`` gives for a day, against the person's own calendar.

        A person who doesn't ask is only read here: the answer must not start the work that a real question starts.
        """
        active = self.active
        if self.idle():
            self.new_agent()
        with closing(sqlite3.connect(self.database)) as db:
            for ready, over in self.periods(db).values():
                self.on_time = [self.on_time[0] + ready, self.on_time[1] + over]
        if not self.cell.asks:
            self.engine._schedule_rollup_maintenance = lambda *_, **__: None
        try:
            self.read_days()
        finally:
            vars(self.engine).pop("_schedule_rollup_maintenance", None)
            self.active = self.clock.now if self.cell.asks else active  # reading isn't a message: it keeps no agent alive
        if datetime.fromtimestamp(self.clock.now, self.zone).hour == 13:
            self.search()

    def read_upgrade(self, when):
        """Read the exact windows and catch facts from the wrong day, including in last week."""
        today = self.day(self.clock.now)
        monday = today - timedelta(days=today.weekday() + 7)
        year, week, _ = monday.isocalendar()
        facts = {match[0]: self.day(at) for role, content, at in self.said
                 if role == "user" and (match := people.FACT.search(content))}
        reads = self.upgrade[when] = {}
        for period, first, last in (
            ("today", today, today), ("yesterday", today - timedelta(days=1), today - timedelta(days=1)),
            (f"week:{year}-W{week:02d}", monday, monday + timedelta(days=6)),
        ):
            text, answer = self.tool("lcm_recent", period=period)
            shown = set(people.FACT.findall(text))
            due = {fact for fact, day in facts.items() if first <= day <= last}
            expected = (self.midnight((first - people.FIRST_DAY.date()).days),
                        self.midnight((last - people.FIRST_DAY.date()).days + 1))
            window = tuple(datetime.fromisoformat(answer["window"][edge]).timestamp() for edge in ("start", "end"))
            reads[period] = {"right window": window == expected, "found": len(shown & due),
                             "due": len(due), "other": sorted(shown - due)}

    def read_days(self):
        now, today = self.clock.now, self.day(self.clock.now)
        facts = {turn.fact.text: turn.fact.day for turn in people.turns(self.cell) if turn.fact and turn.fact.at <= now}
        ago, monday, last = (lambda days: today - timedelta(days=days)), today - timedelta(days=today.weekday() + 7), today.replace(day=1) - timedelta(days=1)
        year, week, _ = monday.isocalendar()
        for name, period, first, last in (
                ("today", "today", today, today), ("yesterday", "yesterday", ago(1), ago(1)), ("a date", f"date:{ago(5)}", ago(5), ago(5)),
                ("7 days", "7d", ago(6), today), ("30 days", "30d", ago(29), today),
                ("last week", f"week:{year}-W{week:02d}", monday, monday + timedelta(days=6)), ("last month", f"month:{last:%Y-%m}", last.replace(day=1), last)):
            text, answer = self.tool("lcm_recent", period=period)
            at_once = set(people.FACT.findall(text)) & facts.keys()
            due = {fact for fact, day in facts.items() if first <= day <= last}
            long = name in ("30 days", "last week", "last month")  # nobody opens every message of a month: only the answer itself counts
            shown = at_once if long else at_once | set(people.FACT.findall(self.rest(answer))) & facts.keys()
            self.note(f"lcm_recent: {name}", len(shown & due), len(due))
            if not long:
                self.at_once += len(at_once & due)
                self.of_another_day += bool(shown - due)
            if period == "today":
                zone = ZoneInfo(answer.get("time_zone", "UTC"))
                self.note("the tools' date", datetime.fromisoformat(answer["window"]["start"]).astimezone(zone).date() == today)
        told = {people.FACT.search(content)[0] for role, content, _ in self.said[int(self.session[-5:]):] if role == "user" and people.FACT.search(content)}
        self.note("facts in the prompt", len(told & set(people.FACT.findall("\n".join(row["content"] for row in self.view)))), len(told))

    def rest(self, answer):
        """The messages an answer only points at, fetched as it says (an agent's second step)."""
        texts = []
        for section in answer.get("sections", []):
            left = section.get("uncovered") or {}
            for hint in left.get("load_rest", []):
                args = {name: hint[name] for name in ("session_id", "time_from", "time_to")}
                for _ in range(20):
                    text, page = self.tool("lcm_load_session", **args, max_content_chars=200, limit=50)
                    texts.append(text)
                    if not page.get("next_cursor"):
                        break
                    args["after_store_id"] = page["next_cursor"]
            if not left.get("load_rest"):
                texts += [self.tool("lcm_expand", store_id=store_id, max_tokens=200)[0] for store_id in left.get("store_ids", [])]
        return "\n".join(texts)

    def search(self):
        """Up to 10 facts and 5 answers of the agent, five days old or older: found by their words, and opened from what the search gave."""
        def some(old, most):
            return old[::max(1, -(-len(old) // most))]

        before = self.clock.now - 5 * 86400
        for fact in some([turn.fact for turn in people.turns(self.cell) if turn.fact and turn.at < before], 10):
            grep, hits = self.tool("lcm_grep", query=fact.name)
            question = f"What is the {fact.text[4:].split(' of ')[0]} of {fact.name}?"
            recall, others = self.tool("lcm_recall", query=question)
            self.note("lcm_grep", fact.text in grep or fact.name in grep and fact.text[-5:] in grep)
            self.note("lcm_recall", fact.text in recall)
            self.note("lcm_expand_query", fact.text in self.tool("lcm_expand_query", prompt=question, query=fact.name, output="evidence")[0])
            for place, name in (("store_id", "a message is opened"), ("node_id", "a summary is opened")):
                hit = next((hit for hit in [*hits.get("results", []), *others.get("hits", [])] if hit.get(place)), {})
                self.note(name, hit and fact.text in self.tool("lcm_expand", **{place: hit[place]})[0])
                if place == "store_id":  # the chat around that message, mostly another one than the open chat
                    self.note("a chat is opened", hit and fact.text in self.tool("lcm_load_session", session_id=hit.get("session_id"), anchor_store_id=hit[place])[0])
            self.note("lcm_describe", hit and self.tool("lcm_describe", node_id=hit["node_id"])[1].get("node_id") == hit["node_id"])  # the last hit is the summary
        for content in some([content for role, content, when in self.said if role == "assistant" and when < before], 5):
            hits = self.tool("lcm_grep", query=content[:5])[1].get("results", [])
            self.note("lcm_grep: an answer", any(hit.get("role") == "assistant" and content[:5] in json.dumps(hit) for hit in hits))

    def stored(self, db):
        """Every message once, word for word."""
        rows = Counter(db.execute("SELECT role, content FROM messages").fetchall())
        said = Counter((role, content) for role, content, _ in self.said)
        for role, content, when in self.said:
            self.note("messages stored once", rows[role, content] == said[role, content], day=self.day(when))
        return {"said": len(self.said), "lost": sum((said - rows).values()), "extra": sum((rows - said).values())}

    def periods(self, db, facts=False):
        """Days, weeks and months with a text, of those that are over and hold a message (in the zone the store counts in).

        ``facts``: the facts that stand in those texts, of all that were told in those days, weeks and months."""
        note = db.execute("SELECT value FROM metadata WHERE key = 'rollup_time_zone'").fetchone()
        zone = ZoneInfo(note[0] if note else "UTC")
        starts = {"day": lambda day: day, "week": lambda day: day - timedelta(days=day.weekday()), "month": lambda day: day.replace(day=1)}
        texts = {(kind, date.fromisoformat(start)): text for kind, start, text in db.execute(
            "SELECT period_kind, period_start, summary FROM lcm_rollups WHERE status = 'ready' AND trim(coalesce(summary, '')) != ''")}
        spoken, found = {datetime.fromtimestamp(when, zone).date() for *_, when in self.said}, {}
        for kind, start in starts.items():
            over = {start(day) for day in spoken} - {start(datetime.fromtimestamp(self.clock.now, zone).date())}
            if facts:
                told = [(people.FACT.search(content), start(datetime.fromtimestamp(when, zone).date())) for role, content, when in self.said if role == "user"]
                good = [fact[0] in texts.get((kind, begin), "") for fact, begin in told if fact and begin in over]
            else:
                good = [(kind, begin) in texts for begin in over]
            found[kind] = [sum(good), len(good)]
        return found

    def play(self):
        plan = [(turn.at, 0, self.turn, (turn,)) for turn in people.turns(self.cell)] + [(at, 1, self.ask, ()) for at in people.questions(self.cell)]
        if self.upgrading:
            self.clock.sleep_until(self.begin + 30)
            self.read_upgrade("first minute")
            plan.append((self.begin + 7 * 86400 + 30, 1, self.read_upgrade, ("a week later",)))
        for at, _, act, args in sorted((step for step in plan if self.begin <= step[0] < self.end), key=lambda step: step[:2]):
            faulthandler.dump_traceback_later(300, exit=True)  # a worker that waits for something real would stop the clock for good
            self.clock.sleep_until(at)
            act(*args)
        self.clock.sleep_until(self.end - 60)
        if not self.idle():  # a stop or restart ends each chat whose agent is still there (gateway/run_shutdown.py: _stop_finalize_agents_and_adapters)
            self.engine.on_session_end(self.session, self.view)
        result = {"at once": self.at_once, "of another day": self.of_another_day, "on time": self.on_time,
                  "calls": dict(self.model.calls), "compactions": self.compactions, "busy": round(self.model.busy), "used": self.used,
                  "upgrade": self.upgrade}
        with closing(sqlite3.connect(self.database)) as db:
            result |= {"stored": self.stored(db), "periods": self.periods(db), "facts": self.periods(db, facts=True)}
            for kind, built in db.execute("SELECT period_kind, built_at FROM lcm_rollups WHERE status = 'ready'"):
                self.note(f"text of a {kind}", day=datetime.fromisoformat(built).astimezone(self.zone).date())
        (self.folder / "said.json").write_text(json.dumps(self.said))
        (self.folder / "chat.json").write_text(json.dumps([self.session, self.chat, self.prompt]))
        return result | {"errors": dict(self.log.errors), "broken": self.model.broken}


def main():
    name, tree, folder, stretch = sys.argv[1:]
    folder = Path(folder)
    month = Month(people.CELLS[name], Path(tree), folder, int(stretch))
    result = month.play()
    (folder / f"result-{stretch}.json").write_text(json.dumps(result))
    sys.stdout.flush()
    os._exit(0)  # the workers wait on the made-up clock


if __name__ == "__main__":
    main()
