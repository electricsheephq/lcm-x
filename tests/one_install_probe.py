"""One process of the made-up life in ``test_real_host_one_install.py``: a real Hermes with LCM-X as it is after the install.

Hermes loads the plugin, builds its agents, runs the turns and the tools and keeps its own database. Three things are made
up: the chat, the clock, and what lies behind the network. The chat model is a script. The summary model forgets
everything on purpose, so an answer can only come from the stored messages. All it keeps is the numbers of the turns it was
given (``[A07]``): they answer nothing, but show which talk a summary tells of. The model for search by meaning (``fastembed``
below) puts texts near each other that share words, as a real one does, and knows two groups of words that mean the same.
So this shows that the way is connected, not how good a real model is.
"""
from __future__ import annotations

import contextlib
import datetime as _datetime
import functools
import importlib
import importlib.machinery
import json
import logging
import os
from pathlib import Path
import random
import re
import sqlite3
import sys
import time
import types
import zlib
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
WINDOW = 64_000  # the smallest window Hermes takes
CHAT, OTHER, LAST = "chat-garden", "chat-party", "chat-later"
BRANCH, SIDE = "chat-garden-branch", "chat-later-branch"  # what /branch --here makes of CHAT, and /branch of LAST
MAIN_KEY, TOPIC_KEY = "agent:main:telegram:dm:777", "agent:main:telegram:dm:777:9001"  # the gateway's names for the place where
# the person writes, which LCM-X takes as the conversation: all chats share the first one, only SIDE has a topic of its own

OLD = "About the summer party: we hold it in the courtyard of the old mill. Please keep that in mind."
NEW = "About the summer party: we changed our mind. We hold it in the boathouse at the lake."
FIRST = "Before anything else: the spare key hangs behind the blue watering can."
VET = "The vet says Bruno may only have boiled rice and chicken for the next ten days."
VALVE = "valve 7731 pressure 4.2 bar, checked by hand"
SMALL_TALK = ((CHAT, "A", 45), (CHAT, "B", 2), (OTHER, "C", 30), (CHAT, "D", 1))  # chat, name, turns
SECRET_LINE = 2_345  # of 4,000: far from the start and the end that Hermes and LCM-X show
FURTHER_ON = "valve 7751 pressure 3.9 bar"  # twenty lines below: no search result shows it, only the opened output
PLUMBER = "The plumber comes on Tuesday at eight."  # said on Monday the 16th; read as said on the 19th it is a week later
SUMMARY = "[Expand for details:"  # stands in every summary that LCM-X puts into the list
TURN = re.compile(r"\[([A-Z])\d\d\]")  # the number at the start of every turn of small talk
WORDS = ("amber", "birch", "cedar", "delta", "elm", "fjord", "gravel", "heather", "island", "juniper", "kettle", "linen",
         "marble", "nutmeg", "orchard", "pebble", "quartz", "ribbon", "saddle", "timber", "umber", "velvet", "willow")


def start_clock(at: float) -> None:
    """Every reader of the time gets the made-up day. It runs on from there at normal speed."""
    real_time, real = time.time, _datetime.datetime
    shift = at - real_time()

    class Kind(type):  # only the clock itself stands for every datetime, not the classes that Hermes derives from it
        def __instancecheck__(cls, value: object) -> bool:
            return isinstance(value, real) if cls is Clock else type.__instancecheck__(cls, value)

        def __subclasscheck__(cls, other: type) -> bool:
            return issubclass(other, real) if cls is Clock else type.__subclasscheck__(cls, other)

    class Clock(real, metaclass=Kind):
        def __new__(cls, *args: Any, **kwargs: Any) -> Any:
            return real(*args, **kwargs) if cls is Clock else real.__new__(cls, *args, **kwargs)

        @classmethod
        def now(cls, tz: Any = None) -> Any:
            return cls.fromtimestamp(time.time(), tz)

        @classmethod
        def utcnow(cls) -> Any:
            return cls.fromtimestamp(time.time(), _datetime.timezone.utc).replace(tzinfo=None)

        @classmethod
        def today(cls) -> Any:
            return cls.now()

    time.time = lambda: real_time() + shift
    time.time_ns = lambda: int(time.time() * 1e9)
    _datetime.datetime = Clock  # type: ignore[misc]


def install_word_model() -> None:
    """``fastembed`` as the companion plugin installs it: every word has a place of its own, two groups share one."""
    groups = [{"dog", "vet", "bruno", "puppy", "pet"}, {"eat", "food", "feed", "diet", "meal", "rice", "chicken"}]

    class TextEmbedding:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def embed(self, texts: Any) -> list[list[float]]:
            out = []
            for text in texts:
                words = [word.strip(".,:;?!'\"").lower() for word in str(text).split()]
                vector = [float(sum(word in group for word in words)) for group in groups] + [0.0] * 382
                for word in words:
                    vector[2 + zlib.crc32(word.encode()) % 382] += 0.5
                size = sum(value * value for value in vector) ** 0.5 or 1.0
                out.append([value / size for value in vector])
            return out

        query_embed = embed

    module = types.ModuleType("fastembed")
    module.__spec__ = importlib.machinery.ModuleSpec("fastembed", None)
    module.TextEmbedding = TextEmbedding  # type: ignore[attr-defined]
    sys.modules["fastembed"] = module


def size(messages: list[dict[str, Any]]) -> int:
    """About as many tokens as Hermes counts."""
    return sum(len(json.dumps(message, default=str)) for message in messages) // 4


def talk_in(text: str) -> str:
    """Which small talk a text tells of: "AB" when it names turns of A and of B."""
    return "".join(sorted(set(TURN.findall(text))))


def talk(tag: str, number: int) -> tuple[str, str]:
    """A turn about nothing: long enough that a day of it fills the window more than once. In A the agent gives the same answer
    every time, as it often does ("Done."): then the first message that a compaction keeps also stands among the summarised ones,
    and only the position tells them apart when the person comes back to this chat (#1250)."""
    rng = random.Random(f"{tag}-{number}")
    asked = f"[{tag}{number:02d}] " + " ".join(rng.choices(WORDS, k=60))
    if tag == "A":
        return asked, "Noted. " + " ".join(random.Random(tag).choices(WORDS, k=1_100))
    return asked, f"[{tag}{number:02d}] noted. " + " ".join(rng.choices(WORDS, k=1_100))


class Life:
    def __init__(self, home: Path) -> None:
        self.home, self.sent, self.compactions = home, [], []
        self.answered, self.refused, self.largest = 0, [], 0
        self.answer: Any = None  # what the script says next: a text, or a tool call and then a text
        fake = importlib.import_module("bench.instruments.reliability.fake_provider")
        self.nonce = fake.NONCE
        self.provider = fake.FakeProvider(home / "provider.jsonl", main=self.reply)
        other = self.provider.reply_for
        self.provider.reply_for = lambda role, messages: self.forget(messages) if role == "aux" else other(role, messages)
        self.provider.start()
        route = f"provider: custom\n    base_url: {self.provider.base_url}\n    api_key: made-up\n"
        (home / "config.yaml").write_text(
            "plugins:\n  enabled: [hermes-lcm-x]\ncontext:\n  engine: lcm-x\n"
            f"model:\n  default: rel/main\n  provider: custom\n  base_url: {self.provider.base_url}\n  api_key: made-up\n"
            f"  context_length: {WINDOW}\n"
            f"auxiliary:\n  compression:\n    {route}    model: rel/aux\n  title_generation:\n    {route}    model: rel/aux-title\n",
            encoding="utf-8")
        importlib.import_module("hermes_cli.plugins").discover_plugins(force=True)
        self.gateway = importlib.import_module("gateway.run")
        self.db = importlib.import_module("hermes_state").SessionDB(db_path=home / "state.db")
        self.agent: Any = None
        self.history: list[dict[str, Any]] = []

    def forget(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        asked = "\n".join(str(m.get("content") or "") for m in messages)
        turns = " ".join(sorted({turn[0] for turn in TURN.finditer(asked)}))
        body = f"The person and the agent talked about this and that. {turns}\nExpand for details about: small talk"
        nonce = self.nonce.search(asked)
        return {"content": f'<lcm-summary nonce="{nonce[1]}">\n{body}\n</lcm-summary>' if nonce else body}

    def reply(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        self.sent, self.largest = messages, max(self.largest, size(messages))
        if isinstance(self.answer, dict) and messages[-1]["role"] != "tool":
            return {"tool_calls": [{"id": f"call_{len(messages)}_{time.time_ns()}", "name": self.answer["name"],
                                    "arguments": json.dumps(self.answer["args"])}]}
        return {"content": self.answer if isinstance(self.answer, str) else "Done."}

    def open(self, session: str) -> None:
        """Hermes' gateway builds a new agent for a new chat, for one that is gone back to and after a restart. It hands a
        loaded chat over without the times of answers and tool results."""
        rows = self.db.get_messages_as_conversation(session, repair_alternation=True) if self.db.get_session(session) else []
        self.history = self.gateway._build_gateway_agent_history(rows)[0]
        self.agent = importlib.import_module("run_agent").AIAgent(
            api_key="made-up", base_url=self.provider.base_url, model="rel/main", provider="custom", quiet_mode=True,
            session_db=self.db, session_id=session, skip_context_files=True, skip_memory=True, platform="telegram",
            gateway_session_key=TOPIC_KEY if session == SIDE else MAIN_KEY,
            enabled_toolsets=["file", "context_engine"])
        self.agent.tool_delay, self.agent.save_trajectories = 0, False
        engine = self.agent.context_compressor
        assert engine.name == "lcm-x", (
            f"Hermes did not load LCM-X but {engine.name}: it leaves out a plugin that takes more than 10 seconds to load")
        compress = engine.compress

        @functools.wraps(compress)  # Hermes hands over only the arguments that it sees in the signature
        def counted(*args: Any, **kwargs: Any) -> Any:
            before = list(args[0] if args else kwargs["messages"])
            result = compress(*args, **kwargs)
            self.compactions.append([self.agent.session_id, engine._last_compression_status, engine._last_compression_noop_reason,
                                     self.answered, len(before), size(before), len(result), size(result)])
            return result

        engine.compress = counted

    def leave(self) -> None:
        """What Hermes' gateway does with the agent of a chat at /new and when it stops: LCM-X is told that the chat ends."""
        self.agent.shutdown_memory_provider(self.history)
        self.agent.close()

    def switch(self) -> None:
        """What it does at /resume of another chat and at /branch --here (``_evict_cached_agent``): LCM-X is told nothing."""
        self.agent.release_clients()

    def branch(self, chat: str, new: str) -> dict[str, Any]:
        """/branch as Hermes' gateway does it (``_handle_branch_command``), with its own reading and copying: a new session
        that names the first one, and the list as the model reads it, summaries included, as new rows. LCM-X is told nothing."""
        copy = importlib.import_module("gateway.slash_commands_session")._branch_message
        kind = importlib.import_module("persistence.conversation.sessions").SessionLineageKind.BRANCH  # writes `_branched_from`
        rows = self.db.get_messages_as_conversation(chat, repair_alternation=True)
        self.db.create_session(new, "telegram", model="rel/main", parent_session_id=chat, lineage_kind=kind,
                               session_key=TOPIC_KEY if new == SIDE else MAIN_KEY,
                               system_prompt=self.db.get_session(chat).get("system_prompt"))
        self.db._store.messages.append_batch(new, [copy(row) for row in rows], chunk_rows=500)
        texts = {True: "", False: ""}
        for row in rows:
            texts[SUMMARY in str(row.get("content"))] += str(row.get("content"))
        return {"summaries": talk_in(texts[True]), "messages": talk_in(texts[False]),
                "turns": sorted({turn[0] for turn in TURN.finditer(texts[False])})}

    def say(self, text: str, answer: Any = "All right.") -> str | None:
        """One turn. Returns what the tool gave back, if the script called one. After a refused turn the person goes on."""
        self.answer = answer
        result = self.agent.run_conversation(user_message=text, conversation_history=self.history,
                                             task_id=self.agent.session_id, persist_user_message=text)
        if result.get("error"):
            self.refused.append([self.agent.session_id, self.answered, text[:40], str(result["error"])[:300]])
            return None
        self.answered += 1
        self.history = result["messages"]
        given = [m for m in self.history if m.get("role") == "tool"] if isinstance(answer, dict) else []
        return str(given[-1]["content"]) if given else None

    def small_talk(self, tag: str) -> None:
        for number in range(next(turns for _, name, turns in SMALL_TALK if name == tag)):
            self.say(*talk(tag, number))

    def talk_until(self, tag: str, done: Callable[[], bool], most: int = 45) -> int:
        """Returns how many turns were said."""
        for number in range(most):
            self.say(*talk(tag, number))
            if done():
                return number + 1
        return most

    def ask(self, text: str, name: str, **args: Any) -> Any:
        given = self.say(text, {"name": name, "args": args})
        try:
            return json.loads(given or "")
        except ValueError:
            return {"not json": given}

    def vectors_ready(self, seconds: float = 120.0) -> bool:
        """The person comes back later: by then the background has read every message for the search by meaning, and its
        last pass has noted that nothing remains (LCM-X goes by that note, not by the messages)."""
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            with contextlib.closing(sqlite3.connect(self.home / "lcm.db")) as db, contextlib.suppress(sqlite3.OperationalError):
                if not db.execute("SELECT 1 FROM messages m WHERE role IN ('user', 'assistant') AND trim(content) != '' AND NOT "
                                  "EXISTS (SELECT 1 FROM lcm_chunk_meta c WHERE c.store_id = m.store_id) LIMIT 1").fetchone():
                    notes = db.execute("SELECT value FROM metadata WHERE key LIKE 'embedding_catchup:%'").fetchall()
                    if notes and not any(json.loads(note).get("remaining") for note, in notes):
                        return True
            time.sleep(0.25)
        return False

    def day_ready(self, chat: str, day: str, seconds: float = 120.0) -> bool:
        """The background has written the summary of a day that is over."""
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            with contextlib.closing(sqlite3.connect(self.home / "lcm.db")) as db, contextlib.suppress(sqlite3.OperationalError):
                if db.execute("SELECT 1 FROM lcm_rollups WHERE scope = ? AND period_kind = 'day' AND period_start = ? "
                              "AND status = 'ready'", (chat, day)).fetchone():
                    return True
            time.sleep(0.25)
        return False

    def stored(self) -> list[tuple[str, str, str]]:
        with contextlib.closing(sqlite3.connect(self.home / "lcm.db")) as db:
            return db.execute("SELECT session_id, role, content FROM messages ORDER BY store_id").fetchall()


def first_day(life: Life) -> dict[str, Any]:
    listing = life.home.parent / "valves.txt"
    listing.write_text("".join(f"valve {5_386 + n} pressure 3.9 bar, no remark\n" if n != SECRET_LINE else VALVE + "\n"
                               for n in range(4_000)), encoding="utf-8")
    life.open(CHAT)
    life.say(FIRST)
    life.say(OLD)
    life.say(VET)
    life.say("Please read the list of the valves.", {"name": "read_file", "args": {"path": str(listing), "limit": 1_500, "offset": 1_501}})
    life.small_talk("A")
    ready = life.vectors_ready()
    life.leave()
    return {"vectors": ready}


def second_day(life: Life) -> dict[str, Any]:
    life.open(CHAT)
    life.small_talk("B")
    life.leave()
    life.open(OTHER)  # /new
    life.say("Good morning, a new subject.")
    new_chat = json.dumps(life.sent)
    life.say(NEW)
    life.small_talk("C")
    life.switch()
    life.open(CHAT)  # /resume
    life.small_talk("D")
    back = json.dumps(life.sent)
    answers = {"before": life.ask("Where does the spare key hang?", "lcm_grep", query="spare key")}
    ready = life.vectors_ready()
    life.leave()
    return {"new_chat": new_chat, "back": back, "answers": answers, "vectors": ready}


def last_day(life: Life) -> dict[str, Any]:
    life.open(LAST)
    answers = {
        "words": life.ask("Where does the spare key hang?", "lcm_recall", query="spare key"),
        "meaning": life.ask("What food is allowed for our dog?", "lcm_recall", query="What food is allowed for our dog?"),
        "meaning by words": life.ask("And once more by the words only?", "lcm_grep", query="food allowed our dog", session_scope="all"),
        "decision": life.ask("Where is the summer party?", "lcm_recall", query="Where is the summer party?"),
        "output": life.ask("What was the pressure of valve 7731?", "lcm_grep", query="valve 7731 pressure", session_scope="all"),
    }
    saved = next((hit for hit in answers["output"].get("results") or [] if hit.get("type") == "externalized"), None)
    if saved:
        answers["output opened"] = life.ask("Open it there, please.", "lcm_expand", externalized_ref=saved["ref"],
                                            session_id=saved.get("session_id") or CHAT, content_offset=saved["byte_position"])
    ready = life.vectors_ready()
    answers["meaning later"] = life.ask("Once more: what food is allowed for our dog?", "lcm_recall",
                                        query="What food is allowed for our dog?")
    life.say("When does the plumber come?", PLUMBER)
    life.leave()
    return {"answers": answers, "rows": life.stored(), "vectors": ready}


def branch_day(life: Life) -> dict[str, Any]:
    """A long talk in the first chat, until its list holds the summaries and else only messages of this day. So all older
    talk that the branch gets is in the copied summaries. Then /branch --here, and the talk goes on there until it is
    compacted. Before that, /branch opens a topic of its own for the chat of the day before; its agent stays until the evening."""
    life.branch(LAST, SIDE)
    life.open(SIDE)
    life.say("Thank you, that is all for today.")
    side = life.agent, life.history
    life.open(CHAT)  # /resume
    first = talk("E", 0)[0]
    said = {"E": life.talk_until("E", lambda: not any(first in str(m.get("content")) and SUMMARY not in str(m.get("content")) for m in life.history))}
    copied = life.branch(CHAT, BRANCH)
    life.switch()
    life.open(BRANCH)
    said["F"] = life.talk_until("F", lambda: any(chat == BRANCH and status == "compacted" for chat, status, *_ in life.compactions))
    knows = talk_in("".join(str(m.get("content")) for m in life.history))
    life.leave()
    life.agent, life.history = side
    life.leave()
    return {"copied": copied, "knows": knows, "said": said}


def day_after(life: Life) -> dict[str, Any]:
    life.open(BRANCH)
    life.say("Good morning, here I am again.")
    ready = life.day_ready(BRANCH, "2026-11-19")
    answers = {
        "branch day": life.ask("What did we talk about on Thursday?", "lcm_recent", period="date:2026-11-19"),
    }
    vectors = life.vectors_ready()  # right after another question the search by meaning can be off
    answers["plumber"] = life.ask("Which Tuesday was that?", "lcm_recall", query="plumber Tuesday")
    life.leave()
    return {"answers": answers, "day ready": ready, "vectors": vectors, "rows": life.stored()}


def main() -> None:
    day, at, out = sys.argv[1], float(sys.argv[2]), Path(sys.argv[3])
    start_clock(at)
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, os.getcwd())  # Hermes' package `tools` goes before LCM-X's tools.py
    install_word_model()
    home = Path(os.environ["HERMES_HOME"])
    log = logging.FileHandler(home / "compaction.log", encoding="utf-8")
    log.addFilter(lambda record: record.levelno >= logging.INFO and any(
        word in record.getMessage().lower() for word in ("compact", "compress", "survival", "fresh-tail", "overflow")))
    logging.getLogger().addHandler(log)
    logging.getLogger().setLevel(logging.INFO)
    importlib.import_module("bench.instruments.reliability.probe").guard_sockets(local_ok=True)
    life = Life(home)
    try:
        result = {"first": first_day, "second": second_day, "last": last_day, "branch": branch_day, "after": day_after}[day](life)
        out.write_text(json.dumps({**result, "compactions": life.compactions, "answered": life.answered,
                                    "refused": life.refused, "largest": life.largest}), encoding="utf-8")
    finally:
        life.provider.stop()


if __name__ == "__main__":
    main()
