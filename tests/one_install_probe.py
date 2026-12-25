"""One process of the made-up life in ``test_real_host_one_install.py``: a real Hermes with LCM-X as it is after the install.

Hermes loads the plugin, builds its agents, runs the turns and the tools and keeps its own database. Three things are made
up: the chat, the clock, and what lies behind the network. The chat model is a script. The summary model forgets
everything on purpose, so an answer can only come from the stored messages. The model for search by meaning (``fastembed``
below) puts texts near each other that share words, as a real one does, and knows two groups of words that mean the same.
So this shows that the way is connected, not how good a real model is.
"""
from __future__ import annotations

import contextlib
import datetime as _datetime
import importlib
import importlib.machinery
import json
import logging
import os
from pathlib import Path
import random
import sqlite3
import sys
import time
import types
import zlib
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WINDOW = 64_000  # the smallest window Hermes takes
CHAT, OTHER, LAST = "chat-garden", "chat-party", "chat-later"

OLD = "About the summer party: we hold it in the courtyard of the old mill. Please keep that in mind."
NEW = "About the summer party: we changed our mind. We hold it in the boathouse at the lake."
FIRST = "Before anything else: the spare key hangs behind the blue watering can."
VET = "The vet says Bruno may only have boiled rice and chicken for the next ten days."
VALVE = "valve 7731 pressure 4.2 bar, checked by hand"
SMALL_TALK = ((CHAT, "A", 45), (CHAT, "B", 2), (OTHER, "C", 30), (CHAT, "D", 1))  # chat, name, turns
SECRET_LINE = 2_345  # of 4,000: far from the start and the end that Hermes and LCM-X show
FURTHER_ON = "valve 7751 pressure 3.9 bar"  # twenty lines below: no search result shows it, only the opened output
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


def talk(tag: str, number: int) -> tuple[str, str]:
    """A turn about nothing: long enough that a day of it fills the window more than once."""
    rng = random.Random(f"{tag}-{number}")
    return (f"[{tag}{number:02d}] " + " ".join(rng.choices(WORDS, k=60)),
            f"[{tag}{number:02d}] noted. " + " ".join(rng.choices(WORDS, k=1_100)))


class Life:
    def __init__(self, home: Path) -> None:
        self.home, self.sent, self.compactions = home, [], []
        self.answered, self.refused = 0, []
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
        self.db = importlib.import_module("hermes_state").SessionDB(db_path=home / "state.db")
        self.agent: Any = None
        self.history: list[dict[str, Any]] = []

    def forget(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        body = "The person and the agent talked about this and that.\nExpand for details about: small talk"
        nonce = self.nonce.search("\n".join(str(m.get("content") or "") for m in messages))
        return {"content": f'<lcm-summary nonce="{nonce[1]}">\n{body}\n</lcm-summary>' if nonce else body}

    def reply(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        self.sent = messages
        if isinstance(self.answer, dict) and messages[-1]["role"] != "tool":
            return {"tool_calls": [{"id": f"call_{len(messages)}_{time.time_ns()}", "name": self.answer["name"],
                                    "arguments": json.dumps(self.answer["args"])}]}
        return {"content": self.answer if isinstance(self.answer, str) else "Done."}

    def open(self, session: str) -> None:
        """Hermes' gateway builds a new agent for a new chat, for one that is gone back to and after a restart."""
        self.history = self.db.get_messages_as_conversation(session, repair_alternation=True) if self.db.get_session(session) else []
        self.agent = importlib.import_module("run_agent").AIAgent(
            api_key="made-up", base_url=self.provider.base_url, model="rel/main", provider="custom", quiet_mode=True,
            session_db=self.db, session_id=session, skip_context_files=True, skip_memory=True, platform="telegram",
            enabled_toolsets=["file", "context_engine"])
        self.agent.tool_delay, self.agent.save_trajectories = 0, False
        engine = self.agent.context_compressor
        assert engine.name == "lcm-x", f"Hermes did not load LCM-X but {engine.name}"
        compress = engine.compress

        def counted(*args: Any, **kwargs: Any) -> Any:
            before = list(args[0] if args else kwargs["messages"])
            result = compress(*args, **kwargs)
            self.compactions.append([self.agent.session_id, engine._last_compression_status, engine._last_compression_noop_reason,
                                     self.answered, len(before), size(before), len(result), size(result)])
            return result

        engine.compress = counted

    def leave(self) -> None:
        """What Hermes' gateway does with the agent of a chat at /new, at /resume of another one, and when it stops."""
        self.agent.shutdown_memory_provider(self.history)
        self.agent.close()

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

    def ask(self, text: str, name: str, **args: Any) -> Any:
        given = self.say(text, {"name": name, "args": args})
        try:
            return json.loads(given or "")
        except ValueError:
            return {"not json": given}

    def vectors_ready(self, seconds: float = 40.0) -> bool:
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
    restored = len(life.history)
    life.small_talk("B")
    life.leave()
    life.open(OTHER)  # /new
    life.say("Good morning, a new subject.")
    new_chat = json.dumps(life.sent)
    life.say(NEW)
    life.small_talk("C")
    life.leave()
    life.open(CHAT)  # /resume
    life.small_talk("D")
    back = json.dumps(life.sent)
    answers = {"before": life.ask("Where does the spare key hang?", "lcm_grep", query="spare key")}
    ready = life.vectors_ready()
    life.leave()
    return {"restored": restored, "new_chat": new_chat, "back": back, "answers": answers, "vectors": ready}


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
    life.leave()
    with sqlite3.connect(life.home / "lcm.db") as db:
        rows = db.execute("SELECT session_id, role, content FROM messages ORDER BY store_id").fetchall()
    return {"answers": answers, "rows": rows, "vectors": ready}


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
        result = {"first": first_day, "second": second_day, "last": last_day}[day](life)
        out.write_text(json.dumps({**result, "compactions": life.compactions, "answered": life.answered,
                                    "refused": life.refused}), encoding="utf-8")
    finally:
        life.provider.stop()


if __name__ == "__main__":
    main()
