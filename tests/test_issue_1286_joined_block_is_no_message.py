"""Our own summary block, joined to a message of the person by a survival fit, comes back from Hermes: it is no new message.

Hermes 1.0.7 (364f658202) stores the list a compaction returns (agent/conversation_compression.py ``_commit_compaction``), reads it
again for every message (gateway/run_turn_prepare.py) with all ids but with a time only on the person's rows (gateway/run.py
``_build_replay_entry``), and gives the chat a new engine after an hour of silence (gateway/run_agent_cache.py). Settings are the defaults."""
import re
import sqlite3
import sys
from types import SimpleNamespace

import pytest

from hermes_lcm import host_uid_emit
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.tokens import count_messages_tokens

WINDOW, OVERHEAD = 200_000, 25_000  # the model's window; Hermes' own prompt and tools
TEXT, LENGTH = "The plumber came and the boiler was looked at again. ", 118  # with this length a leaf ends with an answer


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
    answer = TEXT * 20  # what the summary model writes

    def __init__(self, folder):
        self.folder, self.now, self.said, self.chat, self.view, self.away, self.engine, self.fits = folder, 1_790_000_000.0, [], [], [], False, None, 0
        with sqlite3.connect(folder / "state.db") as db:
            db.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, parent_session_id TEXT, end_reason TEXT, source TEXT, model_config TEXT)")
            db.execute("INSERT INTO sessions (id, source) VALUES ('S', 'telegram')")
        self.new_agent()

    def model(self, messages, **_):
        if self.away:
            raise TimeoutError("Request timed out.")
        nonce = re.search(r'<lcm-summary nonce="([^"]+)"', messages[0]["content"])[1]
        text = f'<lcm-summary nonce="{nonce}">\n{self.answer}\nExpand for details about: the plumber.\n</lcm-summary>'
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=text))])

    def new_agent(self):
        self.engine = LCMEngine(config=LCMConfig(database_path=str(self.folder / "lcm.db")), hermes_home=str(self.folder))
        self.engine.on_session_start("S", platform="telegram", model="made-up", context_length=WINDOW, conversation_id="conv", hermes_home=str(self.folder))

    def say(self, role):
        self.now += 60
        row = {"role": role, "content": f"{len(self.said):05d} {TEXT * LENGTH}".strip(), "message_uid": f"uid-{len(self.said):05d}", "timestamp": self.now}
        self.said.append((role, row["content"]))
        self.view, self.chat = [*self.view, row], [*self.chat, dict(row)]

    def store(self, view):
        times = {row["message_uid"]: row["timestamp"] for row in self.chat}
        for number, row in enumerate(view):
            row.setdefault("message_uid", f"{self.now:.0f}-{number}")
            row.setdefault("timestamp", times.get(row["message_uid"], self.now + number * 1e-6))
        self.chat = [{key: value for key, value in row.items() if not key.startswith("_") or key == "_absorbed_message_uids"} for row in view]

    def load(self):
        self.view = joined({key: value for key, value in row.items() if key != "timestamp" or row["role"] == "user"}
                           | {"_db_persisted": True, "content": row["content"].strip()} for row in self.chat)

    def turn(self):
        self.load()
        self.say("user")
        tokens = OVERHEAD + count_messages_tokens(self.view)
        if self.engine.should_compress(tokens):
            before, after = self.view, self.engine.compress(self.view, current_tokens=tokens)
            if after != before:
                self.fits += self.away
                self.engine.on_session_end("S", before)
                self.store(after)
                self.view = joined(after)
                self.engine.on_session_start("S", boundary_reason="compression", old_session_id="S", platform="telegram", conversation_id="conv")
        self.say("assistant")
        self.engine.ingest(self.view)
        self.engine.on_turn_complete([dict(row) for row in self.view])

    def until(self, reached):
        for _ in range(150):
            if reached():
                return
            self.turn()
        raise AssertionError("the play did not get there")

    def ours(self):
        """The rows of the list that hold no message word for word."""
        said = set(self.said)
        return [row for row in self.chat if (row["role"], row["content"]) not in said]

    def nobody_said(self):
        with sqlite3.connect(self.folder / "lcm.db") as db:
            return [(role, content[:40]) for role, content in db.execute("SELECT role, content FROM messages") if (role, content) not in set(self.said)]


@pytest.fixture
def hermes(tmp_path, monkeypatch):
    monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)  # a Hermes that gives messages ids
    host = Hermes(tmp_path)
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", SimpleNamespace(call_llm=host.model))
    host.until(lambda: host.ours())  # the first summary
    host.away = True
    # The model is away: a survival fit shortens the list, and the first message it keeps is one of the person.
    host.until(lambda: host.fits and any(row.get("_absorbed_message_uids") for row in host.ours()))
    block, = host.ours()
    assert block["content"].startswith("[Recent Summary") and host.nobody_said() == []
    return host


@pytest.mark.parametrize("new_engine", [False, True])
def test_the_joined_block_is_not_stored_as_a_message(hermes, new_engine):
    if new_engine:
        hermes.new_agent()
    hermes.turn()
    block, = hermes.ours()
    assert hermes.nobody_said() == [], f"stored though nobody said it; row 0 of the list has {len(block['content'])} characters, id {block['message_uid']}, joined {block.get('_absorbed_message_uids')}"
