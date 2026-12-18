"""Generate a deterministic, skewed snapshot with the replay's store layout."""

import json
import random
import sqlite3
from contextlib import closing
from itertools import accumulate, count
from math import ceil

from bench.instruments.exact_rerun_rehearsal.safety import private_file

from .rules import DAY

EPOCH = 1_800_000_000
SEED = 20261218
ZONES = 12
HOST_NOTE = "<active_memory>fixture host note</active_memory>"

SCHEMA = """
CREATE TABLE messages(
    store_id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, source TEXT,
    conversation_id TEXT, role TEXT NOT NULL, content TEXT, tool_name TEXT, tool_call_id TEXT,
    tool_calls TEXT, timestamp REAL NOT NULL, observed_at REAL, token_estimate INTEGER,
    sender_id TEXT, sender_source TEXT
);
CREATE INDEX idx_msg_session ON messages(session_id, store_id);
CREATE TABLE summary_nodes(node_id INTEGER PRIMARY KEY, session_id TEXT NOT NULL, depth INTEGER DEFAULT 0,
    summary TEXT NOT NULL, expand_hint TEXT, created_at REAL NOT NULL);
CREATE INDEX idx_summary_session ON summary_nodes(session_id, created_at);
CREATE TABLE lcm_imported_messages(target_store_id INTEGER PRIMARY KEY, imported_at REAL);
CREATE TABLE session_lineage(child_session_id TEXT PRIMARY KEY, parent_session_id TEXT, source TEXT);
CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT);
"""


def index(conn):
    conn.executescript("""
        CREATE VIRTUAL TABLE messages_fts USING fts5(content, content='messages', content_rowid='store_id');
        INSERT INTO messages_fts(messages_fts) VALUES('rebuild');
    """)


def build(path, size, *, host_notes=None, structured=False):
    randomizer = random.Random(SEED)
    common = "office system project working hello moving time files plan account discussion release".split()
    rare = [f"entry{n:05d}" for n in range(32_768)]
    lexicon = common + rare
    weights = list(accumulate(rank ** -1.12 for rank in range(1, len(lexicon) + 1)))
    step = 120 * DAY / size
    lag, week = ceil(2 * DAY / step), ceil(7 * DAY / step)
    offsets = (range(lag, lag + 5), (*range(lag, lag + 6), *range(lag + week, lag + week + 4)),
               range(lag, lag + 5 * week, week))

    def probe(row):
        return row % 23 == 0 and row > 20 + lag + 4 * week

    def rows():
        people = count(1)
        for row in range(1, size + 1):
            saved = EPOCH + 3 * DAY + row * step
            role = "user" if row % 3 != 0 else "assistant"
            session = f"session-{row % ZONES}"
            words = randomizer.choices(lexicon, cum_weights=weights, k=18)
            tool = None
            if row % 43 == 0:
                role, tool = "tool", "lcm_recall"
            elif row % 83 == 0:
                session = "fixture-helper"
            elif row % 89 == 0:
                session = "lcm-sidecar:fixture"
            if row <= 5:
                words.extend(f"fixturecase{turn}" for turn in range(6, 21))
                role = "assistant"
                saved = EPOCH + row * 2
            elif row <= 20:
                words = [f"fixturecase{row}"]
                role = "user"
                saved = EPOCH + 2 * DAY + row * 2
            elif probe(row):
                words, role, tool = [f"ordinaryfixture{row}"], "user", None
                session = f"session-{row % ZONES}"
            if row > 20:
                for kind, lags in enumerate(offsets):
                    for offset in lags:
                        target = row + offset
                        if target <= size and probe(target) and (target // 23) % 3 == kind:
                            words.append(f"ordinaryfixture{target}")
                            session, tool = f"session-{row % ZONES}", None
                            if role == "tool":
                                role = "assistant"
            content = " ".join(words)
            if host_notes and role == "user" and session.startswith("session-") and next(people) % 3 == 0:
                content = f"{HOST_NOTE}\n{content}" if host_notes == "start" else f"{content}\n{HOST_NOTE}"
            if structured and row % 3 == 0:
                first, _, rest = content.partition(" ")
                content = json.dumps([{"type": "text", "text": part} for part in (first, rest) if part],
                                     sort_keys=True)
            yield (row, session, role, content, tool,
                   saved - 50_000 if row % 97 == 0 else saved,
                   None if row % 97 == 0 else saved - 1, len(words) * 2)

    with private_file(path), closing(sqlite3.connect(path)) as conn:
        conn.executescript(SCHEMA)
        conn.execute("INSERT INTO session_lineage VALUES ('fixture-helper', 'session-0', 'subagent_start')")
        conn.execute("INSERT INTO summary_nodes VALUES (1, 'session-6', 0, 'fixturecase6', '', ?)", (EPOCH + 1,))
        conn.executemany("INSERT INTO messages(store_id,session_id,role,content,tool_name,timestamp,observed_at,"
                         "token_estimate) VALUES (?,?,?,?,?,?,?,?)", rows())
        conn.executemany("INSERT INTO lcm_imported_messages VALUES (?,?)",
                         ((row, EPOCH + 3 * DAY + row * step) for row in range(97, size + 1, 97)))
        conn.commit()
        index(conn)
