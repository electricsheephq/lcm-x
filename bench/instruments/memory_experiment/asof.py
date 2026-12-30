"""D2: build a new private store that holds what a store copy held just before turn T.

Nothing is deleted. A fresh store of the current schema is made by the product's own writer classes, and the
rows that existed before T are copied into it with their old ids. Where the store cannot show the state at T,
the build takes today's state limited to what existed before T (see README, "What a store cannot show").
"""

import json
import os
import re
import shutil
import signal
import sqlite3
import sys
import time
from bisect import bisect_left, bisect_right
from contextlib import ExitStack, closing, contextmanager, nullcontext
from pathlib import Path
from threading import current_thread, main_thread
from types import SimpleNamespace

from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError, private_file, refuse_live, source_store

STORE, HOME, PAYLOADS, MOMENT = "store.sqlite3", "home", "lcm-large-outputs", "moment.json"
REPO = Path(__file__).resolve().parents[3]
CLOCK = "a clock was set back after T"
REASONS = ("turn not found", "the turn is not a person's message", "the turn has no store time",
           "the answer's message is not before the turn", "the answer's place and time disagree",
           "a summary or saved result shares the turn's time", "saved result missing", CLOCK)
STEP = 5.0  # seconds a row after the turn may be dated before T (two writers) before the moment is left out
# Every row left out of a built moment is counted under one of these fixed reasons, by kind.
AFTER, DISAGREE, SOURCE, SESSION = "after T", "place and time disagree", "a source is missing", \
    "its session had no message before T"
MISSING, UNNAMED, RELATED = "saved result missing", "no kept message names it", "made at or after T or an end left out"
DELETED = "deleted after T"  # a summary whose provenance or import row outlived it (a session reset)
LEFT = {"messages": (AFTER, DISAGREE), "summaries": (AFTER, DISAGREE, SOURCE, DELETED), "links": (AFTER, SESSION),
        "relations": (RELATED,), "saved_results": (DISAGREE, MISSING, UNNAMED)}
RELATIONS = ("message_relations", "host_uid_bindings", "lcm_message_copy")
# The design review's table of every table of the schema ("D2 table disposition").
CUT = ("messages", "summary_nodes", "summary_node_provenance", "message_relations", "session_lineage",
       "host_uid_bindings", "lcm_message_copy", "metadata")
KEEP = ("lcm_migration_state", "sqlite_sequence")
FTS = {"messages_fts": "messages", "messages_fts_stem": "messages", "nodes_fts": "summary_nodes"}
DROP = (
    "lcm_lifecycle_state", "ledger_meta", "occurrence_bindings", "ledger_emissions", "stamp_observations",
    "ingest_views", "lineage_marks", "capture_events", "lcm_rollups", "lcm_rollup_sources",
    "lcm_rollup_invalidations", "lcm_rollup_state", "lcm_embedding_profile", "lcm_embedding_meta",
    "lcm_embedding_vectors", "lcm_embedding_binary", "lcm_embedding_backfill_inflight", "lcm_chunk_meta",
    "lcm_chunk_vectors", "lcm_chunk_binary", "lcm_assertion_sources", "lcm_assertions", "lcm_assertion_relations",
    "lcm_entities", "lcm_entity_aliases", "lcm_entity_keys", "lcm_memory_notes", "lcm_memory_events",
    "lcm_memory_host_file_revisions", "lcm_query_corpus_state", "lcm_query_corpus_events", "lcm_query_views",
    "lcm_query_view_versions", "lcm_query_view_sources", "lcm_trajectory_corpora", "lcm_trajectory_sources",
    "lcm_trajectory_states", "lcm_trajectory_assets", "lcm_trajectory_ingest_receipts",
    "lcm_trajectory_transitions", "lcm_trajectory_states_fts", "lcm_trajectory_embedding_profiles",
    "lcm_trajectory_embeddings", "lcm_trajectory_state_embedding_profiles", "lcm_trajectory_state_embeddings",
    "lcm_imported_messages", "lcm_imported_summaries",  # the import script's records; read for times, not copied
)
# Opt-in exceptions to DROP, in copy order. Each predicate refers to the rows already kept in the target.
# Chunk values depend on their kept metadata, not on their embedding date or the spelling of the chunk id.
SUMMARY_PARENT = "EXISTS (SELECT 1 FROM main.summary_nodes n WHERE n.node_id = s.embedded_id)"
CHUNK_PARENT = "EXISTS (SELECT 1 FROM main.messages m WHERE m.store_id = s.store_id)"
CHUNK_META = ("EXISTS (SELECT 1 FROM main.lcm_chunk_meta k JOIN main.messages m ON m.store_id = k.store_id "
              "WHERE k.chunk_id = s.chunk_id AND k.identity_hash = s.identity_hash)")
VECTOR_PARENTS = {
    "lcm_embedding_profile": None,
    "lcm_embedding_meta": SUMMARY_PARENT,
    "lcm_embedding_vectors": SUMMARY_PARENT,
    "lcm_embedding_binary": SUMMARY_PARENT,
    "lcm_chunk_meta": CHUNK_PARENT,
    "lcm_chunk_vectors": CHUNK_META,
    "lcm_chunk_binary": CHUNK_META,
}
KNOWN = {"messages_fts_tri", *CUT, *KEEP, *FTS, *DROP} | {f"{name}_{part}" for name in (*FTS, "messages_fts_tri", "lcm_trajectory_states_fts")
                                      for part in ("data", "idx", "docsize", "config", "content")}
LAZY = ("summary_node_provenance", "message_relations", "session_lineage", "host_uid_bindings", "lcm_message_copy")
ROTATION = "rotation_predecessor_session:"
CATCHUP = "embedding_catchup:"
# The product's placeholder forms (cloud_copy.EXTERNALIZED_REF_RE and INGEST_PLACEHOLDER_RE); the first group tells
# a transcript collection (a later update of a stored row) from a placeholder written when the row was stored.
REF = re.compile(r"\[(GC'd externalized (?:tool output|payload)|Externalized (?:tool output|payload|LCM ingest "
                 r"payload)):.*?;\s*ref=([^;\]\s]+)\]")
LATE = float("inf")  # a missing time counts as later than any T


class AsofError(RehearsalError):
    """A fixed diagnostic, safe to print."""


class LeftOut(AsofError):
    """The moment cannot be built; every case of it is left out for this reason."""

    def __init__(self, reason):
        assert reason in REASONS
        super().__init__(reason)
        self.reason = reason


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def stamp(value):
    return float(value) if type(value) in (int, float) else LATE


def refuse_output(out, *, resolve_leaf=True):
    """Never write inside a live profile or inside this repository."""
    out = Path(out).absolute()
    refuse_live(out)
    checked = out.resolve() if resolve_leaf else out
    if REPO == checked or REPO in checked.parents:
        raise AsofError("the output folder is inside the repository")


def refuse_source_output(out, source, payloads):
    """Keep the one-at-a-time work and measurement output separate from both source folders."""
    out = Path(out)
    out = out.parent.resolve() / out.name
    if out.is_symlink():
        raise FileExistsError("the output folder already exists")
    roots = (Path(source).resolve().parent, Path(payloads).resolve())

    def contains(parent, child):
        # Existing ancestors may have different spellings on a case-insensitive filesystem.
        return any(ancestor == parent or (parent.exists() and ancestor.exists() and parent.samefile(ancestor))
                   for ancestor in (child, *child.parents))

    if any(contains(root, out) or contains(out, root) for root in roots):
        raise AsofError("the output folder overlaps the source copy")


@contextmanager
def new_output(out, *, completed=None, partial=None):
    """Remove only the folder this attempt created if the build fails; a ``partial`` record there stays, alone."""
    owned = False
    handlers, pending = {}, []
    try:
        try:
            if current_thread() is main_thread():
                for sig in (signal.SIGINT, signal.SIGTERM):
                    handler = signal.getsignal(sig)
                    if callable(handler):
                        handlers[sig] = handler
                        signal.signal(sig, lambda signum, frame: pending.append((signum, frame)))
            out.mkdir(mode=0o700)
            owned = True
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
        for sig, frame in pending:
            handlers[sig](sig, frame)
        yield
    except BaseException as error:
        finished = isinstance(error, KeyboardInterrupt) and completed is not None and completed.is_file()
        if owned and finished and partial is not None:
            partial.unlink(missing_ok=True)
        elif owned and not finished and partial is not None and partial.is_file():
            for path in out.iterdir():
                if path != partial:
                    shutil.rmtree(path) if path.is_dir() and not path.is_symlink() else path.unlink()
        elif owned and not finished:
            try:
                shutil.rmtree(out)
            except FileNotFoundError:  # an interruption just after removing an empty work folder
                pass
        raise


def imports(conn, tables, table, column):
    """The import script's record of when each row was imported (scripts/import_lossless_claw.py)."""
    if table not in tables:
        return {}
    return {target: stamp(at) for target, at in conn.execute(
        f"SELECT {column}, max(imported_at) FROM {table} GROUP BY {column}")}


def kept_imports(conn, imported, table, column):
    """The import clocks of the rows actually copied, with no source identifiers or text."""
    if not imported:
        return []
    return [(row_id, imported[row_id]) for (row_id,) in conn.execute(f"SELECT {column} FROM {table} ORDER BY {column}")
            if row_id in imported]


class Index:
    """Everything the builds of one run need from the source, read once for all moments."""

    def __init__(self, conn, payloads, *, guard_sources=False):
        self.conn, self.payloads = conn, Path(payloads).resolve()
        refuse_live(self.payloads / "-")
        tables = [name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        self.tables = set(tables)
        self.unknown = [name for name in tables if name not in KNOWN and not name.startswith("sqlite_")
                        and conn.execute(f"SELECT 1 FROM {quote(name)} LIMIT 1").fetchone()]
        if self.unknown:
            raise AsofError("a table the builder does not know holds rows")
        self.links = {}
        for key, value in conn.execute("SELECT key, value FROM metadata WHERE substr(key, 1, ?) = ?",
                                       (len(ROTATION), ROTATION)):
            try:
                parent = json.loads(value)
            except (TypeError, ValueError):
                continue
            if isinstance(parent, str) and parent:
                self.links[key[len(ROTATION):]] = parent
        # An import puts old messages and summaries at the end of the store with their old dates; they are judged
        # by the time of their import, which the import script records (scripts/import_lossless_claw.py).
        self.imported = imports(conn, self.tables, "lcm_imported_messages", "target_store_id")
        self.imported_nodes = imports(conn, self.tables, "lcm_imported_summaries", "target_node_id")
        self._read_messages(conn)
        self.provenance = self._rows(conn, "summary_node_provenance")
        self._read_nodes(conn, guard_sources)
        self.migrations = self._rows(conn, "lcm_migration_state")
        self.lineage = conn.execute("SELECT child_session_id, parent_session_id, created_at FROM session_lineage"
                                    ).fetchall() if "session_lineage" in self.tables else []
        self.relations = {table: conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                          for table in RELATIONS if table in self.tables}
        self.files = {path.name for path in self.payloads.glob("*.json")} if self.payloads.is_dir() else set()
        self.refs = {}
        for store_id, session, conversation, written, *texts in conn.execute(
                "SELECT store_id, session_id, conversation_id, ingested_at, content, tool_calls FROM messages "
                "WHERE instr(content, 'ref=') > 0 OR instr(tool_calls, 'ref=') > 0 ORDER BY store_id"):
            for text in texts:
                for opener, ref in REF.findall(text) if isinstance(text, str) else ():
                    if Path(ref).name == ref and "\\" not in ref:
                        self.refs.setdefault(ref, []).append((store_id, session, conversation,
                                                              self.time(store_id, written), opener.startswith("GC'd")))
        self.written = {}

    def time(self, store_id, written):
        """A message's time: when it was imported, else its store time; a missing time is later than any T."""
        return self.imported.get(store_id, stamp(written))

    def _rows(self, conn, table):
        if table not in self.tables:
            return [], []
        cursor = conn.execute(f"SELECT * FROM {quote(table)}")
        return [column[0] for column in cursor.description], cursor.fetchall()

    def _read_messages(self, conn):
        """One pass in store order and one back: each session's earliest times (to tell which had messages before
        T); the rows whose time is later than a row placed after them, or missing (the only rows that can stand
        before a turn and carry a time after it); and, from each place on, the earliest time (a clock set back after
        T). An imported row's time is that of its import, so an import is no clock fault."""
        self.sessions, self.ids, times = {}, [], []
        for store_id, session, written in conn.execute(
                "SELECT store_id, session_id, ingested_at FROM messages ORDER BY store_id"):
            written = self.time(store_id, written)
            lows = self.sessions.setdefault(session, [])
            if not lows or written < lows[-1][1]:
                lows.append((store_id, written))
            self.ids.append(store_id)
            times.append(written)
        self.late, self.after = [], [LATE] * (len(times) + 1)
        for i in range(len(times) - 1, -1, -1):
            if times[i] > self.after[i + 1]:
                self.late.append((self.ids[i], times[i]))
            self.after[i] = min(self.after[i + 1], times[i])

    def clock_back(self, turn, t_time):
        """A row that was not imported stands after the turn and carries a time more than STEP before T."""
        return self.after[bisect_right(self.ids, turn)] < t_time - STEP

    def dropped(self, turn, t_time):
        """Messages placed before the turn whose time is after T or missing: place and time disagree."""
        return {store_id for store_id, written in self.late if store_id < turn and written > t_time}

    def before(self, turn):
        return bisect_left(self.ids, turn)

    def _read_nodes(self, conn, guard_sources):
        self.node_columns, rows = self._rows(conn, "summary_nodes")
        self.node_rows = {row[0]: row for row in rows}
        # A summary counts from its publication: the later of its creation and the time its provenance row was
        # written, where the store records one (a summary prepared before T and published after it is after T).
        names, rows_ = self.provenance
        published = {row[0]: stamp(row[names.index("created_at")]) for row in rows_} if names else {}
        self.nodes = {node_id: [session, kind, self.imported_nodes.get(
                          node_id, max(stamp(created), published.get(node_id, -LATE))), [], []]
                      for node_id, session, kind, created in
                      conn.execute("SELECT node_id, session_id, source_type, created_at FROM summary_nodes")}
        source_ids = "CASE WHEN json_valid(n.source_ids) THEN n.source_ids ELSE '[]' END" if guard_sources else "n.source_ids"
        for node_id, value, store_id, session, conversation, written in conn.execute(
                "SELECT n.node_id, j.value, m.store_id, m.session_id, m.conversation_id, m.ingested_at "
                "FROM summary_nodes n, "
                f"json_each(CASE WHEN json_type({source_ids}) = 'array' THEN {source_ids} ELSE '[]' END) j "
                "LEFT JOIN messages m ON n.source_type = 'messages' AND m.store_id = j.value"):
            entry = self.nodes[node_id]
            if entry[1] == "messages":
                entry[3].append((store_id, session, conversation,
                                 None if store_id is None else self.time(store_id, written)))
            else:
                entry[4].append(value)
        self.order = sorted(self.nodes)
        deleted = {node_id: max(published.get(node_id, -LATE), self.imported_nodes.get(node_id, -LATE))
                   for node_id in published.keys() | self.imported_nodes.keys() if node_id not in self.nodes}
        self.deleted = sorted(deleted.values())
        self.horizon = sorted(self.nodes.keys() | deleted.keys())
        self.info = {}
        for node_id in self.order:
            self._info(node_id, set())
        # What each summary and every lower-numbered one is known to reach: the latest creation, the highest
        # source place and the latest source time, over the summary and its sources down to the messages.
        self.running, high = ([], [], []), (-LATE, -1, -LATE)
        for node_id in self.horizon:
            info = self.info.get(node_id)
            known = info[8:11] if info is not None else (deleted[node_id], -1, -LATE)
            high = (max(high[0], known[0]), max(high[1], known[1]), max(high[2], known[2]))
            for column, value in zip(self.running, high):
                column.append(value)

    def _info(self, node_id, path):
        """(provable, latest creation in the subtree, newest leaf, latest leaf time, leaf conversations, leaf
        sessions, the newest leaf's session, the highest summary number in the subtree, and what the subtree is
        known to reach whether or not it is provable: latest creation, highest leaf place, latest leaf time)."""
        if node_id in self.info:
            return self.info[node_id]
        entry = self.nodes.get(node_id) if type(node_id) is int else None
        if entry is None or node_id in path:
            return (False, LATE, LATE, LATE, frozenset(), frozenset(), None, LATE, -LATE, -1, -LATE)
        session, kind, created, leaves, children = entry
        ok = kind in ("messages", "nodes") and bool(leaves or children) and created != LATE
        latest, newest, leaf_time, conversations, sessions, last = created, -1, -LATE, set(), set(), None
        top, known = node_id, [-LATE if created == LATE else created, -1, -LATE]
        for store_id, leaf_session, conversation, written in leaves:
            ok = ok and store_id is not None
            if store_id is None:
                continue
            if store_id > newest:
                newest, last = store_id, leaf_session
            leaf_time = max(leaf_time, written)
            known[1] = max(known[1], store_id)
            known[2] = max(known[2], -LATE if written == LATE else written)
            conversations.add(conversation)
            sessions.add(leaf_session)
        for child in children:
            info = self._info(child, path | {node_id})
            ok = ok and info[0]
            known = [max(known[0], info[8]), max(known[1], info[9]), max(known[2], info[10])]
            if info[0]:
                latest, leaf_time, top = max(latest, info[1]), max(leaf_time, info[3]), max(top, info[7])
                conversations |= info[4]
                sessions |= info[5]
                if info[2] > newest:
                    newest, last = info[2], info[6]
        self.info[node_id] = result = (ok, latest, newest, leaf_time, frozenset(conversations), frozenset(sessions),
                                       last, top, *known)
        return result

    def present(self, session, turn, t_time):
        """The session had a message whose place and time are both before T."""
        lows = self.sessions.get(session, ())
        position = bisect_left(lows, (turn,)) - 1
        return position >= 0 and lows[position][1] <= t_time

    def first_late(self, turn, t_time):
        """The lowest summary number known to be later than T, by its own time or by one of its sources (placed at
        or after the turn, or timed after T): no summary from it on counts as before T."""
        created, place, written = self.running
        position = min(bisect_left(created, t_time), bisect_left(place, turn), bisect_right(written, t_time))
        return self.horizon[position] if position < len(self.horizon) else LATE

    def written_at(self, ref):
        """The payload's recorded time of writing, or None when the file is missing or unreadable."""
        if ref not in self.written:
            path = self.payloads / ref
            created = None
            if path.is_file() and not path.is_symlink():
                try:
                    created = json.loads(path.read_bytes()).get("created_at")
                except (OSError, ValueError, AttributeError):
                    created = None
            self.written[ref] = float(created) if type(created) in (int, float) else None
        return self.written[ref]


def sqlite_int(value):
    """An id SQLite can hold (64 bits); a case's turn or answer beyond it names no row."""
    return type(value) is int and -(1 << 63) <= value < (1 << 63)


def turn_row(conn, turn):
    if not sqlite_int(turn):
        raise LeftOut("turn not found")
    row = conn.execute("SELECT role, session_id, conversation_id, ingested_at FROM messages WHERE store_id = ?",
                       (turn,)).fetchone()
    if row is None:
        raise LeftOut("turn not found")
    if row[0] != "user":
        raise LeftOut("the turn is not a person's message")
    if type(row[3]) not in (int, float):
        raise LeftOut("the turn has no store time")
    return row[1], row[2], float(row[3])


def turn_time(index, turn, written):
    return index.imported.get(turn, written)


# The rules of D2, one place each (the tests take each out and expect the proof to fail).
# Place before the turn AND time before T (temp.dropped holds the rows placed before it but timed after T).
MESSAGES = "WHERE s.store_id < ? AND s.store_id NOT IN temp.dropped ORDER BY s.store_id"
LINEAGE = "(s.created_at < ?)"  # a link whose recorded time is T or later did not exist


def node_kept(top, first_late, latest, newest, leaf_time, turn, t_time):
    """Created before T, every source down to the messages placed before the turn and timed before T, and no
    summary with a lower number (than any in its subtree) known to be later."""
    return top < first_late and latest < t_time and newest < turn and leaf_time <= t_time


def owner(today, links, present, fallback):
    """A summary stays with its session unless a handover moved it: from today's owner, follow the handover links
    back to the first session that had messages before T."""
    current, seen = today, set()
    while current is not None and current not in seen:
        if current in present:
            return current
        seen.add(current)
        current = links.get(current)
    return fallback


def candidates(index, turn, t_time):
    """The saved results that kept messages name, with those namings."""
    found = {}
    for ref, namings in index.refs.items():
        kept = [naming for naming in namings if naming[0] < turn and naming[3] <= t_time]
        if kept:
            found[ref] = kept
    return found


def file_kept(written, t_time):
    return written is not None and written < t_time


def attached_when_stored(written, namings):
    """A file counts only if it existed when its naming row was stored. A transcript collection is always a later
    update of the row it rewrites, so a file it attached never counts, whatever the times say."""
    return all(not collected and written <= row_time for _, _, _, row_time, collected in namings)


def link_kept(child, parent, sessions):
    return child in sessions and parent in sessions  # even if the link itself may be younger (no time)


def plan(index, turn, session, conversation, t_time):
    """Decide every kept summary, its owner at T, every saved result and every link, before writing, and count
    every row left out under the reason that caused it."""
    if index.clock_back(turn, t_time):
        raise LeftOut(CLOCK)
    left = {kind: dict.fromkeys(reasons, 0) for kind, reasons in LEFT.items()}
    dropped = index.dropped(turn, t_time)
    before = index.before(turn)
    left["messages"][AFTER], left["messages"][DISAGREE] = len(index.ids) - before, len(dropped)
    present = {name for name in index.sessions if index.present(name, turn, t_time)} | {session}
    links = {child: parent for child, parent in index.links.items() if link_kept(child, parent, present)}
    left["links"][SESSION] = len(index.links) - len(links)
    for child, parent, created in index.lineage:
        if created is None or created >= t_time:
            left["links"][AFTER] += 1
        elif not (child in present and parent in present):
            left["links"][SESSION] += 1
    chain, current = set(), session
    while current and current not in chain:  # the case's session and the sessions handed over to it
        chain.add(current)
        current = links.get(current)

    def in_case(leaf_session, leaf_conversation):
        return leaf_session in chain or bool(conversation) and leaf_conversation == conversation

    first_late = index.first_late(turn, t_time)
    nodes, moved = {}, 0
    for node_id in index.order:
        ok, latest, newest, leaf_time, conversations, sessions, last, top, *_ = index.info[node_id]
        today, own = index.nodes[node_id][0], index.nodes[node_id][2]
        if not ok:
            left["summaries"][AFTER if own >= t_time else SOURCE] += 1
            continue
        if node_id == first_late and own == t_time and newest < turn and leaf_time <= t_time:
            raise LeftOut("a summary or saved result shares the turn's time")
        if node_kept(top, first_late, latest, newest, leaf_time, turn, t_time):
            tie = session if conversation and conversations == {conversation} and session in sessions else last
            nodes[node_id] = owner(today, index.links, present, tie)
            moved += nodes[node_id] != today
        else:
            left["summaries"][AFTER if own >= t_time else DISAGREE] += 1
    deleted = bisect_left(index.deleted, t_time)  # published before T, gone today
    left["summaries"][DELETED], left["summaries"][AFTER] = deleted, left["summaries"][AFTER] + len(index.deleted) - deleted
    copy, namers, named, absent = [], set(), set(), 0
    for ref, kept in candidates(index, turn, t_time).items():
        named.add(ref)
        written = index.written_at(ref)
        # A tie with T matters only for a file that a row of the case's own conversation names; any other is not
        # copied (it was not written before T) and counted.
        if written == t_time and any(in_case(s, c) for _, s, c, _, _ in kept):
            raise LeftOut("a summary or saved result shares the turn's time")
        if file_kept(written, t_time) and attached_when_stored(written, kept):
            copy.append(ref)
            continue
        if ref not in index.files:
            absent += 1
        else:
            left["saved_results"][DISAGREE if file_kept(written, t_time) else MISSING] += 1
        if any(in_case(s, c) for _, s, c, _, _ in kept):
            raise LeftOut("saved result missing")
        namers |= {naming[0] for naming in kept}
    left["saved_results"][UNNAMED] = len(index.files - named)
    return {"t_time": t_time, "sessions": present, "links": links, "nodes": nodes, "moved": moved, "copy": copy,
            "namers": namers, "dropped": dropped, "left": left, "absent_references": absent}


def temp_in_memory():
    """From here on every connection this process opens through ``sqlite3.connect``, the product's included (also
    through a name bound to it after this call), keeps SQLite's temporary tables, statement journals and sorts in memory: no
    temp folder is used, whatever a SQLite version reads from the environment and when (some read SQLITE_TMPDIR and
    TMPDIR once, as ``import sqlite3`` initialises the library). Returns the call that puts the original back."""
    connect = sqlite3.connect

    def connected(*args, **kwargs):
        return in_memory(connect(*args, **kwargs))

    sqlite3.connect = connected
    return lambda: setattr(sqlite3, "connect", connect)


def in_memory(conn):
    """A connection of the tool's own keeps its temporary data in memory."""
    conn.execute("PRAGMA temp_store=MEMORY")
    return conn


def columns(conn, schema, table):
    return [row[1] for row in conn.execute(f"PRAGMA {schema}.table_info({quote(table)})")]


def known_columns(conn, table, names, rows):
    """The columns the current schema has; a source column it lacks may only be empty."""
    target = set(columns(conn, "main", table))
    for i, name in enumerate(names):
        if name not in target and any(row[i] is not None for row in rows):
            raise AsofError("a source column unknown to the current schema holds values")
    return [i for i, name in enumerate(names) if name in target]


def insert_rows(conn, table, names, rows, *, verb="INSERT"):
    keep = known_columns(conn, table, names, rows)
    conn.executemany(f"{verb} INTO main.{quote(table)} ({', '.join(quote(names[i]) for i in keep)}) VALUES "
                     f"({', '.join('?' * len(keep))})", [[row[i] for i in keep] for row in rows])
    return len(rows)


def copy_rows(conn, table, where, args=()):
    """Copy the source rows that ``where`` selects, with every column the target knows."""
    names, target = columns(conn, "src", table), set(columns(conn, "main", table))
    for name in names:
        if name not in target and conn.execute(
                f"SELECT 1 FROM src.{quote(table)} WHERE {quote(name)} IS NOT NULL LIMIT 1").fetchone():
            raise AsofError("a source column unknown to the current schema holds values")
    kept = [name for name in names if name in target]
    return conn.execute(f"INSERT INTO main.{quote(table)} ({', '.join(map(quote, kept))}) "
                        f"SELECT {', '.join('s.' + quote(n) for n in kept)} FROM src.{quote(table)} s {where}",
                        args).rowcount


def create_empty(db, home):
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.dag import SummaryDAG
    from hermes_lcm.lifecycle_state import LifecycleStateStore
    from hermes_lcm.store import MessageStore

    config = LCMConfig(database_path=str(db), embeddings_enabled=False)
    with (closing(MessageStore(db, ingest_protection_config=config, hermes_home=str(home))),
          closing(SummaryDAG(db)), closing(LifecycleStateStore(db))):
        pass


def create_vector_tables(conn):
    from hermes_lcm.db_bootstrap import ensure_chunk_tables, ensure_embedding_tables

    # These functions use executescript; call them before the copy transaction begins.
    ensure_embedding_tables(conn)
    ensure_chunk_tables(conn)


def copy_vectors(conn, index):
    """Keep the source's catch-up receipts, profiles and encoded vectors, restricted by the rebuilt rows' ids."""
    conn.execute("INSERT OR REPLACE INTO main.metadata (key, value) SELECT key, value FROM src.metadata "
                 "WHERE substr(key, 1, ?) = ?", (len(CATCHUP), CATCHUP))
    return {table: copy_rows(conn, table, "WHERE " + parent if parent else "") if table in index.tables else 0
            for table, parent in VECTOR_PARENTS.items()}


def vector_counts(conn):
    tables = {name for (name,) in conn.execute("SELECT name FROM main.sqlite_master WHERE type = 'table'")}
    return {table: conn.execute(f"SELECT count(*) FROM main.{table}").fetchone()[0]
            for table in VECTOR_PARENTS if table in tables}


def check_vectors(conn):
    from hermes_lcm.db_bootstrap import verify_chunk_schema, verify_embedding_schema

    tables = {name for (name,) in conn.execute("SELECT name FROM main.sqlite_master WHERE type = 'table'")}
    if not tables.intersection(VECTOR_PARENTS):
        return
    if verify_embedding_schema(conn) or verify_chunk_schema(conn):
        raise AsofError("the vector tables do not match the product's schema")
    for table, parent in VECTOR_PARENTS.items():
        if parent and conn.execute(f"SELECT 1 FROM main.{table} s WHERE NOT {parent} LIMIT 1").fetchone():
            raise AsofError("a summary vector has no kept node" if parent == SUMMARY_PARENT
                            else "a chunk vector has no kept message")


def check_vector_catchup(conn, db):
    """Apply recall's local catch-up gate to active profiles with kept corpus rows."""
    from hermes_lcm.tools import _recall_catchup_reason

    models = conn.execute(
        "SELECT DISTINCT model_name FROM lcm_embedding_profile p "
        "WHERE p.provider = 'fastembed' AND p.active = 1 AND p.archived_at IS NULL AND ("
        "EXISTS (SELECT 1 FROM lcm_embedding_meta m WHERE m.identity_hash = p.identity_hash) OR "
        "EXISTS (SELECT 1 FROM lcm_chunk_meta m WHERE m.identity_hash = p.identity_hash))"
    ).fetchall()
    engine = SimpleNamespace(_store=SimpleNamespace(db_path=db), current_session_id="",
                             _config=SimpleNamespace(embeddings_enabled_explicit=True))
    for (model,) in models:
        provider = SimpleNamespace(provider_id="fastembed", model_id=model)
        # Recall with include=all falls back for BOTH arms if either task's local
        # catch-up reason is set. Cloud catch-up reasons are advisory instead.
        if any(_recall_catchup_reason(engine, provider, task) for task in ("summary", "chunk")):
            raise AsofError("carried vectors unavailable")


def write(conn, index, plan_, turn):
    t_time, counts = plan_["t_time"], {}
    version = "SELECT CAST(value AS INTEGER) FROM {}.metadata WHERE key = 'schema_version'"
    if (conn.execute(version.format("src")).fetchone() or (0,))[0] > conn.execute(version.format("main")).fetchone()[0]:
        raise AsofError("the source schema is newer than this build")
    for table in LAZY:
        if table in index.tables and not conn.execute(
                "SELECT 1 FROM main.sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone():
            for (sql,) in conn.execute("SELECT sql FROM src.sqlite_master WHERE tbl_name = ? AND sql IS NOT NULL "
                                       "AND type IN ('table', 'index') ORDER BY type = 'index'", (table,)).fetchall():
                conn.execute(sql)
    conn.execute("CREATE TEMP TABLE dropped (store_id INTEGER PRIMARY KEY)")
    conn.executemany("INSERT INTO temp.dropped VALUES (?)", [(store_id,) for store_id in sorted(plan_["dropped"])])
    counts["messages"] = copy_rows(conn, "messages", MESSAGES, (turn,))
    session = index.node_columns.index("session_id")
    kept = [(*row[:session], plan_["nodes"][node_id], *row[session + 1:])
            for node_id, row in sorted(index.node_rows.items()) if node_id in plan_["nodes"]]
    counts["summaries"] = insert_rows(conn, "summary_nodes", index.node_columns, kept)
    counts["summaries_moved"] = plan_["moved"]
    names, rows = index.provenance
    if names:
        insert_rows(conn, "summary_node_provenance", names, [row for row in rows if row[0] in plan_["nodes"]])
    conn.execute("CREATE TEMP TABLE sessions (session_id TEXT PRIMARY KEY)")
    conn.executemany("INSERT INTO temp.sessions VALUES (?)", [(name,) for name in sorted(plan_["sessions"])])
    links = 0
    if "session_lineage" in index.tables:
        links += copy_rows(conn, "session_lineage", "WHERE s.child_session_id IN temp.sessions AND "
                           "s.parent_session_id IN temp.sessions AND " + LINEAGE, (t_time,))
    for child in sorted(plan_["links"]):
        links += conn.execute("INSERT OR REPLACE INTO main.metadata (key, value) SELECT key, value FROM "
                              "src.metadata WHERE key = ?", (ROTATION + child,)).rowcount
    counts["links"] = links
    kept_row = "EXISTS (SELECT 1 FROM main.messages k WHERE k.store_id = s.{})"
    relations = 0  # each read through its store id index up to the turn, never whole
    for table, where in (
            ("message_relations", f"{kept_row.format('store_id')} AND (s.related_store_id IS NULL OR "
             f"{kept_row.format('related_store_id')}) AND (s.created_at < ?)"),
            ("host_uid_bindings", f"{kept_row.format('store_id')} AND (s.created_at < ?)"),
            ("lcm_message_copy", f"{kept_row.format('store_id')} AND (s.copy_of IS NULL OR "
             f"{kept_row.format('copy_of')}) AND s.marked_at < ?")):
        if table in index.tables:
            relations += copy_rows(conn, table, "WHERE s.store_id < ? AND " + where, (turn, t_time))
    counts["relations"] = relations
    plan_["left"]["relations"][RELATED] = sum(index.relations.values()) - relations
    names, rows = index.migrations
    if names:
        insert_rows(conn, "lcm_migration_state", names, rows, verb="INSERT OR IGNORE")
    return counts


def check_indexes(conn):
    """Full-text indexes match their rows (rank 1); vector rows have kept parents."""
    for name, content in FTS.items():
        try:
            conn.execute(f"INSERT INTO {name}({name}, rank) VALUES ('integrity-check', 1)")
        except sqlite3.DatabaseError:
            raise AsofError("a word index does not match its rows") from None
        if conn.execute(f"SELECT count(*) FROM {name}_docsize").fetchone() != \
                conn.execute(f"SELECT count(*) FROM {content}").fetchone():
            raise AsofError("a word index does not match its rows")
    check_vectors(conn)


def open_check(db, home):
    """The product's read-only classes must open the store with usable word indexes and any carried vectors."""
    from hermes_lcm.readonly_store import open_readonly_connection, probe_capabilities

    with closing(open_readonly_connection(db)) as conn:
        caps = probe_capabilities(conn, db)
        check_vectors(conn)
        if caps.embeddings or caps.chunks:
            check_vector_catchup(conn, db)
    if not (caps.fts_messages and caps.fts_nodes and caps.stem):
        raise AsofError("the product's read-only classes refuse the word indexes")
    return caps


def prepare(index, turn):
    """The turn's checks and the plan of its moment; raises LeftOut."""
    session, conversation, written = turn_row(index.conn, turn)
    return {**plan(index, turn, session, conversation, turn_time(index, turn, written)), "session": session}


def clone_file(source, destination):
    """Try macOS's copy-on-write clone; a filesystem that cannot clone returns False."""
    if sys.platform != "darwin":
        return False
    import ctypes

    clone = ctypes.CDLL(None).clonefile
    clone.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int)
    clone.restype = ctypes.c_int
    return clone(os.fsencode(source), os.fsencode(destination), 0) == 0


def placement_counts():
    return {method: {"files": 0, "bytes": 0} for method in ("cloned", "copied")}


def place_payload(source, destination, placement):
    if clone_file(source, destination):
        shutil.copystat(source, destination)
        method = "cloned"
    else:
        shutil.copy2(source, destination)
        method = "copied"
    placement[method]["files"] += 1
    placement[method]["bytes"] += destination.stat().st_size


def build(source, payloads, turn, out, *, index=None, decided=None, carry_vectors=False, placement=None):
    """One store as of the moment just before message ``turn``, in the new folder ``out``.

    Returns public counts; raises LeftOut with a fixed reason when the moment cannot be built."""
    source, payloads, out = Path(source).resolve(), Path(payloads).resolve(), Path(out)
    # Keep the last component for exclusive mkdir, even if it is a dangling symlink.
    out = out.parent.resolve() / out.name
    refuse_live(payloads / "-")
    refuse_output(out, resolve_leaf=False)
    holder = source_store(source) if index is None else nullcontext((index.conn, None))
    with ExitStack() as stack, holder as (conn, _):
        in_memory(conn)
        index = index or Index(conn, payloads)
        decided = decided or prepare(index, turn)
        try:
            stack.enter_context(new_output(out))
        except FileExistsError:
            if out.is_symlink():
                raise AsofError("the moment path already exists") from None
            raise
        (out / HOME).mkdir(mode=0o700)
        (out / HOME / PAYLOADS).mkdir(mode=0o700)
        db = out / STORE
        create_empty(db, out / HOME)
        with closing(in_memory(sqlite3.connect(db.as_uri(), uri=True, isolation_level=None))) as target:
            if target.execute("PRAGMA journal_mode=DELETE").fetchone() != ("delete",):
                raise AsofError("the new store did not leave WAL mode")
            if carry_vectors:
                create_vector_tables(target)
            target.execute("ATTACH DATABASE ? AS src", (source.as_uri() + "?mode=ro&immutable=1",))
            target.execute("BEGIN")
            counts = write(target, index, decided, turn)
            if carry_vectors:
                counts["vector_counts"] = copy_vectors(target, index)
            target.execute("COMMIT")
            target.execute("DETACH DATABASE src")
            from hermes_lcm.db_bootstrap import drop_trigrams
            drop_trigrams(target)
            target.execute("VACUUM")
            check_indexes(target)
            imported = {"imported_messages": kept_imports(target, index.imported, "messages", "store_id"),
                        "imported_summaries": kept_imports(target, index.imported_nodes, "summary_nodes", "node_id")}
        if any(db.with_name(db.name + suffix).exists() for suffix in ("-wal", "-shm", "-journal")):
            raise AsofError("the new store kept a sidecar")
        for ref in decided["copy"]:  # with its file times: the product orders old-style names by them
            if placement is None:
                shutil.copy2(payloads / ref, out / HOME / PAYLOADS / ref)
            else:
                place_payload(payloads / ref, out / HOME / PAYLOADS / ref, placement)
            (out / HOME / PAYLOADS / ref).chmod(0o600)
        db.chmod(0o600)
        open_check(db, out / HOME)
        with private_file(out / MOMENT) as stream:
            stream.write(json.dumps({"turn": turn, "t_time": decided["t_time"], "session": decided["session"],
                                     **imported, **({"vector_counts": counts["vector_counts"]} if carry_vectors else {})}))
        return {**counts, "payloads": len(decided["copy"]), "absent_references": decided["absent_references"], "left_out": decided["left"], "bytes": db.stat().st_size}


def release_header(device, inode):
    """Close the descriptors that the product's reader keeps on one deleted store.

    ``readonly_store`` keeps one for each file until the process ends: closing it would drop SQLite's locks on
    that file. A deleted store has no locks that matter, and the disk gets its space back only when this is closed."""
    from hermes_lcm import readonly_store as reader

    with reader._HEADER_FDS_LOCK:
        cached = reader._HEADER_FDS.pop((device, inode), None)
        retained = [fd for fd in reader._HEADER_RETAINED_FDS if (os.fstat(fd).st_dev, os.fstat(fd).st_ino) == (device, inode)]
        reader._HEADER_RETAINED_FDS[:] = [fd for fd in reader._HEADER_RETAINED_FDS if fd not in retained]
        for fd in [cached] * (cached is not None) + retained:
            os.close(fd)


def each_moment(source, payloads, turns, work, visit, *, carry_vectors=False, source_conn=None, remove_work=False,
                index_factory=None):
    """Index a closed source once. Call visit(folder, public counts) synchronously for each verified moment;
    visit(None, counts with a fixed reason) for a LeftOut. The folder lives only for that call. Work must be new.
    Returns the seconds spent preparing the shared index. Unexpected build/check failures stop the run."""
    from .check import verify

    source, payloads, work = Path(source).resolve(), Path(payloads).resolve(), Path(work)
    work = work.parent.resolve() / work.name
    refuse_output(work, resolve_leaf=False)
    refuse_source_output(work, source, payloads)
    refuse_live(payloads / "-")
    holder = source_store(source) if source_conn is None else nullcontext((source_conn, None))
    with new_output(work), holder as (conn, _):
        started = time.monotonic()
        index = (index_factory or Index)(in_memory(conn), payloads)
        index_seconds = time.monotonic() - started
        for turn in turns:
            folder = work / f"moment-{turn}" if sqlite_int(turn) else None
            if folder is not None and os.path.lexists(folder):
                raise AsofError("the moment path already exists")
            started = time.monotonic()
            placement = placement_counts()
            created = False
            try:
                try:
                    decided = prepare(index, turn)
                    counts = build(source, payloads, turn, folder, index=index, decided=decided,
                                   carry_vectors=carry_vectors, placement=placement)
                    created = True  # build returned after exclusively creating the folder; it cleans up on failure
                except LeftOut as left:
                    visit(None, {"turn": turn, "reason": left.reason, "build_seconds": time.monotonic() - started})
                    continue
                build_seconds = time.monotonic() - started
                started = time.monotonic()
                if verify(folder, counts=counts, turn=turn):
                    raise AsofError("the rebuilt moment failed verification")
                visit(folder, {**counts, "turn": turn, "build_seconds": build_seconds,
                               "verify_seconds": time.monotonic() - started, "saved_results": placement})
            finally:
                if created and folder.exists():
                    store = (folder / STORE).stat()
                    shutil.rmtree(folder)
                    release_header(store.st_dev, store.st_ino)
        if remove_work:
            work.rmdir()
    return index_seconds
