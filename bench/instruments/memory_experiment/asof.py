"""D2: build a new private store that holds what a store copy held just before turn T.

Nothing is deleted. A fresh store of the current schema is made by the product's own writer classes, and the
rows that existed before T are copied into it with their old ids. Where the store cannot show the state at T,
the build takes today's state limited to what existed before T (see README, "What a store cannot show").
"""

import json
import re
import shutil
import sqlite3
from bisect import bisect_left
from contextlib import closing, nullcontext
from pathlib import Path

from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError, private_file, refuse_live, source_store

STORE, HOME, PAYLOADS, MOMENT = "store.sqlite3", "home", "lcm-large-outputs", "moment.json"
REPO = Path(__file__).resolve().parents[3]
REASONS = ("turn not found", "the turn is not a person's message", "the turn has no store time",
           "the answer's message is not before the turn", "the answer's place and time disagree",
           "a summary or saved result shares the turn's time", "saved result missing", "unknown table with rows")
DISAGREE = "place and time disagree"  # the fixed reason under which such rows are counted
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
)
KNOWN = {*CUT, *KEEP, *FTS, *DROP} | {f"{name}_{part}" for name in (*FTS, "lcm_trajectory_states_fts")
                                      for part in ("data", "idx", "docsize", "config", "content")}
LAZY = ("summary_node_provenance", "message_relations", "session_lineage", "host_uid_bindings", "lcm_message_copy")
ROTATION = "rotation_predecessor_session:"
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


def refuse_output(out):
    """Never write inside a live profile or inside this repository."""
    out = Path(out).absolute()
    refuse_live(out)
    if REPO == out.resolve() or REPO in out.resolve().parents:
        raise AsofError("the output folder is inside the repository")


class Index:
    """Everything the builds of one run need from the source, read once for all moments."""

    def __init__(self, conn, payloads):
        self.conn, self.payloads = conn, Path(payloads)
        tables = [name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        self.tables = set(tables)
        self.unknown = [name for name in tables if name not in KNOWN and not name.startswith("sqlite_")
                        and conn.execute(f"SELECT 1 FROM {quote(name)} LIMIT 1").fetchone()]
        self.links = {}
        for key, value in conn.execute("SELECT key, value FROM metadata WHERE substr(key, 1, ?) = ?",
                                       (len(ROTATION), ROTATION)):
            try:
                parent = json.loads(value)
            except (TypeError, ValueError):
                continue
            if isinstance(parent, str) and parent:
                self.links[key[len(ROTATION):]] = parent
        self._read_messages(conn)
        self._read_nodes(conn)
        self.provenance = self._rows(conn, "summary_node_provenance")
        self.migrations = self._rows(conn, "lcm_migration_state")
        self.refs = {}
        for store_id, session, conversation, written, *texts in conn.execute(
                "SELECT store_id, session_id, conversation_id, ingested_at, content, tool_calls FROM messages "
                "WHERE instr(content, 'ref=') > 0 OR instr(tool_calls, 'ref=') > 0 ORDER BY store_id"):
            for text in texts:
                for opener, ref in REF.findall(text) if isinstance(text, str) else ():
                    if Path(ref).name == ref and "\\" not in ref:
                        self.refs.setdefault(ref, []).append(
                            (store_id, session, conversation, stamp(written), opener.startswith("GC'd")))
        self.written = {}

    def _rows(self, conn, table):
        if table not in self.tables:
            return [], []
        cursor = conn.execute(f"SELECT * FROM {quote(table)}")
        return [column[0] for column in cursor.description], cursor.fetchall()

    def _read_messages(self, conn):
        """One pass in store order: each session's earliest times (to tell which had messages before T), and every
        row whose time is earlier than a row placed before it (the only rows where place and time can disagree)."""
        self.sessions, self.inverted, latest = {}, {}, -LATE
        for store_id, session, written in conn.execute(
                "SELECT store_id, session_id, ingested_at FROM messages ORDER BY store_id"):
            written = stamp(written)
            lows = self.sessions.setdefault(session, [])
            if not lows or written < lows[-1][1]:
                lows.append((store_id, written))
            if written < latest or written == LATE:
                self.inverted[store_id] = written
            if written != LATE:  # a row without a time marks only itself
                latest = max(latest, written)

    def _read_nodes(self, conn):
        self.node_columns, rows = self._rows(conn, "summary_nodes")
        self.node_rows = {row[0]: row for row in rows}
        self.nodes = {node_id: [session, kind, stamp(created), [], []] for node_id, session, kind, created in
                      conn.execute("SELECT node_id, session_id, source_type, created_at FROM summary_nodes")}
        for node_id, value, store_id, session, conversation, written in conn.execute(
                "SELECT n.node_id, j.value, m.store_id, m.session_id, m.conversation_id, m.ingested_at "
                "FROM summary_nodes n, "
                "json_each(CASE WHEN json_type(n.source_ids) = 'array' THEN n.source_ids ELSE '[]' END) j "
                "LEFT JOIN messages m ON n.source_type = 'messages' AND m.store_id = j.value"):
            entry = self.nodes[node_id]
            if entry[1] == "messages":
                entry[3].append((store_id, session, conversation, stamp(written)))
            else:
                entry[4].append(value)
        self.order = sorted(self.nodes)
        self.running, latest = [], -LATE  # the latest creation among each node and all lower-numbered ones
        for node_id in self.order:
            latest = max(latest, self.nodes[node_id][2])
            self.running.append(latest)
        self.info = {}
        for node_id in self.order:
            self._info(node_id, set())

    def _info(self, node_id, path):
        """(provable, latest creation in the subtree, newest leaf, latest leaf time, leaf conversations,
        leaf sessions, the newest leaf's session)."""
        if node_id in self.info:
            return self.info[node_id]
        entry = self.nodes.get(node_id) if type(node_id) is int else None
        if entry is None or node_id in path:
            return (False, LATE, LATE, LATE, frozenset(), frozenset(), None)
        session, kind, created, leaves, children = entry
        ok = kind in ("messages", "nodes") and bool(leaves or children) and created != LATE
        latest, newest, leaf_time, conversations, sessions, last = created, -1, -LATE, set(), set(), None
        for store_id, leaf_session, conversation, written in leaves:
            ok = ok and store_id is not None
            if store_id is not None and store_id > newest:
                newest, last = store_id, leaf_session
            leaf_time = max(leaf_time, written)
            conversations.add(conversation)
            sessions.add(leaf_session)
        for child in children:
            info = self._info(child, path | {node_id})
            ok = ok and info[0]
            if info[0]:
                latest, leaf_time = max(latest, info[1]), max(leaf_time, info[3])
                conversations |= info[4]
                sessions |= info[5]
                if info[2] > newest:
                    newest, last = info[2], info[6]
        self.info[node_id] = result = (ok, latest, newest, leaf_time, frozenset(conversations), frozenset(sessions),
                                       last)
        return result

    def present(self, session, turn, cut):
        """The session had a message whose place and time are both before T."""
        lows = self.sessions.get(session, ())
        position = bisect_left(lows, (turn,)) - 1
        return position >= 0 and lows[position][1] <= cut

    def first_late(self, cut):
        """The lowest summary number created at or after T: no summary from it on is before T."""
        position = bisect_left(self.running, cut)
        return self.order[position] if position < len(self.order) else LATE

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


def turn_row(conn, turn):
    row = conn.execute("SELECT role, session_id, conversation_id, ingested_at FROM messages WHERE store_id = ?",
                       (turn,)).fetchone()
    if row is None:
        raise LeftOut("turn not found")
    if row[0] != "user":
        raise LeftOut("the turn is not a person's message")
    if type(row[3]) not in (int, float):
        raise LeftOut("the turn has no store time")
    return row[1], row[2], float(row[3])


# The rules of D2, one place each (the tests take each out and expect the proof to fail).
MESSAGES = "WHERE s.store_id < ? AND s.ingested_at <= ? ORDER BY s.store_id"  # place AND time before T
LINEAGE = "(s.created_at IS NULL OR s.created_at < ?)"  # a link whose recorded time is T or later did not exist


def cut_time(index, turn, t_time):
    """The time against which summaries, saved results and links are read: the earliest store time of the turn and
    of every message placed after it. A clock set back after T shows here (an addition to D2, whose own rules do
    not see a summary written after the step over early messages); messages keep the turn's own time."""
    return min([t_time, *(w for store_id, w in index.inverted.items() if store_id > turn)])


def node_kept(node_id, first_late, latest, newest, leaf_time, turn, cut, t_time):
    """Created before T with no lower-numbered summary created at or after T, and every source, down to the
    messages, stored (place and time) before T."""
    return node_id < first_late and latest < cut and newest < turn and leaf_time <= t_time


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


def file_kept(written, cut):
    return written is not None and written < cut


def attached_when_stored(written, namings):
    """A file counts only if it existed when its naming row was stored. A transcript collection is always a later
    update of the row it rewrites, so a file it attached never counts, whatever the times say."""
    return all(not collected and written <= row_time for _, _, _, row_time, collected in namings)


def link_kept(child, parent, sessions):
    return child in sessions and parent in sessions  # even if the link itself may be younger (no time)


def plan(index, turn, session, conversation, t_time):
    """Decide every kept summary, its owner at T, every saved result and every link, before writing."""
    if index.unknown:
        raise LeftOut("unknown table with rows")
    cut = cut_time(index, turn, t_time)
    present = {name for name in index.sessions if index.present(name, turn, t_time)} | {session}
    links = {child: parent for child, parent in index.links.items() if link_kept(child, parent, present)}
    chain, current = set(), session
    while current and current not in chain:  # the case's session and the sessions handed over to it
        chain.add(current)
        current = links.get(current)

    def in_case(leaf_session, leaf_conversation):
        return leaf_session in chain or bool(conversation) and leaf_conversation == conversation

    first_late = index.first_late(cut)
    nodes, moved, disagree = {}, 0, 0
    for node_id in index.order:
        ok, latest, newest, leaf_time, conversations, sessions, last = index.info[node_id]
        today, own = index.nodes[node_id][0], index.nodes[node_id][2]
        disagree += own < cut and node_id > first_late
        if not ok:
            continue
        if node_id == first_late and own == cut and newest < turn and leaf_time <= t_time:
            raise LeftOut("a summary or saved result shares the turn's time")
        if node_kept(node_id, first_late, latest, newest, leaf_time, turn, cut, t_time):
            tie = session if conversation and conversations == {conversation} and session in sessions else last
            nodes[node_id] = owner(today, index.links, present, tie)
            moved += nodes[node_id] != today
    copy, missing, namers, files_disagree = [], 0, set(), 0
    for ref, kept in candidates(index, turn, t_time).items():
        written = index.written_at(ref)
        if written == cut:
            raise LeftOut("a summary or saved result shares the turn's time")
        if file_kept(written, cut) and attached_when_stored(written, kept):
            copy.append(ref)
            continue
        files_disagree += file_kept(written, cut)
        if any(in_case(s, c) for _, s, c, _, _ in kept):
            raise LeftOut("saved result missing")
        missing += 1
        namers |= {naming[0] for naming in kept}
    rows_after = sum(store_id > turn and written < t_time for store_id, written in index.inverted.items())
    rows_before = 0
    if any(store_id <= turn for store_id in index.inverted):
        rows_before = index.conn.execute("SELECT count(*) FROM messages WHERE store_id < ? AND "
                                         "(ingested_at IS NULL OR ingested_at > ?)", (turn, t_time)).fetchone()[0]
    return {"cut": cut, "t_time": t_time, "sessions": present, "links": links, "nodes": nodes, "moved": moved, "copy": copy,
            "missing": missing, "namers": namers,
            "disagree": {"messages": rows_before + rows_after, "summaries": disagree, "saved_results": files_disagree}}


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


def write(conn, index, plan_, turn):
    cut, counts = plan_["cut"], {}
    version = "SELECT CAST(value AS INTEGER) FROM {}.metadata WHERE key = 'schema_version'"
    if (conn.execute(version.format("src")).fetchone() or (0,))[0] > conn.execute(version.format("main")).fetchone()[0]:
        raise AsofError("the source schema is newer than this build")
    for table in LAZY:
        if table in index.tables and not conn.execute(
                "SELECT 1 FROM main.sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone():
            for (sql,) in conn.execute("SELECT sql FROM src.sqlite_master WHERE tbl_name = ? AND sql IS NOT NULL "
                                       "AND type IN ('table', 'index') ORDER BY type = 'index'", (table,)).fetchall():
                conn.execute(sql)
    counts["messages"] = copy_rows(conn, "messages", MESSAGES, (turn, plan_["t_time"]))
    session = index.node_columns.index("session_id")
    kept = [(*row[:session], plan_["nodes"][node_id], *row[session + 1:])
            for node_id, row in sorted(index.node_rows.items()) if node_id in plan_["nodes"]]
    counts["summaries"] = insert_rows(conn, "summary_nodes", index.node_columns, kept)
    counts["summaries_left_out"] = len(index.nodes) - counts["summaries"]
    counts["summaries_moved"] = plan_["moved"]
    names, rows = index.provenance
    if names:
        insert_rows(conn, "summary_node_provenance", names, [row for row in rows if row[0] in plan_["nodes"]])
    conn.execute("CREATE TEMP TABLE sessions (session_id TEXT PRIMARY KEY)")
    conn.executemany("INSERT INTO temp.sessions VALUES (?)", [(name,) for name in sorted(plan_["sessions"])])
    links = 0
    if "session_lineage" in index.tables:
        links += copy_rows(conn, "session_lineage", "WHERE s.child_session_id IN temp.sessions AND "
                           "s.parent_session_id IN temp.sessions AND " + LINEAGE, (cut,))
    for child in sorted(plan_["links"]):
        links += conn.execute("INSERT OR REPLACE INTO main.metadata (key, value) SELECT key, value FROM "
                              "src.metadata WHERE key = ?", (ROTATION + child,)).rowcount
    counts["links"] = links
    kept_row = "EXISTS (SELECT 1 FROM main.messages k WHERE k.store_id = s.{})"
    relations = 0  # each read through its store id index up to the turn, never whole
    for table, where in (
            ("message_relations", f"{kept_row.format('store_id')} AND (s.related_store_id IS NULL OR "
             f"{kept_row.format('related_store_id')}) AND (s.created_at IS NULL OR s.created_at < ?)"),
            ("host_uid_bindings", f"{kept_row.format('store_id')} AND (s.created_at IS NULL OR s.created_at < ?)"),
            ("lcm_message_copy", f"{kept_row.format('store_id')} AND (s.copy_of IS NULL OR "
             f"{kept_row.format('copy_of')}) AND s.marked_at < ?")):
        if table in index.tables:
            relations += copy_rows(conn, table, "WHERE s.store_id < ? AND " + where, (turn, cut))
    counts["relations"] = relations
    names, rows = index.migrations
    if names:
        insert_rows(conn, "lcm_migration_state", names, rows, verb="INSERT OR IGNORE")
    return counts


def check_indexes(conn):
    """Each full-text index answers for exactly its content rows (the external-content check, rank 1)."""
    for name, content in FTS.items():
        try:
            conn.execute(f"INSERT INTO {name}({name}, rank) VALUES ('integrity-check', 1)")
        except sqlite3.DatabaseError:
            raise AsofError("a word index does not match its rows") from None
        if conn.execute(f"SELECT count(*) FROM {name}_docsize").fetchone() != \
                conn.execute(f"SELECT count(*) FROM {content}").fetchone():
            raise AsofError("a word index does not match its rows")


def open_check(db, home):
    """The product's read-only classes must open the store with all three word indexes usable."""
    from hermes_lcm.readonly_store import open_readonly_connection, probe_capabilities

    with closing(open_readonly_connection(db)) as conn:
        caps = probe_capabilities(conn, db)
    if not (caps.fts_messages and caps.fts_nodes and caps.stem):
        raise AsofError("the product's read-only classes refuse the word indexes")
    return caps


def prepare(index, turn):
    """The turn's checks and the plan of its moment; raises LeftOut."""
    session, conversation, t_time = turn_row(index.conn, turn)
    return {**plan(index, turn, session, conversation, t_time), "session": session}


def build(source, payloads, turn, out, *, index=None, decided=None):
    """One store as of the moment just before message ``turn``, in the new folder ``out``.

    Returns public counts; raises LeftOut with a fixed reason when the moment cannot be built."""
    source, payloads, out = Path(source).resolve(), Path(payloads), Path(out)
    refuse_live(payloads / "-")
    refuse_output(out)
    holder = source_store(source) if index is None else nullcontext((index.conn, None))
    with holder as (conn, _):
        index = index or Index(conn, payloads)
        decided = decided or prepare(index, turn)
        out.mkdir(mode=0o700)
        (out / HOME).mkdir(mode=0o700)
        (out / HOME / PAYLOADS).mkdir(mode=0o700)
        db = out / STORE
        create_empty(db, out / HOME)
        with closing(sqlite3.connect(db.as_uri(), uri=True, isolation_level=None)) as target:
            if target.execute("PRAGMA journal_mode=DELETE").fetchone() != ("delete",):
                raise AsofError("the new store did not leave WAL mode")
            target.execute("ATTACH DATABASE ? AS src", (source.as_uri() + "?mode=ro&immutable=1",))
            target.execute("BEGIN")
            counts = write(target, index, decided, turn)
            target.execute("COMMIT")
            target.execute("DETACH DATABASE src")
            check_indexes(target)
        if any(db.with_name(db.name + suffix).exists() for suffix in ("-wal", "-shm", "-journal")):
            raise AsofError("the new store kept a sidecar")
        for ref in decided["copy"]:
            shutil.copyfile(payloads / ref, out / HOME / PAYLOADS / ref)
            (out / HOME / PAYLOADS / ref).chmod(0o600)
        db.chmod(0o600)
        open_check(db, out / HOME)
        with private_file(out / MOMENT) as stream:
            stream.write(json.dumps({"turn": turn, "t_time": decided["t_time"], "cut": decided["cut"],
                                     "session": decided["session"]}))
    return {**counts, "payloads": len(decided["copy"]), "payloads_missing": decided["missing"],
            "disagree": decided["disagree"], "bytes": db.stat().st_size}
