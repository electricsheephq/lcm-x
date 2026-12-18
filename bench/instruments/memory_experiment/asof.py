"""D2: build a new private store that holds what a store copy held just before turn T.

Nothing is deleted. A fresh store of the current schema is made by the product's own writer classes, and the
rows that existed before T are copied into it with their old ids. Where the store cannot show the state at T,
the build takes today's state limited to what existed before T (see README, "What a store cannot show").
"""

import json
import re
import shutil
import sqlite3
from contextlib import closing, nullcontext
from pathlib import Path

from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError, private_file, refuse_live, source_store

STORE, HOME, PAYLOADS, MOMENT = "store.sqlite3", "home", "lcm-large-outputs", "moment.json"
REASONS = ("turn not found", "the turn is not a person's message", "the turn has no store time",
           "the answer's message is not before the turn", "a summary or saved result shares the turn's time",
           "saved result missing", "unknown table with rows")
# The review's table (review-astra-harness-draft1.md, "D2 table disposition").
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
# The product's two placeholder forms (cloud_copy.EXTERNALIZED_REF_RE and INGEST_PLACEHOLDER_RE).
REF = re.compile(r"\[(?:(?:Externalized|GC'd externalized) (?:tool output|payload)|Externalized LCM ingest payload):"
                 r".*?;\s*ref=([^;\]\s]+)\]")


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


class Index:
    """Everything the builds of one run need from the source, read once (no case reads a whole table again)."""

    def __init__(self, conn, payloads):
        self.conn, self.payloads = conn, Path(payloads)
        tables = [name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        self.tables = set(tables)
        self.unknown = [name for name in tables if name not in KNOWN and not name.startswith("sqlite_")
                        and conn.execute(f"SELECT 1 FROM {quote(name)} LIMIT 1").fetchone()]
        self.first = dict(conn.execute("SELECT session_id, MIN(store_id) FROM messages GROUP BY session_id"))
        self.links = {}
        for key, value in conn.execute("SELECT key, value FROM metadata WHERE substr(key, 1, ?) = ?",
                                       (len(ROTATION), ROTATION)):
            try:
                parent = json.loads(value)
            except (TypeError, ValueError):
                continue
            if isinstance(parent, str) and parent:
                self.links[key[len(ROTATION):]] = parent
        self._read_nodes(conn)
        self.refs = {}
        for store_id, session, conversation, *texts in conn.execute(
                "SELECT store_id, session_id, conversation_id, content, tool_calls FROM messages "
                "WHERE instr(content, 'ref=') > 0 OR instr(tool_calls, 'ref=') > 0 ORDER BY store_id"):
            for text in texts:
                for ref in REF.findall(text) if isinstance(text, str) else ():
                    if Path(ref).name == ref and "\\" not in ref:
                        self.refs.setdefault(ref, []).append((store_id, session, conversation))
        self.written = {}

    def _read_nodes(self, conn):
        self.nodes = {node_id: [session, kind, created, [], []] for node_id, session, kind, created in
                      conn.execute("SELECT node_id, session_id, source_type, created_at FROM summary_nodes")}
        for node_id, value, store_id, session, conversation in conn.execute(
                "SELECT n.node_id, j.value, m.store_id, m.session_id, m.conversation_id FROM summary_nodes n, "
                "json_each(CASE WHEN json_type(n.source_ids) = 'array' THEN n.source_ids ELSE '[]' END) j "
                "LEFT JOIN messages m ON n.source_type = 'messages' AND m.store_id = j.value"):
            entry = self.nodes[node_id]
            if entry[1] == "messages":
                entry[3].append((store_id, session, conversation))
            else:
                entry[4].append(value)
        self.info = {}
        for node_id in self.nodes:
            self._info(node_id, set())

    def _info(self, node_id, path):
        """(provable, latest creation in the subtree, newest leaf message, leaf conversations, its session)."""
        if node_id in self.info:
            return self.info[node_id]
        entry = self.nodes.get(node_id) if type(node_id) is int else None
        if entry is None or node_id in path or entry[2] is None:
            return (False, None, None, frozenset(), None)
        session, kind, created, leaves, children = entry
        ok, latest, newest, conversations, last = kind in ("messages", "nodes") and bool(leaves or children), \
            created, -1, set(), None
        for store_id, leaf_session, conversation in leaves:
            ok = ok and store_id is not None
            if store_id is not None and store_id > newest:
                newest, last = store_id, leaf_session
            conversations.add(conversation)
        for child in children:
            child_ok, child_latest, child_newest, child_conversations, child_last = self._info(child, path | {node_id})
            ok = ok and child_ok
            if child_ok:
                latest = max(latest, child_latest)
                conversations |= child_conversations
                if child_newest > newest:
                    newest, last = child_newest, child_last
        self.info[node_id] = result = (ok, latest, newest, frozenset(conversations), last)
        return result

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
MESSAGES = "WHERE s.store_id < ? ORDER BY s.store_id"  # every message stored before the turn, in store order
LINEAGE = "(s.created_at IS NULL OR s.created_at < ?)"  # a link whose recorded time is T or later did not exist


def node_kept(own, latest, newest, turn, t_time):
    """Created before T, with every source down to the messages stored (or created) before T."""
    return latest < t_time and newest < turn


def owner(today, conversations, last, case):
    """A summary of the case's conversation belongs to the case's session; any other belongs where its sources
    are: its own session if that had messages before T, else the session of its newest source."""
    if case["conversation"] and conversations == {case["conversation"]} or \
            not case["conversation"] and last in case["chain"]:
        return case["session"]
    return today if today in case["sessions"] else last


def candidates(index, turn):
    """The saved results that the kept messages name, with those namings."""
    found = {}
    for ref, namings in index.refs.items():
        kept = [naming for naming in namings if naming[0] < turn]
        if kept:
            found[ref] = kept
    return found


def file_kept(written, t_time):
    return written is not None and written < t_time


def link_kept(child, parent, sessions):
    return child in sessions and parent in sessions  # even if the link itself may be younger (no time)


def plan(index, turn, session, conversation, t_time):
    """Decide every kept summary, its session at T, every saved result and every link, before writing."""
    if index.unknown:
        raise LeftOut("unknown table with rows")
    sessions = {name for name, first in index.first.items() if first < turn}
    links = {child: parent for child, parent in index.links.items() if link_kept(child, parent, sessions)}
    chain, current = {session}, session
    while links.get(current) and links[current] not in chain:  # the case's session and its predecessors
        current = links[current]
        chain.add(current)
    case = {"session": session, "conversation": conversation, "chain": chain, "sessions": sessions}

    nodes, moved = {}, 0
    for node_id, (ok, latest, newest, conversations, last) in index.info.items():
        if not ok:
            continue
        today, own = index.nodes[node_id][0], index.nodes[node_id][2]
        if newest < turn and latest == t_time:
            raise LeftOut("a summary or saved result shares the turn's time")
        if node_kept(own, latest, newest, turn, t_time):
            nodes[node_id] = owner(today, conversations, last, case)
            moved += nodes[node_id] != today
    copy, elsewhere = [], 0
    for ref, kept in candidates(index, turn).items():
        written = index.written_at(ref)
        if written == t_time:
            raise LeftOut("a summary or saved result shares the turn's time")
        if file_kept(written, t_time):
            copy.append(ref)
        elif any(c == conversation if conversation else s in chain for _, s, c in kept):
            raise LeftOut("saved result missing")
        else:
            elsewhere += 1
    return {"sessions": sessions, "links": links, "nodes": nodes, "moved": moved, "copy": copy,
            "elsewhere": elsewhere}


def columns(conn, schema, table):
    return [row[1] for row in conn.execute(f"PRAGMA {schema}.table_info({quote(table)})")]


def copy_rows(conn, table, where, args=(), *, select=None, verb="INSERT"):
    """Copy the source rows that ``where`` selects, with every column the target knows; a source column the
    current schema lacks may only be empty."""
    source, target = columns(conn, "src", table), set(columns(conn, "main", table))
    for name in source:
        if name not in target and conn.execute(
                f"SELECT 1 FROM src.{quote(table)} WHERE {quote(name)} IS NOT NULL LIMIT 1").fetchone():
            raise AsofError("a source column unknown to the current schema holds values")
    names = [name for name in source if name in target]
    values = ", ".join((select or {}).get(name, f"s.{quote(name)}") for name in names)
    return conn.execute(f"{verb} INTO main.{quote(table)} ({', '.join(map(quote, names))}) "
                        f"SELECT {values} FROM src.{quote(table)} s {where}", args).rowcount


def create_empty(db, home):
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.dag import SummaryDAG
    from hermes_lcm.lifecycle_state import LifecycleStateStore
    from hermes_lcm.store import MessageStore

    config = LCMConfig(database_path=str(db), embeddings_enabled=False)
    with (closing(MessageStore(db, ingest_protection_config=config, hermes_home=str(home))),
          closing(SummaryDAG(db)), closing(LifecycleStateStore(db))):
        pass


def write(conn, index, plan_, turn, t_time):
    counts = {}
    version = "SELECT CAST(value AS INTEGER) FROM {}.metadata WHERE key = 'schema_version'"
    if (conn.execute(version.format("src")).fetchone() or (0,))[0] > conn.execute(version.format("main")).fetchone()[0]:
        raise AsofError("the source schema is newer than this build")
    for table in LAZY:
        if table in index.tables and not conn.execute(
                "SELECT 1 FROM main.sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone():
            for (sql,) in conn.execute("SELECT sql FROM src.sqlite_master WHERE tbl_name = ? AND sql IS NOT NULL "
                                       "AND type IN ('table', 'index') ORDER BY type = 'index'", (table,)).fetchall():
                conn.execute(sql)
    conn.execute("CREATE TEMP TABLE keep (node_id INTEGER PRIMARY KEY, session_id TEXT)")
    conn.executemany("INSERT INTO temp.keep VALUES (?, ?)", sorted(plan_["nodes"].items()))
    counts["messages"] = copy_rows(conn, "messages", MESSAGES, (turn,))
    counts["summaries"] = copy_rows(conn, "summary_nodes", "JOIN temp.keep k ON k.node_id = s.node_id "
                                    "ORDER BY s.node_id", select={"session_id": "k.session_id"})
    counts["summaries_left_out"] = len(index.nodes) - counts["summaries"]
    counts["summaries_moved"] = plan_["moved"]
    if "summary_node_provenance" in index.tables:
        copy_rows(conn, "summary_node_provenance", "JOIN temp.keep k ON k.node_id = s.node_id")
    conn.execute("CREATE TEMP TABLE sessions (session_id TEXT PRIMARY KEY)")
    conn.executemany("INSERT INTO temp.sessions VALUES (?)", [(name,) for name in sorted(plan_["sessions"])])
    links = 0
    if "session_lineage" in index.tables:
        links += copy_rows(conn, "session_lineage", "WHERE s.child_session_id IN temp.sessions AND "
                           "s.parent_session_id IN temp.sessions AND " + LINEAGE,
                           (t_time,))
    for child in sorted(plan_["links"]):
        links += conn.execute("INSERT OR REPLACE INTO main.metadata (key, value) SELECT key, value FROM "
                              "src.metadata WHERE key = ?", (ROTATION + child,)).rowcount
    counts["links"] = links
    relations = 0
    for table, where, args in (
            ("message_relations", "s.store_id < ? AND (s.related_store_id IS NULL OR s.related_store_id < ?) "
             "AND (s.created_at IS NULL OR s.created_at < ?)", (turn, turn, t_time)),
            ("host_uid_bindings", "s.store_id < ? AND (s.created_at IS NULL OR s.created_at < ?)", (turn, t_time)),
            ("lcm_message_copy", "s.store_id < ? AND (s.copy_of IS NULL OR s.copy_of < ?) AND s.marked_at < ?",
             (turn, turn, t_time))):
        if table in index.tables:
            relations += copy_rows(conn, table, "WHERE " + where, args)
    counts["relations"] = relations
    if "lcm_migration_state" in index.tables:
        copy_rows(conn, "lcm_migration_state", "", verb="INSERT OR IGNORE")
    return counts


def check_indexes(conn):
    """Each full-text index answers for exactly its content rows (the external-content check, rank 1)."""
    for name, content in FTS.items():
        conn.execute(f"INSERT INTO {name}({name}, rank) VALUES ('integrity-check', 1)")
        if conn.execute(f"SELECT count(*) FROM {name}_docsize").fetchone() != \
                conn.execute(f"SELECT count(*) FROM {content}").fetchone():
            raise AsofError("a full-text index does not cover its rows")


def open_check(db, home):
    """The product's read-only classes must open the store with all three word indexes usable."""
    from hermes_lcm.readonly_store import open_readonly_connection, probe_capabilities

    with closing(open_readonly_connection(db)) as conn:
        caps = probe_capabilities(conn, db)
    if not (caps.fts_messages and caps.fts_nodes and caps.stem):
        raise AsofError("the product's read-only classes refuse the word indexes")
    return caps


def build(source, payloads, turn, out, *, index=None):
    """One store as of the moment just before message ``turn``, in the new folder ``out``.

    Returns public counts; raises LeftOut with a fixed reason when the moment cannot be built."""
    source, payloads, out = Path(source).resolve(), Path(payloads), Path(out)
    refuse_live(payloads / "-")
    holder = source_store(source) if index is None else nullcontext((index.conn, None))
    with holder as (conn, _):
        index = index or Index(conn, payloads)
        session, conversation, t_time = turn_row(conn, turn)
        decided = plan(index, turn, session, conversation, t_time)
        out.mkdir(mode=0o700)
        (out / HOME / PAYLOADS).mkdir(mode=0o700, parents=True)
        db = out / STORE
        create_empty(db, out / HOME)
        with closing(sqlite3.connect(db.as_uri(), uri=True, isolation_level=None)) as target:
            if target.execute("PRAGMA journal_mode=DELETE").fetchone() != ("delete",):
                raise AsofError("the new store did not leave WAL mode")
            target.execute("ATTACH DATABASE ? AS src", (source.as_uri() + "?mode=ro&immutable=1",))
            target.execute("BEGIN")
            counts = write(target, index, decided, turn, t_time)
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
            stream.write(json.dumps({"turn": turn, "t_time": t_time}))
    return {**counts, "payloads": len(decided["copy"]), "payloads_missing_elsewhere": decided["elsewhere"],
            "bytes": db.stat().st_size}
