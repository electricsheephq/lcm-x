"""Check a built store again: nothing from T or later, word indexes match their rows, product read-only open,
marker words. Every message is a fixed string; nothing taken from the store is ever printed."""

import codecs
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError

from .asof import HOME, MOMENT, PAYLOADS, REF, RELATIONS, ROTATION, STORE, AsofError, attached_when_stored, \
    check_indexes, in_memory, open_check, quote, stamp, vector_counts

PRESENT = "(EXISTS (SELECT 1 FROM messages m WHERE m.session_id = {0}) OR {0} = :session)"
PARENT = "(CASE WHEN json_valid(k.value) THEN json_extract(k.value, '$') END)"
KEPT = "EXISTS (SELECT 1 FROM messages m WHERE m.store_id = {})"
LATER = (
    ("a summary whose source is not kept",
     "SELECT 1 FROM summary_nodes n, json_each(n.source_ids) j WHERE NOT EXISTS ("
     "SELECT 1 FROM messages m WHERE n.source_type = 'messages' AND m.store_id = j.value) AND NOT EXISTS ("
     "SELECT 1 FROM summary_nodes c WHERE n.source_type = 'nodes' AND c.node_id = j.value)"),
    ("a summary in a session with no message before T",
     f"SELECT 1 FROM summary_nodes n WHERE NOT {PRESENT.format('n.session_id')}"),
    ("a link made at T or later", "SELECT 1 FROM session_lineage WHERE created_at IS NULL OR created_at >= :t"),
    ("a link to a session with no message before T", "SELECT 1 FROM session_lineage s WHERE NOT "
     f"{PRESENT.format('s.child_session_id')} OR NOT {PRESENT.format('s.parent_session_id')}"),
    ("a rotation link to a session with no message before T",
     "SELECT 1 FROM metadata k WHERE substr(k.key, 1, 29) = 'rotation_predecessor_session:' AND (NOT "
     f"{PRESENT.format('substr(k.key, 30)')} OR NOT {PRESENT.format(PARENT)})"),
    ("a relation made at T or later", f"SELECT 1 FROM message_relations s WHERE s.created_at IS NULL OR s.created_at >= :t OR NOT "
     f"{KEPT.format('s.store_id')} OR (s.related_store_id IS NOT NULL AND NOT {KEPT.format('s.related_store_id')})"),
    ("a binding made at T or later", f"SELECT 1 FROM host_uid_bindings s WHERE s.created_at IS NULL OR s.created_at >= :t OR NOT "
     f"{KEPT.format('s.store_id')}"),
    ("a copy marker made at T or later", "SELECT 1 FROM lcm_message_copy s WHERE s.marked_at IS NULL "
     "OR s.marked_at >= :t OR NOT "
     f"{KEPT.format('s.store_id')} OR (s.copy_of IS NOT NULL AND NOT {KEPT.format('s.copy_of')})"),
)


def index_problem(db):
    """The word and vector index checks inside a transaction that is never
    committed, so a stored artifact is checked as it is now and left unchanged."""
    with closing(in_memory(sqlite3.connect(db, isolation_level=None))) as conn:
        conn.execute("BEGIN")
        try:
            check_indexes(conn)
            return None
        except AsofError as error:
            return str(error)
        finally:
            conn.execute("ROLLBACK")


def digest(path, size=1 << 20):
    value = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(size):
            value.update(block)
    return value.hexdigest()


def fingerprint(folder):
    """Hashes that bind a built moment to the public record: its store, its moment file, and its folder of saved
    results (names, bytes and file times, which the product reads)."""
    folder = Path(folder)
    payloads = folder / HOME / PAYLOADS
    files = hashlib.sha256()
    for path in sorted(payloads.iterdir()) if payloads.is_dir() else ():
        files.update(json.dumps([path.name, digest(path), path.stat().st_mtime_ns]).encode() + b"\n")
    return {"store": digest(folder / STORE), "moment": digest(folder / MOMENT), "saved_results": files.hexdigest()}


class MomentChanged(RehearsalError):
    """A moment's integrity could not be established; saved run work is invalid."""


def checked_fingerprint(folder):
    try:
        return fingerprint(folder)
    except OSError:
        raise MomentChanged("a moment changed during the run") from None


def kept_counts(folder):
    """The public counts that the rebuilt store and its folder show by themselves."""
    from hermes_lcm.readonly_store import open_readonly_connection

    folder = Path(folder)
    payloads = folder / HOME / PAYLOADS
    with closing(open_readonly_connection(folder / STORE)) as conn:
        tables = {name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}

        def count(table, where=""):
            return conn.execute(f"SELECT count(*) FROM {table} {where}").fetchone()[0] if table in tables else 0

        return {"messages": count("messages"), "summaries": count("summary_nodes"),
                "links": count("metadata", f"WHERE substr(key, 1, {len(ROTATION)}) = '{ROTATION}'") +
                count("session_lineage"), "relations": sum(count(table) for table in RELATIONS),
                "payloads": len(list(payloads.iterdir())) if payloads.is_dir() else 0,
                "bytes": (folder / STORE).stat().st_size}


def verify(folder, words=(), expected=None, counts=None, turn=None):
    """Return the problems found in one moment's folder (empty when it passes). With ``expected`` (the public
    record's hashes), a folder that does not match is refused before anything else is read; with ``counts`` (the
    record's), the counts the store shows by itself must equal them; with ``turn`` (the entry's), the folder's own
    turn must be the same."""
    from hermes_lcm.readonly_store import open_readonly_connection

    folder = Path(folder)
    if expected is not None:
        try:
            matches = fingerprint(folder) == expected
        except OSError:
            matches = False
        if not matches:
            return ["the artifact does not match its record"]
    if counts is not None and any(counts[key] != value for key, value in kept_counts(folder).items()):
        return ["a count in the record does not match the store"]
    moment = json.loads((folder / MOMENT).read_text(encoding="utf-8"))
    if turn is not None and moment.get("turn") != turn:  # the public entry's turn against the folder's own
        return ["the moment's turn is not its entry's"]
    imported_messages = dict(moment.get("imported_messages", []))
    imported_summaries = dict(moment.get("imported_summaries", []))

    def message_time(store_id, written):
        return imported_messages.get(store_id, stamp(written))

    def summary_time(node_id, written):
        return imported_summaries.get(node_id, stamp(written))

    db, payloads = folder / STORE, folder / HOME / PAYLOADS
    problems = []
    try:
        open_check(db, folder / HOME)
    except AsofError as error:
        problems.append(str(error))
    problem = index_problem(db)
    if problem and problem not in problems:
        problems.append(problem)
    namings = {}
    with closing(open_readonly_connection(db)) as conn:
        tables = {name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        actual_vectors = vector_counts(conn) or None
        if moment.get("vector_counts") != actual_vectors:
            problems.append("the moment's vector counts do not match the store")
        if counts is not None and counts.get("vector_counts") != actual_vectors:
            problems.append("the record's vector counts do not match the store")
        arguments = {"turn": moment["turn"], "t": moment["t_time"], "session": moment["session"]}
        if any(store_id >= moment["turn"] or message_time(store_id, written) > moment["t_time"]
               for store_id, written in conn.execute("SELECT store_id, ingested_at FROM messages")):
            problems.append("a message from T or later")
        for table, problem in (("summary_nodes", "a summary created at T or later"),
                               ("summary_node_provenance", "a summary published at T or later")):
            if table in tables and any(summary_time(node_id, written) >= moment["t_time"]
                                       for node_id, written in conn.execute(f"SELECT node_id, created_at FROM {table}")):
                problems.append(problem)
        for problem, sql in LATER:
            table = sql.split(" FROM ", 1)[1].split()[0]
            if table in tables and conn.execute(sql, arguments).fetchone():
                problems.append(problem)
        for store_id, written, *texts in conn.execute(
                "SELECT store_id, ingested_at, content, tool_calls FROM messages "
                "WHERE instr(content, 'ref=') > 0 OR instr(tool_calls, 'ref=') > 0"):
            for text in texts:
                for opener, ref in REF.findall(text) if isinstance(text, str) else ():
                    namings.setdefault(ref, []).append((store_id, None, None, message_time(store_id, written),
                                                        opener.startswith("GC'd")))
    for path in sorted(payloads.iterdir()) if payloads.is_dir() else ():
        try:
            written = json.loads(path.read_bytes()).get("created_at")
        except (OSError, ValueError, AttributeError):
            written = None
        if type(written) not in (int, float) or written >= moment["t_time"]:
            problems.append("a saved result written at T or later")
        elif path.name in namings and not attached_when_stored(written, namings[path.name]):
            problems.append("a saved result attached after its row was stored")
        if path.name not in namings:
            problems.append("a saved result no kept message names")
    return problems + marker_hits(db, payloads, words)


def contains(path, words, size=1 << 24):
    """Which words the file holds (any case), read once in overlapping blocks so a large store stays out of memory."""
    needles, found, tail = [word.encode().lower() for word in words], set(), b""
    folded, text_tail = [word.casefold() for word in words], ""
    keep = max(map(len, needles), default=1)
    text_keep = max(map(len, folded), default=1)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    with open(path, "rb") as stream:
        while block := stream.read(size):
            binary = (tail + block).lower()
            text = text_tail + decoder.decode(block).casefold()
            found |= {i for i, needle in enumerate(needles) if needle in binary}
            found |= {i for i, needle in enumerate(folded) if needle in text}
            tail, text_tail = binary[-keep:], text[-text_keep:]
        text = text_tail + decoder.decode(b"", final=True).casefold()
        found |= {i for i, needle in enumerate(folded) if needle in text}
    return found


def marker_hits(db, payloads, words):
    """Where each word appears in a store (any column of any table, the word indexes, the file's bytes) and in
    its folder of saved results. A word is reported by its position in ``words``, a place by a fixed name."""
    from hermes_lcm.readonly_store import open_readonly_connection

    db, payloads = Path(db), Path(payloads)
    hits, words = set(), list(words)
    with closing(open_readonly_connection(db)) as conn:
        tables = [name for (name,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND sql NOT LIKE 'CREATE VIRTUAL%'")]
        for table in tables if words else ():  # one pass over each table for all words
            text = " || ' ' || ".join(f"COALESCE(CAST({quote(row[1])} AS TEXT), '')"
                                      for row in conn.execute(f"PRAGMA table_info({quote(table)})"))
            for (value,) in conn.execute(f"SELECT CAST(({text}) AS BLOB) FROM {quote(table)}"):
                folded = value.decode("utf-8", errors="replace").casefold()
                hits |= {(i, "a table") for i, word in enumerate(words) if word.casefold() in folded}
        for i, word in enumerate(words):
            hits |= {(i, "a word index") for name in ("messages_fts", "messages_fts_stem", "messages_fts_tri", "nodes_fts") if
                     conn.execute(f"SELECT 1 FROM {name} WHERE {name} MATCH ? LIMIT 1", ('"' + word.replace('"', '""') + '"',)).fetchone()}
    hits |= {(i, "the store's bytes") for i in contains(db, words)}
    files = sorted(payloads.iterdir()) if payloads.is_dir() else []
    hits |= {(i, "the saved results") for path in files for i in contains(path, words)}
    return [f"marker {i} in {place}" for i, place in sorted(hits)]
