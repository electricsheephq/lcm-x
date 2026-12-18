"""Check a built store again: nothing from T or later, indexes whole, product read-only open, marker words."""

import json
from contextlib import closing
from pathlib import Path

from .asof import FTS, HOME, MOMENT, PAYLOADS, REF, STORE, AsofError, open_check, quote

LATER = (
    ("a message from the turn or later", "SELECT 1 FROM messages WHERE store_id >= :turn"),
    ("a summary created at T or later", "SELECT 1 FROM summary_nodes WHERE created_at IS NULL OR created_at >= :t"),
    ("a summary whose source is not kept",
     "SELECT 1 FROM summary_nodes n, json_each(n.source_ids) j WHERE NOT EXISTS ("
     "SELECT 1 FROM messages m WHERE n.source_type = 'messages' AND m.store_id = j.value) AND NOT EXISTS ("
     "SELECT 1 FROM summary_nodes c WHERE n.source_type = 'nodes' AND c.node_id = j.value)"),
    ("a summary in a session with no message before T", "SELECT 1 FROM summary_nodes n WHERE NOT EXISTS ("
     "SELECT 1 FROM messages m WHERE m.session_id = n.session_id)"),
    ("a link made at T or later", "SELECT 1 FROM session_lineage WHERE created_at >= :t"),
    ("a link to a session with no message before T", "SELECT 1 FROM session_lineage s WHERE NOT EXISTS ("
     "SELECT 1 FROM messages m WHERE m.session_id = s.child_session_id) OR NOT EXISTS ("
     "SELECT 1 FROM messages m WHERE m.session_id = s.parent_session_id)"),
    ("a rotation link to a session with no message before T", "SELECT 1 FROM metadata k WHERE "
     "substr(k.key, 1, 29) = 'rotation_predecessor_session:' AND (NOT EXISTS (SELECT 1 FROM messages m "
     "WHERE m.session_id = substr(k.key, 30)) OR NOT EXISTS (SELECT 1 FROM messages m "
     "WHERE m.session_id = CASE WHEN json_valid(k.value) THEN json_extract(k.value, '$') END))"),
    ("a relation made at T or later", "SELECT 1 FROM message_relations WHERE created_at >= :t "
     "OR store_id >= :turn OR related_store_id >= :turn"),
    ("a binding made at T or later", "SELECT 1 FROM host_uid_bindings WHERE created_at >= :t OR store_id >= :turn"),
    ("a copy marker made at T or later", "SELECT 1 FROM lcm_message_copy WHERE marked_at >= :t OR store_id >= :turn"),
)


def verify(folder, words=()):
    """Return the problems found in one moment's folder (empty when it passes)."""
    from hermes_lcm.readonly_store import open_readonly_connection

    folder = Path(folder)
    moment = json.loads((folder / MOMENT).read_text(encoding="utf-8"))
    db, payloads = folder / STORE, folder / HOME / PAYLOADS
    problems = []
    try:
        open_check(db, folder / HOME)
    except AsofError as error:
        problems.append(str(error))
    with closing(open_readonly_connection(db)) as conn:
        tables = {name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        arguments = {"turn": moment["turn"], "t": moment["t_time"]}
        for problem, sql in LATER:
            table = sql.split(" FROM ", 1)[1].split()[0]
            if table in tables and conn.execute(sql, arguments).fetchone():
                problems.append(problem)
        for name, content in FTS.items():
            key = "store_id" if content == "messages" else "node_id"
            if conn.execute(f"SELECT count(*) FROM {name}_docsize").fetchone() != \
                    conn.execute(f"SELECT count(*) FROM {content}").fetchone() or conn.execute(
                        f"SELECT 1 FROM {name}_docsize d WHERE NOT EXISTS "
                        f"(SELECT 1 FROM {content} c WHERE c.{key} = d.id) LIMIT 1").fetchone():
                problems.append(f"index {name} is not whole")
        named = {ref for (text,) in conn.execute(
            "SELECT content FROM messages WHERE instr(content, 'ref=') > 0 UNION ALL "
            "SELECT tool_calls FROM messages WHERE instr(tool_calls, 'ref=') > 0")
            for ref in (REF.findall(text) if isinstance(text, str) else ())}
    for path in sorted(payloads.iterdir()):
        try:
            written = json.loads(path.read_bytes()).get("created_at")
        except (OSError, ValueError, AttributeError):
            written = None
        if type(written) not in (int, float) or written >= moment["t_time"]:
            problems.append("a saved result written at T or later")
        if path.name not in named:
            problems.append("a saved result no kept message names")
    return problems + marker_hits(db, payloads, words)


def contains(path, words, size=1 << 24):
    """Which words the file holds (any case), read once in overlapping blocks so a large store stays out of memory."""
    needles, found, tail = [word.lower().encode() for word in words], set(), b""
    keep = max(map(len, needles), default=1)
    with open(path, "rb") as stream:
        while block := stream.read(size):
            text = (tail + block).lower()
            found |= {i for i, needle in enumerate(needles) if needle in text}
            tail = block[-keep:]
    return found


def marker_hits(db, payloads, words):
    """Where each word appears in a store (any column of any table, the word indexes, the file's bytes) and in
    its folder of saved results. Words are reported by their position in ``words``, never spelled out."""
    from hermes_lcm.readonly_store import open_readonly_connection

    db, payloads = Path(db), Path(payloads)
    hits, words = [], list(words)
    with closing(open_readonly_connection(db)) as conn:
        tables = [name for (name,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND sql NOT LIKE 'CREATE VIRTUAL%'")]
        for table in tables if words else ():  # one pass over each table for all words
            text = " || ' ' || ".join(f"COALESCE(CAST({quote(row[1])} AS TEXT), '')"
                                      for row in conn.execute(f"PRAGMA table_info({quote(table)})"))
            flags = conn.execute("SELECT " + ", ".join(f"MAX(instr(lower({text}), lower(?{i + 1})) > 0)"
                                                       for i in range(len(words))) + f" FROM {quote(table)}",
                                 words).fetchone()
            hits += [(i, f"table {table}") for i, flag in enumerate(flags) if flag]
        for i, word in enumerate(words):
            hits += [(i, f"index {name}") for name in FTS if conn.execute(
                f"SELECT 1 FROM {name} WHERE {name} MATCH ? LIMIT 1", ('"' + word + '"',)).fetchone()]
    hits += [(i, "store bytes") for i in contains(db, words)]
    files = set().union(*(contains(path, words) for path in sorted(payloads.iterdir())))
    hits += [(i, "saved results") for i in files]
    return [f"marker {i} in {place}" for i, place in sorted(hits)]
