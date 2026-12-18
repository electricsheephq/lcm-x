"""D4 and D5: the prompt of each arm at T, from one rebuilt moment, read with the product's read-only classes.

The evidence (the summaries the product's assembler places, in its order) and the tail (the messages no summary
covered at T) are fixed once for a case; each arm then only renders them. An arm's own text (its note, its extra
block, its opened summaries beyond A's) comes out of a reserve that every arm sets aside."""

import json
import sqlite3
import time
from contextlib import ExitStack, closing
from copy import copy
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import SimpleNamespace

from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError

from .asof import HOME, MOMENT, PAYLOADS, STORE

WINDOW, RESERVE = 200_000, 20_000
SYSTEM = ("You are the assistant of the conversation below, at the moment of the person's last message. Answer that "
          "message as briefly as you can. Use a tool when what you see does not hold what you need.")
SEPARATOR = "\n\n---\n\n"  # the assembler's, between summary parts
EXTRA_HEAD = "[Given with this moment, written before it]\n"
QUESTION_HEAD = "user: "
# The product's note (LCMEngine._append_lcm_note_to_content) names four of the reader's tools; arm G has none of
# them, so its note names its own tool instead. A changed product note stops the run here.
NOTE_TOOLS = ("Tools: lcm_recall find facts from any earlier session, lcm_grep search, lcm_describe inspect DAG, "
              "lcm_expand recover details. ")
NOTE_EXPAND = 'lcm_expand(externalized_ref="R") returns it'
SEARCH_TOOLS = "Tool: search finds lines of a fixed text export of this store. "
SEARCH_EXPAND = 'search for R finds it'


@dataclass(frozen=True)
class Arm:
    """What an arm changes; every field left at its default is A's."""
    differs: str
    dated: bool = True       # the summaries say which days they cover
    opened: bool = False     # upper summaries opened into their first-level ones, for the prompt only
    search: bool = False     # one bounded search over a text export instead of the LCM-X tools
    extra: bool = False      # a text given with the case, dated before T


ARMS = {
    "0": Arm("the summaries carry no dates", dated=False),
    "A": Arm("the base: dated summaries and the LCM-X tools"),
    "N": Arm("the upper summaries are opened into their first-level ones for the prompt", opened=True),
    "G": Arm("one bounded search over a fixed text export of the same store, no LCM-X tools", search=True),
    "X": Arm("A plus a text given with the case and dated before T", extra=True),
    "A2": Arm("A a second time"),
}
BASE = Arm(ARMS["A"].differs)
# Why a case is left out for every arm, or for one arm.
NO_QUESTION, NO_ROOM = "the case has no question", "the window holds no evidence"
MISMATCH, UNDATED = "the assembler's text does not match its parts", "a summary of arm A carries no date"
CASE_REASONS = (NO_QUESTION, NO_ROOM, MISMATCH, UNDATED)
NO_EXTRA, OVER = "no text given with the case dated before T", "the arm's own text does not fit the reserve"
ARM_REASONS = (NO_EXTRA, OVER)


class Refused(RehearsalError):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def changed(arm):
    """The fields in which an arm differs from A."""
    return {f.name for f in fields(Arm) if f.name != "differs" and getattr(arm, f.name) != getattr(BASE, f.name)}


def count(text):
    from hermes_lcm.tokens import count_tokens

    return count_tokens(text) if text else 0


def product_note():
    from hermes_lcm.engine import LCMEngine

    note = LCMEngine._append_lcm_note_to_content("").strip()
    if NOTE_TOOLS not in note or NOTE_EXPAND not in note:
        raise RehearsalError("the product's note changed")
    return note


def note_for(arm):
    note = product_note()
    if arm.search:
        note = note.replace(NOTE_TOOLS, SEARCH_TOOLS).replace(NOTE_EXPAND, SEARCH_EXPAND)
    return note


def line(row):
    """One stored message as the tail shows it: its role and its text, with the calls it made."""
    from hermes_lcm.message_content import normalize_content_value

    role, content, calls, tool = row
    text = normalize_content_value(content) or ""
    if role == "tool":
        return f"tool result ({tool or 'tool'}): {text}"
    try:
        calls = json.loads(calls) if calls else []
    except ValueError:
        calls = []
    for call in calls if isinstance(calls, list) else ():
        function = call.get("function") if isinstance(call, dict) else None
        if isinstance(function, dict):
            text += f"\n(calls {function.get('name')} with {function.get('arguments')})"
    return f"{role}: {text.strip()}"


@dataclass
class Evidence:
    question: str
    nodes: list        # the summaries the assembler placed, in its order
    summary_tokens: int  # arm A's rendering of them
    tail: list         # store ids of the tail, in store order
    tail_text: str
    reserve: int
    left: dict = field(default_factory=dict)  # summaries and tail messages that did not fit, counted


@dataclass
class Prompt:
    sections: dict
    tools: list

    @property
    def system(self):
        return self.sections["system"] + "\n\n" + self.sections["note"]

    @property
    def user(self):
        return "\n\n".join(self.sections[k] for k in ("summaries", "extra", "tail", "question") if self.sections[k])


def undeadlined(derive):
    """The product gives a summary's date lookup 100 ms; a loaded machine must not take arm A's dates away."""
    from unittest.mock import patch

    def call(*args, **kwargs):
        from hermes_lcm import engine as engine_module, summary_stamps

        still = SimpleNamespace(**{**vars(time), "monotonic": lambda: 0.0})
        with patch.object(engine_module, "time", still), patch.object(summary_stamps, "time", still):
            return derive(*args, **kwargs)

    return call


class Moment:
    """One store as of T, opened with the product's read-only classes; nothing is written."""

    def __init__(self, db, home, session, t_time):
        self.db, self.home, self.session, self.t_time = Path(db), Path(home), session, t_time
        self._parts, self._tail_rows, self._frontier = {}, None, None

    @classmethod
    def from_folder(cls, folder):
        moment = json.loads((Path(folder) / MOMENT).read_text(encoding="utf-8"))
        return cls(Path(folder) / STORE, Path(folder) / HOME, moment["session"], moment["t_time"])

    def config(self):
        from hermes_lcm.config import LCMConfig

        return LCMConfig(database_path=str(self.db), embeddings_enabled=False, summary_coverage_line_legacy=True)

    def __enter__(self):
        from hermes_lcm.engine import LCMEngine
        from hermes_lcm.readonly_store import (ReadOnlyMessageStore, ReadOnlySummaryDAG, open_readonly_connection,
                                               probe_capabilities)

        self._stack = ExitStack()
        store_conn = self._stack.enter_context(closing(open_readonly_connection(self.db)))
        dag_conn = self._stack.enter_context(closing(open_readonly_connection(self.db)))
        caps = probe_capabilities(store_conn, self.db)
        config = self.config()
        engine = LCMEngine(config, hermes_home=str(self.home))
        engine._store = ReadOnlyMessageStore(self.db, store_conn, config=config, hermes_home=str(self.home),
                                             stem_usable=caps.stem, fts_usable=caps.fts_messages)
        engine._dag = ReadOnlySummaryDAG(self.db, dag_conn, fts_usable=caps.fts_nodes,
                                         provenance_table=caps.summary_node_provenance,
                                         event_time_dates=config.event_time_dates)
        engine._lifecycle = engine._assertions = engine._query_views = None
        engine._storage_ready = True
        engine._session_id = self.session
        engine._derive_legacy_coverage_line = undeadlined(engine._derive_legacy_coverage_line)
        self.engine, self.conn = engine, store_conn
        return self

    def __exit__(self, *exc):
        self._stack.close()

    def node(self, node_id):
        return self.engine._dag.get_node(node_id)

    def part(self, node_id, dated):
        """One summary as the assembler renders it: dated as A, or without any coverage line."""
        from hermes_lcm.summary_prefix import _summary_part_text
        from hermes_lcm.summary_stamps import strip_leading_coverage_lines

        if (node_id, dated) not in self._parts:
            node = self.node(node_id)
            if dated:
                text = self.engine._render_summary_part(node, persist=False, trial_lines={})
            else:
                plain = copy(node)
                plain.summary = strip_leading_coverage_lines(node.summary)
                text = _summary_part_text(plain, include_legacy=False)
            self._parts[node_id, dated] = text
        return self._parts[node_id, dated]

    def opened(self, node_ids):
        """Each upper summary replaced by its first-level ones, in source order; no summary twice."""
        found = []

        def walk(node_id):
            node = self.node(node_id)
            if node is None or node.depth == 0 or node.source_type != "nodes":
                if node is not None and node_id not in found:
                    found.append(node_id)
                return
            for child in node.source_ids:
                walk(child)

        for node_id in node_ids:
            walk(node_id)
        return found

    def assembled(self, budget):
        """The summaries the product's assembler places under ``budget`` tokens, in the mode that writes nothing."""
        from hermes_lcm.summary_prefix import _LCM_SUMMARY_PART_HEADER_RE

        rows = self.engine._assemble_context(None, [], assembly_cap_override=budget, include_lcm_note=False,
                                             persist=False)
        content = rows[0]["content"] if rows else ""
        if len(rows) > 1 or not isinstance(content, str):
            raise Refused(MISMATCH)
        ids, position = [], 0
        while position < len(content):  # each part verified byte for byte, as the product verifies a prefix
            header = _LCM_SUMMARY_PART_HEADER_RE.match(content, position)
            if header is None:
                raise Refused(MISMATCH)
            node_id = int(header.group(2))
            part = self.part(node_id, True)
            if not content.startswith(part, position):
                raise Refused(MISMATCH)
            ids.append(node_id)
            position += len(part)
            if content.startswith(SEPARATOR, position) and position + len(SEPARATOR) < len(content):
                position += len(SEPARATOR)
        return ids, content

    def frontier(self):
        """Every summary of the session that no higher one condensed: what the assembler could place (read once)."""
        if self._frontier is None:
            rows = self.conn.execute("SELECT node_id, source_type, source_ids FROM summary_nodes WHERE session_id = ?",
                                     (self.session,)).fetchall()
            under = {child for _, kind, ids in rows if kind == "nodes" for child in json.loads(ids or "[]")}
            self._frontier = [node_id for node_id, _, _ in rows if node_id not in under]
        return self._frontier

    def chain(self):
        """The case's session and the sessions handed over to it (the rotation links of the rebuilt store)."""
        found, current = [self.session], self.session
        while True:
            parent = self.engine._store.read_metadata_json(f"rotation_predecessor_session:{current}")
            if not isinstance(parent, str) or not parent or parent in found:
                return found
            found.append(parent)
            current = parent

    def tail_rows(self):
        """The messages of the chain that no summary of the rebuilt store covers, in store order (read once)."""
        if self._tail_rows is None:
            covered = {value for (value,) in self.conn.execute(
                "SELECT j.value FROM summary_nodes n, json_each(CASE WHEN json_valid(n.source_ids) THEN n.source_ids "
                "ELSE '[]' END) j WHERE n.source_type = 'messages'")}
            sessions = self.chain()
            rows = self.conn.execute(
                f"SELECT store_id, role, content, tool_calls, tool_name FROM messages WHERE session_id IN "
                f"({', '.join('?' * len(sessions))}) ORDER BY store_id", sessions).fetchall()
            self._tail_rows = [(row[0], line(row[1:])) for row in rows if row[0] not in covered]
        return self._tail_rows


def evidence(moment, question, *, window=WINDOW, reserve=RESERVE):
    """The summaries and the tail of a case, fixed once for every arm."""
    if not question:
        raise Refused(NO_QUESTION)
    budget = window - reserve - count(SYSTEM) - count(QUESTION_HEAD + question)
    if budget <= 0:
        raise Refused(NO_ROOM)
    nodes, content = moment.assembled(budget)
    for node_id in nodes:
        if moment.node(node_id).source_ids and "\nCovers: " not in moment.part(node_id, True):
            raise Refused(UNDATED)
    used = count(content)
    tail, room = [], budget - used
    rows = moment.tail_rows()
    for store_id, text in reversed(rows):  # the newest messages that fit, without a gap
        cost = count(text + "\n\n")
        if cost > room:
            break
        tail.insert(0, (store_id, text))
        room -= cost
    while tail and tail[0][1].startswith("tool result ("):  # a result whose call fell out goes with it
        tail.pop(0)
    left = {"summaries": len(set(moment.frontier()) - set(nodes)), "tail": len(rows) - len(tail)}
    return Evidence(question, nodes, used, [i for i, _ in tail], "\n\n".join(t for _, t in tail), reserve, left)


def render(moment, found, arm_name, case, tools):
    """The prompt of one arm: A's evidence and tail, changed only where the arm's name says."""
    arm = ARMS[arm_name]
    note = note_for(arm)
    nodes = moment.opened(found.nodes) if arm.opened else found.nodes
    summaries = SEPARATOR.join(moment.part(node_id, arm.dated) for node_id in nodes)
    extra = ""
    if arm.extra:
        given = case.get("extra")
        if not isinstance(given, dict) or not given.get("text") or not given.get("written_at", moment.t_time) < \
                moment.t_time:
            raise Refused(NO_EXTRA)
        extra = EXTRA_HEAD + given["text"]
    if count(note) + count(extra) + max(0, count(summaries) - found.summary_tokens) > found.reserve:
        raise Refused(OVER)
    sections = {"system": SYSTEM, "note": note, "summaries": summaries, "extra": extra, "tail": found.tail_text,
                "question": QUESTION_HEAD + found.question}
    return Prompt(sections, tools)


def export(moment, path):
    """The fixed text export that arm G searches: every message, summary and saved result of the rebuilt store,
    one per line, in store order. Written once per moment, private."""
    from datetime import datetime, timezone

    from bench.instruments.exact_rerun_rehearsal.safety import private_file
    from hermes_lcm.message_content import normalize_content_value

    def flat(text):
        return " ".join(str(text or "").split())

    with private_file(path) as stream, closing(sqlite3.connect(moment.db.resolve().as_uri() + "?mode=ro&immutable=1",
                                                                uri=True)) as conn:
        for store_id, session, role, content, written in conn.execute(
                "SELECT store_id, session_id, role, content, ingested_at FROM messages ORDER BY store_id"):
            when = datetime.fromtimestamp(written, timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ") \
                if type(written) in (int, float) else "time unknown"
            stream.write(f"#{store_id} {when} {session} {role}: {flat(normalize_content_value(content))}\n")
        for node_id, depth, session, summary in conn.execute(
                "SELECT node_id, depth, session_id, summary FROM summary_nodes ORDER BY node_id"):
            stream.write(f"summary {node_id} d{depth} {session}: {flat(summary)}\n")
    folder = moment.home / PAYLOADS
    with open(path, "a", encoding="utf-8") as stream:
        for payload in sorted(folder.glob("*.json")) if folder.is_dir() else ():
            try:
                content = json.loads(payload.read_bytes()).get("content")
            except (OSError, ValueError, AttributeError):
                content = None
            stream.write(f"saved {payload.name}: {flat(content)}\n")
    return path
