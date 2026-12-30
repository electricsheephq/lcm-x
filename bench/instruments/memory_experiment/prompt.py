"""D4 and D5: the prompt of each arm at T, from one rebuilt moment, read with the product's read-only classes.

The evidence (the summaries the product's assembler places, in its order) and the tail (the messages no summary
covered at T) are fixed once for a case; each arm then only renders them. Every arm gets the same room: the window
less a set-aside for tool answers holds the system text, the note, the tool definitions and the prompt of the
costliest arm, and the tail fills what that arm leaves."""

import json
import re
import shutil
import sqlite3
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, field, fields
from pathlib import Path

from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError

from . import bare
from .asof import HOME, MOMENT, PAYLOADS, STORE, in_memory

# Tokens: the whole request; the part of it set aside for tool answers (the gate holds every arm to it); and the
# fixed reserve every arm sets aside for an arm's own added text (N's opened summaries, X's text).
WINDOW, ANSWERS, RESERVE = 200_000, 32_000, 20_000
SYSTEM = ("You are the assistant of the conversation below, at the moment of the person's last message. Answer that "
          "message as briefly as you can. Use a tool when what you see does not hold what you need. Answer the "
          "question only; do not say which tools you used or how you searched.")  # the last sentence: R10.3
# Set-up S has no tool: its system text is the same without the two clauses that speak of tools.
SYSTEM_TOOLS = ("Use a tool when what you see does not hold what you need. ",
                "; do not say which tools you used or how you searched")
# R9.1: a real route's command line adds the real date of the run; the system text names the date of T, the same
# words in every arm, and says whose any other date is.
TODAY = ("Today's date is {date} (UTC). Any other date given as today's date outside the conversation below "
         "belongs to the test machinery, not to this conversation.")
CONTROL = "What is today's date? Answer with the date only."  # the run's control case (R9.1), asked of every arm
SEPARATOR = "\n\n---\n\n"  # the assembler's, between summary parts
EXTRA_HEAD = "[Given with this moment, written before it]\n"
QUESTION_HEAD = "user: "
# The product's note (LCMEngine._append_lcm_note_to_content) names four of the reader's tools; arm G has none of
# them, so its note names its own two instead. A changed product note stops the run here.
NOTE_TOOLS = ("Tools: lcm_recall find facts from any earlier session, lcm_grep search, lcm_describe inspect DAG, "
              "lcm_expand recover details. ")
NOTE_EXPAND = 'lcm_expand(externalized_ref="R") returns it'
SEARCH_TOOLS = "Tools: search finds records of a fixed export of this store, read returns one record in full. "
SEARCH_EXPAND = 'read with id "saved R" returns it'
# The LCM-X hints the product writes from its own templates (externalize.py's stubs, the expand line of
# summary_prefix._summary_part_text); arm G's prompt holds none of them. Text a person or the agent wrote is never
# changed, whatever words it holds.
STUB_HINT = 'read it with lcm_expand(externalized_ref="{ref}"); ref={ref}]'
STUB_PLAIN = 'read with id "saved {ref}"; ref={ref}]'
DISK_MARGIN = 256 << 20  # bytes left free after an export


@dataclass(frozen=True)
class Arm:
    """What an arm changes; every field left at its default is A's."""
    differs: str
    dated: bool = True       # the summaries say which days they cover
    opened: bool = False     # upper summaries opened into their first-level ones, for the prompt only
    search: bool = False     # a plain search and a reader over a text export instead of the LCM-X tools
    extra: bool = False      # a text given with the case, dated before T
    tools: bool = True       # without them the reader gets no tool, and no word of the product names one
    vectors: bool = False    # recall also searches by meaning, with the local model's vectors (``meaning``)


ARMS = {
    "0": Arm("the summaries' coverage lines carry no dates", dated=False),
    "A": Arm("the base: dated summaries and the LCM-X tools"),
    "N": Arm("the upper summaries are opened into their first-level ones for the prompt", opened=True),
    "G": Arm("a plain search and a reader over a fixed text export of the same store, no LCM-X tools", search=True),
    "X": Arm("A plus a text given with the case and dated before T", extra=True),
    "A2": Arm("A a second time"),
}
# Every set-up a run may name: those above, which a run asks when it names none, S and V. The room of a case is always
# that of the set-ups above, so that naming a set-up never changes the prompt of another.
SETUPS = {**ARMS, "S": Arm("A with no tool, and every mention of a tool the product wrote cut from its text", tools=False),
          "V": Arm("A whose recall also searches by meaning, with the local model's vectors", vectors=True)}
BASE = Arm(ARMS["A"].differs)
# Why a case is left out for every arm, or for one arm.
NO_QUESTION, NO_ROOM = "the case has no question", "the window holds no evidence"
MISMATCH, UNDATED = "the assembler's text does not match its parts", "a summary of arm A carries no date"
BROKEN = "the prompt could not be built"
CASE_REASONS = (NO_QUESTION, NO_ROOM, MISMATCH, UNDATED, BROKEN)
NO_EXTRA, OVER = "no text given with the case dated before T", "the arm's own text does not fit the window"
NO_UPPER, OPENED_UNDATED = "no upper summary to open", "a first-level summary carries no date"
ARM_REASONS = (NO_EXTRA, OVER, NO_UPPER, OPENED_UNDATED)


class Refused(RehearsalError):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def day_of(t_time):
    from datetime import datetime, timezone

    return datetime.fromtimestamp(t_time, timezone.utc).strftime("%Y-%m-%d")


def system_text(t_time, arm=BASE):
    """The fixed system text with the date of T, the same in every arm; without the words on tools where it has none."""
    text = SYSTEM
    for clause in () if arm.tools else SYSTEM_TOOLS:
        if clause not in text:
            raise RehearsalError("the system text's words on tools changed")
        text = text.replace(clause, "")
    return text + " " + TODAY.format(date=day_of(t_time))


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
    if not arm.tools:
        note = note.replace(NOTE_TOOLS, "").replace(": " + NOTE_EXPAND, "")
    return note


def plain(content):
    """One stored message's content for arm G: when the whole content is a stub the product wrote (by the product's
    own test for one), its fixed lcm_expand hint becomes G's reader; any other content stays as it was."""
    from hermes_lcm.externalize import _EXTERNALIZED_REF_RE, _is_standalone_externalized_placeholder, \
        is_externalized_placeholder

    if not (is_externalized_placeholder(content) and _is_standalone_externalized_placeholder(content)):
        return content
    stripped = content.strip()
    ref = _EXTERNALIZED_REF_RE.fullmatch(stripped).group(1)
    hint = STUB_HINT.format(ref=ref)
    return stripped[:-len(hint)] + STUB_PLAIN.format(ref=ref) if stripped.endswith(hint) else content


# Keep the historical dated control reproducible after v0.36.0 retired these lines.
_COVERAGE_ID_RANGE = r"\(#[0-9]+ to #[0-9]+\)"
_COVERAGE_CLOCK = r"~?[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}"
_COVERAGE_ZONE = r"(?:Z|[+-][0-9]{2}(?::[0-9]{2})?)"
_COVERAGE_TIME = rf"{_COVERAGE_CLOCK}{_COVERAGE_ZONE}"
_COVERAGE_LINE = re.compile(rf"Covers: (?:time unknown|{_COVERAGE_TIME} to {_COVERAGE_TIME}) {_COVERAGE_ID_RANGE}\.")


def undated(part):
    """A summary part without the dates of the coverage lines the product wrote (by its own pattern, in their place:
    right after the part's header); the source id range stays. A line of the summary's body is never changed, also
    when it starts with "Covers:"."""
    lines = part.split("\n")
    out, start = lines[:1], 1
    if start < len(lines) and _COVERAGE_LINE.fullmatch(lines[start].rstrip()):
        out.append("Covers: " + re.search(_COVERAGE_ID_RANGE, lines[start]).group(0) + ".")
        start += 1
    return "\n".join(out + lines[start:])


def line(row, search=False, bared=None):
    """One stored message as the tail shows it: its role and its text, with the calls it made; for arm G a stub the
    product wrote names G's reader; for S ``bared`` is the text without the product's words on its tools (``bare``)."""
    from hermes_lcm.message_content import normalize_content_value

    role, content, calls, tool, *ids = row
    call_id = ids[0] if ids else None
    text = normalize_content_value(content) or ""
    text = plain(text) if search else text
    if bared is not None:
        text, tool = bared, bare.tool_name(tool)
    if role == "tool":
        identity = f", call {call_id}" if call_id else ""
        return f"tool result ({tool or 'tool'}{identity}): {text}"
    try:
        calls = json.loads(calls) if calls else []
    except ValueError:
        calls = []
    for call in calls if isinstance(calls, list) else ():
        function = call.get("function") if isinstance(call, dict) else None
        if isinstance(function, dict):
            name = function.get("name") if bared is None else bare.tool_name(function.get("name"))
            text += f"\n(calls {name} with {function.get('arguments')}, call {call.get('id')})"
    return f"{role}: {text.strip()}"


def extra_text(arm, case, t_time):
    if not arm.extra:
        return ""
    given = case.get("extra")
    if not isinstance(given, dict) or not given.get("text") or not given.get("written_at", t_time) < t_time:
        raise Refused(NO_EXTRA)
    return EXTRA_HEAD + given["text"]


@dataclass
class Evidence:
    question: str
    nodes: list        # the summaries the assembler placed, in its order
    tail: list         # store ids of the tail, in store order
    texts: list        # their text as arm A shows it
    window: int
    answers: int
    refused: dict = field(default_factory=dict)  # arm -> why it has no prompt for this case
    left: dict = field(default_factory=dict)     # summaries and tail messages that did not fit, counted
    plain: list = field(default_factory=list)    # their text as arm G shows it

    def tail_text(self, arm):
        return "\n\n".join(self.plain if arm.search else self.texts)


@dataclass
class Prompt:
    sections: dict
    tools: list
    renamed: int = 0  # set-up S: tool names in earlier answers of the product's tools, told as "tool"
    cut: int = 0      # and the fields of those answers that proposed a call, cut

    @property
    def system(self):
        return self.sections["system"] + "\n\n" + self.sections["note"]

    @property
    def user(self):
        return "\n\n".join(self.sections[k] for k in ("summaries", "extra", "tail", "question") if self.sections[k])

    def tokens(self):
        """What the request costs before any tool answer: system text, note, tool definitions and prompt."""
        return count(self.system) + count(json.dumps(self.tools)) + count(self.user)


def _dated_part(engine, node, **kwargs):
    """The experiment's old UTC control, only on the rebuilt read-only store."""
    from datetime import datetime, timezone

    from hermes_lcm.summary_prefix import _summary_part_text, is_cover_note
    from hermes_lcm.summary_stamps import committed_stamp_times

    part = _summary_part_text(node)
    header, body = part.split("\n", 1)
    if is_cover_note(node.summary) or _COVERAGE_LINE.fullmatch(body.split("\n", 1)[0].rstrip()):
        return part
    ids = engine._dag.source_message_ids(node.node_id, limit=2**63 - 1)
    rows = committed_stamp_times(engine._store._conn, ids)
    times = [(epoch, exact) for _, epoch, exact in rows if epoch is not None]
    if not times:
        return part  # sourced_undated refuses this case

    def stamp(pair):
        epoch, exact = pair
        return ("" if exact else "~") + datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%d %H:%MZ")

    first = min(times, key=lambda pair: (pair[0], not pair[1]))
    line = f"Covers: {stamp(first)} to {stamp(max(times))} (#{rows[0][0]} to #{rows[-1][0]})."
    return f"{header}\n{line}\n{body}"


class Moment:
    """One store as of T, opened with the product's read-only classes; nothing is written."""

    def __init__(self, db, home, session, t_time):
        self.db, self.home, self.session, self.t_time = Path(db), Path(home), session, t_time
        self._parts, self._tail_rows, self._frontier = {}, None, None

    @classmethod
    def from_folder(cls, folder):
        moment = json.loads((Path(folder) / MOMENT).read_text(encoding="utf-8"))
        return cls(Path(folder) / STORE, Path(folder) / HOME, moment["session"], moment["t_time"])

    def config(self, vectors=False):
        """The product's settings at T; ``vectors``: those of set-up V's store reader, which only its search reads."""
        from hermes_lcm.config import LCMConfig

        from .meaning import MODEL

        local = {"embedding_provider": "fastembed", "embedding_model": MODEL} if vectors else {}
        return LCMConfig(database_path=str(self.db), embeddings_enabled=vectors, **local)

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
        engine._lifecycle = engine._assertions = None
        engine._storage_ready = True
        engine._session_id = self.session
        engine._render_summary_part = lambda node, **kw: _dated_part(engine, node, **kw)
        self.engine, self.conn = engine, store_conn
        return self

    def __exit__(self, *exc):
        self._stack.close()

    def node(self, node_id):
        return self.engine._dag.get_node(node_id)

    def part(self, node_id, form="A"):
        """One summary as the assembler renders it, dated (A); without the dates of its coverage lines (0); or
        dated without the LCM-X expand hint (G); or dated, with its topics but no hint of a tool (S)."""
        if (node_id, form) not in self._parts:
            if form == "A":
                text = self.engine._render_summary_part(self.node(node_id), persist=False, trial_lines={})
            elif form == "0":
                text = undated(self.part(node_id))
            elif form == "S":
                text = bare.summary(self.part(node_id))
            else:  # G: the part without the expand line the product's template ends it with
                text, line_ = self.part(node_id), f"\n[Expand for details: {self.node(node_id).expand_hint}]"
                text = text[:-len(line_)] if text.endswith(line_) else text
            self._parts[node_id, form] = text
        return self._parts[node_id, form]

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
            part = self.part(node_id)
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
                f"SELECT store_id, role, content, tool_calls, tool_name, tool_call_id, session_id, conversation_id "
                f"FROM messages WHERE session_id IN "
                f"({', '.join('?' * len(sessions))}) ORDER BY store_id", sessions).fetchall()
            self._tail_rows = [(row[0], line(row[1:6])) for row in rows if row[0] not in covered]
            self._plain = {row[0]: line(row[1:6], search=True) for row in rows if row[0] not in covered}
            calls, results = {}, {}
            for row in rows:
                store_id, role, _, raw, _, call_id, session, conversation = row
                scope = (session, conversation)
                if role == "tool":
                    results[store_id] = calls.get((*scope, call_id)) if call_id else None
                else:
                    try:
                        parsed = json.loads(raw or "[]")
                    except ValueError:
                        parsed = []
                    for call in parsed if isinstance(parsed, list) else ():
                        if isinstance(call, dict) and call.get("id"):
                            calls[*scope, call["id"]] = store_id
            self._result_calls = results

        return self._tail_rows

    def bare_tail(self, store_ids):
        """(the tail as set-up S shows it, the tool names in answers of the product's tools that became "tool", the
        fields cut from them); its messages are read again: only S needs them, and only a tail's few."""
        from hermes_lcm.message_content import normalize_content_value

        lines, renamed, cut = [], 0, 0
        for store_id in store_ids:
            row = self.conn.execute("SELECT role, content, tool_calls, tool_name, tool_call_id FROM messages "
                                    "WHERE store_id = ?", (store_id,)).fetchone()
            text = normalize_content_value(row[1]) or ""
            if row[0] == "tool":
                text, n, fields = bare.answer(text, row[3] or self.called(store_id, row[4]))
                renamed, cut = renamed + n, cut + fields
            else:
                text = bare.message(text, row[0])
            lines.append(line(row, bared=text))
        return "\n\n".join(lines), renamed, cut

    def called(self, store_id, call_id):
        """The tool behind an answer stored without a tool's name: that of the call with the same id."""
        row = self.conn.execute("SELECT tool_calls FROM messages WHERE store_id = ?",
                                (self._result_calls.get(store_id),)).fetchone()
        return next((call["function"].get("name") for call in json.loads(row[0]) if isinstance(call, dict)
                     and call.get("id") == call_id and isinstance(call.get("function"), dict)), None) if row else None


def fit_tail(rows, room, result_calls=None):
    """The newest rows that fit ``room`` tokens, without a gap; a tool result whose call fell out goes with it."""
    kept = []
    for store_id, text in reversed(rows):
        cost = count(text + "\n\n")
        if cost > room:
            break
        kept.insert(0, (store_id, text))
        room -= cost
    if result_calls is not None:
        ids = {i for i, _ in kept}
        kept = [(i, text) for i, text in kept if i not in result_calls or result_calls[i] in ids]
    else:
        while kept and kept[0][1].startswith("tool result ("):
            kept.pop(0)
    return kept


def summaries(moment, nodes, arm):
    form = "0" if not arm.dated else "G" if arm.search else "A" if arm.tools else "S"
    return SEPARATOR.join(moment.part(node_id, form) for node_id in (moment.opened(nodes) if arm.opened else nodes))


def sourced_undated(moment, nodes):
    from datetime import datetime

    def dated(n):
        line_ = moment.part(n).split("\n")[1]
        if not _COVERAGE_LINE.fullmatch(line_) or "time unknown" in line_:
            return False
        endpoints = line_[len("Covers: "):].split(" (#", 1)[0].split(" to ")
        try:
            return all(datetime.fromisoformat(t.lstrip("~").replace("Z", "+00:00")).tzinfo for t in endpoints)
        except ValueError:
            return False
    return any(moment.node(n).source_ids and not dated(n) for n in nodes)


def evidence(moment, case, tools, *, window=WINDOW, answers=ANSWERS, reserve=RESERVE):
    """The summaries and the tail of a case, fixed once for every arm. ``tools`` maps each arm to its tool list.
    Every arm sets aside the room for tool answers and the fixed reserve; the summaries and then the tail fill what
    the longest note, the largest tool definitions and the question leave. An arm's own added text must fit the
    reserve, whatever its size; an arm whose text does not is left out alone, and nothing else changes."""
    question = case.get("question")
    if not question:
        raise Refused(NO_QUESTION)
    fixed = max(count(system_text(moment.t_time) + "\n\n" + note_for(arm)) for arm in ARMS.values()) + \
        max(count(json.dumps(tools[name])) for name in ARMS) + count(QUESTION_HEAD + question) + 2
    room = window - answers - reserve - fixed
    if room <= 0:
        raise Refused(NO_ROOM)
    nodes, _ = moment.assembled(room)
    if sourced_undated(moment, nodes):
        raise Refused(UNDATED)
    used = max(count(summaries(moment, nodes, arm)) for arm in ARMS.values() if not arm.opened)
    if used > room:
        raise Refused(NO_ROOM)
    refused = {}
    for name, arm in ARMS.items():
        try:
            own = count(extra_text(arm, case, moment.t_time))
        except Refused as error:
            refused[name] = error.reason
            continue
        if arm.opened and moment.opened(nodes) == nodes:
            refused[name] = NO_UPPER
        elif arm.opened and sourced_undated(moment, moment.opened(nodes)):
            refused[name] = OPENED_UNDATED
        elif own + (max(0, count(summaries(moment, nodes, arm)) - used) if arm.opened else 0) > reserve:
            refused[name] = OVER
    rows = moment.tail_rows()
    tail = fit_tail(rows, room - used, moment._result_calls)
    left = {"summaries": len(set(moment.frontier()) - set(nodes)), "tail": len(rows) - len(tail)}
    return Evidence(question, nodes, [i for i, _ in tail], [t for _, t in tail], window, answers, refused, left,
                    [moment._plain[i] for i, _ in tail])


def render(moment, found, arm_name, case, tools):
    """The prompt of one arm: the case's evidence and tail, changed only where the arm's name says."""
    if arm_name in found.refused:
        raise Refused(found.refused[arm_name])
    arm = SETUPS[arm_name]
    tail, renamed, cut = (found.tail_text(arm), 0, 0) if arm.tools else moment.bare_tail(found.tail)
    sections = {"system": system_text(moment.t_time, arm), "note": note_for(arm),
                "summaries": summaries(moment, found.nodes, arm),
                "extra": extra_text(arm, case, moment.t_time),
                "tail": tail,
                "question": QUESTION_HEAD + found.question}
    shown = Prompt(sections, tools, renamed, cut)
    if shown.tokens() > found.window - found.answers:  # held, not only planned
        raise Refused(OVER)
    return shown


def control(t_time, arm_name, tools):
    """The run's control case for one arm (R9.1): the system text and the arm's note and tools, and only the question
    of today's date; no summary and no message of the store."""
    arm = SETUPS[arm_name]
    return Prompt({"system": system_text(t_time, arm), "note": note_for(arm), "summaries": "", "extra": "",
                   "tail": "", "question": QUESTION_HEAD + CONTROL}, tools)


def export(moment, path):
    """The fixed export that arm G searches and reads: everything the LCM-X tools can return from the rebuilt
    folder, one JSON record per line, newest first: each message with its calls, their ids and the id it answers;
    each summary with its sources and the times it covers; each saved result. Private; written to a temporary name
    and renamed, then its hash beside it, so that an export without its hash is built again."""
    from hermes_lcm.message_content import normalize_content_value
    from hermes_lcm.store import _message_event_time_sql

    from .check import MomentChanged, checked_fingerprint as fingerprint

    moment_hash = fingerprint(moment.db.parent)
    path = Path(path)
    folder = moment.home / PAYLOADS
    files = sorted(folder.glob("*.json")) if folder.is_dir() else []
    needed = moment.db.stat().st_size + sum(f.stat().st_size for f in files) + DISK_MARGIN
    if shutil.disk_usage(path.parent).free < needed:
        raise RehearsalError("too little free disk for the export")
    records = []
    with closing(in_memory(sqlite3.connect(moment.db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True))) as conn:
        # Times as the LCM-X search bounds them: a message by the product's event time (its trusted host time where
        # it has one, else its timestamp); a summary by the span it covers.
        columns = {row[1] for row in conn.execute("PRAGMA table_info(messages)")}
        when = _message_event_time_sql("", enabled=moment.config().event_time_dates,
                                       has_observed_at="observed_at" in columns)
        source = "source" if "source" in columns else "NULL"
        for store_id, session, conversation, origin, written, role, content, calls, tool, call_id in conn.execute(
                f"SELECT store_id, session_id, conversation_id, {source}, {when}, role, content, tool_calls, "
                "tool_name, tool_call_id FROM messages"):
            text = f"{role}: {normalize_content_value(content) or ''}"
            text += f"\n(tool {tool})" if tool else ""
            text += f"\n(answers the call {call_id})" if call_id else ""
            text += f"\n(calls {calls})" if calls else ""
            records.append({"id": f"message {store_id}", "time": written, "session": session,
                            "conversation": conversation, "source": origin, "text": text, "order": (0, store_id)})
        for node_id, session, created, summary, depth, kind, sources, earliest, latest in conn.execute(
                "SELECT node_id, session_id, created_at, summary, depth, source_type, source_ids, "
                "COALESCE(earliest_at, latest_at, created_at), COALESCE(latest_at, earliest_at, created_at) "
                "FROM summary_nodes"):
            text = f"{summary}\n(depth {depth}; sources: {kind} {sources}; covers {earliest} to {latest})"
            records.append({"id": f"summary {node_id}", "time": created, "span": [earliest, latest],
                            "session": session, "conversation": None, "source": None, "text": text, "order": (1, node_id)})
    for payload in files:
        try:
            data = json.loads(payload.read_bytes())
        except OSError:
            raise MomentChanged("the moment changed during its export") from None
        except ValueError:
            data = {}
        data = data if isinstance(data, dict) else {}
        records.append({"id": f"saved {payload.name}", "time": data.get("created_at"), "session": data.get("session_id"),
                        "conversation": None, "source": None, "text": str(data.get("content") or ""),
                        "order": (2, payload.name)})

    def newest(record):  # by time, then messages before summaries before saved results, then the higher id
        when = record["time"] if type(record["time"]) in (int, float) else float("-inf")
        kind, key = record["order"]
        return (-when, kind, -key if kind < 2 else 0, key if kind == 2 else "")

    if fingerprint(moment.db.parent) != moment_hash:
        raise MomentChanged("the moment changed during its export")
    with whole(path) as stream:
        for record in sorted(records, key=newest):
            record.pop("order")
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    digest = file_sha256(path)
    with whole(path.with_name(path.name + ".sha256")) as stream:
        stream.write(digest)
    with whole(path.with_name(path.name + ".moment.json")) as stream:
        json.dump({"moment": moment_hash, "sha256": digest}, stream, sort_keys=True)
    return path


@contextmanager
def whole(path):
    """A private file (mode 600) written whole or not at all: to a temporary name, then renamed."""
    import os

    new = Path(str(path) + ".new")
    with os.fdopen(os.open(new, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600), "w", encoding="utf-8") as stream:
        yield stream
    os.replace(new, path)


def kept_export(path, moment_hash=None):
    """The export at ``path`` if it is whole (its hash beside it matches), else None."""
    path = Path(path)
    held = path.with_name(path.name + ".sha256")
    if not (path.exists() and held.exists()):
        return None
    digest = file_sha256(path)
    if moment_hash is not None:
        try:
            bound = json.loads(path.with_name(path.name + ".moment.json").read_bytes())
        except (OSError, ValueError):
            return None
        if bound != {"moment": moment_hash, "sha256": digest}:
            return None
    return path if digest == held.read_text(encoding="utf-8") else None


def file_sha256(path):
    """A file's sha256, read in blocks: an export is never held whole in memory for its hash."""
    import hashlib

    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_export(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(text) for text in stream]
