"""Count historically eligible matches without retaining message text."""

import math
import re
import sqlite3
import time
import unicodedata
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from heapq import merge
from itertools import islice

from hermes_lcm.aux_session import _DELEGATE_SOURCE
from hermes_lcm.extraction import strip_injected_context_blocks
from hermes_lcm.head_copy import known_head_copy_ids
from hermes_lcm.message_analysis import _tool_call_id
from hermes_lcm.message_content import stored_text_content_for_pattern_matching
from hermes_lcm.search_query import (
    _ASCII_CASE_FOLD,
    _QUOTED_PHRASE_RE,
    _fts5_safe_char,
    extract_quoted_phrases,
    is_identifier_shaped_query,
    recall_content_terms,
)
from hermes_lcm.sidecar_ingest import SIDECAR_SESSION_PREFIX
from hermes_lcm.store import hidden_copy_clause, is_own_answer
from hermes_lcm.summary_stamps import best_row_time

from bench.instruments.exact_rerun_rehearsal.draw import IDENTIFIERS, stored_calls
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError

from .rules import JUDGED, RULES

TIME_LIMIT = 0.5
# Every stub the product writes or once wrote; a second stub or any other text beside it does not match.
STUB_OPENER = r"\[(?:GC'd e|E)xternalized (?:tool output|payload|LCM ingest payload):"
STUB = re.compile(STUB_OPENER + rf"(?:(?!{STUB_OPENER}).)*?;\s*ref=[^;\]]*\]", re.DOTALL)
MAX_ROWS = max(rule.ceiling for rule in RULES.values()) + 1
HOST_TIME = "m.observed_at"
TOKEN = re.compile(r'[^\W_]+')
MONTH = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?"
    r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)
WEEKDAY = r"mon(?:day)?|tue(?:s(?:day)?)?|wed(?:nesday)?|thu(?:rs?(?:day)?)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?"
DAY_NAME = rf"(?:{MONTH}|{WEEKDAY})\.?"
DAY_NUMBER = r"\d{1,2}(?:st|nd|rd|th)?"
NUMERIC = (
    rf"(?:{DAY_NAME}[ -]+{DAY_NUMBER}(?:[ ,-]+\d{{4}})?|{DAY_NUMBER}[ -]+{DAY_NAME}(?:[ ,-]+\d{{4}})?"
    r"|\d{4}-\d{1,2}-\d{1,2}[T ]\d{1,2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?(?:Z|[+-]\d{2}:?\d{2}| UTC)?"
    r"|\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日"
    r"|(?:v?\d+(?:\.\d+)+|v\d+)(?:[a-z]+\d+|-[a-z\d.-]+)?(?:\+[a-z\d.-]+)?"
    r"|rc\d+|\d+(?::\d+)?\s*(?:am|pm)|\d+(?:st|nd|rd|th)|[+-]?\d+(?:[.,/:-]\d+)*)"
)
NUMBER = re.compile(NUMERIC, re.IGNORECASE)
NUMBER_IN_TEXT = re.compile(r"(?<![\w.-])" + NUMERIC + r"(?!\w|[./:-]\w)", re.IGNORECASE)


@dataclass(frozen=True)
class Boundary:
    store_id: int
    at: float


@dataclass(frozen=True)
class Topic:
    kind: str
    expression: str
    count: int
    newest: float
    date_kind: str
    ids: tuple[int, ...]
    literal: str = ""


class Deadline(Exception):
    pass


def quote(text):
    return '"' + text.replace('"', '""') + '"'


def clean(text):
    return strip_injected_context_blocks(stored_text_content_for_pattern_matching(text) or "")


def terms(text, *, exclude_numbers=False):
    text = unicodedata.normalize("NFC", clean(text))
    phrases = [("quoted", quote(phrase), "") for phrase in extract_quoted_phrases(text)
               if TOKEN.search(phrase) and not (exclude_numbers and NUMBER.fullmatch(phrase))]
    remainder = _QUOTED_PHRASE_RE.sub(" ", text)
    if exclude_numbers:
        remainder = NUMBER_IN_TEXT.sub(" ", remainder)
    identifiers = []

    def take(match):
        value = match[0]
        if is_identifier_shaped_query(value):
            identifiers.append(("identifier", quote(value), value))
            return " "
        return value

    remainder = IDENTIFIERS.sub(take, remainder)
    chosen = {}
    for term in (*phrases, *identifiers):
        chosen.setdefault(term[1].translate(_ASCII_CASE_FOLD), term)
    candidates = list(chosen.values())[:12]
    for token in "".join(map(_fts5_safe_char, remainder)).split():
        if len(candidates) >= 12:
            break
        for word in recall_content_terms(token):
            candidates.append(("word", quote(word.strip('"')), ""))
    return candidates


def table_exists(conn, table):
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone() is not None


def availability(conn, *, summary=False):
    if summary:
        table, target, alias, identity, default = "lcm_imported_summaries", "target_node_id", "s", "node_id", "s.created_at"
    else:
        table, target, alias, identity, default = (
            "lcm_imported_messages", "target_store_id", "m", "store_id", "m.timestamp",
        )
    if not table_exists(conn, table):
        return default
    return (f"COALESCE((SELECT MIN(imported_at) FROM {table} "
            f"WHERE {target}={alias}.{identity}), {default})")


def stored_outside(conn):
    """Rows that hold nothing but the stub of a text kept in a file."""
    for row, content in conn.execute("SELECT store_id, content FROM messages WHERE instr(content, 'xternalized ')"):
        text = clean(content).strip()
        if (match := STUB.match(text)) and match.end() == len(text):
            yield row, "stored outside"


def tool_exclusions(conn):
    """Classify results using the latest prior call of the same ID in the same session."""
    calls = {}
    for sid, row, role, call_id, payload, tool_name in conn.execute(
        "SELECT session_id, store_id, role, tool_call_id, tool_calls, tool_name FROM messages "
        "WHERE (role='assistant' AND tool_calls IS NOT NULL) OR role='tool' "
        "ORDER BY session_id, store_id"
    ):
        if role == "tool":
            name = calls.get((sid, (call_id or "").strip()))
            if is_own_answer({"tool_name": tool_name}) or is_own_answer({"tool_name": name}):
                yield row, "LCM tool"
            elif not name:
                yield row, "unmatched tool"
            continue
        for call in stored_calls(payload):
            if key := _tool_call_id(call):
                function = call.get("function", call)
                name = function.get("name") if isinstance(function, dict) else None
                calls[sid, key] = name if isinstance(name, str) else None


@contextmanager
def scope_preparation():
    try:
        yield
    except sqlite3.Error as error:
        code = getattr(error, "sqlite_errorcode", 0) & 0xFF
        if code == sqlite3.SQLITE_INTERRUPT:
            raise
        reason = "connection forbids writes" if code == sqlite3.SQLITE_READONLY else "SQLite setup failed"
        raise RehearsalError(f"cannot prepare replay scope: {reason}") from None


def reset_id_table(conn, table):
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute(f"CREATE TABLE IF NOT EXISTS temp.{table}(store_id INTEGER PRIMARY KEY)")
    conn.execute(f"DELETE FROM temp.{table}")


class StoreScope:
    """Immutable snapshot metadata shared by the replay calls."""

    @scope_preparation()
    def __init__(self, conn):
        self.saved = availability(conn)
        self.imported = (
            "EXISTS (SELECT 1 FROM lcm_imported_messages WHERE target_store_id=m.store_id)"
            if table_exists(conn, "lcm_imported_messages") else "0"
        )
        columns = {row[1] for row in conn.execute("PRAGMA table_info(messages)")}
        self.observed = HOST_TIME if "observed_at" in columns else "NULL"
        self.foreground_sql = self.foreground(conn)
        self.person = "(m.role='user') AND " + self.foreground_sql
        self.head = known_head_copy_ids(conn)
        outside = dict(stored_outside(conn))
        self.stored_outside = len(outside)
        self.tool_exclusions = outside | dict(tool_exclusions(conn))
        where = [self.foreground_sql, f"{self.saved} < :at"]
        for table, rows in (("hint_heads", self.head), ("hint_excluded", self.tool_exclusions)):
            if rows:
                # Probe the primary key without rebuilding a list for every MATCH.
                reset_id_table(conn, table)
                conn.executemany(f"INSERT INTO temp.{table} VALUES (?)", ((row,) for row in rows))
                where.append(f"m.store_id NOT IN (SELECT store_id FROM temp.{table})")
        hide, _ = hidden_copy_clause(conn, canonical_filter=self.saved.replace("m.", "k.") + " < :at")
        self.hide = hide
        if self.hide:
            where.append(hide)
        self.where = " AND ".join(where)
        self.cleaned = None

    def case_exclusion(self, conn, answer, at):
        if answer in self.tool_exclusions:
            return self.tool_exclusions[answer]
        foreground, visible = conn.execute(
            f"SELECT {self.foreground_sql}, ({self.hide or '1'}) FROM messages m WHERE m.store_id=:answer",
            dict(answer=answer, at=at),
        ).fetchone()
        if not foreground:
            return "helper or side"
        if not visible or answer in self.head:
            return "hidden copy"
        return None

    @scope_preparation()
    def prepare_notes(self, conn):
        """Index visible text in memory wherever decoding or note removal changes a row."""
        found = False
        for row, raw in conn.execute(
            "SELECT store_id, content FROM messages "
            "WHERE substr(content, 1, 1) IN ('[', '{') "
            "OR instr(content, '<') OR instr(lower(content), 'untrusted context (metadata,')"
        ):
            cleaned = clean(raw)
            if cleaned == raw:
                continue
            if not found:
                reset_id_table(conn, "hint_cleaned_ids")
                conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp.hint_cleaned USING fts5(content)")
                conn.execute("DELETE FROM temp.hint_cleaned")
                found = True
            conn.execute("INSERT INTO temp.hint_cleaned(rowid, content) VALUES (?, ?)", (row, cleaned))
        if found:
            conn.execute("INSERT INTO temp.hint_cleaned_ids SELECT rowid FROM temp.hint_cleaned")
        self.cleaned = found

    @staticmethod
    def foreground(conn):
        base = f"m.session_id NOT GLOB '{SIDECAR_SESSION_PREFIX}*' AND COALESCE(m.source, '') <> '{_DELEGATE_SOURCE}'"
        if table_exists(conn, "session_lineage"):
            base += " AND NOT EXISTS (SELECT 1 FROM session_lineage WHERE child_session_id=m.session_id)"
        return base

    def boundary(self, conn, turn, saved, observed):
        stamp, _ = best_row_time(saved, observed)
        if stamp is None or not math.isfinite(stamp):
            return None
        row, = conn.execute("SELECT COALESCE(MAX(store_id),0) FROM messages WHERE store_id < ?", (turn,)).fetchone()
        return Boundary(row, stamp)


def same_literal(literal, text):
    return not literal or re.search(r"(?<!\w)" + re.escape(literal) + r"(?!\w)", text, re.IGNORECASE) is not None


def qualifies(kind, hits, at, rule):
    if len(hits) < 3 or len(hits) > rule.ceiling:
        return False
    if not rule.share:
        return True
    times = sorted(stamp for _, (stamp, _) in hits)
    if at - times[-1] <= rule.age:
        return False
    if kind in {"quoted", "identifier"}:
        return True
    if len(times) < rule.floor:
        return False
    needed = (rule.share * len(times) + 99) // 100
    return any(right - left <= rule.window for left, right in zip(times, times[needed - 1:]))


def count_readings(text, boundary, conn, time_limit=TIME_LIMIT, *, scope=None, arms=tuple(RULES)):
    """Measure the judged rules together and reuse candidate rows for the side readings."""
    def expired():
        return time.monotonic() >= end

    def matching_rows(expression, literal):
        try:
            def cursor(table, extra=""):
                return conn.execute(
                    f"SELECT m.store_id, m.timestamp, {scope.observed}, "
                    f"{'m.content' if literal else 'NULL'} FROM {table} f JOIN messages m ON m.store_id=f.rowid "
                    f"WHERE {table} MATCH :expression AND f.rowid <= :row AND {scope.where} {extra} "
                    "ORDER BY f.rowid DESC" + ("" if literal else " LIMIT :limit"),
                    dict(expression=expression, row=boundary.store_id, at=boundary.at, limit=MAX_ROWS),
                )

            with ExitStack() as cursors:
                extra = "AND f.rowid NOT IN (SELECT store_id FROM temp.hint_cleaned_ids)" if scope.cleaned else ""
                rows = cursors.enter_context(closing(cursor("messages_fts", extra)))
                if scope.cleaned:
                    overlay = cursors.enter_context(closing(cursor("hint_cleaned")))
                    rows = merge(rows, overlay, key=lambda row: row[0], reverse=True)
                for row, saved, observed, content in rows:
                    if expired():
                        raise Deadline
                    if literal and not same_literal(literal, clean(content)):
                        continue
                    yield row, best_row_time(saved, observed)
        except Deadline:
            yield None
        except sqlite3.OperationalError as error:
            if getattr(error, "sqlite_errorcode", None) != sqlite3.SQLITE_INTERRUPT:
                raise
            yield None

    def evaluate(group):
        nonlocal scope
        found = {name: [] for name in group}
        if boundary is None:
            return "boundary", found
        rule = RULES[group[0]]
        candidates = terms(text, exclude_numbers=bool(rule.share))
        if expired():
            raise Deadline
        if not candidates:
            return "empty", found
        if scope is None:
            scope = StoreScope(conn)
        if scope.cleaned is None:
            scope.prepare_notes(conn)
        words, common, seen = [], set(), set()

        def ask(kind, expression, literal=""):
            if expired():
                raise Deadline
            key = (expression.translate(_ASCII_CASE_FOLD), literal.translate(_ASCII_CASE_FOLD))
            if key in seen:
                return key in common
            seen.add(key)
            if key not in checked:
                # Resume the same cursor only if another reading needs a longer prefix.
                rows = matching_rows(expression, literal)
                pending.callback(rows.close)
                checked[key] = ([], rows)
            prefix, rows = checked[key]
            length = rule.ceiling + 1
            prefix.extend(islice(rows, max(0, length - len(prefix))))
            hits = prefix[:length]
            if hits and hits[-1] is None:
                # The next group has a fresh deadline and must start this lookup again.
                del checked[key]
                rows.close()
                raise Deadline
            if len(hits) > rule.ceiling:
                common.add(key)
                return True
            for name in group:
                if qualifies(kind, hits, boundary.at, RULES[name]):
                    newest, exact = max(stamp for _, stamp in hits)
                    found[name].append(Topic(kind, expression, len(hits), newest, "event time" if exact else "saved",
                                             tuple(row for row, _ in hits), literal))
            return False

        for kind, expression, literal in candidates:
            too_common = ask(kind, expression, literal)
            if kind == "word":
                words.append((expression, too_common))
        for position, (left, left_common) in enumerate(words):
            for right, right_common in words[position + 1:position + 3]:
                if left_common and right_common and left != right:
                    ask("pair", " AND ".join(sorted((left, right))))
        for topics in found.values():
            topics.sort(key=lambda topic: topic.count)
        if expired():
            raise Deadline
        return "done", found

    judged = tuple(name for name in arms if name in JUDGED)
    groups = ([judged] if judged else []) + [(name,) for name in arms if name not in JUDGED]
    readings, checked = {}, {}
    with ExitStack() as pending:
        pending.callback(conn.set_progress_handler, None, 0)
        for group in groups:
            start = time.monotonic()
            end = start + time_limit
            conn.set_progress_handler(expired, 1_000)
            try:
                state, found = evaluate(group)
            except Deadline:
                state, found = "unknown", {}
            except sqlite3.OperationalError as error:
                if getattr(error, "sqlite_errorcode", None) != sqlite3.SQLITE_INTERRUPT:
                    raise
                state, found = "unknown", {}
            elapsed = (time.monotonic() - start) * 1000
            for name in group:
                readings[name] = state, tuple(found.get(name, ())[:3]), elapsed
    return readings


def count_topics(text, boundary, conn, time_limit=TIME_LIMIT, *, scope=None, arm="strict"):
    state, topics, _ = count_readings(text, boundary, conn, time_limit, scope=scope, arms=(arm,))[arm]
    return state, topics
