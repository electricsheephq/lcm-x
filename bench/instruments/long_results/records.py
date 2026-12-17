"""Read the offline snapshot without changing the product store or its payloads."""

import json
import os
import random
import re
import stat
from collections import Counter
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

from hermes_lcm.engine import _MISSING_TOOL_RESULT_STUB
from hermes_lcm.externalize import (
    _content_digest_prefix,
    _externalized_summary,
    extract_externalized_ref,
    is_generated_payload_ref_name,
    load_externalized_payload,
)
from hermes_lcm.ingest_protection import (
    _is_hermes_persisted_output_marker,
    _is_unrecoverable_tool_truncation_marker,
)
from hermes_lcm.message_analysis import _tool_call_id
from hermes_lcm.reconcile import _HERMES_PRUNED_TOOL_PLACEHOLDER
from hermes_lcm.sidecar_ingest import sidecar_session_id
from hermes_lcm.store import hidden_copy_clause
from hermes_lcm.tool_registry import TOOL_REGISTRY
from hermes_lcm.tools import _SUBAGENT_SOURCE

from bench.instruments.exact_rerun_rehearsal.draw import stored_calls
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError

SEED, DRAW_SIZE, PER_SESSION, MIN_CHARS = 20261217, 60, 6, 12_000
LCM_TOOLS = frozenset(spec.name for spec in TOOL_REGISTRY)
STUBS = {
    "[Externalized tool output:": "tool stub",
    "[GC'd externalized tool output:": "GC stub",
    "[Externalized payload:": "payload stub",
    "[Externalized LCM ingest payload:": "ingest stub",
}
FORMS = ("in full", "old tool stub", *STUBS.values(), "plain stub", "host note")
STATUSES = ("inline", "present", "missing", "mismatched")
REASONS = ("selected", "sample cap", "session cap", "structured", "small", "missing",
           "mismatched", "no file", "hidden copy", "helper", "LCM tool", "unmatched call")
COLUMNS = "m.store_id, m.session_id, m.conversation_id, m.source, m.role, m.content, m.tool_call_id, m.tool_calls, m.tool_name"


def decoded(text):
    try:
        return json.loads(text)
    except (ValueError, RecursionError, TypeError):
        return None


def may_be_structured(text):
    value = decoded(text) if text.lstrip().startswith("[") else None
    return isinstance(value, list) and all(isinstance(item, dict) and "type" in item for item in value)


def form_of(text):
    text = text.strip()
    for prefix, form in STUBS.items():
        if text.startswith(prefix) and (form != "ingest stub" or text.endswith("]")):
            if form == "tool stub" and text.startswith(prefix + " tool_call_id="):
                return "old tool stub"
            return form
    if text == _MISSING_TOOL_RESULT_STUB:
        return "plain stub"
    if (text == _HERMES_PRUNED_TOOL_PLACEHOLDER or _is_hermes_persisted_output_marker(text)
            or _is_unrecoverable_tool_truncation_marker(text)):
        return "host note"
    return "in full"


def safe_ref(ref):
    return isinstance(ref, str) and bool(ref) and not any(part in ref for part in ("..", "/", "\\", "\0")) and ref != "."


def load_saved(directory, ref):
    if not safe_ref(ref):
        return "mismatched", None
    try:
        root = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            handle = os.open(ref, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=root)
        finally:
            os.close(root)
        try:
            if not stat.S_ISREG(os.fstat(handle).st_mode):
                return "mismatched", None
            # Give the product reader the already opened inode. It cannot
            # follow a replacement symlink between the check and its read.
            payload = load_externalized_payload(
                str(handle), config=SimpleNamespace(large_output_externalization_path="/dev/fd"),
            )
            if not payload:
                # If the platform cannot reopen the fd, decode the same
                # pinned file with the product's metadata reader.
                os.lseek(handle, 0, os.SEEK_SET)
                with os.fdopen(os.dup(handle), encoding="utf-8") as file:
                    saved = json.load(file)
                payload = _externalized_summary(Path(ref), saved)
                payload["content"] = saved.get("content", "")
        finally:
            os.close(handle)
    except FileNotFoundError:
        return "missing", None
    except (OSError, ValueError, TypeError, AttributeError, RecursionError):
        return "mismatched", None
    if not payload or not isinstance(payload["content"], str):
        return "mismatched", None
    if is_generated_payload_ref_name(ref) and _content_digest_prefix(payload["content"]) != ref.rsplit("_", 2)[-2]:
        return "mismatched", None
    return "present", payload


def sizes(text, form):
    if form == "in full":
        return len(text), len(text.encode("utf-8"))
    match = re.search(r"; chars=(\d{1,15});(?: bytes=(\d{1,15});)?", text)
    return tuple(int(x) if x else None for x in match.groups()) if match else (None, None)


def inspect_result(row, directory):
    text = row["content"] or ""
    form = form_of(text)
    chars, byte_count = sizes(text, form)
    ref, payload = None, None
    status, structured = "inline", form == "in full" and may_be_structured(text)
    if form in (*STUBS.values(), "old tool stub"):
        ref = extract_externalized_ref(text)
        if form == "ingest stub":
            ref = text.rpartition("; ref=")[2].removesuffix("]")
        status, payload = load_saved(directory, ref)
        if payload and isinstance(full := payload["content"], str):
            actual = len(full), len(full.encode("utf-8"))
            expected = (payload["content_chars"], payload["content_bytes"])
            owner = payload["session_id"], payload["tool_call_id"]
            wanted = row["session_id"], row["tool_call_id"] or ""
            kind = {"ingest stub": "ingest_payload", "payload stub": payload["kind"]}.get(form, "tool_result")
            role = payload["role"]
            if (owner != wanted or (role != "tool" and not (kind == "ingest_payload" and not role))
                    or payload["kind"] != kind or actual != expected
                    or any(hint is not None and hint != value for hint, value in zip((chars, byte_count), actual))):
                status = "mismatched"
            else:
                chars, byte_count = actual
                structured = payload.get("structured") is True or may_be_structured(full)
        elif payload:
            status = "mismatched"
    return form, chars, byte_count, ref, status, structured, payload if status == "present" else None


def table_exists(conn, name):
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()


def matching_rows(rows):
    """Match exact call occurrences in chronological order within each conversation."""
    for _, session in groupby(rows, lambda row: row["session_id"]):
        latest, requests = {}, {}
        for row in session:
            convo = row["conversation_id"]
            if row["role"] == "user":
                requests[convo] = row
            elif row["role"] == "assistant":
                for call in stored_calls(row["tool_calls"]):
                    if key := _tool_call_id(call):
                        function = call.get("function")
                        latest[convo, key] = (row["store_id"], function, requests.get(convo))
            elif row["role"] == "tool":
                key = (row["tool_call_id"] or "").strip()
                yield row, latest.get((convo, key), (None, None, None))


def expansion_ref(function, text):
    if not isinstance(function, dict) or function.get("name") != "lcm_expand":
        return None
    args = function.get("arguments")
    args = decoded(args) if isinstance(args, str) else args
    ref = args.get("externalized_ref") if isinstance(args, dict) else None
    answer = decoded(text)
    if (safe_ref(ref) and isinstance(answer, dict) and "error" not in answer
            and answer.get("externalized_ref") == ref and isinstance(answer.get("content"), str)
            and answer.get("source_type") == "externalized_payload"):
        return ref
    return None


def sample(rows):
    eligible = [row for row in rows if row["reason"] == "selected"]
    random.Random(SEED).shuffle(eligible)
    sessions, selected = Counter(), []
    for row in eligible:
        if sessions[row["session"]] >= PER_SESSION:
            row["reason"] = "session cap"
        elif len(selected) == DRAW_SIZE:
            row["reason"] = "sample cap"
        else:
            sessions[row["session"]] += 1
            selected.append(row["id"])
    return selected


def scan(conn, directory, *, draw=False):
    """One walk of calls and result rows, with O(1) side-file lookups per stub."""
    keep, args = hidden_copy_clause(conn)
    visible = keep or "1"
    lineage = ("EXISTS (SELECT 1 FROM session_lineage WHERE child_session_id=m.session_id)"
               if table_exists(conn, "session_lineage") else "0")
    columns = f"{COLUMNS}, ({visible}) AS visible, ({lineage}) AS child"
    rows = conn.execute(f"""SELECT {columns} FROM messages m
        WHERE role='tool' OR (role='assistant' AND tool_calls IS NOT NULL)
        ORDER BY session_id, store_id""", args)
    totals, catalog, refs, opened = Counter(), [], set(), set()
    for row, (_, function, _) in matching_rows(rows):
        form, chars, byte_count, ref, status, structured, payload = inspect_result(row, directory)
        totals[form, status, structured] += 1
        if safe_ref(ref):
            refs.add(ref)
        answer = payload["content"] if payload else row["content"]
        if expanded := expansion_ref(function, answer):
            opened.add(expanded)
        if not draw:
            # Counts by size, without keeping any message text or session identity.
            catalog.append({"id": row["store_id"], "chars": chars, "bytes": byte_count,
                            "form": form, "file": status, "structured": structured})
            continue
        name = function.get("name") if isinstance(function, dict) else None
        helper = row["session_id"].startswith(sidecar_session_id("")) or row["source"] == _SUBAGENT_SOURCE or row["child"]
        if not row["visible"]:
            reason = "hidden copy"
        elif helper:
            reason = "helper"
        elif name in LCM_TOOLS or row["tool_name"] in LCM_TOOLS or (payload and payload.get("tool_name") in LCM_TOOLS):
            reason = "LCM tool"
        elif status in {"missing", "mismatched"}:
            reason = status
        elif status != "present":
            reason = "no file"
        elif structured:
            reason = "structured"
        elif chars <= MIN_CHARS:
            reason = "small"
        elif not name:
            reason = "unmatched call"
        else:
            reason = "selected"
        catalog.append({"id": row["store_id"], "session": row["session_id"], "chars": chars, "bytes": byte_count,
                        "reason": reason})
    return catalog, totals, len(refs & opened)


class Cases:
    def __init__(self, conn, ids, directory):
        self.conn, self.directory = conn, directory
        self.results = {}
        self.summaries = {}
        wanted = {row["store_id"]: row for row in conn.execute(
            f"SELECT {COLUMNS} FROM messages m WHERE store_id IN (SELECT value FROM json_each(?))",
            (json.dumps(ids),),
        )}
        if wanted.keys() != set(ids):
            raise RehearsalError("sample rows missing from snapshot")
        sessions = {row["session_id"] for row in wanted.values()}
        for session in sessions:
            rows = conn.execute(f"""SELECT {COLUMNS} FROM messages m
                WHERE session_id=? ORDER BY store_id""", (session,))
            for row, call in matching_rows(rows):
                if row["store_id"] in wanted:
                    self.results[row["store_id"]] = (row, call)

    def case(self, entry):
        row, (call_id, function, request) = self.results[entry["id"]]
        _, chars, size, _, status, structured, payload = inspect_result(row, self.directory)
        if status != "present" or structured or (chars, size) != (entry["chars"], entry["bytes"]):
            raise RehearsalError("sample payload missing or changed")
        return row, call_id, function, self.full_text(request) if request else None, payload["content"]

    def evidence(self, row, call_id):
        session, convo, result_id = row["session_id"], row["conversation_id"], row["store_id"]
        if session not in self.summaries:
            self.summaries[session] = {}
            if table_exists(self.conn, "summary_nodes"):
                relevant = {call[0] for r, call in self.results.values() if r["session_id"] == session}
                nodes = self.conn.execute("""SELECT node_id, source_ids FROM summary_nodes
                    WHERE session_id=? AND source_type='messages' ORDER BY node_id""", (session,))
                for node_id, sources in nodes:
                    for key in relevant.intersection(decoded(sources) or ()):
                        self.summaries[session].setdefault(key, node_id)
        node_id = self.summaries[session].get(call_id)
        summary = self.conn.execute("SELECT summary FROM summary_nodes WHERE node_id=?", (node_id,)).fetchone()[0] if node_id else None
        after = self.conn.execute(f"""SELECT {COLUMNS} FROM messages m
            WHERE session_id=? AND conversation_id IS ? AND store_id>? ORDER BY store_id""",
                                  (session, convo, result_id))
        words = []
        for later in after:
            if later["role"] != "assistant":
                break
            if content := self.full_text(later):
                words.append(content)
        return summary, "\n".join(words)

    def full_text(self, row):
        text = row["content"] or ""
        if row["role"] == "tool":
            payload = inspect_result(row, self.directory)[-1]
        else:
            ref = extract_externalized_ref(text) if form_of(text) == "payload stub" else None
            payload = load_saved(self.directory, ref)[1] if ref else None
        if (payload and payload["session_id"] == row["session_id"] and payload["role"] == row["role"]
                and isinstance(payload["content"], str)):
            return payload["content"]
        return text

    def prior_facts(self, candidates, normalized):
        found = set()
        for session, group in groupby(sorted(candidates), key=lambda item: item[0]):
            pending = {key: (call, passage) for _, key, call, passage in group}
            before = self.conn.execute(f"""SELECT {COLUMNS} FROM messages m
                WHERE session_id=? AND store_id<? ORDER BY store_id""",
                (session, max(call for call, _ in pending.values())))
            for previous in before:
                pending = {key: pair for key, pair in pending.items() if previous["store_id"] < pair[0]}
                if not pending:
                    break
                text = normalized(self.full_text(previous))
                for key in [key for key, (_, passage) in pending.items() if passage in text]:
                    found.add(key)
                    del pending[key]
        return found
