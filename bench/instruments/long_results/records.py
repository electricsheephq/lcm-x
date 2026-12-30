"""Read the offline snapshot without changing the product store or its payloads."""

import json
import os
import random
import re
import stat
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

from hermes_lcm.claude_code_store import FORK_PREFIX
from hermes_lcm.engine import _MISSING_TOOL_RESULT_STUB
from hermes_lcm.externalize import (
    _content_digest_prefix,
    _externalized_summary,
    extract_externalized_ref,
    is_generated_payload_ref_name,
    load_externalized_payload,
)
from hermes_lcm.ingest_content import _QUARANTINED_ASSISTANT_KIND
from hermes_lcm.ingest_persisted import _expected_persisted_output_chars
from hermes_lcm.ingest_protection import (
    _is_hermes_persisted_output_marker,
    _is_unrecoverable_tool_truncation_marker,
)
from hermes_lcm.message_analysis import _tool_call_id
from hermes_lcm.message_content import _extract_text_part_value, text_content_for_pattern_matching
from hermes_lcm.reconcile import _HERMES_PRUNED_TOOL_PLACEHOLDER
from hermes_lcm.sidecar_ingest import sidecar_session_id
from hermes_lcm.store import hidden_copy_clause
from hermes_lcm.store import _OWN_TOOL_NAMES
from hermes_lcm.tools import _SUBAGENT_SOURCE

from bench.instruments.exact_rerun_rehearsal.draw import stored_calls
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError

SEED, DRAW_SIZE, PER_SESSION, MIN_CHARS = 20261217, 60, 6, 12_000
LCM_TOOLS = _OWN_TOOL_NAMES  # with the removed ones: old chats hold their answers
STUBS = {
    "[Externalized tool output:": "tool stub",
    "[GC'd externalized tool output:": "GC stub",
    "[Externalized payload:": "payload stub",
    "[GC'd externalized payload:": "GC payload stub",
    "[Externalized LCM ingest payload:": "ingest stub",
}
EMBEDDED_STUB = re.compile(r"(?:" + "|".join(map(re.escape, STUBS)) + r").*?;\s*ref=[^;\]\s]+\]")
FORMS = ("in full", "old tool stub", *STUBS.values(), "plain stub", "host note")
STATUSES = ("inline", "present", "missing", "mismatched")
REASONS = ("selected", "sample cap", "session cap", "structured", "small", "missing",
           "mismatched", "no file", "hidden copy", "helper", "LCM tool", "unmatched call", "no summary",
           "partial stub")
COLUMNS = "m.store_id, m.session_id, m.conversation_id, m.source, m.role, m.content, m.tool_call_id, m.tool_calls, m.tool_name"


def decoded(text):
    try:
        return json.loads(text)
    except (ValueError, RecursionError, TypeError):
        return None


def structured_parts(text):
    value = decoded(text) if text.lstrip().startswith("[") else None
    if isinstance(value, list) and all(isinstance(item, dict) and "type" in item for item in value):
        return value


def may_be_structured(text):
    return structured_parts(text) is not None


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


def result_form(text):
    parts = structured_parts(text)
    pieces = [text] if parts is None else [
        _extract_text_part_value(part.get("text")) or _extract_text_part_value(part.get("content")) or ""
        for part in parts
    ]
    for piece in pieces:
        form = form_of(piece)
        if form in {"host note", "plain stub"}:
            return form, piece, parts is not None, False
        if match := EMBEDDED_STUB.search(piece):
            stub = match.group()
            return form_of(stub), stub, parts is not None, piece.strip() != stub
        if form != "in full":
            return form, piece, parts is not None, False
    return "in full", text, parts is not None, False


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
    if form == "host note":
        if match := re.search(r"\[Truncated:\s*tool response was (\d[\d,]{0,23}) chars\.", text, re.IGNORECASE):
            return int(match[1].replace(",", "")), None
        return _expected_persisted_output_chars(text), None
    match = re.search(r"; chars=(\d{1,15});(?: bytes=(\d{1,15});)?", text)
    return tuple(int(x) if x else None for x in match.groups()) if match else (None, None)


def ingest_ref(stub):
    return stub.strip().rpartition("; ref=")[2].removesuffix("]")


def inspect_result(row, directory):
    text = row["content"] or ""
    form, stub, structured, partial = result_form(text)
    chars, byte_count = sizes(stub, form)
    ref, payload = None, None
    status = "inline"
    if form in (*STUBS.values(), "old tool stub"):
        ref = ingest_ref(stub) if form == "ingest stub" else extract_externalized_ref(stub)
        status, payload = load_saved(directory, ref)
        if payload and isinstance(full := payload["content"], str):
            actual = len(full), len(full.encode("utf-8"))
            expected = (payload["content_chars"], payload["content_bytes"])
            same_call = payload["tool_call_id"] == (row["tool_call_id"] or "")
            kind = payload["kind"]
            if form == "ingest stub":
                valid_kind = kind == "ingest_payload"
                same_call = not payload["tool_call_id"]
            elif form in {"payload stub", "GC payload stub"}:
                valid_kind = kind != "tool_result"
            else:
                valid_kind = kind == "tool_result"
            role = payload["role"]
            if (payload["session_id"] != row["session_id"] or not same_call
                    or (role != "tool" and not (kind == "ingest_payload" and not role))
                    or not valid_kind or actual != expected
                    or any(hint is not None and hint != value for hint, value in zip((chars, byte_count), actual))):
                status = "mismatched"
            else:
                chars, byte_count = actual
                structured = structured or payload.get("structured") is True or may_be_structured(full)
        elif payload:
            status = "mismatched"
    return form, chars, byte_count, ref, status, structured, payload if status == "present" and not partial else None


def table_exists(conn, name):
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()


def result_leaves(conn, wanted):
    """Index the first-level leaves for the requested result IDs in one pass."""
    leaves = defaultdict(list)
    if wanted and table_exists(conn, "summary_nodes"):
        # Rollover can move a summary to another session while retaining the
        # exact store IDs of its original message sources.
        nodes = conn.execute("""SELECT node_id, source_ids FROM summary_nodes
            WHERE depth=0 AND source_type='messages' ORDER BY node_id""")
        for node, sources in nodes:
            for result in wanted.intersection(decoded(sources) or ()):
                leaves[result].append(node)
    return leaves


def matching_rows(rows):
    """Match exact call occurrences in chronological order within each conversation."""
    for _, session in groupby(rows, lambda row: row["session_id"]):
        latest, requests = defaultdict(dict), {}
        for row in session:
            convo = row["conversation_id"]
            if row["role"] == "user":
                requests[convo] = row
                latest.pop(convo, None)
            elif row["role"] == "assistant":
                for call in stored_calls(row["tool_calls"]):
                    if key := _tool_call_id(call):
                        function = call.get("function", call)
                        latest[convo][key] = (row["store_id"], function, requests.get(convo))
            elif row["role"] == "tool":
                key = (row["tool_call_id"] or "").strip()
                yield row, latest.get(convo, {}).get(key, (None, None, None))


def expansion_ref(function, text):
    if not isinstance(function, dict) or function.get("name") != "lcm_expand":
        return None
    args = function.get("arguments")
    args = decoded(args) if isinstance(args, str) else args
    ref = args.get("externalized_ref") if isinstance(args, dict) else None
    if isinstance(ref, str):
        ref = ref.strip()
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
    forks = set()
    if draw and table_exists(conn, "metadata"):
        # A fork can have its capture marker before its parent link exists.
        markers = conn.execute("SELECT key, value FROM metadata WHERE key GLOB ?", (FORK_PREFIX + "*",))
        forks = {key.removeprefix(FORK_PREFIX) for key, value in markers if decoded(value)}
    columns = f"{COLUMNS}, ({visible}) AS visible, ({lineage}) AS child"
    rows = conn.execute(f"""SELECT {columns} FROM messages m
        WHERE role IN ('user', 'tool') OR (role='assistant' AND tool_calls IS NOT NULL)
        ORDER BY session_id, store_id""", args)
    totals, catalog, refs, opened = Counter(), [], set(), set()
    long_results = set()
    for row, (_, function, _) in matching_rows(rows):
        form, chars, byte_count, ref, status, structured, payload = inspect_result(row, directory)
        if chars is not None and chars > MIN_CHARS:
            long_results.add(row["store_id"])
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
        helper = (row["session_id"].startswith(sidecar_session_id("")) or row["source"] == _SUBAGENT_SOURCE
                  or row["child"] or row["session_id"] in forks)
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
        elif not payload:
            reason = "partial stub"
        elif chars <= MIN_CHARS:
            reason = "small"
        elif not name:
            reason = "unmatched call"
        else:
            reason = "selected"
        catalog.append({"id": row["store_id"], "session": row["session_id"], "chars": chars, "bytes": byte_count,
                        "reason": reason})
    covered = result_leaves(conn, long_results)
    if draw:
        for row in catalog:
            if row["reason"] == "selected" and row["id"] not in covered:
                row["reason"] = "no summary"
    uncovered = len(long_results) - len(covered)
    return catalog, totals, len(refs & opened), uncovered


class Cases:
    def __init__(self, conn, ids, directory):
        self.conn, self.directory = conn, directory
        self.results = {}
        self.summaries = None
        self.last_result = {}
        visible, self.visible_args = hidden_copy_clause(conn)
        self.visible = visible or "1"
        wanted = {row["store_id"]: row for row in conn.execute(
            f"SELECT {COLUMNS} FROM messages m WHERE store_id IN (SELECT value FROM json_each(?))",
            (json.dumps(ids),),
        )}
        if wanted.keys() != set(ids):
            raise RehearsalError("sample rows missing from snapshot")
        sessions = {row["session_id"] for row in wanted.values()}
        for session in sessions:
            rows = conn.execute(f"""SELECT {COLUMNS} FROM messages m
                WHERE session_id=? AND ({self.visible}) ORDER BY store_id""", (session, *self.visible_args))
            for row, call in matching_rows(rows):
                if call[0] in self.last_result or (row["store_id"] in wanted and call[0] is not None):
                    self.last_result[call[0]] = row["store_id"]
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
        if self.summaries is None:
            self.summaries = result_leaves(self.conn, set(self.results))
        summaries = ()
        if nodes := self.summaries.get(result_id):
            summaries = tuple(text for (text,) in self.conn.execute("""SELECT summary FROM summary_nodes
                WHERE node_id IN (SELECT value FROM json_each(?)) ORDER BY node_id""", (json.dumps(nodes),)))
        after = self.conn.execute(f"""SELECT {COLUMNS} FROM messages m
            WHERE session_id=? AND conversation_id IS ? AND store_id>?
                AND ({self.visible}) ORDER BY store_id""",
                                  (session, convo, self.last_result.get(call_id, result_id), *self.visible_args))
        words = []
        for later in after:
            if later["role"] in {"tool", "user"}:
                break
            if later["role"] == "assistant":
                content = self.full_text(later)
                parts = structured_parts(content)
                if parts is not None:
                    content = "\n".join(
                        _extract_text_part_value(part.get("text")) or _extract_text_part_value(part.get("content")) or ""
                        for part in parts if part["type"] in ("text", "input_text", "output_text")
                    )
                if content.strip():
                    words.append(content)
        return summaries, "\n".join(words)

    def full_text(self, row):
        text = row["content"] or ""
        if row["role"] == "tool":
            payload = inspect_result(row, self.directory)[-1]
        elif (row["role"] == "assistant" and form_of(text) == "ingest stub"
              and text.lstrip().startswith("[Externalized LCM ingest payload: assistant output quarantined;")):
            _, payload = load_saved(self.directory, ingest_ref(text))
            if payload and payload["kind"] != _QUARANTINED_ASSISTANT_KIND:
                payload = None
        else:
            ref = extract_externalized_ref(text) if form_of(text) == "payload stub" else None
            payload = load_saved(self.directory, ref)[1] if ref else None
        if (payload and payload["session_id"] == row["session_id"] and payload["role"] == row["role"]
                and isinstance(payload["content"], str)):
            return payload["content"]
        return text

    def prior_facts(self, candidates, normalized, call_arguments):
        """Check each session's messages and decoded calls up to each result."""
        found = set()
        for session, group in groupby(sorted(candidates), key=lambda item: item[0]):
            pending = {result: pattern for _, result, pattern in group}
            before = self.conn.execute(f"""SELECT {COLUMNS} FROM messages m
                WHERE session_id=? AND store_id<? ORDER BY store_id""",
                (session, max(pending)))
            for previous in before:
                pending = {result: pattern for result, pattern in pending.items() if previous["store_id"] < result}
                if not pending:
                    break
                text = self.full_text(previous)
                texts = [normalized(text)]
                if parts := structured_parts(text):
                    texts.append(normalized(text_content_for_pattern_matching(parts) or ""))
                for call in stored_calls(previous["tool_calls"]):
                    if isinstance(call, dict):
                        texts.extend(map(normalized, call_arguments(call.get("function", call))))
                for result, pattern in pending.copy().items():
                    if any(pattern.search(text) for text in texts):
                        found.add(result)
                        del pending[result]
        return found
