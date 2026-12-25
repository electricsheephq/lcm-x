"""One phase of one reliability cell, run by the HOST python with cwd = the host source tree.

Imports only the stdlib and host modules; the plugin under test loads through the Hermes plugin
loader from ``HERMES_HOME/plugins/``. The provider client is a MagicMock scripted per turn, the
host aux LLM and the LCM summariser are stubbed, and sockets are blocked. Generalises ``_PROBE`` /
``_CRASH_PROBE`` in tests/test_real_turn_loop_acp_override.py. Every host shape it emulates is
cited as ``file:line`` in the current host tree (``citations`` in phase-<X>.json).

Last stdout line: ``{"exit": done|crash|clean_exit|tip_switch|unsupported, "next_turn": N, ...}``.
"""
import argparse
import contextlib
import hashlib
import importlib
import inspect
import io
import ipaddress
import json
import logging
import os
try:  # Windows: pwd is POSIX-only; guarded so import succeeds there (#3178).
    import pwd
except ModuleNotFoundError:
    pwd = None
import re
import socket
import sqlite3
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

ANCHORS = {  # shape -> (host file, text on the cited line)
    "acp_persist": ("acp_adapter/server.py", "persist_user_message=user_text"),
    "acp_strip": ("acp_adapter/server.py", "user_text = _extract_text(prompt).strip()"),
    "acp_restore": ("acp_adapter/session.py", "get_messages_as_conversation(session_id, repair_alternation=True)"),
    "acp_cancel": ("acp_adapter/server.py", "request_hard_interrupt(state.agent)"),
    "acp_retry": ("acp_adapter/server.py", "def _attach_interrupted_prompt"),
    "acp_compress": ("acp_adapter/commands.py", "def _cmd_compress"),
    "gateway_transcript": ("gateway/session_transcript.py", "def load_transcript"),
    "gateway_user_text": ("gateway/run_turn.py", "def _hmwa_apply_message_timestamp"),
    "gateway_run": ("gateway/run_turn_runner.py", "return agent.run_conversation(api_message"),
    "user_merge": ("agent/agent_runtime_helpers.py", "def _merge_consecutive_users"),
    "orphan_drop": ("agent/agent_runtime_helpers.py", "def _drop_stray_tool_results"),
    "rotation_start": ("agent/conversation_compression.py", "def _notify_context_engine_compression_complete"),
    "rotation_end": ("agent/conversation_compression.py", "agent.commit_memory_session("),  # r34.10 passes original_messages
    "session_transition": ("run_agent.py", "def _transition_context_engine_session"),
    "summary_aborted": ("agent/context_compressor.py", '"summary_generation_aborted"'),
    "cron_agent": ("cron/scheduler.py", 'platform="cron"'),
    "cron_close": ("cron/scheduler.py", "agent.close()"),
    "commit_telemetry": ("agent/conversation_compression.py", "context compression attempt telemetry: %s"),
    "failed_turn_notice": ("agent/turn_failure_copy.py", "FAILED_TURN_NOTICE = ("),
    "tool_dispatch": ("model_tools.py", "def handle_function_call("),
    "gateway_key_start": ("agent/agent_init.py", 'conversation_id=getattr(agent, "_gateway_session_key", None)'),
    "gateway_key_rotation": ("agent/conversation_compression.py", 'conversation_id=getattr(agent, "_gateway_session_key", None)'),
    "engine_tool_dispatch": ("agent/tool_executor.py", "agent.context_compressor.handle_tool_call(function_name"),
}
# Each fallback is a host file and the text to cite there.
MOVED = {
    "acp_restore": ("acp_adapter/session.py", "ConversationRequest(repair_alternation=True)"),
    "gateway_user_text": ("gateway/run_turn_prepare.py", "def _hmwa_apply_message_timestamp"),
    "gateway_run": ("gateway/run_turn_runner.py", "result = agent.run_conversation(api_message"),
    "user_merge": ("session_rules/turns.py", "def _merge_consecutive_users"),
    "orphan_drop": ("session_rules/turns.py", "def _drop_stray_tool_results"),
    "commit_telemetry": ("agent/conversation_compression_telemetry.py", "context compression attempt telemetry: %s"),
    "tool_dispatch": ("tools/calls.py", "def handle_function_call("),
    "viewer": ("acp_adapter/entry.py", "agent = GatewayACPAgent()"),  # v1.1.0 removed server.py
    "webhook_session": ("gateway/platforms/webhook.py", 'return f"webhook:v2:{token}"'),
    "webhook_close": ("gateway/platforms/webhook.py", "async def _end_webhook_session"),
}
# Host modules whose executed file must lie in the verified host tree (import provenance).
HOST_PREFIXES = ("run_agent", "hermes_state", "hermes_cli", "hermes_constants", "agent", "model_tools", "tools",
                 "acp_adapter", "gateway", "cron", "session_rules", "persistence", "persistence_assembly")
FAULT_CITES = {  # the host code path each fault or scenario relies on; uncitable -> the cell is UNSUPPORTED
    "crash_after_compaction_before_reply": ["user_merge"],
    "crash_mid_tool_call": ["user_merge"],
    "crash_after_rotation_before_child_row": ["rotation_start"],
    "crash_between_session_end_and_start": ["rotation_end", "rotation_start"],
    "cancel_then_retry": ["acp_cancel", "acp_retry"],
}
COMMITTED = '"commit_status":"committed"'
LOG_COUNTS = {
    "publication_invariant_conflict": "publication_invariant_conflict",
    "commit_logged": "as a compaction commit",
    "summary_generation_aborted": "summary_generation_aborted",
    "native_unusable": "native recovery did not produce a usable summary",
    "orphan_log": "orphaned tool result",
    "resident_engine_conflict": "resident_engine_conflict",
    "skipped_ingest_resident_conflict": "skipped ingest: stable engine use ended with resident_engine_conflict",
    "recorded_replaced": "LCM recorded host-replaced rows",
    "survival_fit": "LCM survival fit applied",
    "exit_fit": "LCM survival fit applied (reason=exit_fit:",
    "exit_fit_skipped": "LCM exit fit skipped",
}


def occurrence_rows(messages):
    """Complete, payload-free occurrence hashes at the observed seam (never unique-key counts)."""
    return [{"index": i, "role": m.get("role"), "sha256": hashlib.sha256(m["content"].encode()).hexdigest(),
             "bytes": len(m["content"].encode())}
            for i, m in enumerate(messages) if isinstance(m, dict) and isinstance(m.get("content"), str)]


def observe(emit, seam, action):
    """Observation is best effort, including its error sink; never replace engine execution."""
    try:
        return action()
    except Exception as exc:
        try:
            emit(event="observer_error", seam=seam, error=type(exc).__name__)
        except Exception:
            try:
                logging.getLogger(__name__).warning("observer_error seam=%s error=%s", seam, type(exc).__name__)
            except Exception:
                pass


def trace_final_tail(etype, is_final):
    """Observe the engine's actual boundary; never recompute it outside its invocation."""
    original = getattr(etype, "_fresh_tail_boundary", None)
    if original is None:
        return  # older products without the seam cannot provide drained proof
    def traced(self, messages, *args, **kwargs):
        boundary = original(self, messages, *args, **kwargs)
        if is_final():
            def record():
                observations = getattr(self, "_probe_tail_observations", [])
                observations.append({"session": self._session_id, "boundary": dict(vars(boundary)),
                                     "rows": [{"role": m.get("role"), "sha256": hashlib.sha256(
                                         str(m.get("content") or "").encode()).hexdigest()} for m in messages]})
                self._probe_tail_observations = observations
            observe(lambda **kw: setattr(self, "_probe_tail_observations", [{"error": "unobserved"}]),
                    "final_tail", record)
        return boundary
    etype._fresh_tail_boundary = traced


def trace_occurrences(etype, emit, context):
    """Observe actual engine ingress without changing arguments, return values or exceptions."""
    def carriers(engine, messages):
        verify = getattr(engine, "_generated_context_carrier_remainder", None)
        if verify is None:
            return
        for message in messages:
            remainder = verify(message)  # the product checks the summary bytes against its DAG nodes
            if not isinstance(remainder, str) or not remainder.strip():
                continue
            content = message["content"]
            if not content.endswith(remainder):
                continue
            offset = len(content[:-len(remainder)].encode()) + len(remainder.encode()) - len(remainder.lstrip().encode())
            offset -= len(content.encode()) - len(content.lstrip().encode())
            emit(event="engine_carrier", session=getattr(engine, "_session_id", None), **context(),
                 sha256=hashlib.sha256(content.strip().encode()).hexdigest(), bytes=len(content.strip().encode()),
                 spans=[{"sha256": hashlib.sha256(remainder.strip().encode()).hexdigest(),
                         "byte_offset": offset, "bytes": len(remainder.strip().encode())}])

    for name in ("ingest", "on_turn_complete", "compress"):
        original = getattr(etype, name, None)
        if original is None:
            continue

        def traced(self, messages, *args, _original=original, _name=name, **kwargs):
            observe(emit, _name + ":ingress", lambda: emit(
                event="engine_ingress", seam=_name, session=getattr(self, "_session_id", None),
                **context(), occurrences=occurrence_rows(messages)))
            observe(emit, _name + ":carriers", lambda: carriers(self, messages))
            result = _original(self, messages, *args, **kwargs)
            if _name == "compress" and isinstance(result, list):
                observe(emit, _name + ":post_carriers", lambda: carriers(self, result))
            return result
        setattr(etype, name, traced)


def trace_user_merges(helpers, emit, context):
    """Record exact input spans only when the real host merge pass emits their newline join."""
    original = getattr(helpers, "_merge_consecutive_users", None)
    passes = getattr(helpers, "_SEQUENCE_REPAIR_PASSES", ())
    if original is None or original not in passes:
        return False

    def record(before, result, count):
        if count and before is not None:
            outputs = {m.get("content") for m in result if isinstance(m, dict) and m.get("role") == "user"
                       and isinstance(m.get("content"), str)}
            for start in range(len(before)):
                parts = []
                for role, text in before[start:start + 64]:
                    if role != "user" or not isinstance(text, str) or not text:
                        break
                    parts.append(text)
                    joined = "\n\n".join(parts)
                    if len(parts) < 2 or joined not in outputs:
                        continue
                    spans, offset = [], 0
                    leading = len(joined.encode()) - len(joined.lstrip().encode())
                    for part in parts:
                        raw = part.encode()
                        spans.append({"sha256": hashlib.sha256(part.strip().encode()).hexdigest(),
                                      "byte_offset": offset + len(raw) - len(part.lstrip().encode()) - leading,
                                      "bytes": len(part.strip().encode())})
                        offset += len(raw) + 2
                    emit(event="host_merge", **context(), sha256=hashlib.sha256(joined.strip().encode()).hexdigest(),
                         bytes=len(joined.strip().encode()), spans=spans,
                         occurrences=occurrence_rows([{"role": "user", "content": t} for t in parts]))
    def traced(messages):
        before = observe(emit, "host_merge:before", lambda: [
            (m.get("role"), m.get("content")) if isinstance(m, dict) else (None, None) for m in messages])
        result = original(messages)
        observe(emit, "host_merge:after", lambda: record(before, *result))
        return result
    helpers._SEQUENCE_REPAIR_PASSES = tuple(traced if p is original else p for p in passes)
    return True
UNSHORTENED = "LCM survival fit could not shorten the list"
FILLER = "alpha beta gamma delta "


def request_contains(messages: list[dict], text: str) -> bool:
    """Full current-request bytes in one provider message; a tag alone is insufficient."""
    return any(text in str(m.get("content") or "") for m in messages)


def write_tool_files(files: Path, cell: dict) -> None:
    """Shared R1/R2 fixtures; distinct paths bypass the host's identical-read dedup."""
    files.mkdir(exist_ok=True)
    (files / "small.txt").write_text("small deterministic file\n")
    if cell.get("id") == "default-window/objective-1221":
        # Real reads use fixed ~/ paths; --out and --scratch-root never enter the tool arguments.
        objective_files = Path.home() / "objective-1221"
        objective_files.mkdir(exist_ok=True)
        for n, size in enumerate([24000, 16000] + [7400] * 9, 1):
            text = "".join(f"Record {i:04d}: datum for task step {n:02d}.\n"
                           for i in range(size // 30 + 1))[:size]
            (objective_files / f"big-{n:02d}.txt").write_text(text)
    lines = cell.get("big_lines", 400)
    (files / "big.txt").write_text("".join(f"line {i:05d}: " + FILLER * 8 + "\n" for i in range(lines)))
    for n in range(1, cell.get("big_files", 0) + 1):
        (files / f"big-{n:02d}.txt").write_text(
            "".join(f"f{n:02d} line {i:05d}: " + FILLER * 8 + "\n" for i in range(lines)))


def _log_counts(log: str) -> dict:
    counts = {k: log.count(v) for k, v in LOG_COUNTS.items()}
    # #668: routine threshold headroom is not a compaction miss; an exit over the window budget logs as a plain fit
    counts["survival_fit"] -= counts["exit_fit"]
    # #714: a non-exit fit that could not shorten an over-budget list is a compaction miss too (#599 logs it apart)
    counts["fit_unshortened"] = sum(1 for line in log.splitlines()
                                    if UNSHORTENED in line and "reason=exit_fit:" not in line)
    return counts


def phase_log_fields(log: str) -> dict:
    """The log-derived phase fields, computed before the phase JSON is written: the counts, and (for
    native-on-off, the pre_publication_counts diagnostic) the counts after this phase's first publication."""
    first_commit = log.find("LCM compaction #")
    return {"compactions_logged": len(re.findall(r"LCM compaction #\d+", log)),
            "log_counts": _log_counts(log),
            "log_counts_after_commit": None if first_commit < 0 else {
                k: v for k, v in _log_counts(log[first_commit:]).items()
                if k in ("publication_invariant_conflict", "survival_fit") or (k == "fit_unshortened" and v)}}


def provenance(cell, extra=()):
    """Where every loaded host module (and each cited, not yet loaded one) was executed from; a file outside the
    verified host tree, or the plugin outside its exported tree, is a violation."""
    import importlib.util
    src, tree = Path(cell["host_src"]).resolve(), Path(cell["plugin"]["tree"]).resolve()
    mods, bad = {}, []
    names = [n for n in list(sys.modules) if n.split(".")[0] in HOST_PREFIXES or n.startswith("hermes_plugins.")]
    for name in names + [n for n in extra if n not in sys.modules]:
        try:
            origin = getattr(sys.modules.get(name), "__file__", None) or (importlib.util.find_spec(name) or SimpleNamespace(origin=None)).origin
        except (ImportError, ValueError):
            origin = None
        if not origin or origin in ("built-in", "frozen"):
            continue
        mine = name == cell["plugin"]["module"] or name.startswith(cell["plugin"]["module"] + ".")
        path, root = Path(origin).resolve(), tree if mine else src
        mods[name] = str(path)
        if root not in path.parents:
            bad.append(f"{name} -> {path}")
    exe_ok = Path(sys.executable).absolute() == Path(cell["host_python"]).absolute()
    if not exe_ok:
        bad.append(f"sys.executable {sys.executable} != {cell['host_python']}")
    return {"executable": sys.executable, "version": sys.version.split()[0], "modules": len(mods),
            "core": {k: mods.get(k) for k in ("run_agent", "hermes_state", "hermes_cli.plugins", "model_tools",
                                              "agent.context_compressor", "agent.conversation_compression")},
            "cited": {k: mods.get(k) for k in extra}, "violations": bad[:20]}


def check_result(name, args, result):
    """(ok, detail, chars) for one executed tool call: no error payload, and read_file returned the whole file."""
    text = result if isinstance(result, str) else json.dumps(result, default=str)
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, dict) and (data.get("error") or data.get("success") is False):
        return False, f"error: {str(data.get('error'))[:160]}", len(text)
    if name == "read_file":
        path = Path(str((args or {}).get("path", ""))).expanduser()  # the host expands "~" itself
        want = len(path.read_text().splitlines()) if path.is_file() else None
        if not isinstance(data, dict) or data.get("truncated") or want is None or data.get("total_lines") != want:
            return False, f"read_file result incomplete (total_lines {(data or {}).get('total_lines')} of {want})", len(text)
    return True, "", len(text)


def cite(key, src="", anchors=ANCHORS):
    for rel, needle in filter(None, (anchors[key], MOVED.get(key))):
        try:
            lines = (Path(src) / rel).read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        if found := next((f"{rel}:{i}" for i, line in enumerate(lines, 1) if needle in line), None):
            return found
    return None


def citation_module(location):
    return location.partition(":")[0].removesuffix(".py").replace("/", ".")


def repair_helpers(citations):
    location = citations["user_merge"] or citations["orphan_drop"] or ANCHORS["user_merge"][0]
    return importlib.import_module(citation_module(location))


def host_transcript(home):
    """Read live replay and the compression tip through the host's storage interface."""
    try:
        from persistence_assembly import open_persistence, profile_scope
    except ModuleNotFoundError as exc:
        if exc.name != "persistence_assembly":
            raise
        from hermes_state import SessionDB
        db = SessionDB(db_path=home / "state.db")
        return (lambda sid: db.get_messages_as_conversation(sid, repair_alternation=True),
                lambda sid: db.get_compression_tip(sid) or sid)

    from persistence.conversation.messages import ConversationRequest
    store = open_persistence(profile_scope(home=home))

    def history(sid):
        return [message.as_openai_message() for message in
                store.messages.read_conversation(sid, ConversationRequest(repair_alternation=True))]

    return history, lambda sid: store.lineage.tip(sid) or sid


def refusal(cell_dir):
    real_home = Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()
    for name in ("HERMES_HOME", "HOME"):
        value = os.environ.get(name)
        path = Path(value).resolve() if value else None
        if path is None or path == real_home or path == real_home / ".hermes" or real_home / ".hermes" in path.parents:
            return f"{name}={value!r} is unset or resolves to the real home or under ~/.hermes"
    resolved = Path(cell_dir).resolve()
    if any(str(resolved) == p or str(resolved).startswith(p + "/") for p in ("/tmp", "/private/tmp")):
        return f"--cell-dir {resolved} is under /tmp"
    for key, value in os.environ.items():  # an LCM path override may only point inside this cell
        if key.upper().startswith("LCM_") and re.search(r"(_PATH|_DIR|_HOME|_FILE)$", key, re.I) and value:
            if resolved not in Path(value).expanduser().resolve().parents:
                return f"{key}={value!r} points outside the cell dir"
    return None


def user_text(cell, prefix, t):
    if cell.get("id") == "default-window/objective-1221":
        if t == 2:
            # Fixed plain-row objective from #1221's engine regression, with the harness turn tag.
            return "[T02] user turn 2: Keep the following objective verbatim.\n" + ("plan " * 9600) + " end."
        return f"[{prefix}{t:02d}] user turn {t}: Earlier request. end."
    ut = cell["user_text"]
    if t in ut.get("continue_turns", []):
        return "continue"
    n = int(ut.get("identical_turns", {}).get(str(t), t))
    sep = "\n\n" if ut.get("separator_turns") == "all" or n in ut.get("separator_turns", []) else ""
    steps = sorted((int(k), v) for k, v in ut.get("repeat_from", {}).items() if int(k) <= t)  # {"151": 800}: from turn 151
    body = (FILLER * (steps[-1][1] if steps else ut["repeat"])).rstrip()
    if payload := ut.get("payload", {}).get(str(t)):  # #659 probes: a phrase at the head or the middle of the body
        words = body.split(" ")
        k = len(words) // 2 if payload.get("at") == "mid" else 0
        body = " ".join(words[:k] + [payload["text"]] + words[k:])
    if sep:  # >=64 paragraph separators inside the prompt (#545)
        words = body.split(" ")
        step = max(1, len(words) // 70)
        body = sep.join(" ".join(words[i:i + step]) for i in range(0, len(words), step))
    text = f"[{prefix}{n:02d}] user turn {n}: {body} end."
    if t in ut.get("edge_ws_turns", []):
        text = "  " + text + " \n"
    return text + ("\n" if ut.get("trailing_ws") else "")


# #1931 delegated-child cells: the delegate_task goal is the child's own tagged user row, so a provider request from the
# child is recognised by its last user row and B1/B2 score the child's rows in its own lineage.
CHILD_TAG = r"\[(D\d{2,3})\] user turn"


def child_goal(t: int) -> str:
    return f"[D{t:02d}] user turn {t}: a delegated task, answer in one word."


def child_reply(t: int) -> str:
    return f"reply to D{t:02d}: child done."


def install_p8(cell_dir, phase, faults, fired, fire, cur, checkpoint=None):
    """Read-only, fail-open audit of the host's own resolution and commit seams (R1)."""
    state = {"supported": False, "notes": [], "duplicates": []}
    pinned, emitted, local, seen_db = {}, set(), threading.local(), {}
    enabled = os.environ.get("LCM_RELIABILITY_P8") != "off"

    def safe(fn, *args):
        try:
            return fn(*args)
        except Exception as exc:
            state["notes"].append(type(exc).__name__)  # never exception text / payload

    def key(msg):
        uid = msg.get("message_uid")
        return hashlib.sha256(uid.encode()).hexdigest() if isinstance(uid, str) and uid else None

    def pin(messages):
        if enabled:
            pinned.update((id(m), m) for m in messages if isinstance(m, dict))

    def log(ev):
        with open(cell_dir / "p8-events.jsonl", "a") as fh:
            fh.write(json.dumps({"phase": phase, **ev}) + "\n")

    def sweep(conn):
        duplicates = []
        for sid, role, uid, ids in conn.execute(
                "SELECT session_id,role,message_uid,group_concat(id) FROM messages WHERE active=1 "
                "AND message_uid IS NOT NULL AND message_uid != '' GROUP BY session_id,role,message_uid HAVING count(*)>1"):
            hashed = key({"message_uid": uid})
            duplicates.append({"session": sid, "role": role, "uid": hashed,
                               "row_ids": [int(i) for i in ids.split(',')], "lcm": (sid, role, hashed) in emitted})
        return duplicates

    def end_sweep():
        if state["supported"]:
            # The database host_db last read for the agent, so both sweeps audit the one the agent writes.
            path = seen_db["path"] if "path" in seen_db else Path(os.environ["HERMES_HOME"]) / "state.db"
            with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
                state["duplicates"] = sweep(conn)
        return state

    try:
        # Hermes 1.0.x moved the resolvers to the store package, whose batch write looks the resolver up there
        # at call time (_store/messages.py _append_messages_in_transaction); older hosts keep them in agent.
        try:
            import persistence.sqlite.conversation._store.transcript_repair as repair
        except ImportError:
            import agent.transcript_repair as repair
        import agent.session_persistence as persistence
        import agent.conversation_compression as compression
        resolve, write, commit = repair.resolve_and_repair_transcript_batch, persistence._db_flush_write, compression._commit_compaction
        physical, logical, digest = repair._active_message_row, repair._active_logical_message_row, repair.transcript_row_snapshot
    except (ImportError, AttributeError):
        return state, pin, lambda: state
    if not enabled and "p8_inject" not in faults:
        return state, pin, lambda: state
    state["supported"] = enabled
    for path in cell_dir.glob("phase-*.json"):
        try:
            history = json.loads(path.read_text()).get("p8", {}).get("emitted", [])
            if not isinstance(history, list) or any(not isinstance(k, list) or len(k) != 3 for k in history):
                raise ValueError
            emitted.update(tuple(k) for k in history)
        except (OSError, ValueError, TypeError, AttributeError):
            state["notes"].append("phase_history_unreadable")

    @contextlib.contextmanager
    def host_db(agent):
        """The host's connection under its lock; a Hermes 1.0.x SessionDB has none (it forwards to a store
        handle), so there a read-only connection to the same state.db, which sees committed rows only. Its path is the
        handle's own profile (persistence_assembly._state_db: <scope.profile_dir>/state.db), else HERMES_HOME's; with
        neither this raises and the audit records it as incomplete."""
        sdb = agent._session_db
        if hasattr(sdb, "_conn"):
            with sdb._lock:
                yield sdb._conn
            return
        scope = getattr(getattr(sdb, "_store", None), "scope", None)
        home = Path(scope.profile_dir) if scope is not None else Path(os.environ["HERMES_HOME"])
        seen_db["path"] = home / "state.db"
        conn = sqlite3.connect(f"file:{seen_db['path']}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def flush_sweep(agent):
        with host_db(agent) as conn:
            safe(log, {"event": "sweep", "duplicates": safe(sweep, conn) or []})

    def before(conn, sid, rows):
        records = []
        for msg in rows:
            live = getattr(local, "pairs", {}).get(id(msg), msg)
            rid, expected, role = msg.get("_row_id"), msg.get("_db_row_snapshot"), msg.get("role", "unknown")
            target = physical(conn, sid, rid, role) if isinstance(rid, int) else (
                logical(conn, sid, role, repair.message_uid_or_none(msg)) if isinstance(expected, str) else None)
            target = dict(target) if target is not None else None
            if target is not None and "session_id" not in target:
                target["session_id"] = conn.execute("SELECT session_id FROM messages WHERE id=?",
                                                    (target["id"],)).fetchone()[0]
            rec = {"event": "flush_resolve", "session": sid, "role": live.get("role"), "uid": key(live),
                   "lcm": id(live) in pinned or (sid, live.get("role"), key(live)) in emitted,
                   "path": "row_id" if isinstance(rid, int) else "uid_snapshot", "row_id": rid,
                   "expected": expected, "target_id": target["id"] if target else None,
                   "target_session": target["session_id"] if target else None,
                   "target_role": target["role"] if target else None, "target_uid": key(target or {}),
                   "active": target["active"] if target else None, "before": digest(target) if target else None,
                   "active_count": conn.execute("SELECT count(*) FROM messages WHERE session_id=? AND active=1 "
                                                "AND role=? AND message_uid=?", (sid, role, msg.get("message_uid"))).fetchone()[0]}
            records.append((msg, rec))
        return records

    def after(conn, sid, records):
        for msg, rec in records:
            row = conn.execute("SELECT * FROM messages WHERE session_id=? AND id=?", (sid, rec["target_id"])).fetchone()
            rec["after"] = digest(row) if row else None
            rec["effect"] = rec["after"] != rec["before"] or bool((msg.get("_canonical_row") or {}).get("_content_only"))
            # Label from the host's own per-dict output: an earlier dict of the same batch can rewrite this
            # target first, so the pre-batch digest cannot tell ADOPT from REWRITE.
            canonical = msg.get("_canonical_row")
            adopted = isinstance(canonical, dict) and not canonical.get("_metadata_only")
            # A dict that carried an address resolving to nothing (e.g. a parent-session _row_id after rotation:
            # the resolvers are session-scoped) is reported apart from a plain insert, never failed.
            addressed = isinstance(rec["row_id"], int) or isinstance(rec["expected"], str)
            rec["action"] = ("UNRESOLVED" if row is None and addressed else "INSERT" if row is None else
                             "LEGACY" if not isinstance(rec["expected"], str) else
                             "ADOPT" if adopted else
                             "REWRITE" if msg.get("_db_row_snapshot") != rec["expected"] else "MATCH")
            if hasattr(local, "records"):
                local.records.append((msg, rec))
            else:
                log(rec)
        log({"event": "sweep", "duplicates": sweep(conn)})

    def resolved(conn, session_id, messages, *args, **kwargs):
        pairs = getattr(local, "pairs", None)
        if pairs is not None and not any(id(m) in pairs for m in messages) and len(messages) == len(local.live):
            # Hermes 1.0.x resolves copies of the batch rows (the store's message dicts), in batch order.
            local.pairs = {**pairs, **dict(zip(map(id, messages), local.live))}
        records = safe(before, conn, session_id, messages) if enabled else None
        result = resolve(conn, session_id, messages, *args, **kwargs)
        if records is not None:
            safe(after, conn, session_id, records)
        return result

    def flushed(agent, batch_rows, batch_msgs, messages):
        local.pairs, local.records, local.live = dict(zip(map(id, batch_rows), batch_msgs)), [], list(batch_msgs)
        try:
            result = write(agent, batch_rows, batch_msgs, messages)
            if enabled:
                for msg, rec in local.records:
                    rec["row_id"] = msg.get("_row_id")
                    safe(log, rec)
                safe(flush_sweep, agent)
            if checkpoint:
                safe(checkpoint)
            return result
        finally:
            del local.pairs, local.records, local.live

    def committed(agent, *args, **kwargs):
        result = commit(agent, *args, **kwargs)
        if result.session_commit_succeeded:
            safe(check_commit, agent, result.compressed)
            if checkpoint:
                safe(checkpoint)
        return result

    def check_commit(agent, messages):
        injection = None
        with host_db(agent) as conn:
            sid = agent.session_id
            for msg in messages:
                row = conn.execute("SELECT * FROM messages WHERE session_id=? AND id=?", (sid, msg.get("_row_id"))).fetchone()
                if id(msg) in pinned:
                    emitted.add((sid, msg.get("role"), key(msg)))
                if enabled:
                    log({"event": "commit", "session": sid, "role": msg.get("role"), "uid": key(msg),
                         "row_id": msg.get("_row_id"), "active": row["active"] if row else None,
                         "target_role": row["role"] if row else None, "target_uid": key(dict(row)) if row else None,
                         "expected": msg.get("_db_row_snapshot"), "after": digest(row) if row else None})
            if enabled:
                log({"event": "sweep", "duplicates": sweep(conn)})
            state["commits"] = state.get("commits", 0) + 1
            fault = faults.get("p8_inject")
            if fault and "p8_inject" not in fired and state["commits"] == 2:
                variant = fault["variant"]
                target = conn.execute("SELECT * FROM messages WHERE session_id=? AND active=? AND role='user' "
                                      "ORDER BY id LIMIT 1", (sid, 0 if variant == "archived" else 1)).fetchone()
                live = dict(next(m for m in messages if m.get("role") == "user"))
                if variant == "archived":
                    live = {**dict(target), "_row_id": target["id"], "_db_row_snapshot": digest(target), "content": "p8 control"}
                live.pop("_db_persisted", None)
                row = persistence._db_flush_row(agent, live, False)
                if variant == "other-active":
                    target = conn.execute("SELECT * FROM messages WHERE session_id=? AND active=1 AND role='user' "
                                          "AND message_uid != ? LIMIT 1", (sid, live.get("message_uid"))).fetchone()
                    row.pop("_row_id", None)
                    row.update(message_uid=target["message_uid"], _db_row_snapshot=digest(target))
                if variant == "random-snapshot":
                    row["_db_row_snapshot"] = "0" * 32
                injection = row, live, variant
        if injection:
            row, live, variant = injection
            flushed(agent, [row], [live], messages)
            fire("p8_inject", cur["turn"], variant=variant)
        state["emitted"] = sorted(emitted, key=str)

    if enabled:
        repair.resolve_and_repair_transcript_batch = resolved
        persistence._db_flush_write = flushed
    compression._commit_compaction = committed
    return state, pin, lambda: safe(end_sweep) or state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--phase", required=True)
    ap.add_argument("--start-turn", type=int, default=1)
    ap.add_argument("--cell-dir", required=True)
    a = ap.parse_args()
    if (why := refusal(a.cell_dir)) is not None:
        print(json.dumps({"exit": "refused", "reason": why}), flush=True)
        sys.exit(3)
    cell = json.loads(Path(a.cell).read_text())
    cell_dir, phase, first = Path(a.cell_dir), a.phase, a.start_turn
    switched = cell_dir / "faults-fired.jsonl"  # native-on-off: the older ref is the plugin until the switch
    if cell.get("from_plugin") and not (switched.exists() and "plugin_switch" in switched.read_text()):
        cell = {**cell, "plugin": cell["from_plugin"]}
    out = {"phase": phase, "start_turn": first, "citations": {k: cite(k) for k in ANCHORS}}
    tfile = open(cell_dir / "transcript.jsonl", "a", encoding="utf-8")
    buf = io.StringIO()
    counters = {"compacted_turns": [], "lcm_tool_calls": 0, "orphan_drops": 0, "native_max": 0, "failed": []}

    lock = threading.Lock()

    def event(**ev):
        with lock:
            tfile.write(json.dumps({"phase": phase, **ev}) + "\n")
            tfile.flush()
            os.fsync(tfile.fileno())
    cited_modules = []

    p8_finish = {"supported": False}.copy

    def finish(exit_kind, **extra):
        out["p8"] = p8_finish()
        if "host_src" in cell:  # import provenance: fail closed on any host module run from outside the host tree
            out["provenance"] = provenance(cell, cited_modules)
            if out["provenance"]["violations"] and exit_kind not in ("unsupported", "refused"):
                exit_kind, extra = "error", {"reason": "import provenance: " + "; ".join(out["provenance"]["violations"][:3])}
        log = buf.getvalue()
        out.update(exit=exit_kind, **extra, counters=counters, **phase_log_fields(log), session_count=session_count())
        (cell_dir / f"phase-{phase}.json").write_text(json.dumps(out, indent=1, default=str))
        (cell_dir / f"probe-{phase}.hermes.log").write_text("\n".join(
            line for line in log.splitlines() if "LCM" in line or "WARNING" in line or "ERROR" in line
            or "compress" in line.lower() or "orphan" in line)[-2_000_000:])
        print(json.dumps({"exit": exit_kind, **extra}), flush=True)
        tfile.close()
        if exit_kind in ("crash", "clean_exit", "tip_switch", "plugin_switch"):  # between turns, as _CRASH_PROBE
            os._exit(0)  # the host process dies here: no atexit, no flush, no engine shutdown

    faults = {f["kind"]: f for f in cell.get("faults", [])}
    fired_path = cell_dir / "faults-fired.jsonl"
    fired = {json.loads(x)["kind"] for x in fired_path.read_text().splitlines()} if fired_path.exists() else set()

    def fire(kind, turn, **extra):
        with open(fired_path, "a") as fh:
            fh.write(json.dumps({"kind": kind, "phase": phase, "turn": turn}) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        fired.add(kind)
        out["fired"] = out.get("fired", []) + [kind]
        event(turn=turn, event="crash" if kind.startswith("crash") else kind, fault=kind, session_prefix=cur.get("prefix", "T"),
              host_commits=buf.getvalue().count(COMMITTED) - cur["commits0"], **extra)

    needed = {"acp": ["acp_persist", "acp_strip"] + (["acp_restore"] if phase != "A" else []),
              "gateway": ["gateway_transcript", "gateway_user_text", "gateway_run", "gateway_key_start",
                          "gateway_key_rotation"]}[cell["transport"]]
    needed += [k for f in faults for k in FAULT_CITES.get(f, [])]
    needed += ["orphan_drop"] if cell.get("tool_plan") else []
    needed += ["commit_telemetry", "summary_aborted"] if cell.get("native_recovery") else []
    needed += ["acp_compress"] if cell.get("final_compaction_check", True) else []
    needed += ["cron_agent", "cron_close"] if cell.get("cron_every") else []
    needed += ["tool_dispatch", "engine_tool_dispatch"] if cell.get("tool_plan") else []
    cited_modules += sorted({citation_module(out["citations"][k] or ANCHORS[k][0]) for k in needed})
    if "crash_after_host_reply_before_store" in faults:
        finish("unsupported", reason="acp-process only: the held-reply crash needs a real host process")
        return
    if cell.get("drain"):
        finish("unsupported", reason="drain cells need the R2 observer's per-compaction counters (acp-process only)")
        return
    if missing := [k for k in needed if not out["citations"][k]]:
        finish("unsupported", reason=f"host shape not citable at this sha: {missing}")
        return

    guard_sockets(local_ok=False)
    handler = logging.StreamHandler(buf)
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
    logging.getLogger().addHandler(handler)
    logging.getLogger().setLevel(logging.INFO)
    os.environ.setdefault("OPENROUTER_API_KEY", "test-key")
    from hermes_cli import plugins as P
    P.discover_plugins(force=True)
    from hermes_state import SessionDB
    from run_agent import AIAgent
    import agent.context_compressor as host_cc
    import model_tools
    if (early := provenance(cell, cited_modules)["violations"]) if "host_src" in cell else None:
        finish("error", reason="import provenance: " + "; ".join(early[:3]))
        return
    try:  # the host's own failed-turn boundary copy: the only assistant row the host may write on its own
        from agent.turn_failure_copy import FAILED_TURN_NOTICE, PARTIAL_FAILED_TURN_NOTICE
        notices = [FAILED_TURN_NOTICE, PARTIAL_FAILED_TURN_NOTICE] if out["citations"]["failed_turn_notice"] else []
    except ImportError:
        notices = []
    out["failed_turn_notices"] = notices
    home = Path(os.environ["HERMES_HOME"])
    files = cell_dir / "files"
    write_tool_files(files, cell)

    def aux_llm(**kwargs):
        text = "## Goal\nstub\n## Progress\nstub" if kwargs.get("task") == "compression" else "Title"
        msg = SimpleNamespace(content=text, tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], model="aux", usage=None)
    import agent.title_generator as host_tg
    host_tg.call_llm = aux_llm
    host_cc.call_llm = aux_llm
    n_summ = {"c": 0}

    def summarise(*args, **kw):  # tag-preserving; "U05" never collides with a "[T05]" user tag
        n_summ["c"] += 1
        text = kw.get("text") if "text" in kw else (args[0] if args else "")
        tags = sorted(set(re.findall(r"\[([A-Z]\d{2,3})\] user", text or "")))
        return (f"Stub summary #{n_summ['c']} covers " + " ".join("U" + x for x in tags)
                + ".\nExpand for details about: stub" + FILLER * cell.get("summary_repeat", 0)), 1

    window = int(cell["window"])
    cur = {"turn": 0, "prefix": "T", "step": 0, "native": 0, "sess": "S0", "ended": None, "final": False, "commits0": 0,
           "issued": set(), "seen": set()}

    # The gateway builds its agent with the chat's stable session key, which becomes the engine's conversation_id.
    gw_key = f"rel:{re.sub(r'[^A-Za-z0-9_.-]+', '__', cell['id'])}:chat1" if cell["transport"] == "gateway" else None
    if gw_key and "gateway_session_key" not in inspect.signature(AIAgent.__init__).parameters:
        finish("unsupported", reason="AIAgent takes no gateway_session_key at this host sha")
        return
    out["gateway_session_key"] = gw_key

    def build(session_id, platform, key=None):
        with patch("agent.process_bootstrap.OpenAI"):
            ag = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", model="test/model",
                         quiet_mode=True, session_db=SessionDB(db_path=home / "state.db"), session_id=session_id,
                         skip_context_files=True, skip_memory=True, platform=platform,
                         enabled_toolsets=cell.get("toolsets", ["todo", "context_engine", "file"]),
                         **({"gateway_session_key": key} if key else {}))
        ag.client, ag.tool_delay, ag.save_trajectories = MagicMock(), 0, False
        ag.compression_in_place = bool(cell["in_place"])
        ag._compression_feasibility_checked = True
        before = getattr(ag.context_compressor, "context_length", None)
        ag.context_compressor.update_model("test/model", window, base_url="https://openrouter.ai/api/v1",
                                           api_key="k", provider="openrouter")
        out["context_length"] = {"host_resolved": before, "set_via_update_model": window}
        return ag

    read_history, compression_tip = host_transcript(home)
    sid = "S0"
    if phase != "A" and cell["transport"] == "gateway":  # a restarted gateway binds the durable tip
        sid = compression_tip("S0")
    agent = build(sid, "acp", gw_key)
    out["platform"] = "acp"
    engine = agent.context_compressor
    out["engine"] = getattr(engine, "name", None)
    if out["engine"] != cell["plugin"]["engine"]:
        finish("error", reason=f"engine {out['engine']!r} is not the plugin under test")
        return
    for name, module in list(sys.modules.items()):
        if name.startswith("hermes_plugins.") and hasattr(module, "summarize_with_escalation"):
            module.summarize_with_escalation = summarise
    lcm_db = home / "lcm.db"

    def depth0():
        try:
            con = sqlite3.connect(f"file:{lcm_db}?mode=ro", uri=True)
            try:
                return con.execute("SELECT COUNT(*) FROM summary_nodes WHERE depth = 0 AND source_type = 'messages'"
                                   " AND session_id NOT LIKE 'cron\\_job\\_%' ESCAPE '\\'").fetchone()[0]  # the chat lineage
            finally:
                con.close()
        except sqlite3.Error:
            return None

    etype = type(engine)
    trace_final_tail(etype, lambda: cur["final"])
    trace_occurrences(etype, event, lambda: {"turn": cur["turn"], "session_prefix": cur["prefix"]})
    orig_compress, orig_tool = etype.compress, etype.handle_tool_call
    orig_start, orig_end = etype.on_session_start, getattr(etype, "on_session_end", None)

    if "F4" in cell.get("bars", []):
        orig_gate = etype.should_compress

        def traced_gate(self, prompt_tokens=None):
            result = orig_gate(self, prompt_tokens)
            event(turn=cur["turn"], event="compression_gate", session_prefix=cur.get("prefix", "T"),
                  final=cur["final"], tool_round=cur["step"],
                  tokens=prompt_tokens if prompt_tokens is not None else self.last_prompt_tokens,
                  threshold_tokens=self.threshold_tokens, triggered=result)
            return result
        etype.should_compress = traced_gate

    recovery_turns = []
    fr = faults.get("forced_recovery")
    recovery_module = sys.modules[cell["plugin"]["module"] + ".engine"]
    recovery_texts = {k: getattr(recovery_module, n, "") for k, n in (
        ("placeholder", "_OVERFLOW_RECOVERY_PLACEHOLDER"), ("note", "_OVERFLOW_RECOVERY_OVERCAP_NOTE"))}

    def traced_compress(self, messages, *args, **kwargs):
        message_count = len(messages)
        injecting = fr and cur["turn"] == fr["turn"] and cur["step"] > 0
        if injecting:
            if fr["kind"] not in fired:
                fire(fr["kind"], cur["turn"])
            # Bound the actual assembly budget despite provider overhead; keep the real system anchor.
            cap = recovery_module.count_messages_tokens(messages[:self._leading_anchor_count(messages)]) + 120
            with patch.object(etype, "_summary_route_stop_applies", return_value=True), \
                    patch.object(etype, "_overflow_recovery_assembly_cap", return_value=cap):
                result = orig_compress(self, messages, *args, **kwargs)
        else:
            result = orig_compress(self, messages, *args, **kwargs)
        status = getattr(self, "last_compression_status", getattr(self, "_last_compression_status", None))
        recovery = {}
        if status == "overflow_recovery":
            paths = [k for k, text in recovery_texts.items() if text and any(
                text.split("{", 1)[0] in str(m.get("content") or "") for m in result)]
            recovery = {"recovery_marker": bool(paths), "recovery_paths": paths,
                        "prior_compaction": any(t < cur["turn"] for t in counters["compacted_turns"])}
            if paths:
                recovery_turns.append(cur["turn"])
        self._probe_calls, self._probe_status = getattr(self, "_probe_calls", 0) + 1, status  # per-call evidence
        if status in ("compacted", "host_native"):  # a committed pass: LCM's own or the host-native summary
            counters["compacted_turns"].append(cur["turn"])
        event(turn=cur["turn"], event="compaction", session=getattr(self, "_session_id", None), final=cur["final"],
              session_prefix=cur.get("prefix", "T"),
              compression_status=status, noop_reason=getattr(self, "last_compression_noop_reason", getattr(self, "_last_compression_noop_reason", None)),
              depth0_nodes=depth0() if status == "compacted" else None,
              rejection=rejection(self), native_attempts=cur["native"], **recovery,
              **({"input_tokens": recovery_module.count_messages_tokens(messages),
                  "message_count": message_count,
                  "output_tokens": recovery_module.count_messages_tokens(result),
                  "threshold_tokens": self.threshold_tokens, "config_threshold": self._config.context_threshold}
                 if set(cell.get("bars", [])) & {"C1", "F4"} else {}))
        p8_pin(result)
        return result
    etype.compress = traced_compress

    _p8, p8_pin, p8_finish = install_p8(cell_dir, phase, faults, fired, fire, cur)

    depth = threading.local()

    def dispatched(run, name, args, call_id, via):
        """Record one real host tool execution (outermost hook only) and whether its result is a success."""
        depth.n = getattr(depth, "n", 0) + 1
        try:
            result = run()
        except BaseException as exc:
            if depth.n == 1:
                event(turn=cur["turn"], event="tool_dispatch", tag=f"{cur.get('prefix', 'T')}{cur['turn']:02d}", id=call_id,
                      name=name, args=args, via=via, ok=False, detail=f"raised {exc!r}"[:200], chars=0)
            raise
        finally:
            depth.n -= 1
        if depth.n == 0:
            ok, detail, chars = check_result(name, args, result)
            sha = hashlib.sha256((result if isinstance(result, str) else json.dumps(result, default=str)).encode()).hexdigest()
            event(turn=cur["turn"], event="tool_dispatch", tag=f"{cur.get('prefix', 'T')}{cur['turn']:02d}", id=call_id,
                  name=name, args=args, via=via, ok=ok, detail=detail, chars=chars, result_sha256=sha,
                  **({"recovery_result_sha256": sha} if fr and cur["turn"] == fr["turn"] else {}))
        return result

    def traced_tool(self, name, args, **kwargs):
        counters["lcm_tool_calls"] += 1
        f = faults.get("crash_mid_tool_call")
        if f and "crash_mid_tool_call" not in fired and cur["turn"] == f["turn"]:
            fire("crash_mid_tool_call", cur["turn"], tool=name)
            finish("crash", next_turn=cur["turn"] + 1, turn=cur["turn"])
        return dispatched(lambda: orig_tool(self, name, args, **kwargs), name, args, None, out["citations"]["engine_tool_dispatch"])
    etype.handle_tool_call = traced_tool
    call_module = sys.modules[model_tools.handle_function_call.__module__]  # where the agent looks it up
    orig_hfc = call_module.handle_function_call

    def traced_hfc(*a, **kw):
        name, args = (a[0] if a else kw.get("function_name")), (a[1] if len(a) > 1 else kw.get("function_args"))
        return dispatched(lambda: orig_hfc(*a, **kw), name, args, kw.get("tool_call_id"), out["citations"]["tool_dispatch"])
    call_module.handle_function_call = traced_hfc

    def traced_start(self, session_id, *args, **kwargs):
        rotation = kwargs.get("boundary_reason") == "compression"
        if rotation and cur["ended"] and "crash_between_session_end_and_start" in faults \
                and "crash_between_session_end_and_start" not in fired:
            fire("crash_between_session_end_and_start", cur["turn"], old=cur["ended"], new=session_id)
            finish("crash", next_turn=cur["turn"] + 1, turn=cur["turn"])
        cur["ended"] = None
        result = orig_start(self, session_id, *args, **kwargs)
        if rotation and "crash_after_rotation_before_child_row" in faults and \
                "crash_after_rotation_before_child_row" not in fired:
            fire("crash_after_rotation_before_child_row", cur["turn"], new=session_id)
            finish("crash", next_turn=cur["turn"] + 1, turn=cur["turn"])
        return result
    etype.on_session_start = traced_start
    if orig_end is not None:
        def traced_end(self, session_id, *args, **kwargs):
            cur["ended"] = session_id
            return orig_end(self, session_id, *args, **kwargs)
        etype.on_session_end = traced_end

    native_cls = getattr(host_cc, "ContextCompressor", None)
    if native_cls is not None and native_cls is not etype:
        orig_native = native_cls.compress

        def counted_native(self, *args, **kwargs):
            cur["native"] += 1
            return orig_native(self, *args, **kwargs)
        native_cls.compress = counted_native
    helpers = repair_helpers(out["citations"])
    out["merge_occurrence_hook"] = trace_user_merges(
        helpers, event, lambda: {"turn": cur["turn"], "session_prefix": cur["prefix"], "session": cur.get("session")})
    try:  # the host's dangling-tail notices (tool_seen host_wire_notice); absent at a host sha: nothing is licensed
        from agent import replay_cleanup
        wire_notices = tuple(getattr(replay_cleanup, "_DANGLING_NOTICES", ()))
    except ImportError:
        wire_notices = ()
    passes = getattr(helpers, "_SEQUENCE_REPAIR_PASSES", None)
    drop = getattr(helpers, "_drop_stray_tool_results", None)
    if passes and drop in passes:
        def counted_drop(messages):
            kept, n = drop(messages)
            counters["orphan_drops"] += n
            return kept, n
        helpers._SEQUENCE_REPAIR_PASSES = tuple(counted_drop if p is drop else p for p in passes)
    else:
        out["orphan_hook"] = "unavailable at this host sha; B6 orphan count falls back to the log"

    pf = faults.get("publication_failure")
    if pf:
        mod = sys.modules.get(cell["plugin"]["module"] + ".lifecycle_state")
        lifecycle = getattr(engine, "_lifecycle", None)
        err = getattr(mod, "LifecyclePublicationConflictError", None)
        if lifecycle is None or err is None:
            finish("unsupported", reason="plugin tree has no lifecycle publication stage to inject into")
            return
        orig_stage, stages = lifecycle.stage_compaction_publication, {"n": 0}

        def inject(conn, conversation_id, session_id, *args, **kwargs):
            stages["n"] += 1
            # rotation_child: only the first child publication (#541's bar), unless the cell asks for every one
            child = pf["where"] == "rotation_child" and session_id != "S0" and (pf.get("persistent") or pf["kind"] not in fired)
            if child or pf["where"] == f"pass_{stages['n']}":
                if pf["kind"] not in fired:
                    fire(pf["kind"], cur["turn"], where=pf["where"])
                raise err(f"injected publication failure ({pf['where']})")
            return orig_stage(conn, conversation_id, session_id, *args, **kwargs)
        lifecycle.stage_compaction_publication = inject

    if fr and not hasattr(etype, "_summary_route_stop_applies"):
        finish("unsupported", reason="plugin has no _summary_route_stop_applies recovery injection seam")
        return

    asst = cell["assistant"]
    plan = {}
    for group in cell.get("tool_plan", []):  # "restart": the first turn of every phase after A (the merge turn)
        for t in ([first] if phase != "A" else []) if group["turns"] == "restart" else group["turns"]:
            plan.setdefault(t, []).append(group["calls"])

    def response(content, prompt_tokens, calls=None, t=0, key=""):
        ids = [f"call_{key}_{k}" for k in range(len(calls or []))]
        cur["issued"] |= set(ids)
        tcs = [SimpleNamespace(id=ids[k], type="function", function=SimpleNamespace(
            name=c["name"], arguments=json.dumps(c.get("args", {})).replace("{files}", str(files))))
            for k, c in enumerate(calls or [])] or None
        for k, tc in enumerate(tcs or []):  # the planned call, independent of what the host does with it
            event(turn=t, event="tool_issue", tag=key.rsplit("_", 1)[0], id=tc.id, name=tc.function.name,
                  args=json.loads(tc.function.arguments), expect=(calls[k].get("expect") or {}))
        msg = SimpleNamespace(content="" if tcs else content, tool_calls=tcs)
        r = SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls" if tcs else "stop")],
                            model="test/model")
        r.usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=20, total_tokens=prompt_tokens + 20)
        return r

    def reply_text(prefix, t):
        if asst.get("mode") == "repeat-identical" and t in asst.get("repeat_turns", []):
            return "noted, the same as before."
        return f"reply to {prefix}{t:02d}: noted item {t}."

    def scripted(ag, prefix, t, est, cancel=False):
        def provider(*_a, **kw):
            crash = faults.get("crash_after_compaction_before_reply", {})
            crash_turns = ([n + crash.get("offset", 0) for n in recovery_turns]
                           if crash.get("after_status") == "overflow_recovery" else counters["compacted_turns"])
            if phase == "A" and prefix == "T" and "crash_after_compaction_before_reply" in faults and \
                    "crash_after_compaction_before_reply" not in fired and t in crash_turns:
                fire("crash_after_compaction_before_reply", t)
                finish("crash", next_turn=t + 1, turn=t)
            step, cur["step"] = cur["step"], cur["step"] + 1
            for m in kw.get("messages") or []:  # a tool result as the model receives it (post host transform)
                cid = m.get("tool_call_id") if m.get("role") == "tool" else None
                if cid in cur["issued"] and cid not in cur["seen"]:
                    cur["seen"].add(cid)
                    body = m.get("content") if isinstance(m.get("content"), str) else json.dumps(m.get("content"))
                    evidence = {"projection": body} if "[LCM survival fit: this " in body else {}
                    event(turn=t, event="tool_seen", id=cid, sha=hashlib.sha256(body.encode()).hexdigest(), chars=len(body),
                          **evidence, **({"host_wire_notice": True} if body in wire_notices else {}))  # tool_calls.bind
            if set(cell.get("bars", [])) & {"C1", "F4"}:
                # Opt-in R1 continuity: only synthetic tags and a literal-presence boolean escape.
                current = user_text(cell, prefix, t).strip()
                messages = kw.get("messages") or []
                event(turn=t, event="provider_request", session_prefix=prefix, final=cur["final"],
                      continuity={"F4": any(f"[{prefix}{t:02d}]" in str(m.get("content") or "") for m in messages),
                                  "current_request_present": request_contains(messages, current)})
            sent = sum(len(str(m.get("content") or "")) for m in kw.get("messages") or []) // 4 + 800
            usage = int((sent if asst.get("real_usage") else est) * float(asst.get("usage_scale", 1.0)))
            if cancel and step == 0:  # the ACP cancel lands while the provider call is in flight
                from agent.interrupt_compat import request_hard_interrupt
                request_hard_interrupt(ag)
                event(turn=t, event="cancel")
                time.sleep(float(cell.get("cancel_wait", 2.0)))
            groups = plan.get(t, []) if prefix == "T" else []
            if step < len(groups):
                if fr and t == fr["turn"]:
                    engine._config.max_assembly_tokens = fr["cap"]  # after preflight, before the tool-result pass
                for c in groups[step]:
                    event(turn=t, event="tool_call", name=c["name"], session_prefix=prefix)
                return response("", usage, groups[step], t, f"{prefix}{t:02d}_{step}")
            # the scripted reply the provider RETURNED for this attempt (tagged at call time: a cancelled call may
            # return after the host moved on), independent of what the host keeps
            event(turn=t, event="emit", tag=f"{prefix}{t:02d}", text=reply_text(prefix, t))
            return response(reply_text(prefix, t), usage)
        ag.client.chat.completions.create.side_effect = provider

    def held_after(result, text, prefix, t):
        """The user row the host holds for this turn (after its persist override / merge) and what follows it."""
        msgs = result.get("messages") if isinstance(result.get("messages"), list) else []
        tag = f"[{prefix}{int(cell['user_text'].get('identical_turns', {}).get(str(t), t)):02d}]"
        idx = [i for i, m in enumerate(msgs) if m.get("role") == "user" and isinstance(m.get("content"), str)
               and (text != "continue" and tag in m["content"])]
        if text == "continue":  # position-bound: only the turn's own row, the LAST user row, and only if it is it
            users = [i for i, m in enumerate(msgs) if m.get("role") == "user" and isinstance(m.get("content"), str)]
            idx = users[-1:] if users and msgs[users[-1]]["content"].strip().endswith("continue") else []
        tags = {}
        for m in msgs:
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                for x in set(re.findall(r"\[([A-Z]\d{2,3})\] user turn", m["content"])):
                    tags[x] = tags.get(x, 0) + 1
        if not idx:
            return None, False, [], tags, []
        after = msgs[idx[-1] + 1:]
        reply = reply_text(prefix, t)
        # Only the host's own cited failed-turn boundary copy (agent/turn_failure_copy.py) may appear unscripted.
        own = [m["content"] for m in after if m.get("role") == "assistant" and isinstance(m.get("content"), str)
               and m["content"].strip() in notices]
        return (msgs[idx[-1]]["content"], any(m.get("role") == "assistant" and m.get("content") == reply for m in after),
                [m for m in after if m.get("role") == "tool"], tags, own)

    def run_turn(ag, prefix, t, history, kind="normal", persist_strip=None, task_id="S0"):
        text = user_text(cell, prefix, t)
        if kind == "retry":  # acp_adapter/server.py: plain text after a cancel re-attaches the cancelled prompt
            from acp_adapter.server import _attach_interrupted_prompt
            text = _attach_interrupted_prompt(text.strip(), text.strip())
        persist = text.strip() if (persist_strip if persist_strip is not None else cell["transport"] == "acp") else text
        est = sum(len(str(m.get("content") or "")) for m in history) // 4 + len(text) // 4 + 800
        cur.update(turn=t, prefix=prefix, session=ag.session_id, step=0, native=0,
                   commits0=buf.getvalue().count(COMMITTED), issued=set(), seen=set())
        event(turn=t, event="user_sent" if kind != "retry" else "retry", tag=f"{prefix}{t:02d}", role="user",
              session_prefix=prefix, content=text, persist=persist if persist != text else None,
              content_sha256=hashlib.sha256(text.encode()).hexdigest())
        scripted(ag, prefix, t, est, cancel=kind == "cancel")
        cap = engine._config.max_assembly_tokens if fr else None
        try:
            result = ag.run_conversation(user_message=text, conversation_history=history, task_id=task_id,
                                         persist_user_message=persist)
        finally:
            if fr:
                engine._config.max_assembly_tokens = cap
        held, reply_held, tools, user_tags, host_replies = held_after(result, text, prefix, t)
        failed = bool(result.get("failed")) or not result.get("completed", True)
        if failed and kind != "cancel":
            counters["failed"].append(f"{prefix}{t:02d}")
        counters["native_max"] = max(counters["native_max"], cur["native"])
        for m in tools:
            event(turn=t, event="tool_result", role="tool", size=len(str(m.get("content") or "")))
        event(turn=t, event="turn_end", tag=f"{prefix}{t:02d}", session_prefix=prefix, kind=kind,
              **({"held_same": True} if held == persist else {"held": held}),
              reply=reply_text(prefix, t) if reply_held else None, failed=failed, native_attempts=cur["native"],
              interrupted=bool(result.get("interrupted")), session=ag.session_id, user_tags=user_tags, host_notices=host_replies,
              tools_planned=len(cur["issued"]), tools_answered=len(cur["seen"]),
              host_commits=buf.getvalue().count(COMMITTED) - cur["commits0"])
        return result

    def cron_run(k):  # cron/scheduler.py: a fresh platform="cron" agent per fire, no history, closed after
        cron_sid = f"cron_job_{k:02d}"
        ag = build(cron_sid, "cron")
        box = {}

        def work():
            try:
                box["r"] = run_turn(ag, "K", k, [], persist_strip=False, task_id=cron_sid)
            except Exception as exc:  # recorded, never raised past the probe
                box["e"] = repr(exc)
        th = threading.Thread(target=work, name=f"cron-{k}")
        th.start()
        th.join()
        with_db = getattr(ag, "_session_db", None)
        if with_db is not None and hasattr(with_db, "end_session"):
            with_db.end_session(cron_sid, "cron_complete")
        ag.close()
        if "e" in box:
            counters["failed"].append(f"K{k:02d}")

    history = []
    if phase != "A":  # ACP _restore reads the stable ACP id; a gateway reads the durable tip (load_transcript)
        history = read_history(sid)
    cancel = faults.get("cancel_then_retry")
    backlog_log = out.setdefault("final_backlog", [])

    def low_backlog(last_turn):
        return backlog_low(cell_dir, last_turn, backlog_log)
    for t in extend_turns(cell, first, low_backlog):
        f = faults.get("plugin_switch")  # native-on-off: exit between turns; run_matrix swaps in the candidate
        if f and t == f["turn"] and t != first and "plugin_switch" not in fired:
            fire("plugin_switch", t)
            finish("plugin_switch", next_turn=t)
        f = faults.get("clean_exit_before_turn")
        if f and phase != "A" and t == f.get("turn", first + f.get("after_restart", 0)) and t != first \
                and "clean_exit_before_turn" not in fired:
            fire("clean_exit_before_turn", t)
            finish("clean_exit", next_turn=t)
        if cell["transport"] == "gateway" and not (phase == "A" and t == first):  # load_transcript, every turn
            tip = compression_tip(agent.session_id)
            if tip != agent.session_id:  # a real gateway serves the next message from the tip
                finish("tip_switch", next_turn=t, tip=tip)
            history = read_history(tip)
        if cancel and t == cancel["turn"] and "cancel_then_retry" not in fired:
            result = run_turn(agent, "T", t, history, kind="cancel")
            history = result["messages"] if isinstance(result.get("messages"), list) else history
            if result.get("interrupted"):  # the fault counts only once the host really interrupted the turn
                fire("cancel_then_retry", t)
                result = run_turn(agent, "T", t, history, kind="retry")
        else:
            result = run_turn(agent, "T", t, history)
        if isinstance(result.get("messages"), list):
            history = result["messages"]
        if cell["transport"] == "gateway" and agent.session_id != sid:  # spec: restart the gateway at the tip, never
            finish("tip_switch", next_turn=t + 1, tip=agent.session_id)  # switch the resident engine in process
        if cell.get("cron_every") and t % int(cell["cron_every"]) == 0:
            cron_run(t // int(cell["cron_every"]))
    if cell.get("final_compaction_check", True):
        cur["final"] = True  # its compaction events are B4 evidence, not B5 passes
        out["final_check"] = {**final_check(agent, history, buf), "backlog_checks": backlog_log}
    if fr and phase == "A" and not recovery_turns:
        finish("unsupported", reason="no marked overflow_recovery after the planned tool result; "
               f"injection fired={fr['kind'] in fired}, prior compactions={counters['compacted_turns']}")
        return
    finish("done", next_turn=None)


LOCAL_HOSTS = ("::1", "localhost")


def is_loopback(host) -> bool:
    """Only the exact names in LOCAL_HOSTS, or an IP literal that is loopback: ``127.attacker.example`` is a name
    the real resolver would look up, so it is not local."""
    host = host.decode() if isinstance(host, bytes) else host
    if str(host) in LOCAL_HOSTS:
        return True
    try:
        return ipaddress.ip_address(str(host)).is_loopback
    except ValueError:
        return False


def guard_sockets(local_ok, on_refuse=None):
    """Refuse outbound traffic at every Python socket entry: connect, connect_ex, sendto, sendmsg (UDP and
    literal addresses included), create_connection and name resolution. ``local_ok`` lets loopback through (the
    R2 host observer); R1's in-process probe needs no network at all. ``on_refuse(what, host, port)`` records."""
    def local(host):
        return local_ok and (host is None or is_loopback(host))

    def refuse(what, host, port):
        if on_refuse:
            on_refuse(what, str(host), port)
        raise OSError(f"network blocked by probe: {what} {host}:{port}")

    def blocked(sock, name, address):
        if not local_ok and name in ("connect", "connect_ex"):  # R1: no socket connects at all, any family
            return True
        inet = sock.family in (socket.AF_INET, socket.AF_INET6) and isinstance(address, tuple)
        return inet and not local(address[0])

    def wrap(name, pos):
        orig = getattr(socket.socket, name)

        def guarded(self, *args):
            address = args[pos] if len(args) > max(pos, 0) or (pos < 0 and args) else None
            if (address is not None or name in ("connect", "connect_ex")) and blocked(self, name, address):
                host, port = address[:2] if isinstance(address, tuple) else (address, None)
                refuse(name, host, port)
            return orig(self, *args)
        setattr(socket.socket, name, guarded)
    for name, pos in (("connect", 0), ("connect_ex", 0), ("sendto", -1), ("sendmsg", 3)):
        wrap(name, pos)
    orig_gai, orig_cc = socket.getaddrinfo, socket.create_connection

    def getaddrinfo(host, port, *a, **k):
        if not local(host):
            try:
                refuse("getaddrinfo", host, port)
            except OSError as exc:
                raise socket.gaierror(socket.EAI_NONAME, str(exc)) from None
        return orig_gai(host, port, *a, **k)

    def create_connection(address, *a, **k):
        if not local(address[0]):
            refuse("create_connection", address[0], address[1])
        return orig_cc(address, *a, **k)
    socket.getaddrinfo, socket.create_connection = getaddrinfo, create_connection


MIN_BACKLOG_TURNS, MAX_EXTRA_TURNS = 3, 3


def backlog_low(cell_dir, last_turn, log):
    """True when an automatic pass committed within the last MIN_BACKLOG_TURNS turns, so the final forced
    compaction would find no raw backlog outside the fresh tail (LCM ingests lazily, so lcm.db cannot show the
    backlog before that compaction). Read from the cell's own ``compaction`` events; every check is recorded."""
    path = Path(cell_dir) / "transcript.jsonl"
    events = [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
    passes = [e["turn"] for e in events if e.get("event") == "compaction" and not e.get("final")
              and e.get("compression_status") in ("compacted", "host_native")]
    since = last_turn - max(passes) if passes else None
    log.append({"after_turn": last_turn, "last_pass_turn": max(passes) if passes else None, "turns_since_pass": since})
    return since is not None and since < MIN_BACKLOG_TURNS


def extend_turns(cell, first, low):
    """The cell's turns from ``first``, then up to MAX_EXTRA_TURNS extra scripted turns (tagged and scored like any
    turn) while ``low()`` says the final forced compaction has no backlog. Shared by R1 and R2."""
    turns = int(cell["turns"])
    yield from range(first, turns + 1)
    if not cell.get("final_compaction_check", True):
        return
    for t in range(max(first, turns + 1), turns + MAX_EXTRA_TURNS + 1):
        if not low(t - 1):
            return
        yield t


def session_count():
    try:
        con = sqlite3.connect(f"file:{Path(os.environ['HERMES_HOME']) / 'state.db'}?mode=ro", uri=True)
        try:
            return con.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
        finally:
            con.close()
    except sqlite3.Error:
        return None


def rejection(engine):
    """LCM's native-recovery rejection reason for the call that just ended (it doubles as the noop reason)."""
    reason = getattr(engine, "_last_native_recovery_rejection", None)
    return reason if reason and reason == getattr(engine, "last_compression_noop_reason", getattr(engine, "_last_compression_noop_reason", None)) else None


def final_check(agent, history, buf):
    """Force a compaction through the host's own ACP ``/compress`` entry point (acp_adapter/commands.py
    ``_cmd_compress``: ``compress_now`` where the host has it, else ``_compress_context(force=True)``). A first
    attempt that only consumed LCM's one-shot preflight cleanup handoff (``sanitized``) is followed by one more
    invocation of the same entry point on the installed history, as a user re-running /compress would."""
    engine, attempts = agent.context_compressor, []
    system = getattr(agent, "_cached_system_prompt", "") or ""
    try:  # select the API once, BEFORE invoking it; an exception from the selected path fails the check
        from agent.conversation_compression_manual import compress_now, parse_compress_args
        from agent.conversation_compression import finalize_context_engine_compression_notification
        entry = "compress_now"
    except ImportError as exc:  # older hosts (no manual-compression module): _cmd_compress calls _compress_context
        if not (isinstance(exc, ModuleNotFoundError) and exc.name == "agent.conversation_compression_manual"):
            return {"entry": "compress_now", "exception": repr(exc)[:500], "engine_calls": 0, "engine_status": None,
                    "attempts": [], "conflicts": 0, "published": False, "outcome": "failed"}
        from acp_adapter.commands import _estimate_tokens
        entry = "_compress_context(force=True)"
    for _ in range(2):
        before, rec = buf.getvalue().count("publication_invariant_conflict"), {}
        engine._probe_tail_observations = []
        calls0 = getattr(engine, "_probe_calls", 0)
        saved = getattr(agent, "_session_db", None)
        try:
            agent._session_db = None  # "Stable ACP session id: suppress _compress_context's SQLite session split."
            rec["entry"] = entry
            if entry == "compress_now":
                res = compress_now(agent, history, parse_compress_args(""), system_message=system, task_id="S0")
                rec["host_status"] = res.status
                if res.status == "compressed":
                    finalize_context_engine_compression_notification(agent, committed=True)
                    history = list(res.after_messages)
            else:
                approx = _estimate_tokens(history, agent, system, getattr(agent, "tools", None) or None)
                history, _ = agent._compress_context(list(history), system, approx_tokens=approx, task_id="S0", force=True)
                rec["host_status"] = "compressed"
        except Exception as exc:
            rec["exception"] = repr(exc)[:500]
        finally:
            agent._session_db = saved
        rec["engine_calls"] = getattr(engine, "_probe_calls", 0) - calls0  # a compress() inside THIS invocation
        rec["engine_status"] = getattr(engine, "_probe_status", None) if rec["engine_calls"] else None
        rec["noop_reason"] = getattr(engine, "last_compression_noop_reason", getattr(engine, "_last_compression_noop_reason", None))
        rec["session"] = getattr(engine, "_session_id", None)
        rec["tail_observations"] = engine._probe_tail_observations
        rec["rejection"] = rejection(engine)
        rec["conflicts"] = buf.getvalue().count("publication_invariant_conflict") - before
        attempts.append(rec)
        if rec["engine_status"] != "sanitized" or "exception" in rec:
            break
    last = attempts[-1]
    ok = ("compacted", "host_native") if os.environ.get("LCM_NATIVE_RECOVERY") == "true" else ("compacted",)
    conflicts = sum(a["conflicts"] for a in attempts)
    # Published only on a fresh host "compressed" AND an engine pass from this very invocation that committed.
    published = (last.get("host_status") == "compressed" and last["engine_calls"] > 0 and last["engine_status"] in ok
                 and not conflicts and "exception" not in last)
    failed = bool(conflicts or "exception" in last or last["engine_status"] == "error")
    return {**last, "attempts": attempts, "conflicts": conflicts, "published": published,
            "outcome": "published" if published else "failed" if failed else "inconclusive"}


if __name__ == "__main__":
    main()
