"""Bars B1-B8 over one finished cell: its DB copies (lcm.db, state.db), transcript.jsonl and phase-*.json.

The expected transcript is what the host HELD for each attempt (the probe records the user row the host
kept after its persist override and consecutive-user merge), so the bars compare LCM's store with the
host, never with LCM itself. An attempt with no stored reply whose prompt the next attempt of the same
session folded into a composite row (and no other held row still carries its tag) is superseded by that
composite: that is the host merge (agent/agent_runtime_helpers.py ``_merge_consecutive_users``).

B1/B2 are scored per session lineage: the chat lineage is S0 and its compression children (state.db
``parent_session_id``), each cron fire and each delegated child (scorers/delegated.py) is its own lineage. A row
stored under the wrong lineage is a loss in one and a surplus in the other. A user-row surplus the host's own state.db holds at the same multiplicity is
licensed and reported (``host_parity_licensed``, scorers/host_parity.py). A cell that cannot prove its scenario
ran (tool dispatch, native attempts, tool groups) is UNSUPPORTED, never PASS.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

from bench.instruments.reliability import reply_fault as RF
from . import chronology, continuity, delegated, drain, externalized, host_parity, multiset, projections, summary, tool_calls, tool_groups, host_rewrite

ALL_BARS = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9")


def _candidate_phases(cell: dict, phases: list[dict]) -> list[dict]:
    """A native-on-off cell's (``from_ref``) candidate phases: every phase after the plugin switch."""
    post = phases[next((i + 1 for i, p in enumerate(phases) if p.get("exit") == "plugin_switch"), len(phases)):]
    if not post:
        raise ValueError("native-on-off cell has no candidate phase after plugin_switch (never scored as 0)")
    return post


def counted(cell: dict, phases: list[dict], key: str) -> int:
    """A log count over the cell's phases; a native-on-off cell (``from_ref``) counts EVERY event of the
    candidate's phases, before its first publication too (the D2 bar: 0 conflicts on the migration path);
    the older ref's phase is not the candidate's. See :func:`pre_publication` for the diagnostic split."""
    if not cell.get("from_ref"):
        return sum(p.get("log_counts", {}).get(key, 0) for p in phases)
    return sum(p.get("log_counts", {}).get(key, 0) for p in _candidate_phases(cell, phases))


def pre_publication(cell: dict, phases: list[dict], key: str) -> int | None:
    """Diagnostic (native-on-off): the candidate's ``key`` events before its first publication, from the
    probe's ``log_counts_after_commit``; None when no candidate phase records it."""
    post = _candidate_phases(cell, phases)
    if not any("log_counts_after_commit" in p for p in post):
        return None
    first = next((i for i, p in enumerate(post) if p.get("log_counts_after_commit") is not None), None)
    total = sum(p.get("log_counts", {}).get(key, 0) for p in post)
    if first is None:
        return total
    after = sum((p["log_counts_after_commit"] if i == first else p.get("log_counts", {})).get(key, 0)
                for i, p in enumerate(post) if i >= first)
    return total - after


def load(cell_dir: Path):
    events = [json.loads(x) for x in (cell_dir / "transcript.jsonl").read_text().splitlines() if x.strip()]
    phases = [json.loads(p.read_text()) for p in sorted(cell_dir.glob("phase-*.json"), key=lambda p: (len(p.name), p.name))]
    return events, phases


def attempts(events: list[dict]) -> list[dict]:
    """Attempts with what the host held (user row, notices) and, independently, what the provider emitted and
    which tools the host really ran."""
    out, open_, last = [], {}, None
    for e in events:
        if e["event"] in ("user_sent", "retry"):
            a = {"tag": e["tag"], "prefix": e.get("session_prefix", "T"), "content": e["content"],
                 "persist": e["persist"] if e.get("persist") is not None else e["content"],
                 "held": None, "reply": None, "user_tags": {}, "ended": False, "turn": e.get("turn"), "notices": [],
                 "emitted": [], "tool_issues": [], "tool_dispatch": [], "tool_seen": []}
            out.append(a)
            open_[e["tag"]] = last = a
        elif e["event"] == "emit" and e.get("tag") in open_:
            open_[e["tag"]]["emitted"].append(e["text"])
        elif e["event"] in ("tool_issue", "tool_dispatch") and e.get("tag") in open_:
            open_[e["tag"]][e["event"] if e["event"] == "tool_dispatch" else "tool_issues"].append(e)
        elif e["event"] == "tool_seen" and last is not None and not last["ended"]:
            last["tool_seen"].append(e)
        elif e["event"] == "turn_end" and e["tag"] in open_:
            a = open_.pop(e["tag"])
            a.update(held=a["persist"] if e.get("held_same") else e.get("held"), user_tags=e.get("user_tags") or {},
                     ended=True, end=e, notices=e.get("host_notices") or [])
            a["reply"] = a["emitted"][-1] if tool_calls.completed(a) and a["emitted"] else None
    return out


def lineage(cell_dir: Path, root: str = "S0", db_dir: Path | None = None):
    """store session id -> lineage: "chat" for ``root`` (R1: S0; R2: the ACP session id) and its compression
    descendants, else the root session. A delegated child (#1931) roots its own lineage."""
    host_error = None
    try:
        sessions = delegated.host_sessions(Path(db_dir or cell_dir / "db") / "state.db")
    except sqlite3.Error as exc:
        # Unavailable host evidence: keep the store's session identities (B1 then falls back), and say so in the
        # result (numbers.diagnostic.host_evidence_error) so a gate reader never sees a silent degrade.
        sessions, host_error = {}, f"state.db unreadable ({type(exc).__name__})"
    parents = {sid: parent for sid, (parent, _source) in sessions.items()}

    def group(sid):
        seen = set()
        while parents.get(sid) and sid not in seen and not delegated.is_child_root(sid, sessions):
            seen.add(sid)
            sid = parents[sid]
        return "chat" if sid == root else sid
    group.host_error = host_error
    group.sessions_error = host_error  # only the sessions read; B10 needs that one alone (#2382)
    return group


def attempt_group(a: dict, group) -> str:
    if a["prefix"] == "D":  # a delegated child: its host session's lineage
        return group(a["session"]) if a.get("session") else f"delegate:{a['tag']}"
    return "chat" if a["prefix"] == "T" else group((a.get("end") or {}).get("session") or f"cron_job_{int(a['tag'][1:]):02d}")


def continue_positions(seq: list[tuple[str, str]], reply_pat: str) -> Counter:
    """For every 'continue' user row, the reply tag of the row right after it (None if not a reply)."""
    out = Counter()
    for i, (role, text) in enumerate(seq):
        if role == "user" and multiset.norm(text) == "continue":
            nxt = seq[i + 1] if i + 1 < len(seq) else None
            m = re.search(reply_pat, nxt[1] or "") if nxt and nxt[0] == "assistant" else None
            out[m.group(1) if m else None] += 1
    return out


def host_read_failed(group, error):
    """Any failed read of the host's state.db is host evidence the scorer never read (#2382): record the first
    failure on ``group`` (numbers.diagnostic.host_evidence_error), so ``cap_host_evidence`` caps a passing
    host-dependent bar at INCONCLUSIVE. A missing state.db is not a failed read."""
    if getattr(group, "host_error", None) is None:
        group.host_error = error


def continue_occurrences(rows, state: Path, group, reply_pat: str, *, observed_at=True, fallback=None) -> Counter:
    """Bind stored continues to their host successor's full occurrence, never to store order.

    Unavailable evidence falls back to store order for this lineage, recording the reason.
    Host copies contribute only non-None bindings, never extra reply capacity.
    """
    def key(row):
        _id, sid, role, content, calls, call_id, stamp = row
        return group(sid), role, multiset.h(content), tool_calls.canon(calls), call_id, stamp

    continues = [r for r in rows if r[2] == "user" and multiset.norm(r[3]) == "continue"]
    if not continues:
        return Counter()
    sessions, bindings, host = {}, {}, []
    reason = None if state.exists() else "state.db missing"
    if state.exists():
        try:
            con = sqlite3.connect(f"file:{state}?mode=ro", uri=True)
            try:
                host = con.execute("select id, session_id, role, content, tool_calls, tool_call_id, timestamp"
                                   " from messages where role in ('user', 'assistant') order by id").fetchall()
            finally:
                con.close()
            for row in host:
                sessions.setdefault(row[1], []).append(row)
        except sqlite3.Error as exc:
            reason = "state.db unreadable"
            host_read_failed(group, f"state.db messages unreadable ({type(exc).__name__})")
    if not observed_at:
        reason = "store has no observed_at column"
    elif any(r[6] is None for r in continues):
        reason = "stored continue has no timestamp"
    elif any(r[6] is None and key(r)[:-1] in {key(c)[:-1] for c in continues} for r in host):
        reason = "host continue copy has no timestamp"
    if reason:
        if fallback is not None:
            fallback["reason"] = reason
        return continue_positions([(r[2], r[3]) for r in rows if r[2] in ("user", "assistant")], reply_pat)
    for seq in sessions.values():
        for i, row in enumerate(seq):
            if row[2] != "user" or multiset.norm(row[3]) != "continue" or row[6] is None:
                continue
            nxt = seq[i + 1] if i + 1 < len(seq) else None
            match = re.search(reply_pat, nxt[3] or "") if nxt and nxt[2] == "assistant" else None
            binding = (key(nxt), match.group(1)) if match and nxt[6] is not None else None
            bindings.setdefault(key(row), set()).add(binding)
    available = Counter(key(r) for r in rows if r[2] == "assistant" and r[6] is not None)
    out = Counter()
    for row in continues:
        choices = bindings.get(key(row), set()) - {None}
        binding = next(iter(choices)) if len(choices) == 1 else None
        if binding is not None and available[binding[0]]:
            available[binding[0]] -= 1
            out[binding[1]] += 1
        else:
            out[None] += 1
    return out


def scenario_gaps(cell: dict, events: list[dict], atts: list[dict], tg: dict, bound: dict, *,
                  held_tool_rows_proven: bool = False) -> list[str]:
    """What the cell was meant to exercise and did not: each gap makes the cell UNSUPPORTED."""
    gaps = [f"{a['tag']}: completed but the provider never returned its scripted reply" for a in atts
            if tool_calls.completed(a) and not a["emitted"]] + bound["gaps"]
    if cell.get("tool_plan"):
        for a in atts:
            if a["prefix"] != "T" or not tool_calls.completed(a):
                continue
            want = sum(len(g["calls"]) for g in cell["tool_plan"] if isinstance(g["turns"], list) and a["turn"] in g["turns"])
            if want and len(a["tool_issues"]) != want:
                gaps.append(f"{a['tag']}: {want} tool calls planned, {len(a['tool_issues'])} issued")
        if ("B6" in (cell.get("bars") or ALL_BARS) and not tg["groups"]
                and not held_tool_rows_proven):
            gaps.append("B6: no tool-call group was stored, so the split check had nothing to check")
    if cell.get("native_recovery"):
        tried = sum(e.get("native_attempts", 0) for e in events if e["event"] == "turn_end") + \
            sum(1 for e in events if e["event"] == "compaction" and e.get("compression_status") == "host_native")
        if not tried:
            gaps.append("native cell with zero native recovery attempts")
    if fr := next((f for f in cell.get("faults", []) if f["kind"] == "forced_recovery"), None):
        forced = [a for a in atts if a["prefix"] == "T" and a["turn"] == fr["turn"]]
        if not forced or any(not tool_calls.completed(a) or not a["reply"] for a in forced):
            gaps.append("forced recovery turn did not complete with its scripted reply")
        for a in forced:
            for d in a["tool_dispatch"]:
                if not d.get("ok"):
                    gaps.append(f"{a['tag']}: recovery tool dispatch failed ({d.get('id')})")
        marked = [e for e in events if e["event"] == "compaction" and e.get("compression_status") == "overflow_recovery"
                  and e.get("turn") == fr["turn"] and e.get("recovery_marker")]
        if not marked:
            gaps.append("no marked overflow_recovery on the forced recovery turn")
        elif not any(e.get("prior_compaction") for e in marked):
            gaps.append("marked recovery had no earlier committed compaction (v4 proof not proven)")
    return gaps


def expected_items(atts: list[dict], notices=(), *, inflight=None) -> list[tuple[str, str]]:
    """Held user rows; exactly one scripted reply per completed non-cancel attempt (from the provider log, so a
    reply the host dropped is a deficit); selected host-held in-flight replies; the host's cited failed-turn copy
    only on a verified interrupted attempt. ``inflight`` does not change attempt fields or user folding."""
    items = []
    for i, a in enumerate(atts):
        text = a["held"] if a["held"] is not None else a["persist"]
        # reconcile.py's generated objective carrier is a projection, never a stored user row.
        if text.startswith("[Current user objective preserved from compacted history]\n"):
            text = a["persist"]
        nxt = next((b for b in atts[i + 1:] if b["prefix"] == a["prefix"]), None)
        cand = multiset.norm(text)
        folded = (nxt is not None and not a["reply"] and nxt["held"] is not None and cand
                  and cand in multiset.norm(nxt["held"]) and cand != multiset.norm(nxt["held"])
                  and nxt["user_tags"].get(a["tag"], 1) <= 1)
        if not folded:
            items.append(("user", text))
        if a["reply"]:
            items.append(("assistant", a["reply"]))
        elif inflight and id(a) in inflight:
            items.append(("assistant", inflight[id(a)]))
        if (a.get("end") or {}).get("interrupted"):
            items += [("assistant", x) for x in a["notices"] if x.strip() in notices]
    return items


def host_held_replies(atts, items, assistants, g):
    """Reserve ended-item capacity first, then host-held in-flight replies in transcript order."""
    used = Counter(multiset.h(text) for role, text in items if role == "assistant")
    replies, records = {}, []
    for a in atts:
        if (a["ended"] or not a["emitted"]
                or (a["prefix"] != "T" and not (a["prefix"] == "D" and a.get("session")))):
            continue
        text = a["emitted"][-1]
        key = multiset.h(text)
        held = assistants.get(key, {})
        if multiset.norm(text) and used[key] < held.get("n", 0):
            used[key] += 1
            replies[id(a)] = text
            records.append({"tag": a["tag"], "session": g, "key": key[:12], "host_row_ids": held["ids"]})
    return replies, records


def source_ids(src) -> list:
    """A summary node's ``source_ids`` JSON list; unparseable or non-list values are an empty source."""
    try:
        ids = json.loads(src) if src else []
    except ValueError:
        return []
    return ids if isinstance(ids, list) else []


def drained_coverage(final, stored, nodes, group):
    """Join a witnessed final tail to committed source IDs, failing closed on ambiguity."""
    proof = {"stored_ids": [], "covered_ids": [], "protected_ids": [], "uncovered_ids": [], "valid": False}
    observations = (final or {}).get("tail_observations") or []
    if not observations or any(o != observations[0] for o in observations):
        return proof
    try:
        observed = observations[0]
        boundary, rows, sid = observed["boundary"], observed["rows"], observed["session"]
        start = boundary["start"]
        if (not sid or sid != final["session"] or group(sid) != "chat" or final.get("engine_calls") != 1
                or type(start) is not int or not 0 <= start <= len(rows)
                or type(boundary["count"]) is not int or boundary["count"] != len(rows) - start):
            return proof
        raw = {i: (s, r, c) for i, s, r, c in stored if group(s) == "chat"}
        covered, protected = set(), set()
        for _nid, session, src in nodes:
            ids = source_ids(src)
            if group(session) != "chat":
                if any(type(i) is int and i in raw for i in ids):
                    return proof
                continue
            if not ids or any(type(i) is not int or i not in raw for i in ids):
                return proof
            covered.update(ids)
        non_tail = Counter((row["role"], row["sha256"]) for row in rows[:start])
        for row in rows[start:]:
            matches = [i for i, (_s, role, content) in raw.items() if role == row["role"]
                       and hashlib.sha256((content or "").encode()).hexdigest() == row["sha256"]]
            if len(matches) > 1 or (matches and (non_tail[(row["role"], row["sha256"])]
                                                or matches[0] in protected)):
                return proof
            protected.update(matches)
        proof.update(stored_ids=sorted(raw), covered_ids=sorted(covered), protected_ids=sorted(protected),
                     uncovered_ids=sorted(set(raw) - covered - protected), boundary=boundary,
                     session=sid, valid=bool(raw))
    except (KeyError, TypeError, ValueError, AttributeError):
        pass  # absent/malformed observer evidence never licenses a noop
    return proof


def tag_counts(texts, pattern):
    counts = Counter()
    for text in texts:
        for tag in sorted(set(re.findall(pattern, text or ""))):
            counts[tag] += 1
    return counts


def cap_host_evidence(applicable, failed, inconclusive, numbers, state):
    """Cap only passing state.db-dependent bars; independent observer/log bars keep their verdicts.

    B1/B2 use lineage, occurrences and parity; B4 uses lineage coverage; B5 checks cross-lineage
    sources; B10 checks host child identities/parents. Only B10 explicitly requires host state
    (delegated.py's bar definition, selected by delegate_plan). Missing state or optional
    host_parity_licensed.unavailable alone does not cap other bars.
    """
    error = numbers["diagnostic"]["host_evidence_error"]
    reasons = {b: f"host evidence unreadable: {error}" for b in ("B1", "B2", "B4", "B5", "B10")} if error else {}
    if not state.exists():
        reasons["B10"] = "B10 requires host state.db: missing"
    capped = [b for b in applicable if b in reasons and b not in failed and b not in inconclusive]
    if capped:
        inconclusive.update({b: reasons[b] for b in capped})
        numbers["diagnostic"]["verdict_capped"] = {"bars": capped, "reason": reasons[capped[0]]}


def score(cell: dict, cell_dir: Path, db_dir: Path | None = None) -> dict:
    """``db_dir`` holds the cell's lcm.db / state.db copies (run_matrix: the cell's scratch dir); default <cell>/db."""
    events, phases = load(cell_dir)
    db_dir = Path(db_dir or cell_dir / "db")
    db = db_dir / "lcm.db"
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        full = con.execute("select store_id, session_id, role, content, tool_calls, tool_call_id from messages"
                           " order by store_id").fetchall()
        ordinal = "ordinal" if any(r[1] == "ordinal" for r in con.execute("pragma table_info(message_relations)")) \
            else "NULL"  # composite_of segments (multiset.composite_witness)
        relations = con.execute(f"select store_id, kind, related_store_id, {ordinal} from message_relations").fetchall() \
            if con.execute("select 1 from sqlite_master where type='table' and name='message_relations'").fetchone() else []
        stored = [r[:4] for r in full]
        stamp = "observed_at" if any(r[1] == "observed_at" for r in con.execute("pragma table_info(messages)")) else "NULL"
        stamps = dict(con.execute("select store_id, " + stamp + " from messages"))
        nodes = con.execute("select node_id, session_id, source_ids from summary_nodes where source_type = 'messages'").fetchall()
    finally:
        con.close()
    atts = attempts(events)
    atts += delegated.child_attempts(events)  # after the parents: projections.verify indexes atts by user_sent order
    group = lineage(cell_dir, cell.get("chat_root", "S0"), db_dir)
    groups = sorted({attempt_group(a, group) for a in atts} | {group(sid) for _s, sid, _r, _c in stored})
    notices = {x for p in phases for x in p.get("failed_turn_notices") or []}
    plugin = cell.get("plugin") or (json.loads((cell_dir / "cell.json").read_text()).get("plugin")
                                    if (cell_dir / "cell.json").exists() else None) or {}
    assistants = {}
    host, host_why = host_parity.load(db_dir / "state.db", group, plugin.get("tree"), assistants=assistants)
    if host is None and host_why.startswith("host state.db unreadable"):
        host_read_failed(group, "state.db unreadable for host parity")
    b2_full, ext, ext_ids = externalized.resolve(full, db_dir.parent / "hermes-home")
    occurrences = [(*r, stamps[r[0]]) for r in b2_full]
    b2_stored = [r[:4] for r in b2_full]
    projection_receipts = projections.verify(atts, b2_full, events, group, plugin.get("tree"))
    multiset.merge_witnesses(host, events, group)
    per = {g: (expected_items([a for a in atts if attempt_group(a, group) == g], notices),
               [r for r in b2_stored if group(r[1]) == g]) for g in groups}
    delegated_per, host_held = per.copy(), []  # B10 retains the original expected items (#861).
    for g, (items, rows) in per.items():
        lineage_atts = [a for a in atts if attempt_group(a, group) == g]
        replies, records = host_held_replies(lineage_atts, items, assistants.get(g, {}), g)
        if replies:
            per[g] = (expected_items(lineage_atts, notices, inflight=replies), rows)
            host_held += records
    applicable = [b for b in cell.get("bars") or ALL_BARS
                  if (b != "B6" or cell.get("tool_plan") or cell.get("delegate_plan")) and (b != "B7" or cell.get("native_recovery"))
                  and (b != "B5" or cell.get("min_compactions", 5) > 0) and (b != "B10" or cell.get("delegate_plan"))]
    failed, numbers = {}, {}

    user_pat, reply_pat = r"\[([A-Z]\d{2,3})\] user turn", r"reply to ([A-Z]\d{2,3})\b"
    b1, b1_tags, b1_per, b2_parts, b1_lic = {}, [0, 0], {}, {}, []
    b1_fallbacks = []
    surplus_keys = []
    for g, (items, rows) in per.items():
        label = "" if g == "chat" else f"{g}:"
        want_u = tag_counts([t for r, t in items if r == "user"], user_pat)
        want_a = tag_counts([t for r, t in items if r == "assistant"], reply_pat)
        have_u = tag_counts([c for _s, _sid, r, c in rows if r == "user"], user_pat)
        have_a = tag_counts([c for _s, _sid, r, c in rows if r == "assistant"], reply_pat)
        hg = None if host is None else host.get(g, {})
        mism = {}
        for k in sorted(set(want_u) | set(have_u)):
            ids = [s for s, _sid, r, c in rows if r == "user" and k in re.findall(user_pat, c or "")] \
                if have_u[k] > want_u[k] else []
            lic = host_parity.b1_licence(k, want_u[k], have_u[k], hg, ids)
            b1_lic += [dict(lic, session=g)] if lic else []
            if want_u[k] + (lic or {}).get("licensed", 0) != have_u[k]:
                mism[f"{label}{k}"] = {"expected": want_u[k], "stored": have_u[k]}
        mism.update({f"reply {label}{k}": {"expected": want_a[k], "stored": have_a[k]}
                     for k in sorted(set(want_a) | set(have_a)) if want_a[k] != have_a[k]})
        want_c = continue_positions(items, reply_pat)
        fallback = {}
        have_c = continue_occurrences([r for r in occurrences if group(r[1]) == g], db_dir / "state.db", group, reply_pat,
                                      observed_at=stamp != "NULL", fallback=fallback)
        if fallback:
            b1_fallbacks.append(dict(fallback, lineage=g))
        if want_c != have_c:
            mism[f"{label}continue"] = {"expected_replies_after": dict(want_c), "stored_replies_after": dict(have_c)}
        b1.update(mism)
        b1_tags[0] += len(want_u)
        b1_tags[1] += len(want_a)
        b1_per[g] = len(mism)
        b2_parts[g] = multiset.score(items, rows, None if host is None else host.get(g, {}).get("keys", {}),
                                      surplus_keys=surplus_keys)
    numbers["B1"] = {"user_tags": b1_tags[0], "reply_tags": b1_tags[1], "mismatched": len(b1), "per_session": b1_per,
                     "continue_fallbacks": b1_fallbacks,
                     "host_parity_licensed": host_parity.summary(b1_lic, host_why)}
    if b1:
        failed["B1"] = dict(sorted(b1.items())[:30])
    keys = ("expected_items", "missing_keys", "deficit_rows", "duplicated_keys", "surplus_rows",
            "stored_rows_not_expected", "split_keys")
    numbers["B2"] = {k: sum(m[k] for m in b2_parts.values()) for k in keys}
    numbers["B2"]["embedded_span_credits"] = [dict(c, session=g) for g, m in b2_parts.items()
                                               for c in m["embedded_span_credits"]]
    numbers["B2"]["held_composites_as_parts"] = [dict(c, session=g) for g, m in b2_parts.items()
                                                 for c in m["held_composites_as_parts"]][:10]
    numbers["B2"]["per_session"] = {g: m["verdict"] for g, m in b2_parts.items()}
    numbers["B2"]["host_parity_licensed"] = host_parity.summary(
        [dict(r, session=g) for g, m in b2_parts.items() for r in m["host_parity_licensed"]], host_why)
    if host_held:
        numbers["B2"]["host_held_inflight_replies"] = host_held
    bound = tool_calls.bind(atts, lambda a: attempt_group(a, group),  # no host_sha in the cell: no licence
                            license_wire_notices=cell.get("host_sha") in tool_calls.HOSTS_WITHOUT_POST_TOOL_REANCHOR,
                            verify_projection=projections.tool_verifier(b2_full, group, plugin.get("tree")))
    numbers["B2"]["verified_survival_projections"] = projection_receipts + bound["projections"]
    held_turns = {f["turn"] for f in cell.get("faults", []) if f["kind"] == RF.KIND} if cell.get("tool_plan") else set()
    held_tools_unavailable = None
    held_tool_rows_proven = False
    if held_turns:
        receipt = tool_calls.host_held(atts, bound, db_dir / "state.db", group, held_turns,
                                      lambda a: attempt_group(a, group))
        if receipt is not None:
            numbers["B2"]["host_held_tool_rows"] = receipt
            held_tools_unavailable = receipt.get("unavailable")
            held_tool_rows_proven = "unavailable" not in receipt and receipt.get("rows", 0) > 0
    # This emergency cell deliberately drops the active result before the next provider call. B2 still requires
    # its durably stored bytes to match the real HOST dispatch; the unseen-result failure remains a B6 diagnostic.
    recovery_turns = {f["turn"] for f in cell.get("faults", []) if f["kind"] == "forced_recovery"} & {
        e.get("turn") for e in events if e["event"] == "compaction" and e.get("compression_status") == "overflow_recovery"
        and e.get("recovery_marker")}
    for a in atts:
        for d in a["tool_dispatch"]:
            if a["turn"] in recovery_turns and tool_calls.completed(a) and d.get("ok") and d.get("recovery_result_sha256") \
                    and d.get("id") in {c["id"] for c in a["tool_issues"]} - {s["id"] for s in a["tool_seen"]}:
                bound["expected"][(attempt_group(a, group), "tool", d["id"], d["recovery_result_sha256"])] += 1
    tool_ids = {}
    tool_keys = tool_calls.stored_keys(b2_full, group, store_ids=tool_ids)
    tools = tool_calls.compare(bound["expected"], bound["loose"], tool_keys,
                               store_ids=tool_ids, surplus_keys=surplus_keys)
    externalized.mismatches(ext, b2_full, ext_ids, per, group, bound["expected"], bound["loose"], host, b2_parts)
    numbers["B2"]["externalized"] = ext
    numbers["B2"].update(tools)
    numbers["B2"]["host_wire_notice_licensed"] = {"rows": len(bound["wire_notices"]), "records": bound["wire_notices"][:10]}
    if tools["tool_missing_rows"] or tools["tool_surplus_rows"] or ext["deficit_rows"]:
        failed["B2"] = dict(numbers["B2"])
    if any(m["verdict"] != "PASS" for m in b2_parts.values()):
        bad = {g: m for g, m in b2_parts.items() if m["verdict"] != "PASS"}
        failed["B2"] = {**numbers["B2"], "missing": [dict(e, session=g) for g, m in bad.items() for e in m["missing"]],
                        "duplicated": [dict(e, session=g) for g, m in bad.items() for e in m["duplicated"]],
                        "extra": [dict(e, session=g) for g, m in bad.items() for e in m["extra"]]}
    # The product links on stored bytes, so a link is checked against stored content, not resolved content.
    numbers["B2"].update(multiset.split_surplus(surplus_keys, relations,
                                                {r[0]: (r[1], r[2], r[3]) for r in full}))
    conflicts = counted(cell, phases, "publication_invariant_conflict")
    numbers["B3"] = {"publication_invariant_conflict": conflicts}
    if conflicts:
        failed["B3"] = numbers["B3"]
    fits = counted(cell, phases, "survival_fit")  # #582: a fit is a compaction miss
    exit_fits = counted(cell, phases, "exit_fit")  # diagnostic only: exit headroom does not fail B8
    skipped = counted(cell, phases, "exit_fit_skipped")
    unshortened = counted(cell, phases, "fit_unshortened")  # #714: an over-budget list the fit could not shorten
    numbers["B8"] = {"survival_fit": fits, **({"exit_fit": exit_fits} if exit_fits else {}),
                     **({"exit_fit_skipped": skipped} if skipped else {}),
                     **({"fit_unshortened": unshortened} if unshortened else {})}
    if fits or unshortened:
        failed["B8"] = numbers["B8"]
    if cell.get("from_ref"):  # diagnostic only: how many of those came before the candidate first published
        numbers["pre_publication_counts"] = {key: pre_publication(cell, phases, key)
                                             for key in ("publication_invariant_conflict", "survival_fit",
                                                         *(("fit_unshortened",) if unshortened else ()))}
    failed_turns = [t for p in phases for t in p.get("counters", {}).get("failed", [])]
    final = next((p["final_check"] for p in reversed(phases) if "final_check" in p), None)
    numbers["B4"] = {"failed_turns": failed_turns, "final_check": final}
    coverage = numbers["B4"]["coverage"] = drained_coverage(final, stored, nodes, group)
    drained = (coverage["valid"] and not coverage["uncovered_ids"]
               and (final or {}).get("engine_status") == "noop" and not final.get("conflicts")
               and not final.get("exception") and not final.get("rejection")
               and final.get("noop_reason") == "no eligible raw backlog outside fresh tail"
               and not any(a.get("conflicts") or a.get("exception") or a.get("engine_status") == "error"
                           for a in final.get("attempts", [])))
    inconclusive = {}
    if held_tools_unavailable is not None and "B2" not in failed:
        inconclusive["B2"] = "host tool rows unavailable: " + held_tools_unavailable
    outcome = (final or {}).get("outcome", "published" if (final or {}).get("published") else "failed")
    if failed_turns or (cell.get("final_compaction_check", True) and outcome == "failed"):
        failed["B4"] = numbers["B4"]
    elif cell.get("final_compaction_check", True) and outcome == "inconclusive" and not drained:
        inconclusive["B4"] = f"forced compaction ended {final.get('engine_status')!r} ({final.get('noop_reason')!r}) " \
                             f"after {len(final.get('attempts', []))} attempt(s) of {final.get('entry')}; backlog checks " \
                             f"{[c.get('turns_since_pass') for c in final.get('backlog_checks') or []]}"
    grow = summary.growth(events, sum(p.get("compactions_logged", 0) for p in phases), cell.get("min_compactions", 5))
    session_of = {r[0]: r[1] for r in full}
    crossing, empty = [], []
    for nid, sid, src in nodes:  # a summary must cover >= 1 stored row, and only rows of its own session lineage
        ids = source_ids(src)
        if not any(type(i) is int and i in session_of for i in ids):  # a JSON true is not store id 1
            empty.append(nid)  # counted toward depth-0 growth, yet it summarises no stored message
        if any(group(session_of.get(i, f"missing:{i}") if type(i) is int else f"invalid:{i}") != group(sid)
               for i in ids):
            crossing.append(nid)
    grow["cross_lineage_nodes"], grow["empty_source_nodes"] = sorted(crossing)[:10], sorted(empty)[:10]
    numbers["B5"] = grow
    if not grow["ok"] or crossing or empty:
        failed["B5"] = {k: v for k, v in grow.items() if k != "depth0_sequence"} | {"depth0_tail": grow["depth0_sequence"][-8:]}
    tg = tool_groups.split_groups(db)
    hooked = all("orphan_hook" not in p for p in phases)
    orphans = sum(p.get("counters", {}).get("orphan_drops", 0) if hooked else p.get("log_counts", {}).get("orphan_log", 0)
                  for p in phases)
    numbers["B6"] = {"groups": tg["groups"], "split_groups": tg["split_groups"], "host_orphan_drops": orphans,
                     "tool_results": sum(1 for e in events if e["event"] == "tool_result")}
    numbers["B6"]["tool_execution_failures"] = len(bound["failures"])
    if tg["split_groups"] or orphans or bound["failures"]:
        failed["B6"] = {**numbers["B6"], "splits": tg["splits"][:3], "tool_failures": bound["failures"][:5]}
    if held_tool_rows_proven and not tg["groups"] and "B6" not in failed:
        applicable = [b for b in applicable if b != "B6"]
        numbers["B6"]["not_applicable"] = "no tool group stored"
    native = {"native_unusable": sum(p.get("log_counts", {}).get("native_unusable", 0) for p in phases),
              "summary_generation_aborted": sum(p.get("log_counts", {}).get("summary_generation_aborted", 0) for p in phases),
              "max_native_attempts_per_turn": max((p.get("counters", {}).get("native_max", 0) for p in phases), default=0)}
    numbers["B7"] = native
    if native["native_unusable"] or native["summary_generation_aborted"] or native["max_native_attempts_per_turn"] > 1:
        failed["B7"] = native
    if cell.get("drain"):  # D1-D3 (scorers/drain.py): the drain/hidden-backlog cells
        d_failed, d_inconclusive, numbers["drain"] = drain.score(cell, phases, cell_dir)
        failed.update(d_failed)
        inconclusive.update(d_inconclusive)
    numbers["B9"] = host_rewrite.score(cell, cell_dir, phases)
    if numbers["B9"]["verdict"] == "FAIL":
        failed["B9"] = numbers["B9"]["failed_invariants"]
    if numbers["B9"]["verdict"] == "UNSUPPORTED":
        applicable = [b for b in applicable if b != "B9"]
        if not applicable:  # a B9-only cell (the P8 controls) proves nothing without the audit: never PASS
            return {"verdict": "UNSUPPORTED", "reason": "B9: " + numbers["B9"]["reason"], "applicable_bars": [],
                    "failed_bars": {}, "inconclusive_bars": {}, "numbers": numbers}
    if set(applicable) & {"C1", "F4"}:
        window_failed, window_incomplete, window_numbers = continuity.score_window(events)
        failed.update(window_failed)
        inconclusive.update(window_incomplete)
        numbers.update({b: v for b, v in window_numbers.items() if b in applicable})
    failed = {b: v for b, v in failed.items() if b in applicable}
    numbers["diagnostic"] = {
        "log_counts": {k: sum(p.get("log_counts", {}).get(k, 0) for p in phases)
                       for k in ("resident_engine_conflict", "skipped_ingest_resident_conflict", "recorded_replaced")},
        "phases": len(phases), "session_count": phases[-1].get("session_count") if phases else None,
        "lcm_tool_calls": sum(p.get("counters", {}).get("lcm_tool_calls", 0) for p in phases),
        "summary_nodes": summary.nodes_report(db), "chronology": chronology.report(stored, group),
        "host_evidence_error": getattr(group, "host_error", None)}
    inconclusive = {b: v for b, v in inconclusive.items() if b in applicable}
    numbers["diagnostic"]["native_rejections"] = dict(Counter(e.get("rejection") for e in events
                                                              if e["event"] == "compaction" and e.get("rejection")))
    gaps = scenario_gaps(cell, events, atts, tg, bound, held_tool_rows_proven=held_tool_rows_proven)
    if cell.get("delegate_plan"):  # B10 (#1931): admission, parent links and no cross-lineage copies
        numbers["B10"], b10_failed, b10_gaps = delegated.score(cell, events, atts, delegated_per, full, db_dir, group)
        gaps += b10_gaps
        if b10_failed and "B10" in applicable:
            failed["B10"] = b10_failed
    cap_host_evidence(applicable, failed, inconclusive, numbers, db_dir / "state.db")
    if gaps:
        return {"verdict": "UNSUPPORTED", "reason": "scenario not proven: " + "; ".join(gaps[:5]),
                "applicable_bars": applicable, "failed_bars": failed, "inconclusive_bars": inconclusive, "numbers": numbers}
    return {"verdict": "FAIL" if failed else "INCONCLUSIVE" if inconclusive else "PASS", "applicable_bars": applicable,
            "failed_bars": failed, "inconclusive_bars": inconclusive, "numbers": numbers}
