"""#2924 part 2b: the restart walk's whole-list projection facts give, on every cursor, exactly the
lists and answers of the per-candidate projection loop (#2959), and whole ingests store the same rows."""

import json
import random

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.reconcile import ReconcileMixin

PRUNED = "[Old tool output cleared to save context space]"
VOLATILE = ("[LCM active replay placeholder: assistant output quarantined; kind=quarantined_assistant_output; "
            "reason=loop; scope=ignored_message_pattern; field=content; chars=5; bytes=5; sha256=0123456789abcdef]")
ANCHOR_FIELDS = ("candidate_has_tool_anchor", "candidate_has_lossy_redacted_replay_identity",
                 "candidate_ends_with_replayed_tool_result", "matches_tool_anchored_stale_window",
                 "matches_sanitized_tail", "matches_raw_tail", "has_durable_compacted_snapshot_replay")


def _pair(tag, i, long):
    cid = f"call_{tag}_{i}"
    return [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": "terminal", "arguments": json.dumps({"i": i})}}]},
        {"role": "tool", "tool_call_id": cid, "name": "terminal", "tool_name": "terminal",
         "content": f"{tag} result {i} " + "x" * ((220 if long else 0) + i % 30)},
    ]


def _convo(tag, turns, long=False, rng=None):
    out = []
    for k in range(turns):
        out.append({"role": "user", "content": f"{tag} question {k}"})
        for i in range(3):
            out += _pair(tag, k * 100 + i, long)
        if rng is not None and rng.random() < 0.2:
            out.append({"role": "assistant", "content": VOLATILE})
        out.append({"role": "assistant", "content": f"{tag} answer {k}"})
    return out


def _inputs():
    rng = random.Random(2924)
    hist = [{"role": "system", "content": "sys"}] + _convo("h", 10, long=True)
    pruned = [dict(m) for m in hist]
    for m in pruned:
        if m.get("role") == "tool" and int(m["tool_call_id"].rsplit("_", 1)[1]) % 2 == 0:
            m["content"] = PRUNED
    new = [{"role": "user", "content": "brand new question"}]
    yield "full_replay", hist, hist + new
    yield "pruned_replay", hist, pruned + new
    yield "tail_window", hist, hist[-20:-15] + new
    yield "pruned_tail_window", hist, pruned[-20:-12] + new
    yield "window_user_window", hist, hist[-19:-15] + new + hist[-19:-15]
    yield "no_overlap", hist, _convo("n", 3, long=True, rng=rng)
    lossy = _convo("l", 3, long=True)
    lossy[6]["content"] = "ok [LCM sensitive redaction: name=password_assignment; chars=6] done"
    yield "lossy_rows", hist, lossy + hist[-19:-15] + new
    yield "lossy_window", hist, [dict(hist[-19], content="")] + hist[-18:-15] + lossy[5:8] + hist[-19:-15]
    marker = ("<persisted-output>\nThis tool result was too large (6,000 characters, 5.9 KB).\n"
              "Full output saved to: /nonexistent-lcmx-2924/call_m.txt\n"
              "Use the read_file tool with offset and limit to access specific sections of this output.\n\n"
              "Preview (first 30 chars):\nFULL\n...\n</persisted-output>")
    marked = _convo("p", 3, long=True)
    marked[6]["content"] = marker
    yield "persisted_marker_rows", hist, marked + hist[-19:-15] + new
    yield "persisted_marker_window", hist, hist[-19:-15] + marked[5:7] + new
    adj = [m for m in hist if not (m["role"] == "assistant" and "answer" in m["content"])]
    tool_at = max(j for j in range(len(adj) - 20, len(adj) - 1)
                  if adj[j]["role"] == "tool" and adj[j + 1]["role"] == "user")
    # #259 shape: a stored window whose tool anchor is followed directly by a stored user turn.
    yield "user_right_after_anchor", adj, adj[tool_at - 1 : tool_at + 2] + new
    yield "user_right_after_anchor_two", adj, adj[tool_at - 3 : tool_at + 2]
    shaped = [dict(m, content=None) if m.get("tool_calls") else dict(m) for m in hist]
    for m in shaped[2::10]:
        if m["role"] == "tool":
            m["content"] = [{"type": "text", "text": m["content"]}]
    yield "none_and_list_content_replay", shaped, shaped + new
    yield "none_and_list_content_window", shaped, shaped[-20:-14] + new
    yield "volatile_rows", hist, _convo("v", 4, long=True, rng=random.Random(1)) + new
    for seed in range(6):
        r = random.Random(seed)
        start = r.randrange(len(pruned) - 8)
        yield f"random_{seed}", hist, pruned[start : start + r.randint(3, 30)] + _convo("r", r.randint(0, 2), rng=r)


def _engine(tmp_path, name):
    config = LCMConfig(embeddings_enabled=False)
    config.database_path = str(tmp_path / f"{name}.db")
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "home"))
    engine._session_id = "walk-session"
    return engine


def _cold_ingest(tmp_path, name, hist, incoming):
    first = _engine(tmp_path, name)
    first._ingest_messages(hist)
    first.shutdown()
    cold = _engine(tmp_path, name)
    cold._ingest_cursor_needs_reconcile = True
    cold._ingest_messages(incoming)
    rows = cold._store.get_session_messages("walk-session", limit=10 ** 6)
    out = ([(r["role"], r["content"], r.get("tool_call_id")) for r in rows], cold._ingest_cursor,
           (cold.get_status() or {}).get("ingest_reconciliation"))
    cold.shutdown()
    return out


@pytest.mark.parametrize("name,hist,incoming", list(_inputs()), ids=[c[0] for c in _inputs()])
def test_walk_projection_matches_the_per_candidate_loop(tmp_path, monkeypatch, name, hist, incoming):
    project = ReconcileMixin._project_replay_candidate
    anchors = ReconcileMixin._collect_replay_anchors
    checked = {"fast": 0}

    def project_both(self, run, candidate):
        project(self, run, candidate)
        if candidate.walk_counts is None:
            return
        checked["fast"] += 1
        fast = {key: getattr(candidate, key) for key in (
            "candidate_visible_messages", "candidate_identity_messages", "candidate_visible_prefix",
            "candidate_prefix", "filtered_candidate_placeholders", "candidate_has_scaffold_evidence",
            "candidate_has_quarantined_replay_evidence")}
        fast = {key: list(value) if isinstance(value, list) else value for key, value in fast.items()}
        facts, run.walk_projection = run.walk_projection, False
        try:
            slow = type(candidate)(cursor=candidate.cursor, candidate_messages=candidate.candidate_messages)
            project(self, run, slow)
        finally:
            run.walk_projection = facts
        for key, value in fast.items():
            other = getattr(slow, key)
            if key.endswith("_messages"):
                assert len(value) == len(other) and all(a is b for a, b in zip(value, other)), key
            else:
                assert value == other, key
        # The literal lists the walk reads on the fast path.
        literal = [self._literal_pruned_replay_identity(run, m) if id(m) in run.pruned_source_ids
                   else run.active_identity(m) for m in slow.candidate_visible_messages]
        by_id = {id(m): i for m, i in zip(slow.candidate_visible_messages, literal)}
        assert facts.buffers[2] == literal
        assert facts.buffers[5] == [by_id[id(m)] for m in slow.candidate_identity_messages]
        texts = [run.persisted_marker_text(m) for m in slow.candidate_identity_messages]
        assert list(facts.marker_texts(candidate.walk_counts[1])) == [t for t in texts if t]
        assert facts.has_marker(candidate.walk_counts[1]) == any(texts)

    def anchors_both(self, run, candidate):
        anchors(self, run, candidate)
        if candidate.walk_counts is None:
            return
        fast = {key: getattr(candidate, key) for key in ANCHOR_FIELDS}
        counts, candidate.walk_counts = candidate.walk_counts, None
        try:
            anchors(self, run, candidate)
            assert {key: getattr(candidate, key) for key in ANCHOR_FIELDS} == fast
        finally:
            candidate.walk_counts = counts

    monkeypatch.setattr(ReconcileMixin, "_project_replay_candidate", project_both)
    monkeypatch.setattr(ReconcileMixin, "_collect_replay_anchors", anchors_both)
    with_facts = _cold_ingest(tmp_path, "fast", hist, incoming)
    assert checked["fast"] > 0
    monkeypatch.setattr(ReconcileMixin, "_build_walk_projection", lambda self, run: False)
    without = _cold_ingest(tmp_path, "slow", hist, incoming)
    assert with_facts == without


@pytest.mark.parametrize("change", ["role", "content-and-call-id", "structured", "in-place-structured"])
def test_walk_projection_rerun_when_a_row_changes_during_the_walk(tmp_path, monkeypatch, change):
    """T1-657: a row rewritten between candidates (by another thread; no walk path rewrites a row) is caught by
    the one re-read after the walk, and the walk runs again on the per-candidate loop: the loop's answer."""
    from tests.test_issue_10_persisted_output_spillover import SESSION_ID, _engine

    stored = [{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}]
    target = {"role": "assistant", "content": VOLATILE, "tool_call_id": "previous"}
    if change == "in-place-structured":
        target["content"] = [{"type": "text", "text": VOLATILE}]
    incoming = [*[dict(m) for m in stored], target, {"role": "user", "content": "Fresh question"}]
    writer, _ = _engine(tmp_path)
    writer._ingest_messages(stored)
    rows = writer._store.get_session_messages(SESSION_ID)
    writer.shutdown()

    def walk(rewrite):
        reader, _ = _engine(tmp_path)
        project = reader._project_replay_candidate
        passes = []

        def visit(run, candidate):
            if not passes or candidate.cursor >= passes[-1][-1][0]:
                passes.append([])
            if rewrite and candidate.cursor == 3:
                if change == "role":
                    monkeypatch.setitem(target, "role", "user")
                elif change == "in-place-structured":
                    monkeypatch.setitem(target["content"][0], "text", "New output")
                else:
                    monkeypatch.setitem(target, "content", [{"type": "text", "text": "New output"}]
                                        if change == "structured" else "New output")
                    monkeypatch.setitem(target, "tool_call_id", "new-call")
            project(run, candidate)
            passes[-1].append((candidate.cursor, candidate.walk_counts is not None))

        monkeypatch.setattr(reader, "_project_replay_candidate", visit)
        try:
            tail = [reader._message_replay_identity(row, stored_row=True, allow_pruned_tool_alias=False)
                    for row in rows]
            cursor = reader._find_reconciled_cursor_for_store_tail(
                incoming, tail, stored_tail_rows=rows, allow_empty_prefix=True,
                session_count=len(rows), raw_session_count=len(rows))
            return cursor, passes, getattr(reader, "_walk_reruns", 0)
        finally:
            reader.shutdown()
            monkeypatch.undo()

    # Unchanged rows: one pass on the facts, no rerun.
    cursor, passes, reruns = walk(rewrite=False)
    assert (cursor, reruns) == (3, 0) and passes == [[(4, True), (3, True)]]
    # A row rewritten at cursor 3: the facts' pass is discarded and the loop decides (cursor 2, as on the loop).
    cursor, passes, reruns = walk(rewrite=True)
    assert (cursor, reruns) == (2, 1)
    assert passes == [[(4, True), (3, True)], [(4, False), (3, False), (2, False)]]


def test_walk_projection_build_is_linear(tmp_path, monkeypatch):
    """The facts read each row once per walk, and every candidate gets the same in-place buffers."""
    from hermes_lcm import reconcile
    from tests.test_issue_10_persisted_output_spillover import _engine

    reader, _ = _engine(tmp_path)
    messages = [{"role": "assistant" if i % 2 else "user", "content": f"Row {i}"} for i in range(64)]
    counts = dict(text=0, regex=0, identity=0)
    text = reconcile.text_content_for_pattern_matching
    volatile = reader._is_volatile_ignored_quarantine_placeholder

    def count_text(content):
        counts["text"] += 1
        return text(content)

    def count_volatile(msg, text):
        counts["regex"] += msg["role"] == "assistant"
        return volatile(msg, text)

    def identity(msg):
        counts["identity"] += 1
        return msg["role"], msg["content"], "", "", ""

    buffers = set()
    try:
        run = reconcile._TailReplayRun(messages, [], None, False, 0)
        run.scaffold_ids, run.scaffold_positions, run.pruned_source_ids = set(), [], set()
        run.active_identity = identity
        monkeypatch.setattr(reconcile, "text_content_for_pattern_matching", count_text)
        monkeypatch.setattr(reader, "_is_volatile_ignored_quarantine_placeholder", count_volatile)
        for cursor in range(len(messages), 0, -1):
            candidate = reconcile._TailReplayCandidate(cursor, messages[:cursor])
            reader._project_replay_candidate(run, candidate)
            assert candidate.walk_counts == (cursor, cursor)
            assert candidate.candidate_prefix == [(m["role"], m["content"], "", "", "") for m in messages[:cursor]]
            buffers.add((id(candidate.candidate_visible_messages), id(candidate.candidate_prefix)))
    finally:
        reader.shutdown()
    assert counts == {"text": 64, "regex": 32, "identity": 64}
    assert len(buffers) == 1


def test_marker_rewrite_between_candidates_reruns_on_the_default_path(tmp_path, monkeypatch):
    """The marker-rewrite cell of test_reconcile_file_race on the default path: the re-read catches the
    rewrite and the loop's final cursor (0: the marker now names a missing spill) stands."""
    from tests.test_issue_10_persisted_output_spillover import SESSION_ID, _engine, _marker, _messages, _write_output

    spill = tmp_path / "hermes" / "cache" / "spillover" / "call_spill.txt"
    stored = _messages(_write_output(spill))
    incoming = [dict(m) for m in stored] + [{"role": "user", "content": "Fresh turn"}]
    writer, _ = _engine(tmp_path)
    writer._ingest_messages(stored)
    rows = writer._store.get_session_messages(SESSION_ID)
    writer.shutdown()
    reader, _ = _engine(tmp_path)
    project = reader._project_replay_candidate

    def visit(run, candidate):
        if candidate.cursor == 2:
            monkeypatch.setitem(incoming[1], "content", _marker(spill.with_name("missing.txt")))
        project(run, candidate)

    monkeypatch.setattr(reader, "_project_replay_candidate", visit)
    try:
        tail = [reader._message_replay_identity(row, stored_row=True, allow_pruned_tool_alias=False) for row in rows]
        cursor = reader._find_reconciled_cursor_for_store_tail(
            incoming, tail, stored_tail_rows=rows, allow_empty_prefix=True,
            session_count=len(rows), raw_session_count=len(rows))
        assert (cursor, getattr(reader, "_walk_reruns", 0)) == (0, 1)
    finally:
        reader.shutdown()


def test_singleton_replay_with_a_rewritten_placeholder_gets_the_loop_answer(tmp_path, monkeypatch):
    """Review finding (Astra, round 1): with a one-row store, singleton replay evidence re-reads the host row,
    so before the T1-657 re-read the facts mixed walk-start and live state. A placeholder rewritten between
    candidates now gives the loop's answer on the default path (0 here: the answer is stored again)."""
    from tests.test_issue_10_persisted_output_spillover import SESSION_ID, _engine

    stored = [{"role": "assistant", "content": "Only answer"}]
    writer, _ = _engine(tmp_path)
    writer._ingest_messages(stored)
    rows = writer._store.get_session_messages(SESSION_ID)
    writer.shutdown()

    def walk(facts_on):
        target = {"role": "assistant", "content": VOLATILE}
        incoming = [dict(stored[0]), target, {"role": "user", "content": "Fresh turn"}]
        reader, _ = _engine(tmp_path)
        project = reader._project_replay_candidate

        def visit(run, candidate):
            if candidate.cursor == 2:
                monkeypatch.setitem(target, "content", "Ordinary text")
            project(run, candidate)

        monkeypatch.setattr(reader, "_project_replay_candidate", visit)
        if not facts_on:
            monkeypatch.setattr(reader, "_build_walk_projection", lambda run: False)
        try:
            tail = [reader._message_replay_identity(row, stored_row=True, allow_pruned_tool_alias=False)
                    for row in rows]
            cursor = reader._find_reconciled_cursor_for_store_tail(
                incoming, tail, stored_tail_rows=rows, allow_empty_prefix=True,
                session_count=len(rows), raw_session_count=len(rows))
            return cursor, getattr(reader, "_walk_reruns", 0)
        finally:
            reader.shutdown()
            monkeypatch.undo()

    assert walk(facts_on=True) == (0, 1)
    assert walk(facts_on=False) == (0, 0)


def test_pruned_row_with_tool_calls_makes_the_facts_ineligible(tmp_path):
    """Review finding (Astra, round 1): a pruned row whose literal identity is computed live (non-empty
    tool calls can read the store's survival projection) must leave the walk on the loop."""
    from hermes_lcm import reconcile

    engine = _engine(tmp_path, "pruned-calls")
    try:
        row = {"role": "tool", "tool_call_id": "c", "content": PRUNED,
               "tool_calls": [{"id": "c", "function": {"name": "t", "arguments": "{}"}}]}
        plain = {"role": "user", "content": "q"}
        run = reconcile._TailReplayRun([plain, row], [], None, False, 0)
        run.scaffold_ids, run.scaffold_positions = set(), []
        run.pruned_source_ids = {id(row)}
        run.active_identity = lambda m: (m["role"], m["content"], m.get("tool_call_id", ""), "", "")
        assert engine._build_walk_projection(run) is False
        run.pruned_source_ids = set()
        assert engine._build_walk_projection(run) is not False
    finally:
        engine.shutdown()


def test_tool_calls_appended_in_place_during_the_walk_are_seen(tmp_path):
    """Review round 2 (Astra): list fields are snapshotted by value, so an in-place append is a change."""
    from hermes_lcm import reconcile

    engine = _engine(tmp_path, "calls-in-place")
    try:
        row = {"role": "tool", "tool_call_id": "c", "content": PRUNED, "tool_calls": []}
        run = reconcile._TailReplayRun([{"role": "user", "content": "q"}, row], [], None, False, 0)
        run.scaffold_ids, run.scaffold_positions = set(), []
        run.pruned_source_ids = set()
        run.active_identity = lambda m: (m["role"], m["content"], m.get("tool_call_id", ""), "", "")
        facts = engine._build_walk_projection(run)
        assert facts and facts.rows_unchanged()
        row["tool_calls"].append({"id": "c", "function": {"name": "t", "arguments": "{}"}})
        assert not facts.rows_unchanged()
    finally:
        engine.shutdown()


def test_switching_to_the_loop_mid_walk_still_reruns(tmp_path, monkeypatch):
    """Review round 2 (Astra): a row changes after the facts were built, then the walk switches to the loop
    (digit limit changed): the walk runs again on the loop from the start, so no candidate keeps a stale answer."""
    import sys as _sys
    from tests.test_issue_10_persisted_output_spillover import SESSION_ID, _engine as _spill_engine

    stored = [{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}]
    incoming = [dict(m) for m in stored] + [{"role": "assistant", "content": "Other"},
                                            {"role": "user", "content": "Fresh"}]
    writer, _ = _spill_engine(tmp_path)
    writer._ingest_messages(stored)
    rows = writer._store.get_session_messages(SESSION_ID)
    writer.shutdown()
    reader, _ = _spill_engine(tmp_path)
    project = reader._project_replay_candidate
    original = _sys.get_int_max_str_digits()

    def visit(run, candidate):
        if candidate.cursor == 3 and run.walk_projection:
            monkeypatch.setitem(incoming[2], "content", VOLATILE)  # a row changes after the facts were built
        if candidate.cursor == 2 and run.walk_projection:
            _sys.set_int_max_str_digits(original + 1000 if original else 5000)  # then the walk switches to the loop
        project(run, candidate)

    monkeypatch.setattr(reader, "_project_replay_candidate", visit)
    try:
        tail = [reader._message_replay_identity(row, stored_row=True, allow_pruned_tool_alias=False) for row in rows]
        reader._find_reconciled_cursor_for_store_tail(
            incoming, tail, stored_tail_rows=rows, allow_empty_prefix=True,
            session_count=len(rows), raw_session_count=len(rows))
        assert getattr(reader, "_walk_reruns", 0) == 1
    finally:
        _sys.set_int_max_str_digits(original)
        reader.shutdown()


def test_snapshot_sees_a_nested_type_change_and_unencodable_content_keeps_the_loop(tmp_path):
    """Review round 3 (Astra): the re-read sees 1 becoming true inside a list, and a list the snapshot cannot
    encode (a memoryview part) leaves the walk on the loop instead of raising."""
    from hermes_lcm import reconcile

    engine = _engine(tmp_path, "snapshot-types")
    try:
        row = {"role": "assistant", "content": [{"type": "text", "text": "a", "n": 1}]}
        run = reconcile._TailReplayRun([{"role": "user", "content": "q"}, row], [], None, False, 0)
        run.scaffold_ids, run.scaffold_positions, run.pruned_source_ids = set(), [], set()
        run.active_identity = lambda m: (m["role"], str(m["content"]), "", "", "")
        facts = engine._build_walk_projection(run)
        assert facts and facts.rows_same()
        row["content"][0]["n"] = True
        assert not facts.rows_same()
        row["content"] = [{"type": "text", "text": "a"}, memoryview(b"x")]
        assert engine._build_walk_projection(run) is False
    finally:
        engine.shutdown()


def test_a_limit_change_during_a_facts_candidate_reruns(tmp_path, monkeypatch):
    """Review (Claude, guard delta): a lasting digit-limit change made while a candidate reads the facts
    (after its projection) marks the walk stale, so it runs again on the loop."""
    import sys as _sys
    from tests.test_issue_10_persisted_output_spillover import SESSION_ID, _engine as _spill_engine

    stored = [{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}]
    incoming = [dict(m) for m in stored] + [{"role": "assistant", "content": "Other"},
                                            {"role": "user", "content": "Fresh"}]
    writer, _ = _spill_engine(tmp_path)
    writer._ingest_messages(stored)
    rows = writer._store.get_session_messages(SESSION_ID)
    writer.shutdown()
    reader, _ = _spill_engine(tmp_path)
    project = reader._project_replay_candidate
    original = _sys.get_int_max_str_digits()

    def visit(run, candidate):
        project(run, candidate)
        if candidate.cursor == 4 and candidate.walk_counts is not None:
            _sys.set_int_max_str_digits(original + 1000 if original else 5000)

    monkeypatch.setattr(reader, "_project_replay_candidate", visit)
    try:
        tail = [reader._message_replay_identity(row, stored_row=True, allow_pruned_tool_alias=False) for row in rows]
        reader._find_reconciled_cursor_for_store_tail(
            incoming, tail, stored_tail_rows=rows, allow_empty_prefix=True,
            session_count=len(rows), raw_session_count=len(rows))
        assert getattr(reader, "_walk_reruns", 0) == 1
    finally:
        _sys.set_int_max_str_digits(original)
        reader.shutdown()
