"""Render dates for existing summaries without changing their durable text."""

import sqlite3
import time
from contextlib import closing, contextmanager
from copy import deepcopy

import pytest

from hermes_lcm import summary_prefix, summary_stamps
from hermes_lcm.dag import SummaryNode
from hermes_lcm.head_copy import _verify_marked_head_copy
from hermes_lcm.summary_prefix import _short_summary_part_text, _summary_part_text
from hermes_lcm.tokens import count_message_tokens
from tests.harness import make_engine, pin_char_counter
from tests.test_issue_581_582_store_complete_survival import _engine, _frontier, _rows, _turn, summaries  # noqa: F401


SYSTEM = {"role": "system", "content": "Synthetic system prompt."}
BODY = "Earlier turns.\nExpand for details about: turns"
EPOCH = 1795503900  # 2026-11-24 07:05 UTC


@contextmanager
def _open(home, *, enabled=True, zone="UTC", **settings):
    engine = _engine(home, embeddings_enabled=False, temporal_rollups_enabled=False,
                     dynamic_leaf_chunk_enabled=False, survival_fit=False,
                     incremental_max_depth=0, summary_time_zone=zone, **settings)
    engine._hermes_home = engine._store._hermes_home = str(home)
    engine._config.summary_coverage_line_legacy = enabled
    try:
        yield engine
    finally:
        engine.shutdown()


def _node(engine, ids, *, body=BODY, depth=0):
    return engine._dag.add_node(SummaryNode(
        session_id="S", depth=depth, summary=body, token_count=12,
        source_type="nodes" if depth else "messages", source_ids=list(ids), expand_hint="turns",
    ))


def _append(engine, content, timestamp=None, role="user"):
    return engine._store.append("S", {"role": role, "content": content, "timestamp": timestamp}, conversation_id="conv")


def _entry(engine, node_id):
    return engine._store.read_metadata_json(f"legacy_coverage_line:{node_id}")


def _head(engine, view):
    return next(row["content"] for row in view if engine._verified_lcm_summary_prefix(row["content"])[1])


def _with_line(text, line):
    header, body = text.split("\n", 1)
    return f"{header}\n{line}\n{body}"


@pytest.mark.parametrize("shape", ["observed-and-saved", "unknown", "stored", "no-sources"])
def test_assembly_preserves_stored_rows_and_body(tmp_path, shape):
    with _open(tmp_path, zone="Asia/Kolkata") as engine:
        observed = _append(engine, "Host time", EPOCH)
        saved = _append(engine, "Save time", role="assistant")
        conn = engine._store.connection
        conn.execute("UPDATE messages SET timestamp=? WHERE store_id=?", (EPOCH + 60, saved))
        stored = f"Covers: 2026-11-24 07:05 to 2026-11-24 07:06 (#{observed} to #{saved})"
        body = f"{stored}\n{BODY}" if shape == "stored" else BODY
        ids = [] if shape == "no-sources" else [observed, saved]
        if shape == "unknown":
            conn.execute("UPDATE messages SET timestamp='unknown', observed_at=NULL")
        conn.commit()
        node_id = _node(engine, ids, body=body)
        node = engine._dag.get_node(node_id)
        rows = _rows(engine)
        rendered = _head(engine, engine._assemble_context(SYSTEM, []))
        if shape in {"observed-and-saved", "unknown"}:
            expected = summary_stamps.with_coverage_line(conn, ids, "messages", BODY, "Asia/Kolkata")
            line = expected.splitlines()[0]
            span = ("time unknown" if shape == "unknown" else "2026-11-24 12:35+05:30 to ~2026-11-24 12:36+05:30")
            assert line == f"Covers: {span} (#{observed} to #{saved})."
            assert rendered == _with_line(_summary_part_text(node), line)
            entry = _entry(engine, node_id)
            assert (entry["line"], entry["zone"]) == (line, "Asia/Kolkata")
        else:
            assert rendered == _summary_part_text(node)
            assert _entry(engine, node_id) is None
        assert engine._dag.get_node(node_id).summary == body
        assert _rows(engine) == rows


def _turns(start, stop):
    return [row for i in range(start, stop) for row in _turn(f"turn-{i}", EPOCH + 60 * i)]


def _compress(engine, view):
    result = engine.compress(deepcopy(view), current_tokens=24_000, force=True)
    assert engine.last_compression_status == "compacted"
    engine.note_turn_complete()
    return result


def _transition(home, first, second):
    home.mkdir()
    with _open(home, enabled=first) as engine:
        out = _compress(engine, [SYSTEM, *_turns(0, 7)])
        held = _head(engine, out)
        assert ("\nCovers: " in held) is first
        verified = engine._verified_lcm_summary_prefix(held)
        assert verified[0] == len(held) and verified[1]
        node_id = verified[1][0]
        engine._config.summary_coverage_line_legacy = second
        assert engine._verified_lcm_summary_prefix(held) == verified
        out = _compress(engine, out + _turns(7, 12))
        frontier = _frontier(engine)
        assert engine._verified_lcm_summary_prefix(held) == verified
        head = _head(engine, out)
        assert ("\nCovers: " in head) is second
        marked = engine._verified_lcm_summary_prefix(head)
        assert marked[0] == len(head) and node_id in marked[1]
    with _open(home, enabled=second) as engine:
        assert engine._verified_lcm_summary_prefix(head) == marked
        third = _compress(engine, out + _turns(12, 17))
        assert _head(engine, third).split("\n\n---\n\n")[0] == head.split("\n\n---\n\n")[0]
        positions = [(row["store_id"], row["role"], row["content"]) for row in _rows(engine)]
        return verified[1], frontier, _frontier(engine), positions


@pytest.mark.parametrize("first,second", [(False, True), (True, False)], ids=["switch-on", "switch-off"])
def test_switch_keeps_replay_and_compaction(tmp_path, monkeypatch, summaries, first, second):  # noqa: F811
    pin_char_counter(monkeypatch)
    expected = _transition(tmp_path / "off", False, False)
    assert _transition(tmp_path / "switch", first, second) == expected


@pytest.mark.parametrize("enabled", [True, False], ids=["switch-on", "switch-off"])
def test_current_setting_alone_would_fail_held_replay(tmp_path, monkeypatch, enabled):
    with _open(tmp_path) as engine:
        node_id = _node(engine, [_append(engine, "Covered", EPOCH)])
        dated = _head(engine, engine._assemble_context(SYSTEM, []))
        plain = _summary_part_text(engine._dag.get_node(node_id))
        engine._config.summary_coverage_line_legacy = enabled
        held = plain if enabled else dated
        expected = (len(held), [node_id])
        assert engine._verified_lcm_summary_prefix(held) == expected
        emission = dated if enabled else plain
        assert engine._rendered_summary_frontier_tokens() == count_message_tokens({"role": "user", "content": emission})

        # Simulate a verifier that accepts only the currently configured form.
        # Force the load even on the bare prefix so it can fail the switch-on arm.
        monkeypatch.setattr(engine, "_summary_prefix_getter", lambda _: lambda nid: (
            summary_prefix.load_legacy_coverage_line(engine._store.connection, engine._dag.get_node(nid))
        ))
        monkeypatch.setattr(summary_prefix, "summary_part_renderings",
                            lambda node: iter([_summary_part_text(node, include_legacy=enabled)]))
        assert engine._verified_lcm_summary_prefix(held) == (None, [])
        assert engine._verified_lcm_summary_prefix(emission) == (len(emission), [node_id])


def test_new_zone_replaces_entry_and_old_head_is_not_a_carrier(tmp_path):
    with _open(tmp_path) as engine:
        node_id = _node(engine, [_append(engine, "Covered", EPOCH)])
        old = _head(engine, engine._assemble_context(SYSTEM, []))
        assert "07:05Z" in old
        assert engine._verified_lcm_summary_prefix(old) == (len(old), [node_id])
        engine._config.summary_time_zone = "Asia/Kolkata"
        new = _head(engine, engine._assemble_context(SYSTEM, []))
        assert ("12:35+05:30" in new and _entry(engine, node_id)["zone"] == "Asia/Kolkata")
        assert engine._verified_lcm_summary_prefix(new) == (len(new), [node_id])
        assert engine._verified_lcm_summary_prefix(old) == (None, [])
        assert engine._generated_context_carrier_remainder({"role": "user", "content": old + "\n\nCurrent"}) is None


def test_deadline_leaves_no_entry(tmp_path, monkeypatch):
    with _open(tmp_path) as engine:
        node_id = _node(engine, [_append(engine, "Covered", EPOCH)])
        lookup = summary_stamps.with_coverage_line

        def expired(*args, **kwargs):
            return lookup(*args, **{**kwargs, "deadline": float("-inf")})

        monkeypatch.setattr(summary_stamps, "with_coverage_line", expired)
        plain = _summary_part_text(engine._dag.get_node(node_id))
        assert _head(engine, engine._assemble_context(SYSTEM, [])) == plain
        assert _entry(engine, node_id) is None


def test_stored_copy_offsets_with_and_without_entry(tmp_path):
    with _open(tmp_path) as engine:
        source_id = _append(engine, "Covered", EPOCH)
        node_id = _node(engine, [source_id])
        plain_node = engine._dag.get_node(node_id)
        text = "Current request."
        original = _append(engine, text, EPOCH + 1)
        plain = _summary_part_text(plain_node)
        line = summary_stamps.with_coverage_line(engine._store.connection, [source_id], "messages", BODY, "UTC")
        line = line.splitlines()[0]
        short = _short_summary_part_text(plain_node)
        assert short is not None
        forms = (plain, short, _with_line(plain, line), _with_line(short, line))
        copies = [_append(engine, prefix + "\n\n" + text, EPOCH + 1) for prefix in forms]
        rows = engine._store.get_batch(copies)
        assert _verify_marked_head_copy(engine._store.connection, rows[copies[0]]) == (len(plain), original, [node_id])
        assert _verify_marked_head_copy(engine._store.connection, rows[copies[2]]) is None
        engine._assemble_context(SYSTEM, [])
        uri = engine._store.db_path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            conn.execute("PRAGMA query_only=ON")
            for prefix, copy in zip(forms, copies):
                # The matched string offset is also the byte count for these ASCII prefixes.
                match = _verify_marked_head_copy(conn, rows[copy])
                assert match == (len(prefix.encode()), original, [node_id])
                assert rows[copy]["content"][match[0] + 2:] == text
                assert engine._generated_context_carrier_remainder(rows[copy]) == text
        assert engine._matches_overflow_summary_head(plain, forms[2])
        assert not engine._matches_overflow_summary_head(plain, forms[2].replace("Earlier", "Changed"))


def test_span_lookup_error_is_a_no_op(tmp_path, monkeypatch, summaries):  # noqa: F811
    calls = []
    lookup = summary_stamps.with_coverage_line

    def fail(*args, **kwargs):
        calls.append(1)
        return lookup(*args, **kwargs)

    monkeypatch.setattr(summary_stamps, "_COVERAGE_ROWS_BY_ID", "SELECT * FROM missing_source_table")
    monkeypatch.setattr(summary_stamps, "with_coverage_line", fail)
    with _open(tmp_path) as engine:
        out = _compress(engine, [SYSTEM, *_turns(0, 7)])
        assert calls
        assert "\nCovers: " not in _head(engine, out)
        assert all(_entry(engine, node.node_id) is None for node in engine._dag.get_session_nodes("S"))


def test_prompt_prefix_stable_over_turns(tmp_path, capsys):
    def open_engine():
        engine = make_engine(tmp_path, window=16_000, conversation_id="conv", temporal_rollups_enabled=False)
        engine._config.summary_coverage_line_legacy = True
        return engine

    engine = open_engine()
    try:
        retained = {"role": "user", "content": "The retained request.", "timestamp": 10.0}
        hidden = {"role": "assistant", "content": "The hidden answer."}
        live = [retained, hidden, {"role": "user", "content": "Turn 0.", "timestamp": 20.0}]
        engine.ingest(live)
        stored = engine._store.get_session_messages("S")
        visible = _node(engine, [stored[0]["store_id"]], body="SUMMARY-VISIBLE")
        covered = _node(engine, [stored[1]["store_id"]], body="SUMMARY-HIDDEN")
        engine._record_retained_escape([(stored[0]["store_id"], "user", "shown")])
        heads = []
        for turn in range(1, 6):
            view = [dict(retained), *map(dict, live[2:])]
            trial = engine._assemble_context(SYSTEM, view, include_lcm_note=False, persist=False)
            if turn == 1:
                assert _entry(engine, covered) is None
            active = engine._assemble_context(SYSTEM, view, include_lcm_note=False)
            assert trial[:2] == active[:2]
            heads.append(active[1]["content"])
            live += [{"role": "assistant", "content": f"Reply {turn}."},
                     {"role": "user", "content": f"Turn {turn}.", "timestamp": 20.0 + turn}]
            engine.ingest(live)
        engine.shutdown()
        engine = open_engine()
        engine.ingest(live)
        view = [dict(retained), *map(dict, live[2:])]
        heads.append(engine._assemble_context(SYSTEM, view, include_lcm_note=False)[1]["content"])
        with capsys.disabled():
            print(f"\nprobe6 legacy heads distinct={len(set(heads))} of {len(heads)}")
        assert len(set(heads)) == 1 and "\nCovers: " in heads[0]
        assert _entry(engine, visible) is None
    finally:
        engine.shutdown()


def test_three_merge_levels_timing(tmp_path, monkeypatch, capsys):
    with _open(tmp_path) as engine:
        conn = engine._store.connection
        conn.executemany("INSERT INTO messages(session_id, role, content, timestamp, observed_at) VALUES ('S', 'user', ?, ?, ?)",
                         [(f"source {i}", EPOCH + i, EPOCH + i) for i in range(5000)])
        ids = [row[0] for row in conn.execute("SELECT store_id FROM messages ORDER BY store_id")]
        conn.commit()
        children = [_node(engine, ids[start:start + 1250]) for start in range(0, len(ids), 1250)]
        for depth in (1, 2, 3):
            children = [_node(engine, children[start:start + 2], depth=depth)
                        for start in range(0, len(children), 2)]
        render = engine._render_summary_part
        elapsed = []

        def time_render(node, *, persist):
            start = time.perf_counter()
            text = render(node, persist=persist)
            if node.node_id == children[0]:
                elapsed.append((time.perf_counter() - start) * 1000)
            return text

        monkeypatch.setattr(engine, "_render_summary_part", time_render)
        first = engine._assemble_context(SYSTEM, [])
        second = engine._assemble_context(SYSTEM, [])
        with capsys.disabled():
            print(f"\n5,000 source rows, three merge levels: first {elapsed[0]:.2f} ms, cached {elapsed[1]:.2f} ms")
        assert first == second
        assert "\nCovers: " in _head(engine, first)
        assert _entry(engine, children[0])["line"].endswith(f"(#{ids[0]} to #{ids[-1]}).")
