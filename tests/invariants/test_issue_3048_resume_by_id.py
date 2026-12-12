"""#3048/#3006: a committed leaf survives an interrupted host-list swap."""
import logging
import sqlite3
import time
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import pytest

from hermes_lcm import externalize, host_uid_emit
from hermes_lcm.dag import SummaryNode
from hermes_lcm.externalize import is_externalized_placeholder
from hermes_lcm.host_uid import _UID_RECOGNITION
from hermes_lcm.message_analysis import _merge_adjacent_assistant_messages
from hermes_lcm.summary_prefix import _summary_part_text
from hermes_lcm.tokens import count_messages_tokens
from tests.invariants.test_issue_2815_uid_restart import _open, _view
from tests.test_host_uid_shadow import _bindings, _counts, _rows, _state_db
from tests.test_issue_581_582_store_complete_survival import _stage, summaries as summaries

PIXELS = [{"type": "text", "text": "settings screenshot"},
          {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
GATEWAY_TEXT = "settings screenshot\n[screenshot]"


def visible_nodes(engine, view):
    return [node for row in view if row["role"] in ("user", "assistant")
            and isinstance(text := row.get("content"), str)
            for node in engine._verified_lcm_summary_prefix(text)[1]]


def assert_visible(engine, view):
    shown = {sid for node in visible_nodes(engine, view)
             for sid in engine._dag.source_message_ids(node, limit=2**63 - 1)}
    present = Counter(engine._message_replay_identity(row, strip_carrier=False) for row in view)
    texts = [row["content"] for row in view if isinstance(row.get("content"), str)]
    stubs = {row.get("tool_call_id") for row in view if row["role"] == "tool"
             and isinstance(row.get("content"), str) and is_externalized_placeholder(row["content"])}
    missing = []
    for row in engine._store.get_session_messages(engine._session_id):
        sid = row["store_id"]
        if sid in shown:
            continue
        identity = engine._message_replay_identity(row, stored_row=True)
        if present[identity]:
            present[identity] -= 1
        elif identity[0] == "tool" and row.get("tool_call_id") in stubs:
            stubs.remove(row.get("tool_call_id"))
        elif row["role"] in ("user", "assistant") and row["content"] and any(row["content"] in text for text in texts):
            continue
        else:
            missing.append(sid)
    assert not missing, missing


def _compress(engine, view, *, current_tokens=None, **kwargs):
    return engine.compress(deepcopy(view), current_tokens=current_tokens or count_messages_tokens(view), **kwargs)


def _interrupt(engine, view, kind, *, lose="refused", small=False):
    index = next(i for i, row in enumerate(view) if row["role"] == "tool")
    if kind == "screenshot":
        view[index]["content"] = deepcopy(PIXELS)
    if kind == "merged":
        reply = view[index + 1]
        view.insert(index + 2, dict(reply, content="Additional plain reply",
                                   message_uid="extra-reply", timestamp=reply["timestamp"] + 1))
    if not small:
        view[-11]["content"] += " data" * 6500
    engine.ingest(deepcopy(view[:-1]))
    published = _compress(engine, view, force=True)
    leaves = engine._dag.get_session_nodes(engine._session_id)
    assert leaves and visible_nodes(engine, published), engine._last_compression_noop_reason
    old = deepcopy(view)
    if kind in ("screenshot", "text"):
        old[index]["content"] = GATEWAY_TEXT if kind == "screenshot" else "host changed this result"
    elif kind == "merged":
        old[index + 1:index + 3] = _merge_adjacent_assistant_messages(old[index + 1:index + 3])
        assert old[index + 1]["_absorbed_message_uids"] == ["extra-reply"]
    if lose == "refused":
        engine.record_rejected_compaction()
        engine.note_turn_complete()
    return old, leaves[-1].node_id, published


SETTINGS = dict(fresh_tail_count=2, leaf_chunk_tokens=3000, survival_fit=False, embeddings_enabled=False,
                temporal_rollups_enabled=False, dynamic_leaf_chunk_enabled=False,
                large_output_externalization_threshold_chars=1_000_000)
THRESHOLD = 20_000


def _reopen(path):
    engine = _open(path, **SETTINGS)
    engine.threshold_tokens = THRESHOLD
    return engine


@pytest.fixture
def scenario(tmp_path, monkeypatch, summaries):
    monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    monkeypatch.setattr(externalize, "time", SimpleNamespace(
        time=lambda: 1_000, time_ns=lambda: 1_000_000_000_000,
        gmtime=lambda: time.gmtime(1_000), strftime=time.strftime,
    ))
    _state_db(tmp_path, [("S", None, None)])

    def start(arm):
        path = tmp_path / arm
        path.mkdir()
        (path / "state.db").symlink_to(tmp_path / "state.db")
        return path, _reopen(path)

    return start


@pytest.mark.parametrize("lose", ["stopped", "refused"])
@pytest.mark.parametrize("later,kind,small", [
    (later, kind, False) for later in (False, True) for kind in ("screenshot", "text", "merged", "exact")
] + [(False, "screenshot", True)])
def test_first_retry(scenario, monkeypatch, caplog, lose, later, kind, small):
    caplog.set_level(logging.DEBUG, logger="hermes_lcm.compaction")
    caplog.set_level(logging.DEBUG, logger="hermes_lcm.store_complete")
    outcomes = {}
    for arm in ("base", "repair"):
        path, engine = scenario(arm)
        with monkeypatch.context() as patch:
            if arm == "base":
                patch.setattr(type(engine), "_interrupted_commit", lambda *_: False, raising=False)
            try:
                view = _view(11)[:-3]
                if later:
                    engine._config.leaf_chunk_tokens = 700
                    engine.ingest(deepcopy(view[:16]))
                    first = _compress(engine, view[:17], force=True)
                    assert visible_nodes(engine, first)
                    view = first + view[17:]
                    engine.note_turn_complete()
                    engine._config.leaf_chunk_tokens = SETTINGS["leaf_chunk_tokens"]
                old, node, _ = _interrupt(engine, view, kind, lose=lose, small=small)
                if lose == "stopped":
                    engine.shutdown()
                    engine = _reopen(path)
                output = _compress(engine, old, current_tokens=THRESHOLD + 1)
                outcomes[arm] = output, _rows(engine), _bindings(engine), _counts(engine)
                if arm == "repair":
                    ids = visible_nodes(engine, output)
                    if Counter(ids)[node] == 1 and len(output) < len(old):
                        assert_visible(engine, output)
            finally:
                engine.shutdown()
    base, repair = outcomes.values()
    assert repair[1] == base[1]
    if kind == "exact":
        assert repair == base
    else:
        assert Counter(ids)[node] == 1
        assert len(repair[0]) < len(old)
        if kind in ("text", "screenshot"):
            changed = GATEWAY_TEXT if kind == "screenshot" else "host changed this result"
            assert any(row["content"] == changed for row in repair[0])



def _retry(engine, old):
    return _compress(engine, old, current_tokens=THRESHOLD + 1)


@pytest.mark.parametrize("save", [False, True], ids=["refuses-growth", "saves-double-list"])
def test_already_stuck(scenario, monkeypatch, save):
    _, engine = scenario("stuck")
    try:
        old, node, _ = _interrupt(engine, _view(11)[:-3], "screenshot")
        with monkeypatch.context() as patch:
            patch.setattr(type(engine), "_interrupted_commit", lambda *_: False, raising=False)
            for _ in range(4):
                result = _retry(engine, old)
                if save:
                    old = result
                else:
                    engine.record_rejected_compaction()
                engine.note_turn_complete()
        # The host can request another compaction once its refusal cooldown ends.
        engine._no_progress_hold = None
        if save and node not in visible_nodes(engine, old):
            # A host may have saved the summary beside its raw rows before upgrading.
            old = [{"role": "user", "content": _summary_part_text(engine._dag.get_node(node))}, *old]
        result = _retry(engine, old)
        assert Counter(visible_nodes(engine, result))[node] == 1
        assert len(result) < len(old)
        assert_visible(engine, result)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("case", ["check-error", "no-ids", "only-new-ids", "off", "all-changed", "recent-tail"])
def test_legacy_exit(scenario, monkeypatch, case):
    outcomes = {}
    for arm in ("base", "repair"):
        _, engine = scenario(arm)
        try:
            old, node, _ = _interrupt(engine, _view(11)[:-3], "screenshot")
            limit = engine._dag.get_node(node).source_ids[-1]
            if case in ("no-ids", "only-new-ids"):
                for row in old[:None if case == "no-ids" else limit]:
                    row.pop("message_uid", None)
            if case == "all-changed":
                for m in old[:limit]:
                    m["content"] = "changed " + str(m["content"])
            if case == "recent-tail":
                engine._config.fresh_tail_count = 100
            with monkeypatch.context() as patch:
                if case == "off":
                    patch.setenv("LCM_HOST_MESSAGE_UID", "off")
                if arm == "base":
                    patch.setattr(type(engine), "_interrupted_commit", lambda *_: False, raising=False)
                elif case == "check-error":
                    frontier = engine._summary_frontier_nodes

                    def once():
                        patch.setattr(engine, "_summary_frontier_nodes", frontier)
                        raise sqlite3.OperationalError("synthetic read failure")

                    patch.setattr(engine, "_summary_frontier_nodes", once)
                outcomes[arm] = _retry(engine, old), _rows(engine), _counts(engine)
        finally:
            engine.shutdown()
    assert outcomes["repair"] == outcomes["base"]


def test_visibility_control(scenario):
    _, engine = scenario("visibility")
    try:
        old = _view(4)
        engine.ingest(deepcopy(old))
        assert_visible(engine, old)
        with pytest.raises(AssertionError):
            assert_visible(engine, old[:-1])
        changed = dict(old[-1], content="Changed text that the store never saw")
        with pytest.raises(AssertionError):
            assert_visible(engine, [*old[:-1], changed])
    finally:
        engine.shutdown()


@pytest.mark.parametrize("failure", ["proof-refuses", "proof-raises"])
def test_an_unproven_resume_gives_the_base_result(scenario, monkeypatch, failure):
    outcomes, seen = {}, []
    for arm in ("base", "repair"):
        _, engine = scenario(arm)
        try:
            old, node, _ = _interrupt(engine, _view(11)[:-3], "screenshot")
            with monkeypatch.context() as patch:
                if arm == "base":
                    patch.setattr(type(engine), "_interrupted_commit", lambda *_: False, raising=False)
                else:
                    guard = engine._guard_uid_covered_drop

                    def fail(result):
                        seen.append(True)
                        if failure == "proof-raises":
                            raise RuntimeError("synthetic failure of the proof")
                        return guard([row for row in result if not visible_nodes(engine, [row])])

                    patch.setattr(engine, "_guard_uid_covered_drop", fail)
                outcomes[arm] = _retry(engine, old), _rows(engine)
            if arm == "repair":
                assert seen
                engine.note_turn_complete()
                assert Counter(visible_nodes(engine, _retry(engine, old)))[node] == 1
        finally:
            engine.shutdown()
    assert outcomes["repair"] == outcomes["base"]


def test_eight_refusals(scenario):
    _, engine = scenario("refusals")
    try:
        old, node, _ = _interrupt(engine, _view(11)[:-3], "screenshot")
        engine.ingest(deepcopy(old))
        stored = _rows(engine)
        for _ in range(8):
            before = len(engine._dag.get_session_nodes("S"))
            _retry(engine, old)
            assert len(engine._dag.get_session_nodes("S")) - before <= 1
            assert _rows(engine) == stored
            engine.record_rejected_compaction()
            engine.note_turn_complete()
            engine._no_progress_hold = None
        result = _retry(engine, old)
        assert Counter(visible_nodes(engine, result))[node] == 1
        assert len(result) < len(old)
        assert_visible(engine, result)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("n", [8, 82, 257])
def test_check_statements(scenario, monkeypatch, n):
    _, engine = scenario("cost")
    try:
        if n > 8:
            _, _, view = _interrupt(engine, _view(11)[:-3], "exact", lose="stopped")
            view = view + _view(n + 11)[41:]
        else:
            view = _view(n)
        engine.ingest(deepcopy(view))
        check = getattr(engine, "_interrupted_commit", lambda *_: False)
        statements, sizes = [], []

        def observed(messages, tokens):
            conn = engine._store.connection
            conn.set_trace_callback(statements.append)
            try:
                return check(messages, tokens)
            finally:
                conn.set_trace_callback(None)
                sizes.append(len(messages))

        monkeypatch.setattr(engine, "_interrupted_commit", observed, raising=False)
        _compress(engine, view)
        assert len(sizes) == 1
        assert len(statements) <= (len(view) // 3 if n > 8 else 0)
    finally:
        engine.shutdown()


def _check(engine, view):
    token = _UID_RECOGNITION.set((engine._uid_recognition_binding(), True))
    try:
        return getattr(engine, "_interrupted_commit", lambda *_: False)(view, count_messages_tokens(view))
    finally:
        _UID_RECOGNITION.reset(token)


@pytest.mark.parametrize("changed", [1, 4, 5, 8])
@pytest.mark.parametrize("merged", [False, True])
def test_leaf_majority(scenario, changed, merged):
    _, engine = scenario("majority")
    try:
        raw = _view(8)
        engine.ingest(deepcopy(raw))
        ids = [row[0] for row in _rows(engine)]
        _stage(engine, 0, ids[:8])
        engine._last_compacted_store_id = ids[7]
        visible = 1
        if merged:
            _stage(engine, ids[7], ids[8:12])
            engine._last_compacted_store_id = ids[11]
            visible = engine._dag.add_node(SummaryNode(session_id="S", depth=1, summary="Both leaves.",
                                                      source_type="nodes", source_ids=[1, 2]))
        head = {"role": "user", "content": _summary_part_text(engine._dag.get_node(visible))}
        if merged:
            raw = raw[:8] + raw[12:]
        for row in raw[:changed]:
            row["content"] = "changed " + row["content"]
        assert _check(engine, [head, *raw]) == (changed < 4)
    finally:
        engine.shutdown()


def test_second_copies_do_not_resume(scenario):
    _, engine = scenario("second-copies")
    try:
        raw = _view(8)
        engine.ingest(deepcopy(raw))
        first = [row[0] for row in _rows(engine)]
        _stage(engine, 0, first[:8])
        engine._last_compacted_store_id = first[7]
        head = {"role": "user", "content": _summary_part_text(engine._dag.get_node(1))}
        engine._store.append_batch("S", deepcopy(raw[:8]), conversation_id="conv")
        retry = [head, raw[7], *raw[8:]]
        assert not _check(engine, retry)
        assert not _check(engine, [head, *[dict(row, content="edited " + row["content"]) for row in raw[:8]], *raw[8:]])
    finally:
        engine.shutdown()


def test_quoted_summary_does_not_count(scenario):
    _, engine = scenario("quote")
    try:
        old, node, _ = _interrupt(engine, _view(11)[:-3], "screenshot")
        old[2]["content"] = _summary_part_text(engine._dag.get_node(node))
        assert _check(engine, old)
        output = _retry(engine, old)
        assert Counter(visible_nodes(engine, output))[node] == 1
        assert old[2]["content"] in [row["content"] for row in output if row["role"] == "tool"]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
@pytest.mark.parametrize("case", ["screenshots-and-restart", "merged", "merged-cap-restart", "tool-loop", "cut-head"])
def test_normal_session(scenario, monkeypatch, mode, case):
    outcomes, hits = {}, []
    for arm in ("base", "repair"):
        path, engine = scenario(arm)
        try:
            with monkeypatch.context() as patch:
                patch.setenv("LCM_HOST_MESSAGE_UID", mode)
                view, passes = [], []
                turns = 96 if case == "merged-cap-restart" else 24
                config = dict(incremental_max_depth=3, condensation_fanin=2, l3_truncate_tokens=1)
                if case == "merged-cap-restart":
                    config["max_assembly_tokens"] = 30_000
                for field, value in config.items():
                    setattr(engine._config, field, value)
                check = getattr(type(engine), "_interrupted_commit", lambda *_: False)

                def observe(engine, messages, tokens):
                    active = arm == "repair" and check(engine, messages, tokens)
                    if active:
                        hits.append(len(messages))
                    return active

                patch.setattr(type(engine), "_interrupted_commit", observe, raising=False)
                sample = _view(turns + 1)
                for n in range(turns):
                    if (case == "merged-cap-restart" and n == 90
                            or case == "screenshots-and-restart" and n == 12):
                        engine.shutdown()
                        engine = _reopen(path)
                        for field, value in config.items():
                            setattr(engine._config, field, value)
                    turn = sample[4 * n:4 * n + 4]
                    if n and case == "tool-loop":
                        turn = turn[1:3]
                    if n % 7 == 2 and case.startswith("screenshots"):
                        turn[2]["content"] = deepcopy(PIXELS)
                    view = [*view, *turn]
                    engine.ingest(deepcopy(view))
                    engine.note_turn_complete()
                    if n % 7 == 2 and case.startswith("screenshots"):
                        turn[2]["content"] = GATEWAY_TEXT
                    if n >= 8 and n % 4 == 0:
                        view = _compress(engine, view, force=True)
                        passes.append((view, _rows(engine)))
                        if case == "cut-head":
                            view = [dict(row, content=row["content"][:70]) if visible_nodes(engine, [row]) else row
                                    for row in view]
                outcomes[arm] = passes, _rows(engine)
        finally:
            engine.shutdown()
    assert outcomes["repair"] == outcomes["base"], hits
