"""I1/I2/I11/I14: skipping an old summary head must preserve no-leaf replay cleanup."""

import json
import logging
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy

import pytest

from hermes_lcm import engine as lcm_engine, host_uid_emit, message_patterns
from hermes_lcm.config import LCMConfig, host_message_uid_mode
from hermes_lcm.dag import SummaryNode
from hermes_lcm.emission_projection import _emission_identity
from hermes_lcm.escalation import SweepBudgetExhausted
from hermes_lcm.ingest_content import assistant_output_quarantine_reason
from hermes_lcm.summary_prefix import _summary_part_text
from hermes_lcm.tokens import count_message_tokens
from tests.engine_helpers import _FakeTimeoutRegexEngine
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_581_582_store_complete_survival import _covered, _frontier, _rows, _turn


RAW_LOOP = "The lamp is still blue. The lamp is still blue.\n" * 1600
FOLLOW = {"role": "user", "content": "Follow-up after a no-leaf pass.", "timestamp": 300}


@pytest.fixture(autouse=True)
def _timeout_capable_regex_engine(monkeypatch):
    """Configured ignore patterns need a timeout-capable engine; CI shards may lack `regex`."""
    if message_patterns._regex_engine is None:
        monkeypatch.setattr(message_patterns, "_regex_engine", _FakeTimeoutRegexEngine)
SKIP_LOG = "LCM skipped a DAG-verified summary head"
IGNORE_PATTERN = r"^HEARTBEAT "


@pytest.fixture(params=["unset", "on", "off"])
def uid_mode(request, monkeypatch, caplog):
    monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    if request.param != "unset":
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", request.param)
    assert host_message_uid_mode() == ("shadow" if request.param == "unset" else request.param)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    caplog.set_level(logging.INFO, logger="hermes_lcm")

    def summarize(**kwargs):
        return "Condensed history.\nExpand for details about: prior turns", 1

    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", summarize)


def _stamped_turn(tag, stamp, *, tool=False):
    rows = _turn(tag, stamp, tool=tool)
    for index, row in enumerate(rows):
        row["timestamp"] = stamp + index / len(rows)
    return rows


def _backlog():
    return [row for i in range(7) for row in _stamped_turn(f"backlog-{i}", 200 + i, tool=i == 2)]


@contextmanager
def _engine(home, *, fresh_tail_count=5, prefix_target=240, ignore_heartbeat=False):
    config = LCMConfig(
        database_path=str(home / "lcm.db"), context_threshold=0.001,
        embeddings_enabled=False, leaf_chunk_tokens=400, fresh_tail_count=fresh_tail_count,
        threshold_full_sweep_enabled=True, summary_prefix_target_tokens=prefix_target,
        condensation_fanin=4, dynamic_leaf_chunk_enabled=False,
        large_output_active_replay_stubbing_enabled=False, temporal_rollups_enabled=False,
        ignore_message_patterns=[IGNORE_PATTERN] if ignore_heartbeat else [],
    )
    engine = lcm_engine.LCMEngine(config=config, hermes_home=str(home))
    try:
        engine.on_session_start("S", platform="telegram", context_length=200_000, conversation_id="conv")
        yield engine
    finally:
        engine.shutdown()


def _add_leaf(engine, source_ids, summary, tokens):
    frontier = engine._last_compacted_store_id

    def publish(conn, node_id):
        engine._lifecycle.stage_compaction_publication(conn, "conv", "S", node_id, frontier, source_ids)

    node_id = engine._dag.add_node(SummaryNode(
        session_id="S", source_ids=source_ids, summary=summary, token_count=tokens,
    ), before_commit=publish)
    engine._last_compacted_store_id = source_ids[-1]
    return engine._dag.get_node(node_id)


def _mint_head(engine, monkeypatch, head):
    # Even with capture off now, the host may replay a previously minted UID.
    with monkeypatch.context() as historical:
        if host_message_uid_mode() == "off":
            historical.setenv("LCM_HOST_MESSAGE_UID", "shadow")
        engine._mint_engine_uids([(head, "summary", None, "summary")])
        engine._host_uid_record_engine([head])
    bindings = {}
    engine._host_uid_engine_uids({head["message_uid"]}, bound_uids=bindings)
    assert bindings == {head["message_uid"]: [(0, "engine")]}


def _persist_view(engine, stored_view, host_view):
    head = host_view[0]
    engine._ingest_cursor = len(host_view)
    engine._pending_emission_candidates = [{
        "kind": "summary", "span": head["content"], "row": head, "full_identity": _emission_identity(head),
    }]
    engine._record_compress_commit_proof(stored_view, host_view)
    engine._persist_compress_commit_proof(engine._compress_commit_proof)
    assert engine._durable_commit_proof_payload()["emissions"]


@contextmanager
def _stale_head(home, monkeypatch, caplog, trailing_rows, *, fresh_tail_count=5, ignore_heartbeat=False):
    """The #3248 no-leaf store, with a stale proof for the short summary view."""
    _state_db(home, [("S", None, None)])
    seed = [row for i in range(4) for row in _stamped_turn(f"covered-{i}", 100 + i)]
    tail = _backlog()
    settings = {"fresh_tail_count": fresh_tail_count, "ignore_heartbeat": ignore_heartbeat}
    with _engine(home, **settings) as writer:
        writer.ingest(deepcopy(seed + tail))
        initial_rows = _rows(writer)
        ids = [row["store_id"] for row in initial_rows]
        nodes = [
            _add_leaf(writer, ids[i:i + 2], f"Earlier turn {i}." + " alpha beta gamma delta" * 40, 160)
            for i in range(0, len(seed), 2)
        ]
        frontier = ids[len(seed) - 1]
        short = {"role": "user", "content": _summary_part_text(nodes[-1])}
        head = {"role": "user", "content": "\n\n---\n\n".join(map(_summary_part_text, nodes))}
        _mint_head(writer, monkeypatch, head)
        assert count_message_tokens(short) < 400 < count_message_tokens(head)
        short_view = [short, *tail]
        _persist_view(writer, seed + tail, short_view)

    with _engine(home, **settings) as writer:
        writer.ingest(deepcopy(short_view))
        assert _rows(writer) == initial_rows
        extra = {"role": "user", "content": "Out-of-order user turn.", "timestamp": 220}
        writer.ingest(deepcopy([short, *tail[:2], extra, *tail[2:]]))
        assert "re-keyed after an out-of-order store" in caplog.text
        assert [row["content"] for row in _rows(writer)[len(ids):]] == [extra["content"]]
        view = [head, *tail, extra, *trailing_rows]

        with _engine(home, **settings) as reader:
            assert _frontier(reader) == frontier
            node_ids = [node.node_id for node in nodes]
            assert reader._verified_lcm_summary_prefix(head["content"]) == (len(head["content"]), node_ids)
            assert reader._dag.coverage_end(node_ids) == frontier
            before_end = len(_rows(reader))
            # Recreate the historical stale proof in all three current UID modes.
            with monkeypatch.context() as historical:
                historical.setenv("LCM_HOST_MESSAGE_UID", "shadow")
                reader.on_session_end("S", deepcopy(view))
            assert reader._last_ingest_reconciliation["reason"] == "replayed durable tail past a stale commit proof"
            added = _rows(reader)[before_end:]
            assert reader._lifecycle.get_by_conversation("conv").current_session_id is None

        rebound = writer._lifecycle.rebind_own_finalized("S", "conv")
        assert rebound is not None and rebound.current_frontier_store_id == frontier
        occurrences, uses_projection = writer._replay_occurrences(view)
        assert uses_projection and occurrences[0][0].generated_span is None
        yield writer, view, added


def _cleanup_tail(*, ignore_heartbeat=False):
    assert assistant_output_quarantine_reason(RAW_LOOP) == "high_repetition"
    quarantine = {"role": "assistant", "content": RAW_LOOP, "timestamp": 225}
    dependent_turn = _stamped_turn("ignored-dependent", 240)
    if ignore_heartbeat:
        dependent_turn[0]["content"] = "HEARTBEAT " + dependent_turn[0]["content"]
    return [quarantine, *_stamped_turn("session-end", 230), *dependent_turn]


def _placeholder(row):
    text = row["content"]
    assert "assistant output quarantined;" in text and "reason=high_repetition" in text
    return text


def _record_eof(engine, eof, stored):
    marker = {**eof, "store_id": stored["store_id"]}
    engine._remember_generated_ignored_dependent_reply(marker, marker["content"])
    _assert_eof_record(engine, eof, stored)


def _assert_eof_record(engine, eof, stored):
    assert stored["content"] == eof["content"]
    digest = engine._ignored_dependent_reply_store_fingerprint({**eof, "store_id": stored["store_id"]})
    records = engine._load_generated_ignored_dependent_reply_records()
    assert records == [{
        "store": digest, "content": engine._ignored_dependent_reply_content_fingerprint(eof, eof["content"]),
    }]


def _snapshot(engine):
    rows = engine._store.connection.execute("SELECT * FROM messages ORDER BY store_id").fetchall()
    return rows, _frontier(engine), Counter(_covered(engine))


def _leaf_ids(engine):
    return {node.node_id for node in engine._dag.get_session_nodes("S") if node.source_type == "messages"}


def _exhaust_leaf_budget(*args, **kwargs):
    raise SweepBudgetExhausted("time_budget_exhausted")


def _stop_before_leaf(engine, view, monkeypatch, caplog, *, force=False):
    caplog.clear()
    attempts_after_skip = []

    def stop(*args, **kwargs):
        attempts_after_skip.append(SKIP_LOG in caplog.text)
        _exhaust_leaf_budget()

    with monkeypatch.context() as stopped:
        stopped.setattr(engine, "_summarize_leaf_chunk_with_rescue", stop)
        returned = engine.compress(view, current_tokens=2_000, force=force)
    assert any(line.startswith("LCM compaction stop:") and "leaves=0" in line for line in caplog.messages)
    return returned, attempts_after_skip


def _observe(messages, caplog, frontier_before, engine, *, eof=None):
    contents = [str(row.get("content", "")) for row in messages]
    return {
        "raw_loop": any(RAW_LOOP in text for text in contents),
        "quarantine_placeholder": any("assistant output quarantined;" in text for text in contents),
        "eof_kept": None if eof is None else any(eof["content"] in text for text in contents),
        "skip": SKIP_LOG in caplog.text,
        "frontier": [frontier_before, _frontier(engine)],
    }


def _assert_follow_up_only(engine, returned):
    before = _rows(engine)
    frontier, coverage = _frontier(engine), Counter(_covered(engine))
    engine.ingest([*deepcopy(returned), FOLLOW.copy()])
    after = _rows(engine)
    assert after[:len(before)] == before
    assert [row["content"] for row in after[len(before):]] == [FOLLOW["content"]]
    assert (_frontier(engine), Counter(_covered(engine))) == (frontier, coverage)


def _assert_cleanup(
    engine, view, quarantine, placeholder, monkeypatch, caplog, record_property, *,
    ignored_user=None,
):
    index = view.index(quarantine)
    assert index >= engine._fresh_tail_start(view)
    original = deepcopy(view)
    expected = deepcopy(view[:-1])
    expected[index]["content"] = placeholder
    if ignored_user is not None:
        expected[view.index(ignored_user)] = {
            "role": "user", "content": engine._ignored_active_replay_placeholder(ignored_user["content"]),
        }
    before = _snapshot(engine)
    leaves = _leaf_ids(engine)
    returned, attempts = _stop_before_leaf(engine, original, monkeypatch, caplog)
    observed = _observe(returned, caplog, before[1], engine, eof=view[-1])
    observed.update({
        "cursor": engine._ingest_cursor, "host_length": len(view), "returned_length": len(returned),
        "leaf_attempts_after_skip": attempts, "head_preserved": returned[0] == view[0],
        "matches_cleaned_view": returned == expected, "same_host_list": returned is original,
        "changed_overlap": [
            [i, sorted(key for key in old.keys() | new.keys() if old.get(key) != new.get(key))]
            for i, (old, new) in enumerate(zip(view, returned)) if old != new
        ],
    })
    record_property("no_leaf", json.dumps(observed))
    assert original == view
    assert _snapshot(engine) == before
    assert _leaf_ids(engine) == leaves
    _assert_follow_up_only(engine, returned)
    record_property("follow_up_only", True)
    failures = []
    if attempts != [True]:
        failures.append("the verified head must be skipped before the leaf budget stop")
    if not observed["matches_cleaned_view"]:
        failures.append("return the cleaned replay with the quarantine placeholder and without the recorded EOF reply")
    if not observed["head_preserved"]:
        failures.append("preserve the original host summary head")
    if observed["cursor"] != len(expected):
        failures.append("align the ingest cursor with the cleaned replay")
    assert not failures, (failures, observed)


def test_no_leaf_returns_cleaned_view(tmp_path, monkeypatch, caplog, uid_mode, record_property):
    tail = _cleanup_tail()
    with _stale_head(tmp_path, monkeypatch, caplog, tail) as (engine, view, added):
        assert [row["content"] for row in added[1:]] == [row["content"] for row in tail[1:]]
        _record_eof(engine, view[-1], added[-1])
        _assert_cleanup(
            engine, view, tail[0], _placeholder(added[0]), monkeypatch, caplog, record_property,
        )


def test_adopted_cleanup_stores_a_new_byte_identical_reply(tmp_path, monkeypatch, caplog, uid_mode):
    tail = _stamped_turn("session-end", 230)
    tail[-1] = {"role": "assistant", "content": "Done."}
    with _stale_head(tmp_path, monkeypatch, caplog, tail, fresh_tail_count=2) as (engine, view, added):
        _record_eof(engine, view[-1], added[-1])
        returned, attempts = _stop_before_leaf(engine, deepcopy(view), monkeypatch, caplog, force=True)
        assert attempts == [True] and returned == view[:-1]
        before = _rows(engine)
        engine.ingest(deepcopy([*returned, view[-1], FOLLOW]))
        after = _rows(engine)
        assert after[:len(before)] == before
        assert [row["content"] for row in after[len(before):]] == [view[-1]["content"], FOLLOW["content"]]


@pytest.mark.parametrize("restart", [False, True], ids=["warm", "restart"])
@pytest.mark.parametrize("unstamped", [False, True], ids=["quarantine", "unstamped-eof"])
def test_raw_replay_after_no_leaf_cleanup(tmp_path, monkeypatch, caplog, uid_mode, restart, unstamped):
    if unstamped:
        tail = _stamped_turn("session-end", 230)
        tail[-1] = {"role": "assistant", "content": "Done."}
        settings = {"fresh_tail_count": 2}
    else:
        tail = _cleanup_tail()
        settings = {}

    with _stale_head(tmp_path, monkeypatch, caplog, tail, **settings) as (engine, view, added):
        _record_eof(engine, view[-1], added[-1])
        before = _rows(engine)
        returned, attempts = _stop_before_leaf(engine, deepcopy(view), monkeypatch, caplog, force=unstamped)
        assert attempts == [True] and len(returned) == len(view) - 1
        after_compress = _rows(engine)
        follow = [*deepcopy(view), FOLLOW.copy()]
        if restart:
            engine.shutdown()
            with _engine(tmp_path, **settings) as fresh:
                fresh.ingest(follow)
                after = _rows(fresh)
        else:
            engine.ingest(follow)
            after = _rows(engine)

        assert after[:len(after_compress)] == after_compress
        assert after_compress[:len(before)] == before
        # 0caccb6e has the same counts. On warm replay b9c8af3a leaves
        # the raw view in place, so it avoids storing one extra row.
        if unstamped:
            assert (len(before), len(after_compress), len(after)) == (27, 28, 30)
            assert [row["content"] for row in after[-2:]] == ["Done.", FOLLOW["content"]]
        # #1674 skips the engine-owned summary on a warm shadow replay, leaving just the follow-up.
        elif restart or host_message_uid_mode() == "shadow":
            assert (len(before), len(after_compress), len(after)) == (30, 30, 31)
            assert [row["content"] for row in after[len(after_compress):]] == [FOLLOW["content"]]
        else:
            assert (len(before), len(after_compress), len(after)) == (30, 30, 32)
            assert [row["content"] for row in after[-2:]] == [view[0]["content"], FOLLOW["content"]]


@pytest.mark.parametrize("record", ["producer", "seeded"])
def test_cleaned_exit_keeps_the_tool_group(tmp_path, monkeypatch, caplog, uid_mode, record):
    tail = _stamped_turn("session-end", 230, tool=True)[:-1]
    second = {**tail[1]["tool_calls"][0], "id": "call_second"}
    tail[1]["tool_calls"].append(second)
    tail[2]["content"] = "HEARTBEAT first result"
    tail.append({"role": "tool", "tool_call_id": second["id"], "content": "Second result", "timestamp": 231})
    with _stale_head(tmp_path, monkeypatch, caplog, tail, ignore_heartbeat=True) as (engine, view, added):
        if record == "producer":
            with _engine(tmp_path, fresh_tail_count=1, prefix_target=2_000, ignore_heartbeat=True) as producer:
                more = {"role": "user", "content": "More", "timestamp": 244}
                with monkeypatch.context() as stopped:
                    stopped.setattr(producer, "_summarize_leaf_chunk_with_rescue", _exhaust_leaf_budget)
                    producer.compress(deepcopy([*view, more]), current_tokens=2_000)
                assert len(producer._load_generated_ignored_dependent_reply_records()) == 1
        else:
            _record_eof(engine, view[-1], added[-1])
        returned, attempts = _stop_before_leaf(engine, deepcopy(view), monkeypatch, caplog)
        assert attempts == [True]
        calls = [call["id"] for row in returned for call in row.get("tool_calls", [])]
        results = [row["tool_call_id"] for row in returned if row["role"] == "tool"]
        assert calls == results and second["id"] in results
        assert returned == view  # The b9c8af3a exit returns this input intact.


def test_configured_ignore_produces_eof_record(tmp_path, monkeypatch, caplog, uid_mode, record_property):
    tail = _cleanup_tail(ignore_heartbeat=True)
    with _stale_head(tmp_path, monkeypatch, caplog, tail, ignore_heartbeat=True) as (engine, view, added):
        ignored, eof = view[-2:]
        assert engine._matches_ignore_message_patterns(ignored)
        assert [row["content"] for row in added[1:]] == [row["content"] for row in (*tail[1:-2], eof)]
        assert all(row["content"] != ignored["content"] for row in _rows(engine))
        with _engine(tmp_path, fresh_tail_count=1, prefix_target=2_000, ignore_heartbeat=True) as producer:
            assert producer._load_generated_ignored_dependent_reply_records() == []
            assert producer._fresh_tail_start(view) == len(view) - 1
            before = _snapshot(producer)
            proof = producer._durable_commit_proof_payload()
            producer_input = deepcopy(view)
            with monkeypatch.context() as stopped:
                stopped.setattr(producer, "_summarize_leaf_chunk_with_rescue", _exhaust_leaf_budget)
                produced = producer.compress(producer_input, current_tokens=2_000, force=False)
            assert producer_input[-2:] == [ignored, eof]
            assert produced[-1]["role"] == "assistant" and eof["content"] in produced[-1]["content"]
            assert _snapshot(producer) == before
            assert producer._durable_commit_proof_payload() == proof
            _assert_eof_record(producer, eof, added[-1])
        _assert_eof_record(engine, eof, added[-1])
        record_property("producer_record", True)
        _assert_cleanup(
            engine, view, tail[0], _placeholder(added[0]), monkeypatch, caplog, record_property, ignored_user=ignored,
        )


def test_projected_head_publishes_and_keeps_eof(tmp_path, monkeypatch, caplog, uid_mode, record_property):
    _state_db(tmp_path, [("S", None, None)])
    seed = _stamped_turn("covered", 100)
    backlog = _backlog()
    tail = _cleanup_tail()
    history = [*seed, *backlog, *tail]
    with _engine(tmp_path) as engine:
        engine.ingest(deepcopy(history))
        rows = _rows(engine)
        node = _add_leaf(engine, [row["store_id"] for row in rows[:len(seed)]], "Earlier covered turn.", 12)
        head = {"role": "user", "content": _summary_part_text(node)}
        _mint_head(engine, monkeypatch, head)
        view = [head, *backlog, *tail]
        _persist_view(engine, history, view)
        occurrences, uses_projection = engine._replay_occurrences(view)
        assert uses_projection and occurrences[0][0].generated_span is not None
        frontier = _frontier(engine)
        assert engine._dag.coverage_end([node.node_id]) == frontier
        eof = view[-1]
        _record_eof(engine, eof, rows[-1])
        placeholder = _placeholder(rows[-len(tail)])
        caplog.clear()
        returned = engine.compress(deepcopy(view), current_tokens=2_000, force=False)
        observed = _observe(returned, caplog, frontier, engine, eof=eof)
        record_property("published", json.dumps(observed))
        assert not observed["skip"]
        assert _leaf_ids(engine) - {node.node_id}
        assert _frontier(engine) > frontier
        assert observed["eof_kept"]
        assert any(placeholder in str(row.get("content", "")) for row in returned)
        assert not observed["raw_loop"]


def test_existing_3248_no_leaf_reaches_skip(tmp_path, monkeypatch, caplog, uid_mode, record_property):
    tail = _stamped_turn("session-end", 230)
    with _stale_head(tmp_path, monkeypatch, caplog, tail, fresh_tail_count=2) as (engine, view, added):
        assert [row["content"] for row in added] == [row["content"] for row in tail]
        before = _snapshot(engine)
        original = deepcopy(view)
        returned, attempts = _stop_before_leaf(engine, original, monkeypatch, caplog, force=True)
        observed = _observe(returned, caplog, before[1], engine)
        observed["leaf_attempts_after_skip"] = attempts
        record_property("no_leaf", json.dumps(observed))
        assert _snapshot(engine) == before
        assert engine._ingest_cursor == len(view)
        _assert_follow_up_only(engine, view)
        assert returned == view
        if host_message_uid_mode() == "on":
            # UID-on trims the head before selection reaches the skip gate.
            assert attempts == [False]
        else:
            assert attempts == [True], "the #3248 head skip must precede the leaf budget stop"
            assert returned is original


def test_following_pass_publishes_after_no_leaf(tmp_path, monkeypatch, caplog, uid_mode, record_property):
    tail = _cleanup_tail()
    with _stale_head(tmp_path, monkeypatch, caplog, tail) as (engine, view, added):
        eof = view[-1]
        _record_eof(engine, eof, added[-1])
        assert engine._fresh_tail_start(view) <= view.index(tail[0])
        before = _snapshot(engine)
        leaves = _leaf_ids(engine)
        returned, attempts = _stop_before_leaf(engine, deepcopy(view), monkeypatch, caplog)
        record_property("no_leaf", json.dumps(_observe(returned, caplog, before[1], engine, eof=eof)))
        assert _snapshot(engine) == before
        assert _leaf_ids(engine) == leaves

        caplog.clear()
        continued = engine.compress(deepcopy(returned), current_tokens=2_000, force=False)
        published = _observe(continued, caplog, before[1], engine, eof=eof)
        record_property("published", json.dumps(published))
        assert attempts == [True]
        assert _leaf_ids(engine) - leaves
        assert _frontier(engine) > before[1]
        assert _snapshot(engine)[0] == before[0]
        assert published["quarantine_placeholder"] and not published["raw_loop"]


@pytest.mark.parametrize("mode", ["off", "unset"])
@pytest.mark.parametrize("shape", ["plain", "blank", "api", "reasoning", "trailing"])
def test_cleaned_exit_keeps_every_tool_result(tmp_path, monkeypatch, caplog, shape, mode):
    """#3382 review: the trim never returns a tool call without its result.

    The second sibling result is a recorded ignored-dependent reply. An empty,
    API-only or reasoning-only assistant row may sit between the results, or a
    plain reply may follow them. The base keeps every result; so must the
    cleaned exit after a skipped head.
    """
    if mode == "unset":
        monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    else:
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    monkeypatch.setattr(lcm_engine, "summarize_with_escalation",
                        lambda **kwargs: ("Condensed history.\nExpand for details about: prior turns", 1))
    caplog.set_level(logging.INFO, logger="hermes_lcm")
    tail = _stamped_turn("session-end", 230, tool=True)[:-1]
    tail[1]["tool_calls"].append({**tail[1]["tool_calls"][0], "id": "call_second"})
    tail[2]["content"] = "HEARTBEAT first result"
    if shape in ("blank", "api", "reasoning"):
        noise = {"role": "assistant", "content": "", "timestamp": 230.75}
        if shape == "api":
            noise["api_content"] = "opaque"
        elif shape == "reasoning":
            noise["content"] = [{"type": "thinking", "thinking": "checking"}]
        tail.append(noise)
    tail.append({"role": "tool", "tool_call_id": "call_second", "content": "Second result", "timestamp": 231})
    if shape == "trailing":
        tail.append({"role": "assistant", "content": "Done.", "timestamp": 232})
    with _stale_head(tmp_path, monkeypatch, caplog, tail, ignore_heartbeat=True) as (engine, view, _added):
        with _engine(tmp_path, fresh_tail_count=1, prefix_target=2000, ignore_heartbeat=True) as producer:
            with monkeypatch.context() as patch:
                patch.setattr(producer, "_summarize_leaf_chunk_with_rescue", _exhaust_leaf_budget)
                producer.compress(deepcopy([*view, {"role": "user", "content": "More", "timestamp": 244}]),
                                  current_tokens=2000)
            assert producer._load_generated_ignored_dependent_reply_records()
        before = _rows(engine)
        returned, attempts = _stop_before_leaf(engine, deepcopy(view), monkeypatch, caplog)
        middle = _rows(engine)
        engine.ingest([*deepcopy(view), FOLLOW.copy()])
        after = _rows(engine)
        assert True in attempts
        assert before == middle[:len(before)] and middle == after[:len(middle)]
        calls = {call["id"] for row in returned for call in row.get("tool_calls") or []}
        results = {row["tool_call_id"] for row in returned if row.get("role") == "tool"}
        assert calls <= results, calls - results
        assert after[-1]["content"] == FOLLOW["content"]
